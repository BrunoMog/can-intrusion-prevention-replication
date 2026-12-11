"""Python/ctypes wrapper for `libips_caches_c11.so` and Step 1c Three-Cache Policy (`sim_can_v2`).

Implements the complete v2.0 3-table Cache 2 + Cache 1 Quarantine (`PENDING_SUFFIX_AUDIT`)
+ Bounded Stage-2 Queue (`Fail-Closed` on both Phase B1 and Phase B2) + 3-Zone Policy
using the compiled ISO C11 lock-free structures.
"""

from __future__ import annotations

import ctypes
import heapq
import os
import subprocess
from dataclasses import dataclass
from typing import Any, Callable, Dict, List, Optional, Set, Tuple

import numpy as np

from sim_can_v2 import (
    Decision,
    PhaseAInfo,
    PhaseB1Info,
    PhaseB2Info,
    PhaseOutcome,
)

V2_DIR = os.path.dirname(os.path.abspath(__file__))
_SO_PATH = os.path.join(V2_DIR, "libips_caches_c11.so")
_C_SRC = os.path.join(V2_DIR, "csrc", "ips_caches_c11.c")
_C_HDR = os.path.join(V2_DIR, "csrc", "ips_caches_c11.h")

IPS_C1_PENDING_S2 = 1
IPS_C1_PENDING_SUFFIX = 2
SRC_R_L3 = 1 << 8

_LIB: Optional[ctypes.CDLL] = None


class IpsLookupResultC(ctypes.Structure):
    _fields_ = [
        ("hit", ctypes.c_uint8),
        ("contended", ctypes.c_uint8),
        ("state_code", ctypes.c_uint8),
        ("uses_left", ctypes.c_uint16),
        ("suffix_u24", ctypes.c_uint32),
        ("expires_ns", ctypes.c_uint64),
        ("committed_seq", ctypes.c_uint64),
    ]


def _ensure_lib() -> ctypes.CDLL:
    global _LIB
    if _LIB is not None:
        return _LIB
    if (
        not os.path.exists(_SO_PATH)
        or os.path.getmtime(_C_SRC) > os.path.getmtime(_SO_PATH)
        or os.path.getmtime(_C_HDR) > os.path.getmtime(_SO_PATH)
    ):
        subprocess.run(["make", "-C", V2_DIR, "libips_caches_c11.so"], check=True)

    lib = ctypes.CDLL(_SO_PATH)
    u8_p = ctypes.POINTER(ctypes.c_uint8)
    u16_p = ctypes.POINTER(ctypes.c_uint16)
    u64_p = ctypes.POINTER(ctypes.c_uint64)

    lib.ips_c11_create.argtypes = [
        ctypes.c_uint32,
        ctypes.c_uint32,
        ctypes.c_uint32,
        ctypes.c_uint32,
        ctypes.c_uint32,
    ]
    lib.ips_c11_create.restype = ctypes.c_void_p

    lib.ips_c11_destroy.argtypes = [ctypes.c_void_p]
    lib.ips_c11_destroy.restype = None

    lib.ips_c11_memory_bytes.argtypes = [ctypes.c_void_p]
    lib.ips_c11_memory_bytes.restype = ctypes.c_size_t

    lib.ips_c11_may_admit_block_prefix_fn.argtypes = [ctypes.c_uint16]
    lib.ips_c11_may_admit_block_prefix_fn.restype = ctypes.c_int

    for fn_name in (
        "ips_c11_lookup_allow",
        "ips_c11_lookup_block_prefix",
        "ips_c11_lookup_block_full",
        "ips_c11_lookup_quarantine",
    ):
        fn = getattr(lib, fn_name)
        fn.argtypes = [ctypes.c_void_p, ctypes.c_uint16, u8_p, ctypes.c_uint64]
        fn.restype = IpsLookupResultC

    lib.ips_c11_t1_quarantine_add.argtypes = [ctypes.c_void_p, ctypes.c_uint16, u8_p, ctypes.c_uint64]
    lib.ips_c11_t1_quarantine_add.restype = None
    lib.ips_c11_t1_quarantine_check.argtypes = [ctypes.c_void_p, ctypes.c_uint16, u8_p, ctypes.c_uint64]
    lib.ips_c11_t1_quarantine_check.restype = ctypes.c_int
    lib.ips_c11_t1_quarantine_clear_key.argtypes = [ctypes.c_void_p, ctypes.c_uint16, u8_p]
    lib.ips_c11_t1_quarantine_clear_key.restype = None

    lib.ips_c11_t2_insert_allow.argtypes = [
        ctypes.c_void_p, ctypes.c_uint16, u8_p, u8_p,
        ctypes.c_uint64, ctypes.c_uint64, ctypes.c_uint16, ctypes.c_uint64,
    ]
    lib.ips_c11_t2_insert_allow.restype = None

    lib.ips_c11_t2_revoke_allow.argtypes = [ctypes.c_void_p, ctypes.c_uint16, u8_p]
    lib.ips_c11_t2_revoke_allow.restype = None

    lib.ips_c11_t2_insert_block_prefix.argtypes = [
        ctypes.c_void_p, ctypes.c_uint16, u8_p,
        ctypes.c_uint64, ctypes.c_uint64, ctypes.c_uint16, ctypes.c_uint64,
    ]
    lib.ips_c11_t2_insert_block_prefix.restype = None

    lib.ips_c11_t2_insert_block_full.argtypes = [
        ctypes.c_void_p, ctypes.c_uint16, u8_p,
        ctypes.c_uint64, ctypes.c_uint64, ctypes.c_uint16, ctypes.c_uint64,
    ]
    lib.ips_c11_t2_insert_block_full.restype = None

    lib.ips_c11_t2_set_quarantine.argtypes = [
        ctypes.c_void_p, ctypes.c_uint16, u8_p, ctypes.c_uint8,
        ctypes.c_uint64, ctypes.c_uint64, ctypes.c_uint64,
    ]
    lib.ips_c11_t2_set_quarantine.restype = None

    lib.ips_c11_t2_clear_quarantine.argtypes = [ctypes.c_void_p, ctypes.c_uint16, u8_p]
    lib.ips_c11_t2_clear_quarantine.restype = None

    lib.ips_c11_t2_pending_prefix_inc.argtypes = [ctypes.c_void_p, ctypes.c_uint16, u8_p]
    lib.ips_c11_t2_pending_prefix_inc.restype = ctypes.c_uint32

    lib.ips_c11_t2_pending_prefix_dec_and_clear.argtypes = [ctypes.c_void_p, ctypes.c_uint16, u8_p]
    lib.ips_c11_t2_pending_prefix_dec_and_clear.restype = ctypes.c_uint32

    lib.ips_c11_test_bump_uses_generation.argtypes = [
        ctypes.c_void_p, ctypes.c_int32, ctypes.c_uint16, u8_p,
    ]
    lib.ips_c11_test_bump_uses_generation.restype = None

    lib.ips_c11_t2_commit_temporal.argtypes = [
        ctypes.c_void_p, ctypes.c_uint32, ctypes.c_uint64, ctypes.c_uint64, u8_p,
    ]
    lib.ips_c11_t2_commit_temporal.restype = ctypes.c_int

    lib.ips_c11_is_stage2_full.argtypes = [ctypes.c_void_p]
    lib.ips_c11_is_stage2_full.restype = ctypes.c_int

    lib.ips_c11_stage2_in_flight.argtypes = [ctypes.c_void_p]
    lib.ips_c11_stage2_in_flight.restype = ctypes.c_uint32

    lib.ips_c11_try_reserve_stage2_slot.argtypes = [ctypes.c_void_p]
    lib.ips_c11_try_reserve_stage2_slot.restype = ctypes.c_int

    lib.ips_c11_release_stage2_slot.argtypes = [ctypes.c_void_p]
    lib.ips_c11_release_stage2_slot.restype = None

    lib.ips_c11_test_set_slot_contended.argtypes = [
        ctypes.c_void_p, ctypes.c_int32, ctypes.c_uint16, u8_p, ctypes.c_int,
    ]
    lib.ips_c11_test_set_slot_contended.restype = None

    lib.ips_c11_bench_lookups_ns.argtypes = [
        ctypes.c_void_p, u16_p, u8_p, ctypes.c_int32, ctypes.c_int32, u64_p,
    ]
    lib.ips_c11_bench_lookups_ns.restype = ctypes.c_uint64

    _LIB = lib
    return lib


def c11_may_admit_block_prefix(src_mask: int) -> bool:
    """Invoke the exported ISO C11 uint16_t `ips_c11_may_admit_block_prefix` contract directly."""
    lib = _ensure_lib()
    return bool(int(lib.ips_c11_may_admit_block_prefix_fn(int(src_mask) & 0xFFFF)))


class IpsCachesC11:
    """Managed ctypes handle to the ISO C11 lock-free 3-cache + Triple Buffer engine."""

    def __init__(
        self,
        allow_sets: int = 128,       # 512 slots
        block_prefix_sets: int = 64, # 256 slots
        block_full_sets: int = 64,   # 256 slots
        c1_quar_sets: int = 64,      # 256 slots
        stage2_q_max: int = 64,
    ) -> None:
        self._lib = _ensure_lib()
        self._handle = self._lib.ips_c11_create(
            ctypes.c_uint32(allow_sets),
            ctypes.c_uint32(block_prefix_sets),
            ctypes.c_uint32(block_full_sets),
            ctypes.c_uint32(c1_quar_sets),
            ctypes.c_uint32(stage2_q_max),
        )
        if not self._handle:
            raise MemoryError("Failed to allocate IpsC11State")
        self._b8 = np.zeros(8, dtype=np.uint8)
        self._b8_p = self._b8.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8))
        self._b3 = np.zeros(3, dtype=np.uint8)
        self._b3_p = self._b3.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8))

    def __del__(self) -> None:
        h = getattr(self, "_handle", None)
        lib = getattr(self, "_lib", None)
        if h and lib is not None:
            lib.ips_c11_destroy(h)
            self._handle = None

    @property
    def memory_bytes(self) -> int:
        return int(self._lib.ips_c11_memory_bytes(self._handle))

    def _fill5(self, p5: bytes) -> None:
        b = self._b8
        b[0], b[1], b[2], b[3], b[4] = p5[0], p5[1], p5[2], p5[3], p5[4]

    def _fill8(self, p8: bytes) -> None:
        b = self._b8
        b[0], b[1], b[2], b[3], b[4], b[5], b[6], b[7] = (
            p8[0], p8[1], p8[2], p8[3], p8[4], p8[5], p8[6], p8[7]
        )

    def lookup_allow(self, can_id: int, p5: bytes, now_ns: int) -> IpsLookupResultC:
        self._fill5(p5)
        return self._lib.ips_c11_lookup_allow(self._handle, can_id, self._b8_p, now_ns)

    def lookup_block_prefix(self, can_id: int, p5: bytes, now_ns: int) -> IpsLookupResultC:
        self._fill5(p5)
        return self._lib.ips_c11_lookup_block_prefix(self._handle, can_id, self._b8_p, now_ns)

    def lookup_block_full(self, can_id: int, p8: bytes, now_ns: int) -> IpsLookupResultC:
        self._fill8(p8)
        return self._lib.ips_c11_lookup_block_full(self._handle, can_id, self._b8_p, now_ns)

    def lookup_quarantine(self, can_id: int, p5: bytes, now_ns: int) -> IpsLookupResultC:
        self._fill5(p5)
        return self._lib.ips_c11_lookup_quarantine(self._handle, can_id, self._b8_p, now_ns)

    def t1_quarantine_add(self, can_id: int, p5: bytes, expires_ns: int) -> None:
        self._fill5(p5)
        self._lib.ips_c11_t1_quarantine_add(self._handle, can_id, self._b8_p, expires_ns)

    def t1_quarantine_check(self, can_id: int, p5: bytes, now_ns: int) -> bool:
        self._fill5(p5)
        return bool(self._lib.ips_c11_t1_quarantine_check(self._handle, can_id, self._b8_p, now_ns))

    def t1_quarantine_clear_key(self, can_id: int, p5: bytes) -> None:
        self._fill5(p5)
        self._lib.ips_c11_t1_quarantine_clear_key(self._handle, can_id, self._b8_p)

    def t2_insert_allow(
        self, can_id: int, p8: bytes, expires_ns: int, seq: int, uses_left: int, now_ns: int
    ) -> None:
        self._fill5(p8[:5])
        self._b3[0], self._b3[1], self._b3[2] = p8[5], p8[6], p8[7]
        self._lib.ips_c11_t2_insert_allow(
            self._handle, can_id, self._b8_p, self._b3_p, expires_ns, seq, uses_left, now_ns
        )

    def t2_revoke_allow(self, can_id: int, p5: bytes) -> None:
        self._fill5(p5)
        self._lib.ips_c11_t2_revoke_allow(self._handle, can_id, self._b8_p)

    def t2_insert_block_prefix(
        self, can_id: int, p5: bytes, expires_ns: int, seq: int, uses_left: int, now_ns: int
    ) -> None:
        self._fill5(p5)
        self._lib.ips_c11_t2_insert_block_prefix(
            self._handle, can_id, self._b8_p, expires_ns, seq, uses_left, now_ns
        )

    def t2_insert_block_full(
        self, can_id: int, p8: bytes, expires_ns: int, seq: int, uses_left: int, now_ns: int
    ) -> None:
        self._fill8(p8)
        self._lib.ips_c11_t2_insert_block_full(
            self._handle, can_id, self._b8_p, expires_ns, seq, uses_left, now_ns
        )

    def t2_set_quarantine(
        self, can_id: int, p5: bytes, state_code: int, expires_ns: int, seq: int, now_ns: int
    ) -> None:
        self._fill5(p5)
        self._lib.ips_c11_t2_set_quarantine(
            self._handle, can_id, self._b8_p, state_code, expires_ns, seq, now_ns
        )

    def t2_clear_quarantine(self, can_id: int, p5: bytes) -> None:
        self._fill5(p5)
        self._lib.ips_c11_t2_clear_quarantine(self._handle, can_id, self._b8_p)

    def t2_pending_prefix_inc(self, can_id: int, p5: bytes) -> int:
        self._fill5(p5)
        return int(self._lib.ips_c11_t2_pending_prefix_inc(self._handle, can_id, self._b8_p))

    def t2_pending_prefix_dec_and_clear(self, can_id: int, p5: bytes) -> int:
        self._fill5(p5)
        return int(self._lib.ips_c11_t2_pending_prefix_dec_and_clear(self._handle, can_id, self._b8_p))

    def test_bump_uses_generation(self, table_kind: int, can_id: int, p8: bytes) -> None:
        self._fill8(p8)
        self._lib.ips_c11_test_bump_uses_generation(
            self._handle, ctypes.c_int32(table_kind), ctypes.c_uint16(can_id), self._b8_p
        )

    def t2_commit_temporal(self, id_slot: int, frame_seq: int, ts_ns: int, p8: bytes) -> bool:
        self._fill8(p8)
        return bool(self._lib.ips_c11_t2_commit_temporal(self._handle, id_slot, frame_seq, ts_ns, self._b8_p))

    def is_stage2_full(self) -> bool:
        return bool(self._lib.ips_c11_is_stage2_full(self._handle))

    def stage2_in_flight(self) -> int:
        return int(self._lib.ips_c11_stage2_in_flight(self._handle))

    def try_reserve_stage2_slot(self) -> bool:
        return bool(self._lib.ips_c11_try_reserve_stage2_slot(self._handle))

    def release_stage2_slot(self) -> None:
        self._lib.ips_c11_release_stage2_slot(self._handle)

    def test_set_slot_contended(self, table_kind: int, can_id: int, p8: bytes, make_odd: bool) -> None:
        self._fill8(p8)
        self._lib.ips_c11_test_set_slot_contended(
            self._handle, ctypes.c_int32(table_kind), ctypes.c_uint16(can_id), self._b8_p, ctypes.c_int(1 if make_odd else 0)
        )

    def bench_lookups_ns(
        self, can_ids: np.ndarray, payloads_8: np.ndarray, table_kind: int
    ) -> np.ndarray:
        cids = np.ascontiguousarray(can_ids, dtype=np.uint16)
        pays = np.ascontiguousarray(payloads_8, dtype=np.uint8)
        n = len(cids)
        out = np.empty(n, dtype=np.uint64)
        self._lib.ips_c11_bench_lookups_ns(
            self._handle,
            cids.ctypes.data_as(ctypes.POINTER(ctypes.c_uint16)),
            pays.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
            ctypes.c_int32(n),
            ctypes.c_int32(table_kind),
            out.ctypes.data_as(ctypes.POINTER(ctypes.c_uint64)),
        )
        return out


@dataclass(frozen=True)
class ThreeCacheConfig:
    allow_ttl_ns: int = 100_000_000          # 100 ms positive cache TTL
    block_prefix_ttl_ns: int = 25_000_000    # 25 ms short asymmetric negative TTL
    block_full_ttl_ns: int = 25_000_000      # 25 ms short asymmetric 75-bit negative TTL
    quarantine_ttl_ns: int = 5_000_000       # 5 ms max quarantine while Stage 2 runs
    stage2_sim_latency_ns: int = 200_000     # 200 us simulated Stage-2 async latency
    stage2_q_max: int = 64                   # Bounded Stage-2 queue (Fail-Closed when full)
    tau_block_cache_s2: float = -0.02        # High-confidence margin for Cache2_BLOCK_* admission
    strict_quarantine_block: bool = False    # If True, blocks repeat frames during PENDING_SUFFIX_AUDIT
    sim_exec_d4_ns: int = 5_500
    sim_exec_d7_ns: int = 200


# Stage-2 evaluator signature: (can_id, payload_8_bytes) -> (is_anomaly_0_1, signed_decision_score)
# Note: signed_decision_score < 0 means anomaly (same sign convention as sklearn.decision_function)
Stage2EvalFn = Callable[[int, bytes], Tuple[int, float]]


class ThreeCacheShadowPolicy:
    """Step 1c 3-Cache + Quarantine + Bounded Stage-2 Policy (`sim_can_v2` compatible).

    Enforces ALL Step 1c security & concurrency contracts:
      - Phase B1 (D4):
          1. Check `Cache2_BLOCK_PREFIX` -> immediate `BLOCK_D4`.
          2. Check `t1_local_quar` / `Cache1` (`PENDING_SUFFIX_AUDIT`) -> bypasses `Cache2_ALLOW`,
             forces inspection (`SOFT_SUSPECT` or `BLOCK_D4` if queue saturated / strict).
          3. Check `Cache2_ALLOW` -> if hit, saves `expected_suffix_u24` for mandatory Phase B2 audit.
          4. Otherwise run Level 0 (`QuantIsolationForest 5F`) 3-zone check:
             - `d_q8 < tau_hard_q8` -> `BLOCK_D4` (Mode A Hard-Block; D5..D7 aborted on wire!)
             - `tau_hard_q8 <= d_q8 < tau_safe_q8` -> if Stage-2 queue full => `BLOCK_D4` (Fail-Closed);
               else `SOFT_SUSPECT` (Mode B Shadow-Verify).
             - `d_q8 >= tau_safe_q8` -> `ALLOW`.
      - Phase B2 (D7, 38 us window):
          1. Check `Cache2_BLOCK_FULL` (exact 75-bit key!) -> immediate `BLOCK_D7` pre-EOF!
          2. If `Cache2_ALLOW` hit in B1: audit `rx_suffix_u24 != expected_suffix_u24`:
             - Revokes `Cache2_ALLOW` + sets immediate `t1_local_quar` + `PENDING_SUFFIX_AUDIT`!
             - If Stage-2 queue full -> **Fail-Closed `BLOCK_D7` pre-EOF**!
             - Else marks frame for priority Stage-2 dispatch at EOF.
          3. If frame was in `PENDING_SUFFIX_AUDIT` quarantine and Stage-2 queue is full ->
             **Fail-Closed `BLOCK_D7` pre-EOF**!
      - Phase C (EOF):
          - Only frames that finished EOF (full 8 bytes on wire!) can be dispatched to Stage 2
            or commit temporal state (`seq > last_committed_seq`).
    """

    def __init__(
        self,
        qmodel: Optional[Any],
        stage2_eval: Stage2EvalFn,
        tau_hard_q8: int,
        tau_safe_q8: int,
        caches: Optional[IpsCachesC11] = None,
        cfg: Optional[ThreeCacheConfig] = None,
        id_to_slot: Optional[Dict[int, int]] = None,
        override_b1_depth_fn: Optional[Callable[[PhaseB1Info], int]] = None,
    ) -> None:
        self.qmodel = qmodel
        self.stage2_eval = stage2_eval
        self.tau_hard_q8 = int(tau_hard_q8)
        self.tau_safe_q8 = int(tau_safe_q8)
        self.cfg = cfg or ThreeCacheConfig()
        self.caches = caches or IpsCachesC11(stage2_q_max=self.cfg.stage2_q_max)
        self.id_to_slot = id_to_slot or {}
        self.override_b1_depth_fn = override_b1_depth_fn

        self._buf5 = np.empty(5, dtype=np.uint8)
        self._buf5_ptr = self._buf5.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8))

        # Per-frame transient context between B1 -> B2 -> C
        self._cur_allow_hit: bool = False
        self._cur_expected_suffix: int = 0
        self._cur_prefix_flagged_s1: bool = False
        self._cur_in_quarantine: bool = False
        self._cur_suffix_diverged: bool = False

        # Simulated Stage-2 completion min-heap:
        # (complete_ts_ns, seq, can_id, payload_8, prefix_flagged_s1, from_suffix_div, is_anom, s2_score)
        self._s2_heap: List[Tuple[int, int, int, bytes, bool, bool, int, float]] = []
        self._s2_pending_keys: Set[Tuple[int, bytes]] = set()
        self._s2_pending_prefix_cnt: Dict[Tuple[int, bytes], int] = {}

        # Counters
        self.stage2_dispatches = 0
        self.stage2_queue_drops = 0
        self.late_s2_state_skips = 0
        self.allow_hits = 0
        self.block_prefix_hits = 0
        self.block_full_hits = 0
        self.quarantine_hits = 0
        self.suffix_divergences = 0
        self.contended_fail_closed = 0

    def advance_time(self, sim_t_ns: int) -> None:
        """Drain completed Stage-2 verdicts up to `sim_t_ns` (acts as Thread 2 Sole Writer)."""
        while self._s2_heap and self._s2_heap[0][0] <= sim_t_ns:
            done_t, seq, cid, p8, p_flagged, from_sdiv, is_anom, s2_score = heapq.heappop(self._s2_heap)
            self._s2_pending_keys.discard((cid, p8))
            p5 = p8[:5]

            # Only clear quarantine once ALL pending Stage-2 jobs for this prefix have completed!
            pk = (cid, p5)
            rem_p = self._s2_pending_prefix_cnt.get(pk, 1) - 1
            if rem_p <= 0:
                self._s2_pending_prefix_cnt.pop(pk, None)
                self.caches.t2_clear_quarantine(cid, p5)
                self.caches.t1_quarantine_clear_key(cid, p5)
            else:
                self._s2_pending_prefix_cnt[pk] = rem_p

            if is_anom == 0:
                # Benign confirmed by Stage 2 -> populate Cache2_ALLOW bound to suffix + commit temporal
                self.caches.t2_insert_allow(
                    cid, p8, done_t + self.cfg.allow_ttl_ns, seq, 64, done_t
                )
                slot = self.id_to_slot.get(cid, cid & 0x7F)
                if not self.caches.t2_commit_temporal(slot, seq, done_t, p8):
                    self.late_s2_state_skips += 1
            else:
                # Anomaly confirmed by Stage 2 -> enforce anti-poisoning margin
                if s2_score <= self.cfg.tau_block_cache_s2:
                    if p_flagged and not from_sdiv:
                        self.caches.t2_insert_block_prefix(
                            cid, p5, done_t + self.cfg.block_prefix_ttl_ns, seq, 32, done_t
                        )
                    else:
                        # Suffix-only or benign-prefix anomaly -> ONLY 75-bit Cache2_BLOCK_FULL!
                        self.caches.t2_insert_block_full(
                            cid, p8, done_t + self.cfg.block_full_ttl_ns, seq, 32, done_t
                        )

    def _stage2_queue_full(self) -> bool:
        return len(self._s2_heap) >= self.cfg.stage2_q_max

    def _enqueue_stage2(
        self,
        ts_ns: int,
        seq: int,
        cid: int,
        p8: bytes,
        prefix_flagged_s1: bool,
        from_suffix_div: bool,
    ) -> bool:
        key_full = (cid, p8)
        if key_full in self._s2_pending_keys:
            return True  # Deduplicated: already in flight
        if self._stage2_queue_full():
            self.stage2_queue_drops += 1
            return False
        is_anom, s2_score = self.stage2_eval(cid, p8)
        self._s2_pending_keys.add(key_full)
        pk = (cid, p8[:5])
        self._s2_pending_prefix_cnt[pk] = self._s2_pending_prefix_cnt.get(pk, 0) + 1
        self.stage2_dispatches += 1
        heapq.heappush(
            self._s2_heap,
            (
                ts_ns + self.cfg.stage2_sim_latency_ns,
                seq,
                cid,
                p8,
                prefix_flagged_s1,
                from_suffix_div,
                int(is_anom),
                float(s2_score),
            ),
        )
        return True

    def on_phase_a(self, info: PhaseAInfo) -> Optional[PhaseOutcome]:
        return None

    def _eval_l0_depth_q8(self, info: PhaseB1Info) -> int:
        if self.override_b1_depth_fn is not None:
            return int(self.override_b1_depth_fn(info))
        p = info.prefix_5
        b = self._buf5
        b[0], b[1], b[2], b[3], b[4] = p[0], p[1], p[2], p[3], p[4]
        return int(self.qmodel._lib.quant_iforest_depth_sum_q8_one(self.qmodel._handle, self._buf5_ptr))

    def on_phase_b1(self, info: PhaseB1Info) -> PhaseOutcome:
        self._cur_allow_hit = False
        self._cur_expected_suffix = 0
        self._cur_prefix_flagged_s1 = False
        self._cur_in_quarantine = False
        self._cur_suffix_diverged = False

        cid = info.can_id
        p5 = info.prefix_5
        now = info.ts_ns

        # 1. Negative prefix cache (Fail-Closed on hit OR Seqlock read contention!)
        r_bp = self.caches.lookup_block_prefix(cid, p5, now)
        if r_bp.hit:
            self.block_prefix_hits += 1
            return PhaseOutcome(Decision.BLOCK_D4, exec_ns=200, reason="CACHE2_BLOCK_PREFIX")
        if r_bp.contended:
            self.contended_fail_closed += 1
            return PhaseOutcome(Decision.BLOCK_D4, exec_ns=200, reason="CACHE2_BLOCK_PREFIX_CONTENDED_FC")

        # 2. Quarantine check (T1 local immediate quarantine + Cache 1 PENDING_SUFFIX_AUDIT; fail-closed on contention)
        in_local_q = self.caches.t1_quarantine_check(cid, p5, now)
        r_c1 = self.caches.lookup_quarantine(cid, p5, now)
        if in_local_q or r_c1.contended or (r_c1.hit and r_c1.state_code == IPS_C1_PENDING_SUFFIX):
            self.quarantine_hits += 1
            self._cur_in_quarantine = True
            if self.cfg.strict_quarantine_block or self._stage2_queue_full():
                if self._stage2_queue_full():
                    self.stage2_queue_drops += 1
                return PhaseOutcome(Decision.BLOCK_D4, exec_ns=250, reason="QUARANTINE_FAIL_CLOSED")
            return PhaseOutcome(Decision.SOFT_SUSPECT, exec_ns=250, reason="QUARANTINE_OBSERVE")

        # 3. Positive cache (Cache2_ALLOW bound to suffix — MUST be audited at D7!)
        r_al = self.caches.lookup_allow(cid, p5, now)
        if r_al.hit:
            self.allow_hits += 1
            self._cur_allow_hit = True
            self._cur_expected_suffix = int(r_al.suffix_u24)
            return PhaseOutcome(Decision.ALLOW, exec_ns=200, reason="CACHE2_ALLOW_PENDING_D7_AUDIT")

        # 4. Level 0 quantized 3-zone evaluation
        d_q8 = self._eval_l0_depth_q8(info)
        if d_q8 < self.tau_hard_q8:
            self._cur_prefix_flagged_s1 = True
            return PhaseOutcome(Decision.BLOCK_D4, exec_ns=self.cfg.sim_exec_d4_ns, reason="L0_HARD_BLOCK")

        if d_q8 < self.tau_safe_q8:
            self._cur_prefix_flagged_s1 = True
            if self._stage2_queue_full():
                self.stage2_queue_drops += 1
                return PhaseOutcome(
                    Decision.BLOCK_D4,
                    exec_ns=self.cfg.sim_exec_d4_ns,
                    reason="STAGE2_QUEUE_FULL_FAIL_CLOSED",
                    stage2_queue_drop=True,
                )
            return PhaseOutcome(Decision.SOFT_SUSPECT, exec_ns=self.cfg.sim_exec_d4_ns, reason="L0_SOFT_SUSPECT")

        return PhaseOutcome(Decision.ALLOW, exec_ns=self.cfg.sim_exec_d4_ns, reason="L0_ALLOW")

    def on_phase_b2(self, info: PhaseB2Info) -> PhaseOutcome:
        cid = info.can_id
        p8 = info.payload_8
        now = info.ts_ns

        # 1. Exact 75-bit negative full-frame cache (Fail-Closed on hit OR Seqlock read contention!)
        r_bf = self.caches.lookup_block_full(cid, p8, now)
        if r_bf.hit:
            self.block_full_hits += 1
            return PhaseOutcome(Decision.BLOCK_D7, exec_ns=self.cfg.sim_exec_d7_ns, reason="CACHE2_BLOCK_FULL_75B")
        if r_bf.contended:
            self.contended_fail_closed += 1
            return PhaseOutcome(Decision.BLOCK_D7, exec_ns=self.cfg.sim_exec_d7_ns, reason="CACHE2_BLOCK_FULL_CONTENDED_FC")

        # 2. Mandatory O(1) suffix audit if Cache2_ALLOW hit in Phase B1
        if self._cur_allow_hit:
            rx_suf = (p8[5] << 16) | (p8[6] << 8) | p8[7]
            if rx_suf != self._cur_expected_suffix:
                self.suffix_divergences += 1
                self._cur_suffix_diverged = True
                # Immediately revoke Cache2_ALLOW & quarantine prefix P (zero race window!)
                self.caches.t1_quarantine_add(cid, p8[:5], now + self.cfg.quarantine_ttl_ns)
                self.caches.t2_revoke_allow(cid, p8[:5])
                self.caches.t2_set_quarantine(
                    cid, p8[:5], IPS_C1_PENDING_SUFFIX, now + self.cfg.quarantine_ttl_ns, info.frame_seq, now
                )
                # Uniform Fail-Closed if Stage-2 queue saturated on post-D7 divergence path!
                if self._stage2_queue_full():
                    self.stage2_queue_drops += 1
                    return PhaseOutcome(
                        Decision.BLOCK_D7,
                        exec_ns=self.cfg.sim_exec_d7_ns,
                        reason="SUFFIX_DIV_QUEUE_FULL_FAIL_CLOSED",
                        suffix_divergence=True,
                        stage2_queue_drop=True,
                    )
                return PhaseOutcome(
                    Decision.SOFT_SUSPECT,
                    exec_ns=self.cfg.sim_exec_d7_ns,
                    reason="SUFFIX_DIVERGENCE_DISPATCH_S2",
                    suffix_divergence=True,
                )

        # 3. Quarantine re-check at D7 under queue saturation
        if self._cur_in_quarantine and self._stage2_queue_full():
            self.stage2_queue_drops += 1
            return PhaseOutcome(
                Decision.BLOCK_D7,
                exec_ns=self.cfg.sim_exec_d7_ns,
                reason="QUARANTINE_D7_FAIL_CLOSED",
                stage2_queue_drop=True,
            )

        return PhaseOutcome(Decision.ALLOW, exec_ns=self.cfg.sim_exec_d7_ns, reason="B2_PASS")

    def on_phase_c_eof(self, info: PhaseB2Info, final_decision: Decision) -> None:
        cid = info.can_id
        p8 = info.payload_8
        now = info.ts_ns
        seq = info.frame_seq

        if self._cur_suffix_diverged or self._cur_in_quarantine or info.b1_decision == Decision.SOFT_SUSPECT:
            self._enqueue_stage2(
                ts_ns=now,
                seq=seq,
                cid=cid,
                p8=p8,
                prefix_flagged_s1=self._cur_prefix_flagged_s1,
                from_suffix_div=(self._cur_suffix_diverged or self._cur_in_quarantine),
            )
            return

        # Clean direct ALLOW (or validated Cache2_ALLOW matching suffix) -> monotonic temporal commit
        slot = self.id_to_slot.get(cid, cid & 0x7F)
        if not self.caches.t2_commit_temporal(slot, seq, now, p8):
            self.late_s2_state_skips += 1

    def on_wire_abort(self, frame_seq: int, ts_ns: int, can_id: int, aborted_at: str) -> None:
        # Physically faithful: D4 abort never passes D5..D7 to Stage 2
        pass

    def get_policy_counters(self) -> Dict[str, int]:
        return {
            "stage2_dispatches": self.stage2_dispatches,
            "stage2_queue_drops": self.stage2_queue_drops,
            "late_s2_state_skips": self.late_s2_state_skips,
            "allow_hits": self.allow_hits,
            "block_prefix_hits": self.block_prefix_hits,
            "block_full_hits": self.block_full_hits,
            "quarantine_hits": self.quarantine_hits,
        }
