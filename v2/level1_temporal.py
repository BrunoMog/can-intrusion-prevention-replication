"""Level 1 Causal Temporal Engine (Python/ctypes wrapper) & Full Marco 1 Policy (Step 1d).

Combines:
  - Level 0: Quantized `iForest_5F` (`uint8_t` + `Q8.8`, 8B/node)
  - Level 1: 256-byte ID bitmap (Open PnP / Provisioned), unilateral cadence guard `R_dt`,
             and multi-scale causal derivative + EMA score `R_L1` with capped `g_eff`
  - Step 1c: 3 partitioned C11 Cache 2 tables (`ALLOW` + suffix audit, `BLOCK_PREFIX`,
             `BLOCK_FULL` 75-bit exact), `PENDING_SUFFIX_AUDIT` quarantine, bounded Stage-2
             queue (`Fail-Closed` on B1 & B2), and SPSC Triple Buffering
  - Calibration: Strictly chronological empirical quantiles on Bloco 2 with Bonferroni (alpha / m)
"""

from __future__ import annotations

import ctypes
import heapq
import os
import subprocess
from dataclasses import dataclass
from typing import Any, Callable, Dict, List, Optional, Set, Tuple

import numpy as np
from sklearn.ensemble import IsolationForest

from datasets_chrono import ChronoSplit
from ips_caches import (
    IPS_C1_PENDING_SUFFIX,
    IpsCachesC11,
    Stage2EvalFn,
    ThreeCacheConfig,
)
from quant_iforest import QuantIsolationForest
from sim_can_v2 import (
    Decision,
    PhaseAInfo,
    PhaseB1Info,
    PhaseB2Info,
    PhaseOutcome,
)

V2_DIR = os.path.dirname(os.path.abspath(__file__))
_L1_SO = os.path.join(V2_DIR, "liblevel1_temporal.so")
_L1_SRC = os.path.join(V2_DIR, "csrc", "level1_temporal.c")
_L1_HDR = os.path.join(V2_DIR, "csrc", "level1_temporal.h")

L1_ZONE_SAFE = 0
L1_ZONE_SOFT = 1
L1_ZONE_HARD = 2

L1_MODE_OPEN_PNP = 0
L1_MODE_PROVISIONED = 1

_L1_LIB: Optional[ctypes.CDLL] = None


class Level1PhaseAResultC(ctypes.Structure):
    _fields_ = [
        ("id_is_seen", ctypes.c_uint8),
        ("cadence_zone", ctypes.c_uint8),
        ("id_action_zone", ctypes.c_uint8),
        ("g_eff", ctypes.c_uint8),
        ("slot", ctypes.c_int16),
        ("r_dt", ctypes.c_float),
    ]


class Level1PhaseB1ResultC(ctypes.Structure):
    _fields_ = [
        ("l1_zone", ctypes.c_uint8),
        ("warmed_up", ctypes.c_uint8),
        ("r_l1", ctypes.c_float),
        ("r_deriv", ctypes.c_float),
        ("r_ema", ctypes.c_float),
    ]


def _ensure_l1_lib() -> ctypes.CDLL:
    global _L1_LIB
    if _L1_LIB is not None:
        return _L1_LIB
    if (
        not os.path.exists(_L1_SO)
        or os.path.getmtime(_L1_SRC) > os.path.getmtime(_L1_SO)
        or os.path.getmtime(_L1_HDR) > os.path.getmtime(_L1_SO)
    ):
        subprocess.run(["make", "-C", V2_DIR, "liblevel1_temporal.so"], check=True)

    lib = ctypes.CDLL(_L1_SO)
    f32_p = ctypes.POINTER(ctypes.c_float)
    u8_p = ctypes.POINTER(ctypes.c_uint8)
    u16_p = ctypes.POINTER(ctypes.c_uint16)
    u64_p = ctypes.POINTER(ctypes.c_uint64)

    lib.level1_create.argtypes = [ctypes.c_uint8, ctypes.c_uint8, ctypes.c_float, ctypes.c_float]
    lib.level1_create.restype = ctypes.c_void_p

    lib.level1_destroy.argtypes = [ctypes.c_void_p]
    lib.level1_destroy.restype = None

    lib.level1_memory_bytes.argtypes = [ctypes.c_void_p]
    lib.level1_memory_bytes.restype = ctypes.c_size_t

    lib.level1_register_id.argtypes = [
        ctypes.c_void_p, ctypes.c_uint16, ctypes.c_double, ctypes.c_double, f32_p, f32_p
    ]
    lib.level1_register_id.restype = ctypes.c_int32

    lib.level1_set_id_thresholds.argtypes = [
        ctypes.c_void_p, ctypes.c_int32, ctypes.c_float, ctypes.c_float, ctypes.c_float, ctypes.c_float
    ]
    lib.level1_set_id_thresholds.restype = None

    lib.level1_set_global_thresholds.argtypes = [
        ctypes.c_void_p, ctypes.c_float, ctypes.c_float, ctypes.c_float, ctypes.c_float
    ]
    lib.level1_set_global_thresholds.restype = None

    lib.level1_is_id_seen.argtypes = [ctypes.c_void_p, ctypes.c_uint16]
    lib.level1_is_id_seen.restype = ctypes.c_int

    lib.level1_eval_phase_a.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_uint16, ctypes.c_uint64]
    lib.level1_eval_phase_a.restype = Level1PhaseAResultC

    lib.level1_eval_phase_b1.argtypes = [
        ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int16, ctypes.c_uint8, u8_p
    ]
    lib.level1_eval_phase_b1.restype = Level1PhaseB1ResultC

    lib.level1_bench_ns.argtypes = [
        ctypes.c_void_p, ctypes.c_void_p, u16_p, u64_p, u8_p, ctypes.c_int32, u64_p
    ]
    lib.level1_bench_ns.restype = ctypes.c_uint64

    _L1_LIB = lib
    return lib


class Level1TemporalC:
    """Managed ctypes handle to `liblevel1_temporal.so`."""

    def __init__(
        self,
        id_mode: int = L1_MODE_OPEN_PNP,
        g_max: int = 2,
        beta_ema: float = 0.5,
        eps_payload: float = 0.5,
    ) -> None:
        self._lib = _ensure_l1_lib()
        self.id_mode = int(id_mode)
        self.g_max = int(g_max)
        self._handle = self._lib.level1_create(
            ctypes.c_uint8(id_mode),
            ctypes.c_uint8(g_max),
            ctypes.c_float(beta_ema),
            ctypes.c_float(eps_payload),
        )
        if not self._handle:
            raise MemoryError("Failed to allocate Level1Engine")
        self.id_to_slot: Dict[int, int] = {}
        self._b5 = np.zeros(5, dtype=np.uint8)
        self._b5_p = self._b5.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8))

    def __del__(self) -> None:
        h = getattr(self, "_handle", None)
        lib = getattr(self, "_lib", None)
        if h and lib is not None:
            lib.level1_destroy(h)
            self._handle = None

    @property
    def memory_bytes(self) -> int:
        return int(self._lib.level1_memory_bytes(self._handle))

    def register_id(
        self,
        can_id: int,
        mu_dt_ns: float,
        sigma_dt_ns: float,
        sigma_delta: np.ndarray,
        sigma_ema: np.ndarray,
    ) -> int:
        sd = np.ascontiguousarray(sigma_delta, dtype=np.float32)
        se = np.ascontiguousarray(sigma_ema, dtype=np.float32)
        slot = int(
            self._lib.level1_register_id(
                self._handle,
                ctypes.c_uint16(can_id & 0x7FF),
                ctypes.c_double(mu_dt_ns),
                ctypes.c_double(sigma_dt_ns),
                sd.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
                se.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
            )
        )
        if slot >= 0:
            self.id_to_slot[int(can_id & 0x7FF)] = slot
        return slot

    def set_id_thresholds(
        self,
        slot: int,
        tau_dt_soft: float,
        tau_dt_hard: float,
        tau_l1_soft: float,
        tau_l1_hard: float,
    ) -> None:
        self._lib.level1_set_id_thresholds(
            self._handle,
            ctypes.c_int32(slot),
            ctypes.c_float(tau_dt_soft),
            ctypes.c_float(tau_dt_hard),
            ctypes.c_float(tau_l1_soft),
            ctypes.c_float(tau_l1_hard),
        )

    def set_global_thresholds(
        self,
        tau_dt_soft: float,
        tau_dt_hard: float,
        tau_l1_soft: float,
        tau_l1_hard: float,
    ) -> None:
        self._lib.level1_set_global_thresholds(
            self._handle,
            ctypes.c_float(tau_dt_soft),
            ctypes.c_float(tau_dt_hard),
            ctypes.c_float(tau_l1_soft),
            ctypes.c_float(tau_l1_hard),
        )

    def is_id_seen(self, can_id: int) -> bool:
        return bool(self._lib.level1_is_id_seen(self._handle, ctypes.c_uint16(can_id & 0x7FF)))

    def eval_phase_a(self, caches: IpsCachesC11, can_id: int, ts_ns: int) -> Level1PhaseAResultC:
        return self._lib.level1_eval_phase_a(
            self._handle, caches._handle, ctypes.c_uint16(can_id & 0x7FF), ctypes.c_uint64(ts_ns)
        )

    def eval_phase_b1(
        self, caches: IpsCachesC11, slot: int, g_eff: int, p5: bytes
    ) -> Level1PhaseB1ResultC:
        b = self._b5
        b[0], b[1], b[2], b[3], b[4] = p5[0], p5[1], p5[2], p5[3], p5[4]
        return self._lib.level1_eval_phase_b1(
            self._handle, caches._handle, ctypes.c_int16(slot), ctypes.c_uint8(g_eff), self._b5_p
        )

    def bench_ns(
        self,
        caches: IpsCachesC11,
        can_ids: np.ndarray,
        ts_ns: np.ndarray,
        payloads_5: np.ndarray,
    ) -> np.ndarray:
        cids = np.ascontiguousarray(can_ids, dtype=np.uint16)
        ts = np.ascontiguousarray(ts_ns, dtype=np.uint64)
        p5 = np.ascontiguousarray(payloads_5, dtype=np.uint8)
        n = len(cids)
        out = np.empty(n, dtype=np.uint64)
        self._lib.level1_bench_ns(
            self._handle,
            caches._handle,
            cids.ctypes.data_as(ctypes.POINTER(ctypes.c_uint16)),
            ts.ctypes.data_as(ctypes.POINTER(ctypes.c_uint64)),
            p5.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
            ctypes.c_int32(n),
            out.ctypes.data_as(ctypes.POINTER(ctypes.c_uint64)),
        )
        return out


@dataclass
class Marco1CalibratedArtifacts:
    qmodel_l0: QuantIsolationForest
    l1_engine: Level1TemporalC
    tau_l0_hard_q8: int
    tau_l0_safe_q8: int
    bonferroni_alpha_hard_per_det: float
    bonferroni_alpha_soft_per_det: float


def fit_and_calibrate_level0_level1(
    split: ChronoSplit,
    id_mode: int = L1_MODE_OPEN_PNP,
    alpha_hard_total: float = 0.0015,  # Bonferroni m=3 => 0.0005 per detector
    alpha_soft_total: float = 0.06,    # Bonferroni m=3 => 0.02 per detector
    n_estimators: int = 100,
    max_samples: int = 512,
    g_max: int = 2,
) -> Marco1CalibratedArtifacts:
    """Strictly chronological 2-block fit (Bloco 1) + Bonferroni empirical calibration (Bloco 2)."""
    m_detectors = 3.0
    a_hard = alpha_hard_total / m_detectors
    a_soft = alpha_soft_total / m_detectors

    # --- 1. Fit Level 0 (`QuantIsolationForest 5F`) on Bloco 1 ---
    X_tr_5 = (split.train.payload[:, :5] / 255.0).astype(np.float32)
    clf0 = IsolationForest(
        n_estimators=n_estimators,
        max_samples=min(max_samples, len(X_tr_5)),
        contamination="auto",
        random_state=42,
        n_jobs=-1,
    ).fit(X_tr_5)
    qmodel_l0 = QuantIsolationForest(clf0, input_dtype="float32")

    # Calibrate Level 0 thresholds on Bloco 2
    cal_depths, _ = qmodel_l0.eval_batch(split.cal.payload[:, :5])
    tau_l0_hard_q8 = int(np.floor(np.quantile(cal_depths, a_hard)))
    tau_l0_safe_q8 = int(np.floor(np.quantile(cal_depths, a_soft)))
    if tau_l0_safe_q8 <= tau_l0_hard_q8:
        tau_l0_safe_q8 = tau_l0_hard_q8 + 1

    # --- 2. Fit Level 1 per-ID causal scales strictly on Bloco 1 ---
    l1 = Level1TemporalC(id_mode=id_mode, g_max=g_max, beta_ema=0.5, eps_payload=0.5)
    tr_ids = split.train.can_id
    tr_ts = split.train.ts_ns
    tr_p5 = split.train.payload[:, :5].astype(np.float64)

    for cid in sorted(int(x) for x in np.unique(tr_ids)):
        idx = np.flatnonzero(tr_ids == cid)
        if len(idx) < 5:
            # Register in bitmap with uncalibrated defaults (still known ID)
            l1.register_id(cid, 0.0, 0.0, np.ones(5, dtype=np.float32), np.ones(5, dtype=np.float32))
            continue

        ts_id = tr_ts[idx]
        dts = np.diff(ts_id).astype(np.float64)
        # Filter extreme capture pauses (> 5x median) when estimating nominal period
        med_dt = float(np.median(dts)) if len(dts) > 0 else 0.0
        good_dts = dts[(dts >= 0.0) & (dts <= max(5.0 * med_dt, 1_000_000.0))] if med_dt > 0 else dts
        mu_dt = float(np.mean(good_dts)) if len(good_dts) > 0 else med_dt
        sigma_dt = float(np.std(good_dts)) if len(good_dts) > 1 else (0.1 * mu_dt)

        p5_id = tr_p5[idx]
        diffs = np.abs(np.diff(p5_id, axis=0))
        sigma_delta = np.std(diffs, axis=0).astype(np.float32)

        # Simulate causal integer-equivalent EMA (lambda = 1/16) on Bloco 1
        ema = p5_id[0].copy()
        ema_res = np.empty_like(p5_id)
        for k in range(len(p5_id)):
            ema_res[k] = np.abs(p5_id[k] - ema)
            ema = ema + (p5_id[k] - ema) / 16.0
        sigma_ema = np.std(ema_res[2:], axis=0).astype(np.float32) if len(p5_id) > 4 else np.ones(5, dtype=np.float32)

        l1.register_id(cid, mu_dt, sigma_dt, sigma_delta, sigma_ema)

    # --- 3. Causal Replay of Bloco 2 (Held-Out Calibration) to Extract Exact R_dt and R_L1 Quantiles ---
    cal_caches = IpsCachesC11(allow_sets=8, block_prefix_sets=4, block_full_sets=4, c1_quar_sets=4)
    # Warm up cal_caches with the tail of Bloco 1 (last 2000 frames) so Bloco 2 starts in steady state
    warm_start = max(0, len(split.train) - 2000)
    seq_c = 0
    for i in range(warm_start, len(split.train)):
        seq_c += 1
        cid = int(split.train.can_id[i])
        slot = l1.id_to_slot.get(cid, -1)
        if slot >= 0:
            cal_caches.t2_commit_temporal(slot, seq_c, int(split.train.ts_ns[i]), split.train.payload[i].tobytes())

    r_dt_by_slot: Dict[int, List[float]] = {}
    r_l1_by_slot: Dict[int, List[float]] = {}
    all_r_dt: List[float] = []
    all_r_l1: List[float] = []

    for i in range(len(split.cal)):
        seq_c += 1
        cid = int(split.cal.can_id[i])
        ts_i = int(split.cal.ts_ns[i])
        p8 = split.cal.payload[i].tobytes()

        ra = l1.eval_phase_a(cal_caches, cid, ts_i)
        if ra.slot >= 0:
            rb = l1.eval_phase_b1(cal_caches, ra.slot, ra.g_eff, p8[:5])
            if rb.warmed_up:
                r_dt_by_slot.setdefault(ra.slot, []).append(float(ra.r_dt))
                r_l1_by_slot.setdefault(ra.slot, []).append(float(rb.r_l1))
                all_r_dt.append(float(ra.r_dt))
                all_r_l1.append(float(rb.r_l1))
            cal_caches.t2_commit_temporal(ra.slot, seq_c, ts_i, p8)

    g_dt_soft = float(np.quantile(all_r_dt, 1.0 - a_soft)) if all_r_dt else 3.0
    g_dt_hard = float(np.quantile(all_r_dt, 1.0 - a_hard)) * 1.15 + 0.5 if all_r_dt else 6.0
    g_l1_soft = float(np.quantile(all_r_l1, 1.0 - a_soft)) if all_r_l1 else 6.0
    g_l1_hard = float(np.quantile(all_r_l1, 1.0 - a_hard)) * 1.15 + 1.0 if all_r_l1 else 15.0
    l1.set_global_thresholds(g_dt_soft, g_dt_hard, g_l1_soft, g_l1_hard)

    # Set per-ID thresholds for IDs with >= 100 calibration samples (avoiding rare-ID under-estimation)
    for slot in range(len(l1.id_to_slot)):
        dts_s = r_dt_by_slot.get(slot, [])
        l1s_s = r_l1_by_slot.get(slot, [])
        if len(dts_s) >= 100:
            # Add conservative margin on hard threshold to absorb non-exchangeable clock/maneuver jitter
            t_dt_soft = max(2.0, float(np.quantile(dts_s, 1.0 - a_soft)) + 0.25)
            t_dt_hard = max(t_dt_soft + 1.0, float(np.quantile(dts_s, 1.0 - a_hard)) * 1.15 + 0.75)
            t_l1_soft = max(3.0, float(np.quantile(l1s_s, 1.0 - a_soft)) + 0.5)
            t_l1_hard = max(t_l1_soft + 2.0, float(np.quantile(l1s_s, 1.0 - a_hard)) * 1.20 + 2.0)
            l1.set_id_thresholds(slot, t_dt_soft, t_dt_hard, t_l1_soft, t_l1_hard)
        else:
            l1.set_id_thresholds(slot, max(3.0, g_dt_soft), max(6.0, g_dt_hard), max(6.0, g_l1_soft), max(15.0, g_l1_hard))

    return Marco1CalibratedArtifacts(
        qmodel_l0=qmodel_l0,
        l1_engine=l1,
        tau_l0_hard_q8=tau_l0_hard_q8,
        tau_l0_safe_q8=tau_l0_safe_q8,
        bonferroni_alpha_hard_per_det=a_hard,
        bonferroni_alpha_soft_per_det=a_soft,
    )


class Marco1IntegratedPolicy:
    """Complete Marco 1 Policy: Level 0 + Level 1 + 3 Caches + Quarantine + Mode A/B + Stage 2."""

    def __init__(
        self,
        artifacts: Marco1CalibratedArtifacts,
        stage2_eval: Stage2EvalFn,
        caches: Optional[IpsCachesC11] = None,
        cfg: Optional[ThreeCacheConfig] = None,
        sim_exec_l1_ns: int = 150,
    ) -> None:
        self.art = artifacts
        self.q0 = artifacts.qmodel_l0
        self.l1 = artifacts.l1_engine
        self.stage2_eval = stage2_eval
        self.cfg = cfg or ThreeCacheConfig()
        self.caches = caches or IpsCachesC11(stage2_q_max=self.cfg.stage2_q_max)
        self.sim_exec_l1_ns = int(sim_exec_l1_ns)

        self._buf5 = np.empty(5, dtype=np.uint8)
        self._buf5_ptr = self._buf5.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8))

        # Per-frame state across Phase A -> B1 -> B2 -> C
        self._ra: Optional[Level1PhaseAResultC] = None
        self._cur_allow_hit: bool = False
        self._cur_expected_suffix: int = 0
        self._cur_prefix_flagged_s1: bool = False
        self._cur_in_quarantine: bool = False
        self._cur_suffix_diverged: bool = False
        self._cur_cadence_suspect: bool = False

        # Async Stage-2 heap
        self._s2_heap: List[Tuple[int, int, int, bytes, bool, bool, bool, int, float]] = []
        self._s2_pending_keys: Set[Tuple[int, bytes]] = set()

        # Telemetry
        self.stage2_dispatches = 0
        self.stage2_queue_drops = 0
        self.late_s2_state_skips = 0
        self.allow_hits = 0
        self.block_prefix_hits = 0
        self.block_full_hits = 0
        self.quarantine_hits = 0
        self.l1_dt_hard_blocks = 0
        self.l1_payload_hard_blocks = 0
        self.l1_unseen_id_blocks = 0
        self.l0_hard_blocks = 0

    def warmup_from_trace(self, trace_tail_ids: np.ndarray, trace_tail_ts: np.ndarray, trace_tail_pay: np.ndarray) -> None:
        """Warm up temporal Triple Buffers strictly from the tail of Bloco 2 before Bloco 3 starts."""
        for i in range(len(trace_tail_ids)):
            cid = int(trace_tail_ids[i])
            slot = self.l1.id_to_slot.get(cid, -1)
            if slot >= 0:
                self.caches.t2_commit_temporal(slot, i + 1, int(trace_tail_ts[i]), trace_tail_pay[i].tobytes())
        # Shift last_committed_seq? No: simulator starts frame_seq at 1, so we reset seq cleanly via a warmup offset!
        # Actually, pass frame_seq = 0? No, commit requires seq > last_committed_seq (which starts at 0).
        # Let's NOT inflate last_committed_seq above 0 if simulator starts frame_seq at 1!
        # Wait: handled cleanly by passing `seq_offset` inside `on_phase_c_eof`!
        self._seq_offset = len(trace_tail_ids) + 1

    def advance_time(self, sim_t_ns: int) -> None:
        while self._s2_heap and self._s2_heap[0][0] <= sim_t_ns:
            done_t, seq, cid, p8, p_flagged, from_sdiv, from_cad, is_anom, s2_score = heapq.heappop(self._s2_heap)
            self._s2_pending_keys.discard((cid, p8))
            p5 = p8[:5]

            self.caches.t2_clear_quarantine(cid, p5)
            self.caches.t1_quarantine_clear_key(cid, p5)

            if is_anom == 0:
                # Never insert an accelerated-cadence suspect into Cache2_ALLOW
                if not from_cad:
                    self.caches.t2_insert_allow(cid, p8, done_t + self.cfg.allow_ttl_ns, seq, 64, done_t)
                slot = self.l1.id_to_slot.get(cid, -1)
                if slot >= 0 and not self.caches.t2_commit_temporal(slot, seq, done_t, p8):
                    self.late_s2_state_skips += 1
            else:
                if s2_score <= self.cfg.tau_block_cache_s2:
                    if p_flagged and not from_sdiv:
                        self.caches.t2_insert_block_prefix(
                            cid, p5, done_t + self.cfg.block_prefix_ttl_ns, seq, 32, done_t
                        )
                    else:
                        self.caches.t2_insert_block_full(
                            cid, p8, done_t + self.cfg.block_full_ttl_ns, seq, 32, done_t
                        )

    def _stage2_queue_full(self) -> bool:
        return len(self._s2_heap) >= self.cfg.stage2_q_max

    def _enqueue_stage2(
        self, ts_ns: int, seq: int, cid: int, p8: bytes, p_flagged: bool, from_sdiv: bool, from_cad: bool
    ) -> bool:
        key_full = (cid, p8)
        if key_full in self._s2_pending_keys:
            return True
        if self._stage2_queue_full():
            self.stage2_queue_drops += 1
            return False
        is_anom, s2_score = self.stage2_eval(cid, p8)
        self._s2_pending_keys.add(key_full)
        self.stage2_dispatches += 1
        heapq.heappush(
            self._s2_heap,
            (
                ts_ns + self.cfg.stage2_sim_latency_ns,
                seq,
                cid,
                p8,
                p_flagged,
                from_sdiv,
                from_cad,
                int(is_anom),
                float(s2_score),
            ),
        )
        return True

    def on_phase_a(self, info: PhaseAInfo) -> Optional[PhaseOutcome]:
        ra = self.l1.eval_phase_a(self.caches, info.can_id, info.ts_ns)
        self._ra = ra
        # Provisioned Mode: unseen CAN ID blocked immediately at Phase A (< 100 ns!)
        if ra.id_action_zone == L1_ZONE_HARD:
            self.l1_unseen_id_blocks += 1
            return PhaseOutcome(Decision.BLOCK_D4, exec_ns=100, reason="L1_PROVISIONED_UNSEEN_ID")
        return None

    def on_phase_b1(self, info: PhaseB1Info) -> PhaseOutcome:
        self._cur_allow_hit = False
        self._cur_expected_suffix = 0
        self._cur_prefix_flagged_s1 = False
        self._cur_in_quarantine = False
        self._cur_suffix_diverged = False
        self._cur_cadence_suspect = False

        cid = info.can_id
        p5 = info.prefix_5
        now = info.ts_ns
        ra = self._ra or self.l1.eval_phase_a(self.caches, cid, now)

        # 1. Negative prefix cache (fast O(1))
        if self.caches.lookup_block_prefix(cid, p5, now).hit:
            self.block_prefix_hits += 1
            return PhaseOutcome(Decision.BLOCK_D4, exec_ns=200, reason="CACHE2_BLOCK_PREFIX")

        # 2. Cadence Guard R_dt BEFORE Cache2_ALLOW (prevents Replay/DoS bypass via Cache2_ALLOW!)
        if ra.cadence_zone == L1_ZONE_HARD:
            self.l1_dt_hard_blocks += 1
            self._cur_prefix_flagged_s1 = True
            return PhaseOutcome(Decision.BLOCK_D4, exec_ns=self.sim_exec_l1_ns, reason="L1_DT_HARD")

        if ra.cadence_zone == L1_ZONE_SOFT:
            self._cur_cadence_suspect = True
            self._cur_prefix_flagged_s1 = True
            if self._stage2_queue_full():
                self.stage2_queue_drops += 1
                return PhaseOutcome(Decision.BLOCK_D4, exec_ns=self.sim_exec_l1_ns, reason="L1_DT_QUEUE_FAIL_CLOSED")
            return PhaseOutcome(Decision.SOFT_SUSPECT, exec_ns=self.sim_exec_l1_ns, reason="L1_DT_SOFT")

        # 3. Quarantine check (PENDING_SUFFIX_AUDIT)
        in_local_q = self.caches.t1_quarantine_check(cid, p5, now)
        r_c1 = self.caches.lookup_quarantine(cid, p5, now)
        if in_local_q or (r_c1.hit and r_c1.state_code == IPS_C1_PENDING_SUFFIX):
            self.quarantine_hits += 1
            self._cur_in_quarantine = True
            if self.cfg.strict_quarantine_block or self._stage2_queue_full():
                if self._stage2_queue_full():
                    self.stage2_queue_drops += 1
                return PhaseOutcome(Decision.BLOCK_D4, exec_ns=250, reason="QUARANTINE_FAIL_CLOSED")
            return PhaseOutcome(Decision.SOFT_SUSPECT, exec_ns=250, reason="QUARANTINE_OBSERVE")

        # 4. Positive Cache2_ALLOW (only reached when cadence guard is SAFE; audited at D7!)
        r_al = self.caches.lookup_allow(cid, p5, now)
        if r_al.hit:
            self.allow_hits += 1
            self._cur_allow_hit = True
            self._cur_expected_suffix = int(r_al.suffix_u24)
            return PhaseOutcome(Decision.ALLOW, exec_ns=200, reason="CACHE2_ALLOW_PENDING_D7_AUDIT")

        # 5. Orthogonal Fusion: Level 0 (`QuantIsolationForest 5F`) + Level 1 (`R_L1`) + Open-Mode Unseen ID
        b = self._buf5
        b[0], b[1], b[2], b[3], b[4] = p5[0], p5[1], p5[2], p5[3], p5[4]
        d_q8 = int(self.q0._lib.quant_iforest_depth_sum_q8_one(self.q0._handle, self._buf5_ptr))
        if d_q8 < self.art.tau_l0_hard_q8:
            z0 = L1_ZONE_HARD
        elif d_q8 < self.art.tau_l0_safe_q8:
            z0 = L1_ZONE_SOFT
        else:
            z0 = L1_ZONE_SAFE

        rb = self.l1.eval_phase_b1(self.caches, ra.slot, ra.g_eff, p5)
        # Anti-Latch-Up Invariant: stateful payload detector R_L1 NEVER triggers unverified
        # Mode-A HARD_BLOCK (which would freeze last_payload/EMA permanently on a legitimate
        # regime shift). Any R_L1 alert routes to SOFT_SUSPECT for Stage-2 adjudication!
        z1_raw = int(rb.l1_zone) if rb.warmed_up else L1_ZONE_SAFE
        z1 = L1_ZONE_SOFT if z1_raw >= L1_ZONE_SOFT else L1_ZONE_SAFE
        z_unseen = int(ra.id_action_zone)  # SOFT in Open Mode if unseen

        exec_ns = self.cfg.sim_exec_d4_ns + self.sim_exec_l1_ns
        z_max = max(z0, z1, z_unseen)

        if z_max == L1_ZONE_HARD:
            self._cur_prefix_flagged_s1 = True
            self.l0_hard_blocks += 1
            return PhaseOutcome(Decision.BLOCK_D4, exec_ns=exec_ns, reason="L0_HARD")

        if z_max == L1_ZONE_SOFT:
            self._cur_prefix_flagged_s1 = True
            if self._stage2_queue_full():
                self.stage2_queue_drops += 1
                return PhaseOutcome(Decision.BLOCK_D4, exec_ns=exec_ns, reason="S2_QUEUE_FAIL_CLOSED", stage2_queue_drop=True)
            return PhaseOutcome(Decision.SOFT_SUSPECT, exec_ns=exec_ns, reason="MARCO1_SOFT_SUSPECT")

        return PhaseOutcome(Decision.ALLOW, exec_ns=exec_ns, reason="MARCO1_ALLOW")

    def on_phase_b2(self, info: PhaseB2Info) -> PhaseOutcome:
        cid = info.can_id
        p8 = info.payload_8
        now = info.ts_ns
        seq = info.frame_seq + getattr(self, "_seq_offset", 0)

        # 1. Exact 75-bit Cache2_BLOCK_FULL pre-EOF at D7
        if self.caches.lookup_block_full(cid, p8, now).hit:
            self.block_full_hits += 1
            return PhaseOutcome(Decision.BLOCK_D7, exec_ns=self.cfg.sim_exec_d7_ns, reason="CACHE2_BLOCK_FULL_75B")

        # 2. Mandatory Cache2_ALLOW suffix audit at D7
        if self._cur_allow_hit:
            rx_suf = (p8[5] << 16) | (p8[6] << 8) | p8[7]
            if rx_suf != self._cur_expected_suffix:
                self._cur_suffix_diverged = True
                self.caches.t1_quarantine_add(cid, p8[:5], now + self.cfg.quarantine_ttl_ns)
                self.caches.t2_revoke_allow(cid, p8[:5])
                self.caches.t2_set_quarantine(
                    cid, p8[:5], IPS_C1_PENDING_SUFFIX, now + self.cfg.quarantine_ttl_ns, seq, now
                )
                if self._stage2_queue_full():
                    self.stage2_queue_drops += 1
                    return PhaseOutcome(
                        Decision.BLOCK_D7,
                        exec_ns=self.cfg.sim_exec_d7_ns,
                        reason="SUFFIX_DIV_QUEUE_FAIL_CLOSED",
                        suffix_divergence=True,
                        stage2_queue_drop=True,
                    )
                return PhaseOutcome(
                    Decision.SOFT_SUSPECT,
                    exec_ns=self.cfg.sim_exec_d7_ns,
                    reason="SUFFIX_DIVERGENCE_S2",
                    suffix_divergence=True,
                )

        if self._cur_in_quarantine and self._stage2_queue_full():
            self.stage2_queue_drops += 1
            return PhaseOutcome(Decision.BLOCK_D7, exec_ns=self.cfg.sim_exec_d7_ns, reason="QUAR_D7_FAIL_CLOSED")

        return PhaseOutcome(Decision.ALLOW, exec_ns=self.cfg.sim_exec_d7_ns)

    def on_phase_c_eof(self, info: PhaseB2Info, final_decision: Decision) -> None:
        cid = info.can_id
        p8 = info.payload_8
        now = info.ts_ns
        seq = info.frame_seq + getattr(self, "_seq_offset", 0)

        if (
            self._cur_suffix_diverged
            or self._cur_in_quarantine
            or info.b1_decision == Decision.SOFT_SUSPECT
        ):
            self._enqueue_stage2(
                ts_ns=now,
                seq=seq,
                cid=cid,
                p8=p8,
                p_flagged=self._cur_prefix_flagged_s1,
                from_sdiv=(self._cur_suffix_diverged or self._cur_in_quarantine),
                from_cad=self._cur_cadence_suspect,
            )
            return

        slot = self.l1.id_to_slot.get(cid, -1)
        if slot >= 0 and not self.caches.t2_commit_temporal(slot, seq, now, p8):
            self.late_s2_state_skips += 1

    def on_wire_abort(self, frame_seq: int, ts_ns: int, can_id: int, aborted_at: str) -> None:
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
            "l1_dt_hard_blocks": self.l1_dt_hard_blocks,
            "l1_payload_hard_blocks": self.l1_payload_hard_blocks,
            "l1_unseen_id_blocks": self.l1_unseen_id_blocks,
            "l0_hard_blocks": self.l0_hard_blocks,
        }
