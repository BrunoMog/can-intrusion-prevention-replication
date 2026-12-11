"""Marco 3 — Level 3 Cross-ID Micro-Attention & Sparse Linear Engine, Trainer, and Calibrator.

Implements Sections 2 and 3 of `docs/marco3_spec.md` with strict 4-way zero-reuse separation:
  - `B1_fit`  (0..55% Bloco 1): normalization stats, partner graph selection, model training
  - `B1_es`   (55..70% Bloco 1): early stopping, Ridge lambda, partner pruning & Pass-2 re-pruning
  - `B1_gate` (70..90% Bloco 1): TOUCHED ONCE on frozen model for R^2 >= 0.70, circular block-shift
    permutation (`B=2000`, `ceil`-enforced `effective_min_shift_s >= 5.0 s`), and global BH-FDR (`q=0.01`)
  - `B1_cal`  (90..100% Bloco 1): independent robust residual scale `sigma_l3` and quantile floor
  - `Bloco 2`: final chronological threshold calibration `max(Q_B1_cal, Q_Bloco2)` + stationarity check
  - `Bloco 3`: untouched blind test!
"""

from __future__ import annotations

import ctypes
import math
import os
import subprocess
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

from datasets_chrono import CanTrace, ChronoSplit
from level2_predictor import classify_id_byte_regimes_bloco1

V2_DIR = os.path.dirname(os.path.abspath(__file__))
_SO_PATH = os.path.join(V2_DIR, "liblevel3_cross_id.so")
_C_SRC = os.path.join(V2_DIR, "csrc", "level3_cross_id.c")
_C_HDR = os.path.join(V2_DIR, "csrc", "level3_cross_id.h")
_C_CACHES_HDR = os.path.join(V2_DIR, "csrc", "ips_caches_c11.h")

L3_MAX_PARTNERS = 16
L3_ATTN_HEADS = 2
L3_ATTN_DK = 8
L3_KEY_DIM = L3_ATTN_HEADS * L3_ATTN_DK  # 16
L3_OUT_DIM = 5
L3_FIFO_CAP = 16

L3_VAR_ATTN = 0
L3_VAR_ATTN_FIFO = 1
L3_VAR_LINEAR = 2

L3_ZONE_SAFE = 0
L3_ZONE_SOFT = 1

_LIB: Optional[ctypes.CDLL] = None


class L3CausalSnapshotC(ctypes.Structure):
    _fields_ = [
        ("frame_seq", ctypes.c_uint64),
        ("can_id", ctypes.c_uint16),
        ("l3_available", ctypes.c_uint8),
        ("valid_partners_count", ctypes.c_uint8),
        ("pred_l3", ctypes.c_float * L3_OUT_DIM),
        ("r_l3_prefix", ctypes.c_float),
    ]


class L3PhaseAResultC(ctypes.Structure):
    _fields_ = [
        ("l3_available", ctypes.c_uint8),
        ("valid_partners_count", ctypes.c_uint8),
        ("_pad", ctypes.c_uint8 * 2),
        ("pred_l3", ctypes.c_float * L3_OUT_DIM),
    ]


class L3PhaseB1ResultC(ctypes.Structure):
    _fields_ = [
        ("l3_zone", ctypes.c_uint8),
        ("l3_available", ctypes.c_uint8),
        ("valid_partners_count", ctypes.c_uint8),
        ("_pad", ctypes.c_uint8),
        ("r_l3", ctypes.c_float),
        ("snapshot", L3CausalSnapshotC),
    ]


@dataclass(frozen=True)
class ImmutableL3Snapshot:
    """Pure Python immutable mirror of `L3CausalSnapshot` passed to Stage 2."""

    frame_seq: int
    can_id: int
    l3_available: bool
    valid_partners_count: int
    pred_l3: Tuple[float, float, float, float, float]
    r_l3_prefix: float

    @classmethod
    def from_c(cls, c_snap: L3CausalSnapshotC) -> "ImmutableL3Snapshot":
        return cls(
            frame_seq=int(c_snap.frame_seq),
            can_id=int(c_snap.can_id),
            l3_available=bool(c_snap.l3_available),
            valid_partners_count=int(c_snap.valid_partners_count),
            pred_l3=(
                float(c_snap.pred_l3[0]),
                float(c_snap.pred_l3[1]),
                float(c_snap.pred_l3[2]),
                float(c_snap.pred_l3[3]),
                float(c_snap.pred_l3[4]),
            ),
            r_l3_prefix=float(c_snap.r_l3_prefix),
        )


def _ensure_l3_lib() -> ctypes.CDLL:
    global _LIB
    if _LIB is not None:
        return _LIB
    if (
        not os.path.exists(_SO_PATH)
        or os.path.getmtime(_C_SRC) > os.path.getmtime(_SO_PATH)
        or os.path.getmtime(_C_HDR) > os.path.getmtime(_SO_PATH)
        or os.path.getmtime(_C_CACHES_HDR) > os.path.getmtime(_SO_PATH)
    ):
        subprocess.run(["make", "-C", V2_DIR, "liblevel3_cross_id.so"], check=True)

    lib = ctypes.CDLL(_SO_PATH)
    f32_p = ctypes.POINTER(ctypes.c_float)
    u8_p = ctypes.POINTER(ctypes.c_uint8)
    i16_p = ctypes.POINTER(ctypes.c_int16)
    u16_p = ctypes.POINTER(ctypes.c_uint16)
    u64_p = ctypes.POINTER(ctypes.c_uint64)

    lib.level3_create.argtypes = [ctypes.c_uint8, ctypes.c_uint32, ctypes.c_float]
    lib.level3_create.restype = ctypes.c_void_p

    lib.level3_destroy.argtypes = [ctypes.c_void_p]
    lib.level3_destroy.restype = None

    lib.level3_reset_state.argtypes = [ctypes.c_void_p]
    lib.level3_reset_state.restype = None

    lib.level3_memory_bytes.argtypes = [ctypes.c_void_p]
    lib.level3_memory_bytes.restype = ctypes.c_size_t

    lib.level3_active_weights_bytes.argtypes = [ctypes.c_void_p]
    lib.level3_active_weights_bytes.restype = ctypes.c_size_t

    lib.level3_set_slot_stats.argtypes = [
        ctypes.c_void_p, ctypes.c_int32, f32_p, f32_p, ctypes.c_uint64,
    ]
    lib.level3_set_slot_stats.restype = None

    lib.level3_set_shared_key.argtypes = [ctypes.c_void_p, f32_p, f32_p]
    lib.level3_set_shared_key.restype = None

    lib.level3_set_id_cal.argtypes = [
        ctypes.c_void_p, ctypes.c_int32, f32_p, ctypes.c_float, ctypes.c_float, ctypes.c_uint8,
    ]
    lib.level3_set_id_cal.restype = None

    lib.level3_set_attn_weights.argtypes = [
        ctypes.c_void_p, ctypes.c_int32, u16_p, ctypes.c_uint8,
        f32_p, f32_p, f32_p, f32_p, f32_p, f32_p,
    ]
    lib.level3_set_attn_weights.restype = ctypes.c_int32

    lib.level3_set_linear_weights.argtypes = [
        ctypes.c_void_p, ctypes.c_int32, u16_p, ctypes.c_uint8, f32_p, f32_p,
    ]
    lib.level3_set_linear_weights.restype = ctypes.c_int32

    lib.level3_t2_commit_kv.argtypes = [
        ctypes.c_void_p, ctypes.c_int32, ctypes.c_uint64, ctypes.c_uint64, u8_p, ctypes.c_uint8,
    ]
    lib.level3_t2_commit_kv.restype = ctypes.c_int

    lib.level3_t2_set_suspect_mask.argtypes = [ctypes.c_void_p, ctypes.c_int32, ctypes.c_uint8]
    lib.level3_t2_set_suspect_mask.restype = None

    lib.level3_t1_set_local_suspect.argtypes = [ctypes.c_void_p, ctypes.c_int32, ctypes.c_uint64]
    lib.level3_t1_set_local_suspect.restype = None

    lib.level3_eval_phase_a.argtypes = [
        ctypes.c_void_p, ctypes.c_int32, ctypes.c_uint64, ctypes.c_uint64,
    ]
    lib.level3_eval_phase_a.restype = L3PhaseAResultC

    lib.level3_eval_phase_b1.argtypes = [
        ctypes.c_void_p, ctypes.c_int32, ctypes.c_uint16, ctypes.c_uint64,
        u8_p, ctypes.POINTER(L3PhaseAResultC),
    ]
    lib.level3_eval_phase_b1.restype = L3PhaseB1ResultC

    lib.level3_bench_phase_a_ns.argtypes = [
        ctypes.c_void_p, i16_p, u64_p, u64_p, ctypes.c_int32, u64_p,
    ]
    lib.level3_bench_phase_a_ns.restype = ctypes.c_uint64

    lib.level3_bench_phase_b1_ns.argtypes = [
        ctypes.c_void_p, i16_p, u16_p, u64_p, u64_p, u8_p, ctypes.c_int32, u64_p,
    ]
    lib.level3_bench_phase_b1_ns.restype = ctypes.c_uint64

    lib.level3_bench_phase_c_ns.argtypes = [
        ctypes.c_void_p, i16_p, u64_p, u64_p, u8_p, ctypes.c_int32, u64_p,
    ]
    lib.level3_bench_phase_c_ns.restype = ctypes.c_uint64

    _LIB = lib
    return lib


class Level3CrossIdC:
    """Managed ctypes wrapper around ISO C11 `Level3Engine`."""

    def __init__(
        self,
        variant: int = L3_VAR_ATTN,
        max_calibrated: int = 32,
        eps_res: float = 0.5,
    ) -> None:
        self._lib = _ensure_l3_lib()
        self.variant = int(variant)
        self.max_calibrated = max(1, int(max_calibrated))
        self.eps_res = float(eps_res)
        self._handle = self._lib.level3_create(
            ctypes.c_uint8(self.variant),
            ctypes.c_uint32(self.max_calibrated),
            ctypes.c_float(self.eps_res),
        )
        if not self._handle:
            raise MemoryError("level3_create failed")

        self._b8 = np.zeros(8, dtype=np.uint8)
        self._b8_p = self._b8.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8))
        self._b5 = np.zeros(5, dtype=np.uint8)
        self._b5_p = self._b5.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8))

        # Python read-only mirrors for fast metadata lookup (never used for KV state!)
        self.calibrated_slots: Dict[int, Dict[str, Any]] = {}
        self.slot_mu_dt_ns: Dict[int, float] = {}
        self.id_to_slot: Dict[int, int] = {}

    def __del__(self) -> None:
        h = getattr(self, "_handle", None)
        lib = getattr(self, "_lib", None)
        if h and lib is not None:
            lib.level3_destroy(h)
            self._handle = None

    @property
    def memory_bytes(self) -> int:
        return int(self._lib.level3_memory_bytes(self._handle))

    @property
    def active_weights_bytes(self) -> int:
        return int(self._lib.level3_active_weights_bytes(self._handle))

    @property
    def num_calibrated(self) -> int:
        return len(self.calibrated_slots)

    def reset_state(self) -> None:
        self._lib.level3_reset_state(self._handle)

    def set_slot_stats(
        self, slot: int, mu: np.ndarray, inv_std: np.ndarray, t_max_ns: int
    ) -> None:
        m = np.ascontiguousarray(mu, dtype=np.float32)
        s = np.ascontiguousarray(inv_std, dtype=np.float32)
        self._lib.level3_set_slot_stats(
            self._handle,
            int(slot),
            m.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
            s.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
            ctypes.c_uint64(int(t_max_ns)),
        )

    def set_shared_key(self, W_K: np.ndarray, b_K: np.ndarray) -> None:
        w = np.ascontiguousarray(W_K, dtype=np.float32)
        b = np.ascontiguousarray(b_K, dtype=np.float32)
        assert w.shape == (L3_KEY_DIM, 8) and b.shape == (L3_KEY_DIM,)
        self._lib.level3_set_shared_key(
            self._handle,
            w.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
            b.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
        )

    def set_id_cal(
        self,
        slot: int,
        sigma_l3: np.ndarray,
        tau_l3_soft: float,
        tau_l3_s2: float,
        l3_active_mask: int,
    ) -> None:
        sg = np.ascontiguousarray(sigma_l3, dtype=np.float32)
        assert sg.shape == (L3_OUT_DIM,)
        self._lib.level3_set_id_cal(
            self._handle,
            int(slot),
            sg.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
            ctypes.c_float(float(tau_l3_soft)),
            ctypes.c_float(float(tau_l3_s2)),
            ctypes.c_uint8(int(l3_active_mask) & 0x1F),
        )
        if int(l3_active_mask) & 0x1F:
            self.calibrated_slots[int(slot)] = {
                "sigma_l3": sg.copy(),
                "tau_l3_soft": float(tau_l3_soft),
                "tau_l3_s2": float(tau_l3_s2),
                "l3_active_mask": int(l3_active_mask) & 0x1F,
            }
        else:
            self.calibrated_slots.pop(int(slot), None)

    def set_attn_weights(
        self,
        slot: int,
        partner_slots: List[int],
        q: np.ndarray,
        a_bias: np.ndarray,
        gamma: np.ndarray,
        head_gate: np.ndarray,
        W_V: np.ndarray,
        b_V: np.ndarray,
    ) -> int:
        np_cnt = len(partner_slots)
        assert np_cnt <= L3_MAX_PARTNERS
        ps = np.zeros(L3_MAX_PARTNERS, dtype=np.uint16)
        if np_cnt > 0:
            ps[:np_cnt] = np.asarray(partner_slots, dtype=np.uint16)
        q_c = np.ascontiguousarray(q, dtype=np.float32)
        ab_c = np.ascontiguousarray(a_bias, dtype=np.float32)
        g_c = np.ascontiguousarray(gamma, dtype=np.float32)
        hg_c = np.ascontiguousarray(head_gate, dtype=np.float32)
        wv_c = np.ascontiguousarray(W_V, dtype=np.float32)
        bv_c = np.ascontiguousarray(b_V, dtype=np.float32)
        assert q_c.shape == (L3_ATTN_HEADS, L3_ATTN_DK)
        assert ab_c.shape == (L3_ATTN_HEADS, L3_MAX_PARTNERS)
        assert g_c.shape == (L3_ATTN_HEADS,)
        assert hg_c.shape == (L3_OUT_DIM,)
        assert wv_c.shape == (L3_MAX_PARTNERS, L3_OUT_DIM, 8)
        assert bv_c.shape == (L3_MAX_PARTNERS, L3_OUT_DIM)
        idx = int(
            self._lib.level3_set_attn_weights(
                self._handle,
                int(slot),
                ps.ctypes.data_as(ctypes.POINTER(ctypes.c_uint16)),
                ctypes.c_uint8(np_cnt),
                q_c.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
                ab_c.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
                g_c.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
                hg_c.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
                wv_c.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
                bv_c.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
            )
        )
        if idx < 0:
            raise RuntimeError(f"level3_set_attn_weights failed for slot={slot}")
        return idx

    def set_linear_weights(
        self,
        slot: int,
        partner_slots: List[int],
        W: np.ndarray,
        b: np.ndarray,
    ) -> int:
        np_cnt = len(partner_slots)
        assert np_cnt <= L3_MAX_PARTNERS
        ps = np.zeros(L3_MAX_PARTNERS, dtype=np.uint16)
        if np_cnt > 0:
            ps[:np_cnt] = np.asarray(partner_slots, dtype=np.uint16)
        w_c = np.ascontiguousarray(W, dtype=np.float32)
        b_c = np.ascontiguousarray(b, dtype=np.float32)
        assert w_c.shape == (L3_OUT_DIM, L3_MAX_PARTNERS * 8)
        assert b_c.shape == (L3_OUT_DIM,)
        idx = int(
            self._lib.level3_set_linear_weights(
                self._handle,
                int(slot),
                ps.ctypes.data_as(ctypes.POINTER(ctypes.c_uint16)),
                ctypes.c_uint8(np_cnt),
                w_c.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
                b_c.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
            )
        )
        if idx < 0:
            raise RuntimeError(f"level3_set_linear_weights failed for slot={slot}")
        return idx

    def t2_commit_kv(
        self,
        slot: int,
        frame_seq: int,
        ts_ns: int,
        payload_8: bytes,
        clear_suspect: bool = True,
    ) -> bool:
        b = self._b8
        b[0], b[1], b[2], b[3], b[4], b[5], b[6], b[7] = (
            payload_8[0], payload_8[1], payload_8[2], payload_8[3],
            payload_8[4], payload_8[5], payload_8[6], payload_8[7],
        )
        return bool(
            self._lib.level3_t2_commit_kv(
                self._handle,
                int(slot),
                ctypes.c_uint64(int(frame_seq)),
                ctypes.c_uint64(int(ts_ns)),
                self._b8_p,
                ctypes.c_uint8(1 if clear_suspect else 0),
            )
        )

    def t2_set_suspect_mask(self, slot: int, masked: bool) -> None:
        self._lib.level3_t2_set_suspect_mask(
            self._handle, int(slot), ctypes.c_uint8(1 if masked else 0)
        )

    def t1_set_local_suspect(self, slot: int, until_ns: int) -> None:
        self._lib.level3_t1_set_local_suspect(
            self._handle, int(slot), ctypes.c_uint64(int(until_ns))
        )

    def eval_phase_a(self, slot: int, seq_t: int, ts_ns: int) -> L3PhaseAResultC:
        return self._lib.level3_eval_phase_a(
            self._handle, int(slot), ctypes.c_uint64(int(seq_t)), ctypes.c_uint64(int(ts_ns))
        )

    def eval_phase_b1(
        self,
        slot: int,
        can_id: int,
        seq_t: int,
        prefix_5: bytes,
        phase_a_res: L3PhaseAResultC,
    ) -> L3PhaseB1ResultC:
        b = self._b5
        b[0], b[1], b[2], b[3], b[4] = (
            prefix_5[0], prefix_5[1], prefix_5[2], prefix_5[3], prefix_5[4]
        )
        return self._lib.level3_eval_phase_b1(
            self._handle,
            int(slot),
            ctypes.c_uint16(int(can_id)),
            ctypes.c_uint64(int(seq_t)),
            self._b5_p,
            ctypes.byref(phase_a_res),
        )

    def bench_phase_a_ns(
        self, slots: np.ndarray, seqs: np.ndarray, ts_ns: np.ndarray
    ) -> np.ndarray:
        n = len(slots)
        sl = np.ascontiguousarray(slots, dtype=np.int16)
        sq = np.ascontiguousarray(seqs, dtype=np.uint64)
        ts = np.ascontiguousarray(ts_ns, dtype=np.uint64)
        out = np.empty(n, dtype=np.uint64)
        self._lib.level3_bench_phase_a_ns(
            self._handle,
            sl.ctypes.data_as(ctypes.POINTER(ctypes.c_int16)),
            sq.ctypes.data_as(ctypes.POINTER(ctypes.c_uint64)),
            ts.ctypes.data_as(ctypes.POINTER(ctypes.c_uint64)),
            ctypes.c_int32(n),
            out.ctypes.data_as(ctypes.POINTER(ctypes.c_uint64)),
        )
        return out

    def bench_phase_b1_ns(
        self,
        slots: np.ndarray,
        can_ids: np.ndarray,
        seqs: np.ndarray,
        ts_ns: np.ndarray,
        prefixes_5: np.ndarray,
    ) -> np.ndarray:
        n = len(slots)
        sl = np.ascontiguousarray(slots, dtype=np.int16)
        ci = np.ascontiguousarray(can_ids, dtype=np.uint16)
        sq = np.ascontiguousarray(seqs, dtype=np.uint64)
        ts = np.ascontiguousarray(ts_ns, dtype=np.uint64)
        p5 = np.ascontiguousarray(prefixes_5, dtype=np.uint8)
        out = np.empty(n, dtype=np.uint64)
        self._lib.level3_bench_phase_b1_ns(
            self._handle,
            sl.ctypes.data_as(ctypes.POINTER(ctypes.c_int16)),
            ci.ctypes.data_as(ctypes.POINTER(ctypes.c_uint16)),
            sq.ctypes.data_as(ctypes.POINTER(ctypes.c_uint64)),
            ts.ctypes.data_as(ctypes.POINTER(ctypes.c_uint64)),
            p5.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
            ctypes.c_int32(n),
            out.ctypes.data_as(ctypes.POINTER(ctypes.c_uint64)),
        )
        return out

    def bench_phase_c_ns(
        self,
        slots: np.ndarray,
        seqs: np.ndarray,
        ts_ns: np.ndarray,
        payloads_8: np.ndarray,
    ) -> np.ndarray:
        n = len(slots)
        sl = np.ascontiguousarray(slots, dtype=np.int16)
        sq = np.ascontiguousarray(seqs, dtype=np.uint64)
        ts = np.ascontiguousarray(ts_ns, dtype=np.uint64)
        p8 = np.ascontiguousarray(payloads_8, dtype=np.uint8)
        out = np.empty(n, dtype=np.uint64)
        self._lib.level3_bench_phase_c_ns(
            self._handle,
            sl.ctypes.data_as(ctypes.POINTER(ctypes.c_int16)),
            sq.ctypes.data_as(ctypes.POINTER(ctypes.c_uint64)),
            ts.ctypes.data_as(ctypes.POINTER(ctypes.c_uint64)),
            p8.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
            ctypes.c_int32(n),
            out.ctypes.data_as(ctypes.POINTER(ctypes.c_uint64)),
        )
        return out


# ==============================================================================
# Strict 3-Way Bloco 1 Partitioning, Permutation Control & Causal Snapshots
# ==============================================================================


def split_bloco1_three_way(train_trace: CanTrace) -> Tuple[CanTrace, CanTrace, CanTrace]:
    """Legacy 3-way split kept for compatibility; production L3 uses `split_bloco1_four_way`."""
    n = len(train_trace)
    i1 = int(n * 0.60)
    i2 = int(n * 0.80)
    b1_fit = train_trace.slice(0, i1, "_b1_fit")
    b1_sel = train_trace.slice(i1, i2, "_b1_select")
    b1_cal = train_trace.slice(i2, n, "_b1_cal")
    assert int(b1_fit.ts_ns[-1]) <= int(b1_sel.ts_ns[0])
    assert int(b1_sel.ts_ns[-1]) <= int(b1_cal.ts_ns[0])
    return b1_fit, b1_sel, b1_cal


def split_bloco1_four_way(
    train_trace: CanTrace,
) -> Tuple[CanTrace, CanTrace, CanTrace, CanTrace]:
    """Chronologically partition Bloco 1 into 4 strictly disjoint slices (ZERO selection/gate reuse!):

    - `B1_fit  (55%)`: model fitting, slot stats, initial partner graph
    - `B1_es   (15%)`: early stopping, Ridge lambda selection, partner pruning & Pass-2 re-pruning
    - `B1_gate (20%)`: TOUCHED STRICTLY ONCE on the frozen model for R^2, circular block-shift
                       (>= 5.0 s), and global Benjamini-Hochberg FDR (q = 0.01) -> `l3_active_mask`
    - `B1_cal  (10%)`: TOUCHED STRICTLY ONCE for `sigma_L3`, `tau_L3_soft`, `tau_L3_s2` (+ Bloco 2)
    """
    n = len(train_trace)
    i1 = int(n * 0.55)
    i2 = int(n * 0.70)
    i3 = int(n * 0.90)
    b1_fit = train_trace.slice(0, i1, "_b1_fit")
    b1_es = train_trace.slice(i1, i2, "_b1_es")
    b1_gate = train_trace.slice(i2, i3, "_b1_gate")
    b1_cal = train_trace.slice(i3, n, "_b1_cal")
    assert int(b1_fit.ts_ns[-1]) <= int(b1_es.ts_ns[0])
    assert int(b1_es.ts_ns[-1]) <= int(b1_gate.ts_ns[0])
    assert int(b1_gate.ts_ns[-1]) <= int(b1_cal.ts_ns[0])
    return b1_fit, b1_es, b1_gate, b1_cal


def circular_block_shift_test(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    ts_ns: np.ndarray,
    n_perm: int = 2000,
    min_shift_s: float = 5.0,
    seed: int = 42,
) -> Tuple[float, float, float, bool]:
    """Circular block-shift permutation test preserving temporal autocorrelation.

    Uses exact DFT circular cross-correlation (`O(n log n)`) to evaluate `n_perm` circular shifts
    in `[min_shift, n - min_shift)`.

    Returns `(r2_obs, p_block, effective_min_shift_s, min_shift_satisfied)` where:
      - `p_block = (1 + #{R2_perm >= R2_obs}) / (n_perm + 1)`
      - `effective_min_shift_s = (min_shift * dt_med_ns) * 1e-9`
      - `min_shift_satisfied = (shift_frames <= n // 4)` (True iff requested `min_shift_s` was NOT clamped!)
    """
    y = np.asarray(y_true, dtype=np.float64)
    yp = np.asarray(y_pred, dtype=np.float64)
    n = len(y)
    if n < 20:
        return -99.0, 1.0, 0.0, False
    ss_tot = float(np.sum((y - y.mean()) ** 2))
    if ss_tot < 1e-9:
        return -99.0, 1.0, 0.0, False
    r2_obs = 1.0 - float(np.sum((y - yp) ** 2)) / ss_tot

    dt_med_ns = float(np.median(np.diff(ts_ns))) if len(ts_ns) > 1 else 20_000_000.0
    dt_med_ns = max(dt_med_ns, 1_000_000.0)
    # Use math.ceil so `shift_frames * dt_med_ns` strictly guarantees `>= min_shift_s` even for
    # non-integer cadences (e.g., 12.49 ms), and verify the post-clamp effective duration directly.
    shift_frames = max(1, int(math.ceil((min_shift_s * 1e9) / dt_med_ns)))
    min_shift = max(1, min(shift_frames, n // 4))
    hi_shift = max(min_shift + 1, n - min_shift)
    effective_min_shift_s = float(min_shift * dt_med_ns) * 1e-9
    min_shift_satisfied = bool(
        (shift_frames <= (n // 4)) and (effective_min_shift_s >= float(min_shift_s) - 1e-12)
    )

    # Exact circular cross-correlation: cc[s] = dot(y, np.roll(yp, s))
    # Since ||y||^2 and ||roll(yp, s)||^2 are shift-invariant, R2_perm >= R2_obs <=> cc[s] >= cc[0]
    cc = np.fft.irfft(np.fft.rfft(y) * np.conj(np.fft.rfft(yp)), n=n)
    obs_dot = float(np.dot(y, yp))

    rng = np.random.default_rng(seed)
    shifts = rng.integers(min_shift, hi_shift, size=n_perm)
    ge_cnt = int(np.sum(cc[shifts] >= (obs_dot - 1e-9)))
    p_val = float(1 + ge_cnt) / float(n_perm + 1)
    return r2_obs, p_val, effective_min_shift_s, min_shift_satisfied


def circular_block_shift_pvalue(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    ts_ns: np.ndarray,
    n_perm: int = 200,
    min_shift_s: float = 5.0,
    seed: int = 42,
) -> Tuple[float, float]:
    """Compatibility wrapper returning `(r2_obs, p_block)`."""
    r2_obs, p_val, _eff_s, _ok = circular_block_shift_test(
        y_true, y_pred, ts_ns, n_perm=n_perm, min_shift_s=min_shift_s, seed=seed
    )
    return r2_obs, p_val


def benjamini_hochberg_fdr(pvals: List[float], q: float = 0.01) -> Tuple[List[bool], List[float]]:
    """Global Benjamini-Hochberg FDR control across all `m` tested hypotheses at level `q`.

    Returns `(rejected_flags, q_values_adjusted)` preserving input order.
    """
    m = len(pvals)
    if m == 0:
        return [], []
    order = np.argsort(np.asarray(pvals, dtype=np.float64))
    p_sorted = np.asarray(pvals, dtype=np.float64)[order]
    ranks = np.arange(1, m + 1, dtype=np.float64)
    # Step-up adjusted q-values (monotone non-decreasing)
    q_sorted = np.minimum.accumulate((p_sorted * float(m) / ranks)[::-1])[::-1]
    q_sorted = np.clip(q_sorted, 0.0, 1.0)
    passed = p_sorted <= (ranks / float(m)) * float(q)
    max_k = int(np.max(np.flatnonzero(passed))) if np.any(passed) else -1
    rej_sorted = np.zeros(m, dtype=bool)
    if max_k >= 0:
        rej_sorted[: max_k + 1] = True
    rej_out = [False] * m
    q_out = [1.0] * m
    for pos, orig_idx in enumerate(order):
        rej_out[int(orig_idx)] = bool(rej_sorted[pos])
        q_out[int(orig_idx)] = float(q_sorted[pos])
    return rej_out, q_out


def _softplus(x: np.ndarray) -> np.ndarray:
    return np.log1p(np.exp(-np.abs(x))) + np.maximum(x, 0.0)


def _sigmoid(x: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-np.clip(x, -30.0, 30.0)))


def _robust_sigma_l3(abs_err: np.ndarray) -> np.ndarray:
    """Robust per-byte residual scale on B1_cal: max(1.4826*MAD, 0.5*Q95, 0.5)."""
    med = np.median(abs_err, axis=0)
    mad = np.median(np.abs(abs_err - med[None, :]), axis=0)
    q95 = np.quantile(abs_err, 0.95, axis=0)
    return np.maximum(np.maximum(1.4826 * mad, 0.5 * q95), 0.5).astype(np.float32)


@dataclass
class CrossIdContextData:
    """Offline B1_fit partner graph, normalization stats, and strictly causal snapshot tensors."""

    id_to_slot: Dict[int, int]
    slot_to_id: Dict[int, int]
    slot_mu: Dict[int, np.ndarray]
    slot_inv_std: Dict[int, np.ndarray]
    slot_mu_dt_ns: Dict[int, float]
    slot_t_max_ns: Dict[int, int]
    candidate_targets: Dict[int, List[int]]   # slot -> list of active candidate prefix bytes [0..4]
    partner_slots: Dict[int, List[int]]       # target_slot -> list of <= 16 partner slots
    # Per-split causal tensors for each candidate target slot:
    # split_key in {"fit", "es", "gate", "cal", "bloco2"} ->
    #   slot -> dict(X=(N, K, 8), M=(N, K), A_ms=(N, K), Y=(N, 5), ts=(N,))
    tensors: Dict[str, Dict[int, Dict[str, np.ndarray]]] = field(default_factory=dict)


def build_cross_id_context(
    split: ChronoSplit,
    id_to_slot: Dict[int, int],
    max_partners: int = L3_MAX_PARTNERS,
    min_id_frames_fit: int = 100,
    max_samples_per_target_split: int = 4000,
) -> CrossIdContextData:
    """Build strictly causal partner graph and normalized tensors across B1_fit/es/gate/cal/Bloco2."""
    b1_fit, b1_es, b1_gate, b1_cal = split_bloco1_four_way(split.train)
    slot_to_id = {sl: cid for cid, sl in id_to_slot.items()}

    # 1. Compute per-slot normalization stats & T_max strictly on B1_fit
    slot_mu: Dict[int, np.ndarray] = {}
    slot_inv_std: Dict[int, np.ndarray] = {}
    slot_mu_dt_ns: Dict[int, float] = {}
    slot_t_max_ns: Dict[int, int] = {}
    active_slots: List[int] = []

    for cid, sl in sorted(id_to_slot.items(), key=lambda z: z[1]):
        m = b1_fit.can_id == cid
        cnt = int(np.sum(m))
        if cnt < min_id_frames_fit:
            continue
        active_slots.append(sl)
        p = b1_fit.payload[m].astype(np.float64)
        mu = p.mean(axis=0).astype(np.float32)
        sd = np.maximum(p.std(axis=0), 1.0).astype(np.float32)
        slot_mu[sl] = mu
        slot_inv_std[sl] = (1.0 / sd).astype(np.float32)

        ts_id = b1_fit.ts_ns[m]
        med_dt = float(np.median(np.diff(ts_id))) if len(ts_id) > 1 else 20_000_000.0
        slot_mu_dt_ns[sl] = max(med_dt, 1_000_000.0)
        t_max = int(np.clip(5.0 * slot_mu_dt_ns[sl], 100_000_000.0, 1_000_000_000.0))
        slot_t_max_ns[sl] = t_max

    # 2. Identify candidate target prefix bytes on B1_fit (SMOOTH / WRAP, span>=10, std>=2)
    masks_map = classify_id_byte_regimes_bloco1(b1_fit, id_to_slot, min_samples=80)
    candidate_targets: Dict[int, List[int]] = {}
    active_partner_bytes: Dict[int, List[int]] = {}

    for sl in active_slots:
        cid = slot_to_id[sl]
        am, _wm = masks_map.get(sl, (0, 0))
        p = b1_fit.payload[b1_fit.can_id == cid].astype(np.float64)
        t_bytes: List[int] = []
        p_bytes: List[int] = []
        for b in range(8):
            if not (am & (1 << b)):
                continue
            sp_b = float(p[:, b].max() - p[:, b].min())
            sd_b = float(p[:, b].std())
            if b < 5 and sp_b >= 6.0 and sd_b >= 1.5:
                t_bytes.append(b)
            if sd_b >= 1.0:
                p_bytes.append(b)
        if t_bytes:
            candidate_targets[sl] = t_bytes
        if p_bytes:
            active_partner_bytes[sl] = p_bytes

    if not candidate_targets or len(active_slots) < 2:
        return CrossIdContextData(
            id_to_slot=dict(id_to_slot),
            slot_to_id=slot_to_id,
            slot_mu=slot_mu,
            slot_inv_std=slot_inv_std,
            slot_mu_dt_ns=slot_mu_dt_ns,
            slot_t_max_ns=slot_t_max_ns,
            candidate_targets={},
            partner_slots={},
            tensors={"fit": {}, "es": {}, "gate": {}, "cal": {}, "bloco2": {}},
        )

    # 3. Rank partners strictly on B1_fit using causal ZOH snapshots
    n_slots = max(active_slots) + 1
    mu_arr = np.zeros((n_slots, 8), dtype=np.float32)
    inv_arr = np.ones((n_slots, 8), dtype=np.float32)
    tmax_arr = np.full(n_slots, 500_000_000, dtype=np.int64)
    for sl in active_slots:
        mu_arr[sl] = slot_mu[sl]
        inv_arr[sl] = slot_inv_std[sl]
        tmax_arr[sl] = slot_t_max_ns[sl]

    # Pre-index active partner (slot, byte) pairs for correlation ranking on B1_fit
    pf_slots = np.array([sl for sl in active_slots for _b in active_partner_bytes.get(sl, [])], dtype=np.int32)
    pf_bytes = np.array([b for sl in active_slots for b in active_partner_bytes.get(sl, [])], dtype=np.int32)
    pf_tmax = tmax_arr[pf_slots]

    cand_set = set(candidate_targets.keys())
    fit_counts = {sl: int(np.sum(b1_fit.can_id == slot_to_id[sl])) for sl in candidate_targets}
    fit_stride = {sl: max(1, fit_counts[sl] // 2500) for sl in candidate_targets}
    fit_seen = {sl: 0 for sl in candidate_targets}
    rank_X: Dict[int, List[np.ndarray]] = {sl: [] for sl in candidate_targets}
    rank_V: Dict[int, List[np.ndarray]] = {sl: [] for sl in candidate_targets}
    rank_Y: Dict[int, List[np.ndarray]] = {sl: [] for sl in candidate_targets}

    last_x = np.zeros((n_slots, 8), dtype=np.float32)
    last_ts = np.full(n_slots, -10**18, dtype=np.int64)
    cid_to_sl_arr = np.full(2048, -1, dtype=np.int32)
    for cid, sl in id_to_slot.items():
        if sl in slot_mu:
            cid_to_sl_arr[cid] = sl

    for k in range(len(b1_fit)):
        sl = int(cid_to_sl_arr[int(b1_fit.can_id[k])])
        if sl < 0:
            continue
        t_now = int(b1_fit.ts_ns[k])
        if sl in cand_set:
            sc = fit_seen[sl]
            fit_seen[sl] = sc + 1
            if sc % fit_stride[sl] == 0:
                ages = t_now - last_ts[pf_slots]
                valid = (ages >= 0) & (ages <= pf_tmax)
                fv = last_x[pf_slots, pf_bytes].copy()
                fv[~valid] = 0.0
                rank_X[sl].append(fv)
                rank_V[sl].append(valid)
                rank_Y[sl].append(b1_fit.payload[k, :5].astype(np.float32))
        last_x[sl] = (b1_fit.payload[k].astype(np.float32) - mu_arr[sl]) * inv_arr[sl]
        last_ts[sl] = t_now

    partner_slots: Dict[int, List[int]] = {}
    for sl, t_bytes in candidate_targets.items():
        if len(rank_Y[sl]) < 60 or len(pf_slots) == 0:
            continue
        X = np.asarray(rank_X[sl], dtype=np.float64)
        V = np.asarray(rank_V[sl], dtype=bool)
        Y = np.asarray(rank_Y[sl], dtype=np.float64)

        vfrac = V.mean(axis=0)
        other = (pf_slots != sl) & (vfrac >= 0.80)
        cand_cols = np.flatnonzero(other)
        if len(cand_cols) == 0:
            continue

        # Max |r| across candidate target bytes for each distinct partner slot
        Xc = X[:, cand_cols]
        x_sd = Xc.std(axis=0)
        ok_x = x_sd > 1e-6
        if not np.any(ok_x):
            continue
        cand_cols = cand_cols[ok_x]
        Xz = (Xc[:, ok_x] - Xc[:, ok_x].mean(axis=0)) / x_sd[ok_x]

        best_r_by_slot: Dict[int, float] = {}
        for b in t_bytes:
            yb = Y[:, b]
            ysd = float(yb.std())
            if ysd < 1e-6:
                continue
            yz = (yb - yb.mean()) / ysd
            rs = np.abs((Xz.T @ yz) / float(len(yz)))
            for col_i, r_val in enumerate(rs):
                psl = int(pf_slots[cand_cols[col_i]])
                rv = float(r_val)
                if rv > best_r_by_slot.get(psl, 0.0):
                    best_r_by_slot[psl] = rv

        ranked = sorted(
            [(rv, psl) for psl, rv in best_r_by_slot.items() if rv >= 0.60],
            key=lambda z: (-z[0], z[1]),
        )
        if ranked:
            partner_slots[sl] = [psl for _rv, psl in ranked[:max_partners]]

    # Filter candidate_targets to those with >= 1 partner
    candidate_targets = {sl: bs for sl, bs in candidate_targets.items() if sl in partner_slots}

    # 4. Stream chronologically through B1_fit -> B1_es -> B1_gate -> B1_cal -> Bloco 2 building causal tensors
    tensors: Dict[str, Dict[int, Dict[str, np.ndarray]]] = {
        "fit": {}, "es": {}, "gate": {}, "cal": {}, "bloco2": {}
    }
    if not candidate_targets:
        return CrossIdContextData(
            id_to_slot=dict(id_to_slot),
            slot_to_id=slot_to_id,
            slot_mu=slot_mu,
            slot_inv_std=slot_inv_std,
            slot_mu_dt_ns=slot_mu_dt_ns,
            slot_t_max_ns=slot_t_max_ns,
            candidate_targets={},
            partner_slots={},
            tensors=tensors,
        )

    last_x.fill(0.0)
    last_ts.fill(-10**18)
    partner_arrs = {sl: np.asarray(ps, dtype=np.int32) for sl, ps in partner_slots.items()}
    partner_tmax = {sl: tmax_arr[arr] for sl, arr in partner_arrs.items()}
    cand_set = set(candidate_targets.keys())

    for sp_key, tr in [
        ("fit", b1_fit), ("es", b1_es), ("gate", b1_gate), ("cal", b1_cal), ("bloco2", split.cal)
    ]:
        sp_counts = {sl: int(np.sum(tr.can_id == slot_to_id[sl])) for sl in candidate_targets}
        # Never subsample select/cal/bloco2 unless huge (> max_samples_per_target_split)
        cap = max_samples_per_target_split if sp_key == "fit" else max_samples_per_target_split * 2
        sp_stride = {sl: max(1, sp_counts[sl] // cap) for sl in candidate_targets}
        sp_seen = {sl: 0 for sl in candidate_targets}

        buf_X: Dict[int, List[np.ndarray]] = {sl: [] for sl in candidate_targets}
        buf_M: Dict[int, List[np.ndarray]] = {sl: [] for sl in candidate_targets}
        buf_A: Dict[int, List[np.ndarray]] = {sl: [] for sl in candidate_targets}
        buf_Y: Dict[int, List[np.ndarray]] = {sl: [] for sl in candidate_targets}
        buf_T: Dict[int, List[int]] = {sl: [] for sl in candidate_targets}

        for k in range(len(tr)):
            sl = int(cid_to_sl_arr[int(tr.can_id[k])])
            if sl < 0:
                continue
            t_now = int(tr.ts_ns[k])
            if sl in cand_set:
                sc = sp_seen[sl]
                sp_seen[sl] = sc + 1
                if sc % sp_stride[sl] == 0:
                    pa = partner_arrs[sl]
                    ages = t_now - last_ts[pa]
                    valid = (ages >= 0) & (ages <= partner_tmax[sl])
                    if np.any(valid):
                        x_snap = last_x[pa].copy()
                        x_snap[~valid] = 0.0
                        a_ms = np.where(valid, ages.astype(np.float64) * 1e-6, 0.0).astype(np.float32)
                        buf_X[sl].append(x_snap)
                        buf_M[sl].append(valid.astype(np.bool_))
                        buf_A[sl].append(a_ms)
                        buf_Y[sl].append(tr.payload[k, :5].astype(np.float32))
                        buf_T[sl].append(t_now)
            # Strictly causal update AFTER snapshot (frame_seq < seq_t)
            last_x[sl] = (tr.payload[k].astype(np.float32) - mu_arr[sl]) * inv_arr[sl]
            last_ts[sl] = t_now

        for sl in candidate_targets:
            if buf_Y[sl]:
                tensors[sp_key][sl] = {
                    "X": np.asarray(buf_X[sl], dtype=np.float32),
                    "M": np.asarray(buf_M[sl], dtype=np.bool_),
                    "A_ms": np.asarray(buf_A[sl], dtype=np.float32),
                    "Y": np.asarray(buf_Y[sl], dtype=np.float32),
                    "ts": np.asarray(buf_T[sl], dtype=np.int64),
                }

    # 4b. Prune non-stationary / weak partners strictly on B1_es (individual partner Ridge R2 >= 0.50)
    #     Leaves `B1_gate` completely untouched for independent final statistical validation!
    pruned_partners: Dict[int, List[int]] = {}
    for sl in sorted(candidate_targets.keys()):
        fd = tensors["fit"].get(sl)
        sd = tensors["es"].get(sl)
        if fd is None or sd is None or len(fd["Y"]) < 60 or len(sd["Y"]) < 25:
            continue
        ps = partner_slots[sl]
        t_bytes = candidate_targets[sl]
        keep_idx: List[int] = []
        for p_i in range(len(ps)):
            ok_f = fd["M"][:, p_i]
            ok_s = sd["M"][:, p_i]
            if int(np.sum(ok_f)) < 20 or int(np.sum(ok_s)) < 15:
                continue
            Wp, bp = _fit_ridge_matrix(fd["X"][ok_f, p_i, :], fd["Y"][ok_f, :], lam=10.0)
            pred_s = sd["X"][ok_s, p_i, :] @ Wp.T + bp[None, :]
            best_p_r2 = -99.0
            for b in t_bytes:
                yt = sd["Y"][ok_s, b].astype(np.float64)
                ss_tot = float(np.sum((yt - yt.mean()) ** 2))
                if ss_tot < 1e-6:
                    continue
                r2_p = 1.0 - float(np.sum((yt - pred_s[:, b].astype(np.float64)) ** 2)) / ss_tot
                if r2_p > best_p_r2:
                    best_p_r2 = r2_p
            if best_p_r2 >= 0.40:
                keep_idx.append(p_i)
        if keep_idx:
            pruned_partners[sl] = [ps[i] for i in keep_idx]
            k_arr = np.asarray(keep_idx, dtype=np.int32)
            for sp_key in ("fit", "es", "gate", "cal", "bloco2"):
                d_sp = tensors[sp_key].get(sl)
                if d_sp is None:
                    continue
                M_new = d_sp["M"][:, k_arr]
                any_v = np.any(M_new, axis=1)
                if np.any(any_v):
                    tensors[sp_key][sl] = {
                        "X": np.ascontiguousarray(d_sp["X"][any_v][:, k_arr, :]),
                        "M": np.ascontiguousarray(M_new[any_v]),
                        "A_ms": np.ascontiguousarray(d_sp["A_ms"][any_v][:, k_arr]),
                        "Y": np.ascontiguousarray(d_sp["Y"][any_v]),
                        "ts": np.ascontiguousarray(d_sp["ts"][any_v]),
                    }
                else:
                    tensors[sp_key].pop(sl, None)

    partner_slots = pruned_partners
    candidate_targets = {sl: bs for sl, bs in candidate_targets.items() if sl in partner_slots}

    return CrossIdContextData(
        id_to_slot=dict(id_to_slot),
        slot_to_id=slot_to_id,
        slot_mu=slot_mu,
        slot_inv_std=slot_inv_std,
        slot_mu_dt_ns=slot_mu_dt_ns,
        slot_t_max_ns=slot_t_max_ns,
        candidate_targets=candidate_targets,
        partner_slots=partner_slots,
        tensors=tensors,
    )


def _provisional_es_active_bytes(
    ctx: CrossIdContextData,
    slot: int,
    pred_es: np.ndarray,
    r2_min: float = 0.70,
) -> List[int]:
    """Identify provisionally strong bytes STRICTLY on `B1_es` (for Pass-1 partner re-pruning only).

    NEVER touches `B1_gate`, `B1_cal`, or `Bloco 2`!
    """
    es_d = ctx.tensors["es"].get(slot)
    if es_d is None or len(es_d["Y"]) < 25:
        return []
    Y_es = es_d["Y"].astype(np.float64)
    out: List[int] = []
    for b in ctx.candidate_targets.get(slot, []):
        yt = Y_es[:, b]
        yp = pred_es[:, b].astype(np.float64)
        span_es = float(yt.max() - yt.min())
        if span_es < 10.0:
            continue
        ss_tot = float(np.sum((yt - yt.mean()) ** 2))
        if ss_tot < 1e-6:
            continue
        r2_es = 1.0 - float(np.sum((yt - yp) ** 2)) / ss_tot
        q99_es = float(np.quantile(np.abs(yt - yp), 0.99))
        if r2_es >= r2_min and q99_es <= 0.35 * span_es:
            out.append(b)
    return out


def _gate_and_calibrate_all_slots(
    ctx: CrossIdContextData,
    slot_preds: Dict[int, Tuple[np.ndarray, np.ndarray, Optional[np.ndarray]]],
    r2_min: float = 0.70,
    fdr_q: float = 0.01,
    n_perm: int = 2000,
    min_shift_s: float = 5.0,
    alpha_soft: float = 0.005,
    alpha_s2: float = 0.001,
    eps_res: float = 0.5,
) -> Dict[int, Tuple[int, np.ndarray, float, float, Dict[str, Any]]]:
    """Held-out vehicle-wide statistical gate strictly on `B1_gate` + global BH-FDR (q=0.01),
    followed by strictly independent threshold calibration on `B1_cal` + `Bloco 2`.

    ZERO reuse of `B1_fit` or `B1_es`!
    """
    # Step A: Evaluate ALL candidate (slot, byte) hypotheses ONCE on `B1_gate`
    hyp_keys: List[Tuple[int, int]] = []
    hyp_pvals: List[float] = []
    raw_diag: Dict[int, Dict[int, Dict[str, Any]]] = {}

    for sl in sorted(slot_preds.keys()):
        pred_gate, _pred_cal, pred_b2 = slot_preds[sl]
        gate_d = ctx.tensors["gate"].get(sl)
        cal_d = ctx.tensors["cal"].get(sl)
        if gate_d is None or cal_d is None or len(gate_d["Y"]) < 30 or len(cal_d["Y"]) < 25:
            raw_diag[sl] = {}
            continue

        Y_gate = gate_d["Y"].astype(np.float64)
        ts_gate = gate_d["ts"]
        b2_d = ctx.tensors["bloco2"].get(sl)
        raw_diag[sl] = {}

        for b in ctx.candidate_targets.get(sl, []):
            yt = Y_gate[:, b]
            yp = pred_gate[:, b].astype(np.float64)
            span_g = float(yt.max() - yt.min())
            q99_g = float(np.quantile(np.abs(yt - yp), 0.99))
            r2_g, p_blk, eff_shift_s, shift_ok = circular_block_shift_test(
                yt, yp, ts_gate, n_perm=n_perm, min_shift_s=min_shift_s, seed=42 + sl * 7 + b
            )

            # Stationarity check strictly on Bloco 2 (held-out benign calibration, zero Bloco 3 touch!)
            b2_ok = True
            b2_q95 = 0.0
            b2_r2 = 1.0
            if b2_d is not None and pred_b2 is not None and len(b2_d["Y"]) >= 20:
                yt2 = b2_d["Y"][:, b].astype(np.float64)
                yp2 = pred_b2[:, b].astype(np.float64)
                b2_q95 = float(np.quantile(np.abs(yt2 - yp2), 0.95))
                if span_g >= 10.0 and b2_q95 > 0.35 * span_g:
                    b2_ok = False
                ss_t2 = float(np.sum((yt2 - yt2.mean()) ** 2))
                if float(yt2.max() - yt2.min()) >= 10.0 and ss_t2 > 1e-6:
                    b2_r2 = 1.0 - float(np.sum((yt2 - yp2) ** 2)) / ss_t2
                    if b2_r2 < 0.50:
                        b2_ok = False

            raw_diag[sl][b] = {
                "r2_gate": round(r2_g, 4),
                "p_block": round(p_blk, 6),
                "n_perm": int(n_perm),
                "effective_min_shift_s": round(eff_shift_s, 3),
                "min_shift_s_satisfied": bool(shift_ok),
                "span_gate": round(span_g, 1),
                "q99_gate": round(q99_g, 2),
                "b2_q95": round(b2_q95, 2),
                "b2_r2": round(b2_r2, 4),
                "_b2_ok": bool(b2_ok),
                "_raw_r2": float(r2_g),
                "_raw_span": float(span_g),
                "_raw_q99": float(q99_g),
                "_shift_ok": bool(shift_ok),
            }
            hyp_keys.append((sl, b))
            hyp_pvals.append(float(p_blk))

    # Step B: Global Benjamini-Hochberg FDR across ALL M tested (slot, byte) hypotheses
    n_hyp = len(hyp_pvals)
    bh_flags, bh_qvals = benjamini_hochberg_fdr(hyp_pvals, q=fdr_q)
    bh_map = {k: (bh_flags[i], bh_qvals[i]) for i, k in enumerate(hyp_keys)}

    # Step C: Finalize `l3_active_mask` and calibrate independently on `B1_cal` + `Bloco 2`
    results: Dict[int, Tuple[int, np.ndarray, float, float, Dict[str, Any]]] = {}
    for sl in sorted(slot_preds.keys()):
        _pred_gate, pred_cal, pred_b2 = slot_preds[sl]
        cal_d = ctx.tensors["cal"].get(sl)
        b2_d = ctx.tensors["bloco2"].get(sl)
        if not raw_diag.get(sl) or cal_d is None or len(cal_d["Y"]) < 25:
            results[sl] = (0, np.ones(5, dtype=np.float32), 2.0, 2.5, {"reason": "insufficient_samples"})
            continue

        mask = 0
        byte_diag: Dict[str, Any] = {}
        for b, d_b in sorted(raw_diag[sl].items()):
            fdr_pass, fdr_q_adj = bh_map.get((sl, b), (False, 1.0))
            passed = (
                (d_b["_raw_r2"] >= r2_min)
                and d_b["_shift_ok"]
                and bool(fdr_pass)
                and (d_b["_raw_span"] >= 10.0)
                and (d_b["_raw_q99"] <= 0.35 * d_b["_raw_span"])
                and d_b["_b2_ok"]
            )
            byte_diag[f"D{b}"] = {
                "r2_gate": d_b["r2_gate"],
                "p_block": d_b["p_block"],
                "bh_fdr_q_adj": round(float(fdr_q_adj), 6),
                "bh_fdr_pass": bool(fdr_pass),
                "n_hypotheses_tested": int(n_hyp),
                "n_perm": d_b["n_perm"],
                "effective_min_shift_s": d_b["effective_min_shift_s"],
                "min_shift_s_satisfied": d_b["min_shift_s_satisfied"],
                "span_gate": d_b["span_gate"],
                "q99_gate": d_b["q99_gate"],
                "b2_q95": d_b["b2_q95"],
                "b2_r2": d_b["b2_r2"],
                "active": bool(passed),
            }
            if passed:
                mask |= 1 << b

        if mask == 0:
            results[sl] = (0, np.ones(5, dtype=np.float32), 2.0, 2.5, byte_diag)
            continue

        # Strictly independent threshold calibration on `B1_cal` + `Bloco 2` (ZERO `B1_gate` reuse!)
        Y_cal = cal_d["Y"].astype(np.float64)
        abs_err_cal = np.abs(Y_cal - pred_cal.astype(np.float64))
        sigma_l3 = _robust_sigma_l3(abs_err_cal)

        active_idx = [b for b in range(5) if mask & (1 << b)]
        r_cal = np.max(abs_err_cal[:, active_idx] / (sigma_l3[active_idx][None, :] + eps_res), axis=1)
        q_soft_cal = float(np.quantile(r_cal, 1.0 - alpha_soft))
        q_s2_cal = float(np.quantile(r_cal, 1.0 - alpha_s2))

        q_soft_b2 = 0.0
        q_s2_b2 = 0.0
        if b2_d is not None and pred_b2 is not None and len(b2_d["Y"]) >= 20:
            abs_err_b2 = np.abs(b2_d["Y"].astype(np.float64) - pred_b2.astype(np.float64))
            r_b2 = np.max(abs_err_b2[:, active_idx] / (sigma_l3[active_idx][None, :] + eps_res), axis=1)
            q_soft_b2 = float(np.quantile(r_b2, 1.0 - alpha_soft))
            q_s2_b2 = float(np.quantile(r_b2, 1.0 - alpha_s2))

        tau_soft = max(q_soft_cal, q_soft_b2, 2.0)
        tau_s2 = max(q_s2_cal, q_s2_b2, tau_soft)
        results[sl] = (mask, sigma_l3, float(tau_soft), float(tau_s2), byte_diag)

    return results


# ==============================================================================
# Variant B: Cross-ID Sparse Linear / Ridge (`L3_VAR_LINEAR`)
# ==============================================================================


def _fit_ridge_matrix(X: np.ndarray, Y: np.ndarray, lam: float) -> Tuple[np.ndarray, np.ndarray]:
    """Closed-form multi-output Ridge regression `Y ~ X @ W^T + b`."""
    n, d = X.shape
    Xa = np.hstack([X.astype(np.float64), np.ones((n, 1), dtype=np.float64)])
    reg = lam * np.eye(d + 1, dtype=np.float64)
    reg[-1, -1] = 0.0
    theta = np.linalg.solve(Xa.T @ Xa + reg, Xa.T @ Y.astype(np.float64))
    W = theta[:-1, :].T.astype(np.float32)  # (out_dim, d)
    b = theta[-1, :].astype(np.float32)     # (out_dim,)
    return W, b


@dataclass
class FittedLevel3Artifacts:
    """Bundled C11 engine + metadata + selection diagnostics for one Level 3 variant."""

    variant_name: str
    engine: Level3CrossIdC
    ctx: CrossIdContextData
    selection_report: Dict[str, Any]
    attn_params: Optional[Dict[str, Any]] = None  # Saved to clone identically into FIFO-16


def _refine_ctx_for_active_bytes(
    ctx: CrossIdContextData,
    active_bytes_by_slot: Dict[int, List[int]],
    r2_partner_min: float = 0.40,
) -> Optional[CrossIdContextData]:
    """Re-prune stale partners strictly on `B1_fit -> B1_es` using provisionally viable bytes.

    Leaves `B1_gate` and `B1_cal` 100% untouched for independent final statistical validation.
    Preserves all candidate slots and `candidate_targets` so multi-task regularization of
    `W_K`/`W_V` is unchanged. Returns a refined `CrossIdContextData` ONLY if at least one slot
    actually dropped a partner.
    """
    changed = False
    new_cands: Dict[int, List[int]] = {sl: list(bs) for sl, bs in ctx.candidate_targets.items()}
    new_partners: Dict[int, List[int]] = {sl: list(ps) for sl, ps in ctx.partner_slots.items()}
    new_tensors: Dict[str, Dict[int, Dict[str, np.ndarray]]] = {
        sp_key: dict(ctx.tensors[sp_key]) for sp_key in ("fit", "es", "gate", "cal", "bloco2")
    }

    for sl, act_bytes in sorted(active_bytes_by_slot.items()):
        if not act_bytes:
            continue
        fd = ctx.tensors["fit"].get(sl)
        sd = ctx.tensors["es"].get(sl)
        ps = ctx.partner_slots.get(sl, [])
        if fd is None or sd is None or not ps:
            continue

        keep_idx: List[int] = []
        for p_i in range(len(ps)):
            ok_f = fd["M"][:, p_i]
            ok_s = sd["M"][:, p_i]
            if int(np.sum(ok_f)) < 20 or int(np.sum(ok_s)) < 15:
                continue
            Wp, bp = _fit_ridge_matrix(fd["X"][ok_f, p_i, :], fd["Y"][ok_f, :], lam=10.0)
            pred_s = sd["X"][ok_s, p_i, :] @ Wp.T + bp[None, :]
            best_r2 = -99.0
            for b in act_bytes:
                yt = sd["Y"][ok_s, b].astype(np.float64)
                ss_tot = float(np.sum((yt - yt.mean()) ** 2))
                if ss_tot < 1e-6:
                    continue
                r2_p = 1.0 - float(np.sum((yt - pred_s[:, b].astype(np.float64)) ** 2)) / ss_tot
                if r2_p > best_r2:
                    best_r2 = r2_p
            if best_r2 >= r2_partner_min:
                keep_idx.append(p_i)

        if not keep_idx or len(keep_idx) >= len(ps):
            continue
        changed = True
        new_partners[sl] = [ps[i] for i in keep_idx]
        k_arr = np.asarray(keep_idx, dtype=np.int32)
        for sp_key in ("fit", "es", "gate", "cal", "bloco2"):
            d_sp = ctx.tensors[sp_key].get(sl)
            if d_sp is None:
                continue
            M_new = d_sp["M"][:, k_arr]
            any_v = np.any(M_new, axis=1)
            if np.any(any_v):
                new_tensors[sp_key][sl] = {
                    "X": np.ascontiguousarray(d_sp["X"][any_v][:, k_arr, :]),
                    "M": np.ascontiguousarray(M_new[any_v]),
                    "A_ms": np.ascontiguousarray(d_sp["A_ms"][any_v][:, k_arr]),
                    "Y": np.ascontiguousarray(d_sp["Y"][any_v]),
                    "ts": np.ascontiguousarray(d_sp["ts"][any_v]),
                }

    if not changed:
        return None

    return CrossIdContextData(
        id_to_slot=dict(ctx.id_to_slot),
        slot_to_id=dict(ctx.slot_to_id),
        slot_mu=dict(ctx.slot_mu),
        slot_inv_std=dict(ctx.slot_inv_std),
        slot_mu_dt_ns=dict(ctx.slot_mu_dt_ns),
        slot_t_max_ns=dict(ctx.slot_t_max_ns),
        candidate_targets=new_cands,
        partner_slots=new_partners,
        tensors=new_tensors,
    )


def fit_level3_linear(
    split: ChronoSplit,
    id_to_slot: Dict[int, int],
    ctx: Optional[CrossIdContextData] = None,
    eps_res: float = 0.5,
    _refine_pass: bool = True,
) -> FittedLevel3Artifacts:
    """Fit `L3_LINEAR` on `B1_fit -> B1_es`, gate ONCE on `B1_gate` (BH-FDR q=0.01), calibrate on `B1_cal + Bloco 2`."""
    if ctx is None:
        ctx = build_cross_id_context(split, id_to_slot)

    lambdas = (0.1, 1.0, 10.0, 100.0, 1000.0)
    fitted_linear: Dict[int, Tuple[List[int], np.ndarray, np.ndarray]] = {}
    es_active_map: Dict[int, List[int]] = {}

    for sl in sorted(ctx.candidate_targets.keys()):
        fit_d = ctx.tensors["fit"].get(sl)
        es_d = ctx.tensors["es"].get(sl)
        gate_d = ctx.tensors["gate"].get(sl)
        cal_d = ctx.tensors["cal"].get(sl)
        if (
            fit_d is None or es_d is None or gate_d is None or cal_d is None
            or len(fit_d["Y"]) < 60 or len(es_d["Y"]) < 25
        ):
            continue

        ps = ctx.partner_slots[sl]
        K = len(ps)
        X_fit = fit_d["X"].reshape(len(fit_d["Y"]), K * 8)
        Y_fit = fit_d["Y"]
        X_es = es_d["X"].reshape(len(es_d["Y"]), K * 8)
        Y_es = es_d["Y"]

        # Per-output-byte lambda selection strictly on B1_es (ZERO touch to B1_gate!)
        W_full = np.zeros((L3_OUT_DIM, L3_MAX_PARTNERS * 8), dtype=np.float32)
        b_full = np.zeros(L3_OUT_DIM, dtype=np.float32)
        pred_es = np.zeros((len(Y_es), L3_OUT_DIM), dtype=np.float32)

        cand_models = [_fit_ridge_matrix(X_fit, Y_fit, lam) for lam in lambdas]
        for b in range(L3_OUT_DIM):
            best_mse = 1e30
            best_w = None
            best_b = 0.0
            for W_c, b_c in cand_models:
                pr = X_es @ W_c[b] + b_c[b]
                mse = float(np.mean((Y_es[:, b] - pr) ** 2))
                if mse < best_mse:
                    best_mse = mse
                    best_w = W_c[b]
                    best_b = float(b_c[b])
            assert best_w is not None
            W_full[b, : K * 8] = best_w
            b_full[b] = best_b
            pred_es[:, b] = X_es @ best_w + best_b

        fitted_linear[sl] = (ps, W_full, b_full)
        prov_b = _provisional_es_active_bytes(ctx, sl, pred_es)
        if prov_b:
            es_active_map[sl] = prov_b

    # Pass 1 -> Pass 2 partner re-pruning strictly on `B1_fit -> B1_es` (BEFORE ever touching `B1_gate`!)
    if _refine_pass and es_active_map:
        ctx_ref = _refine_ctx_for_active_bytes(ctx, es_active_map)
        if ctx_ref is not None:
            return fit_level3_linear(split, id_to_slot, ctx=ctx_ref, eps_res=eps_res, _refine_pass=False)

    # Evaluate final frozen model ONCE on held-out `B1_gate` (+ `B1_cal`, `Bloco 2`)
    slot_preds: Dict[int, Tuple[np.ndarray, np.ndarray, Optional[np.ndarray]]] = {}
    for sl, (ps, W_full, b_full) in fitted_linear.items():
        K = len(ps)
        W_k = W_full[:, : K * 8]
        gate_d = ctx.tensors["gate"][sl]
        cal_d = ctx.tensors["cal"][sl]
        b2_d = ctx.tensors["bloco2"].get(sl)
        pred_gate = gate_d["X"].reshape(len(gate_d["Y"]), K * 8) @ W_k.T + b_full[None, :]
        pred_cal = cal_d["X"].reshape(len(cal_d["Y"]), K * 8) @ W_k.T + b_full[None, :]
        pred_b2 = (
            b2_d["X"].reshape(len(b2_d["Y"]), K * 8) @ W_k.T + b_full[None, :]
            if b2_d is not None and len(b2_d["Y"]) > 0
            else None
        )
        slot_preds[sl] = (pred_gate.astype(np.float32), pred_cal.astype(np.float32), pred_b2.astype(np.float32) if pred_b2 is not None else None)

    gated = _gate_and_calibrate_all_slots(ctx, slot_preds, eps_res=eps_res)
    cal_records: List[Tuple[int, List[int], np.ndarray, np.ndarray, int, np.ndarray, float, float]] = []
    sel_report: Dict[str, Any] = {}
    for sl, (ps, W_full, b_full) in sorted(fitted_linear.items()):
        mask, sigma_l3, tau_soft, tau_s2, bdiag = gated[sl]
        cid_hex = f"0x{ctx.slot_to_id[sl]:03X}"
        sel_report[cid_hex] = {
            "slot": sl,
            "num_partners": len(ps),
            "l3_active_mask": mask,
            "tau_l3_soft": round(tau_soft, 3),
            "tau_l3_s2": round(tau_s2, 3),
            "bytes": bdiag,
        }
        if mask != 0:
            cal_records.append((sl, ps, W_full, b_full, mask, sigma_l3, tau_soft, tau_s2))

    eng = Level3CrossIdC(
        variant=L3_VAR_LINEAR,
        max_calibrated=max(1, len(cal_records)),
        eps_res=eps_res,
    )
    eng.id_to_slot = dict(id_to_slot)
    eng.slot_mu_dt_ns = dict(ctx.slot_mu_dt_ns)
    for sl in ctx.slot_mu:
        eng.set_slot_stats(sl, ctx.slot_mu[sl], ctx.slot_inv_std[sl], ctx.slot_t_max_ns[sl])
    for sl, ps, W_full, b_full, mask, sigma_l3, tau_soft, tau_s2 in cal_records:
        eng.set_linear_weights(sl, ps, W_full, b_full)
        eng.set_id_cal(sl, sigma_l3, tau_soft, tau_s2, mask)

    return FittedLevel3Artifacts(
        variant_name="L3_LINEAR",
        engine=eng,
        ctx=ctx,
        selection_report=sel_report,
    )


# ==============================================================================
# Variant A: Value-Calibrated Cross-ID Micro-Attention (`L3_VAR_ATTN` & `FIFO16`)
# ==============================================================================


def _attn_forward_batch(
    X: np.ndarray,          # (N, K, 8)
    M: np.ndarray,          # (N, K) bool
    A_ms: np.ndarray,       # (N, K) float32
    W_K: np.ndarray,        # (16, 8)
    b_K: np.ndarray,        # (16,)
    q: np.ndarray,          # (2, 8)
    a_bias: np.ndarray,     # (2, K)
    gamma_raw: np.ndarray,  # (2,)
    theta_gate: np.ndarray, # (5,)
    W_V: np.ndarray,        # (K, 5, 8)
    b_V: np.ndarray,        # (K, 5)
    tau0_ms: float = 10.0,
) -> Tuple[np.ndarray, Dict[str, np.ndarray]]:
    """Exact vectorized forward pass matching `level3_eval_phase_a()` in C11."""
    N, K, _ = X.shape
    inv_sqrt_dk = 1.0 / np.sqrt(float(L3_ATTN_DK))

    # k_proj: (N, K, 16) -> reshape (N, K, 2, 8)
    k_flat = np.einsum("nkd,ed->nke", X, W_K) + b_K[None, None, :]
    k_h = k_flat.reshape(N, K, L3_ATTN_HEADS, L3_ATTN_DK)

    gamma = _softplus(gamma_raw)  # (2,) strictly > 0
    log_age = np.log1p(A_ms / tau0_ms)  # (N, K)

    # logits: (N, 2, K)
    dots = np.einsum("hd,nkhd->nhk", q, k_h) * inv_sqrt_dk
    logits = dots + a_bias[None, :, :] - gamma[None, :, None] * log_age[:, None, :]
    logits_masked = np.where(M[:, None, :], logits, -1e30)
    max_e = np.max(logits_masked, axis=2, keepdims=True)
    ex = np.where(M[:, None, :], np.exp(logits_masked - max_e), 0.0)
    sum_ex = np.sum(ex, axis=2, keepdims=True)
    alpha = np.where(sum_ex > 0.0, ex / np.maximum(sum_ex, 1e-30), 0.0)  # (N, 2, K)

    # partner value predictions: (N, K, 5)
    v = np.einsum("nkd,kbd->nkb", X, W_V) + b_V[None, :, :]

    # head outputs: (N, 2, 5)
    y_h = np.einsum("nhk,nkb->nhb", alpha, v)
    g = _sigmoid(theta_gate)  # (5,)
    y_hat = g[None, :] * y_h[:, 0, :] + (1.0 - g[None, :]) * y_h[:, 1, :]  # (N, 5)

    cache = {
        "X": X, "M": M, "k_h": k_h, "gamma": gamma, "gamma_raw": gamma_raw,
        "log_age": log_age, "alpha": alpha, "v": v, "y_h": y_h, "g": g,
    }
    return y_hat, cache


def fit_level3_attn(
    split: ChronoSplit,
    id_to_slot: Dict[int, int],
    ctx: Optional[CrossIdContextData] = None,
    eps_res: float = 0.5,
    seed: int = 42,
    lr: float = 3e-3,
    l2_reg: float = 1e-4,
    batch_size: int = 256,
    max_epochs: int = 60,
    patience: int = 8,
    p_drop: float = 0.15,
    _refine_pass: bool = True,
) -> FittedLevel3Artifacts:
    """Reproducible pure-NumPy Adam trainer for `L3_ATTN` per `docs/marco3_spec.md` Section 2.2."""
    if ctx is None:
        ctx = build_cross_id_context(split, id_to_slot)

    rng = np.random.default_rng(seed)

    # Identify trainable slots present in fit, es, gate, and cal
    train_slots = [
        sl for sl in sorted(ctx.candidate_targets.keys())
        if sl in ctx.tensors["fit"] and sl in ctx.tensors["es"]
        and sl in ctx.tensors["gate"] and sl in ctx.tensors["cal"]
        and len(ctx.tensors["fit"][sl]["Y"]) >= 60
        and len(ctx.tensors["es"][sl]["Y"]) >= 25
        and len(ctx.tensors["gate"][sl]["Y"]) >= 30
    ]

    if not train_slots:
        eng = Level3CrossIdC(variant=L3_VAR_ATTN, max_calibrated=1, eps_res=eps_res)
        eng.id_to_slot = dict(id_to_slot)
        eng.slot_mu_dt_ns = dict(ctx.slot_mu_dt_ns)
        for sl in ctx.slot_mu:
            eng.set_slot_stats(sl, ctx.slot_mu[sl], ctx.slot_inv_std[sl], ctx.slot_t_max_ns[sl])
        return FittedLevel3Artifacts(
            variant_name="L3_ATTN",
            engine=eng,
            ctx=ctx,
            selection_report={},
            attn_params={"W_K": np.zeros((L3_KEY_DIM, 8), dtype=np.float32), "b_K": np.zeros(L3_KEY_DIM, dtype=np.float32), "per_slot": {}},
        )

    # 1. Exact deterministic initialization (Section 2.2)
    W_K = rng.normal(0.0, 0.1, size=(L3_KEY_DIM, 8)).astype(np.float64)
    b_K = np.zeros(L3_KEY_DIM, dtype=np.float64)

    params: Dict[int, Dict[str, np.ndarray]] = {}
    sigma0: Dict[int, np.ndarray] = {}
    byte_mask_vec: Dict[int, np.ndarray] = {}

    for sl in train_slots:
        fit_d = ctx.tensors["fit"][sl]
        X_f = fit_d["X"].astype(np.float64)  # (N, K, 8)
        M_f = fit_d["M"]                     # (N, K)
        Y_f = fit_d["Y"].astype(np.float64)  # (N, 5)
        K = X_f.shape[1]

        # Closed-form Ridge (lambda=10.0) per partner p for W_V[p], b_V[p]
        # + B1_fit log-precision prior for a_bias so Attention starts sharply focused on accurate partners!
        W_V = np.zeros((K, L3_OUT_DIM, 8), dtype=np.float64)
        b_V = np.zeros((K, L3_OUT_DIM), dtype=np.float64)
        a_init = np.zeros((L3_ATTN_HEADS, K), dtype=np.float64)
        t_bytes = ctx.candidate_targets[sl]
        sig_f = np.maximum(Y_f.std(axis=0), 1.0)
        for p in range(K):
            ok = M_f[:, p]
            if int(np.sum(ok)) >= 16:
                Wp, bp = _fit_ridge_matrix(X_f[ok, p, :], Y_f[ok, :], lam=10.0)
                W_V[p] = Wp.astype(np.float64)
                b_V[p] = bp.astype(np.float64)
                pr = X_f[ok, p, :] @ W_V[p].T + b_V[p][None, :]
                nmse = float(np.mean(((pr[:, t_bytes] - Y_f[ok][:, t_bytes]) / sig_f[t_bytes][None, :]) ** 2))
                a_init[:, p] = -0.5 * np.log(nmse + 0.02)
            else:
                b_V[p] = Y_f.mean(axis=0)
                a_init[:, p] = -2.0
        a_init -= np.max(a_init, axis=1, keepdims=True)

        params[sl] = {
            "q": rng.normal(0.0, 0.1, size=(L3_ATTN_HEADS, L3_ATTN_DK)).astype(np.float64),
            "a_bias": a_init,
            "gamma_raw": np.full(L3_ATTN_HEADS, -1.0, dtype=np.float64),
            "theta_gate": np.zeros(L3_OUT_DIM, dtype=np.float64),
            "W_V": W_V,
            "b_V": b_V,
        }
        sigma0[sl] = np.maximum(Y_f.std(axis=0), 1.0)
        bm = np.zeros(L3_OUT_DIM, dtype=np.float64)
        for b in ctx.candidate_targets[sl]:
            bm[b] = 1.0
        byte_mask_vec[sl] = bm

    # Adam state
    beta1, beta2, adam_eps = 0.9, 0.999, 1e-8
    m_WK = np.zeros_like(W_K)
    v_WK = np.zeros_like(W_K)
    m_bK = np.zeros_like(b_K)
    v_bK = np.zeros_like(b_K)
    m_p: Dict[int, Dict[str, np.ndarray]] = {
        sl: {k: np.zeros_like(v) for k, v in params[sl].items()} for sl in train_slots
    }
    v_p: Dict[int, Dict[str, np.ndarray]] = {
        sl: {k: np.zeros_like(v) for k, v in params[sl].items()} for sl in train_slots
    }

    def _eval_es_loss() -> float:
        tot = 0.0
        for sl in train_slots:
            sd = ctx.tensors["es"][sl]
            ps = params[sl]
            yh, _ = _attn_forward_batch(
                sd["X"].astype(np.float64), sd["M"], sd["A_ms"].astype(np.float64),
                W_K, b_K, ps["q"], ps["a_bias"], ps["gamma_raw"], ps["theta_gate"], ps["W_V"], ps["b_V"],
            )
            bm = byte_mask_vec[sl]
            n_b = max(1.0, float(bm.sum()))
            err = (yh - sd["Y"].astype(np.float64)) / sigma0[sl][None, :]
            tot += float(np.mean(np.sum((err ** 2) * bm[None, :], axis=1) / n_b))
        return tot / float(len(train_slots))

    best_sel_loss = _eval_es_loss()
    best_state = {
        "W_K": W_K.copy(),
        "b_K": b_K.copy(),
        "params": {sl: {k: v.copy() for k, v in d.items()} for sl, d in params.items()},
    }
    bad_epochs = 0
    step_t = 0
    inv_sqrt_dk = 1.0 / np.sqrt(float(L3_ATTN_DK))
    n_ids = float(len(train_slots))

    # 2. Joint Adam loop balanced uniformly across candidate IDs
    for _epoch in range(max_epochs):
        # Build shuffled mini-batch indices per ID
        id_batches: Dict[int, List[np.ndarray]] = {}
        max_nb = 0
        for sl in train_slots:
            n_s = len(ctx.tensors["fit"][sl]["Y"])
            perm = rng.permutation(n_s)
            bs = [perm[i : i + batch_size] for i in range(0, n_s, batch_size)]
            id_batches[sl] = bs
            if len(bs) > max_nb:
                max_nb = len(bs)

        for bi in range(max_nb):
            step_t += 1
            g_WK = np.zeros_like(W_K)
            g_bK = np.zeros_like(b_K)
            bc1 = 1.0 - (beta1 ** step_t)
            bc2 = 1.0 - (beta2 ** step_t)

            for sl in train_slots:
                bs_list = id_batches[sl]
                idx = bs_list[bi % len(bs_list)]
                fd = ctx.tensors["fit"][sl]
                Xb = fd["X"][idx].astype(np.float64)
                Mb = fd["M"][idx].copy()
                Ab = fd["A_ms"][idx].astype(np.float64)
                Yb = fd["Y"][idx].astype(np.float64)
                N_b, K = Mb.shape

                # Partner dropout (p=0.15) with survival guard (never drop 100% of valid partners)
                if p_drop > 0.0 and K > 1:
                    drop = rng.random((N_b, K)) < p_drop
                    Mb_drop = Mb & (~drop)
                    empty_rows = np.flatnonzero(~np.any(Mb_drop, axis=1))
                    for r_i in empty_rows:
                        orig_valid = np.flatnonzero(Mb[r_i])
                        if len(orig_valid) > 0:
                            pick = orig_valid[int(rng.integers(0, len(orig_valid)))]
                            Mb_drop[r_i, pick] = True
                    Mb = Mb_drop

                ps = params[sl]
                yh, cache = _attn_forward_batch(
                    Xb, Mb, Ab, W_K, b_K,
                    ps["q"], ps["a_bias"], ps["gamma_raw"], ps["theta_gate"], ps["W_V"], ps["b_V"],
                )

                bm = byte_mask_vec[sl]
                n_act = max(1.0, float(bm.sum()))
                sig = sigma0[sl]
                # dL_i / dy_hat: (N_b, 5)
                dy = (2.0 / (float(N_b) * n_act)) * ((yh - Yb) / (sig[None, :] ** 2)) * bm[None, :]

                g = cache["g"]         # (5,)
                y_h = cache["y_h"]     # (N_b, 2, 5)
                alpha = cache["alpha"] # (N_b, 2, K)
                v = cache["v"]         # (N_b, K, 5)
                k_h = cache["k_h"]     # (N_b, K, 2, 8)
                log_age = cache["log_age"]

                # Head gate gradient
                dg = np.sum(dy * (y_h[:, 0, :] - y_h[:, 1, :]), axis=0)
                g_theta = dg * g * (1.0 - g)

                # Head output gradients: (N_b, 2, 5)
                dy_h = np.empty_like(y_h)
                dy_h[:, 0, :] = dy * g[None, :]
                dy_h[:, 1, :] = dy * (1.0 - g[None, :])

                # Value prediction gradients: dv (N_b, K, 5), dalpha (N_b, 2, K)
                dv = np.einsum("nhk,nhb->nkb", alpha, dy_h)
                dalpha = np.einsum("nhb,nkb->nhk", dy_h, v)

                # W_V, b_V gradients
                g_WV = np.einsum("nkb,nkd->kbd", dv, Xb) + 2.0 * l2_reg * ps["W_V"]
                g_bV = np.sum(dv, axis=0)

                # Softmax backward: dlogits = alpha * (dalpha - sum_k(alpha * dalpha))
                dot_ad = np.sum(alpha * dalpha, axis=2, keepdims=True)
                dlogits = alpha * (dalpha - dot_ad)  # (N_b, 2, K)

                g_a_bias = np.sum(dlogits, axis=0)  # (2, K)
                dgamma = -np.sum(dlogits * log_age[:, None, :], axis=(0, 2))
                g_gamma_raw = dgamma * _sigmoid(ps["gamma_raw"])

                # q and k_h gradients
                g_q = np.einsum("nhk,nkhd->hd", dlogits, k_h) * inv_sqrt_dk + 2.0 * l2_reg * ps["q"]
                dk_h = np.einsum("nhk,hd->nkhd", dlogits, ps["q"]) * inv_sqrt_dk
                dk_flat = dk_h.reshape(N_b, K, L3_KEY_DIM)
                g_WK += np.einsum("nke,nkd->ed", dk_flat, Xb) / n_ids
                g_bK += np.sum(dk_flat, axis=(0, 1)) / n_ids

                # Adam step for per-ID params
                grads_sl = {
                    "q": g_q, "a_bias": g_a_bias, "gamma_raw": g_gamma_raw,
                    "theta_gate": g_theta, "W_V": g_WV, "b_V": g_bV,
                }
                for pname, gr in grads_sl.items():
                    mp = m_p[sl][pname]
                    vp = v_p[sl][pname]
                    mp *= beta1
                    mp += (1.0 - beta1) * gr
                    vp *= beta2
                    vp += (1.0 - beta2) * (gr * gr)
                    params[sl][pname] -= lr * (mp / bc1) / (np.sqrt(vp / bc2) + adam_eps)

            # Adam step for shared W_K, b_K
            g_WK += 2.0 * l2_reg * W_K
            m_WK = beta1 * m_WK + (1.0 - beta1) * g_WK
            v_WK = beta2 * v_WK + (1.0 - beta2) * (g_WK * g_WK)
            W_K -= lr * (m_WK / bc1) / (np.sqrt(v_WK / bc2) + adam_eps)

            m_bK = beta1 * m_bK + (1.0 - beta1) * g_bK
            v_bK = beta2 * v_bK + (1.0 - beta2) * (g_bK * g_bK)
            b_K -= lr * (m_bK / bc1) / (np.sqrt(v_bK / bc2) + adam_eps)

        sel_loss = _eval_es_loss()
        if sel_loss < best_sel_loss - 1e-5:
            best_sel_loss = sel_loss
            best_state = {
                "W_K": W_K.copy(),
                "b_K": b_K.copy(),
                "params": {sl: {k: v.copy() for k, v in d.items()} for sl, d in params.items()},
            }
            bad_epochs = 0
        else:
            bad_epochs += 1
            if bad_epochs >= patience:
                break

    # Restore best B1_es early-stopping checkpoint
    W_K_best = best_state["W_K"].astype(np.float32)
    b_K_best = best_state["b_K"].astype(np.float32)
    params_best = best_state["params"]

    # Pass 1 -> Pass 2 partner re-pruning strictly on `B1_fit -> B1_es` (BEFORE ever touching `B1_gate`!)
    if _refine_pass:
        es_active_map: Dict[int, List[int]] = {}
        for sl in train_slots:
            ps = params_best[sl]
            es_d = ctx.tensors["es"][sl]
            pred_es, _ = _attn_forward_batch(
                es_d["X"].astype(np.float64), es_d["M"], es_d["A_ms"].astype(np.float64),
                W_K_best.astype(np.float64), b_K_best.astype(np.float64),
                ps["q"], ps["a_bias"], ps["gamma_raw"], ps["theta_gate"], ps["W_V"], ps["b_V"],
            )
            prov_b = _provisional_es_active_bytes(ctx, sl, pred_es)
            if prov_b:
                es_active_map[sl] = prov_b
        if es_active_map:
            ctx_ref = _refine_ctx_for_active_bytes(ctx, es_active_map)
            if ctx_ref is not None:
                return fit_level3_attn(
                    split, id_to_slot, ctx=ctx_ref, eps_res=eps_res, seed=seed,
                    lr=lr, l2_reg=l2_reg, batch_size=batch_size, max_epochs=max_epochs,
                    patience=patience, p_drop=p_drop, _refine_pass=False,
                )

    # 3. Evaluate final frozen model STRICTLY ONCE on held-out `B1_gate` (+ global BH-FDR q=0.01)
    #    and calibrate thresholds independently on `B1_cal` + `Bloco 2`
    slot_preds: Dict[int, Tuple[np.ndarray, np.ndarray, Optional[np.ndarray]]] = {}
    for sl in train_slots:
        ps = params_best[sl]
        gate_d = ctx.tensors["gate"][sl]
        cal_d = ctx.tensors["cal"][sl]
        b2_d = ctx.tensors["bloco2"].get(sl)

        pred_gate, _ = _attn_forward_batch(
            gate_d["X"].astype(np.float64), gate_d["M"], gate_d["A_ms"].astype(np.float64),
            W_K_best.astype(np.float64), b_K_best.astype(np.float64),
            ps["q"], ps["a_bias"], ps["gamma_raw"], ps["theta_gate"], ps["W_V"], ps["b_V"],
        )
        pred_cal, _ = _attn_forward_batch(
            cal_d["X"].astype(np.float64), cal_d["M"], cal_d["A_ms"].astype(np.float64),
            W_K_best.astype(np.float64), b_K_best.astype(np.float64),
            ps["q"], ps["a_bias"], ps["gamma_raw"], ps["theta_gate"], ps["W_V"], ps["b_V"],
        )
        pred_b2 = None
        if b2_d is not None and len(b2_d["Y"]) > 0:
            pred_b2, _ = _attn_forward_batch(
                b2_d["X"].astype(np.float64), b2_d["M"], b2_d["A_ms"].astype(np.float64),
                W_K_best.astype(np.float64), b_K_best.astype(np.float64),
                ps["q"], ps["a_bias"], ps["gamma_raw"], ps["theta_gate"], ps["W_V"], ps["b_V"],
            )
        slot_preds[sl] = (pred_gate, pred_cal, pred_b2)

    gated = _gate_and_calibrate_all_slots(ctx, slot_preds, eps_res=eps_res)
    cal_records = []
    sel_report: Dict[str, Any] = {}
    saved_per_slot: Dict[int, Dict[str, Any]] = {}

    for sl in train_slots:
        ps = params_best[sl]
        mask, sigma_l3, tau_soft, tau_s2, bdiag = gated[sl]
        K = len(ctx.partner_slots[sl])
        cid_hex = f"0x{ctx.slot_to_id[sl]:03X}"
        sel_report[cid_hex] = {
            "slot": sl,
            "num_partners": K,
            "l3_active_mask": mask,
            "tau_l3_soft": round(tau_soft, 3),
            "tau_l3_s2": round(tau_s2, 3),
            "gamma": [round(float(x), 4) for x in _softplus(ps["gamma_raw"])],
            "bytes": bdiag,
        }
        if mask != 0:
            a_pad = np.zeros((L3_ATTN_HEADS, L3_MAX_PARTNERS), dtype=np.float32)
            a_pad[:, :K] = ps["a_bias"].astype(np.float32)
            wv_pad = np.zeros((L3_MAX_PARTNERS, L3_OUT_DIM, 8), dtype=np.float32)
            wv_pad[:K] = ps["W_V"].astype(np.float32)
            bv_pad = np.zeros((L3_MAX_PARTNERS, L3_OUT_DIM), dtype=np.float32)
            bv_pad[:K] = ps["b_V"].astype(np.float32)
            gam = _softplus(ps["gamma_raw"]).astype(np.float32)
            hg = _sigmoid(ps["theta_gate"]).astype(np.float32)
            q_f = ps["q"].astype(np.float32)

            rec = {
                "partner_slots": list(ctx.partner_slots[sl]),
                "q": q_f, "a_bias": a_pad, "gamma": gam, "head_gate": hg,
                "W_V": wv_pad, "b_V": bv_pad,
                "mask": mask, "sigma_l3": sigma_l3, "tau_soft": tau_soft, "tau_s2": tau_s2,
            }
            saved_per_slot[sl] = rec
            cal_records.append((sl, rec))

    eng = Level3CrossIdC(
        variant=L3_VAR_ATTN,
        max_calibrated=max(1, len(cal_records)),
        eps_res=eps_res,
    )
    eng.id_to_slot = dict(id_to_slot)
    eng.slot_mu_dt_ns = dict(ctx.slot_mu_dt_ns)
    for sl in ctx.slot_mu:
        eng.set_slot_stats(sl, ctx.slot_mu[sl], ctx.slot_inv_std[sl], ctx.slot_t_max_ns[sl])
    eng.set_shared_key(W_K_best, b_K_best)
    for sl, rec in cal_records:
        eng.set_attn_weights(
            sl, rec["partner_slots"], rec["q"], rec["a_bias"], rec["gamma"],
            rec["head_gate"], rec["W_V"], rec["b_V"],
        )
        eng.set_id_cal(sl, rec["sigma_l3"], rec["tau_soft"], rec["tau_s2"], rec["mask"])

    return FittedLevel3Artifacts(
        variant_name="L3_ATTN",
        engine=eng,
        ctx=ctx,
        selection_report=sel_report,
        attn_params={"W_K": W_K_best, "b_K": b_K_best, "per_slot": saved_per_slot},
    )


def clone_attn_as_fifo16(attn_art: FittedLevel3Artifacts) -> FittedLevel3Artifacts:
    """Create the controlled `L3_ATTN_FIFO16` ablation sharing identically the trained `L3_ATTN` weights."""
    assert attn_art.attn_params is not None
    ctx = attn_art.ctx
    per_slot = attn_art.attn_params["per_slot"]
    eng = Level3CrossIdC(
        variant=L3_VAR_ATTN_FIFO,
        max_calibrated=max(1, len(per_slot)),
        eps_res=attn_art.engine.eps_res,
    )
    eng.id_to_slot = dict(attn_art.engine.id_to_slot)
    eng.slot_mu_dt_ns = dict(ctx.slot_mu_dt_ns)
    for sl in ctx.slot_mu:
        eng.set_slot_stats(sl, ctx.slot_mu[sl], ctx.slot_inv_std[sl], ctx.slot_t_max_ns[sl])
    eng.set_shared_key(attn_art.attn_params["W_K"], attn_art.attn_params["b_K"])
    for sl, rec in per_slot.items():
        eng.set_attn_weights(
            sl, rec["partner_slots"], rec["q"], rec["a_bias"], rec["gamma"],
            rec["head_gate"], rec["W_V"], rec["b_V"],
        )
        eng.set_id_cal(sl, rec["sigma_l3"], rec["tau_soft"], rec["tau_s2"], rec["mask"])

    return FittedLevel3Artifacts(
        variant_name="L3_ATTN_FIFO16",
        engine=eng,
        ctx=ctx,
        selection_report=dict(attn_art.selection_report),
        attn_params=attn_art.attn_params,
    )


def numpy_eval_phase_a_reference(
    variant: int,
    partner_x_norm: np.ndarray,   # (K, 8)
    partner_valid: np.ndarray,    # (K,) bool
    partner_age_ms: np.ndarray,   # (K,) float32
    W_K: Optional[np.ndarray] = None,
    b_K: Optional[np.ndarray] = None,
    q: Optional[np.ndarray] = None,
    a_bias: Optional[np.ndarray] = None,
    gamma: Optional[np.ndarray] = None,
    head_gate: Optional[np.ndarray] = None,
    W_V: Optional[np.ndarray] = None,
    b_V: Optional[np.ndarray] = None,
    W_lin: Optional[np.ndarray] = None,
    b_lin: Optional[np.ndarray] = None,
    tau0_ms: float = 10.0,
) -> Tuple[bool, np.ndarray]:
    """Pure-NumPy reference implementation of `level3_eval_phase_a` for exact T4 parity verification."""
    K = len(partner_valid)
    if not np.any(partner_valid):
        return False, np.zeros(L3_OUT_DIM, dtype=np.float32)

    if variant == L3_VAR_LINEAR:
        assert W_lin is not None and b_lin is not None
        x_cat = np.zeros(L3_MAX_PARTNERS * 8, dtype=np.float64)
        for p in range(K):
            if partner_valid[p]:
                x_cat[p * 8 : (p + 1) * 8] = partner_x_norm[p].astype(np.float64)
        pred = W_lin.astype(np.float64) @ x_cat + b_lin.astype(np.float64)
        return True, pred.astype(np.float32)

    assert W_K is not None and b_K is not None and q is not None and a_bias is not None
    assert gamma is not None and head_gate is not None and W_V is not None and b_V is not None

    inv_sqrt_dk = 1.0 / np.sqrt(float(L3_ATTN_DK))
    k_proj = partner_x_norm.astype(np.float64) @ W_K.astype(np.float64).T + b_K.astype(np.float64)[None, :]
    log_age = np.log1p(partner_age_ms.astype(np.float64) / tau0_ms)

    alpha = np.zeros((L3_ATTN_HEADS, K), dtype=np.float64)
    for h in range(L3_ATTN_HEADS):
        logits = np.full(K, -1e30, dtype=np.float64)
        kh = k_proj[:, h * L3_ATTN_DK : (h + 1) * L3_ATTN_DK]
        for p in range(K):
            if partner_valid[p]:
                logits[p] = (
                    float(np.dot(q[h].astype(np.float64), kh[p])) * inv_sqrt_dk
                    + float(a_bias[h, p])
                    - float(gamma[h]) * float(log_age[p])
                )
        m_e = float(np.max(logits))
        ex = np.where(partner_valid, np.exp(logits - m_e), 0.0)
        alpha[h] = ex / np.sum(ex)

    y_h0 = np.zeros(L3_OUT_DIM, dtype=np.float64)
    y_h1 = np.zeros(L3_OUT_DIM, dtype=np.float64)
    for p in range(K):
        if not partner_valid[p]:
            continue
        vp = W_V[p].astype(np.float64) @ partner_x_norm[p].astype(np.float64) + b_V[p].astype(np.float64)
        y_h0 += alpha[0, p] * vp
        y_h1 += alpha[1, p] * vp
    hg = head_gate.astype(np.float64)
    pred = hg * y_h0 + (1.0 - hg) * y_h1
    return True, pred.astype(np.float32)
