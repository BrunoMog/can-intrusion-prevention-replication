"""Level 2 Causal Intra-ID Predictors (Python Trainers + ctypes Wrapper for `liblevel2_predictor.so`).

Implements strictly chronological Bloco-1 training (internal 80/20 validation inside Bloco 1,
zero Bloco 2 / Bloco 3 leakage) for all three Marco 2 architectural variants:
  - Variant 2a: `AR(k=4)` linear Ridge per CAN ID (`float32`: 57.8 KB / `int16`: ~28.9 KB for 85 IDs)
  - Variant 2b-PerID: Residual `Micro-MLP` `33 -> 16 (ReLU) -> 5` per ID (`float32`: 213.9 KB / `int16`: ~107 KB)
  - Variant 2b-Shared: Shared residual `Micro-MLP` `[Emb(8) || z_33] = 41 -> 24 (ReLU) -> 5` (`8.63 KB` total!)
"""

from __future__ import annotations

import ctypes
import os
import subprocess
from typing import Dict, List, Optional, Tuple

import numpy as np

from datasets_chrono import CanTrace
from ips_caches import IpsCachesC11

V2_DIR = os.path.dirname(os.path.abspath(__file__))
_L2_SO = os.path.join(V2_DIR, "liblevel2_predictor.so")
_L2_SRC = os.path.join(V2_DIR, "csrc", "level2_predictor.c")
_L2_HDR = os.path.join(V2_DIR, "csrc", "level2_predictor.h")

L2_VAR_AR_F32 = 0
L2_VAR_AR_I16 = 1
L2_VAR_MLP_PERID_F32 = 2
L2_VAR_MLP_PERID_I16 = 3
L2_VAR_MLP_SHARED_F32 = 4

L2_ZONE_SAFE = 0
L2_ZONE_SOFT = 1

L2_MAX_SLOTS = 128

_L2_LIB: Optional[ctypes.CDLL] = None


class Level2PhaseB1ResultC(ctypes.Structure):
    _fields_ = [
        ("l2_zone", ctypes.c_uint8),
        ("ready", ctypes.c_uint8),
        ("r_l2", ctypes.c_float),
    ]


def _ensure_l2_lib() -> ctypes.CDLL:
    global _L2_LIB
    if _L2_LIB is not None:
        return _L2_LIB
    if (
        not os.path.exists(_L2_SO)
        or os.path.getmtime(_L2_SRC) > os.path.getmtime(_L2_SO)
        or os.path.getmtime(_L2_HDR) > os.path.getmtime(_L2_SO)
    ):
        subprocess.run(["make", "-C", V2_DIR, "liblevel2_predictor.so"], check=True)

    lib = ctypes.CDLL(_L2_SO)
    f32_p = ctypes.POINTER(ctypes.c_float)
    i16_p = ctypes.POINTER(ctypes.c_int16)
    u8_p = ctypes.POINTER(ctypes.c_uint8)
    u32_p = ctypes.POINTER(ctypes.c_uint32)
    u64_p = ctypes.POINTER(ctypes.c_uint64)

    lib.level2_create.argtypes = [ctypes.c_uint8, ctypes.c_float]
    lib.level2_create.restype = ctypes.c_void_p

    lib.level2_destroy.argtypes = [ctypes.c_void_p]
    lib.level2_destroy.restype = None

    lib.level2_reset_histories.argtypes = [ctypes.c_void_p]
    lib.level2_reset_histories.restype = None

    lib.level2_memory_bytes.argtypes = [ctypes.c_void_p]
    lib.level2_memory_bytes.restype = ctypes.c_size_t

    lib.level2_active_weights_bytes.argtypes = [ctypes.c_void_p, ctypes.c_uint32]
    lib.level2_active_weights_bytes.restype = ctypes.c_size_t

    lib.level2_set_id_cal.argtypes = [ctypes.c_void_p, ctypes.c_int32, f32_p, ctypes.c_float]
    lib.level2_set_id_cal.restype = None

    lib.level2_set_id_masks.argtypes = [ctypes.c_void_p, ctypes.c_int32, ctypes.c_uint8, ctypes.c_uint8]
    lib.level2_set_id_masks.restype = None

    lib.level2_set_ar_f32.argtypes = [ctypes.c_void_p, ctypes.c_int32, f32_p, f32_p]
    lib.level2_set_ar_f32.restype = None

    lib.level2_set_ar_i16.argtypes = [ctypes.c_void_p, ctypes.c_int32, i16_p, f32_p, f32_p]
    lib.level2_set_ar_i16.restype = None

    lib.level2_set_mlp_perid_f32.argtypes = [ctypes.c_void_p, ctypes.c_int32, f32_p, f32_p, f32_p, f32_p]
    lib.level2_set_mlp_perid_f32.restype = None

    lib.level2_set_mlp_perid_i16.argtypes = [
        ctypes.c_void_p, ctypes.c_int32, i16_p, f32_p, f32_p, i16_p, f32_p, f32_p
    ]
    lib.level2_set_mlp_perid_i16.restype = None

    lib.level2_set_mlp_shared_f32.argtypes = [
        ctypes.c_void_p, f32_p, f32_p, f32_p, f32_p, f32_p, u8_p
    ]
    lib.level2_set_mlp_shared_f32.restype = None

    lib.level2_set_ar8_f32.argtypes = [ctypes.c_void_p, ctypes.c_int32, f32_p, f32_p]
    lib.level2_set_ar8_f32.restype = None

    lib.level2_predict_from_hist.argtypes = [
        ctypes.c_void_p, ctypes.c_int32, u8_p, ctypes.c_uint64, f32_p
    ]
    lib.level2_predict_from_hist.restype = None

    lib.level2_predict_ar8_from_hist.argtypes = [
        ctypes.c_void_p, ctypes.c_int32, u8_p, ctypes.c_uint64, f32_p
    ]
    lib.level2_predict_ar8_from_hist.restype = ctypes.c_int

    lib.level2_t2_commit_and_precompute.argtypes = [
        ctypes.c_void_p, ctypes.c_void_p, ctypes.c_uint32, ctypes.c_uint64, ctypes.c_uint64, u8_p
    ]
    lib.level2_t2_commit_and_precompute.restype = ctypes.c_int

    lib.level2_eval_phase_b1.argtypes = [
        ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int16, ctypes.c_uint8, u8_p
    ]
    lib.level2_eval_phase_b1.restype = Level2PhaseB1ResultC

    lib.level2_bench_phase_b1_ns.argtypes = [
        ctypes.c_void_p, ctypes.c_void_p, i16_p, u8_p, ctypes.c_int32, u64_p
    ]
    lib.level2_bench_phase_b1_ns.restype = ctypes.c_uint64

    lib.level2_bench_phase_c_ns.argtypes = [
        ctypes.c_void_p, ctypes.c_void_p, u32_p, u64_p, u8_p, ctypes.c_int32, u64_p
    ]
    lib.level2_bench_phase_c_ns.restype = ctypes.c_uint64

    _L2_LIB = lib
    return lib


class Level2PredictorC:
    """Managed ctypes handle to `liblevel2_predictor.so`."""

    def __init__(self, variant: int, eps_res: float = 0.5) -> None:
        self._lib = _ensure_l2_lib()
        self.variant = int(variant)
        self.eps_res = float(eps_res)
        self._handle = self._lib.level2_create(ctypes.c_uint8(variant), ctypes.c_float(eps_res))
        if not self._handle:
            raise MemoryError(f"Failed to allocate Level2Engine(variant={variant})")
        self._b8 = np.zeros(8, dtype=np.uint8)
        self._b8_p = self._b8.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8))
        self._b5 = np.zeros(5, dtype=np.uint8)
        self._b5_p = self._b5.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8))
        self._out5 = np.zeros(5, dtype=np.float32)
        self._out5_p = self._out5.ctypes.data_as(ctypes.POINTER(ctypes.c_float))
        self._out8 = np.zeros(8, dtype=np.float32)
        self._out8_p = self._out8.ctypes.data_as(ctypes.POINTER(ctypes.c_float))
        self.trained_slots: set = set()
        self.id_masks: Dict[int, Tuple[int, int]] = {}
        self.b1_val_r_l2: Dict[int, np.ndarray] = {}

    def __del__(self) -> None:
        h = getattr(self, "_handle", None)
        lib = getattr(self, "_lib", None)
        if h and lib is not None:
            lib.level2_destroy(h)
            self._handle = None

    def reset_histories(self) -> None:
        self._lib.level2_reset_histories(self._handle)

    @property
    def memory_bytes(self) -> int:
        return int(self._lib.level2_memory_bytes(self._handle))

    def active_weights_bytes(self, n_active_ids: int) -> int:
        return int(self._lib.level2_active_weights_bytes(self._handle, ctypes.c_uint32(n_active_ids)))

    def set_id_cal(self, slot: int, sigma_res: np.ndarray, tau_l2_soft: float) -> None:
        sr = np.ascontiguousarray(sigma_res, dtype=np.float32)
        self._lib.level2_set_id_cal(
            self._handle,
            ctypes.c_int32(slot),
            sr.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
            ctypes.c_float(tau_l2_soft),
        )

    def set_id_masks(self, slot: int, active_mask: int, wrap_mask: int) -> None:
        am = int(active_mask) & 0xFF
        wm = int(wrap_mask) & 0xFF
        self._lib.level2_set_id_masks(
            self._handle,
            ctypes.c_int32(slot),
            ctypes.c_uint8(am),
            ctypes.c_uint8(wm),
        )
        self.id_masks[int(slot)] = (am, wm)

    def set_ar_f32(self, slot: int, W: np.ndarray, b: np.ndarray) -> None:
        Wc = np.ascontiguousarray(W, dtype=np.float32)
        bc = np.ascontiguousarray(b, dtype=np.float32)
        assert Wc.shape == (5, 33) and bc.shape == (5,)
        self._lib.level2_set_ar_f32(
            self._handle,
            ctypes.c_int32(slot),
            Wc.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
            bc.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
        )
        self.trained_slots.add(int(slot))

    def set_ar_i16(self, slot: int, W_q: np.ndarray, scale: np.ndarray, b: np.ndarray) -> None:
        Wq = np.ascontiguousarray(W_q, dtype=np.int16)
        sc = np.ascontiguousarray(scale, dtype=np.float32)
        bc = np.ascontiguousarray(b, dtype=np.float32)
        assert Wq.shape == (5, 33) and sc.shape == (5,) and bc.shape == (5,)
        self._lib.level2_set_ar_i16(
            self._handle,
            ctypes.c_int32(slot),
            Wq.ctypes.data_as(ctypes.POINTER(ctypes.c_int16)),
            sc.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
            bc.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
        )
        self.trained_slots.add(int(slot))

    def set_mlp_perid_f32(
        self, slot: int, W1: np.ndarray, b1: np.ndarray, W2: np.ndarray, b2: np.ndarray
    ) -> None:
        W1c = np.ascontiguousarray(W1, dtype=np.float32)
        b1c = np.ascontiguousarray(b1, dtype=np.float32)
        W2c = np.ascontiguousarray(W2, dtype=np.float32)
        b2c = np.ascontiguousarray(b2, dtype=np.float32)
        assert W1c.shape == (16, 33) and b1c.shape == (16,) and W2c.shape == (5, 16) and b2c.shape == (5,)
        self._lib.level2_set_mlp_perid_f32(
            self._handle,
            ctypes.c_int32(slot),
            W1c.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
            b1c.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
            W2c.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
            b2c.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
        )
        self.trained_slots.add(int(slot))

    def set_mlp_perid_i16(
        self,
        slot: int,
        W1_q: np.ndarray,
        s1: np.ndarray,
        b1: np.ndarray,
        W2_q: np.ndarray,
        s2: np.ndarray,
        b2: np.ndarray,
    ) -> None:
        W1q = np.ascontiguousarray(W1_q, dtype=np.int16)
        s1c = np.ascontiguousarray(s1, dtype=np.float32)
        b1c = np.ascontiguousarray(b1, dtype=np.float32)
        W2q = np.ascontiguousarray(W2_q, dtype=np.int16)
        s2c = np.ascontiguousarray(s2, dtype=np.float32)
        b2c = np.ascontiguousarray(b2, dtype=np.float32)
        self._lib.level2_set_mlp_perid_i16(
            self._handle,
            ctypes.c_int32(slot),
            W1q.ctypes.data_as(ctypes.POINTER(ctypes.c_int16)),
            s1c.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
            b1c.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
            W2q.ctypes.data_as(ctypes.POINTER(ctypes.c_int16)),
            s2c.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
            b2c.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
        )
        self.trained_slots.add(int(slot))

    def set_mlp_shared_f32(
        self,
        emb: np.ndarray,
        W1: np.ndarray,
        b1: np.ndarray,
        W2: np.ndarray,
        b2: np.ndarray,
        trained_mask: np.ndarray,
    ) -> None:
        ec = np.ascontiguousarray(emb, dtype=np.float32)
        W1c = np.ascontiguousarray(W1, dtype=np.float32)
        b1c = np.ascontiguousarray(b1, dtype=np.float32)
        W2c = np.ascontiguousarray(W2, dtype=np.float32)
        b2c = np.ascontiguousarray(b2, dtype=np.float32)
        tm = np.ascontiguousarray(trained_mask, dtype=np.uint8)
        assert ec.shape == (128, 8) and W1c.shape == (24, 41) and W2c.shape == (5, 24) and tm.shape == (128,)
        self._lib.level2_set_mlp_shared_f32(
            self._handle,
            ec.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
            W1c.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
            b1c.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
            W2c.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
            b2c.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
            tm.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
        )
        self.trained_slots = set(int(i) for i in np.flatnonzero(tm))

    def set_ar8_f32(self, slot: int, W8: np.ndarray, b8: np.ndarray) -> None:
        Wc = np.ascontiguousarray(W8, dtype=np.float32)
        bc = np.ascontiguousarray(b8, dtype=np.float32)
        assert Wc.shape == (8, 33) and bc.shape == (8,)
        self._lib.level2_set_ar8_f32(
            self._handle,
            ctypes.c_int32(slot),
            Wc.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
            bc.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
        )

    def predict_from_hist(self, slot: int, hist_4x8: np.ndarray, dt_ns: int) -> np.ndarray:
        hc = np.ascontiguousarray(hist_4x8.reshape(32), dtype=np.uint8)
        self._lib.level2_predict_from_hist(
            self._handle,
            ctypes.c_int32(slot),
            hc.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
            ctypes.c_uint64(dt_ns),
            self._out5_p,
        )
        return self._out5.copy()

    def predict_ar8_from_hist(self, slot: int, hist_4x8: np.ndarray, dt_ns: int) -> Optional[np.ndarray]:
        hc = np.ascontiguousarray(hist_4x8.reshape(32), dtype=np.uint8)
        ok = int(
            self._lib.level2_predict_ar8_from_hist(
                self._handle,
                ctypes.c_int32(slot),
                hc.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
                ctypes.c_uint64(dt_ns),
                self._out8_p,
            )
        )
        return self._out8.copy() if ok else None

    def t2_commit_and_precompute(
        self, caches: IpsCachesC11, slot: int, frame_seq: int, ts_ns: int, p8: bytes
    ) -> bool:
        b = self._b8
        b[0], b[1], b[2], b[3], b[4], b[5], b[6], b[7] = (
            p8[0], p8[1], p8[2], p8[3], p8[4], p8[5], p8[6], p8[7]
        )
        return bool(
            self._lib.level2_t2_commit_and_precompute(
                self._handle,
                caches._handle,
                ctypes.c_uint32(slot),
                ctypes.c_uint64(frame_seq),
                ctypes.c_uint64(ts_ns),
                self._b8_p,
            )
        )

    def eval_phase_b1(
        self, caches: IpsCachesC11, slot: int, g_eff: int, p5: bytes
    ) -> Level2PhaseB1ResultC:
        b = self._b5
        b[0], b[1], b[2], b[3], b[4] = p5[0], p5[1], p5[2], p5[3], p5[4]
        return self._lib.level2_eval_phase_b1(
            self._handle, caches._handle, ctypes.c_int16(slot), ctypes.c_uint8(g_eff), self._b5_p
        )

    def bench_phase_b1_ns(
        self, caches: IpsCachesC11, slots: np.ndarray, payloads_5: np.ndarray
    ) -> np.ndarray:
        sl = np.ascontiguousarray(slots, dtype=np.int16)
        p5 = np.ascontiguousarray(payloads_5, dtype=np.uint8)
        out = np.empty(len(sl), dtype=np.uint64)
        self._lib.level2_bench_phase_b1_ns(
            self._handle,
            caches._handle,
            sl.ctypes.data_as(ctypes.POINTER(ctypes.c_int16)),
            p5.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
            ctypes.c_int32(len(sl)),
            out.ctypes.data_as(ctypes.POINTER(ctypes.c_uint64)),
        )
        return out

    def bench_phase_c_ns(
        self, caches: IpsCachesC11, slots: np.ndarray, ts_ns: np.ndarray, payloads_8: np.ndarray
    ) -> np.ndarray:
        sl = np.ascontiguousarray(slots, dtype=np.uint32)
        ts = np.ascontiguousarray(ts_ns, dtype=np.uint64)
        p8 = np.ascontiguousarray(payloads_8, dtype=np.uint8)
        out = np.empty(len(sl), dtype=np.uint64)
        committed = int(
            self._lib.level2_bench_phase_c_ns(
                self._handle,
                caches._handle,
                sl.ctypes.data_as(ctypes.POINTER(ctypes.c_uint32)),
                ts.ctypes.data_as(ctypes.POINTER(ctypes.c_uint64)),
                p8.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
                ctypes.c_int32(len(sl)),
                out.ctypes.data_as(ctypes.POINTER(ctypes.c_uint64)),
            )
        )
        assert committed == len(sl), f"Phase C benchmark skipped commits: {committed}/{len(sl)}"
        return out


# ==============================================================================
# Causal Window Builder & Quantization Helpers
# ==============================================================================


def quantize_matrix_int16_per_row(W: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """Symmetric per-row int16 quantization: W ~ W_q * scale[:, None]."""
    W32 = np.asarray(W, dtype=np.float32)
    max_abs = np.max(np.abs(W32), axis=1)
    scales = np.where(max_abs > 1e-12, max_abs / 32767.0, 1.0).astype(np.float32)
    W_q = np.clip(np.rint(W32 / scales[:, None]), -32767, 32767).astype(np.int16)
    return W_q, scales


def classify_id_byte_regimes_bloco1(
    trace: CanTrace,
    id_to_slot: Dict[int, int],
    min_samples: int = 80,
) -> Dict[int, Tuple[int, int]]:
    """Classify each CAN ID byte strictly on Bloco 1 into `(active_mask, wrap_mask)`.

    Active bytes (`active_mask` bit=1):
      - `CONST`: zero variance in Bloco 1
      - `SMOOTH`: continuous linear physical byte (`p95(|circ_dx|) <= 16`, no >128 jumps)
      - `WRAP`: modulo-256 smooth physical counter/encoder (`p95(|circ_dx|) <= 16`, `max|raw_dx| > 128`, `max|circ_dx| <= 32`)
    Excluded bytes (`active_mask` bit=0, left to phase-invariant L0/L1/S2-static):
      - `MUX`: deterministic lag-2/3/4 multiplexed selector/counter (`eq_{2,3,4} >= 0.85` & `eq_1 < 0.25`)
      - `SWITCH`: discrete large jump (`max|raw_dx| > 128` & `max|circ_dx| > 32`)
      - `NOISY`: fast-wrapping LSB / CRC / checksum (`p95(|circ_dx|) > 16`)
    """
    out: Dict[int, Tuple[int, int]] = {}
    cids = trace.can_id
    pay = trace.payload

    for cid, slot in id_to_slot.items():
        idx = np.flatnonzero(cids == cid)
        if len(idx) < min_samples:
            continue
        d = pay[idx].astype(np.int32)
        raw_step = np.abs(np.diff(d, axis=0))
        circ_step = np.minimum(raw_step, 256 - raw_step)
        span = np.max(d, axis=0) - np.min(d, axis=0)
        p95_c = np.quantile(circ_step, 0.95, axis=0)
        max_raw = np.max(raw_step, axis=0)
        max_c = np.max(circ_step, axis=0)

        eq1 = np.mean(d[1:] == d[:-1], axis=0)
        eq2 = np.mean(d[2:] == d[:-2], axis=0)
        eq3 = np.mean(d[3:] == d[:-3], axis=0)
        eq4 = np.mean(d[4:] == d[:-4], axis=0)
        is_mux = ((eq4 >= 0.85) | (eq2 >= 0.85) | (eq3 >= 0.85)) & (eq1 < 0.25)

        am = 0
        wm = 0
        for b in range(8):
            if span[b] == 0:
                am |= 1 << b
            elif is_mux[b]:
                continue
            elif p95_c[b] <= 16:
                if max_raw[b] > 128 and max_c[b] <= 32:
                    am |= 1 << b
                    wm |= 1 << b
                elif max_raw[b] > 128 and max_c[b] > 32:
                    continue
                else:
                    am |= 1 << b
        out[slot] = (am, wm)
    return out


def _compute_abs_err_bytes(
    y_true_norm: np.ndarray,
    y_pred_norm: np.ndarray,
    wrap_mask: int,
) -> np.ndarray:
    """Per-byte absolute error in byte units, using circular distance on `wrap_mask` bytes."""
    out_dim = y_true_norm.shape[1]
    err = np.empty_like(y_true_norm, dtype=np.float32)
    for b in range(out_dim):
        if (wrap_mask >> b) & 1:
            raw = np.abs((y_true_norm[:, b] - y_pred_norm[:, b]) * 256.0) % 256.0
            err[:, b] = np.minimum(raw, 256.0 - raw)
        else:
            err[:, b] = np.abs(y_true_norm[:, b] * 255.0 - np.clip(y_pred_norm[:, b], 0.0, 1.0) * 255.0)
    return err


def _robust_sigma_res(abs_err: np.ndarray) -> np.ndarray:
    """Robust per-byte residual scale (immune to wrap spikes and zero-variance collapse)."""
    mad = 1.4826 * np.median(abs_err, axis=0)
    p95_half = 0.5 * np.quantile(abs_err, 0.95, axis=0)
    return np.maximum(np.maximum(mad, p95_half), 0.5).astype(np.float32)


def _compute_masked_max_r(
    abs_err: np.ndarray,
    sigma_res: np.ndarray,
    active_mask: int,
    eps_res: float = 0.5,
) -> np.ndarray:
    """Compute per-sample max standardized residual over `active_mask` bytes."""
    out_dim = abs_err.shape[1]
    max_r = np.zeros(len(abs_err), dtype=np.float32)
    for b in range(out_dim):
        if not ((active_mask >> b) & 1):
            continue
        r = abs_err[:, b] / (sigma_res[b] + eps_res)
        max_r = np.maximum(max_r, r)
    return max_r


def build_per_id_causal_windows(
    trace: CanTrace,
    id_to_slot: Dict[int, int],
    min_samples: int = 80,
    wrap_masks: Optional[Dict[int, int]] = None,
) -> Dict[int, Tuple[np.ndarray, np.ndarray]]:
    """Build causal `(Z_33, Y_8)` arrays in float32 per ID slot (`Z` in [0,1] + log1p(dt_ms), `Y` in [0,1]).

    For bytes flagged in `wrap_masks[slot]`, locally unwraps lags `k=0..3` and target `Y`
    relative to `hist[0]` (`0.5 + wrap_diff(x, hist[0]) / 256.0`) with exact C parity.
    """
    out: Dict[int, Tuple[np.ndarray, np.ndarray]] = {}
    cids = trace.can_id
    ts = trace.ts_ns
    pay = trace.payload

    for cid, slot in id_to_slot.items():
        idx = np.flatnonzero(cids == cid)
        m = len(idx)
        if m < min_samples + 4:
            continue
        p_raw = pay[idx].astype(np.int32)
        p_norm = p_raw.astype(np.float32) * (1.0 / 255.0)
        ts_id = ts[idx]
        dts_ms = np.maximum(0.0, np.diff(ts_id).astype(np.float64) * 1e-6)
        log_dt = np.log1p(dts_ms).astype(np.float32)

        n_win = m - 4
        Z = np.empty((n_win, 33), dtype=np.float32)
        # hist[0] = t-1, hist[1] = t-2, hist[2] = t-3, hist[3] = t-4
        Z[:, 0:8] = p_norm[3 : m - 1]
        Z[:, 8:16] = p_norm[2 : m - 2]
        Z[:, 16:24] = p_norm[1 : m - 3]
        Z[:, 24:32] = p_norm[0 : m - 4]
        Z[:, 32] = log_dt[2 : m - 2]  # dt between t-2 and t-1 (strictly causal at precompute time t-1!)
        Y = p_norm[4:m].copy()

        wm = wrap_masks.get(slot, 0) if wrap_masks is not None else 0
        if wm != 0:
            h0 = p_raw[3 : m - 1]  # anchor byte at t-1
            for b in range(8):
                if (wm >> b) & 1:
                    h0_b = h0[:, b]
                    Z[:, 0 * 8 + b] = 0.5
                    for k, slc in ((1, slice(2, m - 2)), (2, slice(1, m - 3)), (3, slice(0, m - 4))):
                        d = ((p_raw[slc, b] - h0_b + 128) % 256) - 128
                        Z[:, k * 8 + b] = (0.5 + d.astype(np.float32) * (1.0 / 256.0))
                    dy = ((p_raw[4:m, b] - h0_b + 128) % 256) - 128
                    Y[:, b] = (0.5 + dy.astype(np.float32) * (1.0 / 256.0))

        out[slot] = (Z, Y)
    return out


# ==============================================================================
# Variant 2a Trainer: Closed-Form Ridge AR(k=4) per CAN ID
# ==============================================================================


def _fit_ridge_closed_form(
    Z_tr: np.ndarray, Y_tr: np.ndarray, Z_va: np.ndarray, Y_va: np.ndarray
) -> Tuple[np.ndarray, np.ndarray]:
    """Select optimal L2 lambda PER OUTPUT BYTE on internal chronological validation split (Bloco 1 tail)."""
    n_tr, d = Z_tr.shape
    out_dim = Y_tr.shape[1]
    X_tr = np.hstack([Z_tr, np.ones((n_tr, 1), dtype=np.float64)])
    X_va = np.hstack([Z_va, np.ones((len(Z_va), 1), dtype=np.float64)])
    XtX = X_tr.T @ X_tr
    XtY = X_tr.T @ Y_tr.astype(np.float64)

    reg_eye = np.eye(d + 1, dtype=np.float64)
    reg_eye[d, d] = 0.0  # Do not regularize bias term

    best_loss = np.full(out_dim, float("inf"), dtype=np.float64)
    best_theta = np.zeros((d + 1, out_dim), dtype=np.float64)
    for lam in (1e-3, 1e-2, 1e-1, 1.0, 10.0, 50.0):
        theta = np.linalg.solve(XtX + lam * reg_eye, XtY)
        pred_va = np.clip(X_va @ theta, 0.0, 1.0)
        mse_col = np.mean((pred_va - Y_va) ** 2, axis=0)
        better = mse_col < best_loss
        if np.any(better):
            best_loss[better] = mse_col[better]
            best_theta[:, better] = theta[:, better]

    W = best_theta[:d, :].T.astype(np.float32)  # (out_dim, 33)
    b = best_theta[d, :].astype(np.float32)     # (out_dim,)
    return W, b


def fit_level2_ar4(
    train_trace: CanTrace,
    id_to_slot: Dict[int, int],
    quantize_i16: bool = False,
    fit_ar8: bool = False,
    min_samples: int = 80,
    use_byte_regimes: bool = True,
) -> Tuple[Level2PredictorC, Dict[int, np.ndarray]]:
    """Fit Variant 2a (`AR(k=4)` linear Ridge) strictly on Bloco 1."""
    variant = L2_VAR_AR_I16 if quantize_i16 else L2_VAR_AR_F32
    eng = Level2PredictorC(variant=variant)
    masks = (
        classify_id_byte_regimes_bloco1(train_trace, id_to_slot, min_samples=min_samples)
        if use_byte_regimes
        else {}
    )
    wrap_masks = {sl: wm for sl, (_, wm) in masks.items()}
    windows = build_per_id_causal_windows(
        train_trace, id_to_slot, min_samples=min_samples, wrap_masks=wrap_masks if use_byte_regimes else None
    )
    sigma_res_map: Dict[int, np.ndarray] = {}

    for slot, (Z, Y8) in windows.items():
        am, wm = masks.get(slot, (0xFF, 0x00))
        eng.set_id_masks(slot, am, wm)

        n = len(Z)
        split = max(20, int(0.8 * n))
        Z_tr, Z_va = Z[:split], Z[split:]
        Y5_tr, Y5_va = Y8[:split, :5], Y8[split:, :5]

        W5, b5 = _fit_ridge_closed_form(Z_tr, Y5_tr, Z_va, Y5_va)
        if quantize_i16:
            Wq, sc = quantize_matrix_int16_per_row(W5)
            eng.set_ar_i16(slot, Wq, sc, b5)
            pred_va_norm = (Z_va @ (Wq.astype(np.float32) * sc[:, None]).T) + b5[None, :]
        else:
            eng.set_ar_f32(slot, W5, b5)
            pred_va_norm = (Z_va @ W5.T) + b5[None, :]

        res_va = _compute_abs_err_bytes(Y5_va, pred_va_norm, wm)
        sigma_res = _robust_sigma_res(res_va)
        sigma_res_map[slot] = sigma_res
        eng.b1_val_r_l2[slot] = _compute_masked_max_r(res_va, sigma_res, am, eps_res=eng.eps_res)
        eng.set_id_cal(slot, sigma_res, 6.0)

        if fit_ar8:
            W8, b8 = _fit_ridge_closed_form(Z_tr, Y8[:split], Z_va, Y8[split:])
            eng.set_ar8_f32(slot, W8, b8)

    return eng, sigma_res_map


# ==============================================================================
# Variant 2b-PerID Trainer: Residual Micro-MLP (33 -> 16 ReLU -> 5) in Pure NumPy
# ==============================================================================


def _train_residual_mlp_adam(
    Z_tr: np.ndarray,
    Y_tr: np.ndarray,
    Z_va: np.ndarray,
    Y_va: np.ndarray,
    hidden: int = 16,
    epochs: int = 40,
    lr: float = 3e-3,
    wd: float = 1e-4,
    batch_size: int = 128,
    seed: int = 42,
    active_mask: int = 0x1F,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Vectorized NumPy Adam trainer for residual MLP: y_hat = z[:, :5] + W2 @ ReLU(W1 @ z + b1) + b2."""
    rng = np.random.default_rng(seed)
    n_tr, in_dim = Z_tr.shape
    out_dim = Y_tr.shape[1]

    out_w = np.array([1.0 if ((active_mask >> o) & 1) else 0.0 for o in range(out_dim)], dtype=np.float32)
    if float(np.sum(out_w)) == 0.0:
        out_w[:] = 1.0
    active_cnt = float(np.sum(out_w))

    # Target residual delta = y - last_payload (bytes 0..4)
    D_tr = (Y_tr - Z_tr[:, :out_dim]).astype(np.float32)
    D_va = (Y_va - Z_va[:, :out_dim]).astype(np.float32)

    # He init for W1, near-zero init for W2 so initial predictor starts at identity (last_payload)
    W1 = (rng.standard_normal((hidden, in_dim)) * np.sqrt(2.0 / in_dim)).astype(np.float32)
    b1 = np.zeros(hidden, dtype=np.float32)
    W2 = (rng.standard_normal((out_dim, hidden)) * 0.01).astype(np.float32)
    b2 = np.zeros(out_dim, dtype=np.float32)

    params = [W1, b1, W2, b2]
    m_adam = [np.zeros_like(p) for p in params]
    v_adam = [np.zeros_like(p) for p in params]
    beta1, beta2, eps = 0.9, 0.999, 1e-8
    step = 0

    best_va_loss = float(np.mean(((D_va) ** 2) * out_w[None, :]))
    best_weights = [p.copy() for p in params]

    for ep in range(epochs):
        perm = rng.permutation(n_tr)
        for start in range(0, n_tr, batch_size):
            idx = perm[start : start + batch_size]
            xb = Z_tr[idx]
            db = D_tr[idx]
            bs = float(len(idx))

            # Forward
            pre = xb @ W1.T + b1[None, :]
            h = np.maximum(0.0, pre)
            out = h @ W2.T + b2[None, :]
            diff = (out - db) * out_w[None, :] * (2.0 / (bs * active_cnt))

            # Backward
            gW2 = diff.T @ h + wd * W2
            gb2 = np.sum(diff, axis=0)
            dh = diff @ W2
            dpre = dh * (pre > 0.0)
            gW1 = dpre.T @ xb + wd * W1
            gb1 = np.sum(dpre, axis=0)

            grads = [gW1, gb1, gW2, gb2]
            step += 1
            bc1 = 1.0 - beta1 ** step
            bc2 = 1.0 - beta2 ** step
            for k in range(4):
                m_adam[k] = beta1 * m_adam[k] + (1.0 - beta1) * grads[k]
                v_adam[k] = beta2 * v_adam[k] + (1.0 - beta2) * (grads[k] ** 2)
                params[k] -= lr * (m_adam[k] / bc1) / (np.sqrt(v_adam[k] / bc2) + eps)

        # Validation check
        h_va = np.maximum(0.0, Z_va @ W1.T + b1[None, :])
        pred_d_va = h_va @ W2.T + b2[None, :]
        va_loss = float(np.mean(((pred_d_va - D_va) ** 2) * out_w[None, :]))
        if va_loss < best_va_loss:
            best_va_loss = va_loss
            best_weights = [p.copy() for p in params]

    return best_weights[0], best_weights[1], best_weights[2], best_weights[3]


def fit_level2_mlp_perid(
    train_trace: CanTrace,
    id_to_slot: Dict[int, int],
    quantize_i16: bool = False,
    epochs: int = 35,
    min_samples: int = 80,
    use_byte_regimes: bool = True,
) -> Tuple[Level2PredictorC, Dict[int, np.ndarray]]:
    """Fit Variant 2b-PerID (`33 -> 16 -> 5` residual Micro-MLP) strictly on Bloco 1."""
    variant = L2_VAR_MLP_PERID_I16 if quantize_i16 else L2_VAR_MLP_PERID_F32
    eng = Level2PredictorC(variant=variant)
    masks = (
        classify_id_byte_regimes_bloco1(train_trace, id_to_slot, min_samples=min_samples)
        if use_byte_regimes
        else {}
    )
    wrap_masks = {sl: wm for sl, (_, wm) in masks.items()}
    windows = build_per_id_causal_windows(
        train_trace, id_to_slot, min_samples=min_samples, wrap_masks=wrap_masks if use_byte_regimes else None
    )
    sigma_res_map: Dict[int, np.ndarray] = {}

    for slot, (Z, Y8) in windows.items():
        am, wm = masks.get(slot, (0xFF, 0x00))
        eng.set_id_masks(slot, am, wm)

        n = len(Z)
        split = max(20, int(0.8 * n))
        # Cap huge IDs to 6,000 most recent Bloco-1 windows for fast deterministic training
        Z_tr = Z[max(0, split - 6000) : split]
        Y5_tr = Y8[max(0, split - 6000) : split, :5]
        Z_va = Z[split:]
        Y5_va = Y8[split:, :5]

        W1, b1, W2, b2 = _train_residual_mlp_adam(
            Z_tr, Y5_tr, Z_va, Y5_va, hidden=16, epochs=epochs, seed=42 + slot, active_mask=am
        )

        if quantize_i16:
            W1q, s1 = quantize_matrix_int16_per_row(W1)
            W2q, s2 = quantize_matrix_int16_per_row(W2)
            eng.set_mlp_perid_i16(slot, W1q, s1, b1, W2q, s2, b2)
            W1_eff = W1q.astype(np.float32) * s1[:, None]
            W2_eff = W2q.astype(np.float32) * s2[:, None]
        else:
            eng.set_mlp_perid_f32(slot, W1, b1, W2, b2)
            W1_eff, W2_eff = W1, W2

        h_va = np.maximum(0.0, Z_va @ W1_eff.T + b1[None, :])
        delta_va = h_va @ W2_eff.T + b2[None, :]
        pred_va_norm = Z_va[:, :5] + delta_va
        res_va = _compute_abs_err_bytes(Y5_va, pred_va_norm, wm)
        sigma_res = _robust_sigma_res(res_va)
        sigma_res_map[slot] = sigma_res
        eng.b1_val_r_l2[slot] = _compute_masked_max_r(res_va, sigma_res, am, eps_res=eng.eps_res)
        eng.set_id_cal(slot, sigma_res, 6.0)

    return eng, sigma_res_map


# ==============================================================================
# Variant 2b-Shared Trainer: Compact Shared Residual MLP ([Emb(8) || z_33] -> 24 -> 5, 8.63 KB)
# ==============================================================================


def fit_level2_mlp_shared(
    train_trace: CanTrace,
    id_to_slot: Dict[int, int],
    epochs: int = 30,
    min_samples: int = 80,
    max_per_id: int = 2500,
    use_byte_regimes: bool = True,
) -> Tuple[Level2PredictorC, Dict[int, np.ndarray]]:
    """Fit Variant 2b-Shared (`8.63 KB` total across all 128 IDs) strictly on Bloco 1."""
    eng = Level2PredictorC(variant=L2_VAR_MLP_SHARED_F32)
    masks = (
        classify_id_byte_regimes_bloco1(train_trace, id_to_slot, min_samples=min_samples)
        if use_byte_regimes
        else {}
    )
    wrap_masks = {sl: wm for sl, (_, wm) in masks.items()}
    windows = build_per_id_causal_windows(
        train_trace, id_to_slot, min_samples=min_samples, wrap_masks=wrap_masks if use_byte_regimes else None
    )

    Z_tr_list: List[np.ndarray] = []
    D_tr_list: List[np.ndarray] = []
    W_tr_list: List[np.ndarray] = []
    S_tr_list: List[np.ndarray] = []

    Z_va_by_slot: Dict[int, Tuple[np.ndarray, np.ndarray]] = {}
    trained_mask = np.zeros(L2_MAX_SLOTS, dtype=np.uint8)

    for slot, (Z, Y8) in windows.items():
        trained_mask[slot] = 1
        am, _ = masks.get(slot, (0xFF, 0x00))
        mw = np.array([1.0 if ((am >> o) & 1) else 0.0 for o in range(5)], dtype=np.float32)
        n = len(Z)
        split = max(20, int(0.8 * n))
        z_t = Z[max(0, split - max_per_id) : split]
        y_t = Y8[max(0, split - max_per_id) : split, :5]
        Z_tr_list.append(z_t)
        D_tr_list.append((y_t - z_t[:, :5]).astype(np.float32))
        W_tr_list.append(np.repeat(mw[None, :], len(z_t), axis=0))
        S_tr_list.append(np.full(len(z_t), slot, dtype=np.int32))
        Z_va_by_slot[slot] = (Z[split:], Y8[split:, :5])

    Z_all = np.vstack(Z_tr_list)
    D_all = np.vstack(D_tr_list)
    W_all = np.vstack(W_tr_list)
    S_all = np.concatenate(S_tr_list)

    Z_va_all = np.vstack([v[0] for v in Z_va_by_slot.values()])
    Y_va_all = np.vstack([v[1] for v in Z_va_by_slot.values()])
    D_va_all = (Y_va_all - Z_va_all[:, :5]).astype(np.float32)
    W_va_all = np.vstack([
        np.repeat(
            np.array([[1.0 if ((masks.get(sl, (0xFF, 0))[0] >> o) & 1) else 0.0 for o in range(5)]], dtype=np.float32),
            len(v[0]),
            axis=0,
        )
        for sl, v in Z_va_by_slot.items()
    ])
    S_va_all = np.concatenate([np.full(len(v[0]), sl, dtype=np.int32) for sl, v in Z_va_by_slot.items()])

    rng = np.random.default_rng(42)
    emb = (rng.standard_normal((L2_MAX_SLOTS, 8)) * 0.1).astype(np.float32)
    W1 = (rng.standard_normal((24, 41)) * np.sqrt(2.0 / 41.0)).astype(np.float32)
    b1 = np.zeros(24, dtype=np.float32)
    W2 = (rng.standard_normal((5, 24)) * 0.01).astype(np.float32)
    b2 = np.zeros(5, dtype=np.float32)

    params = [emb, W1, b1, W2, b2]
    m_adam = [np.zeros_like(p) for p in params]
    v_adam = [np.zeros_like(p) for p in params]
    beta1, beta2, eps, lr, wd = 0.9, 0.999, 1e-8, 3e-3, 1e-4
    batch_size = 512
    step = 0

    w_va_sum = float(max(1.0, np.sum(W_va_all)))
    best_va = float(np.sum((D_va_all ** 2) * W_va_all) / w_va_sum)
    best_p = [p.copy() for p in params]

    n_tot = len(Z_all)
    for ep in range(epochs):
        perm = rng.permutation(n_tot)
        for start in range(0, n_tot, batch_size):
            idx = perm[start : start + batch_size]
            zb = Z_all[idx]
            db = D_all[idx]
            wb = W_all[idx]
            sb = S_all[idx]
            w_denom = float(max(1.0, np.sum(wb)))

            xb = np.hstack([emb[sb], zb])  # (bs, 41)
            pre = xb @ W1.T + b1[None, :]
            h = np.maximum(0.0, pre)
            out = h @ W2.T + b2[None, :]
            diff = (out - db) * wb * (2.0 / w_denom)

            gW2 = diff.T @ h + wd * W2
            gb2 = np.sum(diff, axis=0)
            dh = diff @ W2
            dpre = dh * (pre > 0.0)
            gW1 = dpre.T @ xb + wd * W1
            gb1 = np.sum(dpre, axis=0)
            dx = dpre @ W1
            g_emb = np.zeros_like(emb)
            np.add.at(g_emb, sb, dx[:, :8])
            g_emb += wd * emb

            grads = [g_emb, gW1, gb1, gW2, gb2]
            step += 1
            bc1 = 1.0 - beta1 ** step
            bc2 = 1.0 - beta2 ** step
            for k in range(5):
                m_adam[k] = beta1 * m_adam[k] + (1.0 - beta1) * grads[k]
                v_adam[k] = beta2 * v_adam[k] + (1.0 - beta2) * (grads[k] ** 2)
                params[k] -= lr * (m_adam[k] / bc1) / (np.sqrt(v_adam[k] / bc2) + eps)

        # Internal validation loss (over active bytes only!)
        x_va = np.hstack([emb[S_va_all], Z_va_all])
        h_va = np.maximum(0.0, x_va @ W1.T + b1[None, :])
        d_va_pred = h_va @ W2.T + b2[None, :]
        va_loss = float(np.sum(((d_va_pred - D_va_all) ** 2) * W_va_all) / w_va_sum)
        if va_loss < best_va:
            best_va = va_loss
            best_p = [p.copy() for p in params]

    emb_b, W1_b, b1_b, W2_b, b2_b = best_p
    eng.set_mlp_shared_f32(emb_b, W1_b, b1_b, W2_b, b2_b, trained_mask)

    sigma_res_map: Dict[int, np.ndarray] = {}
    for slot, (z_v, y_v) in Z_va_by_slot.items():
        am, wm = masks.get(slot, (0xFF, 0x00))
        eng.set_id_masks(slot, am, wm)
        xv = np.hstack([np.repeat(emb_b[slot : slot + 1], len(z_v), axis=0), z_v])
        hv = np.maximum(0.0, xv @ W1_b.T + b1_b[None, :])
        dv = hv @ W2_b.T + b2_b[None, :]
        pv_norm = z_v[:, :5] + dv
        res_v = _compute_abs_err_bytes(y_v, pv_norm, wm)
        sr = _robust_sigma_res(res_v)
        sigma_res_map[slot] = sr
        eng.b1_val_r_l2[slot] = _compute_masked_max_r(res_v, sr, am, eps_res=eng.eps_res)
        eng.set_id_cal(slot, sr, 6.0)

    return eng, sigma_res_map
