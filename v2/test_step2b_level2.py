#!/usr/bin/env python3
"""Unit & C-vs-NumPy Numerical Parity Tests for Level 2 Predictors (Step 2b).

Verifies:
  1. Exact C vs NumPy forward parity (`max_abs_err < 1e-3` bytes) across ALL 3 float32
     variants (`AR_F32`, `MLP_PERID_F32`, `MLP_SHARED_F32`) and `AR8_F32`.
  2. Controlled int16 quantization error (`< 0.25` byte units vs float32) on `AR_I16`
     and `MLP_PERID_I16`.
  3. Phase C (`level2_t2_commit_and_precompute`) monotonic sequence enforcement +
     SPSC Triple Buffer handoff to Phase B1 (`level2_eval_phase_b1`), and strict
     Anti-Latch-Up invariant (`l2_zone` NEVER exceeds `L2_ZONE_SOFT`).

Usage:
    /home/bruno/venvs/cin0114_venv/bin/python v2/test_step2b_level2.py
"""

from __future__ import annotations

import os
import sys
import unittest

import numpy as np

V2_DIR = os.path.dirname(os.path.abspath(__file__))
if V2_DIR not in sys.path:
    sys.path.insert(0, V2_DIR)

from ips_caches import IpsCachesC11
from level2_predictor import (
    L2_VAR_AR_F32,
    L2_VAR_AR_I16,
    L2_VAR_MLP_PERID_F32,
    L2_VAR_MLP_PERID_I16,
    L2_VAR_MLP_SHARED_F32,
    L2_ZONE_SAFE,
    L2_ZONE_SOFT,
    Level2PredictorC,
    quantize_matrix_int16_per_row,
)


class TestLevel2PredictorC(unittest.TestCase):
    def test_exact_c_vs_numpy_parity_all_5_modes(self) -> None:
        rng = np.random.default_rng(2026)
        hist = rng.integers(0, 256, size=(4, 8), dtype=np.uint8)
        dt_ns = 12_500_000  # 12.5 ms
        z = np.empty(33, dtype=np.float32)
        z[:32] = hist.reshape(32).astype(np.float32) / 255.0
        z[32] = np.float32(np.log1p(dt_ns * 1e-6))

        # 1. AR_F32 & AR_I16 + AR8
        W5 = (rng.standard_normal((5, 33)) * 0.15).astype(np.float32)
        b5 = (rng.uniform(0.1, 0.9, size=5)).astype(np.float32)
        ref_ar = np.clip((W5 @ z + b5) * 255.0, 0.0, 255.0)

        eng_ar = Level2PredictorC(L2_VAR_AR_F32)
        eng_ar.set_ar_f32(3, W5, b5)
        c_ar = eng_ar.predict_from_hist(3, hist, dt_ns)
        self.assertLess(float(np.max(np.abs(c_ar - ref_ar))), 1e-3)

        W8 = (rng.standard_normal((8, 33)) * 0.15).astype(np.float32)
        b8 = (rng.uniform(0.1, 0.9, size=8)).astype(np.float32)
        ref_ar8 = np.clip((W8 @ z + b8) * 255.0, 0.0, 255.0)
        eng_ar.set_ar8_f32(3, W8, b8)
        c_ar8 = eng_ar.predict_ar8_from_hist(3, hist, dt_ns)
        assert c_ar8 is not None
        self.assertLess(float(np.max(np.abs(c_ar8 - ref_ar8))), 1e-3)

        Wq, sc = quantize_matrix_int16_per_row(W5)
        eng_ari = Level2PredictorC(L2_VAR_AR_I16)
        eng_ari.set_ar_i16(3, Wq, sc, b5)
        c_ari = eng_ari.predict_from_hist(3, hist, dt_ns)
        self.assertLess(float(np.max(np.abs(c_ari - ref_ar))), 0.05)

        # 2. MLP_PERID_F32 & MLP_PERID_I16
        W1 = (rng.standard_normal((16, 33)) * 0.2).astype(np.float32)
        b1 = (rng.standard_normal(16) * 0.05).astype(np.float32)
        W2 = (rng.standard_normal((5, 16)) * 0.1).astype(np.float32)
        b2 = (rng.standard_normal(5) * 0.02).astype(np.float32)
        h = np.maximum(0.0, W1 @ z + b1)
        ref_mlp = np.clip(z[:5] + (W2 @ h + b2), 0.0, 1.0) * 255.0

        eng_m = Level2PredictorC(L2_VAR_MLP_PERID_F32)
        eng_m.set_mlp_perid_f32(7, W1, b1, W2, b2)
        c_m = eng_m.predict_from_hist(7, hist, dt_ns)
        self.assertLess(float(np.max(np.abs(c_m - ref_mlp))), 1e-3)

        W1q, s1 = quantize_matrix_int16_per_row(W1)
        W2q, s2 = quantize_matrix_int16_per_row(W2)
        eng_mi = Level2PredictorC(L2_VAR_MLP_PERID_I16)
        eng_mi.set_mlp_perid_i16(7, W1q, s1, b1, W2q, s2, b2)
        c_mi = eng_mi.predict_from_hist(7, hist, dt_ns)
        self.assertLess(float(np.max(np.abs(c_mi - ref_mlp))), 0.05)

        # 3. MLP_SHARED_F32 (8.63 KB total)
        emb = (rng.standard_normal((128, 8)) * 0.2).astype(np.float32)
        W1s = (rng.standard_normal((24, 41)) * 0.2).astype(np.float32)
        b1s = (rng.standard_normal(24) * 0.05).astype(np.float32)
        W2s = (rng.standard_normal((5, 24)) * 0.1).astype(np.float32)
        b2s = (rng.standard_normal(5) * 0.02).astype(np.float32)
        tmask = np.ones(128, dtype=np.uint8)
        x_in = np.concatenate([emb[11], z])
        hs = np.maximum(0.0, W1s @ x_in + b1s)
        ref_sh = np.clip(z[:5] + (W2s @ hs + b2s), 0.0, 1.0) * 255.0

        eng_s = Level2PredictorC(L2_VAR_MLP_SHARED_F32)
        eng_s.set_mlp_shared_f32(emb, W1s, b1s, W2s, b2s, tmask)
        c_s = eng_s.predict_from_hist(11, hist, dt_ns)
        self.assertLess(float(np.max(np.abs(c_s - ref_sh))), 1e-3)
        self.assertEqual(eng_s.active_weights_bytes(85), 2157 * 4)  # Exact 8,628 bytes!

    def test_phase_c_triple_buffer_handoff_and_anti_latchup(self) -> None:
        """Linear ramp predictor x_t = 2*x_{t-1} - x_{t-2} predicts smoothly & flags jumps as SOFT only."""
        caches = IpsCachesC11()
        eng = Level2PredictorC(L2_VAR_AR_F32, eps_res=0.5)

        # Exact linear velocity predictor on byte 0: pred[0] = 2*hist[0][0] - 1*hist[1][0]
        W = np.zeros((5, 33), dtype=np.float32)
        b = np.zeros(5, dtype=np.float32)
        W[0, 0] = 2.0
        W[0, 8] = -1.0
        for k in range(1, 5):
            W[k, k] = 1.0
        eng.set_ar_f32(2, W, b)
        eng.set_id_cal(2, np.array([0.5, 0.5, 0.5, 0.5, 0.5], dtype=np.float32), tau_l2_soft=5.0)

        # Feed 5 smooth ramp frames: byte 0 = 10, 14, 18, 22, 26 -> pred_next[0] MUST be 30.0!
        for k in range(5):
            p8 = bytes([10 + 4 * k, 100, 50, 20, 10, 0, 0, 0])
            ok = eng.t2_commit_and_precompute(caches, 2, k + 1, (k + 1) * 10_000_000, p8)
            self.assertTrue(ok)

        # Out-of-order late seq=3 MUST be rejected cleanly
        self.assertFalse(eng.t2_commit_and_precompute(caches, 2, 3, 30_000_000, bytes(8)))

        # Frame continuing the ramp (byte 0 = 30) -> residual == 0.0 -> SAFE!
        r_ok = eng.eval_phase_b1(caches, 2, 1, bytes([30, 100, 50, 20, 10]))
        self.assertEqual(r_ok.ready, 1)
        self.assertEqual(r_ok.l2_zone, L2_ZONE_SAFE)
        self.assertLess(r_ok.r_l2, 1e-4)

        # Abrupt jump (byte 0 = 120 vs predicted 30) -> residual == 90.0 -> SOFT (Anti-Latch-Up: NEVER HARD!)
        r_jump = eng.eval_phase_b1(caches, 2, 1, bytes([120, 100, 50, 20, 10]))
        self.assertEqual(r_jump.l2_zone, L2_ZONE_SOFT)
        self.assertGreater(r_jump.r_l2, 50.0)

    def test_wrap_mask_circular_prediction_and_active_mask_skip(self) -> None:
        """Modulo-256 wrap_mask predicts smoothly across 255->0; active_mask skips noisy/mux bytes."""
        caches = IpsCachesC11()
        eng = Level2PredictorC(L2_VAR_AR_F32, eps_res=0.5)

        # Byte 0: noisy/mux (excluded from active_mask=0x02). Byte 1: smooth wrapping counter (+2/frame).
        # In unwrapped delta space, z[1] = 0.5, z[8+1] = 0.5 - 2/256 -> y_norm = 0.5 + (0.5 - z[8+1]) = 1.0 - z[8+1]
        W = np.zeros((5, 33), dtype=np.float32)
        b = np.zeros(5, dtype=np.float32)
        W[1, 9] = -1.0  # -z_lag1[byte 1]
        b[1] = 1.0      # 1.0 - (0.5 - 2/256) = 0.5 + 2/256 -> delta = +2!
        eng.set_ar_f32(4, W, b)
        eng.set_id_masks(4, active_mask=0x02, wrap_mask=0x02)
        eng.set_id_cal(4, np.array([0.5, 0.5, 0.5, 0.5, 0.5], dtype=np.float32), tau_l2_soft=4.0)

        # Feed 4 frames straddling 255->0 wrap: 251, 253, 255, 1 (while byte 0 jumps wildly!)
        seq_vals = [(10, 251), (200, 253), (3, 255), (195, 1)]
        for k, (b0, b1) in enumerate(seq_vals):
            p8 = bytes([b0, b1, 0, 0, 0, 0, 0, 0])
            self.assertTrue(eng.t2_commit_and_precompute(caches, 4, k + 1, (k + 1) * 10_000_000, p8))

        # Next frame: byte 0 jumps wildly to 77 (ignored by active_mask!), byte 1 = 3 -> exact circular match!
        r_ok = eng.eval_phase_b1(caches, 4, 1, bytes([77, 3, 0, 0, 0]))
        self.assertEqual(r_ok.ready, 1)
        self.assertEqual(r_ok.l2_zone, L2_ZONE_SAFE)
        self.assertLess(r_ok.r_l2, 1e-4)

        # Next frame: byte 1 wraps backwards/jumps to 45 -> err=42 -> SOFT!
        r_atk = eng.eval_phase_b1(caches, 4, 1, bytes([77, 45, 0, 0, 0]))
        self.assertEqual(r_atk.l2_zone, L2_ZONE_SOFT)
        self.assertGreater(r_atk.r_l2, 35.0)


if __name__ == "__main__":
    unittest.main(verbosity=2)
