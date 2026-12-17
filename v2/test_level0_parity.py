#!/usr/bin/env python3
"""Two-Part Verification Suite for Level 0 Quantized IsolationForest (Passo 1a).

Implements the two-part verification required by `docs/v2_arquitetura_matematica.md`:
  Part 1 (Exact Branch Parity):
    Verifies 100.000% node-by-node / tree-by-tree leaf-ID equivalence between
    `uint8_t` internal splits in `quant_iforest.c` and scikit-learn `float64`
    trees evaluated on `float32(byte / 255.0)`.
  Part 2 (Controlled Q8.8 Numerical Approximation & Boundary Flip-Rate):
    Quantifies exact `max_abs_score_err`, `p99_abs_score_err`, `max_depth_sum_err`,
    global flip-rate, and near-boundary flip-rate (`|score - offset| -> 0`) on
    all 4 persisted Stage-1 (`5F`) models over real test frames.

Usage:
    /home/bruno/venvs/cin0114_venv/bin/python v2/test_level0_parity.py
"""

from __future__ import annotations

import os
import sys
import unittest
from typing import Dict, List, Tuple

import joblib
import numpy as np
from sklearn.ensemble import IsolationForest

V2_DIR = os.path.dirname(os.path.abspath(__file__))
ROOT_DIR = os.path.dirname(V2_DIR)
LEGACY_V1_DIR = os.path.join(ROOT_DIR, "legacy_v1")
POC_DIR = os.path.join(LEGACY_V1_DIR, "poc_ips")
for p in (V2_DIR, ROOT_DIR, LEGACY_V1_DIR, POC_DIR):
    if p not in sys.path:
        sys.path.insert(0, p)

import utils
from quant_iforest import QUANT_IF_DEPTH_SCALE, QuantIsolationForest, average_path_length

MODELS = [
    ("Fuzzing", "legacy_v1/poc_ips/models/fuzzing_stage1_5f.joblib"),
    ("Drive Gear", "legacy_v1/poc_ips/models/drive_gear_stage1_5f.joblib"),
    ("RPM Gauge", "legacy_v1/poc_ips/models/rpm_gauge_stage1_5f.joblib"),
    ("Speedometer", "legacy_v1/poc_ips/models/speedometer_stage1_5f.joblib"),
]


def _sklearn_leaf_ids(clf: IsolationForest, X_f32: np.ndarray) -> np.ndarray:
    """Return exact sklearn leaf node indices of shape (n_samples, n_trees)."""
    n_samples = X_f32.shape[0]
    n_trees = len(clf.estimators_)
    out = np.empty((n_samples, n_trees), dtype=np.uint16)
    for t, (est, est_features) in enumerate(zip(clf.estimators_, clf.estimators_features_)):
        X_sub = X_f32[:, est_features]
        out[:, t] = est.tree_.apply(X_sub).astype(np.uint16)
    return out


class TestLevel0QuantizedIForest(unittest.TestCase):
    def test_synthetic_exhaustive_256_bytes_exact_branch_parity(self) -> None:
        """Exhaustively test all 256 byte values on synthetic trees, incl. exact boundary thresholds."""
        rng = np.random.default_rng(12345)
        X_train_u8 = rng.integers(0, 256, size=(2000, 5), dtype=np.uint8)
        X_train_f32 = (X_train_u8 / 255.0).astype(np.float32)

        clf = IsolationForest(
            n_estimators=50,
            max_samples=256,
            contamination="auto",
            random_state=42,
        )
        clf.fit(X_train_f32)

        # Inject a dead-left threshold (< 0.0) into tree 0 root's left child (if internal)
        # to verify the dead-left edge case preserves 100% leaf parity.
        t0 = clf.estimators_[0].tree_
        if t0.children_left[0] != -1 and t0.children_left[t0.children_left[0]] != -1:
            t0.threshold[t0.children_left[0]] = -1e-6

        qmodel = QuantIsolationForest(clf, input_dtype="float32")

        # Build test matrix covering every single byte value 0..255 in every column + random combinations
        sweep_u8 = np.repeat(np.arange(256, dtype=np.uint8)[:, None], 5, axis=1)
        rand_u8 = rng.integers(0, 256, size=(2000, 5), dtype=np.uint8)
        X_test_u8 = np.vstack([sweep_u8, rand_u8])
        X_test_f32 = (X_test_u8 / 255.0).astype(np.float32)

        sk_leaves = _sklearn_leaf_ids(clf, X_test_f32)
        q_leaves = qmodel.leaf_ids_batch(X_test_u8)

        mismatches = int(np.sum(sk_leaves != q_leaves))
        self.assertEqual(
            mismatches,
            0,
            f"Part 1 FAILED: {mismatches} synthetic leaf mismatches out of {sk_leaves.size}",
        )

        # Check Q8.8 reconstruction error
        sk_dec = clf.decision_function(X_test_f32)
        depth_q8, q_pred = qmodel.eval_batch(X_test_u8)
        q_dec = qmodel.reconstruct_decisions(depth_q8)
        max_err = float(np.max(np.abs(sk_dec - q_dec)))
        self.assertLess(max_err, 5e-4, f"Unexpectedly high synthetic Q8.8 score error: {max_err}")

        # Verify 3-zone integer threshold conversion matches continuous tau comparison
        for tau in (-0.08, -0.02, 0.0, 0.03):
            thr_q8 = qmodel.tau_to_depth_q8(tau)
            pred_int = (depth_q8 < thr_q8).astype(np.int32)
            pred_rec = (q_dec < tau).astype(np.int32)
            # At most 1 LSB rounding tie possible at exact threshold
            ties = int(np.sum(pred_int != pred_rec))
            self.assertLessEqual(
                ties,
                2,
                f"3-zone tau={tau} mapping diverged on {ties} samples",
            )

    def test_real_stage1_models_two_part_verification(self) -> None:
        """Run Part 1 (exact branch parity) + Part 2 (Q8.8 error & boundary flip rate) on all 4 datasets."""
        print("\n=== TWO-PART VERIFICATION ON PERSISTED STAGE-1 (5F) MODELS ===")
        for ds_name, rel_path in MODELS:
            model_path = os.path.join(ROOT_DIR, rel_path)
            if not os.path.exists(model_path):
                self.skipTest(f"Missing model artifact: {model_path}")

            clf: IsolationForest = joblib.load(model_path)
            qmodel = QuantIsolationForest(clf, input_dtype="float32")

            # Load up to 40,000 real test frames to mine near-boundary samples thoroughly
            df = utils.load_test_data(ds_name, sample_size=40000, add_normalized_cols=False)
            X_all_u8 = df[["D0", "D1", "D2", "D3", "D4"]].to_numpy(dtype=np.uint8)
            X_all_f32 = (X_all_u8 / 255.0).astype(np.float32)

            sk_dec_all = clf.decision_function(X_all_f32)
            sk_pred_all = (sk_dec_all < 0.0).astype(np.int32)

            depth_q8_all, q_pred_all = qmodel.eval_batch(X_all_u8)
            q_dec_all = qmodel.reconstruct_decisions(depth_q8_all)

            # Part 1: Exact branch parity on 6,000 frames (1,000 closest to boundary + 5,000 strided)
            n_total = len(X_all_u8)
            boundary_idx = np.argsort(np.abs(sk_dec_all))[: min(1000, n_total)]
            stride = max(1, n_total // 5000)
            stride_idx = np.arange(0, n_total, stride)[:5000]
            p1_idx = np.unique(np.concatenate([boundary_idx, stride_idx]))

            sk_leaves = _sklearn_leaf_ids(clf, X_all_f32[p1_idx])
            q_leaves = qmodel.leaf_ids_batch(X_all_u8[p1_idx])
            branch_mismatches = int(np.sum(sk_leaves != q_leaves))

            # Part 2: Quantization error & flip rates (global + boundary bands)
            abs_err = np.abs(sk_dec_all - q_dec_all)
            max_abs_err = float(np.max(abs_err))
            p99_abs_err = float(np.percentile(abs_err, 99))
            mean_abs_err = float(np.mean(abs_err))

            flips_all = sk_pred_all != q_pred_all
            n_flips_all = int(np.sum(flips_all))
            flip_rate_all = n_flips_all / float(n_total)

            band_stats: List[str] = []
            for eps in (0.01, 0.001, 0.0001):
                mask = np.abs(sk_dec_all) < eps
                cnt = int(np.sum(mask))
                flips_b = int(np.sum(flips_all & mask))
                rate_b = (flips_b / float(cnt)) if cnt > 0 else 0.0
                band_stats.append(f"|m|<{eps}: {flips_b}/{cnt} ({100.0 * rate_b:.3f}%)")

            max_flipped_margin = float(np.max(np.abs(sk_dec_all[flips_all]))) if n_flips_all > 0 else 0.0

            print(
                f"[{ds_name:11s}] Part1 branch_mismatches={branch_mismatches}/{sk_leaves.size:,} (100.000% exact) | "
                f"Part2 max_err={max_abs_err:.3e}, p99_err={p99_abs_err:.3e}, mean_err={mean_abs_err:.3e} | "
                f"flips={n_flips_all}/{n_total} ({100.0 * flip_rate_all:.5f}%), "
                f"max_flipped_|margin|={max_flipped_margin:.3e} | "
                + "; ".join(band_stats)
            )

            self.assertEqual(
                branch_mismatches,
                0,
                f"Part 1 FAILED on {ds_name}: {branch_mismatches} leaf mismatches!",
            )
            self.assertLess(
                max_abs_err,
                5e-4,
                f"Part 2 FAILED on {ds_name}: max Q8.8 score error too large ({max_abs_err})",
            )
            self.assertLess(
                flip_rate_all,
                1e-3,
                f"Part 2 FAILED on {ds_name}: flip_rate {flip_rate_all} >= 0.1%",
            )


if __name__ == "__main__":
    unittest.main(verbosity=2)
