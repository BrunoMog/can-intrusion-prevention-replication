#!/usr/bin/env python3
"""Step 2b Benchmark: Predictive Accuracy (Bloco 2), Memory Footprint, and C Latency (Phase B1 & C).

Compares all 5 Level 2 C configurations on strictly chronological `OpelAstra` (85 IDs)
and `Speedometer` against the Marco 1 (`Last-Value` / `EMA`) baseline:
  - `AR(k=4) float32`
  - `AR(k=4) int16`
  - `Micro-MLP Per-ID float32` (L2 cache)
  - `Micro-MLP Per-ID int16`
  - `Micro-MLP Shared float32` (`8.63 KB` total!)

Usage:
    /home/bruno/venvs/cin0114_venv/bin/python v2/bench_step2b_level2.py
"""

from __future__ import annotations

import json
import os
import sys
import time
from typing import Any, Dict, List, Tuple

import numpy as np

V2_DIR = os.path.dirname(os.path.abspath(__file__))
if V2_DIR not in sys.path:
    sys.path.insert(0, V2_DIR)

from datasets_chrono import ChronoSplit, load_opel_astra_chrono, load_speedometer_chrono
from ips_caches import IpsCachesC11
from level2_predictor import (
    Level2PredictorC,
    fit_level2_ar4,
    fit_level2_mlp_perid,
    fit_level2_mlp_shared,
)


def _eval_cal_residuals_and_bench(
    split: ChronoSplit,
    id_to_slot: Dict[int, int],
    eng: Level2PredictorC,
) -> Dict[str, Any]:
    """Replay Bloco 2 (held-out calibration) causally through C engine; measure MAE/RMSE/P99 & ns latency."""
    caches = IpsCachesC11(allow_sets=8, block_prefix_sets=4, block_full_sets=4, c1_quar_sets=4)
    eng.reset_histories()

    # Warm up from tail of Bloco 1 (last 2,000 frames)
    warm_n = min(2000, len(split.train))
    seq = 0
    for i in range(len(split.train) - warm_n, len(split.train)):
        seq += 1
        sl = id_to_slot.get(int(split.train.can_id[i]), -1)
        if sl >= 0:
            eng.t2_commit_and_precompute(
                caches, sl, seq, int(split.train.ts_ns[i]), split.train.payload[i].tobytes()
            )

    # Evaluate prediction error on held-out Bloco 2
    max_abs_errs: List[float] = []
    sq_errs: List[float] = []
    abs_errs: List[float] = []
    last_val_max_errs: List[float] = []

    b1_slots: List[int] = []
    b1_p5: List[np.ndarray] = []
    c_slots: List[int] = []
    c_ts: List[int] = []
    c_p8: List[np.ndarray] = []

    for i in range(len(split.cal)):
        seq += 1
        cid = int(split.cal.can_id[i])
        sl = id_to_slot.get(cid, -1)
        if sl < 0 or sl not in eng.trained_slots:
            continue
        ts_i = int(split.cal.ts_ns[i])
        p8_arr = split.cal.payload[i]
        p8_b = p8_arr.tobytes()

        # Compare against pre-computed prediction stored in Triple Buffer before committing current frame
        # Read pred_next directly via Phase B1 call + reconstruct error cleanly via predict_from_hist?
        # Even simpler: check caches authoritative_state? Let's call eval_phase_b1 with sigma_res=1, eps=0?
        # Wait: we set sigma_res=[0..0], eps=1.0 on a fresh copy? No, let's read `r_l2` with exact sigma=0?
        # Better: compute exact `pred_next` via `eng.eval_phase_b1` AND track `last_payload` in Python!
        b1_slots.append(sl)
        b1_p5.append(p8_arr[:5])
        c_slots.append(sl)
        c_ts.append(ts_i)
        c_p8.append(p8_arr)

        # Use C `predict_from_hist`? We can maintain a tiny 4-frame ring in Python only for error logging,
        # OR simply use the C `t2_commit_and_precompute`! Let's maintain a 4-frame ring per slot for exact MAE/RMSE.
        eng.t2_commit_and_precompute(caches, sl, seq, ts_i, p8_b)

    # Exact causal error evaluation on Bloco 2 using C `predict_from_hist`
    hist_ring: Dict[int, List[np.ndarray]] = {}
    last_ts: Dict[int, int] = {}
    # Seed ring from Bloco 1 tail
    for i in range(len(split.train) - warm_n, len(split.train)):
        sl = id_to_slot.get(int(split.train.can_id[i]), -1)
        if sl in eng.trained_slots:
            ring = hist_ring.setdefault(sl, [])
            ring.insert(0, split.train.payload[i])
            if len(ring) > 4:
                ring.pop()
            last_ts[sl] = int(split.train.ts_ns[i])

    for i in range(len(split.cal)):
        sl = id_to_slot.get(int(split.cal.can_id[i]), -1)
        if sl not in eng.trained_slots:
            continue
        ts_i = int(split.cal.ts_ns[i])
        p8 = split.cal.payload[i]
        ring = hist_ring.setdefault(sl, [])
        if len(ring) == 4:
            dt = max(0, ts_i - last_ts.get(sl, ts_i))
            h_arr = np.stack(ring, axis=0)
            pred5 = eng.predict_from_hist(sl, h_arr, dt)
            true5 = p8[:5].astype(np.float32)
            diff = np.abs(true5 - pred5)
            max_abs_errs.append(float(np.max(diff)))
            abs_errs.append(float(np.mean(diff)))
            sq_errs.append(float(np.mean(diff ** 2)))
            last_val_max_errs.append(float(np.max(np.abs(true5 - ring[0][:5].astype(np.float32)))))
        ring.insert(0, p8)
        if len(ring) > 4:
            ring.pop()
        last_ts[sl] = ts_i

    # Pure C CLOCK_MONOTONIC_RAW latency benchmarks on real 85-ID Bloco 2 stream (up to 30,000 frames)
    n_b = min(30000, len(b1_slots))
    lat_b1 = eng.bench_phase_b1_ns(
        caches,
        np.asarray(b1_slots[:n_b], dtype=np.int16),
        np.asarray(b1_p5[:n_b], dtype=np.uint8),
    )
    lat_c = eng.bench_phase_c_ns(
        caches,
        np.asarray(c_slots[:n_b], dtype=np.uint32),
        np.asarray(c_ts[:n_b], dtype=np.uint64),
        np.asarray(c_p8[:n_b], dtype=np.uint8),
    )

    n_active = len(id_to_slot)
    return {
        "n_eval_frames": len(max_abs_errs),
        "n_trained_ids": len(eng.trained_slots),
        "active_weights_bytes": eng.active_weights_bytes(n_active),
        "total_engine_bytes": eng.memory_bytes,
        "mae_bytes": round(float(np.mean(abs_errs)), 4),
        "rmse_bytes": round(float(np.sqrt(np.mean(sq_errs))), 4),
        "p99_max_byte_err": round(float(np.percentile(max_abs_errs, 99)), 3),
        "p99_9_max_byte_err": round(float(np.percentile(max_abs_errs, 99.9)), 3),
        "last_val_p99_max_err": round(float(np.percentile(last_val_max_errs, 99)), 3),
        "phase_b1_ns": {
            "p50": round(float(np.percentile(lat_b1, 50)), 1),
            "p99": round(float(np.percentile(lat_b1, 99)), 1),
            "p99_9": round(float(np.percentile(lat_b1, 99.9)), 1),
        },
        "phase_c_ns": {
            "p50": round(float(np.percentile(lat_c, 50)), 1),
            "p99": round(float(np.percentile(lat_c, 99)), 1),
            "p99_9": round(float(np.percentile(lat_c, 99.9)), 1),
        },
    }


def main() -> None:
    print("=== STEP 2b: LEVEL 2 VARIANTS — ACCURACY (BLOCO 2), MEMORY & C LATENCY (85 IDs) ===\n")

    datasets: List[Tuple[str, ChronoSplit]] = [
        ("OpelAstra_85IDs", load_opel_astra_chrono("testing", train_frac=0.75, max_train_cal_frames=120_000, max_test_frames=10_000)),
        ("Speedometer", load_speedometer_chrono(train_frac=0.75)),
    ]

    all_out: Dict[str, Any] = {}

    for ds_name, sp in datasets:
        unique_ids = sorted(int(x) for x in np.unique(sp.train.can_id))
        id_to_slot = {cid: idx for idx, cid in enumerate(unique_ids) if idx < 128}
        print(f"--- Dataset: {ds_name} (train={len(sp.train):,}, cal={len(sp.cal):,}, active_ids={len(id_to_slot)}) ---")
        hdr = (
            f"{'Variant':22s} | {'Weights':>9s} | {'MAE(B)':>7s} | {'RMSE(B)':>7s} | {'P99 Err':>7s} | "
            f"{'B1 P50/P99(ns)':>15s} | {'C P50/P99/P99.9(ns)':>21s} | {'Train(s)':>8s}"
        )
        print(hdr)
        print("-" * len(hdr))

        ds_res: Dict[str, Any] = {"n_active_ids": len(id_to_slot), "variants": {}}

        builders = [
            ("AR4_f32", lambda: fit_level2_ar4(sp.train, id_to_slot, quantize_i16=False)),
            ("AR4_i16", lambda: fit_level2_ar4(sp.train, id_to_slot, quantize_i16=True)),
            ("MLP_PerID_f32", lambda: fit_level2_mlp_perid(sp.train, id_to_slot, quantize_i16=False, epochs=35)),
            ("MLP_PerID_i16", lambda: fit_level2_mlp_perid(sp.train, id_to_slot, quantize_i16=True, epochs=35)),
            ("MLP_Shared_f32", lambda: fit_level2_mlp_shared(sp.train, id_to_slot, epochs=30)),
        ]

        for vname, fn in builders:
            t0 = time.perf_counter()
            eng, _ = fn()
            train_sec = time.perf_counter() - t0
            metrics = _eval_cal_residuals_and_bench(sp, id_to_slot, eng)
            metrics["train_time_sec"] = round(train_sec, 2)
            ds_res["variants"][vname] = metrics

            b1 = metrics["phase_b1_ns"]
            pc = metrics["phase_c_ns"]
            print(
                f"{vname:22s} | {metrics['active_weights_bytes']/1024:7.1f}KB | "
                f"{metrics['mae_bytes']:7.3f} | {metrics['rmse_bytes']:7.3f} | {metrics['p99_max_byte_err']:7.2f} | "
                f"{b1['p50']:6.1f}/{b1['p99']:7.1f} | "
                f"{pc['p50']:6.1f}/{pc['p99']:6.1f}/{pc['p99_9']:7.1f} | "
                f"{train_sec:7.2f}s"
            )

        print(f"  (Reference Last-Value Baseline P99 max byte err on Bloco 2: {ds_res['variants']['AR4_f32']['last_val_p99_max_err']:.2f} bytes)\n")
        all_out[ds_name] = ds_res

    out_path = os.path.join(V2_DIR, "results", "step2b_level2_benchmark.json")
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(all_out, f, indent=2)
    print(f"Saved Step 2b benchmark JSON to: {out_path}")


if __name__ == "__main__":
    main()
