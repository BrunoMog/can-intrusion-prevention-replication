#!/usr/bin/env python3
"""Level 0 Nanosecond Latency, Memory, and N=8 Exploration Benchmark (Passo 1a).

Compares v1.0 `poc_ips/fast_iforest.c` (float64, 28 B/node, 5 arrays, exp2)
against v2.0 `v2/csrc/quant_iforest.c` (uint8_t + Q8.8, 8 B/node, 1 AoS,
branchless cmov, zero exp2) directly inside C using `CLOCK_MONOTONIC_RAW`.

Also runs an exploratory chronological `iForest_8F` (`N=8`) benchmark to test
empirically whether quantized 8-byte inference fits within the nominal `38 us`
post-D7 wire window.

Usage:
    /home/bruno/venvs/cin0114_venv/bin/python v2/bench_level0.py
"""

from __future__ import annotations

import json
import os
import platform
import sys
from typing import Any, Dict, List, Tuple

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
from fast_iforest import FastIsolationForest
from quant_iforest import (
    QuantIsolationForest,
    bench_v1_fast_iforest_c,
    measure_timer_overhead_ns,
)

MODELS = [
    ("Fuzzing", "legacy_v1/poc_ips/models/fuzzing_stage1_5f.joblib"),
    ("Drive Gear", "legacy_v1/poc_ips/models/drive_gear_stage1_5f.joblib"),
    ("RPM Gauge", "legacy_v1/poc_ips/models/rpm_gauge_stage1_5f.joblib"),
    ("Speedometer", "legacy_v1/poc_ips/models/speedometer_stage1_5f.joblib"),
]


def _v1_memory_bytes(v1: FastIsolationForest) -> int:
    n_trees = len(v1._tree_offsets)
    total_nodes = len(v1._left)
    # IForestModel struct (~80B) + tree_offsets(4B*T) + 3*int32(12B*N) + 2*double(16B*N) = 28B*N
    return 80 + 4 * n_trees + 28 * total_nodes


def _summarize_lat_ns(lat_ns: np.ndarray, amortized_ns: float) -> Dict[str, float]:
    return {
        "amortized_mean_ns": round(float(amortized_ns), 2),
        "mean_ns": round(float(np.mean(lat_ns)), 2),
        "p50_ns": round(float(np.percentile(lat_ns, 50)), 2),
        "p95_ns": round(float(np.percentile(lat_ns, 95)), 2),
        "p99_ns": round(float(np.percentile(lat_ns, 99)), 2),
        "p99_9_ns": round(float(np.percentile(lat_ns, 99.9)), 2),
        "max_ns": round(float(np.max(lat_ns)), 2),
    }


def _load_chronological_frames(ds_name: str, max_frames: int = 50000) -> Tuple[np.ndarray, np.ndarray]:
    """Load strictly chronological contiguous frames (D0..D7 uint8, labels)."""
    filepath = utils._resolve_filepath(ds_name)
    rows: List[List[int]] = []
    labels: List[int] = []
    with open(filepath, "r", encoding="utf-8", errors="replace") as f:
        for line in f:
            parts = line.strip().split(",")
            if len(parts) == 12 and parts[2] == "8":
                rows.append([int(b, 16) for b in parts[3:11]])
                labels.append(1 if parts[11] == "T" else 0)
                if len(rows) >= max_frames:
                    break
    return np.asarray(rows, dtype=np.uint8), np.asarray(labels, dtype=np.uint8)


def main() -> None:
    timer_ovh = measure_timer_overhead_ns(50000)
    print(f"Host: {platform.platform()} | CPU: {platform.processor() or platform.machine()}")
    print(
        f"CLOCK_MONOTONIC_RAW empty-call overhead: "
        f"P50={timer_ovh['p50_ns']:.1f} ns, P99={timer_ovh['p99_ns']:.1f} ns, Mean={timer_ovh['mean_ns']:.1f} ns\n"
    )

    results: Dict[str, Any] = {
        "platform": platform.platform(),
        "machine": platform.machine(),
        "timer_overhead_ns": timer_ovh,
        "stage1_5f_comparison": {},
        "exploratory_8f_post_d7": {},
    }

    print("=== BENCHMARK v1.0 (fast_iforest.c float64) vs v2.0 (quant_iforest.c uint8+Q8.8) [N=5] ===")
    header = (
        f"{'Dataset':12s} | {'Nodes':>7s} | {'Mem v1 -> v2 (Ratio)':>22s} | "
        f"{'v1 Amort/P50/P99/Max (us)':>28s} | {'v2 Amort/P50/P99/Max (us)':>28s} | {'Speedup':>7s}"
    )
    print(header)
    print("-" * len(header))

    n_bench = 50000
    for ds_name, rel_path in MODELS:
        model_path = os.path.join(ROOT_DIR, rel_path)
        clf: IsolationForest = joblib.load(model_path)

        v1_model = FastIsolationForest(clf)
        v2_model = QuantIsolationForest(clf, input_dtype="float32")

        # Load real test frames in chronological order (first 50k frames from dataset tail/test)
        df = utils.load_test_data(ds_name, sample_size=n_bench, add_normalized_cols=False)
        X_u8 = np.ascontiguousarray(df[["D0", "D1", "D2", "D3", "D4"]].to_numpy(dtype=np.uint8))
        X_f32 = np.ascontiguousarray((X_u8 / 255.0).astype(np.float32))

        v1_lat_ns, v1_amort_ns, v1_sink = bench_v1_fast_iforest_c(v1_model, X_f32, warmup=2000, reps=5)
        v2_lat_ns, v2_sink = v2_model.bench_ns(X_u8, warmup=2000)
        v2_amort_ns, _ = v2_model.bench_throughput_ns(X_u8, reps=5)

        v1_mem = _v1_memory_bytes(v1_model)
        v2_mem = v2_model.memory_bytes
        mem_ratio = v1_mem / float(v2_mem)

        v1_stats = _summarize_lat_ns(v1_lat_ns, v1_amort_ns)
        v2_stats = _summarize_lat_ns(v2_lat_ns, v2_amort_ns)
        speedup_amort = v1_amort_ns / max(1.0, v2_amort_ns)
        speedup_p99 = v1_stats["p99_ns"] / max(1.0, v2_stats["p99_ns"])

        print(
            f"{ds_name:12s} | {v2_model.total_nodes:7,d} | "
            f"{v1_mem/1024:6.1f}K -> {v2_mem/1024:6.1f}K ({mem_ratio:.2f}x) | "
            f"{v1_amort_ns/1e3:5.2f}/{v1_stats['p50_ns']/1e3:5.2f}/{v1_stats['p99_ns']/1e3:5.2f}/{v1_stats['max_ns']/1e3:6.2f} | "
            f"{v2_amort_ns/1e3:5.2f}/{v2_stats['p50_ns']/1e3:5.2f}/{v2_stats['p99_ns']/1e3:5.2f}/{v2_stats['max_ns']/1e3:6.2f} | "
            f"{speedup_amort:5.2f}x"
        )

        results["stage1_5f_comparison"][ds_name] = {
            "n_trees": v2_model.n_trees,
            "total_nodes": v2_model.total_nodes,
            "n_bench_frames": len(X_u8),
            "v1_memory_bytes": v1_mem,
            "v2_memory_bytes": v2_mem,
            "memory_reduction_ratio": round(mem_ratio, 3),
            "v1_latency_ns": v1_stats,
            "v2_latency_ns": v2_stats,
            "speedup_amortized": round(speedup_amort, 3),
            "speedup_p99": round(speedup_p99, 3),
            "v1_anomalies_sink": int(v1_sink),
            "v2_anomalies_sink": int(v2_sink),
        }

    # Exploratory N=8 post-D7 feasibility test (strictly chronological training on normal prefix)
    print("\n=== EXPLORATORY QUANTIZED iForest_8F (N=8, POST-D7 NOMINAL CEILING = 38.0 us) ===")
    for cfg_name, ds_name, n_trees, max_samples in [
        ("Fuzzing_8F_T100_S16384", "Fuzzing", 100, 16384),
        ("Fuzzing_8F_T100_S512", "Fuzzing", 100, 512),
        ("Speedometer_8F_T200_S512", "Speedometer", 200, 512),
    ]:
        X_full_u8, y_full = _load_chronological_frames(ds_name, max_frames=80000)
        normal_u8 = X_full_u8[y_full == 0]
        split = int(0.75 * len(normal_u8))
        X_tr_f32 = (normal_u8[:split] / 255.0).astype(np.float32)
        X_te_u8 = np.ascontiguousarray(X_full_u8[-30000:])
        X_te_f32 = (X_te_u8 / 255.0).astype(np.float32)

        clf8 = IsolationForest(
            n_estimators=n_trees,
            max_samples=min(max_samples, len(X_tr_f32)),
            contamination="auto",
            random_state=42,
            n_jobs=-1,
        )
        clf8.fit(X_tr_f32)
        q8 = QuantIsolationForest(clf8, input_dtype="float32")
        v1_8 = FastIsolationForest(clf8)

        lat8_ns, _ = q8.bench_ns(X_te_u8, warmup=2000)
        amort8_ns, _ = q8.bench_throughput_ns(X_te_u8, reps=5)
        v1_8_lat_ns, v1_8_amort_ns, _ = bench_v1_fast_iforest_c(v1_8, X_te_f32, warmup=2000, reps=5)

        st_v2 = _summarize_lat_ns(lat8_ns, amort8_ns)
        st_v1 = _summarize_lat_ns(v1_8_lat_ns, v1_8_amort_ns)

        # Quick parity check on 2,000 frames
        d_q8, pred_q8 = q8.eval_batch(X_te_u8[:2000])
        sk_dec = clf8.decision_function(X_te_f32[:2000])
        q_dec = q8.reconstruct_decisions(d_q8)
        max_err = float(np.max(np.abs(sk_dec - q_dec)))
        flips = int(np.sum((sk_dec < 0.0).astype(np.int32) != pred_q8))

        print(
            f"[{cfg_name:24s}] nodes={q8.total_nodes:7,d}, mem={q8.memory_bytes/1024:6.1f} KB | "
            f"v1 P50/P99={st_v1['p50_ns']/1e3:.2f}/{st_v1['p99_ns']/1e3:.2f} us -> "
            f"v2 Amort/P50/P99/Max={st_v2['amortized_mean_ns']/1e3:.2f}/{st_v2['p50_ns']/1e3:.2f}/"
            f"{st_v2['p99_ns']/1e3:.2f}/{st_v2['max_ns']/1e3:.2f} us ({v1_8_amort_ns/amort8_ns:.2f}x) | "
            f"max_err={max_err:.2e}, flips={flips}/2000"
        )

        results["exploratory_8f_post_d7"][cfg_name] = {
            "dataset": ds_name,
            "n_trees": n_trees,
            "max_samples": max_samples,
            "total_nodes": q8.total_nodes,
            "memory_bytes": q8.memory_bytes,
            "v1_latency_ns": st_v1,
            "v2_latency_ns": st_v2,
            "speedup_amortized": round(v1_8_amort_ns / max(1.0, amort8_ns), 3),
            "parity_sample_max_err": max_err,
            "parity_sample_flips_of_2000": flips,
        }

    out_dir = os.path.join(V2_DIR, "results")
    os.makedirs(out_dir, exist_ok=True)
    out_path = os.path.join(out_dir, "level0_benchmark.json")
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2)
    print(f"\nSaved full JSON results to: {out_path}")


if __name__ == "__main__":
    main()
