#!/usr/bin/env python3
"""Step 1b Honest Chronological Baseline over CAN 2.0A Simulator v2.

Evaluates quantized Level 0 (`iForest_5F`) strictly chronologically (Bloco 1 Train ->
Bloco 2 Held-Out Calibration -> Bloco 3 Blind Continuous Test) under physically faithful
CAN 2.0A wire semantics (NO D5..D7 oracle after D4 abort!) across:
  1. Speedometer (real physical spoofing)
  2. Car-Hacking Fuzzing (chronological slice)
  3. OpelAstra Replay (real 10x accelerated valid-payload replay — exposes Nível 0 blindness!)
  4. OpelAstra DoS (real 0x000 flood)
  5. OpelAstra Suffix-Only Tampering (controlled D5..D7 attack — exposes N=5 informational bound!)

Also compares `per_can_id_proxy` vs `multi_id_ecu(8)` sensitivity grouping!

Usage:
    /home/bruno/venvs/cin0114_venv/bin/python v2/run_step1b_baseline.py
"""

from __future__ import annotations

import json
import os
import sys
from typing import Any, Dict, List

import numpy as np
from sklearn.ensemble import IsolationForest

V2_DIR = os.path.dirname(os.path.abspath(__file__))
if V2_DIR not in sys.path:
    sys.path.insert(0, V2_DIR)

from datasets_chrono import (
    ChronoSplit,
    build_synthetic_ecu_grouping,
    inject_suffix_only_attack,
    load_car_hacking_chrono,
    load_opel_astra_chrono,
    load_speedometer_chrono,
)
from quant_iforest import QuantIsolationForest
from sim_can_v2 import Level0HardBlockPolicy, SimConfigV2, run_can_simulation_v2


def _fit_and_calibrate_level0(
    split: ChronoSplit,
    n_estimators: int = 100,
    max_samples: int = 512,
    alpha_target: float = 0.005,
) -> tuple[QuantIsolationForest, int, int]:
    """Fit Level 0 `iForest_5F` strictly on Bloco 1 and calibrate empirical quantile on Bloco 2."""
    X_tr_f32 = (split.train.payload[:, :5] / 255.0).astype(np.float32)
    clf = IsolationForest(
        n_estimators=n_estimators,
        max_samples=min(max_samples, len(X_tr_f32)),
        contamination="auto",
        random_state=42,
        n_jobs=-1,
    )
    clf.fit(X_tr_f32)
    qmodel = QuantIsolationForest(clf, input_dtype="float32")

    # Empirical chronological quantile on held-out Bloco 2 (lower depth_sum_q8 = more anomalous)
    cal_depths, _ = qmodel.eval_batch(split.cal.payload[:, :5])
    # Select threshold so at most alpha_target fraction of Bloco 2 benign frames have depth < thresh
    cal_thresh_q8 = int(np.floor(np.quantile(cal_depths, alpha_target)))
    return qmodel, int(qmodel.thresh_depth_sum_q8), cal_thresh_q8


def main() -> None:
    print("=== STEP 1b: HONEST CHRONOLOGICAL BASELINE (LEVEL 0 QUANTIZED, PHYSICAL WIRE) ===\n")

    # Build chronological splits (zero leakage)
    splits: List[ChronoSplit] = [
        load_speedometer_chrono(train_frac=0.75),
        load_car_hacking_chrono("Fuzzing", n_train_normal=90_000, n_cal_normal=30_000, n_test_frames=100_000),
        load_opel_astra_chrono("replay", train_frac=0.75, max_train_cal_frames=120_000),
        load_opel_astra_chrono("dosattack", train_frac=0.75, max_train_cal_frames=120_000, max_test_frames=180_000),
    ]

    # Add controlled suffix-only tampering on OpelAstra clean test slice
    oa_clean = load_opel_astra_chrono("testing", train_frac=0.75, max_train_cal_frames=120_000, max_test_frames=60_000)
    oa_suffix = ChronoSplit(
        dataset_name="OpelAstra_suffix_only",
        train=oa_clean.train,
        cal=oa_clean.cal,
        test=inject_suffix_only_attack(oa_clean.test, n_bursts=5, burst_len=20),
    )
    oa_suffix.verify_no_leakage()
    splits.append(oa_suffix)

    all_results: Dict[str, Any] = {}

    header = (
        f"{'Scenario':22s} | {'Policy / ECU':26s} | {'ImmPrev':>7s} | {'Subseq':>7s} | "
        f"{'FFE':>4s} | {'FPR_e2e':>8s} | {'WorstID':>8s} | {'BusOff':>6s} | {'BenDrop':>7s}"
    )
    print(header)
    print("-" * len(header))

    for sp in splits:
        qmodel, default_thr_q8, cal_thr_q8 = _fit_and_calibrate_level0(
            sp, n_estimators=100, max_samples=512, alpha_target=0.005
        )
        all_ids = np.unique(np.concatenate([sp.train.can_id, sp.cal.can_id, sp.test.can_id]))
        ecu_map_8 = build_synthetic_ecu_grouping(all_ids, n_ecus=8, seed=42)

        runs = [
            ("L0_Default_ProxyID", default_thr_q8, None),
            ("L0_Cal0.5pct_ProxyID", cal_thr_q8, None),
            ("L0_Cal0.5pct_MultiECU8", cal_thr_q8, ecu_map_8),
        ]
        sp_res: Dict[str, Any] = {
            "split_sizes": {
                "train_benign": len(sp.train),
                "cal_benign": len(sp.cal),
                "test_total": len(sp.test),
                "test_attack": int(np.sum(sp.test.label)),
                "test_episodes": int(np.max(sp.test.attack_group)),
            },
            "model_memory_bytes": qmodel.memory_bytes,
            "default_thresh_q8": default_thr_q8,
            "cal_0.5pct_thresh_q8": cal_thr_q8,
            "runs": {},
        }

        for run_name, thr_q8, ecu_map in runs:
            pol = Level0HardBlockPolicy(qmodel, thresh_depth_q8=thr_q8, sim_exec_ns=5_500)
            cfg = SimConfigV2(name=run_name, hw_overhead_ns=10_000, ecu_map=ecu_map)
            m = run_can_simulation_v2(sp.test, pol, cfg)
            sp_res["runs"][run_name] = m.to_dict()

            print(
                f"{sp.dataset_name:22s} | {run_name:26s} | "
                f"{100.0 * m.immediate_pre_eof_prevention_rate:6.1f}% | "
                f"{100.0 * m.subsequent_burst_prevention_rate:6.1f}% | "
                f"{m.first_frame_exposure_count:4d} | "
                f"{100.0 * m.e2e_benign_disruption_rate_global:7.3f}% | "
                f"{100.0 * m.worst_can_id_benign_disruption_rate:7.2f}% | "
                f"{m.bus_off_events:6d} | {m.benign_dropped_bus_off:7d}"
            )

        all_results[sp.dataset_name] = sp_res

    out_path = os.path.join(V2_DIR, "results", "step1b_baseline.json")
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(all_results, f, indent=2)
    print(f"\nSaved Step 1b baseline JSON to: {out_path}")


if __name__ == "__main__":
    main()
