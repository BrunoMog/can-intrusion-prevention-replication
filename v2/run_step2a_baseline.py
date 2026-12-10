#!/usr/bin/env python3
"""Step 2a Baseline: Marco 1 Performance on Stealthy In-Cadence/In-Range Attacks
+ Separate Attacker ECU Ablation (`separate_attacker_ecu=False` vs `True`).

Establishes the exact pre-Level-2 floor on the target threat class of Marco 2:
  1. `OpelAstra_inrange_step` (0x0C5 D1 — authentic distant payload, R_dt == 0)
  2. `OpelAstra_inrange_ramp` (0x0C5 D1 — smooth slope +6/frame inside [min, max], R_dt == 0)
  3. `OpelAstra_incadence_replay` (0x0C5 D1 — authentic stale trajectory 300 frames old, R_dt == 0)
  4. `Speedometer` & `Fuzzing` ablation: Coupled ECU vs Separate External Attacker ECU!

Usage:
    /home/bruno/venvs/cin0114_venv/bin/python v2/run_step2a_baseline.py
"""

from __future__ import annotations

import json
import os
import sys
from typing import Any, Dict, List, Tuple

import numpy as np

V2_DIR = os.path.dirname(os.path.abspath(__file__))
if V2_DIR not in sys.path:
    sys.path.insert(0, V2_DIR)

from datasets_chrono import (
    ChronoSplit,
    build_synthetic_ecu_grouping,
    inject_in_cadence_stale_replay_attack,
    inject_in_range_gradual_ramp_attack,
    inject_in_range_step_attack,
    load_car_hacking_chrono,
    load_opel_astra_chrono,
    load_speedometer_chrono,
)
from ips_caches import IpsCachesC11, ThreeCacheConfig
from level1_temporal import (
    L1_MODE_OPEN_PNP,
    Marco1IntegratedPolicy,
    fit_and_calibrate_level0_level1,
)
from run_step1d_marco1_eval import CalibratedStage2Hybrid
from sim_can_v2 import SimConfigV2, run_can_simulation_v2


def main() -> None:
    print("=== STEP 2a: MARCO 1 FLOOR ON IN-CADENCE/IN-RANGE ATTACKS + ATTACKER ECU ABLATION ===\n")

    oa_base = load_opel_astra_chrono("testing", train_frac=0.75, max_train_cal_frames=120_000, max_test_frames=80_000)
    oa_step = ChronoSplit(
        "OpelAstra_inrange_step",
        oa_base.train,
        oa_base.cal,
        inject_in_range_step_attack(oa_base.test, oa_base.train, target_can_id=0x0C5, target_byte=1, n_bursts=5, burst_len=20),
    )
    oa_ramp = ChronoSplit(
        "OpelAstra_inrange_ramp",
        oa_base.train,
        oa_base.cal,
        inject_in_range_gradual_ramp_attack(oa_base.test, oa_base.train, target_can_id=0x0C5, target_byte=1, slope_per_frame=6, n_bursts=5, burst_len=30),
    )
    oa_rep = ChronoSplit(
        "OpelAstra_incadence_replay",
        oa_base.train,
        oa_base.cal,
        inject_in_cadence_stale_replay_attack(oa_base.test, target_can_id=0x0C5, target_byte=1, n_bursts=5, burst_len=25, lookback_frames=300),
    )
    for sp in (oa_step, oa_ramp, oa_rep):
        sp.verify_no_leakage()

    speedo = load_speedometer_chrono(train_frac=0.75)
    fuzz = load_car_hacking_chrono("Fuzzing", n_train_normal=90_000, n_cal_normal=30_000, n_test_frames=100_000)

    scenarios: List[Tuple[str, ChronoSplit, str]] = [
        ("OpelAstra_inrange_step", oa_step, "oa"),
        ("OpelAstra_inrange_ramp", oa_ramp, "oa"),
        ("OpelAstra_incadence_rep", oa_rep, "oa"),
        ("Speedometer", speedo, "speedo"),
        ("Fuzzing", fuzz, "fuzz"),
    ]

    fitted: Dict[str, Tuple[Any, CalibratedStage2Hybrid]] = {}
    results: Dict[str, Any] = {}

    header = (
        f"{'Scenario':24s} | {'ECU / Attacker Model':28s} | {'ImmPrev':>7s} | {'Subseq':>7s} | "
        f"{'FFE':>4s} | {'FPR_e2e':>8s} | {'WorstID':>8s} | {'AtkBO/BenBO':>11s} | {'BenDrop':>7s}"
    )
    print(header)
    print("-" * len(header))

    for sc_name, sp, fam in scenarios:
        if fam not in fitted:
            art = fit_and_calibrate_level0_level1(
                sp, id_mode=L1_MODE_OPEN_PNP, alpha_hard_total=0.0015, alpha_soft_total=0.06
            )
            s2 = CalibratedStage2Hybrid(sp)
            fitted[fam] = (art, s2)
        art, s2 = fitted[fam]

        all_ids = np.unique(np.concatenate([sp.train.can_id, sp.cal.can_id, sp.test.can_id]))
        ecu_map_8 = build_synthetic_ecu_grouping(all_ids, n_ecus=8, seed=42)
        warm_tail = min(2000, len(sp.cal))

        sc_out: Dict[str, Any] = {"runs": {}}
        run_list = [
            ("ProxyID_Coupled", None, False),
            ("ProxyID_SepAttacker", None, True),
            ("MultiECU8_SepAttacker", ecu_map_8, True),
        ]

        for rlabel, ecu_map, sep_atk in run_list:
            caches = IpsCachesC11(allow_sets=128, block_prefix_sets=64, block_full_sets=64, c1_quar_sets=64, stage2_q_max=64)
            tcfg = ThreeCacheConfig(
                allow_ttl_ns=100_000_000,
                block_prefix_ttl_ns=25_000_000,
                block_full_ttl_ns=25_000_000,
                stage2_sim_latency_ns=200_000,
                stage2_q_max=64,
                tau_block_cache_s2=-0.01,
            )
            pol = Marco1IntegratedPolicy(art, stage2_eval=s2.eval_one, caches=caches, cfg=tcfg)
            pol.warmup_from_trace(sp.cal.can_id[-warm_tail:], sp.cal.ts_ns[-warm_tail:], sp.cal.payload[-warm_tail:])

            sim_cfg = SimConfigV2(
                name=rlabel, hw_overhead_ns=10_000, ecu_map=ecu_map, separate_attacker_ecu=sep_atk
            )
            m = run_can_simulation_v2(sp.test, pol, sim_cfg)
            d = m.to_dict()
            d["policy_telemetry"] = pol.get_policy_counters()
            sc_out["runs"][rlabel] = d

            print(
                f"{sc_name:24s} | {rlabel:28s} | "
                f"{100.0 * m.immediate_pre_eof_prevention_rate:6.1f}% | "
                f"{100.0 * m.subsequent_burst_prevention_rate:6.1f}% | "
                f"{m.first_frame_exposure_count:4d} | "
                f"{100.0 * m.e2e_benign_disruption_rate_global:7.3f}% | "
                f"{100.0 * m.worst_can_id_benign_disruption_rate:7.2f}% | "
                f"{m.attacker_bus_off_events:5d}/{m.benign_ecu_bus_off_events:<5d} | "
                f"{m.benign_dropped_bus_off:7d}"
            )

        results[sc_name] = sc_out

    out_path = os.path.join(V2_DIR, "results", "step2a_stealthy_baseline.json")
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2)
    print(f"\nSaved Step 2a baseline JSON to: {out_path}")


if __name__ == "__main__":
    main()
