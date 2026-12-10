#!/usr/bin/env python3
"""Step 2d: Full Marco 2 Comparative Gate Evaluation across 10 Chronological Scenarios.

Compares the complete ablation ladder (Bloco 1 Train -> Bloco 2 Bonferroni Cal -> Bloco 3 Blind Test):
  1. `Marco1_L1_k1`        : Marco 1 reference (L0 + L1 + Static S2 + k_confirm=1)
  2. `Marco1_L1_TempS2_k2` : Pure hysteresis + Stage2_Temporal ablation (L0 + L1 + TempS2 + k=2)
  3. `Marco2_AR4_f32_k2`   : Variant 2a (`AR(k=4)` float32 + TempS2 + k=2)
  4. `Marco2_AR4_i16_k2`   : Variant 2a (`AR(k=4)` int16 + TempS2 + k=2)
  5. `Marco2_MLP_PerID_k2` : Variant 2b-PerID (`Micro-MLP 33->16->5` L2 + TempS2 + k=2)
  6. `Marco2_MLP_Shared_k2`: Variant 2b-Shared (`Micro-MLP 8.4 KB` L1 + TempS2 + k=2)

Also includes `MultiECU8` sensitivity on `OpelAstra_benign_only`, `Speedometer`, and `Fuzzing`.

Usage:
    /home/bruno/venvs/cin0114_venv/bin/python v2/run_step2d_marco2_eval.py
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
    inject_suffix_only_attack,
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
from level2_policy import (
    Marco2Config,
    Marco2IntegratedPolicy,
    Stage2TemporalHybrid,
    calibrate_level2_on_bloco2,
)
from level2_predictor import (
    fit_level2_ar4,
    fit_level2_mlp_perid,
    fit_level2_mlp_shared,
)
from run_step1d_marco1_eval import (
    CalibratedStage2Hybrid,
    EmpiricalLatencySampler,
    _measure_rt_c_latency_profiles,
    _summarize_ns,
)
from sim_can_v2 import SimConfigV2, run_can_simulation_v2


def _fit_family_models(sp: ChronoSplit) -> Dict[str, Any]:
    """Fit and calibrate all ablation models strictly on Bloco 1 -> Bloco 2 for one vehicle family."""
    art_l1 = fit_and_calibrate_level0_level1(
        sp, id_mode=L1_MODE_OPEN_PNP, alpha_hard_total=0.0015, alpha_soft_total=0.06
    )
    id_to_slot = art_l1.l1_engine.id_to_slot
    s2_static = CalibratedStage2Hybrid(sp)
    s2_temp = Stage2TemporalHybrid(sp, id_to_slot, alpha_s2_static=0.001, alpha_s2_temp=0.001)

    ar4_f32, sr_ar_f = fit_level2_ar4(sp.train, id_to_slot, quantize_i16=False)
    calibrate_level2_on_bloco2(sp, art_l1, ar4_f32, sr_ar_f, alpha_soft_l2=0.005)

    ar4_i16, sr_ar_i = fit_level2_ar4(sp.train, id_to_slot, quantize_i16=True)
    calibrate_level2_on_bloco2(sp, art_l1, ar4_i16, sr_ar_i, alpha_soft_l2=0.005)

    mlp_perid, sr_mp = fit_level2_mlp_perid(sp.train, id_to_slot, quantize_i16=False, epochs=30)
    calibrate_level2_on_bloco2(sp, art_l1, mlp_perid, sr_mp, alpha_soft_l2=0.005)

    mlp_shared, sr_ms = fit_level2_mlp_shared(sp.train, id_to_slot, epochs=25)
    calibrate_level2_on_bloco2(sp, art_l1, mlp_shared, sr_ms, alpha_soft_l2=0.005)

    lat_vecs, lat_summaries = _measure_rt_c_latency_profiles(
        art_l1.qmodel_l0, art_l1.l1_engine, sp.cal.can_id, sp.cal.ts_ns, sp.cal.payload
    )
    # Measure real C Level 2 Phase B1 latency independently for EACH L2 architecture via CLOCK_MONOTONIC_RAW
    n_b2 = min(10_000, len(sp.cal))
    slots_b2 = np.array([id_to_slot.get(int(c), -1) for c in sp.cal.can_id[:n_b2]], dtype=np.int16)
    warm_n = min(2000, len(sp.train))
    for l2_key, l2_model in [
        ("l2_b1_ar4_f32", ar4_f32),
        ("l2_b1_ar4_i16", ar4_i16),
        ("l2_b1_mlp_perid", mlp_perid),
        ("l2_b1_mlp_shared", mlp_shared),
    ]:
        tmp_c2 = IpsCachesC11(allow_sets=8, block_prefix_sets=4, block_full_sets=4, c1_quar_sets=4)
        l2_model.reset_histories()
        for i in range(warm_n):
            sl = id_to_slot.get(int(sp.train.can_id[-warm_n + i]), -1)
            if sl >= 0:
                l2_model.t2_commit_and_precompute(
                    tmp_c2, sl, i + 1, int(sp.train.ts_ns[-warm_n + i]), sp.train.payload[-warm_n + i].tobytes()
                )
        v_ns = l2_model.bench_phase_b1_ns(tmp_c2, slots_b2, sp.cal.payload[:n_b2, :5])
        lat_vecs[l2_key] = v_ns
        lat_summaries[l2_key] = _summarize_ns(v_ns)

    return {
        "art_l1": art_l1,
        "s2_static": s2_static,
        "s2_temp": s2_temp,
        "ar4_f32": ar4_f32,
        "ar4_i16": ar4_i16,
        "mlp_perid": mlp_perid,
        "mlp_shared": mlp_shared,
        "lat_vecs": lat_vecs,
        "lat_summaries": lat_summaries,
    }


def main() -> None:
    print("=== STEP 2d: FULL MARCO 2 COMPARATIVE GATE EVALUATION (10 CHRONOLOGICAL SCENARIOS) ===\n")

    oa_ben = load_opel_astra_chrono("testing", train_frac=0.75, max_train_cal_frames=120_000, max_test_frames=80_000)
    oa_step = ChronoSplit(
        "OpelAstra_inrange_step",
        oa_ben.train,
        oa_ben.cal,
        inject_in_range_step_attack(oa_ben.test, oa_ben.train, target_can_id=0x0C5, target_byte=1, n_bursts=5, burst_len=20),
    )
    oa_ramp = ChronoSplit(
        "OpelAstra_inrange_ramp",
        oa_ben.train,
        oa_ben.cal,
        inject_in_range_gradual_ramp_attack(oa_ben.test, oa_ben.train, target_can_id=0x0C5, target_byte=1, slope_per_frame=6, n_bursts=5, burst_len=30),
    )
    oa_inrep = ChronoSplit(
        "OpelAstra_incadence_rep",
        oa_ben.train,
        oa_ben.cal,
        inject_in_cadence_stale_replay_attack(oa_ben.test, target_can_id=0x0C5, target_byte=1, n_bursts=5, burst_len=25, lookback_frames=300),
    )
    oa_suffix_rec = ChronoSplit(
        "OpelAstra_suffix_rec75",
        oa_ben.train,
        oa_ben.cal,
        inject_suffix_only_attack(oa_ben.test, n_bursts=5, burst_len=20, preserve_live_prefix=False),
    )
    oa_suffix_live = ChronoSplit(
        "OpelAstra_suffix_live",
        oa_ben.train,
        oa_ben.cal,
        inject_suffix_only_attack(oa_ben.test, n_bursts=5, burst_len=20, preserve_live_prefix=True),
    )
    oa_replay = load_opel_astra_chrono("replay", train_frac=0.75, max_train_cal_frames=120_000, max_test_frames=220_000)
    oa_dos = load_opel_astra_chrono("dosattack", train_frac=0.75, max_train_cal_frames=120_000, max_test_frames=180_000)
    speedo = load_speedometer_chrono(train_frac=0.75)
    fuzz = load_car_hacking_chrono("Fuzzing", n_train_normal=90_000, n_cal_normal=30_000, n_test_frames=100_000)

    for sp in (oa_step, oa_ramp, oa_inrep, oa_suffix_rec, oa_suffix_live):
        sp.verify_no_leakage()

    scenarios: List[Tuple[str, ChronoSplit, str, bool]] = [
        ("OpelAstra_benign_only", oa_ben, "oa", True),
        ("OpelAstra_suffix_rec75", oa_suffix_rec, "oa", False),
        ("OpelAstra_suffix_live", oa_suffix_live, "oa", False),
        ("OpelAstra_inrange_step", oa_step, "oa", False),
        ("OpelAstra_inrange_ramp", oa_ramp, "oa", False),
        ("OpelAstra_incadence_rep", oa_inrep, "oa", False),
        ("OpelAstra_replay", oa_replay, "oa", False),
        ("OpelAstra_dosattack", oa_dos, "oa", False),
        ("Speedometer", speedo, "speedo", True),
        ("Fuzzing", fuzz, "fuzz", True),
    ]

    fitted: Dict[str, Dict[str, Any]] = {}
    results: Dict[str, Any] = {}

    header = (
        f"{'Scenario':23s} | {'Policy':22s} | {'ImmPrev':>7s} | {'Subseq':>7s} | "
        f"{'FFE':>4s} | {'Disr1st':>8s} | {'PermLoss':>8s} | {'WorstID':>8s} | {'Atk/BenBO':>9s} | {'D7Blk':>5s}"
    )
    print(header)
    print("-" * len(header))

    for sc_name, sp, fam, run_multi_ecu in scenarios:
        if fam not in fitted:
            print(f"[Fitting family '{fam}' strictly on Bloco 1 -> Bloco 2...]", flush=True)
            fitted[fam] = _fit_family_models(sp)
        fm = fitted[fam]

        all_ids = np.unique(np.concatenate([sp.train.can_id, sp.cal.can_id, sp.test.can_id]))
        ecu_map_8 = build_synthetic_ecu_grouping(all_ids, n_ecus=8, seed=42)
        warm_tail = min(2000, len(sp.cal))
        w_ids = sp.cal.can_id[-warm_tail:]
        w_ts = sp.cal.ts_ns[-warm_tail:]
        w_pay = sp.cal.payload[-warm_tail:]

        policy_specs = [
            ("Marco1_L1_k1", "m1", None, 1, None),
            ("Marco1_L1_TempS2_k2", "m2", None, 2, None),
            ("Marco2_AR4_f32_k2", "m2", fm["ar4_f32"], 2, "l2_b1_ar4_f32"),
            ("Marco2_AR4_i16_k2", "m2", fm["ar4_i16"], 2, "l2_b1_ar4_i16"),
            ("Marco2_MLP_PerID_k2", "m2", fm["mlp_perid"], 2, "l2_b1_mlp_perid"),
            ("Marco2_MLP_Shared_k2", "m2", fm["mlp_shared"], 2, "l2_b1_mlp_shared"),
        ]

        sc_out: Dict[str, Any] = {
            "measured_c_latency_ns": fm["lat_summaries"],
            "runs": {},
            "multi_ecu8": {},
        }

        for pname, kind, l2_obj, k_conf, l2_lat_key in policy_specs:
            caches = IpsCachesC11(allow_sets=128, block_prefix_sets=64, block_full_sets=64, c1_quar_sets=64, stage2_q_max=64)
            l0_s = EmpiricalLatencySampler(fm["lat_vecs"]["l0"])
            l1_s = EmpiricalLatencySampler(fm["lat_vecs"]["l1"])
            c_s = EmpiricalLatencySampler(fm["lat_vecs"]["cache"])
            d7_s = EmpiricalLatencySampler(fm["lat_vecs"]["cache_d7_block_full"])
            l2_s = EmpiricalLatencySampler(fm["lat_vecs"][l2_lat_key]) if l2_lat_key is not None else None
            if kind == "m1":
                pol: Any = Marco1IntegratedPolicy(
                    fm["art_l1"],
                    stage2_eval=fm["s2_static"].eval_one,
                    caches=caches,
                    cfg=ThreeCacheConfig(tau_block_cache_s2=-0.01),
                    enable_shadow_allow_admission=True,
                    exec_d4_sampler=l0_s,
                    exec_l1_sampler=l1_s,
                    exec_cache_sampler=c_s,
                    exec_d7_sampler=d7_s,
                )
                s2_c_bytes = fm["s2_static"].memory_bytes
            else:
                pol = Marco2IntegratedPolicy(
                    fm["art_l1"],
                    stage2=fm["s2_temp"],
                    l2_eng=l2_obj,
                    caches=caches,
                    cfg=Marco2Config(k_confirm_block=k_conf, id_traj_guard_ttl_ns=30_000_000, enable_id_traj_guard=True),
                    enable_shadow_allow_admission=True,
                    exec_d4_sampler=l0_s,
                    exec_l1_sampler=l1_s,
                    exec_l2_sampler=l2_s,
                    exec_cache_sampler=c_s,
                    exec_d7_sampler=d7_s,
                )
                s2_c_bytes = fm["s2_temp"].memory_bytes
            pol.warmup_from_trace(w_ids, w_ts, w_pay)
            sim_cfg = SimConfigV2(name=pname, hw_overhead_ns=10_000, ecu_map=None, separate_attacker_ecu=True)
            m = run_can_simulation_v2(sp.test, pol, sim_cfg)
            d = m.to_dict()
            d["policy_telemetry"] = pol.get_policy_counters()
            l2_b = int(l2_obj.memory_bytes) if l2_obj is not None else 0
            rt_c_b = fm["art_l1"].qmodel_l0.memory_bytes + fm["art_l1"].l1_engine.memory_bytes + caches.memory_bytes + l2_b
            d["memory_breakdown_bytes"] = {
                "l0_bytes": fm["art_l1"].qmodel_l0.memory_bytes,
                "l1_bytes": fm["art_l1"].l1_engine.memory_bytes,
                "caches_c11_bytes": caches.memory_bytes,
                "l2_bytes": l2_b,
                "rt_path_c_bytes": rt_c_b,
                "stage2_async_c_bytes": s2_c_bytes,
                "total_c_models_bytes": rt_c_b + s2_c_bytes,
                "python_runtime_excluded": True,
            }
            sc_out["runs"][pname] = d

            imm_s = f"{100.0 * m.immediate_pre_eof_prevention_rate:6.1f}%" if m.attack_episodes > 0 else "   N/A "
            sub_s = f"{100.0 * m.subsequent_burst_prevention_rate:6.1f}%" if m.subsequent_attack_frames_total > 0 else "   N/A "
            print(
                f"{sc_name:23s} | {pname:22s} | {imm_s:>7s} | {sub_s:>7s} | "
                f"{m.first_frame_exposure_count:4d} | "
                f"{100.0 * m.first_attempt_benign_disruption_rate:7.3f}% | "
                f"{100.0 * m.permanent_benign_loss_rate:7.3f}% | "
                f"{100.0 * m.worst_can_id_benign_disruption_rate:7.2f}% | "
                f"{m.attacker_bus_off_events:4d}/{m.benign_ecu_bus_off_events:<4d} | "
                f"{m.benign_blocked_d7:5d}",
                flush=True,
            )

        # MultiECU8 sensitivity on key availability scenarios (comparing Marco1_L1_k1 vs AR4_f32 vs MLP_Shared)
        if run_multi_ecu:
            for pname, kind, l2_obj, k_conf, l2_lat_key in [
                ("Marco1_L1_k1", "m1", None, 1, None),
                ("Marco2_AR4_f32_k2", "m2", fm["ar4_f32"], 2, "l2_b1_ar4_f32"),
                ("Marco2_MLP_Shared_k2", "m2", fm["mlp_shared"], 2, "l2_b1_mlp_shared"),
            ]:
                caches = IpsCachesC11(allow_sets=128, block_prefix_sets=64, block_full_sets=64, c1_quar_sets=64, stage2_q_max=64)
                l0_s = EmpiricalLatencySampler(fm["lat_vecs"]["l0"])
                l1_s = EmpiricalLatencySampler(fm["lat_vecs"]["l1"])
                c_s = EmpiricalLatencySampler(fm["lat_vecs"]["cache"])
                d7_s = EmpiricalLatencySampler(fm["lat_vecs"]["cache_d7_block_full"])
                l2_s = EmpiricalLatencySampler(fm["lat_vecs"][l2_lat_key]) if l2_lat_key is not None else None
                if kind == "m1":
                    pol = Marco1IntegratedPolicy(
                        fm["art_l1"],
                        stage2_eval=fm["s2_static"].eval_one,
                        caches=caches,
                        cfg=ThreeCacheConfig(tau_block_cache_s2=-0.01),
                        enable_shadow_allow_admission=True,
                        exec_d4_sampler=l0_s,
                        exec_l1_sampler=l1_s,
                        exec_cache_sampler=c_s,
                        exec_d7_sampler=d7_s,
                    )
                else:
                    pol = Marco2IntegratedPolicy(
                        fm["art_l1"],
                        stage2=fm["s2_temp"],
                        l2_eng=l2_obj,
                        caches=caches,
                        cfg=Marco2Config(k_confirm_block=k_conf, id_traj_guard_ttl_ns=30_000_000, enable_id_traj_guard=True),
                        enable_shadow_allow_admission=True,
                        exec_d4_sampler=l0_s,
                        exec_l1_sampler=l1_s,
                        exec_l2_sampler=l2_s,
                        exec_cache_sampler=c_s,
                        exec_d7_sampler=d7_s,
                    )
                pol.warmup_from_trace(w_ids, w_ts, w_pay)
                sim_cfg = SimConfigV2(
                    name=f"{pname}_MultiECU8", hw_overhead_ns=10_000, ecu_map=ecu_map_8, separate_attacker_ecu=True
                )
                m = run_can_simulation_v2(sp.test, pol, sim_cfg)
                sc_out["multi_ecu8"][pname] = m.to_dict()
                print(
                    f"  [MultiECU8] {sc_name:11s} | {pname:22s} | "
                    f"Disr1st={100.0 * m.first_attempt_benign_disruption_rate:6.3f}% | "
                    f"PermLoss={100.0 * m.permanent_benign_loss_rate:6.3f}% | "
                    f"WorstID={100.0 * m.worst_can_id_benign_disruption_rate:6.2f}% | "
                    f"BenBO={m.benign_ecu_bus_off_events:4d}",
                    flush=True,
                )

        results[sc_name] = sc_out

    out_path = os.path.join(V2_DIR, "results", "step2d_marco2_eval.json")
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2)
    print(f"\nSaved Step 2d Marco 2 evaluation JSON to: {out_path}")


if __name__ == "__main__":
    main()
