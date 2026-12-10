#!/usr/bin/env python3
"""Passo 3a — Marco 2 Floor Validation on Cross-ID Masquerade & Stress Scenarios.

Implements Section 5.1 of `docs/marco3_spec.md`:
  Before evaluating any Level 3 model, executes all 4 Cross-ID attack/stress injectors
  across both independent vehicles (`OpelAstra` and `RenaultClio`) EXCLUSIVELY under
  the audited Marco 2 winner (`Marco2_AR4_i16_k2`, `separate_attacker_ecu=True`).

Outputs:
  `v2/results/step3a_cross_id_baseline.json` stratified by vehicle, target, byte,
  and individual attack episode (`episode_prevention_rates`), explicitly classifying
  which scenarios escape Marco 2 (`overall_attack_prevention_rate < 0.25`) vs. cases
  where AR4 already provides partial/strong detection.

Usage:
    /home/bruno/venvs/cin0114_venv/bin/python v2/run_step3a_baseline.py
"""

from __future__ import annotations

import datetime
import json
import os
import sys
import time
from typing import Any, Dict, List, Tuple

import numpy as np

V2_DIR = os.path.dirname(os.path.abspath(__file__))
if V2_DIR not in sys.path:
    sys.path.insert(0, V2_DIR)

from datasets_chrono import (
    ChronoSplit,
    inject_cross_id_contradictory_replay,
    inject_cross_id_plateau_freeze,
    inject_cross_id_slow_drift,
    inject_partner_silence_stress,
    load_opel_astra_chrono,
    load_renault_clio_chrono,
)
from ips_caches import IpsCachesC11, ThreeCacheConfig
from level1_temporal import (
    L1_MODE_OPEN_PNP,
    fit_and_calibrate_level0_level1,
)
from level2_policy import (
    Marco2Config,
    Marco2IntegratedPolicy,
    Stage2TemporalHybrid,
    calibrate_level2_on_bloco2,
)
from level2_predictor import fit_level2_ar4
from run_step1d_marco1_eval import (
    EmpiricalLatencySampler,
    _measure_rt_c_latency_profiles,
)
from sim_can_v2 import SimConfigV2, run_can_simulation_v2


def _fit_marco2_winner(sp: ChronoSplit) -> Dict[str, Any]:
    """Fit and calibrate audited `Marco2_AR4_i16_k2` strictly on Bloco 1 -> Bloco 2."""
    art_l1 = fit_and_calibrate_level0_level1(
        sp, id_mode=L1_MODE_OPEN_PNP, alpha_hard_total=0.0015, alpha_soft_total=0.06
    )
    id_to_slot = art_l1.l1_engine.id_to_slot
    s2_temp = Stage2TemporalHybrid(sp, id_to_slot, alpha_s2_static=0.001, alpha_s2_temp=0.001)
    ar4_i16, sr_ar_i = fit_level2_ar4(sp.train, id_to_slot, quantize_i16=True)
    calibrate_level2_on_bloco2(sp, art_l1, ar4_i16, sr_ar_i, alpha_soft_l2=0.005)

    lat_vecs, lat_summaries = _measure_rt_c_latency_profiles(
        art_l1.qmodel_l0, art_l1.l1_engine, sp.cal.can_id, sp.cal.ts_ns, sp.cal.payload
    )
    n_b2 = min(10_000, len(sp.cal))
    slots_b2 = np.array([id_to_slot.get(int(c), -1) for c in sp.cal.can_id[:n_b2]], dtype=np.int16)
    warm_n = min(2000, len(sp.train))
    c_bench = IpsCachesC11(128, 64, 64, 64, 64)
    ar4_i16.reset_histories()
    for i in range(warm_n):
        sl = id_to_slot.get(int(sp.train.can_id[i]), -1)
        if sl >= 0:
            ar4_i16.t2_commit_and_precompute(
                c_bench, sl, i + 1, int(sp.train.ts_ns[i]), sp.train.payload[i].tobytes()
            )
    lat_vecs["l2_b1_ar4_i16"] = ar4_i16.bench_phase_b1_ns(
        c_bench, slots_b2, sp.cal.payload[:n_b2, :5]
    )
    return {
        "art_l1": art_l1,
        "s2_temp": s2_temp,
        "ar4_i16": ar4_i16,
        "lat_vecs": lat_vecs,
        "lat_summaries": lat_summaries,
    }


def _run_one_scenario(
    sc_name: str,
    vehicle: str,
    target_desc: str,
    injector_kind: str,
    sp: ChronoSplit,
    fam: Dict[str, Any],
) -> Dict[str, Any]:
    t0 = time.monotonic()
    art_l1 = fam["art_l1"]
    s2_temp = fam["s2_temp"]
    ar4_i16 = fam["ar4_i16"]
    lat_vecs = fam["lat_vecs"]

    caches = IpsCachesC11(
        allow_sets=128, block_prefix_sets=64, block_full_sets=64, c1_quar_sets=64, stage2_q_max=64
    )
    m2_cfg = Marco2Config(
        k_confirm_block=2,
        id_traj_guard_ttl_ns=30_000_000,
        enable_id_traj_guard=True,
    )

    pol = Marco2IntegratedPolicy(
        art_l1,
        stage2=s2_temp,
        l2_eng=ar4_i16,
        caches=caches,
        cfg=m2_cfg,
        enable_shadow_allow_admission=True,
        exec_d4_sampler=EmpiricalLatencySampler(lat_vecs["l0"]),
        exec_l1_sampler=EmpiricalLatencySampler(lat_vecs["l1"]),
        exec_l2_sampler=EmpiricalLatencySampler(lat_vecs["l2_b1_ar4_i16"]),
        exec_cache_sampler=EmpiricalLatencySampler(lat_vecs["cache"]),
        exec_d7_sampler=EmpiricalLatencySampler(lat_vecs["cache_d7_block_full"]),
    )
    warm_tail = min(2000, len(sp.cal))
    pol.warmup_from_trace(
        sp.cal.can_id[-warm_tail:], sp.cal.ts_ns[-warm_tail:], sp.cal.payload[-warm_tail:]
    )

    sim_cfg = SimConfigV2(
        name="Marco2_AR4_i16_k2",
        hw_overhead_ns=10_000,
        ecu_map=None,
        separate_attacker_ecu=True,
    )
    m = run_can_simulation_v2(sp.test, pol, sim_cfg)
    d = m.to_dict()
    d["vehicle"] = vehicle
    d["target"] = target_desc
    d["injector"] = injector_kind
    d["elapsed_s"] = round(time.monotonic() - t0, 2)
    d["policy_telemetry"] = pol.get_policy_counters()

    # Classify whether this attack scenario escapes Marco 2 (< 25% overall prevention)
    if m.total_attack_frames > 0:
        d["escapes_marco2_lt25"] = bool(m.overall_attack_prevention_rate < 0.25)
    else:
        d["escapes_marco2_lt25"] = None
    return d


def build_step3a_scenarios() -> Tuple[Dict[str, ChronoSplit], List[Tuple[str, str, str, str, ChronoSplit]]]:
    """Build deterministic Passo 3a scenarios on OpelAstra and RenaultClio (zero leakage)."""
    # OpelAstra: 200k train+cal (exact same as Step 2d), 150k blind test (~115s driving)
    oa = load_opel_astra_chrono(
        "testing", train_frac=0.75, max_train_cal_frames=200_000, max_test_frames=150_000
    )
    # RenaultClio: 120k train+cal (~144s Bloco 1 + 48s Bloco 2), full testing.log (~82.5s Bloco 3)
    rc = load_renault_clio_chrono(
        "testing", train_frac=0.75, max_train_cal_frames=120_000, max_test_frames=None
    )

    def _wrap(name: str, base: ChronoSplit, test_trace) -> ChronoSplit:
        sp = ChronoSplit(name, base.train, base.cal, test_trace)
        sp.verify_no_leakage()
        return sp

    scenarios: List[Tuple[str, str, str, str, ChronoSplit]] = [
        # --- OpelAstra ---
        ("OpelAstra_benign_only", "OpelAstra", "none", "benign", oa),
        (
            "OpelAstra_xid_freeze_0x0C9_D4", "OpelAstra", "0x0C9:D4", "plateau_freeze",
            _wrap("OpelAstra_xid_freeze_0x0C9_D4", oa, inject_cross_id_plateau_freeze(
                oa.test, target_can_id=0x0C9, target_byte=4, n_bursts=10, burst_dur_ns=2_000_000_000
            )),
        ),
        (
            "OpelAstra_xid_freeze_0x3F9_D3", "OpelAstra", "0x3F9:D3", "plateau_freeze",
            _wrap("OpelAstra_xid_freeze_0x3F9_D3", oa, inject_cross_id_plateau_freeze(
                oa.test, target_can_id=0x3F9, target_byte=3, n_bursts=10, burst_dur_ns=2_500_000_000
            )),
        ),
        (
            "OpelAstra_xid_slowdrift_0x0C9_D4", "OpelAstra", "0x0C9:D4", "slow_drift",
            _wrap("OpelAstra_xid_slowdrift_0x0C9_D4", oa, inject_cross_id_slow_drift(
                oa.test, oa.train, target_can_id=0x0C9, target_byte=4, n_bursts=10, burst_dur_ns=2_000_000_000
            )),
        ),
        (
            "OpelAstra_xid_slowdrift_0x3F9_D3", "OpelAstra", "0x3F9:D3", "slow_drift",
            _wrap("OpelAstra_xid_slowdrift_0x3F9_D3", oa, inject_cross_id_slow_drift(
                oa.test, oa.train, target_can_id=0x3F9, target_byte=3, n_bursts=10, burst_dur_ns=2_500_000_000
            )),
        ),
        (
            "OpelAstra_xid_creplay_0x0C9_D4", "OpelAstra", "0x0C9:D4", "contradictory_replay",
            _wrap("OpelAstra_xid_creplay_0x0C9_D4", oa, inject_cross_id_contradictory_replay(
                oa.test, target_can_id=0x0C9, target_byte=4, n_bursts=10, burst_dur_ns=2_000_000_000
            )),
        ),
        (
            "OpelAstra_xid_creplay_0x3F9_D3", "OpelAstra", "0x3F9:D3", "contradictory_replay",
            _wrap("OpelAstra_xid_creplay_0x3F9_D3", oa, inject_cross_id_contradictory_replay(
                oa.test, target_can_id=0x3F9, target_byte=3, n_bursts=10, burst_dur_ns=2_500_000_000
            )),
        ),
        (
            "OpelAstra_xid_silence_benign_drop0x0D3", "OpelAstra", "drop_0x0D3", "partner_silence_benign",
            _wrap("OpelAstra_xid_silence_benign_drop0x0D3", oa, inject_partner_silence_stress(
                oa.test, partner_can_id=0x0D3, mode="benign_silence", n_windows=3, include_global_silence=True
            )),
        ),
        (
            "OpelAstra_xid_silence_atk_0x0C9_D4", "OpelAstra", "0x0C9:D4(-0x0D3)", "partner_silence_attack",
            _wrap("OpelAstra_xid_silence_atk_0x0C9_D4", oa, inject_partner_silence_stress(
                oa.test, partner_can_id=0x0D3, target_can_id=0x0C9, target_byte=4,
                mode="attack_with_silence", n_windows=8, window_dur_ns=2_000_000_000
            )),
        ),
        # --- RenaultClio ---
        ("RenaultClio_benign_only", "RenaultClio", "none", "benign", rc),
        (
            "RenaultClio_xid_freeze_0x354_D0", "RenaultClio", "0x354:D0", "plateau_freeze",
            _wrap("RenaultClio_xid_freeze_0x354_D0", rc, inject_cross_id_plateau_freeze(
                rc.test, target_can_id=0x354, target_byte=0, n_bursts=10, burst_dur_ns=2_000_000_000
            )),
        ),
        (
            "RenaultClio_xid_freeze_0x29A_D0", "RenaultClio", "0x29A:D0", "plateau_freeze",
            _wrap("RenaultClio_xid_freeze_0x29A_D0", rc, inject_cross_id_plateau_freeze(
                rc.test, target_can_id=0x29A, target_byte=0, n_bursts=10, burst_dur_ns=2_000_000_000
            )),
        ),
        (
            "RenaultClio_xid_slowdrift_0x354_D0", "RenaultClio", "0x354:D0", "slow_drift",
            _wrap("RenaultClio_xid_slowdrift_0x354_D0", rc, inject_cross_id_slow_drift(
                rc.test, rc.train, target_can_id=0x354, target_byte=0, n_bursts=10, burst_dur_ns=2_000_000_000
            )),
        ),
        (
            "RenaultClio_xid_slowdrift_0x29A_D0", "RenaultClio", "0x29A:D0", "slow_drift",
            _wrap("RenaultClio_xid_slowdrift_0x29A_D0", rc, inject_cross_id_slow_drift(
                rc.test, rc.train, target_can_id=0x29A, target_byte=0, n_bursts=10, burst_dur_ns=2_000_000_000
            )),
        ),
        (
            "RenaultClio_xid_creplay_0x354_D0", "RenaultClio", "0x354:D0", "contradictory_replay",
            _wrap("RenaultClio_xid_creplay_0x354_D0", rc, inject_cross_id_contradictory_replay(
                rc.test, target_can_id=0x354, target_byte=0, n_bursts=10, burst_dur_ns=2_000_000_000
            )),
        ),
        (
            "RenaultClio_xid_creplay_0x29A_D0", "RenaultClio", "0x29A:D0", "contradictory_replay",
            _wrap("RenaultClio_xid_creplay_0x29A_D0", rc, inject_cross_id_contradictory_replay(
                rc.test, target_can_id=0x29A, target_byte=0, n_bursts=10, burst_dur_ns=2_000_000_000
            )),
        ),
        (
            "RenaultClio_xid_silence_benign_drop0x29A", "RenaultClio", "drop_0x29A", "partner_silence_benign",
            _wrap("RenaultClio_xid_silence_benign_drop0x29A", rc, inject_partner_silence_stress(
                rc.test, partner_can_id=0x29A, mode="benign_silence", n_windows=3, include_global_silence=True
            )),
        ),
        (
            "RenaultClio_xid_silence_atk_0x354_D0", "RenaultClio", "0x354:D0(-0x29A)", "partner_silence_attack",
            _wrap("RenaultClio_xid_silence_atk_0x354_D0", rc, inject_partner_silence_stress(
                rc.test, partner_can_id=0x29A, target_can_id=0x354, target_byte=0,
                mode="attack_with_silence", n_windows=8, window_dur_ns=2_000_000_000
            )),
        ),
    ]
    return {"OpelAstra": oa, "RenaultClio": rc}, scenarios


def main() -> None:
    print("=== PASSO 3a: MARCO 2 (`AR4_i16_k2`) FLOOR ON CROSS-ID SCENARIOS (OPELASTRA + RENAULTCLIO) ===\n")
    t_all = time.monotonic()

    base_splits, scenarios = build_step3a_scenarios()
    fitted: Dict[str, Dict[str, Any]] = {}
    for veh, sp in base_splits.items():
        print(f"Fitting & calibrating Marco2_AR4_i16_k2 on {veh} (Bloco 1={len(sp.train):,}, Bloco 2={len(sp.cal):,})...", flush=True)
        fitted[veh] = _fit_marco2_winner(sp)

    header = (
        f"\n{'Scenario':38s} | {'Eps':>3s} | {'AtkFrm':>6s} | {'Prev%':>6s} | "
        f"{'EpMin-Max%':>11s} | {'FFE':>3s} | {'Disr1st':>7s} | {'BenBO':>5s} | {'Escape<25%':>10s}"
    )
    print(header)
    print("-" * len(header))

    results: Dict[str, Any] = {
        "generated_at_utc": datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "policy": "Marco2_AR4_i16_k2",
        "separate_attacker_ecu": True,
        "scenarios": {},
    }

    for sc_name, veh, target_desc, inj_kind, sp in scenarios:
        d = _run_one_scenario(sc_name, veh, target_desc, inj_kind, sp, fitted[veh])
        results["scenarios"][sc_name] = d

        ep_rates = list(d["episode_prevention_rates"].values())
        if ep_rates:
            ep_rng = f"{100.0*min(ep_rates):4.1f}-{100.0*max(ep_rates):4.1f}%"
        else:
            ep_rng = "    -      "
        esc_str = "-" if d["escapes_marco2_lt25"] is None else ("YES" if d["escapes_marco2_lt25"] else "NO (AR4)")

        print(
            f"{sc_name:38s} | {d['attack_episodes']:3d} | {d['total_attack_frames']:6d} | "
            f"{100.0*d['overall_attack_prevention_rate']:5.1f}% | {ep_rng:>11s} | "
            f"{d['first_frame_exposure_count']:3d} | {100.0*d['first_attempt_benign_disruption_rate']:6.3f}% | "
            f"{d['benign_ecu_bus_off_events']:5d} | {esc_str:>10s}",
            flush=True,
        )

    out_path = os.path.join(V2_DIR, "results", "step3a_cross_id_baseline.json")
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2)
    print(f"\nSaved Passo 3a baseline JSON to: {out_path} (total {time.monotonic() - t_all:.1f}s)")


if __name__ == "__main__":
    main()
