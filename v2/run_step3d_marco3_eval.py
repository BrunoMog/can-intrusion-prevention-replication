#!/usr/bin/env python3
"""Phase 3 (Step 3d): Full Marco 3 Paired Gate Evaluation across 4 Datasets.

Implements Sections 5 & 7 of `docs/marco3_spec.md`:
  Evaluates the complete paired ablation ladder strictly on identical chronological traces,
  identical injected attack episodes, identical `SimConfigV2`, and deterministic seeds:
    1. `Marco2_AR4_i16_k2` : Audited Marco 2 winner (`L0 + L1 + Caches + AR4_i16 + TempS2`, k=2)
    2. `L3_ATTN`           : Variant A (`PerIdKVCache` + Softmax + Age Decay + Min Partner Support >= 2)
    3. `L3_ATTN_FIFO16`    : Controlled ablation sharing identically trained `L3_ATTN` weights on FIFO-16
    4. `L3_LINEAR`         : Variant B (Cross-ID Sparse Ridge with zero/mean imputation)

Evaluation Matrix:
  A. Exact 18 Passo 3a Cross-ID & Stress Scenarios (`OpelAstra` 9 + `RenaultClio` 9),
     preserving 100% episode-for-episode parity with `v2/results/step3a_cross_id_baseline.json`:
       - 13 primary Marco 2-escape scenarios (`OpelAstra`: 7, `RenaultClio`: 6)
       - 1 AR4-detectable scenario (`RenaultClio_xid_creplay_0x29A_D0`, reported separately)
       - 4 benign / partner-silence benign availability scenarios
  B. Mandatory Non-Regression Controls (Section 5.3):
       - `OpelAstra`: `benign_only (+MultiECU8)`, `replay`, `dosattack`, `inrange_step`,
                      `inrange_ramp`, `incadence_rep`, `suffix_rec75`, `suffix_live`
       - `RenaultClio`: `benign_only (+MultiECU8)`, `dosattack (0x000, DLC=8)`,
                        `fuzzing_payload (0x18A, DLC=8)`
       - `Speedometer (+MultiECU8)` & `CarHacking_Fuzzing (+MultiECU8)`:
                      clean fallback (`num_l3_calibrated == 0`, zero regression)

Metrics & Statistical Rigor:
  - `Prev%` (global), `Prev%|diff>=3` (physically distinguishable attack frames), `EpDet%`
  - Paired `DeltaPrev` & `DeltaDisr1st` with 95% paired bootstrap CIs (2,000 resamples over episodes)
  - Real C11 `CLOCK_MONOTONIC_RAW` latency distributions (`P50/P95/P99/P99.9/Max`) for Phase A/B1/C
  - Full C11 memory breakdown (`rt_path_c_bytes` + `stage2_async_c_bytes`, `python_runtime_excluded=True`)
  - Transparent programmatic Gate verdict (Section 7.2)

Output:
  `v2/results/step3d_marco3_eval.json`

Usage:
    /home/bruno/venvs/cin0114_venv/bin/python v2/run_step3d_marco3_eval.py
"""

from __future__ import annotations

import datetime
import json
import os
import sys
import time
from collections import deque
from typing import Any, Deque, Dict, List, Optional, Tuple

import numpy as np

V2_DIR = os.path.dirname(os.path.abspath(__file__))
if V2_DIR not in sys.path:
    sys.path.insert(0, V2_DIR)

from datasets_chrono import (
    CanTrace,
    ChronoSplit,
    build_synthetic_ecu_grouping,
    inject_in_cadence_stale_replay_attack,
    inject_in_range_gradual_ramp_attack,
    inject_in_range_step_attack,
    inject_suffix_only_attack,
    load_car_hacking_chrono,
    load_opel_astra_chrono,
    load_renault_clio_chrono,
    load_speedometer_chrono,
)
from ips_caches import IpsCachesC11
from level1_temporal import L1_MODE_OPEN_PNP, fit_and_calibrate_level0_level1
from level2_policy import (
    Marco2Config,
    Marco2IntegratedPolicy,
    Stage2TemporalHybrid,
    calibrate_level2_on_bloco2,
)
from level2_predictor import fit_level2_ar4
from level3_cross_id import (
    FittedLevel3Artifacts,
    build_cross_id_context,
    clone_attn_as_fifo16,
    fit_level3_attn,
    fit_level3_linear,
)
from level3_policy import (
    Level3CrossIdPolicy,
    Marco3Config,
    build_stage2_cross_id_hybrid,
)
from run_step1d_marco1_eval import (
    EmpiricalLatencySampler,
    _measure_rt_c_latency_profiles,
    _summarize_ns,
)
from run_step3a_baseline import build_step3a_scenarios
from sim_can_v2 import Decision, SimConfigV2, run_can_simulation_v2


# ==============================================================================
# Statistical Helpers: Paired Bootstrap 95% CI & Physical Distinguishability
# ==============================================================================


def paired_bootstrap_ci_pp(
    diffs_frac: List[float], n_boot: int = 2000, seed: int = 42
) -> Dict[str, Any]:
    """Paired bootstrap 95% CI (in percentage points) over episode-level differences."""
    arr = np.asarray(diffs_frac, dtype=np.float64) * 100.0
    n = len(arr)
    if n == 0:
        return {"n_episodes": 0, "mean_pp": 0.0, "ci95_low_pp": 0.0, "ci95_high_pp": 0.0}
    mean_v = float(np.mean(arr))
    if n == 1:
        return {
            "n_episodes": 1,
            "mean_pp": round(mean_v, 3),
            "ci95_low_pp": round(mean_v, 3),
            "ci95_high_pp": round(mean_v, 3),
        }
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, n, size=(n_boot, n))
    means = np.mean(arr[idx], axis=1)
    lo, hi = np.quantile(means, [0.025, 0.975])
    return {
        "n_episodes": int(n),
        "mean_pp": round(mean_v, 3),
        "ci95_low_pp": round(float(lo), 3),
        "ci95_high_pp": round(float(hi), 3),
    }


def hierarchical_bootstrap_ci_pp(
    scenario_ep_diffs: List[List[float]], n_boot: int = 2000, seed: int = 42
) -> Dict[str, Any]:
    """Two-stage hierarchical paired bootstrap 95% CI (scenarios -> episodes within scenario).

    Accounts for intra-scenario clustering when episodes share a target ID / vehicle trace.
    Each replicate resamples `S` scenarios with replacement and, inside each drawn scenario,
    resamples its episodes with replacement, taking the equal-scenario mean (in p.p.).
    """
    valid_scs = [np.asarray(ep_l, dtype=np.float64) * 100.0 for ep_l in scenario_ep_diffs if len(ep_l) > 0]
    S = len(valid_scs)
    if S == 0:
        return {"n_scenarios": 0, "mean_pp": 0.0, "ci95_low_pp": 0.0, "ci95_high_pp": 0.0}
    sc_means = [float(np.mean(a)) for a in valid_scs]
    mean_v = float(np.mean(sc_means))
    if S == 1:
        return {
            "n_scenarios": 1,
            "mean_pp": round(mean_v, 3),
            "ci95_low_pp": round(mean_v, 3),
            "ci95_high_pp": round(mean_v, 3),
        }
    rng = np.random.default_rng(seed)
    boot_vals = np.empty(n_boot, dtype=np.float64)
    for b in range(n_boot):
        drawn_scs = rng.integers(0, S, size=S)
        acc = 0.0
        for sc_idx in drawn_scs:
            arr = valid_scs[int(sc_idx)]
            ep_idx = rng.integers(0, len(arr), size=len(arr))
            acc += float(np.mean(arr[ep_idx]))
        boot_vals[b] = acc / float(S)
    lo, hi = np.quantile(boot_vals, [0.025, 0.975])
    return {
        "n_scenarios": int(S),
        "mean_pp": round(mean_v, 3),
        "ci95_low_pp": round(float(lo), 3),
        "ci95_high_pp": round(float(hi), 3),
    }


def _parse_target_cid_byte(target_desc: str) -> Optional[Tuple[int, int]]:
    """Parse target strings like `0x0C9:D4` or `0x354:D0(-0x29A)` -> `(0x0C9, 4)`."""
    if not target_desc.startswith("0x") or ":D" not in target_desc:
        return None
    base = target_desc.split("(")[0]
    cid_s, b_s = base.split(":D")
    return int(cid_s, 16), int(b_s)


def compute_attack_diff_metadata(
    base_test: CanTrace, atk_test: CanTrace, target_desc: str
) -> Optional[Dict[str, Any]]:
    """Compute exact per-frame physical perturbation `|atk_byte - orig_byte|` for single-byte injectors."""
    parsed = _parse_target_cid_byte(target_desc)
    if parsed is None:
        return None
    tcid, tb = parsed
    atk_idx = np.flatnonzero(atk_test.label == 1)
    if len(atk_idx) == 0:
        return None

    # Map original benign timestamps of target_can_id -> original byte value
    base_mask = base_test.can_id == tcid
    orig_by_ts: Dict[int, int] = {
        int(t): int(v)
        for t, v in zip(base_test.ts_ns[base_mask], base_test.payload[base_mask, tb])
    }

    diffs: List[int] = []
    frame_info: List[Tuple[int, bytes, int, int]] = []  # (ts_ns, payload_8, abs_diff, ep_id)
    for i in atk_idx:
        t = int(atk_test.ts_ns[i])
        orig_v = orig_by_ts.get(t)
        if orig_v is None:
            continue
        atk_v = int(atk_test.payload[i, tb])
        ad = abs(atk_v - orig_v)
        diffs.append(ad)
        frame_info.append((t, atk_test.payload[i].tobytes(), ad, int(atk_test.attack_group[i])))

    if not diffs:
        return None
    d_arr = np.asarray(diffs, dtype=np.int32)
    return {
        "target_can_id": tcid,
        "target_byte": tb,
        "n_attack_frames_matched": int(len(d_arr)),
        "frac_diff_eq_0": round(float(np.mean(d_arr == 0)), 4),
        "frac_diff_le_2": round(float(np.mean(d_arr <= 2)), 4),
        "frac_diff_ge_3": round(float(np.mean(d_arr >= 3)), 4),
        "n_diff_ge_3": int(np.sum(d_arr >= 3)),
        "p50_abs_diff": round(float(np.median(d_arr)), 2),
        "p90_abs_diff": round(float(np.quantile(d_arr, 0.90)), 2),
        "max_abs_diff": int(np.max(d_arr)),
        "_frames": frame_info,  # Stripped before JSON serialization
    }


def _attach_diff_ge3_observer(
    pol: Any, diff_meta: Optional[Dict[str, Any]]
) -> Optional[Dict[str, Any]]:
    """Non-invasive Phase C observer measuring exact prevention rate on `|orig - atk| >= 3` frames."""
    if diff_meta is None:
        return None
    tcid = int(diff_meta["target_can_id"])
    frames: List[Tuple[int, bytes, int, int]] = diff_meta["_frames"]

    # Group pending attack frames by exact payload_8 in chronological FIFO order
    pending_by_pay: Dict[bytes, Deque[Tuple[int, int]]] = {}
    for t_orig, p8, ad, _ep in frames:
        pending_by_pay.setdefault(p8, deque()).append((t_orig, ad))

    state = {
        "delivered_total": 0,
        "delivered_ge3": 0,
        "total_matched": len(frames),
        "total_ge3": int(diff_meta["n_diff_ge_3"]),
    }

    orig_on_c = pol.on_phase_c_eof

    def wrapped_on_c(info, final_decision):
        orig_on_c(info, final_decision)
        if info.can_id == tcid:
            dq = pending_by_pay.get(info.payload_8)
            if dq:
                # Pop expired entries (> 60 ms old, never retried after Bus-Off)
                while dq and (info.ts_ns - dq[0][0]) > 60_000_000:
                    dq.popleft()
                if dq and info.ts_ns >= dq[0][0]:
                    _t0, ad = dq.popleft()
                    state["delivered_total"] += 1
                    if ad >= 3:
                        state["delivered_ge3"] += 1

    pol.on_phase_c_eof = wrapped_on_c
    return state


# ==============================================================================
# Family Model Fitting + Real C11 CLOCK_MONOTONIC_RAW Benchmarks
# ==============================================================================


def _bench_l3_engine(
    l3_art: FittedLevel3Artifacts,
    sp: ChronoSplit,
    id_to_slot: Dict[int, int],
) -> Tuple[Dict[str, np.ndarray], Dict[str, Dict[str, Any]]]:
    """Measure real C11 `CLOCK_MONOTONIC_RAW` latency for Phase A, B1, and C on Bloco 2."""
    eng = l3_art.engine
    eng.reset_state()
    warm_n = min(2000, len(sp.train))
    for i in range(warm_n):
        sl = id_to_slot.get(int(sp.train.can_id[-warm_n + i]), -1)
        if sl >= 0:
            eng.t2_commit_kv(
                sl, i + 1, int(sp.train.ts_ns[-warm_n + i]),
                sp.train.payload[-warm_n + i].tobytes(), clear_suspect=True,
            )

    # Filter Bloco 2 frames belonging to L3-calibrated slots for accurate active-path timing
    n_b2 = min(10_000, len(sp.cal))
    cal_ids = sp.cal.can_id[:n_b2]
    cal_ts = sp.cal.ts_ns[:n_b2]
    cal_pay = sp.cal.payload[:n_b2]
    cal_slots = np.array([id_to_slot.get(int(c), -1) for c in cal_ids], dtype=np.int16)
    cal_seqs = np.arange(warm_n + 1, warm_n + 1 + n_b2, dtype=np.uint64)

    active_mask = np.array([int(sl) in eng.calibrated_slots for sl in cal_slots], dtype=bool)
    if np.any(active_mask):
        sl_a = cal_slots[active_mask]
        cid_a = cal_ids[active_mask].astype(np.uint16)
        sq_a = cal_seqs[active_mask]
        ts_a = cal_ts[active_mask].astype(np.uint64)
        p5_a = cal_pay[active_mask, :5]
        # Advance KV cache lightly before Phase A/B1 bench so timestamps are fresh (< T_max)
        t_last = int(ts_a[0])
        for sl_k in eng.calibrated_slots:
            eng.t2_commit_kv(sl_k, warm_n + 1, t_last - 1_000_000, bytes(8), clear_suspect=True)
        for p_list in l3_art.ctx.partner_slots.values():
            for p_sl in p_list:
                eng.t2_commit_kv(p_sl, warm_n + 1, t_last - 1_000_000, bytes(8), clear_suspect=True)
        ts_const = np.full_like(ts_a, t_last)
        sq_bench = np.full_like(sq_a, warm_n + 10_000)
        v_a = eng.bench_phase_a_ns(sl_a, sq_bench, ts_const)
        v_b1 = eng.bench_phase_b1_ns(sl_a, cid_a, sq_bench, ts_const, p5_a)
    else:
        v_a = np.zeros(100, dtype=np.uint64)
        v_b1 = np.zeros(100, dtype=np.uint64)

    # Phase C KV commit bench over all mapped slots in Bloco 2
    mapped_mask = cal_slots >= 0
    if np.any(mapped_mask):
        eng.reset_state()
        v_c = eng.bench_phase_c_ns(
            cal_slots[mapped_mask],
            np.arange(1, int(np.sum(mapped_mask)) + 1, dtype=np.uint64),
            cal_ts[mapped_mask].astype(np.uint64),
            cal_pay[mapped_mask],
        )
    else:
        v_c = np.zeros(100, dtype=np.uint64)

    eng.reset_state()
    vecs = {"phase_a": v_a, "phase_b1": v_b1, "phase_c": v_c}
    sums = {k: _summarize_ns(v) for k, v in vecs.items()}
    return vecs, sums


def _fit_vehicle_family(veh_name: str, sp: ChronoSplit) -> Dict[str, Any]:
    """Fit & calibrate Marco 2 (`AR4_i16_k2`) and all 3 Level 3 variants strictly on Bloco 1 -> Bloco 2."""
    t0 = time.monotonic()
    art_l1 = fit_and_calibrate_level0_level1(
        sp, id_mode=L1_MODE_OPEN_PNP, alpha_hard_total=0.0015, alpha_soft_total=0.06
    )
    id_to_slot = art_l1.l1_engine.id_to_slot
    s2_temp = Stage2TemporalHybrid(sp, id_to_slot, alpha_s2_static=0.001, alpha_s2_temp=0.001)

    ar4_i16, sr_ar = fit_level2_ar4(sp.train, id_to_slot, quantize_i16=True)
    calibrate_level2_on_bloco2(sp, art_l1, ar4_i16, sr_ar, alpha_soft_l2=0.005)

    # Build Cross-ID causal context once, fit L3_ATTN, clone exact weights to L3_ATTN_FIFO16, fit L3_LINEAR
    ctx = build_cross_id_context(sp, id_to_slot)
    art_attn = fit_level3_attn(sp, id_to_slot, ctx=ctx, seed=42)
    art_fifo = clone_attn_as_fifo16(art_attn)
    art_lin = fit_level3_linear(sp, id_to_slot, ctx=ctx)

    # Real C11 CLOCK_MONOTONIC_RAW latency measurements for L0, L1, Caches, L2_AR4_i16, and L3 (all 3 variants)
    lat_vecs, lat_summaries = _measure_rt_c_latency_profiles(
        art_l1.qmodel_l0, art_l1.l1_engine, sp.cal.can_id, sp.cal.ts_ns, sp.cal.payload
    )
    n_b2 = min(10_000, len(sp.cal))
    slots_b2 = np.array([id_to_slot.get(int(c), -1) for c in sp.cal.can_id[:n_b2]], dtype=np.int16)
    warm_n = min(2000, len(sp.train))
    c_tmp = IpsCachesC11(allow_sets=8, block_prefix_sets=4, block_full_sets=4, c1_quar_sets=4)
    ar4_i16.reset_histories()
    for i in range(warm_n):
        sl = id_to_slot.get(int(sp.train.can_id[-warm_n + i]), -1)
        if sl >= 0:
            ar4_i16.t2_commit_and_precompute(
                c_tmp, sl, i + 1, int(sp.train.ts_ns[-warm_n + i]), sp.train.payload[-warm_n + i].tobytes()
            )
    v_l2 = ar4_i16.bench_phase_b1_ns(c_tmp, slots_b2, sp.cal.payload[:n_b2, :5])
    lat_vecs["l2_b1_ar4_i16"] = v_l2
    lat_summaries["l2_b1_ar4_i16"] = _summarize_ns(v_l2)

    l3_lat_vecs: Dict[str, Dict[str, np.ndarray]] = {}
    l3_lat_sums: Dict[str, Dict[str, Dict[str, Any]]] = {}
    for vname, art in [("L3_ATTN", art_attn), ("L3_ATTN_FIFO16", art_fifo), ("L3_LINEAR", art_lin)]:
        lv, ls = _bench_l3_engine(art, sp, id_to_slot)
        l3_lat_vecs[vname] = lv
        l3_lat_sums[vname] = ls
        lat_summaries[f"{vname}_phase_a"] = ls["phase_a"]
        lat_summaries[f"{vname}_phase_b1"] = ls["phase_b1"]
        lat_summaries[f"{vname}_phase_c"] = ls["phase_c"]

    fit_s = round(time.monotonic() - t0, 2)
    print(
        f"[{veh_name}] Fit complete in {fit_s:.1f}s | "
        f"cal_IDs: ATTN={art_attn.engine.num_calibrated}, FIFO16={art_fifo.engine.num_calibrated}, "
        f"LINEAR={art_lin.engine.num_calibrated} | "
        f"L3_ATTN PhaseA P99={l3_lat_sums['L3_ATTN']['phase_a']['p99_ns']}ns "
        f"Max={l3_lat_sums['L3_ATTN']['phase_a']['max_ns']}ns | "
        f"C_RAM={art_attn.engine.memory_bytes / 1024.0:.1f}KB",
        flush=True,
    )

    return {
        "art_l1": art_l1,
        "s2_temp": s2_temp,
        "ar4_i16": ar4_i16,
        "l3_arts": {
            "L3_ATTN": art_attn,
            "L3_ATTN_FIFO16": art_fifo,
            "L3_LINEAR": art_lin,
        },
        "lat_vecs": lat_vecs,
        "lat_summaries": lat_summaries,
        "l3_lat_vecs": l3_lat_vecs,
        "l3_lat_sums": l3_lat_sums,
        "fit_elapsed_s": fit_s,
    }


def _run_one_policy(
    pname: str,
    sp: ChronoSplit,
    fam: Dict[str, Any],
    ecu_map: Optional[Dict[int, int]] = None,
    diff_meta: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """Run one policy (`Marco2_AR4_i16_k2`, `L3_ATTN`, `L3_ATTN_FIFO16`, or `L3_LINEAR`)."""
    t0 = time.monotonic()
    caches = IpsCachesC11(
        allow_sets=128, block_prefix_sets=64, block_full_sets=64, c1_quar_sets=64, stage2_q_max=64
    )
    lv = fam["lat_vecs"]
    m2_cfg = Marco2Config(
        k_confirm_block=2,
        id_traj_guard_ttl_ns=30_000_000,
        enable_id_traj_guard=True,
    )

    if pname == "Marco2_AR4_i16_k2":
        pol: Any = Marco2IntegratedPolicy(
            fam["art_l1"],
            stage2=fam["s2_temp"],
            l2_eng=fam["ar4_i16"],
            caches=caches,
            cfg=m2_cfg,
            enable_shadow_allow_admission=True,
            exec_d4_sampler=EmpiricalLatencySampler(lv["l0"]),
            exec_l1_sampler=EmpiricalLatencySampler(lv["l1"]),
            exec_l2_sampler=EmpiricalLatencySampler(lv["l2_b1_ar4_i16"]),
            exec_cache_sampler=EmpiricalLatencySampler(lv["cache"]),
            exec_d7_sampler=EmpiricalLatencySampler(lv["cache_d7_block_full"]),
        )
        l3_c_bytes = 0
        l3_w_bytes = 0
        s2_c_bytes = int(fam["s2_temp"].memory_bytes)
        num_l3_cal = 0
    else:
        art_l3: FittedLevel3Artifacts = fam["l3_arts"][pname]
        l3_lv = fam["l3_lat_vecs"][pname]
        s2_xid = build_stage2_cross_id_hybrid(fam["s2_temp"], art_l3.engine)
        pol = Level3CrossIdPolicy(
            fam["art_l1"],
            stage2_xid=s2_xid,
            l2_eng=fam["ar4_i16"],
            l3_eng=art_l3.engine,
            caches=caches,
            m2_cfg=m2_cfg,
            m3_cfg=Marco3Config(
                k_confirm_l3=2,
                min_valid_partners=2,
                enable_l3_guard=True,
                enable_blame_isolation=True,
            ),
            enable_shadow_allow_admission=True,
            exec_d4_sampler=EmpiricalLatencySampler(lv["l0"]),
            exec_l1_sampler=EmpiricalLatencySampler(lv["l1"]),
            exec_l2_sampler=EmpiricalLatencySampler(lv["l2_b1_ar4_i16"]),
            exec_cache_sampler=EmpiricalLatencySampler(lv["cache"]),
            exec_d7_sampler=EmpiricalLatencySampler(lv["cache_d7_block_full"]),
            exec_l3_phase_a_sampler=EmpiricalLatencySampler(l3_lv["phase_a"]),
            exec_l3_phase_b1_sampler=EmpiricalLatencySampler(l3_lv["phase_b1"]),
        )
        l3_c_bytes = int(art_l3.engine.memory_bytes)
        l3_w_bytes = int(art_l3.engine.active_weights_bytes)
        s2_c_bytes = int(fam["s2_temp"].memory_bytes)
        num_l3_cal = int(art_l3.engine.num_calibrated)

    warm_tail = min(2000, len(sp.cal))
    pol.warmup_from_trace(
        sp.cal.can_id[-warm_tail:], sp.cal.ts_ns[-warm_tail:], sp.cal.payload[-warm_tail:]
    )

    obs = _attach_diff_ge3_observer(pol, diff_meta)

    sim_cfg = SimConfigV2(
        name=pname if ecu_map is None else f"{pname}_MultiECU8",
        hw_overhead_ns=10_000,
        ecu_map=ecu_map,
        separate_attacker_ecu=True,
    )
    m = run_can_simulation_v2(sp.test, pol, sim_cfg)
    d = m.to_dict()
    d["elapsed_s"] = round(time.monotonic() - t0, 2)
    d["num_l3_calibrated"] = num_l3_cal
    d["policy_telemetry"] = pol.get_policy_counters()

    # Episode detection rate (% of attack episodes with > 0% prevention)
    ep_rates = m.episode_prevention_rates
    if ep_rates:
        d["episodes_detected"] = int(sum(1 for v in ep_rates.values() if v > 0.0))
        d["episode_detection_rate"] = round(d["episodes_detected"] / float(len(ep_rates)), 6)
    else:
        d["episodes_detected"] = 0
        d["episode_detection_rate"] = None

    # Physical distinguishability conditional prevention `Prev%|diff>=3`
    if obs is not None and obs["total_ge3"] > 0:
        prev_ge3 = (obs["total_ge3"] - obs["delivered_ge3"]) / float(obs["total_ge3"])
        d["prev_rate_diff_ge3"] = round(max(0.0, min(1.0, prev_ge3)), 6)
        d["delivered_diff_ge3"] = int(obs["delivered_ge3"])
        d["total_diff_ge3"] = int(obs["total_ge3"])
        d["observer_delivered_total"] = int(obs["delivered_total"])
    else:
        d["prev_rate_diff_ge3"] = None

    l0_b = int(fam["art_l1"].qmodel_l0.memory_bytes)
    l1_b = int(fam["art_l1"].l1_engine.memory_bytes)
    c_b = int(caches.memory_bytes)
    l2_b = int(fam["ar4_i16"].memory_bytes)
    rt_c_b = l0_b + l1_b + c_b + l2_b + l3_c_bytes
    d["memory_breakdown_bytes"] = {
        "l0_bytes": l0_b,
        "l1_bytes": l1_b,
        "caches_c11_bytes": c_b,
        "l2_bytes": l2_b,
        "l3_c11_bytes": l3_c_bytes,
        "l3_active_weights_bytes": l3_w_bytes,
        "rt_path_c_bytes": rt_c_b,
        "stage2_async_c_bytes": s2_c_bytes,
        "total_c_models_bytes": rt_c_b + s2_c_bytes,
        "python_runtime_excluded": True,
    }
    return d


# ==============================================================================
# Non-Regression Controls Builder (Section 5.3)
# ==============================================================================


def build_non_regression_controls(
    oa_base: ChronoSplit, rc_base: ChronoSplit
) -> Tuple[Dict[str, ChronoSplit], List[Tuple[str, str, str, ChronoSplit, bool]]]:
    """Build Section 5.3 non-regression scenarios across OpelAstra, RenaultClio, Speedometer, Fuzzing."""
    # Short 80k test slice for Marco 2 synthetic controls (exact same recipe as run_step2d_marco2_eval.py)
    oa_80k = load_opel_astra_chrono("testing", train_frac=0.75, max_train_cal_frames=200_000, max_test_frames=80_000)

    def _wrap(name: str, base: ChronoSplit, tr: CanTrace) -> ChronoSplit:
        sp = ChronoSplit(name, base.train, base.cal, tr)
        sp.verify_no_leakage()
        return sp

    oa_step = _wrap(
        "OpelAstra_inrange_step", oa_80k,
        inject_in_range_step_attack(oa_80k.test, oa_80k.train, target_can_id=0x0C5, target_byte=1, n_bursts=5, burst_len=20),
    )
    oa_ramp = _wrap(
        "OpelAstra_inrange_ramp", oa_80k,
        inject_in_range_gradual_ramp_attack(oa_80k.test, oa_80k.train, target_can_id=0x0C5, target_byte=1, slope_per_frame=6, n_bursts=5, burst_len=30),
    )
    oa_inrep = _wrap(
        "OpelAstra_incadence_rep", oa_80k,
        inject_in_cadence_stale_replay_attack(oa_80k.test, target_can_id=0x0C5, target_byte=1, n_bursts=5, burst_len=25, lookback_frames=300),
    )
    oa_suf_rec = _wrap(
        "OpelAstra_suffix_rec75", oa_80k,
        inject_suffix_only_attack(oa_80k.test, n_bursts=5, burst_len=20, preserve_live_prefix=False),
    )
    oa_suf_live = _wrap(
        "OpelAstra_suffix_live", oa_80k,
        inject_suffix_only_attack(oa_80k.test, n_bursts=5, burst_len=20, preserve_live_prefix=True),
    )
    oa_replay = load_opel_astra_chrono("replay", train_frac=0.75, max_train_cal_frames=200_000, max_test_frames=220_000)
    oa_dos = load_opel_astra_chrono("dosattack", train_frac=0.75, max_train_cal_frames=200_000, max_test_frames=180_000)

    # RenaultClio DLC=8 real-attack controls (Section 5.3)
    rc_dos = load_renault_clio_chrono("dosattack", train_frac=0.75, max_train_cal_frames=120_000, max_test_frames=None)
    rc_fuzz = load_renault_clio_chrono("fuzzing_payload", train_frac=0.75, max_train_cal_frames=120_000, max_test_frames=None)

    # Zero-regression fallback datasets (`num_l3_calibrated == 0`)
    speedo = load_speedometer_chrono(train_frac=0.75)
    fuzz = load_car_hacking_chrono("Fuzzing", n_train_normal=90_000, n_cal_normal=30_000, n_test_frames=100_000)

    extra_bases = {"Speedometer": speedo, "CarHacking_Fuzzing": fuzz}
    # (scenario_name, vehicle_family, category, split, run_all_4_policies)
    controls: List[Tuple[str, str, str, ChronoSplit, bool]] = [
        ("OpelAstra_replay", "OpelAstra", "ctrl_real_attack", oa_replay, False),
        ("OpelAstra_dosattack", "OpelAstra", "ctrl_real_attack", oa_dos, False),
        ("OpelAstra_inrange_step", "OpelAstra", "ctrl_marco2_stealthy", oa_step, False),
        ("OpelAstra_inrange_ramp", "OpelAstra", "ctrl_marco2_stealthy", oa_ramp, False),
        ("OpelAstra_incadence_rep", "OpelAstra", "ctrl_marco2_stealthy", oa_inrep, False),
        ("OpelAstra_suffix_rec75", "OpelAstra", "ctrl_marco1_suffix", oa_suf_rec, False),
        ("OpelAstra_suffix_live", "OpelAstra", "ctrl_marco1_suffix", oa_suf_live, False),
        ("RenaultClio_dosattack", "RenaultClio", "ctrl_real_attack", rc_dos, True),
        ("RenaultClio_fuzzing_payload", "RenaultClio", "ctrl_real_attack", rc_fuzz, True),
        ("Speedometer", "Speedometer", "ctrl_zero_regression_fallback", speedo, True),
        ("CarHacking_Fuzzing", "CarHacking_Fuzzing", "ctrl_zero_regression_fallback", fuzz, True),
    ]
    return extra_bases, controls


# ==============================================================================
# Main Runner
# ==============================================================================


def main() -> None:
    t_all = time.monotonic()
    print("=== PHASE 3 (STEP 3d): FULL MARCO 3 PAIRED GATE EVALUATION ===\n", flush=True)

    # 1. Load exact Passo 3a scenarios + non-regression controls
    base_splits, step3a_scenarios = build_step3a_scenarios()
    extra_bases, ctrl_scenarios = build_non_regression_controls(
        base_splits["OpelAstra"], base_splits["RenaultClio"]
    )
    all_bases = {**base_splits, **extra_bases}

    # 2. Fit & benchmark each vehicle family strictly on Bloco 1 -> Bloco 2
    fitted: Dict[str, Dict[str, Any]] = {}
    family_reports: Dict[str, Any] = {}
    for veh, sp in all_bases.items():
        fam = _fit_vehicle_family(veh, sp)
        fitted[veh] = fam
        family_reports[veh] = {
            "train_frames": int(len(sp.train)),
            "cal_frames": int(len(sp.cal)),
            "fit_elapsed_s": fam["fit_elapsed_s"],
            "measured_c_latency_ns": fam["lat_summaries"],
            "l3_calibrated_counts": {
                k: int(v.engine.num_calibrated) for k, v in fam["l3_arts"].items()
            },
            "l3_selection_reports": {
                k: v.selection_report for k, v in fam["l3_arts"].items()
            },
            "l3_memory_bytes": {
                k: {
                    "c11_total_bytes": int(v.engine.memory_bytes),
                    "active_weights_bytes": int(v.engine.active_weights_bytes),
                }
                for k, v in fam["l3_arts"].items()
            },
        }

    # 3. Evaluate all 18 Passo 3a scenarios across all 4 paired policies
    all_policies = ["Marco2_AR4_i16_k2", "L3_ATTN", "L3_ATTN_FIFO16", "L3_LINEAR"]
    hdr = (
        f"\n{'Scenario':38s} | {'Policy':17s} | {'Prev%':>6s} | {'P|d>=3':>6s} | "
        f"{'EpDet':>5s} | {'Disr1st':>7s} | {'BenBO':>5s} | {'AMiss':>5s} | {'D4Mis':>5s}"
    )
    print(hdr)
    print("-" * len(hdr), flush=True)

    cross_id_results: Dict[str, Any] = {}
    # Pooled episode differences across the 13 validated Marco 2-escape scenarios per vehicle
    pooled_ep_diffs: Dict[str, Dict[str, List[float]]] = {
        "OpelAstra": {p: [] for p in all_policies[1:]},
        "RenaultClio": {p: [] for p in all_policies[1:]},
    }
    pooled_ep_diffs_by_sc: Dict[str, Dict[str, List[List[float]]]] = {
        "OpelAstra": {p: [] for p in all_policies[1:]},
        "RenaultClio": {p: [] for p in all_policies[1:]},
    }
    pooled_sc_means: Dict[str, Dict[str, List[float]]] = {
        "OpelAstra": {p: [] for p in all_policies},
        "RenaultClio": {p: [] for p in all_policies},
    }
    max_phase_a_miss = 0
    max_d4_miss = 0
    max_d7_miss = 0

    for sc_name, veh, target_desc, inj_kind, sp in step3a_scenarios:
        fam = fitted[veh]
        diff_meta = compute_attack_diff_metadata(base_splits[veh].test, sp.test, target_desc)
        diff_meta_public = (
            {k: v for k, v in diff_meta.items() if k != "_frames"}
            if diff_meta is not None
            else None
        )

        runs: Dict[str, Any] = {}
        for pname in all_policies:
            r = _run_one_policy(pname, sp, fam, ecu_map=None, diff_meta=diff_meta)
            runs[pname] = r
            max_phase_a_miss = max(max_phase_a_miss, int(r["deadline_misses_phase_a"]))
            max_d4_miss = max(max_d4_miss, int(r["deadline_misses_d4"]))
            max_d7_miss = max(max_d7_miss, int(r["deadline_misses_d7"]))

            p_s = f"{100.0 * r['overall_attack_prevention_rate']:5.1f}%" if r["total_attack_frames"] > 0 else "  N/A "
            pg3_s = f"{100.0 * r['prev_rate_diff_ge3']:5.1f}%" if r["prev_rate_diff_ge3"] is not None else "  N/A "
            epd_s = f"{r['episodes_detected']:2d}/{r['attack_episodes']:<2d}" if r["attack_episodes"] > 0 else " N/A "
            print(
                f"{sc_name:38s} | {pname:17s} | {p_s:>6s} | {pg3_s:>6s} | "
                f"{epd_s:>5s} | {100.0 * r['first_attempt_benign_disruption_rate']:6.3f}% | "
                f"{r['benign_ecu_bus_off_events']:5d} | {r['deadline_misses_phase_a']:5d} | "
                f"{r['deadline_misses_d4']:5d}",
                flush=True,
            )

        # Classify primary escape set strictly by Marco 2 floor (< 25% overall prevention, Section 5.1)
        m2_r = runs["Marco2_AR4_i16_k2"]
        is_atk = int(m2_r["total_attack_frames"]) > 0
        is_primary_escape = bool(is_atk and m2_r["overall_attack_prevention_rate"] < 0.25)

        # Paired diffs vs Marco2_AR4_i16_k2 + 95% episode-level paired bootstrap CIs
        paired_vs_m2: Dict[str, Any] = {}
        base_eps = m2_r["episode_prevention_rates"]
        ep_keys = sorted(base_eps.keys())
        for pname in all_policies[1:]:
            vr = runs[pname]
            var_eps = vr["episode_prevention_rates"]
            ep_diffs = [float(var_eps.get(k, 0.0)) - float(base_eps[k]) for k in ep_keys]
            if is_primary_escape:
                pooled_ep_diffs[veh][pname].extend(ep_diffs)
                pooled_ep_diffs_by_sc[veh][pname].append(list(ep_diffs))
                pooled_sc_means[veh][pname].append(float(vr["overall_attack_prevention_rate"]))
            paired_vs_m2[pname] = {
                "delta_overall_prev_pp": round(
                    100.0 * (vr["overall_attack_prevention_rate"] - m2_r["overall_attack_prevention_rate"]), 3
                ) if is_atk else None,
                "delta_prev_diff_ge3_pp": round(
                    100.0 * (vr["prev_rate_diff_ge3"] - m2_r["prev_rate_diff_ge3"]), 3
                ) if (vr["prev_rate_diff_ge3"] is not None and m2_r["prev_rate_diff_ge3"] is not None) else None,
                "delta_disr1st_pp": round(
                    100.0 * (vr["first_attempt_benign_disruption_rate"] - m2_r["first_attempt_benign_disruption_rate"]), 4
                ),
                "delta_permloss_pp": round(
                    100.0 * (vr["permanent_benign_loss_rate"] - m2_r["permanent_benign_loss_rate"]), 4
                ),
                "delta_benign_bo": int(vr["benign_ecu_bus_off_events"] - m2_r["benign_ecu_bus_off_events"]),
                "episode_bootstrap_ci95_pp": paired_bootstrap_ci_pp(ep_diffs) if ep_keys else None,
            }
        if is_primary_escape:
            pooled_sc_means[veh]["Marco2_AR4_i16_k2"].append(float(m2_r["overall_attack_prevention_rate"]))

        # MultiECU8 sensitivity on benign-only traces
        multi_ecu8: Dict[str, Any] = {}
        if inj_kind == "benign":
            all_ids = np.unique(np.concatenate([sp.train.can_id, sp.cal.can_id, sp.test.can_id]))
            ecu_map_8 = build_synthetic_ecu_grouping(all_ids, n_ecus=8, seed=42)
            for pname in ("Marco2_AR4_i16_k2", "L3_ATTN"):
                mr = _run_one_policy(pname, sp, fam, ecu_map=ecu_map_8)
                multi_ecu8[pname] = mr
                max_phase_a_miss = max(max_phase_a_miss, int(mr["deadline_misses_phase_a"]))
                max_d4_miss = max(max_d4_miss, int(mr["deadline_misses_d4"]))
                max_d7_miss = max(max_d7_miss, int(mr["deadline_misses_d7"]))
                print(
                    f"  [MultiECU8] {sc_name:26s} | {pname:17s} | "
                    f"Disr1st={100.0 * mr['first_attempt_benign_disruption_rate']:6.3f}% | "
                    f"PermLoss={100.0 * mr['permanent_benign_loss_rate']:6.3f}% | "
                    f"BenBO={mr['benign_ecu_bus_off_events']:4d}",
                    flush=True,
                )

        cross_id_results[sc_name] = {
            "vehicle": veh,
            "target": target_desc,
            "injector": inj_kind,
            "is_primary_marco2_escape": is_primary_escape if is_atk else None,
            "physical_perturbation": diff_meta_public,
            "runs": runs,
            "paired_vs_marco2": paired_vs_m2,
            "multi_ecu8": multi_ecu8,
        }

    # 4. Evaluate Section 5.3 Non-Regression Controls
    print("\n=== NON-REGRESSION CONTROLS (SECTION 5.3) ===", flush=True)
    print(hdr)
    print("-" * len(hdr), flush=True)
    control_results: Dict[str, Any] = {}
    for sc_name, veh, cat, sp, run_all4 in ctrl_scenarios:
        fam = fitted[veh]
        pol_list = all_policies if run_all4 else ["Marco2_AR4_i16_k2", "L3_ATTN"]
        runs = {}
        for pname in pol_list:
            r = _run_one_policy(pname, sp, fam, ecu_map=None)
            runs[pname] = r
            max_phase_a_miss = max(max_phase_a_miss, int(r["deadline_misses_phase_a"]))
            max_d4_miss = max(max_d4_miss, int(r["deadline_misses_d4"]))
            max_d7_miss = max(max_d7_miss, int(r["deadline_misses_d7"]))
            p_s = f"{100.0 * r['overall_attack_prevention_rate']:5.1f}%" if r["total_attack_frames"] > 0 else "  N/A "
            epd_s = f"{r['episodes_detected']:2d}/{r['attack_episodes']:<2d}" if r["attack_episodes"] > 0 else " N/A "
            print(
                f"{sc_name:38s} | {pname:17s} | {p_s:>6s} | {'  N/A ':>6s} | "
                f"{epd_s:>5s} | {100.0 * r['first_attempt_benign_disruption_rate']:6.3f}% | "
                f"{r['benign_ecu_bus_off_events']:5d} | {r['deadline_misses_phase_a']:5d} | "
                f"{r['deadline_misses_d4']:5d}",
                flush=True,
            )

        multi_ecu8 = {}
        if cat == "ctrl_zero_regression_fallback":
            all_ids = np.unique(np.concatenate([sp.train.can_id, sp.cal.can_id, sp.test.can_id]))
            ecu_map_8 = build_synthetic_ecu_grouping(all_ids, n_ecus=8, seed=42)
            for pname in ("Marco2_AR4_i16_k2", "L3_ATTN"):
                mr = _run_one_policy(pname, sp, fam, ecu_map=ecu_map_8)
                multi_ecu8[pname] = mr

        m2_r = runs["Marco2_AR4_i16_k2"]
        l3_r = runs["L3_ATTN"]
        control_results[sc_name] = {
            "vehicle": veh,
            "category": cat,
            "runs": runs,
            "multi_ecu8": multi_ecu8,
            "delta_l3_attn_vs_marco2": {
                "delta_overall_prev_pp": round(
                    100.0 * (l3_r["overall_attack_prevention_rate"] - m2_r["overall_attack_prevention_rate"]), 3
                ) if m2_r["total_attack_frames"] > 0 else None,
                "delta_disr1st_pp": round(
                    100.0 * (l3_r["first_attempt_benign_disruption_rate"] - m2_r["first_attempt_benign_disruption_rate"]), 4
                ),
                "delta_benign_bo": int(l3_r["benign_ecu_bus_off_events"] - m2_r["benign_ecu_bus_off_events"]),
            },
        }

    # 5. Pooled Vehicle Summaries & Objective Section 7.2 Gate Verdict
    pooled_summary: Dict[str, Any] = {}
    for veh in ("OpelAstra", "RenaultClio"):
        veh_d: Dict[str, Any] = {
            "n_primary_escape_scenarios": len(pooled_sc_means[veh]["Marco2_AR4_i16_k2"]),
            "marco2_mean_prev_pct": round(100.0 * float(np.mean(pooled_sc_means[veh]["Marco2_AR4_i16_k2"])), 2),
            "variants": {},
        }
        for pname in all_policies[1:]:
            veh_d["variants"][pname] = {
                "mean_scenario_prev_pct": round(100.0 * float(np.mean(pooled_sc_means[veh][pname])), 2),
                "pooled_episode_delta_prev_ci95_pp": paired_bootstrap_ci_pp(pooled_ep_diffs[veh][pname]),
                "hierarchical_scenario_delta_prev_ci95_pp": hierarchical_bootstrap_ci_pp(
                    pooled_ep_diffs_by_sc[veh][pname]
                ),
            }
        pooled_summary[veh] = veh_d

    # Check ALL Section 7.2 Gate criteria programmatically (including M1/M2 non-regression controls!)
    gate_by_variant: Dict[str, Any] = {}
    for pname in all_policies[1:]:
        oa_p99 = family_reports["OpelAstra"]["measured_c_latency_ns"][f"{pname}_phase_a"]["p99_ns"]
        rc_p99 = family_reports["RenaultClio"]["measured_c_latency_ns"][f"{pname}_phase_a"]["p99_ns"]
        oa_ram = family_reports["OpelAstra"]["l3_memory_bytes"][pname]["c11_total_bytes"]
        rc_ram = family_reports["RenaultClio"]["l3_memory_bytes"][pname]["c11_total_bytes"]
        oa_disr_d = cross_id_results["OpelAstra_benign_only"]["paired_vs_marco2"][pname]["delta_disr1st_pp"]
        rc_disr_d = cross_id_results["RenaultClio_benign_only"]["paired_vs_marco2"][pname]["delta_disr1st_pp"]
        oa_ci = pooled_summary["OpelAstra"]["variants"][pname]["pooled_episode_delta_prev_ci95_pp"]
        rc_ci = pooled_summary["RenaultClio"]["variants"][pname]["pooled_episode_delta_prev_ci95_pp"]
        oa_hci = pooled_summary["OpelAstra"]["variants"][pname]["hierarchical_scenario_delta_prev_ci95_pp"]
        rc_hci = pooled_summary["RenaultClio"]["variants"][pname]["hierarchical_scenario_delta_prev_ci95_pp"]
        oa_dprev = oa_ci["mean_pp"]
        rc_dprev = rc_ci["mean_pp"]
        sp_cal = family_reports["Speedometer"]["l3_calibrated_counts"][pname]
        fz_cal = family_reports["CarHacking_Fuzzing"]["l3_calibrated_counts"][pname]

        # Programmatic check of M1/M2 attack-preservation non-regression controls (Section 7.2)
        ctrl_checked = 0
        ctrl_worst_delta_pp = 0.0
        for _cname, cdict in control_results.items():
            if pname not in cdict["runs"] or "Marco2_AR4_i16_k2" not in cdict["runs"]:
                continue
            r_m2 = cdict["runs"]["Marco2_AR4_i16_k2"]
            r_v = cdict["runs"][pname]
            if int(r_m2["total_attack_frames"]) > 0:
                ctrl_checked += 1
                dp = 100.0 * (r_v["overall_attack_prevention_rate"] - r_m2["overall_attack_prevention_rate"])
                if dp < ctrl_worst_delta_pp:
                    ctrl_worst_delta_pp = dp
        controls_preserved_ok = bool(ctrl_checked > 0 and ctrl_worst_delta_pp >= -0.5)

        rt_ok = (max_phase_a_miss == 0 and max_d4_miss == 0 and max_d7_miss == 0
                 and oa_p99 < 60_000 and rc_p99 < 60_000
                 and oa_ram < 250_000 and rc_ram < 250_000)
        avail_ok = (oa_disr_d <= 0.15 and rc_disr_d <= 0.15 and sp_cal == 0 and fz_cal == 0)
        gain_50_point = (oa_dprev >= 50.0 and rc_dprev >= 50.0)
        ci95_pos_both = (oa_ci["ci95_low_pp"] > 0.0 and rc_ci["ci95_low_pp"] > 0.0)
        ci95_ge_50_both = (oa_ci["ci95_low_pp"] >= 50.0 and rc_ci["ci95_low_pp"] >= 50.0)
        gate_by_variant[pname] = {
            "rt_c_ok": bool(rt_ok),
            "phase_a_p99_ns_max_veh": int(max(oa_p99, rc_p99)),
            "l3_ram_bytes_max_veh": int(max(oa_ram, rc_ram)),
            "availability_non_regression_ok": bool(avail_ok),
            "non_regression_controls_checked": int(ctrl_checked),
            "non_regression_controls_worst_delta_prev_pp": round(float(ctrl_worst_delta_pp), 4),
            "non_regression_controls_ok": bool(controls_preserved_ok),
            "delta_disr1st_opel_pp": oa_disr_d,
            "delta_disr1st_clio_pp": rc_disr_d,
            "speedometer_l3_cal": sp_cal,
            "fuzzing_l3_cal": fz_cal,
            "pooled_delta_prev_opel_pp": oa_dprev,
            "pooled_delta_prev_clio_pp": rc_dprev,
            "pooled_ci95_low_opel_pp": oa_ci["ci95_low_pp"],
            "pooled_ci95_low_clio_pp": rc_ci["ci95_low_pp"],
            "hierarchical_ci95_opel_pp": [oa_hci["ci95_low_pp"], oa_hci["ci95_high_pp"]],
            "hierarchical_ci95_clio_pp": [rc_hci["ci95_low_pp"], rc_hci["ci95_high_pp"]],
            "gain_ge_50pp_both_vehicles_point_estimate": bool(gain_50_point),
            "gain_gt_0pp_both_vehicles_ci95": bool(ci95_pos_both),
            "gain_ge_50pp_both_vehicles_ci95_lower": bool(ci95_ge_50_both),
            "passes_strict_gate": bool(rt_ok and avail_ok and controls_preserved_ok and gain_50_point),
        }

    total_runs = (
        sum(len(v["runs"]) + len(v.get("multi_ecu8", {})) for v in cross_id_results.values())
        + sum(len(v["runs"]) + len(v.get("multi_ecu8", {})) for v in control_results.values())
    )
    out = {
        "generated_at_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(),
        "total_elapsed_s": round(time.monotonic() - t_all, 2),
        "total_simulation_runs": int(total_runs),
        "protocol_spec": "docs/marco3_spec.md",
        "realtime_deadlines": {
            "max_deadline_misses_phase_a": max_phase_a_miss,
            "max_deadline_misses_d4": max_d4_miss,
            "max_deadline_misses_d7": max_d7_miss,
        },
        "vehicle_families": family_reports,
        "cross_id_scenarios": cross_id_results,
        "non_regression_controls": control_results,
        "pooled_primary_escape_summary": pooled_summary,
        "gate_verdict_by_variant": gate_by_variant,
    }

    out_path = os.path.join(V2_DIR, "results", "step3d_marco3_eval.json")
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(out, f, indent=2)

    print("\n=== POOLED PRIMARY ESCAPE SUMMARY (13 VALIDATED PASSO 3a SCENARIOS) ===")
    for veh in ("OpelAstra", "RenaultClio"):
        ps = pooled_summary[veh]
        print(f"  {veh} ({ps['n_primary_escape_scenarios']} scenarios | Marco2 floor={ps['marco2_mean_prev_pct']:.1f}%):")
        for pname, vd in ps["variants"].items():
            ci = vd["pooled_episode_delta_prev_ci95_pp"]
            hci = vd["hierarchical_scenario_delta_prev_ci95_pp"]
            print(
                f"    {pname:17s}: mean_prev={vd['mean_scenario_prev_pct']:5.1f}% | "
                f"DeltaPrev_ep={ci['mean_pp']:+6.2f} p.p. "
                f"(ep-CI95 [{ci['ci95_low_pp']:+6.2f}, {ci['ci95_high_pp']:+6.2f}], n={ci['n_episodes']} eps | "
                f"hier-CI95 [{hci['ci95_low_pp']:+6.2f}, {hci['ci95_high_pp']:+6.2f}], S={hci['n_scenarios']} sc)"
            )

    print("\n=== GATE VERDICT BY VARIANT (SECTION 7.2) ===")
    for pname, gv in gate_by_variant.items():
        print(
            f"  {pname:17s}: RT={gv['rt_c_ok']} | Avail={gv['availability_non_regression_ok']} "
            f"(OA {gv['delta_disr1st_opel_pp']:+.4f}pp, RC {gv['delta_disr1st_clio_pp']:+.4f}pp) | "
            f"Ctrls={gv['non_regression_controls_ok']} ({gv['non_regression_controls_checked']}, worst {gv['non_regression_controls_worst_delta_prev_pp']:+.2f}pp) | "
            f"Pt>=50pp={gv['gain_ge_50pp_both_vehicles_point_estimate']} "
            f"(OA {gv['pooled_delta_prev_opel_pp']:+.1f}pp, RC {gv['pooled_delta_prev_clio_pp']:+.1f}pp) | "
            f"STRICT_GATE={gv['passes_strict_gate']}"
        )

    print(f"\nSaved Phase 3 Marco 3 evaluation JSON ({total_runs} runs) to: {out_path} ({out['total_elapsed_s']:.1f}s)")


if __name__ == "__main__":
    main()
