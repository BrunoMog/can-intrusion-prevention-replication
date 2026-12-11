#!/usr/bin/env python3
"""Step 1d Full Marco 1 Gate Evaluation across 7 Chronological Scenarios.

Evaluates the complete Marco 1 architecture:
  Level 0 (`QuantIsolationForest 5F`) + Level 1 (ID bitmap + R_dt + R_L1 with capped g_eff)
  + 3 C11 Cache 2 Tables + Quarantine (`PENDING_SUFFIX_AUDIT`) + Bounded Stage-2 Queue
  + Chronological Bonferroni Calibration (static, NO ACI)

Scenarios (strictly chronological, zero temporal leakage):
  1. Speedometer (real physical spoofing)
  2. Car-Hacking Fuzzing (chronological)
  3. OpelAstra Replay (10x accelerated valid-payload replay — Nível 0 was 0.0%!)
  4. OpelAstra DoS (40k frames ID 0x000 — Nível 0 was 0.0%!)
  5. OpelAstra Fuzzing Payload (0x0C9 FFFFFFFFFFFFFFFF)
  6. OpelAstra Suffix-Only Tampering (D5..D7 tampering preserving benign prefix)
  7. OpelAstra Pure Benign Testing (zero attacks — clean end-to-end FPR_e2e & Bus-Off audit!)

Usage:
    /home/bruno/venvs/cin0114_venv/bin/python v2/run_step1d_marco1_eval.py
"""

from __future__ import annotations

import json
import os
import sys
from typing import Any, Dict, List, Tuple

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
from ips_caches import IpsCachesC11, ThreeCacheConfig
from level1_temporal import (
    L1_MODE_OPEN_PNP,
    L1_MODE_PROVISIONED,
    Marco1IntegratedPolicy,
    fit_and_calibrate_level0_level1,
)
from quant_iforest import QuantIsolationForest
from sim_can_v2 import SimConfigV2, run_can_simulation_v2


class CalibratedStage2Hybrid:
    """Chronological Stage 2 (Per-ID QuantIsolationForest 8B + calibrated byte-domain envelope)."""

    def __init__(self, split: ChronoSplit) -> None:
        X_tr_8 = (split.train.payload / 255.0).astype(np.float32)
        self.global_clf = IsolationForest(
            n_estimators=100,
            max_samples=min(512, len(X_tr_8)),
            contamination="auto",
            random_state=42,
            n_jobs=-1,
        ).fit(X_tr_8)
        self.global_q = QuantIsolationForest(self.global_clf, input_dtype="float32")
        self.known_ids = set(int(x) for x in np.unique(split.train.can_id))

        self.per_id_q: Dict[int, QuantIsolationForest] = {}
        self.per_id_thr_q8: Dict[int, int] = {}
        self.per_id_min_b: Dict[int, np.ndarray] = {}
        self.per_id_max_b: Dict[int, np.ndarray] = {}

        for cid in sorted(self.known_ids):
            mask_tr = split.train.can_id == cid
            mask_cal = split.cal.can_id == cid
            n_tr_id = int(np.sum(mask_tr))
            if n_tr_id < 200:
                continue

            if int(np.sum(mask_cal)) > 0:
                pay_norm = np.vstack([split.train.payload[mask_tr], split.cal.payload[mask_cal]])
            else:
                pay_norm = split.train.payload[mask_tr]
            lo = np.min(pay_norm, axis=0).astype(np.int32)
            hi = np.max(pay_norm, axis=0).astype(np.int32)
            span = hi - lo
            # Strict 0-margin ONLY for bytes constant across >= 1000 normal frames; otherwise safe margin
            if len(pay_norm) >= 1000:
                margin = np.where(span == 0, 0, np.maximum(12, span // 3))
            else:
                margin = np.where(span == 0, 4, np.maximum(12, span // 3))
            self.per_id_min_b[cid] = np.maximum(0, lo - margin)
            self.per_id_max_b[cid] = np.minimum(255, hi + margin)

            X_id_tr = (split.train.payload[mask_tr] / 255.0).astype(np.float32)
            clf_id = IsolationForest(
                n_estimators=60,
                max_samples=min(256, len(X_id_tr)),
                contamination="auto",
                random_state=42,
                n_jobs=-1,
            ).fit(X_id_tr)
            qm = QuantIsolationForest(clf_id, input_dtype="float32")
            self.per_id_q[cid] = qm

            if int(np.sum(mask_cal)) >= 50:
                d_cal, _ = qm.eval_batch(split.cal.payload[mask_cal])
                self.per_id_thr_q8[cid] = int(np.floor(np.quantile(d_cal, 0.001)))
            else:
                self.per_id_thr_q8[cid] = int(qm.thresh_depth_sum_q8)

        d_cal_g, _ = self.global_q.eval_batch(split.cal.payload)
        self.global_thr_q8 = int(np.floor(np.quantile(d_cal_g, 0.001)))
        self._buf8 = np.empty(8, dtype=np.uint8)
        self._ptr8 = self._buf8.ctypes.data_as(__import__("ctypes").POINTER(__import__("ctypes").c_uint8))

    @property
    def memory_bytes(self) -> int:
        """Exact C model footprint of Stage-2 static hybrid (global + per-ID QuantIsolationForests)."""
        tot = int(self.global_q.memory_bytes)
        for qm in self.per_id_q.values():
            tot += int(qm.memory_bytes)
        return tot

    def eval_one(self, can_id: int, payload_8: bytes) -> Tuple[int, float]:
        b = self._buf8
        b[0], b[1], b[2], b[3], b[4], b[5], b[6], b[7] = (
            payload_8[0], payload_8[1], payload_8[2], payload_8[3],
            payload_8[4], payload_8[5], payload_8[6], payload_8[7],
        )

        if can_id not in self.known_ids:
            return 1, -0.50

        lo = self.per_id_min_b.get(can_id)
        if lo is not None:
            hi = self.per_id_max_b[can_id]
            for k in range(8):
                v = payload_8[k]
                if v < lo[k] or v > hi[k]:
                    return 1, -0.50

        qm = self.per_id_q.get(can_id)
        if qm is not None:
            d_q8 = int(qm._lib.quant_iforest_depth_sum_q8_one(qm._handle, self._ptr8))
            thr_q8 = self.per_id_thr_q8[can_id]
        else:
            qm = self.global_q
            d_q8 = int(qm._lib.quant_iforest_depth_sum_q8_one(qm._handle, self._ptr8))
            thr_q8 = self.global_thr_q8

        norm_margin = (d_q8 - thr_q8) / float(max(1, thr_q8))
        return (1 if d_q8 < thr_q8 else 0), float(norm_margin)


class EmpiricalLatencySampler:
    """Deterministic cyclic sampler over real C CLOCK_MONOTONIC_RAW latencies."""

    def __init__(self, lat_ns: np.ndarray) -> None:
        self._arr = np.ascontiguousarray(lat_ns, dtype=np.int64).tolist()
        self._n = len(self._arr)
        self._idx = 0

    def __call__(self) -> int:
        v = self._arr[self._idx]
        self._idx += 1
        if self._idx >= self._n:
            self._idx = 0
        return v


def _summarize_ns(lat_ns: np.ndarray) -> Dict[str, float]:
    return {
        "n_samples": int(len(lat_ns)),
        "p50_ns": float(np.percentile(lat_ns, 50)),
        "p95_ns": float(np.percentile(lat_ns, 95)),
        "p99_ns": float(np.percentile(lat_ns, 99)),
        "p999_ns": float(np.percentile(lat_ns, 99.9)),
        "max_ns": float(np.max(lat_ns)),
    }


def _measure_rt_c_latency_profiles(
    qmodel: QuantIsolationForest,
    l1_eng: Any,
    cal_ids: np.ndarray,
    cal_ts: np.ndarray,
    cal_payload: np.ndarray,
) -> Tuple[Dict[str, np.ndarray], Dict[str, Dict[str, float]]]:
    """Measure real C CLOCK_MONOTONIC_RAW latency profiles for L0, L1, and C11 Caches (D4 + D7 BLOCK_FULL)."""
    n_bench = min(10_000, len(cal_payload))
    l0_ns, _ = qmodel.bench_ns(cal_payload[:n_bench, :5], warmup=2000)

    tmp_c = IpsCachesC11(allow_sets=128, block_prefix_sets=64, block_full_sets=64, c1_quar_sets=64, stage2_q_max=64)
    for i in range(min(500, n_bench)):
        cid = int(cal_ids[i])
        p8 = cal_payload[i].tobytes()
        sl = l1_eng.id_to_slot.get(cid, -1)
        if sl >= 0:
            tmp_c.t2_commit_temporal(sl, i + 1, int(cal_ts[i]), p8)
        tmp_c.t2_insert_allow(cid, p8, 10**18, i + 1, 65000, 0)
        if i % 4 == 0:
            tmp_c.t2_insert_block_prefix(cid, p8[:5], 10**18, i + 1, 65000, 0)
            tmp_c.t2_insert_block_full(cid, p8, 10**18, i + 1, 65000, 0)

    l1_ns = l1_eng.bench_ns(tmp_c, cal_ids[:n_bench], cal_ts[:n_bench], cal_payload[:n_bench, :5])
    c_allow_ns = tmp_c.bench_lookups_ns(cal_ids[:n_bench], cal_payload[:n_bench], table_kind=0)
    c_bp_ns = tmp_c.bench_lookups_ns(cal_ids[:n_bench], cal_payload[:n_bench], table_kind=1)
    c_bf_ns = tmp_c.bench_lookups_ns(cal_ids[:n_bench], cal_payload[:n_bench], table_kind=2)
    cache_b1_ns = c_allow_ns + c_bp_ns

    vecs = {
        "l0": l0_ns,
        "l1": l1_ns,
        "cache": cache_b1_ns,
        "cache_d7_block_full": c_bf_ns,
    }
    summaries = {k: _summarize_ns(v) for k, v in vecs.items()}
    return vecs, summaries


def main() -> None:
    print("=== STEP 1d: FULL MARCO 1 GATE EVALUATION (L0 + L1 + 3 CACHES + REAL C LATENCY + COUNTERFACTUAL) ===\n")

    # Shared OpelAstra training/cal base to avoid redundant retraining across OpelAstra test logs
    oa_testing = load_opel_astra_chrono("testing", train_frac=0.75, max_train_cal_frames=120_000, max_test_frames=80_000)
    oa_replay = load_opel_astra_chrono("replay", train_frac=0.75, max_train_cal_frames=120_000, max_test_frames=220_000)
    oa_dos = load_opel_astra_chrono("dosattack", train_frac=0.75, max_train_cal_frames=120_000, max_test_frames=180_000)
    oa_fpay = load_opel_astra_chrono("fuzzing_payload", train_frac=0.75, max_train_cal_frames=120_000, max_test_frames=180_000)
    oa_suffix_rec = ChronoSplit(
        dataset_name="OpelAstra_suffix_recurring_75b",
        train=oa_testing.train,
        cal=oa_testing.cal,
        test=inject_suffix_only_attack(oa_testing.test, n_bursts=5, burst_len=20, preserve_live_prefix=False),
    )
    oa_suffix_live = ChronoSplit(
        dataset_name="OpelAstra_suffix_live_prefix",
        train=oa_testing.train,
        cal=oa_testing.cal,
        test=inject_suffix_only_attack(oa_testing.test, n_bursts=5, burst_len=20, preserve_live_prefix=True),
    )
    oa_suffix_rec.verify_no_leakage()
    oa_suffix_live.verify_no_leakage()

    scenarios: List[Tuple[str, ChronoSplit, str]] = [
        ("Speedometer", load_speedometer_chrono(train_frac=0.75), "speedo"),
        ("Fuzzing", load_car_hacking_chrono("Fuzzing", n_train_normal=90_000, n_cal_normal=30_000, n_test_frames=100_000), "fuzz"),
        ("OpelAstra_replay", oa_replay, "oa"),
        ("OpelAstra_dosattack", oa_dos, "oa"),
        ("OpelAstra_fuzzing_pay", oa_fpay, "oa"),
        ("OpelAstra_suffix_rec75", oa_suffix_rec, "oa"),
        ("OpelAstra_suffix_live", oa_suffix_live, "oa"),
        ("OpelAstra_benign_only", oa_testing, "oa"),
    ]

    # Cache fitted models per vehicle family (strictly Bloco 1 + Bloco 2)
    fitted_cache: Dict[str, Tuple[Any, Any, CalibratedStage2Hybrid, Dict[str, np.ndarray], Dict[str, Dict[str, float]]]] = {}

    header = (
        f"{'Scenario':22s} | {'Mode / ECU':28s} | {'ImmPrev':>7s} | {'Subseq':>7s} | "
        f"{'FFE':>4s} | {'Disr1st':>8s} | {'PermLoss':>8s} | {'WorstID':>8s} | {'Atk/BenBO':>9s} | {'D4Miss':>6s}"
    )
    print(header)
    print("-" * len(header))

    results: Dict[str, Any] = {}

    for sc_name, sp, fam_key in scenarios:
        if fam_key not in fitted_cache:
            art_open = fit_and_calibrate_level0_level1(
                sp, id_mode=L1_MODE_OPEN_PNP, alpha_hard_total=0.0015, alpha_soft_total=0.06
            )
            art_prov = fit_and_calibrate_level0_level1(
                sp, id_mode=L1_MODE_PROVISIONED, alpha_hard_total=0.0015, alpha_soft_total=0.06
            )
            s2 = CalibratedStage2Hybrid(sp)
            lat_vecs, lat_summaries = _measure_rt_c_latency_profiles(
                art_open.qmodel_l0, art_open.l1_engine, sp.cal.can_id, sp.cal.ts_ns, sp.cal.payload
            )
            fitted_cache[fam_key] = (art_open, art_prov, s2, lat_vecs, lat_summaries)

        art_open, art_prov, s2, lat_vecs, lat_summaries = fitted_cache[fam_key]
        all_ids = np.unique(np.concatenate([sp.train.can_id, sp.cal.can_id, sp.test.can_id]))
        ecu_map_8 = build_synthetic_ecu_grouping(all_ids, n_ecus=8, seed=42)

        warm_tail = min(2000, len(sp.cal))
        w_ids = sp.cal.can_id[-warm_tail:]
        w_ts = sp.cal.ts_ns[-warm_tail:]
        w_pay = sp.cal.payload[-warm_tail:]

        sc_out: Dict[str, Any] = {
            "split_sizes": {
                "train_benign": len(sp.train),
                "cal_benign": len(sp.cal),
                "test_total": len(sp.test),
                "test_attack": int(np.sum(sp.test.label)),
                "test_episodes": int(np.max(sp.test.attack_group)),
            },
            "l0_memory_bytes": art_open.qmodel_l0.memory_bytes,
            "l1_memory_bytes": art_open.l1_engine.memory_bytes,
            "stage2_async_c_bytes": s2.memory_bytes,
            "measured_c_latency_ns": lat_summaries,
            "runs": {},
        }

        run_specs: List[Tuple[str, Any, Any, bool]] = [
            ("Marco1_OpenPnP_ProxyID", art_open, None, False),
            ("Marco1_OpenPnP_MultiECU8", art_open, ecu_map_8, False),
            ("Marco1_Prov_ProxyID", art_prov, None, False),
        ]
        if sc_name == "OpelAstra_benign_only":
            run_specs.append(("Marco1_NoAntiLatchUp_ProxyID", art_open, None, True))

        for run_label, art, ecu_map, allow_l1_hard in run_specs:
            caches = IpsCachesC11(allow_sets=128, block_prefix_sets=64, block_full_sets=64, c1_quar_sets=64, stage2_q_max=64)
            tcfg = ThreeCacheConfig(
                allow_ttl_ns=100_000_000,
                block_prefix_ttl_ns=25_000_000,
                block_full_ttl_ns=25_000_000,
                stage2_sim_latency_ns=200_000,
                stage2_q_max=64,
                tau_block_cache_s2=-0.01,
            )
            pol = Marco1IntegratedPolicy(
                art,
                stage2_eval=s2.eval_one,
                caches=caches,
                cfg=tcfg,
                enable_shadow_allow_admission=True,
                allow_l1_payload_hard_block=allow_l1_hard,
                exec_d4_sampler=EmpiricalLatencySampler(lat_vecs["l0"]),
                exec_l1_sampler=EmpiricalLatencySampler(lat_vecs["l1"]),
                exec_cache_sampler=EmpiricalLatencySampler(lat_vecs["cache"]),
                exec_d7_sampler=EmpiricalLatencySampler(lat_vecs["cache_d7_block_full"]),
            )
            pol.warmup_from_trace(w_ids, w_ts, w_pay)

            sim_cfg = SimConfigV2(name=run_label, hw_overhead_ns=10_000, ecu_map=ecu_map, separate_attacker_ecu=True)
            m = run_can_simulation_v2(sp.test, pol, sim_cfg)

            entry = m.to_dict()
            entry["policy_telemetry"] = pol.get_policy_counters()
            entry["cache_memory_bytes"] = caches.memory_bytes
            rt_c_bytes = art.qmodel_l0.memory_bytes + art.l1_engine.memory_bytes + caches.memory_bytes
            entry["memory_breakdown_bytes"] = {
                "l0_bytes": art.qmodel_l0.memory_bytes,
                "l1_bytes": art.l1_engine.memory_bytes,
                "caches_c11_bytes": caches.memory_bytes,
                "rt_path_c_bytes": rt_c_bytes,
                "stage2_async_c_bytes": s2.memory_bytes,
                "total_c_models_bytes": rt_c_bytes + s2.memory_bytes,
                "python_runtime_excluded": True,
            }
            sc_out["runs"][run_label] = entry

            imm_s = f"{100.0 * m.immediate_pre_eof_prevention_rate:6.1f}%" if m.attack_episodes > 0 else "   N/A "
            sub_s = f"{100.0 * m.subsequent_burst_prevention_rate:6.1f}%" if m.subsequent_attack_frames_total > 0 else "   N/A "
            print(
                f"{sc_name:22s} | {run_label:28s} | {imm_s:>7s} | {sub_s:>7s} | "
                f"{m.first_frame_exposure_count:4d} | "
                f"{100.0 * m.first_attempt_benign_disruption_rate:7.3f}% | "
                f"{100.0 * m.permanent_benign_loss_rate:7.3f}% | "
                f"{100.0 * m.worst_can_id_benign_disruption_rate:7.2f}% | "
                f"{m.attacker_bus_off_events:4d}/{m.benign_ecu_bus_off_events:<4d} | "
                f"{m.deadline_misses_d4:6d}",
                flush=True,
            )

        results[sc_name] = sc_out

    out_path = os.path.join(V2_DIR, "results", "step1d_marco1_eval.json")
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2)
    print(f"\nSaved Step 1d Marco 1 evaluation JSON to: {out_path}")


if __name__ == "__main__":
    main()
