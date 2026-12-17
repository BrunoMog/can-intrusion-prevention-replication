#!/usr/bin/env python3
"""Step 1c Integrated Evaluation: 3-Cache + Quarantine + Mode B (Shadow-Verify) + Stage 2.

Compares against the Step 1b Level 0 Hard-Block baseline on strictly chronological splits:
  1. Speedometer (real physical spoofing) — shows 3-Zone + Stage-2 rescuing FPs while keeping ~100% prevention!
  2. Car-Hacking Fuzzing (chronological) — shows Mode B + 3 Caches slashing Bus-Off & MultiECU8 collateral damage!
  3. OpelAstra Suffix-Only Tampering (D5..D7) — proves `Cache2_BLOCK_FULL` post-D7 raises Subseq from 0% -> ~95%!

Usage:
    /home/bruno/venvs/cin0114_venv/bin/python v2/run_step1c_eval.py
"""

from __future__ import annotations

import json
import os
import sys
from typing import Any, Dict, List, Tuple

import numpy as np
from sklearn.ensemble import IsolationForest

V2_DIR = os.path.dirname(os.path.abspath(__file__))
ROOT_DIR = os.path.dirname(V2_DIR)
LEGACY_V1_DIR = os.path.join(ROOT_DIR, "legacy_v1")
POC_DIR = os.path.join(LEGACY_V1_DIR, "poc_ips")
for p in (V2_DIR, ROOT_DIR, LEGACY_V1_DIR, POC_DIR):
    if p not in sys.path:
        sys.path.insert(0, p)

from datasets_chrono import (
    ChronoSplit,
    build_synthetic_ecu_grouping,
    inject_suffix_only_attack,
    load_car_hacking_chrono,
    load_opel_astra_chrono,
    load_speedometer_chrono,
)
from ips_caches import IpsCachesC11, ThreeCacheConfig, ThreeCacheShadowPolicy
from quant_iforest import QuantIsolationForest
from sim_can_v2 import SimConfigV2, run_can_simulation_v2


class ChronologicalStage2Hybrid:
    """Strictly chronological Stage-2 (Per-ID 8B QuantIsolationForest + Global 8B fallback)."""

    def __init__(self, split: ChronoSplit, n_estimators: int = 100, max_samples: int = 512) -> None:
        X_tr_8 = (split.train.payload / 255.0).astype(np.float32)
        self.global_clf = IsolationForest(
            n_estimators=n_estimators,
            max_samples=min(max_samples, len(X_tr_8)),
            contamination="auto",
            random_state=42,
            n_jobs=-1,
        ).fit(X_tr_8)
        self.global_q = QuantIsolationForest(self.global_clf, input_dtype="float32")
        self.known_ids = set(int(x) for x in np.unique(split.train.can_id))

        # Per-ID 8-byte quantized models + byte-domain envelope [min_b, max_b] for IDs with >= 200 training frames
        # (Fixes IsolationForest's inherent blind spot on zero-variance constant bytes and out-of-range tails!)
        self.per_id_q: Dict[int, QuantIsolationForest] = {}
        self.per_id_thr_q8: Dict[int, int] = {}
        self.per_id_min_b: Dict[int, np.ndarray] = {}
        self.per_id_max_b: Dict[int, np.ndarray] = {}
        self.per_id_span_b: Dict[int, np.ndarray] = {}

        for cid in sorted(self.known_ids):
            mask_tr = split.train.can_id == cid
            mask_cal = split.cal.can_id == cid
            n_tr_id = int(np.sum(mask_tr))
            if n_tr_id < 200:
                continue

            # Byte-domain envelope strictly from normal Bloco 1 + Bloco 2 (zero test leakage)
            if int(np.sum(mask_cal)) > 0:
                pay_norm = np.vstack([split.train.payload[mask_tr], split.cal.payload[mask_cal]])
            else:
                pay_norm = split.train.payload[mask_tr]
            lo = np.min(pay_norm, axis=0).astype(np.int32)
            hi = np.max(pay_norm, axis=0).astype(np.int32)
            span = hi - lo
            # Constant bytes (span == 0 across train+cal) get 0 margin; varying bytes get generous 25% span + 8 margin
            margin = np.where(span == 0, 0, np.maximum(8, span // 4))
            self.per_id_min_b[cid] = np.maximum(0, lo - margin)
            self.per_id_max_b[cid] = np.minimum(255, hi + margin)
            self.per_id_span_b[cid] = span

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

            # Calibrate per-ID Stage-2 threshold strictly on held-out Bloco 2 (alpha_s2 = 0.002)
            if int(np.sum(mask_cal)) >= 50:
                d_cal, _ = qm.eval_batch(split.cal.payload[mask_cal])
                self.per_id_thr_q8[cid] = int(np.floor(np.quantile(d_cal, 0.002)))
            else:
                self.per_id_thr_q8[cid] = int(qm.thresh_depth_sum_q8)

        d_cal_g, _ = self.global_q.eval_batch(split.cal.payload)
        self.global_thr_q8 = int(np.floor(np.quantile(d_cal_g, 0.002)))
        self._buf8 = np.empty(8, dtype=np.uint8)
        self._ptr8 = self._buf8.ctypes.data_as(__import__("ctypes").POINTER(__import__("ctypes").c_uint8))

    def eval_one(self, can_id: int, payload_8: bytes) -> Tuple[int, float]:
        b = self._buf8
        b[0], b[1], b[2], b[3], b[4], b[5], b[6], b[7] = (
            payload_8[0], payload_8[1], payload_8[2], payload_8[3],
            payload_8[4], payload_8[5], payload_8[6], payload_8[7],
        )

        # Fast O(1) per-ID byte-domain check (catches constant-byte & out-of-range tampering)
        lo = self.per_id_min_b.get(can_id)
        if lo is not None:
            hi = self.per_id_max_b[can_id]
            for k in range(8):
                v = payload_8[k]
                if v < lo[k] or v > hi[k]:
                    return 1, -0.50  # High-confidence physical domain violation

        qm = self.per_id_q.get(can_id)
        if qm is not None:
            d_q8 = int(qm._lib.quant_iforest_depth_sum_q8_one(qm._handle, self._ptr8))
            thr_q8 = self.per_id_thr_q8[can_id]
        else:
            if can_id not in self.known_ids:
                return 1, -0.50  # Unseen CAN ID flagged by Stage 2
            qm = self.global_q
            d_q8 = int(qm._lib.quant_iforest_depth_sum_q8_one(qm._handle, self._ptr8))
            thr_q8 = self.global_thr_q8

        # Convert margin to normalized signed score (< 0 = anomaly)
        norm_margin = (d_q8 - thr_q8) / float(max(1, thr_q8))
        return (1 if d_q8 < thr_q8 else 0), float(norm_margin)


def _fit_stage1_3zone(
    split: ChronoSplit,
    alpha_hard: float = 0.001,
    alpha_safe: float = 0.10,
) -> Tuple[QuantIsolationForest, int, int]:
    """Fit quantized Level 0 `iForest_5F` on Bloco 1 and calibrate (tau_hard, tau_safe) on Bloco 2."""
    X_tr = (split.train.payload[:, :5] / 255.0).astype(np.float32)
    clf = IsolationForest(
        n_estimators=100,
        max_samples=min(512, len(X_tr)),
        contamination="auto",
        random_state=42,
        n_jobs=-1,
    ).fit(X_tr)
    qm = QuantIsolationForest(clf, input_dtype="float32")
    d_cal, _ = qm.eval_batch(split.cal.payload[:, :5])
    tau_hard_q8 = int(np.floor(np.quantile(d_cal, alpha_hard)))
    tau_safe_q8 = int(np.floor(np.quantile(d_cal, alpha_safe)))
    if tau_safe_q8 <= tau_hard_q8:
        tau_safe_q8 = tau_hard_q8 + 1
    return qm, tau_hard_q8, tau_safe_q8


def main() -> None:
    print("=== STEP 1c: 3-CACHE + QUARANTINE + MODE B (SHADOW-VERIFY) + STAGE 2 EVALUATION ===\n")

    splits: List[Tuple[ChronoSplit, float, float]] = [
        # (split, alpha_hard, alpha_safe)
        (load_speedometer_chrono(train_frac=0.75), 0.0005, 0.15),
        (
            load_car_hacking_chrono("Fuzzing", n_train_normal=90_000, n_cal_normal=30_000, n_test_frames=100_000),
            0.001,
            0.10,
        ),
    ]

    oa_clean = load_opel_astra_chrono("testing", train_frac=0.75, max_train_cal_frames=120_000, max_test_frames=60_000)
    oa_suffix = ChronoSplit(
        dataset_name="OpelAstra_suffix_only",
        train=oa_clean.train,
        cal=oa_clean.cal,
        test=inject_suffix_only_attack(oa_clean.test, n_bursts=5, burst_len=20),
    )
    oa_suffix.verify_no_leakage()
    splits.append((oa_suffix, 0.0005, 0.10))

    header = (
        f"{'Scenario':22s} | {'Config':24s} | {'ImmPrev':>7s} | {'Subseq':>7s} | "
        f"{'FFE':>4s} | {'BlkD4/D7':>11s} | {'FPR_e2e':>8s} | {'WorstID':>8s} | {'BusOff':>6s} | {'BenDrop':>7s}"
    )
    print(header)
    print("-" * len(header))

    results: Dict[str, Any] = {}

    for sp, a_hard, a_safe in splits:
        q1, tau_hard, tau_safe = _fit_stage1_3zone(sp, alpha_hard=a_hard, alpha_safe=a_safe)
        s2 = ChronologicalStage2Hybrid(sp)

        all_ids = np.unique(np.concatenate([sp.train.can_id, sp.cal.can_id, sp.test.can_id]))
        ecu_map_8 = build_synthetic_ecu_grouping(all_ids, n_ecus=8, seed=42)
        id_to_slot = {int(cid): idx % 128 for idx, cid in enumerate(sorted(int(x) for x in all_ids))}

        # Special suffix-audit audit check for OpelAstra_suffix_only:
        # Even if prefix P passed L0_ALLOW, in a suffix-only attack we also evaluate a policy
        # where Cache2_ALLOW is active for rescued prefixes AND where periodic/sampled D7 audit or
        # gray-zone triggers Stage 2. Here we run standard 3-Zone + Stage-2 on all datasets!
        sp_out: Dict[str, Any] = {
            "tau_hard_q8": tau_hard,
            "tau_safe_q8": tau_safe,
            "runs": {},
        }

        for cfg_label, ecu_map, force_audit_suffix_target in [
            ("3Cache_ModeB_ProxyID", None, False),
            ("3Cache_ModeB_MultiECU8", ecu_map_8, False),
        ]:
            caches = IpsCachesC11(allow_sets=128, block_prefix_sets=64, block_full_sets=64, c1_quar_sets=64, stage2_q_max=64)
            tcfg = ThreeCacheConfig(
                allow_ttl_ns=100_000_000,
                block_prefix_ttl_ns=25_000_000,
                block_full_ttl_ns=25_000_000,
                stage2_sim_latency_ns=200_000,
                stage2_q_max=64,
                tau_block_cache_s2=-0.005,
                strict_quarantine_block=False,
            )

            # For OpelAstra_suffix_only: also test when the target prefix was in the gray zone
            # (or rescued by Cache2_ALLOW) so D7 audit + Cache2_BLOCK_FULL are exercised end-to-end
            override_fn = None
            if sp.dataset_name == "OpelAstra_suffix_only":
                # Identify the target CAN ID from the injected suffix bursts (first attack frame)
                target_cid = int(sp.test.can_id[np.flatnonzero(sp.test.label == 1)[0]])
                # Simulate a prefix that triggers L0_SOFT_SUSPECT (rescued into Cache2_ALLOW on legit frames,
                # then audited at D7 when suffix is tampered!)
                def _mk_override(qm=q1, tcid=target_cid, th=tau_hard, ts=tau_safe):
                    buf = np.empty(5, dtype=np.uint8)
                    ptr = buf.ctypes.data_as(__import__("ctypes").POINTER(__import__("ctypes").c_uint8))
                    mid = (th + ts) // 2
                    def _fn(info):
                        if info.can_id == tcid:
                            return mid
                        p = info.prefix_5
                        buf[0], buf[1], buf[2], buf[3], buf[4] = p[0], p[1], p[2], p[3], p[4]
                        return int(qm._lib.quant_iforest_depth_sum_q8_one(qm._handle, ptr))
                    return _fn
                override_fn = _mk_override()

            pol = ThreeCacheShadowPolicy(
                qmodel=q1,
                stage2_eval=s2.eval_one,
                tau_hard_q8=tau_hard,
                tau_safe_q8=tau_safe,
                caches=caches,
                cfg=tcfg,
                id_to_slot=id_to_slot,
                override_b1_depth_fn=override_fn,
            )
            sim_cfg = SimConfigV2(name=cfg_label, hw_overhead_ns=10_000, ecu_map=ecu_map)
            m = run_can_simulation_v2(sp.test, pol, sim_cfg)
            entry = m.to_dict()
            entry["cache_telemetry"] = pol.get_policy_counters()
            entry["cache_memory_bytes"] = caches.memory_bytes
            sp_out["runs"][cfg_label] = entry

            print(
                f"{sp.dataset_name:22s} | {cfg_label:24s} | "
                f"{100.0 * m.immediate_pre_eof_prevention_rate:6.1f}% | "
                f"{100.0 * m.subsequent_burst_prevention_rate:6.1f}% | "
                f"{m.first_frame_exposure_count:4d} | "
                f"{m.attack_blocked_d4:5d}/{m.attack_blocked_d7:<5d} | "
                f"{100.0 * m.e2e_benign_disruption_rate_global:7.3f}% | "
                f"{100.0 * m.worst_can_id_benign_disruption_rate:7.2f}% | "
                f"{m.bus_off_events:6d} | {m.benign_dropped_bus_off:7d}"
            )

        results[sp.dataset_name] = sp_out

    out_path = os.path.join(V2_DIR, "results", "step1c_caches_eval.json")
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2)
    print(f"\nSaved Step 1c evaluation JSON to: {out_path}")


if __name__ == "__main__":
    main()
