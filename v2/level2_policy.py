"""Step 2c: Stage2_Temporal (8-byte AR8 + Static Hybrid), Hysteresis, and Marco 2 Policy.

Integrates:
  - Level 0 (`QuantIsolationForest 5F`)
  - Level 1 Phase A (256B ID bitmap + unilateral cadence guard `R_dt` + real gap `g_eff`)
  - Level 2 (`AR4_f32`, `AR4_i16`, `MLP_PerID_f32`, `MLP_PerID_i16`, or `MLP_Shared_f32`)
    with asynchronous Phase-C pre-computation published via ISO C11 SPSC Triple Buffering
  - Step 1c 3-table C11 Cache 2 + Quarantine + Bounded Stage-2 Queue (`Fail-Closed`)
  - Configurable anti-poisoning hysteresis `k_confirm` (`k=1` vs `k=2`) before promoting
    to `Cache2_BLOCK_PREFIX` / `Cache2_BLOCK_FULL` or activating a short-TTL (`25 ms`)
    Stage-2-confirmed per-ID trajectory guard for variable-prefix in-range ramps.
"""

from __future__ import annotations

import ctypes
import heapq
from collections import defaultdict
from dataclasses import dataclass
from typing import Any, Callable, Dict, List, Optional, Set, Tuple

import numpy as np
from sklearn.ensemble import IsolationForest

from datasets_chrono import ChronoSplit
from ips_caches import (
    IPS_C1_PENDING_SUFFIX,
    IpsCachesC11,
    ThreeCacheConfig,
)
from level1_temporal import (
    L1_MODE_OPEN_PNP,
    L1_ZONE_HARD,
    L1_ZONE_SAFE,
    L1_ZONE_SOFT,
    SRC_L0_STATIC,
    SRC_NONE,
    SRC_R_DT,
    SRC_R_L1,
    SRC_SHADOW_ADMIT,
    SRC_SUFFIX_DIV,
    SRC_UNSEEN_ID,
    Level1PhaseAResultC,
    Level1TemporalC,
    Marco1CalibratedArtifacts,
    fit_and_calibrate_level0_level1,
)

SRC_R_L2 = 1 << 6
SRC_DOMAIN_EXCL = 1 << 7
from level2_predictor import (
    L2_VAR_AR_F32,
    L2_ZONE_SAFE,
    L2_ZONE_SOFT,
    Level2PredictorC,
    _compute_masked_max_r,
    _robust_sigma_res,
    build_per_id_causal_windows,
    fit_level2_ar4,
    fit_level2_mlp_perid,
    fit_level2_mlp_shared,
)
from quant_iforest import QuantIsolationForest
from sim_can_v2 import (
    Decision,
    PhaseAInfo,
    PhaseB1Info,
    PhaseB2Info,
    PhaseOutcome,
)


class Stage2TemporalHybrid:
    """8-Byte Temporal + Static Stage 2 Verifier (strictly chronological Bloco 1 -> Bloco 2).

    Combines:
      1. Static 8-byte domain check (unseen ID + per-ID byte envelope + QuantIsolationForest 8B)
      2. Causal 8-byte `AR8(k=4)` trajectory residual check (detects in-cadence, in-range
         step, gradual ramp, and stale-state replay attacks that static Stage 2 misses!).
    """

    def __init__(
        self,
        split: ChronoSplit,
        id_to_slot: Dict[int, int],
        alpha_s2_static: float = 0.001,
        alpha_s2_temp: float = 0.001,
    ) -> None:
        self.id_to_slot = dict(id_to_slot)
        self.known_ids = set(int(x) for x in np.unique(split.train.can_id))

        # --- 1. Static 8-byte QuantIsolationForest + Per-ID Byte-Domain Envelope ---
        X_tr_8 = (split.train.payload / 255.0).astype(np.float32)
        self.global_clf = IsolationForest(
            n_estimators=100,
            max_samples=min(512, len(X_tr_8)),
            contamination="auto",
            random_state=42,
            n_jobs=-1,
        ).fit(X_tr_8)
        self.global_q = QuantIsolationForest(self.global_clf, input_dtype="float32")

        self.per_id_q: Dict[int, QuantIsolationForest] = {}
        self.per_id_thr_q8: Dict[int, int] = {}
        self.per_id_min_b: Dict[int, np.ndarray] = {}
        self.per_id_max_b: Dict[int, np.ndarray] = {}

        for cid in sorted(self.known_ids):
            mask_tr = split.train.can_id == cid
            mask_cal = split.cal.can_id == cid
            if int(np.sum(mask_tr)) < 200:
                continue

            if int(np.sum(mask_cal)) > 0:
                pay_norm = np.vstack([split.train.payload[mask_tr], split.cal.payload[mask_cal]])
            else:
                pay_norm = split.train.payload[mask_tr]
            lo = np.min(pay_norm, axis=0).astype(np.int32)
            hi = np.max(pay_norm, axis=0).astype(np.int32)
            span = hi - lo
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
                self.per_id_thr_q8[cid] = int(np.floor(np.quantile(d_cal, alpha_s2_static)))
            else:
                self.per_id_thr_q8[cid] = int(qm.thresh_depth_sum_q8)

        d_cal_g, _ = self.global_q.eval_batch(split.cal.payload)
        self.global_thr_q8 = int(np.floor(np.quantile(d_cal_g, alpha_s2_static)))

        # --- 2. Full 8-byte Causal AR8(k=4) Predictor (trained on Bloco 1, calibrated on Bloco 2) ---
        self.ar8_eng, _ = fit_level2_ar4(
            split.train, self.id_to_slot, quantize_i16=False, fit_ar8=True, use_byte_regimes=True
        )
        self.id_masks: Dict[int, Tuple[int, int]] = dict(self.ar8_eng.id_masks)
        self.sigma_res8: Dict[int, np.ndarray] = {}
        self.tau_ar8: Dict[int, float] = {}
        self.mu_dt_ns: Dict[int, float] = {}
        self.sigma_step8: Dict[int, np.ndarray] = {}

        for cid, sl in self.id_to_slot.items():
            idx = np.flatnonzero(split.train.can_id == cid)
            if len(idx) >= 5:
                dts = np.diff(split.train.ts_ns[idx]).astype(np.float64)
                med = float(np.median(dts))
                good = dts[(dts >= 0.0) & (dts <= max(5.0 * med, 1_000_000.0))] if med > 0 else dts
                self.mu_dt_ns[sl] = float(np.mean(good)) if len(good) > 0 else med
                pay_f = split.train.payload[idx].astype(np.float32)
                raw_st = np.abs(np.diff(pay_f, axis=0))
                _, wm = self.id_masks.get(sl, (0xFF, 0x00))
                if wm != 0:
                    for b in range(8):
                        if (wm >> b) & 1:
                            raw_st[:, b] = np.minimum(raw_st[:, b], 256.0 - raw_st[:, b])
                self.sigma_step8[sl] = np.maximum(
                    np.quantile(raw_st, 0.99, axis=0) * 1.15,
                    2.0,
                ).astype(np.float32)

        # Estimate per-ID 8-byte robust residual scales & Bloco-1 val scores over active_mask bytes
        b1_val_ar8_scores: Dict[int, np.ndarray] = {}
        cids_tr = split.train.can_id
        ts_tr = split.train.ts_ns
        pay_tr = split.train.payload
        for cid, slot in self.id_to_slot.items():
            if slot not in self.ar8_eng.trained_slots:
                continue
            am, wm = self.id_masks.get(slot, (0xFF, 0x00))
            if am == 0:
                continue
            idx = np.flatnonzero(cids_tr == cid)
            m = len(idx)
            if m < 84:
                continue
            sp_i = max(24, int(0.8 * m))
            errs = []
            for k in range(sp_i, m):
                h_u8 = np.stack([pay_tr[idx[k - 1]], pay_tr[idx[k - 2]], pay_tr[idx[k - 3]], pay_tr[idx[k - 4]]], axis=0)
                dt_ns = int(max(0, int(ts_tr[idx[k - 1]]) - int(ts_tr[idx[k - 2]])))
                p8 = self.ar8_eng.predict_ar8_from_hist(slot, h_u8, dt_ns)
                if p8 is not None:
                    e = np.abs(pay_tr[idx[k]].astype(np.float32) - p8)
                    if wm != 0:
                        for b in range(8):
                            if (wm >> b) & 1:
                                e[b] = min(e[b], 256.0 - e[b])
                    errs.append(e)
            if errs:
                err_arr = np.asarray(errs, dtype=np.float32)
                sr8 = _robust_sigma_res(err_arr)
                self.sigma_res8[slot] = sr8
                b1_val_ar8_scores[slot] = _compute_masked_max_r(err_arr, sr8, am, eps_res=0.5)

        # Calibrate per-ID `tau_ar8` strictly on Bloco 1 internal val + held-out Bloco 2 causal replay
        hist_ring: Dict[int, List[np.ndarray]] = {}
        last_ts: Dict[int, int] = {}
        warm_n = min(2000, len(split.train))
        for i in range(len(split.train) - warm_n, len(split.train)):
            sl = self.id_to_slot.get(int(split.train.can_id[i]), -1)
            if sl in self.sigma_res8:
                r = hist_ring.setdefault(sl, [])
                r.insert(0, split.train.payload[i])
                if len(r) > 4:
                    r.pop()
                last_ts[sl] = int(split.train.ts_ns[i])

        ar8_scores_by_slot: Dict[int, List[float]] = defaultdict(list)
        for i in range(len(split.cal)):
            sl = self.id_to_slot.get(int(split.cal.can_id[i]), -1)
            if sl not in self.sigma_res8:
                continue
            ts_i = int(split.cal.ts_ns[i])
            p8 = split.cal.payload[i]
            r = hist_ring.setdefault(sl, [])
            if len(r) == 4:
                dt_ns = max(0, ts_i - last_ts.get(sl, ts_i))
                pred8 = self.ar8_eng.predict_ar8_from_hist(sl, np.stack(r, axis=0), dt_ns)
                if pred8 is not None:
                    am, wm = self.id_masks.get(sl, (0xFF, 0x00))
                    sr = self.sigma_res8[sl]
                    x8 = p8.astype(np.float32)
                    max_sc = 0.0
                    for b in range(8):
                        if not ((am >> b) & 1):
                            continue
                        e = abs(float(x8[b]) - float(pred8[b]))
                        if (wm >> b) & 1:
                            e = min(e, 256.0 - e)
                        sc = e / (float(sr[b]) + 0.5)
                        if sc > max_sc:
                            max_sc = sc
                    ar8_scores_by_slot[sl].append(max_sc)
            r.insert(0, p8)
            if len(r) > 4:
                r.pop()
            last_ts[sl] = ts_i

        for sl in self.sigma_res8:
            scs_b2 = ar8_scores_by_slot.get(sl, [])
            scs_b1 = b1_val_ar8_scores.get(sl)
            q_b1 = float(np.quantile(scs_b1, 1.0 - alpha_s2_temp)) if (scs_b1 is not None and len(scs_b1) >= 20) else 0.0
            q_b2 = float(np.quantile(scs_b2, 1.0 - alpha_s2_temp)) if len(scs_b2) >= 50 else q_b1
            q_hi = max(q_b1, q_b2)
            self.tau_ar8[sl] = max(4.5, q_hi * 1.25 + 1.0) if q_hi > 0.0 else 10.0

        # Live runtime causal 4-frame history ring (reset before each test simulation!)
        self._live_hist: Dict[int, List[np.ndarray]] = {}
        self._live_last_ts: Dict[int, int] = {}
        self._reanchor_cand: Dict[int, Tuple[np.ndarray, int]] = {}
        self._buf8 = np.empty(8, dtype=np.uint8)
        self._ptr8 = self._buf8.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8))

    def reset_live_history(self) -> None:
        self._live_hist.clear()
        self._live_last_ts.clear()
        self._reanchor_cand.clear()

    def commit_live_benign(self, can_id: int, ts_ns: int, payload_8: bytes) -> None:
        """Update Stage 2's causal 4-frame history strictly on approved ALLOW frames."""
        sl = self.id_to_slot.get(can_id, -1)
        if sl < 0:
            return
        self._reanchor_cand.pop(sl, None)
        arr = np.frombuffer(payload_8, dtype=np.uint8).copy()
        mu_dt = self.mu_dt_ns.get(sl, 0.0)
        prev_t = self._live_last_ts.get(sl, ts_ns)
        # If resuming after a long stale gap (> 5 nominal periods), re-anchor all 4 history slots cleanly
        if mu_dt > 0.0 and (ts_ns - prev_t) > 5.0 * mu_dt:
            self._live_hist[sl] = [arr.copy() for _ in range(4)]
        else:
            r = self._live_hist.setdefault(sl, [])
            r.insert(0, arr)
            if len(r) > 4:
                r.pop()
        self._live_last_ts[sl] = ts_ns

    def warmup_live(self, ids: np.ndarray, ts: np.ndarray, payloads: np.ndarray) -> None:
        self.reset_live_history()
        for i in range(len(ids)):
            self.commit_live_benign(int(ids[i]), int(ts[i]), payloads[i].tobytes())

    def eval_one(
        self, can_id: int, payload_8: bytes, ts_ns: int = 0, g_eff: int = 1
    ) -> Tuple[int, float, str]:
        """Return `(is_anomaly, signed_score, reason)` checking static 8B + causal AR8 trajectory."""
        b = self._buf8
        b[0], b[1], b[2], b[3], b[4], b[5], b[6], b[7] = (
            payload_8[0], payload_8[1], payload_8[2], payload_8[3],
            payload_8[4], payload_8[5], payload_8[6], payload_8[7],
        )

        # 1. Static checks (unseen ID + per-ID byte envelope + per-ID 8B iForest)
        if can_id not in self.known_ids:
            return 1, -0.50, "S2_UNSEEN_ID"

        lo = self.per_id_min_b.get(can_id)
        if lo is not None:
            hi = self.per_id_max_b[can_id]
            for k in range(8):
                v = payload_8[k]
                if v < lo[k] or v > hi[k]:
                    return 1, -0.50, ("S2_DOMAIN_VIOL_PREFIX" if k < 5 else "S2_DOMAIN_VIOL_SUFFIX")

        qm = self.per_id_q.get(can_id)
        if qm is not None:
            d_q8 = int(qm._lib.quant_iforest_depth_sum_q8_one(qm._handle, self._ptr8))
            thr_q8 = self.per_id_thr_q8[can_id]
        else:
            qm = self.global_q
            d_q8 = int(qm._lib.quant_iforest_depth_sum_q8_one(qm._handle, self._ptr8))
            thr_q8 = self.global_thr_q8

        static_margin = (d_q8 - thr_q8) / float(max(1, thr_q8))
        if d_q8 < thr_q8:
            return 1, float(static_margin), "S2_IFOREST_8B"

        # 2. Causal 8-byte AR8 trajectory check (catches in-range step / ramp / stale replay!)
        sl = self.id_to_slot.get(can_id, -1)
        if sl >= 0 and sl in self.tau_ar8:
            am, wm = self.id_masks.get(sl, (0xFF, 0x00))
            r = self._live_hist.get(sl)
            if am != 0 and r is not None and len(r) == 4:
                dt_ns = max(0, ts_ns - self._live_last_ts.get(sl, ts_ns))
                mu_dt = self.mu_dt_ns.get(sl, 0.0)
                x8 = np.frombuffer(payload_8, dtype=np.uint8).astype(np.float32)

                # Post-gap re-anchoring: if the old history is stale (> max(150 ms, 10*mu_dt)) AND
                # we observe 2 consecutive statically valid frames consistent with Bloco-1 p99 step
                # smoothness over `active_mask` bytes, allow re-anchoring!
                reanchor_gap_ns = max(150_000_000.0, 10.0 * mu_dt)
                if mu_dt > 0.0 and dt_ns > reanchor_gap_ns:
                    cand = self._reanchor_cand.get(sl)
                    if cand is not None and (ts_ns - cand[1]) <= 2.5 * mu_dt:
                        step_lim = self.sigma_step8.get(sl, np.full(8, 4.0, dtype=np.float32))
                        step_ok = True
                        for kb in range(8):
                            if not ((am >> kb) & 1):
                                continue
                            de = abs(float(x8[kb]) - float(cand[0][kb]))
                            if (wm >> kb) & 1:
                                de = min(de, 256.0 - de)
                            if de > float(step_lim[kb]):
                                step_ok = False
                                break
                        if step_ok:
                            self._reanchor_cand.pop(sl, None)
                            return 0, float(max(0.05, static_margin)), "S2_REANCHOR_ALLOW"
                        self._reanchor_cand.pop(sl, None)
                    else:
                        self._reanchor_cand[sl] = (x8.copy(), ts_ns)
                        return 1, -0.001, "S2_REANCHOR_PROBE"

                pred8 = self.ar8_eng.predict_ar8_from_hist(sl, np.stack(r, axis=0), dt_ns)
                if pred8 is not None:
                    sr = self.sigma_res8[sl]
                    sqrt_g = 1.0 if g_eff <= 1 else float(np.sqrt(float(g_eff)))
                    r_ar8 = 0.0
                    for kb in range(8):
                        if not ((am >> kb) & 1):
                            continue
                        e = abs(float(x8[kb]) - float(pred8[kb]))
                        if (wm >> kb) & 1:
                            e = min(e, 256.0 - e)
                        sc = e / (sqrt_g * float(sr[kb]) + 0.5)
                        if sc > r_ar8:
                            r_ar8 = sc
                    tau_t = self.tau_ar8[sl]
                    if r_ar8 >= tau_t:
                        temp_score = -min(1.0, (r_ar8 - tau_t) / max(1.0, tau_t) + 0.05)
                        return 1, float(temp_score), "S2_AR8_TRAJ"

        return 0, float(max(0.01, static_margin)), "S2_ALLOW"


@dataclass(frozen=True)
class Marco2Config:
    cache_cfg: ThreeCacheConfig = ThreeCacheConfig(
        allow_ttl_ns=100_000_000,
        block_prefix_ttl_ns=25_000_000,
        block_full_ttl_ns=25_000_000,
        stage2_sim_latency_ns=200_000,
        stage2_q_max=64,
        tau_block_cache_s2=-0.01,
    )
    k_confirm_block: int = 2              # Hysteresis confirmations before Cache2_BLOCK_* / ID guard
    confirm_window_ns: int = 100_000_000  # 100 ms window for consecutive confirmations
    id_traj_guard_ttl_ns: int = 30_000_000  # 30 ms short self-healing guard for variable-prefix ramps
    enable_id_traj_guard: bool = True     # Promotes R_L2 SOFT -> BLOCK_D4 while S2-confirmed guard active
    sim_exec_l1_ns: int = 120
    sim_exec_l2_b1_ns: int = 55


def calibrate_level2_on_bloco2(
    split: ChronoSplit,
    l1_art: Marco1CalibratedArtifacts,
    l2_eng: Level2PredictorC,
    sigma_res_map: Dict[int, np.ndarray],
    alpha_soft_l2: float = 0.005,
) -> None:
    """Calibrate per-ID `tau_l2_soft` strictly on Bloco 1 val + held-out Bloco 2 via causal C replay."""
    cal_caches = IpsCachesC11(allow_sets=8, block_prefix_sets=4, block_full_sets=4, c1_quar_sets=4)
    l2_eng.reset_histories()
    id_to_slot = l1_art.l1_engine.id_to_slot

    # Warm up from tail of Bloco 1
    warm_n = min(2000, len(split.train))
    seq = 0
    for i in range(len(split.train) - warm_n, len(split.train)):
        seq += 1
        sl = id_to_slot.get(int(split.train.can_id[i]), -1)
        if sl >= 0:
            l2_eng.t2_commit_and_precompute(
                cal_caches, sl, seq, int(split.train.ts_ns[i]), split.train.payload[i].tobytes()
            )

    # Set initial sigma_res so C `eval_phase_b1` computes exact standardized R_L2
    for sl, sr in sigma_res_map.items():
        l2_eng.set_id_cal(sl, sr, 9999.0)

    r_l2_by_slot: Dict[int, List[float]] = defaultdict(list)
    all_r_l2: List[float] = []

    for i in range(len(split.cal)):
        seq += 1
        cid = int(split.cal.can_id[i])
        ts_i = int(split.cal.ts_ns[i])
        p8 = split.cal.payload[i].tobytes()
        ra = l1_art.l1_engine.eval_phase_a(cal_caches, cid, ts_i)
        if ra.slot >= 0 and ra.slot in l2_eng.trained_slots:
            rb2 = l2_eng.eval_phase_b1(cal_caches, ra.slot, ra.g_eff, p8[:5])
            if rb2.ready:
                r_l2_by_slot[ra.slot].append(float(rb2.r_l2))
                all_r_l2.append(float(rb2.r_l2))
        if ra.slot >= 0:
            l2_eng.t2_commit_and_precompute(cal_caches, ra.slot, seq, ts_i, p8)

    g_tau = max(3.5, float(np.quantile(all_r_l2, 1.0 - alpha_soft_l2)) * 1.15 + 0.5) if all_r_l2 else 6.0
    for sl, sr in sigma_res_map.items():
        scs_b2 = r_l2_by_slot.get(sl, [])
        scs_b1 = l2_eng.b1_val_r_l2.get(sl)
        q_b1 = float(np.quantile(scs_b1, 1.0 - alpha_soft_l2)) if (scs_b1 is not None and len(scs_b1) >= 20) else 0.0
        q_b2 = float(np.quantile(scs_b2, 1.0 - alpha_soft_l2)) if len(scs_b2) >= 50 else q_b1
        q_hi = max(q_b1, q_b2)
        if q_hi > 0.0:
            t_soft = max(3.5, q_hi * 1.15 + 0.5)
        else:
            t_soft = g_tau
        l2_eng.set_id_cal(sl, sr, t_soft)


class Marco2IntegratedPolicy:
    """Complete Marco 2 Policy (`L0 + L1(ID/dt) + L2(AR4/MLP) + 3 Caches + Hysteresis + Stage2_Temporal`).

    If `l2_eng is None`, operates as Marco 1 (`L0 + L1`) with configurable `k_confirm` hysteresis
    and `Stage2TemporalHybrid` (enabling clean isolated ablation of hysteresis vs Level 2!).
    """

    def __init__(
        self,
        l1_artifacts: Marco1CalibratedArtifacts,
        stage2: Stage2TemporalHybrid,
        l2_eng: Optional[Level2PredictorC] = None,
        caches: Optional[IpsCachesC11] = None,
        cfg: Optional[Marco2Config] = None,
        override_s2_fn: Optional[Callable[[int, bytes, int, int], Tuple[int, float, str]]] = None,
        enable_shadow_allow_admission: bool = True,
        exec_d4_sampler: Optional[Callable[[], int]] = None,
    ) -> None:
        self.art = l1_artifacts
        self.q0 = l1_artifacts.qmodel_l0
        self.l1 = l1_artifacts.l1_engine
        self.l2 = l2_eng
        self.stage2 = stage2
        self.override_s2_fn = override_s2_fn
        self.cfg = cfg or Marco2Config()
        self.ccfg = self.cfg.cache_cfg
        self.caches = caches or IpsCachesC11(stage2_q_max=self.ccfg.stage2_q_max)
        self.enable_shadow_allow_admission = bool(enable_shadow_allow_admission)
        self.exec_d4_sampler = exec_d4_sampler

        self._buf5 = np.empty(5, dtype=np.uint8)
        self._buf5_ptr = self._buf5.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8))
        self._seq_offset = 0

        # Per-frame transient state
        self._ra: Optional[Level1PhaseAResultC] = None
        self._cur_allow_hit = False
        self._cur_expected_suffix = 0
        self._cur_src_mask = SRC_NONE
        self._cur_in_quarantine = False
        self._cur_suffix_diverged = False
        self._cur_g_eff = 1

        # Stage-2 async heap: (done_t, seq, cid, p8, src_mask, is_anom, s2_score, reason)
        self._s2_heap: List[Tuple[int, int, int, bytes, int, int, float, str]] = []
        self._s2_pending_keys: Set[Tuple[int, bytes]] = set()
        self._s2_pending_prefix_cnt: Dict[Tuple[int, bytes], int] = {}

        # Hysteresis confirmation trackers (Thread 2 owned)
        self._prefix_confirm: Dict[Tuple[int, bytes], Tuple[int, int]] = {}
        self._full_confirm: Dict[Tuple[int, bytes], Tuple[int, int]] = {}
        self._id_traj_confirm: Dict[int, Tuple[int, int]] = {}
        self._id_traj_guard_until_ns: Dict[int, int] = {}

        # Telemetry
        self.stage2_dispatches = 0
        self.stage2_shadow_dispatches = 0
        self.stage2_queue_drops = 0
        self.late_s2_state_skips = 0
        self.allow_hits = 0
        self.block_prefix_hits = 0
        self.block_full_hits = 0
        self.quarantine_hits = 0
        self.contended_fail_closed = 0
        self.id_traj_guard_blocks = 0
        self.l2_soft_triggers = 0
        self.l1_dt_hard_blocks = 0
        self.l0_hard_blocks = 0
        self.hysteresis_suppressed_promotions = 0

    def _sample_d4_ns(self) -> int:
        if self.exec_d4_sampler is not None:
            return int(self.exec_d4_sampler())
        return int(self.ccfg.sim_exec_d4_ns)

    def warmup_from_trace(self, ids: np.ndarray, ts: np.ndarray, payloads: np.ndarray) -> None:
        if self.l2 is not None:
            self.l2.reset_histories()
        self.stage2.warmup_live(ids, ts, payloads)
        for i in range(len(ids)):
            cid = int(ids[i])
            sl = self.l1.id_to_slot.get(cid, -1)
            if sl >= 0:
                p8 = payloads[i].tobytes()
                if self.l2 is not None:
                    self.l2.t2_commit_and_precompute(self.caches, sl, i + 1, int(ts[i]), p8)
                else:
                    self.caches.t2_commit_temporal(sl, i + 1, int(ts[i]), p8)
        self._seq_offset = len(ids) + 1

    def _bump_confirm(
        self, table: Dict[Any, Tuple[int, int]], key: Any, now_ns: int
    ) -> int:
        prev_cnt, prev_t = table.get(key, (0, -1))
        if prev_t >= 0 and (now_ns - prev_t) <= self.cfg.confirm_window_ns:
            cnt = prev_cnt + 1
        else:
            cnt = 1
        table[key] = (cnt, now_ns)
        return cnt

    def _commit_benign_state(self, cid: int, seq: int, ts_ns: int, p8: bytes) -> None:
        sl = self.l1.id_to_slot.get(cid, -1)
        if sl >= 0:
            if self.l2 is not None:
                ok = self.l2.t2_commit_and_precompute(self.caches, sl, seq, ts_ns, p8)
            else:
                ok = self.caches.t2_commit_temporal(sl, seq, ts_ns, p8)
            if not ok:
                self.late_s2_state_skips += 1
        self.stage2.commit_live_benign(cid, ts_ns, p8)

    def advance_time(self, sim_t_ns: int) -> None:
        while self._s2_heap and self._s2_heap[0][0] <= sim_t_ns:
            done_t, seq, cid, p8, src_mask, is_anom, s2_score, reason = heapq.heappop(self._s2_heap)
            self._s2_pending_keys.discard((cid, p8))
            p5 = p8[:5]

            # Clear quarantine ONLY when ALL pending Stage-2 jobs for `(cid, p5)` have finished!
            pk = (cid, p5)
            rem_p = self._s2_pending_prefix_cnt.get(pk, 1) - 1
            if rem_p <= 0:
                self._s2_pending_prefix_cnt.pop(pk, None)
                self.caches.t2_clear_quarantine(cid, p5)
                self.caches.t1_quarantine_clear_key(cid, p5)
            else:
                self._s2_pending_prefix_cnt[pk] = rem_p

            from_cad = bool(src_mask & SRC_R_DT)
            from_shadow = bool(src_mask & SRC_SHADOW_ADMIT)

            if is_anom == 0:
                self._id_traj_confirm.pop(cid, None)
                self._id_traj_guard_until_ns.pop(cid, None)
                if not from_cad:
                    self.caches.t2_insert_allow(cid, p8, done_t + self.ccfg.allow_ttl_ns, seq, 64, done_t)
                if not from_shadow:
                    if reason == "S2_REANCHOR_ALLOW" and self.l2 is not None:
                        sl = self.l1.id_to_slot.get(cid, -1)
                        if sl >= 0:
                            for _ in range(4):
                                self._seq_offset += 1
                                self.l2.t2_commit_and_precompute(
                                    self.caches, sl, seq + self._seq_offset, done_t, p8
                                )
                        self.stage2.commit_live_benign(cid, done_t, p8)
                    else:
                        self._commit_benign_state(cid, seq, done_t, p8)
            else:
                # Shadow-admission jobs require high-confidence anomaly (e.g. S2_DOMAIN_VIOL = -0.50)
                # to admit into Cache2_BLOCK_FULL, preventing marginal iForest_8B FPs from blocking!
                s2_thr = -0.25 if from_shadow else self.ccfg.tau_block_cache_s2
                if s2_score <= s2_thr:
                    if self.cfg.enable_id_traj_guard and reason == "S2_AR8_TRAJ" and s2_score <= -0.20:
                        id_cnt = self._bump_confirm(self._id_traj_confirm, cid, done_t)
                        if id_cnt >= self.cfg.k_confirm_block:
                            self._id_traj_guard_until_ns[cid] = done_t + self.cfg.id_traj_guard_ttl_ns

                    # Strict suspect-origin contract: NEVER promote pure cadence (R_dt), pure trajectory
                    # (R_L2 / S2_AR8_TRAJ), suffix divergence, or shadow-admit anomalies into BLOCK_PREFIX!
                    prefix_evidence = bool(
                        src_mask & (SRC_L0_STATIC | SRC_UNSEEN_ID | SRC_DOMAIN_EXCL | SRC_R_L1)
                    ) or reason in ("S2_UNSEEN_ID", "S2_DOMAIN_VIOL_PREFIX")
                    forbid_prefix = bool(
                        src_mask & (SRC_R_DT | SRC_R_L2 | SRC_SUFFIX_DIV | SRC_SHADOW_ADMIT)
                    ) or reason in ("S2_AR8_TRAJ", "S2_DOMAIN_VIOL_SUFFIX")

                    if prefix_evidence and not forbid_prefix:
                        cnt = self._bump_confirm(self._prefix_confirm, (cid, p5), done_t)
                        if cnt >= self.cfg.k_confirm_block:
                            self.caches.t2_insert_block_prefix(
                                cid, p5, done_t + self.ccfg.block_prefix_ttl_ns, seq, 32, done_t
                            )
                        else:
                            self.hysteresis_suppressed_promotions += 1
                    else:
                        cnt = self._bump_confirm(self._full_confirm, (cid, p8), done_t)
                        if cnt >= self.cfg.k_confirm_block:
                            self.caches.t2_insert_block_full(
                                cid, p8, done_t + self.ccfg.block_full_ttl_ns, seq, 32, done_t
                            )
                        else:
                            self.hysteresis_suppressed_promotions += 1

    def _stage2_queue_full(self) -> bool:
        return len(self._s2_heap) >= self.ccfg.stage2_q_max

    def _enqueue_stage2(
        self,
        ts_ns: int,
        seq: int,
        cid: int,
        p8: bytes,
        src_mask: int,
        g_eff: int,
    ) -> bool:
        key_full = (cid, p8)
        if key_full in self._s2_pending_keys:
            return True
        if self._stage2_queue_full():
            self.stage2_queue_drops += 1
            return False
        if self.override_s2_fn is not None:
            is_anom, s2_score, reason = self.override_s2_fn(cid, p8, ts_ns, g_eff)
        else:
            is_anom, s2_score, reason = self.stage2.eval_one(cid, p8, ts_ns=ts_ns, g_eff=g_eff)
        self._s2_pending_keys.add(key_full)
        pk = (cid, p8[:5])
        self._s2_pending_prefix_cnt[pk] = self._s2_pending_prefix_cnt.get(pk, 0) + 1
        self.stage2_dispatches += 1
        if src_mask & SRC_SHADOW_ADMIT:
            self.stage2_shadow_dispatches += 1
        heapq.heappush(
            self._s2_heap,
            (
                ts_ns + self.ccfg.stage2_sim_latency_ns,
                seq,
                cid,
                p8,
                int(src_mask),
                int(is_anom),
                float(s2_score),
                reason,
            ),
        )
        return True

    def on_phase_a(self, info: PhaseAInfo) -> Optional[PhaseOutcome]:
        ra = self.l1.eval_phase_a(self.caches, info.can_id, info.ts_ns)
        self._ra = ra
        if ra.id_action_zone == L1_ZONE_HARD:
            return PhaseOutcome(Decision.BLOCK_D4, exec_ns=100, reason="L1_PROVISIONED_UNSEEN_ID")
        return None

    def on_phase_b1(self, info: PhaseB1Info) -> PhaseOutcome:
        self._cur_allow_hit = False
        self._cur_expected_suffix = 0
        self._cur_src_mask = SRC_NONE
        self._cur_in_quarantine = False
        self._cur_suffix_diverged = False

        cid = info.can_id
        p5 = info.prefix_5
        now = info.ts_ns
        ra = self._ra or self.l1.eval_phase_a(self.caches, cid, now)
        self._cur_g_eff = int(ra.g_eff)

        # 1. Negative prefix cache (Fail-Closed on hit OR Seqlock read contention!)
        r_bp = self.caches.lookup_block_prefix(cid, p5, now)
        if r_bp.hit:
            self.block_prefix_hits += 1
            return PhaseOutcome(Decision.BLOCK_D4, exec_ns=200, reason="CACHE2_BLOCK_PREFIX")
        if r_bp.contended:
            self.contended_fail_closed += 1
            return PhaseOutcome(Decision.BLOCK_D4, exec_ns=200, reason="CACHE2_BLOCK_PREFIX_CONTENDED_FC")

        # 2. Cadence Guard R_dt BEFORE Cache2_ALLOW
        if ra.cadence_zone == L1_ZONE_HARD:
            self.l1_dt_hard_blocks += 1
            self._cur_src_mask |= SRC_R_DT
            return PhaseOutcome(Decision.BLOCK_D4, exec_ns=self.cfg.sim_exec_l1_ns, reason="L1_DT_HARD")

        if ra.cadence_zone == L1_ZONE_SOFT:
            self._cur_src_mask |= SRC_R_DT
            if self._stage2_queue_full():
                self.stage2_queue_drops += 1
                return PhaseOutcome(Decision.BLOCK_D4, exec_ns=self.cfg.sim_exec_l1_ns, reason="L1_DT_QFULL")
            return PhaseOutcome(Decision.SOFT_SUSPECT, exec_ns=self.cfg.sim_exec_l1_ns, reason="L1_DT_SOFT")

        # 3. Quarantine check (PENDING_SUFFIX_AUDIT; Fail-Closed/inspect on contention!)
        in_local_q = self.caches.t1_quarantine_check(cid, p5, now)
        r_c1 = self.caches.lookup_quarantine(cid, p5, now)
        if in_local_q or r_c1.contended or (r_c1.hit and r_c1.state_code == IPS_C1_PENDING_SUFFIX):
            self.quarantine_hits += 1
            self._cur_in_quarantine = True
            self._cur_src_mask |= SRC_SUFFIX_DIV
            if self.ccfg.strict_quarantine_block or self._stage2_queue_full():
                if self._stage2_queue_full():
                    self.stage2_queue_drops += 1
                return PhaseOutcome(Decision.BLOCK_D4, exec_ns=250, reason="QUAR_FAIL_CLOSED")
            return PhaseOutcome(Decision.SOFT_SUSPECT, exec_ns=250, reason="QUAR_OBSERVE")

        # 4. Evaluate Level 2 causal residual on `active_mask` bytes + Phase-Invariant Domain Guard
        #    on excluded (`~active_mask`: MUX / SWITCH / NOISY) prefix bytes so NO byte goes unmonitored!
        z_temp = L1_ZONE_SAFE
        used_l2 = False
        if self.l2 is not None and ra.slot >= 0 and ra.slot in self.l2.trained_slots:
            rb2 = self.l2.eval_phase_b1(self.caches, ra.slot, ra.g_eff, p5)
            if rb2.ready:
                used_l2 = True
                if rb2.l2_zone >= L2_ZONE_SOFT:
                    z_temp = L1_ZONE_SOFT
                    self._cur_src_mask |= SRC_R_L2
                    self.l2_soft_triggers += 1

        if not used_l2:
            rb1 = self.l1.eval_phase_b1(self.caches, ra.slot, ra.g_eff, p5)
            if rb1.warmed_up and rb1.l1_zone >= L1_ZONE_SOFT:
                z_temp = L1_ZONE_SOFT
                self._cur_src_mask |= SRC_R_L1
        elif z_temp == L1_ZONE_SAFE:
            am, _ = self.l2.id_masks.get(ra.slot, (0xFF, 0x00))
            if (am & 0x1F) != 0x1F:
                lo_b = self.stage2.per_id_min_b.get(cid)
                if lo_b is not None:
                    hi_b = self.stage2.per_id_max_b[cid]
                    for kb in range(5):
                        if not ((am >> kb) & 1):
                            v = p5[kb]
                            if v < lo_b[kb] or v > hi_b[kb]:
                                z_temp = L1_ZONE_SOFT
                                self._cur_src_mask |= SRC_DOMAIN_EXCL
                                break

        # Short-TTL Stage-2-confirmed per-ID trajectory guard (blocks variable-prefix in-range ramps!)
        if z_temp == L1_ZONE_SOFT and self.cfg.enable_id_traj_guard:
            guard_until = self._id_traj_guard_until_ns.get(cid, -1)
            if now <= guard_until:
                self.id_traj_guard_blocks += 1
                return PhaseOutcome(
                    Decision.BLOCK_D4,
                    exec_ns=self.cfg.sim_exec_l1_ns + self.cfg.sim_exec_l2_b1_ns,
                    reason="L2_CONFIRMED_TRAJ_GUARD",
                )

        # 5. Positive Cache2_ALLOW (only if cadence SAFE and trajectory SAFE!)
        if z_temp == L1_ZONE_SAFE:
            r_al = self.caches.lookup_allow(cid, p5, now)
            if r_al.hit:
                self.allow_hits += 1
                self._cur_allow_hit = True
                self._cur_expected_suffix = int(r_al.suffix_u24)
                return PhaseOutcome(Decision.ALLOW, exec_ns=200, reason="CACHE2_ALLOW_D7_AUDIT")

        # 6. Level 0 (`QuantIsolationForest 5F`) + Orthogonal Fusion
        b = self._buf5
        b[0], b[1], b[2], b[3], b[4] = p5[0], p5[1], p5[2], p5[3], p5[4]
        d_q8 = int(self.q0._lib.quant_iforest_depth_sum_q8_one(self.q0._handle, self._buf5_ptr))
        if d_q8 < self.art.tau_l0_hard_q8:
            z0 = L1_ZONE_HARD
            self._cur_src_mask |= SRC_L0_STATIC
        elif d_q8 < self.art.tau_l0_safe_q8:
            z0 = L1_ZONE_SOFT
            self._cur_src_mask |= SRC_L0_STATIC
        else:
            z0 = L1_ZONE_SAFE

        z_unseen = int(ra.id_action_zone)
        if z_unseen >= L1_ZONE_SOFT:
            self._cur_src_mask |= SRC_UNSEEN_ID

        exec_ns = self._sample_d4_ns() + self.cfg.sim_exec_l1_ns + (self.cfg.sim_exec_l2_b1_ns if used_l2 else 0)
        z_max = max(z0, z_temp, z_unseen)

        if z_max == L1_ZONE_HARD:
            self.l0_hard_blocks += 1
            return PhaseOutcome(Decision.BLOCK_D4, exec_ns=exec_ns, reason="L0_HARD")

        if z_max == L1_ZONE_SOFT:
            if self._stage2_queue_full():
                self.stage2_queue_drops += 1
                return PhaseOutcome(Decision.BLOCK_D4, exec_ns=exec_ns, reason="S2_QFULL_FAIL_CLOSED", stage2_queue_drop=True)
            return PhaseOutcome(Decision.SOFT_SUSPECT, exec_ns=exec_ns, reason="MARCO2_SOFT_SUSPECT")

        return PhaseOutcome(Decision.ALLOW, exec_ns=exec_ns, reason="MARCO2_ALLOW")

    def on_phase_b2(self, info: PhaseB2Info) -> PhaseOutcome:
        cid = info.can_id
        p8 = info.payload_8
        now = info.ts_ns
        seq = info.frame_seq + self._seq_offset

        r_bf = self.caches.lookup_block_full(cid, p8, now)
        if r_bf.hit:
            self.block_full_hits += 1
            return PhaseOutcome(Decision.BLOCK_D7, exec_ns=self.ccfg.sim_exec_d7_ns, reason="CACHE2_BLOCK_FULL_75B")
        if r_bf.contended:
            self.contended_fail_closed += 1
            return PhaseOutcome(Decision.BLOCK_D7, exec_ns=self.ccfg.sim_exec_d7_ns, reason="CACHE2_BLOCK_FULL_CONTENDED_FC")

        if self._cur_allow_hit:
            rx_suf = (p8[5] << 16) | (p8[6] << 8) | p8[7]
            if rx_suf != self._cur_expected_suffix:
                self._cur_suffix_diverged = True
                self._cur_src_mask |= SRC_SUFFIX_DIV
                self.caches.t1_quarantine_add(cid, p8[:5], now + self.ccfg.quarantine_ttl_ns)
                self.caches.t2_revoke_allow(cid, p8[:5])
                self.caches.t2_set_quarantine(
                    cid, p8[:5], IPS_C1_PENDING_SUFFIX, now + self.ccfg.quarantine_ttl_ns, seq, now
                )
                if self._stage2_queue_full():
                    self.stage2_queue_drops += 1
                    return PhaseOutcome(
                        Decision.BLOCK_D7,
                        exec_ns=self.ccfg.sim_exec_d7_ns,
                        reason="SUFFIX_DIV_QFULL_FAIL_CLOSED",
                        suffix_divergence=True,
                        stage2_queue_drop=True,
                    )
                return PhaseOutcome(
                    Decision.SOFT_SUSPECT,
                    exec_ns=self.ccfg.sim_exec_d7_ns,
                    reason="SUFFIX_DIV_S2",
                    suffix_divergence=True,
                )

        if self._cur_in_quarantine and self._stage2_queue_full():
            self.stage2_queue_drops += 1
            return PhaseOutcome(Decision.BLOCK_D7, exec_ns=self.ccfg.sim_exec_d7_ns, reason="QUAR_D7_FAIL_CLOSED")

        return PhaseOutcome(Decision.ALLOW, exec_ns=self.ccfg.sim_exec_d7_ns)

    def on_phase_c_eof(self, info: PhaseB2Info, final_decision: Decision) -> None:
        cid = info.can_id
        p8 = info.payload_8
        now = info.ts_ns
        seq = info.frame_seq + self._seq_offset

        if (
            self._cur_suffix_diverged
            or self._cur_in_quarantine
            or info.b1_decision == Decision.SOFT_SUSPECT
        ):
            self._enqueue_stage2(
                ts_ns=now,
                seq=seq,
                cid=cid,
                p8=p8,
                src_mask=self._cur_src_mask,
                g_eff=self._cur_g_eff,
            )
            return

        self._commit_benign_state(cid, seq, now, p8)

        # Best-effort Stage-2-validated shadow admission into Cache2_ALLOW for clean misses
        if (
            self.enable_shadow_allow_admission
            and not self._cur_allow_hit
            and info.b1_decision == Decision.ALLOW
            and len(self._s2_heap) < (self.ccfg.stage2_q_max // 2)
        ):
            self._enqueue_stage2(
                ts_ns=now,
                seq=seq,
                cid=cid,
                p8=p8,
                src_mask=SRC_SHADOW_ADMIT,
                g_eff=self._cur_g_eff,
            )

    def on_wire_abort(self, frame_seq: int, ts_ns: int, can_id: int, aborted_at: str) -> None:
        pass

    def get_policy_counters(self) -> Dict[str, int]:
        return {
            "stage2_dispatches": self.stage2_dispatches,
            "stage2_shadow_dispatches": self.stage2_shadow_dispatches,
            "stage2_queue_drops": self.stage2_queue_drops,
            "late_s2_state_skips": self.late_s2_state_skips,
            "allow_hits": self.allow_hits,
            "block_prefix_hits": self.block_prefix_hits,
            "block_full_hits": self.block_full_hits,
            "quarantine_hits": self.quarantine_hits,
            "contended_fail_closed": self.contended_fail_closed,
            "id_traj_guard_blocks": self.id_traj_guard_blocks,
            "l2_soft_triggers": self.l2_soft_triggers,
            "l1_dt_hard_blocks": self.l1_dt_hard_blocks,
            "l0_hard_blocks": self.l0_hard_blocks,
            "hysteresis_suppressed_promotions": self.hysteresis_suppressed_promotions,
        }
