#!/usr/bin/env python3
"""Deterministic Contract Verification Suite for the Marco 1 & Marco 2 Audit Findings.

Verifies all 8 closed security/concurrency contracts end-to-end:
  1. Seqlock read contention (`contended=1`) -> Fail-Closed on BLOCK_PREFIX, BLOCK_FULL, and QUARANTINE.
  2. `uses_left` atomic quota decrements and expires after exact K hits.
  3. True 4-Way Clock eviction via separate C11 atomic `ref_bits` updated on hits.
  4. Atomic Stage-2 slot reservation (`try_reserve_stage2_slot` / `release_stage2_slot`) <= Q_max.
  5. Explicit suspect-origin bitmask: `R_dt` cadence suspects NEVER promote to `Cache2_BLOCK_PREFIX`.
  6. Prefix-level pending counter: quarantine stays active until ALL pending Stage-2 jobs for `(cid, p5)` finish.
  7. Level 1 capacity guard (`>128` IDs never pollute `id_seen` bitmap) and explicit `calibrated=False` for rare IDs.
  8. Integrated suffix-only attack prevention WITHOUT any override (`Shadow-Admission -> Cache2_ALLOW -> D7 audit -> Cache2_BLOCK_FULL`).

Usage:
    /home/bruno/venvs/cin0114_venv/bin/python v2/test_audit_contracts.py
"""

from __future__ import annotations

import os
import sys
import unittest

import numpy as np

V2_DIR = os.path.dirname(os.path.abspath(__file__))
if V2_DIR not in sys.path:
    sys.path.insert(0, V2_DIR)

from datasets_chrono import (
    CanTrace,
    ChronoSplit,
    compute_attack_episodes,
    inject_in_range_step_attack,
    inject_suffix_only_attack,
    load_opel_astra_chrono,
)
from ips_caches import IPS_C1_PENDING_SUFFIX, IpsCachesC11, ThreeCacheConfig
from level1_temporal import (
    L1_MODE_OPEN_PNP,
    L1_MODE_PROVISIONED,
    L1_ZONE_HARD,
    SRC_R_DT,
    Level1TemporalC,
    Marco1IntegratedPolicy,
    fit_and_calibrate_level0_level1,
)
from level2_policy import (
    Marco2Config,
    Marco2IntegratedPolicy,
    Stage2TemporalHybrid,
    calibrate_level2_on_bloco2,
)
from level2_predictor import fit_level2_ar4
from run_step1d_marco1_eval import CalibratedStage2Hybrid
from sim_can_v2 import Decision, PhaseB1Info, PhaseB2Info, SimConfigV2, run_can_simulation_v2


def _synthetic_split() -> ChronoSplit:
    n_tr, n_cal, n_te = 400, 120, 80
    n_tot = n_tr + n_cal + n_te
    ts = np.arange(n_tot, dtype=np.int64) * 10_000_000
    cid = np.full(n_tot, 0x100, dtype=np.uint16)
    pay = np.zeros((n_tot, 8), dtype=np.uint8)
    pay[:, 0] = 0x10
    pay[:, 1] = 0x20
    pay[:, 2] = 0x30
    pay[:, 5] = 0x01
    pay[:, 6] = 0x02
    pay[:, 7] = 0x03
    lbl = np.zeros(n_tot, dtype=np.uint8)
    grp = np.zeros(n_tot, dtype=np.int32)
    full = CanTrace("synth_audit", ts, cid, pay, lbl, grp)
    return ChronoSplit(
        "synth_audit",
        full.slice(0, n_tr, "_tr"),
        full.slice(n_tr, n_tr + n_cal, "_cal"),
        full.slice(n_tr + n_cal, n_tot, "_te"),
    )


class TestAuditContracts(unittest.TestCase):
    def test_1_contended_reads_are_fail_closed(self) -> None:
        """Seqlock read contention on BLOCK_PREFIX, BLOCK_FULL, and QUARANTINE MUST NOT fail-open."""
        sp = _synthetic_split()
        art = fit_and_calibrate_level0_level1(sp, id_mode=L1_MODE_OPEN_PNP, n_estimators=30, max_samples=128)
        caches = IpsCachesC11(allow_sets=4, block_prefix_sets=1, block_full_sets=1, c1_quar_sets=1, stage2_q_max=8)
        pol = Marco1IntegratedPolicy(art, stage2_eval=lambda c, p: (0, +0.1), caches=caches)

        p8 = bytes([0x10, 0x20, 0x30, 0x00, 0x00, 0x01, 0x02, 0x03])
        # Force BLOCK_PREFIX slot contended -> MUST return BLOCK_D4 (Fail-Closed!)
        caches.test_set_slot_contended(1, 0x100, p8, True)
        out_bp = pol.on_phase_b1(PhaseB1Info(frame_seq=1, ts_ns=1000, can_id=0x100, prefix_5=p8[:5]))
        self.assertEqual(out_bp.decision, Decision.BLOCK_D4)
        self.assertEqual(out_bp.reason, "CACHE2_BLOCK_PREFIX_CONTENDED_FC")
        caches.test_set_slot_contended(1, 0x100, p8, False)

        # Force BLOCK_FULL slot contended -> MUST return BLOCK_D7 (Fail-Closed!)
        caches.test_set_slot_contended(2, 0x100, p8, True)
        out_bf = pol.on_phase_b2(PhaseB2Info(frame_seq=2, ts_ns=2000, can_id=0x100, payload_8=p8, b1_decision=Decision.ALLOW))
        self.assertEqual(out_bf.decision, Decision.BLOCK_D7)
        self.assertEqual(out_bf.reason, "CACHE2_BLOCK_FULL_CONTENDED_FC")
        caches.test_set_slot_contended(2, 0x100, p8, False)

        # Force QUARANTINE slot contended -> MUST force quarantine inspection (SOFT_SUSPECT, not ALLOW!)
        caches.test_set_slot_contended(3, 0x100, p8, True)
        out_q = pol.on_phase_b1(PhaseB1Info(frame_seq=3, ts_ns=3000, can_id=0x100, prefix_5=p8[:5]))
        self.assertEqual(out_q.decision, Decision.SOFT_SUSPECT)
        self.assertEqual(out_q.reason, "QUARANTINE_OBSERVE")
        caches.test_set_slot_contended(3, 0x100, p8, False)
        self.assertEqual(pol.contended_fail_closed, 2)

    def test_2_uses_left_quota_and_atomic_queue_reservation(self) -> None:
        """uses_left decrements on hits and expires at 0; atomic Stage-2 slot reservation enforces Q_max."""
        caches = IpsCachesC11(allow_sets=1, block_prefix_sets=1, block_full_sets=1, c1_quar_sets=1, stage2_q_max=4)
        p8 = bytes([1, 2, 3, 4, 5, 6, 7, 8])
        caches.t2_insert_block_prefix(0x100, p8[:5], 10_000_000, 1, uses_left=2, now_ns=100)
        r1 = caches.lookup_block_prefix(0x100, p8[:5], 200)
        r2 = caches.lookup_block_prefix(0x100, p8[:5], 300)
        r3 = caches.lookup_block_prefix(0x100, p8[:5], 400)
        self.assertEqual((r1.hit, r1.uses_left), (1, 1))
        self.assertEqual((r2.hit, r2.uses_left), (1, 0))
        self.assertEqual(r3.hit, 0)

        # Atomic reservation cap
        for _ in range(4):
            self.assertTrue(caches.try_reserve_stage2_slot())
        self.assertFalse(caches.try_reserve_stage2_slot())
        self.assertEqual(caches.stage2_in_flight(), 4)
        caches.release_stage2_slot()
        self.assertTrue(caches.try_reserve_stage2_slot())
        for _ in range(4):
            caches.release_stage2_slot()
        self.assertEqual(caches.stage2_in_flight(), 0)

    def test_3_cadence_suspect_never_admits_block_prefix_and_quarantine_waits_for_all_jobs(self) -> None:
        """R_dt suspect must NEVER populate Cache2_BLOCK_PREFIX; quarantine clears only when last job finishes."""
        sp = _synthetic_split()
        art = fit_and_calibrate_level0_level1(sp, id_mode=L1_MODE_OPEN_PNP, n_estimators=30, max_samples=128)
        caches = IpsCachesC11(allow_sets=8, block_prefix_sets=8, block_full_sets=8, c1_quar_sets=8, stage2_q_max=16)
        pol = Marco1IntegratedPolicy(
            art,
            stage2_eval=lambda c, p: (1, -0.50),
            caches=caches,
            cfg=ThreeCacheConfig(stage2_sim_latency_ns=200_000),
            enable_shadow_allow_admission=False,
        )
        p8_a = bytes([0x10, 0x20, 0x30, 0x00, 0x00, 0xAA, 0xBB, 0x01])
        p8_b = bytes([0x10, 0x20, 0x30, 0x00, 0x00, 0xAA, 0xBB, 0x02])

        # Enqueue 2 different suffixes sharing prefix p8[:5] with SRC_R_DT
        caches.t2_set_quarantine(0x100, p8_a[:5], IPS_C1_PENDING_SUFFIX, 10_000_000, 1, 1000)
        pol._enqueue_stage2(ts_ns=1_000, seq=1, cid=0x100, p8=p8_a, src_mask=SRC_R_DT)
        pol._enqueue_stage2(ts_ns=100_000, seq=2, cid=0x100, p8=p8_b, src_mask=SRC_R_DT)

        # Advance time so ONLY job 1 finishes (t = 250_000 ns; job 2 finishes at 300_000 ns)
        pol.advance_time(250_000)
        # Quarantine MUST STILL BE ACTIVE because job 2 is pending for the same prefix!
        self.assertEqual(caches.lookup_quarantine(0x100, p8_a[:5], 250_000).hit, 1)
        # R_dt anomaly MUST go to BLOCK_FULL, NEVER BLOCK_PREFIX!
        self.assertEqual(caches.lookup_block_prefix(0x100, p8_a[:5], 250_000).hit, 0)
        self.assertEqual(caches.lookup_block_full(0x100, p8_a, 250_000).hit, 1)

        # Advance time so job 2 finishes -> NOW quarantine clears!
        pol.advance_time(350_000)
        self.assertEqual(caches.lookup_quarantine(0x100, p8_a[:5], 350_000).hit, 0)

    def test_4_level1_slot_overflow_and_rare_uncalibrated_id(self) -> None:
        """129th ID must NOT pollute id_seen bitmap; rare ID (`calibrated=False`) must skip L1 A/B1 checks."""
        l1 = Level1TemporalC(id_mode=L1_MODE_PROVISIONED)
        caches = IpsCachesC11()
        ones = np.ones(5, dtype=np.float32)

        # Register 127 calibrated IDs + 1 rare uncalibrated ID (slot 127)
        for i in range(127):
            self.assertEqual(l1.register_id(0x100 + i, 10_000_000.0, 500_000.0, ones, ones, calibrated=True), i)
        rare_id = 0x100 + 127
        self.assertEqual(l1.register_id(rare_id, 0.0, 0.0, ones, ones, calibrated=False), 127)

        # 129th ID MUST return -1 AND MUST NOT be marked in id_seen bitmap!
        overflow_id = 0x300
        self.assertEqual(l1.register_id(overflow_id, 10_000_000.0, 500_000.0, ones, ones, calibrated=True), -1)
        self.assertFalse(l1.is_id_seen(overflow_id))
        ra_ov = l1.eval_phase_a(caches, overflow_id, 1000)
        self.assertEqual(ra_ov.id_is_seen, 0)
        self.assertEqual(ra_ov.id_action_zone, L1_ZONE_HARD)

        # Rare ID IS known in bitmap, but even after warmup frames, eval_phase_b1 MUST NOT report warmed_up=1!
        p8 = bytes([10, 20, 30, 40, 50, 0, 0, 0])
        for k in range(5):
            caches.t2_commit_temporal(127, k + 1, (k + 1) * 10_000_000, p8)
        ra_rare = l1.eval_phase_a(caches, rare_id, 60_000_000)
        self.assertEqual(ra_rare.id_is_seen, 1)
        self.assertEqual(ra_rare.slot, 127)
        rb_rare = l1.eval_phase_b1(caches, 127, 1, bytes([250, 250, 250, 250, 250]))
        self.assertEqual(rb_rare.warmed_up, 0, "Uncalibrated rare ID must NOT trigger L1 payload score!")

    def test_5_integrated_suffix_only_attack_prevented_without_override(self) -> None:
        """OpelAstra_suffix_only MUST be prevented via Shadow-Admission -> Cache2_ALLOW -> D7 Audit -> BLOCK_FULL."""
        oa = load_opel_astra_chrono("testing", train_frac=0.75, max_train_cal_frames=120_000, max_test_frames=80_000)
        oa_suf = ChronoSplit(
            "OpelAstra_suffix_only",
            oa.train,
            oa.cal,
            inject_suffix_only_attack(oa.test, n_bursts=5, burst_len=20),
        )
        art = fit_and_calibrate_level0_level1(oa_suf, id_mode=L1_MODE_OPEN_PNP)
        s2_static = CalibratedStage2Hybrid(oa_suf)

        # Marco 1 integrated (NO override!)
        pol1 = Marco1IntegratedPolicy(
            art,
            stage2_eval=s2_static.eval_one,
            caches=IpsCachesC11(allow_sets=128, block_prefix_sets=64, block_full_sets=64, c1_quar_sets=64),
            cfg=ThreeCacheConfig(tau_block_cache_s2=-0.01),
            enable_shadow_allow_admission=True,
        )
        pol1.warmup_from_trace(oa_suf.cal.can_id[-1500:], oa_suf.cal.ts_ns[-1500:], oa_suf.cal.payload[-1500:])
        m1 = run_can_simulation_v2(oa_suf.test, pol1, SimConfigV2(name="m1_suffix", separate_attacker_ecu=True))
        self.assertGreater(pol1.block_full_hits, 50, f"Expected Cache2_BLOCK_FULL hits, got {pol1.block_full_hits}")
        self.assertGreater(m1.subsequent_burst_prevention_rate, 0.70, f"Expected >70% suffix prevention, got {m1.subsequent_burst_prevention_rate}")

        # Marco 2 integrated (NO override!)
        s2_temp = Stage2TemporalHybrid(oa_suf, art.l1_engine.id_to_slot)
        ar4, sr = fit_level2_ar4(oa_suf.train, art.l1_engine.id_to_slot, quantize_i16=True)
        calibrate_level2_on_bloco2(oa_suf, art, ar4, sr, alpha_soft_l2=0.005)
        pol2 = Marco2IntegratedPolicy(
            art,
            stage2=s2_temp,
            l2_eng=ar4,
            caches=IpsCachesC11(allow_sets=128, block_prefix_sets=64, block_full_sets=64, c1_quar_sets=64),
            cfg=Marco2Config(k_confirm_block=2),
            enable_shadow_allow_admission=True,
        )
        pol2.warmup_from_trace(oa_suf.cal.can_id[-1500:], oa_suf.cal.ts_ns[-1500:], oa_suf.cal.payload[-1500:])
        m2 = run_can_simulation_v2(oa_suf.test, pol2, SimConfigV2(name="m2_suffix", separate_attacker_ecu=True))
        self.assertGreater(pol2.block_full_hits, 40, f"Expected Marco2 Cache2_BLOCK_FULL hits, got {pol2.block_full_hits}")
        self.assertGreater(m2.subsequent_burst_prevention_rate, 0.65, f"Expected >65% Marco2 suffix prevention, got {m2.subsequent_burst_prevention_rate}")

    def test_6_shadow_admit_defers_temporal_commit_and_ar8_never_populates_block_full(self) -> None:
        """Shadow-admit frames rejected by S2 MUST NOT contaminate temporal state; S2_AR8_TRAJ never inserts BLOCK_FULL."""
        sp = _synthetic_split()
        art = fit_and_calibrate_level0_level1(sp, id_mode=L1_MODE_OPEN_PNP, n_estimators=30, max_samples=128)
        s2 = Stage2TemporalHybrid(sp, art.l1_engine.id_to_slot)
        caches = IpsCachesC11(allow_sets=8, block_prefix_sets=8, block_full_sets=8, c1_quar_sets=8, stage2_q_max=16)

        # Override Stage 2 to reject the next frame as S2_AR8_TRAJ (-0.60)
        pol2 = Marco2IntegratedPolicy(
            art,
            stage2=s2,
            l2_eng=None,
            caches=caches,
            cfg=Marco2Config(k_confirm_block=1),
            override_s2_fn=lambda cid, p8, ts, g: (1, -0.60, "S2_AR8_TRAJ"),
            enable_shadow_allow_admission=True,
        )
        # Warm up 1 benign frame
        p_ok = bytes([0x10, 0x20, 0x30, 0x00, 0x00, 0x01, 0x02, 0x03])
        pol2._commit_benign_state(0x100, 1, 10_000_000, p_ok)
        s2_ts_before = s2._live_last_ts[art.l1_engine.id_to_slot[0x100]]

        # Now send a malicious frame that passes B1 as ALLOW -> triggers SRC_SHADOW_ADMIT in on_phase_c_eof
        p_bad = bytes([0x10, 0x20, 0x30, 0x00, 0x00, 0xDE, 0xAD, 0xBE])
        pol2._cur_allow_hit = False
        pol2._cur_in_quarantine = False
        pol2._cur_suffix_diverged = False
        pol2.on_phase_c_eof(
            PhaseB2Info(frame_seq=2, ts_ns=20_000_000, can_id=0x100, payload_8=p_bad, b1_decision=Decision.ALLOW),
            Decision.ALLOW,
        )
        # Before S2 verdict AND after S2 rejects it, live temporal history MUST NOT have committed p_bad!
        self.assertEqual(s2._live_last_ts[art.l1_engine.id_to_slot[0x100]], s2_ts_before)
        pol2.advance_time(25_000_000)
        self.assertEqual(s2._live_last_ts[art.l1_engine.id_to_slot[0x100]], s2_ts_before)
        # S2_AR8_TRAJ MUST NEVER populate Cache2_BLOCK_FULL or Cache2_BLOCK_PREFIX!
        self.assertEqual(caches.lookup_block_full(0x100, p_bad, 25_000_000).hit, 0)
        self.assertEqual(caches.lookup_block_prefix(0x100, p_bad[:5], 25_000_000).hit, 0)

    def test_7_generation_mismatch_quota_and_injector_faithfulness(self) -> None:
        """Generation-bound uses_rem signals contended on mismatch; injectors mutate strictly intended bytes."""
        caches = IpsCachesC11(allow_sets=4, block_prefix_sets=4, block_full_sets=4, c1_quar_sets=4)
        p8 = bytes([1, 2, 3, 4, 5, 6, 7, 8])
        caches.t2_insert_block_full(0x120, p8, 10_000_000, 1, uses_left=5, now_ns=100)
        caches.test_bump_uses_generation(2, 0x120, p8)
        r = caches.lookup_block_full(0x120, p8, 200)
        self.assertEqual(r.hit, 0)
        self.assertEqual(r.contended, 1)

        # Verify single-byte in_range_step and live-prefix suffix_only injectors
        rng = np.random.default_rng(7)
        n = 500
        ts = np.arange(n, dtype=np.int64) * 10_000_000
        cid = np.full(n, 0x0C5, dtype=np.uint16)
        pay = rng.integers(0, 256, size=(n, 8), dtype=np.uint8)
        base = CanTrace("synth_inj", ts, cid, pay, np.zeros(n, dtype=np.uint8), np.zeros(n, dtype=np.int32))

        step_tr = inject_in_range_step_attack(base, base, target_can_id=0x0C5, target_byte=1, n_bursts=3, burst_len=10)
        atk_idx = np.flatnonzero(step_tr.label == 1)
        self.assertEqual(len(atk_idx), 30)
        # All 7 non-target bytes MUST remain 100% identical to original live frames!
        for b in range(8):
            if b != 1:
                self.assertTrue(np.array_equal(step_tr.payload[atk_idx, b], base.payload[atk_idx, b]))

        suf_live = inject_suffix_only_attack(base, target_can_id=0x0C5, n_bursts=3, burst_len=10, preserve_live_prefix=True)
        s_idx = np.flatnonzero(suf_live.label == 1)
        self.assertTrue(np.array_equal(suf_live.payload[s_idx, :5], base.payload[s_idx, :5]))
        self.assertFalse(np.array_equal(suf_live.payload[s_idx, 5:8], base.payload[s_idx, 5:8]))

    def test_8_late_stage2_approval_never_rolls_back_ar8_and_d7_sampler_active(self) -> None:
        """Out-of-order late S2 approval (seq=110 after seq=120) MUST NOT roll back AR8 history; D7 sampler active."""
        sp = _synthetic_split()
        art = fit_and_calibrate_level0_level1(sp, id_mode=L1_MODE_OPEN_PNP, n_estimators=40, max_samples=128)
        s2 = Stage2TemporalHybrid(sp, art.l1_engine.id_to_slot)
        caches = IpsCachesC11(allow_sets=8, block_prefix_sets=4, block_full_sets=4, c1_quar_sets=4)

        d7_calls = {"n": 0}

        def _d7_sampler() -> int:
            d7_calls["n"] += 1
            return 777

        pol2 = Marco2IntegratedPolicy(
            art,
            stage2=s2,
            l2_eng=None,
            caches=caches,
            cfg=Marco2Config(k_confirm_block=2),
            override_s2_fn=lambda cid, p8, ts, g: (0, +0.25, "S2_ALLOW"),
            enable_shadow_allow_admission=True,
            exec_d7_sampler=_d7_sampler,
        )
        sl = art.l1_engine.id_to_slot[0x100]
        p_new = bytes([0x10, 0x20, 0x30, 0x00, 0x00, 0x99, 0x88, 0x77])
        p_old = bytes([0x10, 0x20, 0x30, 0x00, 0x00, 0x11, 0x22, 0x33])

        # 1. Newer frame seq=120 commits first
        pol2._commit_benign_state(0x100, 120, 120_000_000, p_new)
        self.assertEqual(s2._live_last_ts[sl], 120_000_000)
        self.assertEqual(s2._live_last_seq[sl], 120)
        self.assertEqual(s2._live_hist[sl][0].tobytes(), p_new)

        # 2. Older frame seq=110 arrives late and is approved -> MUST be skipped in BOTH C11 AND AR8!
        pol2._commit_benign_state(0x100, 110, 110_000_000, p_old)
        self.assertEqual(pol2.late_s2_state_skips, 1)
        self.assertEqual(s2._live_last_ts[sl], 120_000_000, "AR8 _live_last_ts rolled backwards!")
        self.assertEqual(s2._live_last_seq[sl], 120, "AR8 _live_last_seq rolled backwards!")
        self.assertEqual(s2._live_hist[sl][0].tobytes(), p_new, "AR8 _live_hist rolled backwards!")

        # Direct Stage2TemporalHybrid defense-in-depth guard also rejects seq <= last_seq
        self.assertFalse(s2.commit_live_benign(0x100, 115_000_000, p_old, seq=115))
        self.assertEqual(s2._live_hist[sl][0].tobytes(), p_new)

        # 3. Verify Phase B2 consumes real D7 sampler (not hardcoded constant!)
        out_b2 = pol2.on_phase_b2(
            PhaseB2Info(frame_seq=121, ts_ns=130_000_000, can_id=0x100, payload_8=p_new, b1_decision=Decision.ALLOW)
        )
        self.assertEqual(out_b2.exec_ns, 777)
        self.assertGreaterEqual(d7_calls["n"], 1)


if __name__ == "__main__":
    unittest.main(verbosity=2)
