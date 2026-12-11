#!/usr/bin/env python3
"""Deterministic Unit Tests for Step 2c (`Stage2TemporalHybrid`, Hysteresis `k_confirm`,
Short-TTL Trajectory Guard for In-Range Ramps, and Anti-Latch-Up Self-Healing).

Usage:
    /home/bruno/venvs/cin0114_venv/bin/python v2/test_step2c_level2_policy.py
"""

from __future__ import annotations

import os
import sys
import unittest
from typing import List, Tuple

import numpy as np

V2_DIR = os.path.dirname(os.path.abspath(__file__))
if V2_DIR not in sys.path:
    sys.path.insert(0, V2_DIR)

from datasets_chrono import CanTrace, ChronoSplit, compute_attack_episodes
from level1_temporal import L1_MODE_OPEN_PNP, fit_and_calibrate_level0_level1
from level2_policy import (
    Marco2Config,
    Marco2IntegratedPolicy,
    Stage2TemporalHybrid,
    calibrate_level2_on_bloco2,
)
from level2_predictor import fit_level2_ar4
from sim_can_v2 import SimConfigV2, run_can_simulation_v2


def _build_synthetic_smooth_split() -> ChronoSplit:
    """Create a strictly chronological smooth sinusoidal CAN trace (10 ms period) for deterministic tests."""
    n_tr, n_cal, n_te = 600, 200, 120
    n_tot = n_tr + n_cal + n_te
    ts = np.arange(n_tot, dtype=np.int64) * 10_000_000  # 10 ms period
    cid = np.full(n_tot, 0x100, dtype=np.uint16)
    pay = np.zeros((n_tot, 8), dtype=np.uint8)
    # Smooth signal in D1: 100 + 40 * sin(2*pi*t/80) -> range [60..140], max step ~3
    sig = np.rint(100.0 + 40.0 * np.sin(2.0 * np.pi * np.arange(n_tot) / 80.0)).astype(np.uint8)
    pay[:, 0] = 0x10
    pay[:, 1] = sig
    pay[:, 2] = 0x20
    lbl = np.zeros(n_tot, dtype=np.uint8)
    grp = np.zeros(n_tot, dtype=np.int32)
    full = CanTrace("synth_smooth", ts, cid, pay, lbl, grp)
    sp = ChronoSplit(
        "synth_smooth",
        train=full.slice(0, n_tr, "_tr"),
        cal=full.slice(n_tr, n_tr + n_cal, "_cal"),
        test=full.slice(n_tr + n_cal, n_tot, "_te"),
    )
    sp.verify_no_leakage()
    return sp


class TestStep2cLevel2Policy(unittest.TestCase):
    def test_hysteresis_k2_suppresses_isolated_s2_fp_zero_bus_off(self) -> None:
        """A single isolated Stage-2 FP with k_confirm=2 MUST NOT poison Cache2_BLOCK_PREFIX."""
        sp = _build_synthetic_smooth_split()
        art = fit_and_calibrate_level0_level1(sp, id_mode=L1_MODE_OPEN_PNP, n_estimators=40, max_samples=128)
        l2_eng, sr = fit_level2_ar4(sp.train, art.l1_engine.id_to_slot, quantize_i16=False)
        calibrate_level2_on_bloco2(sp, art, l2_eng, sr)
        s2 = Stage2TemporalHybrid(sp, art.l1_engine.id_to_slot)

        # Inject a single benign spike at frame 20 (same payload repeated 5 ms later? No, normal smooth trace!)
        # Force override_s2_fn to emit ONE spurious FP on the 1st S2 call, then ALLOW on all others.
        calls = {"n": 0}

        def _one_fp_s2(cid: int, p8: bytes, ts_ns: int, g_eff: int) -> Tuple[int, float, str]:
            calls["n"] += 1
            if calls["n"] == 1:
                return 1, -0.30, "SPURIOUS_FP"
            return 0, +0.20, "S2_ALLOW"

        # Perturb one benign frame slightly to trigger SOFT_SUSPECT once
        test_copy = sp.test.slice(0, len(sp.test))
        test_copy.payload[20, 1] = np.uint8(140)  # Large benign jump -> triggers R_L2 SOFT

        pol = Marco2IntegratedPolicy(
            art,
            stage2=s2,
            l2_eng=l2_eng,
            cfg=Marco2Config(k_confirm_block=2),
            override_s2_fn=_one_fp_s2,
        )
        pol.warmup_from_trace(sp.cal.can_id[-50:], sp.cal.ts_ns[-50:], sp.cal.payload[-50:])
        m = run_can_simulation_v2(test_copy, pol, SimConfigV2(name="hyst_k2"))

        self.assertEqual(m.bus_off_events, 0, "Single isolated S2 FP must NOT cause Bus-Off under k_confirm=2")
        self.assertEqual(pol.block_prefix_hits, 0)
        self.assertGreaterEqual(pol.hysteresis_suppressed_promotions, 1)

    def test_stage2_temporal_and_traj_guard_catch_in_range_ramp_and_self_heal(self) -> None:
        """Variable-prefix in-range ramp (R_dt==0, inside [60..140]) is blocked pre-EOF, then self-heals."""
        sp = _build_synthetic_smooth_split()
        art = fit_and_calibrate_level0_level1(sp, id_mode=L1_MODE_OPEN_PNP, n_estimators=40, max_samples=128)
        l2_eng, sr = fit_level2_ar4(sp.train, art.l1_engine.id_to_slot, quantize_i16=False)
        calibrate_level2_on_bloco2(sp, art, l2_eng, sr)
        s2 = Stage2TemporalHybrid(sp, art.l1_engine.id_to_slot)

        # Build test trace with an in-range variable-prefix ramp at frames 20..39 (20 frames)
        # Normal value at frame 20 is ~100; ramp jumps to 65, 70, 75, ... (strictly inside [60..140]!)
        t_pay = sp.test.payload.copy()
        t_lbl = np.zeros(len(sp.test), dtype=np.uint8)
        for j in range(20):
            idx = 20 + j
            t_pay[idx, 1] = np.uint8(62 + (j * 4) % 75)  # Always strictly inside [60..140], changing every frame!
            t_lbl[idx] = 1
        t_grp = compute_attack_episodes(sp.test.ts_ns, t_lbl)
        atk_trace = CanTrace("synth_ramp", sp.test.ts_ns, sp.test.can_id, t_pay, t_lbl, t_grp)

        pol = Marco2IntegratedPolicy(
            art,
            stage2=s2,
            l2_eng=l2_eng,
            cfg=Marco2Config(k_confirm_block=2, id_traj_guard_ttl_ns=50_000_000, enable_id_traj_guard=True),
        )
        pol.warmup_from_trace(sp.cal.can_id[-50:], sp.cal.ts_ns[-50:], sp.cal.payload[-50:])
        m = run_can_simulation_v2(
            atk_trace, pol, SimConfigV2(name="ramp_catch", separate_attacker_ecu=True)
        )

        # Stage2_Temporal + Short-TTL Trajectory Guard MUST catch the variable-prefix in-range ramp!
        self.assertGreater(m.subsequent_burst_prevention_rate, 0.70, f"Expected >70% ramp prevention, got {m.subsequent_burst_prevention_rate}")
        self.assertGreater(pol.id_traj_guard_blocks, 0)
        # Benign traffic after attack self-heals cleanly (at most 1 transient cooldown at boundary,
        # zero latch-up, delivering >= 90/100 benign frames cleanly!)
        self.assertLessEqual(m.benign_ecu_bus_off_events, 1)
        self.assertGreaterEqual(m.benign_delivered_total, 90)


if __name__ == "__main__":
    unittest.main(verbosity=2)
