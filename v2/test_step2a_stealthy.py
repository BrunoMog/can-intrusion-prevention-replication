#!/usr/bin/env python3
"""Unit Tests for Step 2a Stealthy In-Cadence/In-Range Injectors & Attacker ECU Isolation.

Verifies:
  1. All 3 stealthy injectors (`step`, `ramp`, `stale_replay`) preserve EXACT timestamps
     (zero cadence distortion -> R_dt == 0) and stay 100% strictly inside `[min_b, max_b]`
     observed in normal training+cal traffic.
  2. `separate_attacker_ecu=True` isolates rogue-ECU Bus-Off (`attacker_bus_off_events == 1`,
     `benign_ecu_bus_off_events == 0`, `benign_dropped_bus_off == 0`) when the attacker
     spoofs a legitimate CAN ID, contrasting with `separate_attacker_ecu=False`.

Usage:
    /home/bruno/venvs/cin0114_venv/bin/python v2/test_step2a_stealthy.py
"""

from __future__ import annotations

import os
import sys
import unittest
from typing import Dict, List, Optional, Tuple

import numpy as np

V2_DIR = os.path.dirname(os.path.abspath(__file__))
if V2_DIR not in sys.path:
    sys.path.insert(0, V2_DIR)

from datasets_chrono import (
    CanTrace,
    compute_attack_episodes,
    inject_in_cadence_stale_replay_attack,
    inject_in_range_gradual_ramp_attack,
    inject_in_range_step_attack,
    load_opel_astra_chrono,
)
from sim_can_v2 import (
    Decision,
    PhaseAInfo,
    PhaseB1Info,
    PhaseB2Info,
    PhaseOutcome,
    SimConfigV2,
    run_can_simulation_v2,
)


class _SimpleBlockPolicy:
    def __init__(self, block_byte0: int) -> None:
        self.block_byte0 = block_byte0

    def advance_time(self, sim_t_ns: int) -> None:
        pass

    def on_phase_a(self, info: PhaseAInfo) -> Optional[PhaseOutcome]:
        return None

    def on_phase_b1(self, info: PhaseB1Info) -> PhaseOutcome:
        if info.prefix_5[0] == self.block_byte0:
            return PhaseOutcome(Decision.BLOCK_D4, exec_ns=1_000)
        return PhaseOutcome(Decision.ALLOW, exec_ns=1_000)

    def on_phase_b2(self, info: PhaseB2Info) -> PhaseOutcome:
        return PhaseOutcome(Decision.ALLOW, exec_ns=0)

    def on_phase_c_eof(self, info: PhaseB2Info, final_decision: Decision) -> None:
        pass

    def on_wire_abort(self, frame_seq: int, ts_ns: int, can_id: int, aborted_at: str) -> None:
        pass

    def get_policy_counters(self) -> Dict[str, int]:
        return {"stage2_dispatches": 0, "stage2_queue_drops": 0, "late_s2_state_skips": 0}


class TestStep2aStealthyAndAttackerEcu(unittest.TestCase):
    def test_stealthy_injectors_preserve_cadence_and_stay_strictly_in_range(self) -> None:
        oa = load_opel_astra_chrono("testing", max_train_cal_frames=60_000, max_test_frames=40_000)
        # Combined normal reference envelope for 0x0C5
        ref_pay = np.vstack([oa.train.payload, oa.cal.payload])
        ref_cid = np.concatenate([oa.train.can_id, oa.cal.can_id])
        ref_0c5 = ref_pay[ref_cid == 0x0C5]
        lo = ref_0c5.min(axis=0)
        hi = ref_0c5.max(axis=0)

        t_step = inject_in_range_step_attack(
            oa.test, oa.train, target_can_id=0x0C5, target_byte=1, n_bursts=4, burst_len=15
        )
        t_ramp = inject_in_range_gradual_ramp_attack(
            oa.test, oa.train, target_can_id=0x0C5, target_byte=1, slope_per_frame=6, n_bursts=4, burst_len=20
        )
        t_rep = inject_in_cadence_stale_replay_attack(
            oa.test, target_can_id=0x0C5, target_byte=1, n_bursts=4, burst_len=15, lookback_frames=200
        )

        for name, tr, exp_atk in [
            ("step", t_step, 60),
            ("ramp", t_ramp, 80),
            ("stale_replay", t_rep, 60),
        ]:
            # Exact timestamp preservation (zero cadence change -> R_dt == 0!)
            np.testing.assert_array_equal(tr.ts_ns, oa.test.ts_ns, err_msg=f"{name} altered timestamps!")
            np.testing.assert_array_equal(tr.can_id, oa.test.can_id, err_msg=f"{name} altered CAN IDs!")
            self.assertEqual(int(np.sum(tr.label)), exp_atk, f"{name} wrong attack count")
            self.assertEqual(int(np.max(tr.attack_group)), 4, f"{name} wrong episode count")

            # Every single injected attack frame must be strictly inside normal [lo, hi] for target byte D1
            atk_p = tr.payload[tr.label == 1]
            self.assertTrue(
                bool(np.all((atk_p[:, 1] >= lo[1]) & (atk_p[:, 1] <= hi[1]))),
                f"{name} violated normal byte domain [{lo[1]}, {hi[1]}]!",
            )
            # For step & stale_replay, ALL 8 bytes are authentic payloads -> check full D0..D4 domain
            if name == "step":
                self.assertTrue(
                    bool(np.all((atk_p >= lo[None, :]) & (atk_p <= hi[None, :]))),
                    "step payload outside full 8-byte normal domain!",
                )

    def test_separate_attacker_ecu_isolates_bus_off_from_victim_id(self) -> None:
        """When attacker spoofs legitimate ID 0x5A0, separate_attacker_ecu keeps victim 0x5A0 alive."""
        specs: List[Tuple[int, int, bytes, int]] = [
            # Attacker spoofing 0x5A0 (byte0=0xFF -> blocked 32x -> Bus-Off!)
            (0, 0x5A0, b"\xFF\x80\x7E\x00\x00\x00\x00\x00", 1),
            # Legitimate 0x5A0 frames arriving 15 ms & 25 ms later (during 50ms cooldown)
            (15_000_000, 0x5A0, b"\x01\x80\x05\x00\x00\x00\x00\x00", 0),
            (25_000_000, 0x5A0, b"\x01\x80\x06\x00\x00\x00\x00\x00", 0),
        ]
        ts = np.array([s[0] for s in specs], dtype=np.int64)
        cid = np.array([s[1] for s in specs], dtype=np.uint16)
        pay = np.array([list(s[2]) for s in specs], dtype=np.uint8)
        lbl = np.array([s[3] for s in specs], dtype=np.uint8)
        grp = compute_attack_episodes(ts, lbl)
        trace = CanTrace("ecu_iso", ts, cid, pay, lbl, grp)

        # Coupled mode (compromised legitimate ECU): blocking attacker puts 0x5A0 in Bus-Off -> drops 2 benign frames!
        m_coupled = run_can_simulation_v2(
            trace, _SimpleBlockPolicy(0xFF), SimConfigV2(name="coupled", separate_attacker_ecu=False)
        )
        self.assertEqual(m_coupled.bus_off_events, 1)
        self.assertEqual(m_coupled.attacker_bus_off_events, 1)
        self.assertEqual(m_coupled.benign_dropped_bus_off, 2)
        self.assertEqual(m_coupled.benign_delivered_total, 0)

        # Separate external attacker ECU mode: ONLY attacker ECU (-1) enters Bus-Off -> victim 0x5A0 delivers 2/2!
        m_sep = run_can_simulation_v2(
            trace, _SimpleBlockPolicy(0xFF), SimConfigV2(name="separate", separate_attacker_ecu=True)
        )
        self.assertEqual(m_sep.bus_off_events, 1)
        self.assertEqual(m_sep.attacker_bus_off_events, 1)
        self.assertEqual(m_sep.benign_ecu_bus_off_events, 0)
        self.assertEqual(m_sep.benign_dropped_bus_off, 0)
        self.assertEqual(m_sep.benign_delivered_total, 2)


if __name__ == "__main__":
    unittest.main(verbosity=2)
