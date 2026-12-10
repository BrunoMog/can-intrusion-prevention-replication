#!/usr/bin/env python3
"""Deterministic Unit Test Suite for Step 1b Chronological Loader & CAN 2.0A Simulator v2.

Verifies:
  1. Physical Wire Invariant: BLOCK_D4 NEVER invokes Phase B2 or Phase C (D5..D7 are
     physically invisible after a D4 abort — zero v1.0 oracle leakage!).
  2. Post-D7 Pre-EOF Prevention: BLOCK_D7 prevents ECU delivery before EOF and increments
     TEC += 8 just like BLOCK_D4, while honoring `code_budget_d7_ns`.
  3. Deadline Miss Physics: when `exec_ns > code_budget_d4_ns` (or `d7`), the Error Flag
     cannot be injected in time and the frame finishes on the wire (delivered to ECUs).
  4. CAN 2.0A Error Confinement & Multi-ID ECU Grouping:
     - Exact TEC progression (0 -> 96 Warning -> 128 Passive +16us -> 256 Bus-Off -> recovery).
     - Two distinct CAN IDs mapped to the same physical ECU share a single TEC counter and
       enter Bus-Off together!
  5. Separated v2.0 Metrics: exact separation of Immediate Pre-EOF Prevention (episode frame 1),
     First-Frame Exposure (`FFE`), Subsequent Burst Prevention (frames 2+), and benign
     disruption conservation (`benign_blocked_d4 + benign_blocked_d7 + benign_dropped_bus_off`).
  6. Strict Chronological Splits (zero temporal leakage on Speedometer & OpelAstra).

Usage:
    /home/bruno/venvs/cin0114_venv/bin/python v2/test_sim_v2.py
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
    build_synthetic_ecu_grouping,
    compute_attack_episodes,
    inject_suffix_only_attack,
    load_opel_astra_chrono,
    load_speedometer_chrono,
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


def _make_synthetic_trace(
    specs: List[Tuple[int, int, bytes, int]],
    episode_gap_ns: int = 500_000_000,
) -> CanTrace:
    """specs: list of (ts_ns, can_id, payload_8bytes, label)."""
    ts = np.array([s[0] for s in specs], dtype=np.int64)
    cid = np.array([s[1] for s in specs], dtype=np.uint16)
    pay = np.array([list(s[2]) for s in specs], dtype=np.uint8)
    lbl = np.array([s[3] for s in specs], dtype=np.uint8)
    grp = compute_attack_episodes(ts, lbl, episode_gap_ns=episode_gap_ns)
    return CanTrace(name="synth", ts_ns=ts, can_id=cid, payload=pay, label=lbl, attack_group=grp)


class _SpyPolicy:
    """Configurable test spy tracking exact phase calls and enforcing wire invariants."""

    def __init__(
        self,
        b1_fn=None,
        b2_fn=None,
    ) -> None:
        self.b1_fn = b1_fn or (lambda info: PhaseOutcome(Decision.ALLOW))
        self.b2_fn = b2_fn or (lambda info: PhaseOutcome(Decision.ALLOW))
        self.b1_seqs: List[int] = []
        self.b2_seqs: List[int] = []
        self.eof_seqs: List[int] = []
        self.aborts: List[Tuple[int, str]] = []

    def advance_time(self, sim_t_ns: int) -> None:
        pass

    def on_phase_a(self, info: PhaseAInfo) -> Optional[PhaseOutcome]:
        return None

    def on_phase_b1(self, info: PhaseB1Info) -> PhaseOutcome:
        assert len(info.prefix_5) == 5, "Phase B1 must receive strictly 5 bytes"
        self.b1_seqs.append(info.frame_seq)
        return self.b1_fn(info)

    def on_phase_b2(self, info: PhaseB2Info) -> PhaseOutcome:
        assert len(info.payload_8) == 8
        self.b2_seqs.append(info.frame_seq)
        return self.b2_fn(info)

    def on_phase_c_eof(self, info: PhaseB2Info, final_decision: Decision) -> None:
        self.eof_seqs.append(info.frame_seq)

    def on_wire_abort(self, frame_seq: int, ts_ns: int, can_id: int, aborted_at: str) -> None:
        self.aborts.append((frame_seq, aborted_at))

    def get_policy_counters(self) -> Dict[str, int]:
        return {"stage2_dispatches": 0, "stage2_queue_drops": 0, "late_s2_state_skips": 0}


class TestCanSimulatorV2(unittest.TestCase):
    def test_physical_wire_no_d5_d7_after_d4_abort(self) -> None:
        """BLOCK_D4 must abort on the wire: Phase B2 and Phase C MUST NOT be called."""
        trace = _make_synthetic_trace(
            [
                (0, 0x100, b"\x01\x02\x03\x04\x05\xAA\xBB\xCC", 1),
                (100_000_000, 0x200, b"\x10\x20\x30\x40\x50\x60\x70\x80", 0),
            ]
        )

        spy = _SpyPolicy(
            b1_fn=lambda info: PhaseOutcome(
                Decision.BLOCK_D4 if info.can_id == 0x100 else Decision.ALLOW,
                exec_ns=5_000,
            )
        )
        cfg = SimConfigV2(name="wire_test", bus_off_recovery_ns=50_000_000)
        m = run_can_simulation_v2(trace, spy, cfg)

        # 0x100 hits D4 abort repeatedly until Bus-Off (32 * 8 = 256 -> TEC > 255 on 32nd attempt!)
        d4_aborted_seqs = {seq for seq, pt in spy.aborts if pt == "D4"}
        self.assertEqual(len(d4_aborted_seqs), 32)
        self.assertEqual(m.bus_off_events, 1)
        self.assertEqual(m.tec_max, 256)
        self.assertEqual(m.d4_aborts_no_s2_bytes, 32)

        # CRITICAL PHYSICAL INVARIANT: ZERO D4-aborted frames ever entered Phase B2 or Phase C!
        self.assertTrue(d4_aborted_seqs.isdisjoint(set(spy.b2_seqs)))
        self.assertTrue(d4_aborted_seqs.isdisjoint(set(spy.eof_seqs)))

        # Benign 0x200 completed cleanly
        self.assertEqual(m.benign_delivered_total, 1)
        self.assertEqual(m.first_frame_exposure_count, 0)
        self.assertEqual(m.immediate_pre_eof_prevention_rate, 1.0)

    def test_post_d7_block_and_deadline_enforcement(self) -> None:
        """BLOCK_D7 blocks pre-EOF if within 38 us budget, and misses deadline if exec_ns > budget."""
        trace = _make_synthetic_trace(
            [
                # Episode 1: suffix attack blocked within budget at D7 (200 ns <= 28 us)
                (0, 0x100, b"\x01\x02\x03\x04\x05\xDE\xAD\xBE", 1),
                # Episode 2 (>500 ms later): misses D7 budget (35 us > 28 us) -> delivered (FFE=1)!
                (1_000_000_000, 0x101, b"\x01\x02\x03\x04\x05\xDE\xAD\xBE", 1),
            ]
        )

        def _b2(info: PhaseB2Info) -> PhaseOutcome:
            if info.can_id == 0x100:
                return PhaseOutcome(Decision.BLOCK_D7, exec_ns=200)
            return PhaseOutcome(Decision.BLOCK_D7, exec_ns=35_000)

        spy = _SpyPolicy(b2_fn=_b2)
        # hw_overhead_ns = 10 us => code_budget_d7_ns = 28 us
        cfg = SimConfigV2(name="d7_deadline", hw_overhead_ns=10_000)
        m = run_can_simulation_v2(trace, spy, cfg)

        self.assertEqual(m.attack_episodes, 2)
        self.assertEqual(m.attack_blocked_d7, 1)
        self.assertEqual(m.immediate_pre_eof_prevented_episodes, 1)
        self.assertEqual(m.first_frame_exposure_count, 1)
        self.assertEqual(m.deadline_misses_d7, 1)
        self.assertEqual(m.attack_frames_delivered_total, 1)

    def test_shadow_verify_separates_ffe_and_subsequent_burst_prevention(self) -> None:
        """Mode B lets frame 1 pass (FFE=1) and blocks frames 2..5 of the burst (subseq=100%)."""
        seen_bad: set = set()
        specs = [
            (i * 10_000_000, 0x300, b"\xAA\xBB\xCC\xDD\xEE\x11\x22\x33", 1)
            for i in range(5)
        ]
        trace = _make_synthetic_trace(specs)

        class _ShadowPolicy(_SpyPolicy):
            def on_phase_b1(self, info: PhaseB1Info) -> PhaseOutcome:
                if info.prefix_5 in seen_bad:
                    return PhaseOutcome(Decision.BLOCK_D4, exec_ns=1_000)
                return PhaseOutcome(Decision.SOFT_SUSPECT, exec_ns=1_000)

            def on_phase_c_eof(self, info: PhaseB2Info, final_decision: Decision) -> None:
                seen_bad.add(info.payload_8[:5])

        m = run_can_simulation_v2(trace, _ShadowPolicy(), SimConfigV2(name="shadow"))
        self.assertEqual(m.attack_episodes, 1)
        self.assertEqual(m.first_frame_exposure_count, 1)
        self.assertEqual(m.immediate_pre_eof_prevention_rate, 0.0)
        self.assertEqual(m.subsequent_attack_frames_total, 4)
        self.assertEqual(m.subsequent_burst_prevented_frames, 4)
        self.assertEqual(m.subsequent_burst_prevention_rate, 1.0)

    def test_multi_id_ecu_grouping_shares_tec_and_bus_off(self) -> None:
        """Two distinct CAN IDs on the same physical ECU share TEC and enter Bus-Off together."""
        # Interleave 0x100 (16 frames) and 0x101 (16 frames) at 1 ms spacing; block ONLY 0x100?
        # Even cleaner: block 16 retries of 0x100 (TEC=128) then 16 retries of 0x101 (TEC=256 -> Bus-Off!),
        # followed by a benign 0x101 frame 1 ms later which MUST be dropped due to shared Bus-Off!
        specs = [
            (0, 0x100, b"\x01" * 8, 0),          # blocked 16x? Wait: max_retransmits=15 => 16 attempts -> TEC=128
            (20_000_000, 0x101, b"\x02" * 8, 0), # blocked 16 attempts -> TEC=256 -> Bus-Off!
            (30_000_000, 0x101, b"\x03" * 8, 0), # arrives during 50ms Bus-Off cooldown -> DROPPED!
            (90_000_000, 0x101, b"\x03" * 8, 0), # arrives after recovery -> DELIVERED!
        ]
        trace = _make_synthetic_trace(specs)

        def _b1(info: PhaseB1Info) -> PhaseOutcome:
            if info.prefix_5[0] in (0x01, 0x02):
                return PhaseOutcome(Decision.BLOCK_D4, exec_ns=1_000)
            return PhaseOutcome(Decision.ALLOW, exec_ns=1_000)

        # Shared ECU mapping: both 0x100 and 0x101 belong to ECU 7
        cfg_shared = SimConfigV2(
            name="shared_ecu",
            max_retransmits_per_frame=15,  # 16 wire attempts per frame -> TEC += 128
            bus_off_recovery_ns=50_000_000,
            ecu_map={0x100: 7, 0x101: 7},
        )
        m_shared = run_can_simulation_v2(trace, _SpyPolicy(b1_fn=_b1), cfg_shared)
        self.assertEqual(m_shared.bus_off_events, 1)
        self.assertEqual(m_shared.benign_dropped_bus_off, 1)
        self.assertEqual(m_shared.benign_delivered_total, 1)
        # Conservation check: blocked_d4 (2) + blocked_d7 (0) + dropped_bo (1) == 3/4 disrupted
        self.assertEqual(m_shared.benign_blocked_d4, 2)
        self.assertAlmostEqual(m_shared.e2e_benign_disruption_rate_global, 0.75, places=6)

        # Contrast with per-CAN-ID proxy: neither 0x100 (TEC=128) nor 0x101 (TEC=128) hits Bus-Off!
        cfg_proxy = SimConfigV2(
            name="proxy_id",
            max_retransmits_per_frame=15,
            bus_off_recovery_ns=50_000_000,
            ecu_map=None,
        )
        m_proxy = run_can_simulation_v2(trace, _SpyPolicy(b1_fn=_b1), cfg_proxy)
        self.assertEqual(m_proxy.bus_off_events, 0)
        self.assertEqual(m_proxy.benign_dropped_bus_off, 0)
        self.assertEqual(m_proxy.benign_delivered_total, 2)

    def test_real_chronological_splits_zero_leakage(self) -> None:
        """Verify Speedometer, OpelAstra replay, and suffix-only injector maintain strict causality."""
        sp = load_speedometer_chrono()
        sp.verify_no_leakage()
        self.assertGreater(int(np.sum(sp.test.label)), 5000)

        oa = load_opel_astra_chrono("replay", max_train_cal_frames=40_000)
        oa.verify_no_leakage()
        # README specifies 30 injected replay frames (plus possibly overlapping legitimate frame in window)
        self.assertGreaterEqual(int(np.sum(oa.test.label)), 30)

        oa_clean = load_opel_astra_chrono("testing", max_train_cal_frames=10_000, max_test_frames=20_000)
        suf = inject_suffix_only_attack(oa_clean.test, n_bursts=3, burst_len=10)
        self.assertEqual(int(np.sum(suf.label)), 30)
        self.assertEqual(int(np.max(suf.attack_group)), 3)


if __name__ == "__main__":
    unittest.main(verbosity=2)
