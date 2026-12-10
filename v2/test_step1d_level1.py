#!/usr/bin/env python3
"""Unit Tests & Nanosecond C Benchmark for Level 1 Temporal Engine (Step 1d).

Verifies:
  1. 256-byte CAN ID bitmap: Open (Plug-and-Play -> SOFT) vs Provisioned (Whitelist -> HARD).
  2. Unilateral cadence guard R_dt catches accelerated Replay & overrides Cache2_ALLOW,
     while long silences produce R_dt = 0 and cap real gap g_eff <= g_max (decoupled from pending_s2_count).
  3. Causal derivative + EMA score R_L1 catches abrupt in-range payload jumps cleanly.
  4. Pure C nanosecond benchmark (`CLOCK_MONOTONIC_RAW`) of Phase A + Phase B1 Level 1.

Usage:
    /home/bruno/venvs/cin0114_venv/bin/python v2/test_step1d_level1.py
"""

from __future__ import annotations

import os
import sys
import unittest

import numpy as np

V2_DIR = os.path.dirname(os.path.abspath(__file__))
if V2_DIR not in sys.path:
    sys.path.insert(0, V2_DIR)

from ips_caches import IpsCachesC11
from level1_temporal import (
    L1_MODE_OPEN_PNP,
    L1_MODE_PROVISIONED,
    L1_ZONE_HARD,
    L1_ZONE_SAFE,
    L1_ZONE_SOFT,
    Level1TemporalC,
)


class TestLevel1TemporalEngine(unittest.TestCase):
    def test_id_bitmap_open_vs_provisioned(self) -> None:
        caches = IpsCachesC11()
        eng_open = Level1TemporalC(id_mode=L1_MODE_OPEN_PNP)
        eng_prov = Level1TemporalC(id_mode=L1_MODE_PROVISIONED)

        sd = np.ones(5, dtype=np.float32)
        eng_open.register_id(0x1A1, 25_000_000.0, 500_000.0, sd, sd)
        eng_prov.register_id(0x1A1, 25_000_000.0, 500_000.0, sd, sd)

        self.assertTrue(eng_open.is_id_seen(0x1A1))
        self.assertFalse(eng_open.is_id_seen(0x7FF))

        ra_open_unseen = eng_open.eval_phase_a(caches, 0x000, 100_000_000)
        ra_prov_unseen = eng_prov.eval_phase_a(caches, 0x000, 100_000_000)
        self.assertEqual(ra_open_unseen.id_action_zone, L1_ZONE_SOFT)
        self.assertEqual(ra_prov_unseen.id_action_zone, L1_ZONE_HARD)

    def test_cadence_guard_unilateral_and_capped_g_eff(self) -> None:
        caches = IpsCachesC11()
        eng = Level1TemporalC(id_mode=L1_MODE_OPEN_PNP, g_max=2)
        sd = np.array([0.5, 0.5, 1.0, 0.5, 0.5], dtype=np.float32)
        slot = eng.register_id(0x1A1, 25_000_000.0, 500_000.0, sd, sd)
        eng.set_id_thresholds(slot, tau_dt_soft=3.0, tau_dt_hard=6.0, tau_l1_soft=5.0, tau_l1_hard=10.0)

        # Warm up 3 nominal frames at 25 ms spacing
        p_norm = bytes([10, 20, 30, 40, 50, 0, 0, 0])
        for k in range(1, 4):
            caches.t2_commit_temporal(slot, k, k * 25_000_000, p_norm)

        # Nominal next frame at +25 ms -> SAFE, R_dt ~ 0, g_eff = 1
        ra_ok = eng.eval_phase_a(caches, 0x1A1, 100_000_000)
        self.assertEqual(ra_ok.cadence_zone, L1_ZONE_SAFE)
        self.assertAlmostEqual(ra_ok.r_dt, 0.0, places=4)
        self.assertEqual(ra_ok.g_eff, 1)

        # 10x accelerated Replay (+2.5 ms after last valid at 75 ms -> ts=77.5 ms) -> HARD!
        ra_rep = eng.eval_phase_a(caches, 0x1A1, 77_500_000)
        self.assertEqual(ra_rep.cadence_zone, L1_ZONE_HARD)
        self.assertGreater(ra_rep.r_dt, 10.0)
        self.assertEqual(ra_rep.g_eff, 1)

        # Long silence (+250 ms = 10 periods) -> unilateral R_dt == 0, g_eff CAPPED at g_max == 2!
        ra_gap = eng.eval_phase_a(caches, 0x1A1, 325_000_000)
        self.assertEqual(ra_gap.cadence_zone, L1_ZONE_SAFE)
        self.assertEqual(ra_gap.r_dt, 0.0)
        self.assertEqual(ra_gap.g_eff, 2)

    def test_causal_payload_r_l1_catches_abrupt_jump(self) -> None:
        caches = IpsCachesC11()
        eng = Level1TemporalC(id_mode=L1_MODE_OPEN_PNP, g_max=2, beta_ema=0.5, eps_payload=0.5)
        sd = np.array([0.0, 0.0, 0.5, 0.0, 0.0], dtype=np.float32)
        se = np.array([0.0, 0.0, 2.0, 0.0, 0.0], dtype=np.float32)
        slot = eng.register_id(0x5A0, 10_000_000.0, 500_000.0, sd, se)
        eng.set_id_thresholds(slot, 3.0, 6.0, tau_l1_soft=5.0, tau_l1_hard=12.0)

        for k in range(1, 20):
            p = bytes([1, 128, min(28, k), 0, 0, 0, 0, 0])
            caches.t2_commit_temporal(slot, k, k * 10_000_000, p)

        # Smooth +1 step -> SAFE
        rb_ok = eng.eval_phase_b1(caches, slot, 1, bytes([1, 128, 20, 0, 0]))
        self.assertEqual(rb_ok.l1_zone, L1_ZONE_SAFE)

        # Abrupt speedometer spoof jump (D2: 19 -> 126) -> HARD!
        rb_atk = eng.eval_phase_b1(caches, slot, 1, bytes([1, 128, 126, 0, 0]))
        self.assertEqual(rb_atk.l1_zone, L1_ZONE_HARD)
        self.assertGreater(rb_atk.r_l1, 100.0)

    def test_level1_c_nanosecond_benchmark(self) -> None:
        caches = IpsCachesC11()
        eng = Level1TemporalC(id_mode=L1_MODE_OPEN_PNP, g_max=2)
        sd = np.ones(5, dtype=np.float32)
        for cid in range(64):
            slot = eng.register_id(cid, 10_000_000.0, 500_000.0, sd, sd)
            for k in range(1, 5):
                caches.t2_commit_temporal(slot, k, k * 10_000_000, bytes([cid, k, 10, 20, 30, 0, 0, 0]))

        rng = np.random.default_rng(42)
        n = 30000
        cids = rng.integers(0, 64, size=n, dtype=np.uint16)
        ts = np.arange(1, n + 1, dtype=np.uint64) * 500_000 + 50_000_000
        p5 = rng.integers(0, 256, size=(n, 5), dtype=np.uint8)

        lat = eng.bench_ns(caches, cids, ts, p5)
        p50, p95, p99, p999 = np.percentile(lat, [50, 95, 99, 99.9])
        print(
            f"\n=== LEVEL 1 CAUSAL C LATENCY (Phase A + Phase B1, mem={eng.memory_bytes/1024:.1f} KB, n={n}) ===\n"
            f"  P50={p50:5.1f} ns | P95={p95:5.1f} ns | P99={p99:6.1f} ns | P99.9={p999:7.1f} ns"
        )
        self.assertLess(p99, 2_000.0, f"Level 1 P99 exceeded 2 us ({p99} ns)")


if __name__ == "__main__":
    unittest.main(verbosity=2)
