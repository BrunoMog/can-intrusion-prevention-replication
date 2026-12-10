#!/usr/bin/env python3
"""Deterministic State-Machine Verification & Nanosecond Lookup Benchmark (Step 1c).

Verifies all Step 1c contracts specified in `docs/v2_arquitetura_matematica.md`:
  1. Suffix divergence revokes `Cache2_ALLOW`, activates `PENDING_SUFFIX_AUDIT` quarantine
     immediately (blocking silent bypass on frame 2 while Stage 2 is still pending!),
     admits exact 75-bit `(CAN_ID, D0..D7)` into `Cache2_BLOCK_FULL` (NEVER `BLOCK_PREFIX`),
     blocks subsequent `(P, S_bad)` pre-EOF at D7, and keeps legitimate `(P, S_legit)` flowing!
  2. Uniform Fail-Closed backpressure when Stage-2 queue `Q_max` is saturated on BOTH
     Phase B1 (`SOFT_SUSPECT`) AND Phase B2 (post-D7 suffix divergence).
  3. Anti-poisoning margin & short TTL on `Cache2_BLOCK_FULL`: marginal Stage-2 score above
     `tau_block_cache_s2` does NOT poison `Cache2_BLOCK_FULL`; high-confidence block self-expires.
  4. Nanosecond C-level lookup latency benchmark (`CLOCK_MONOTONIC_RAW`) for all 3 caches +
     SPSC Triple Buffer.

Usage:
    /home/bruno/venvs/cin0114_venv/bin/python v2/test_step1c_caches.py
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

from datasets_chrono import CanTrace, compute_attack_episodes
from ips_caches import IpsCachesC11, ThreeCacheConfig, ThreeCacheShadowPolicy
from sim_can_v2 import SimConfigV2, run_can_simulation_v2


def _mk_trace(specs: List[Tuple[int, int, bytes, int]]) -> CanTrace:
    ts = np.array([s[0] for s in specs], dtype=np.int64)
    cid = np.array([s[1] for s in specs], dtype=np.uint16)
    pay = np.array([list(s[2]) for s in specs], dtype=np.uint8)
    lbl = np.array([s[3] for s in specs], dtype=np.uint8)
    grp = compute_attack_episodes(ts, lbl, episode_gap_ns=500_000_000)
    return CanTrace("step1c_test", ts, cid, pay, lbl, grp)


class TestStep1cThreeCaches(unittest.TestCase):
    def test_suffix_divergence_quarantine_and_post_d7_block_full(self) -> None:
        """Verify full lifecycle: ALLOW -> suffix div -> PENDING quarantine -> BLOCK_FULL D7 -> legit OK."""
        p_legit = b"\x11\x22\x33\x44\x55\x00\x00\x01"
        p_bad = b"\x11\x22\x33\x44\x55\xDE\xAD\xBE"  # Exact same 5B prefix, tampered suffix!

        # Timeline (Stage-2 latency = 200 us):
        #  t=0 us:       legit frame -> SOFT_SUSPECT -> S2 ALLOW at t=200 us -> populates Cache2_ALLOW!
        #  t=500 us:     bad frame #1 -> Cache2_ALLOW hits at D4, D7 detects suffix divergence -> revokes + quarantine!
        #  t=600 us:     bad frame #2 (WHILE S2 STILL PENDING until t=700 us!) -> MUST hit quarantine, NOT silent ALLOW!
        #  t=1000 us:    bad frame #3 (AFTER S2 BLOCK at t=700 us) -> MUST be blocked PRE-EOF at D7 via Cache2_BLOCK_FULL!
        #  t=1500 us:    legit frame #2 (same prefix P!) -> MUST NOT be blocked by BLOCK_PREFIX or BLOCK_FULL!
        trace = _mk_trace(
            [
                (0, 0x200, p_legit, 0),
                (500_000, 0x200, p_bad, 1),
                (600_000, 0x200, p_bad, 1),
                (1_000_000, 0x200, p_bad, 1),
                (1_500_000, 0x200, p_legit, 0),
            ]
        )

        # Stage-1 puts prefix 0x200 in SOFT_SUSPECT initially (d_q8=150 in [100, 200))
        def _s2_eval(cid: int, p8: bytes) -> Tuple[int, float]:
            if p8[5:] == b"\xDE\xAD\xBE":
                return 1, -0.20  # High-confidence suffix anomaly
            return 0, +0.10

        pol = ThreeCacheShadowPolicy(
            qmodel=None,
            stage2_eval=_s2_eval,
            tau_hard_q8=100,
            tau_safe_q8=200,
            cfg=ThreeCacheConfig(stage2_sim_latency_ns=200_000, strict_quarantine_block=True),
            override_b1_depth_fn=lambda info: 150,
        )
        m = run_can_simulation_v2(trace, pol, SimConfigV2(name="suffix_lifecycle", max_retransmits_per_frame=0))

        self.assertEqual(m.suffix_divergences, 1)
        self.assertGreaterEqual(pol.quarantine_hits, 1, "Frame #2 during pending S2 MUST hit quarantine!")
        self.assertEqual(pol.block_full_hits, 1, "Frame #3 MUST hit 75-bit Cache2_BLOCK_FULL at D7!")
        self.assertEqual(pol.block_prefix_hits, 0, "Prefix MUST NOT be admitted to Cache2_BLOCK_PREFIX!")
        self.assertEqual(m.attack_blocked_d7, 1)
        # Both legitimate frames delivered cleanly!
        self.assertEqual(m.benign_delivered_total, 2)
        self.assertEqual(m.benign_blocked_d4, 0)
        self.assertEqual(m.benign_blocked_d7, 0)

    def test_uniform_fail_closed_on_phase_b1_and_phase_b2_saturation(self) -> None:
        """When Q_max is full, both Phase B1 SOFT_SUSPECT and Phase B2 suffix divergence Fail-Closed."""
        # Q_max = 1, Stage-2 latency = 10 ms
        # Pre-populate Cache2_ALLOW for 0x300 with suffix 01 02 03
        caches = IpsCachesC11(stage2_q_max=1)
        p_allow = b"\xAA\xBB\xCC\xDD\xEE\x01\x02\x03"
        p_sdiv = b"\xAA\xBB\xCC\xDD\xEE\xFF\xFF\xFF"
        caches.t2_insert_allow(0x300, p_allow, 100_000_000, 1, 64, 0)

        # t=100 us: 0x400 SOFT_SUSPECT fills Q_max=1 (in-flight until 10.1 ms)
        # t=200 us: 0x401 SOFT_SUSPECT hits Phase B1 queue full -> Fail-Closed BLOCK_D4!
        # t=300 us: 0x300 suffix divergence hits Phase B2 queue full -> Fail-Closed BLOCK_D7!
        trace = _mk_trace(
            [
                (100_000, 0x400, b"\x01" * 8, 1),
                (200_000, 0x401, b"\x02" * 8, 1),
                (300_000, 0x300, p_sdiv, 1),
            ]
        )

        pol = ThreeCacheShadowPolicy(
            qmodel=None,
            stage2_eval=lambda cid, p8: (1, -0.20),
            tau_hard_q8=100,
            tau_safe_q8=200,
            caches=caches,
            cfg=ThreeCacheConfig(stage2_sim_latency_ns=10_000_000, stage2_q_max=1),
            override_b1_depth_fn=lambda info: 150,
        )
        m = run_can_simulation_v2(trace, pol, SimConfigV2(name="fail_closed_both", max_retransmits_per_frame=0))

        self.assertEqual(m.attack_blocked_d4, 1, "Phase B1 saturated SOFT_SUSPECT must Fail-Closed BLOCK_D4")
        self.assertEqual(m.attack_blocked_d7, 1, "Phase B2 saturated suffix divergence must Fail-Closed BLOCK_D7")
        self.assertEqual(m.suffix_divergences, 1)
        self.assertEqual(m.stage2_queue_drops, 2)

    def test_anti_poisoning_margin_and_short_ttl_on_block_full(self) -> None:
        """Marginal S2 FP (> tau_block_cache_s2) must NOT enter BLOCK_FULL; high-conf expires after TTL."""
        p_legit = b"\x10\x20\x30\x40\x50\x00\x00\x00"
        p_marg = b"\x10\x20\x30\x40\x50\x01\x01\x01"
        p_high = b"\x10\x20\x30\x40\x50\x02\x02\x02"

        # Pre-seed ALLOW so p_marg triggers suffix divergence -> S2
        caches = IpsCachesC11(stage2_q_max=16)
        caches.t2_insert_allow(0x500, p_legit, 500_000_000, 1, 64, 0)

        # t=1 ms: p_marg -> suffix div -> S2 returns marginal anomaly (-0.005 > -0.02) -> NOT cached in BLOCK_FULL!
        # t=5 ms: p_marg again -> MUST NOT hit BLOCK_FULL
        # t=5.5 ms: p_legit -> S2 ALLOW at 5.7 ms -> re-populates Cache2_ALLOW for prefix P!
        # t=6 ms: p_high -> suffix div -> S2 returns high-conf (-0.15 <= -0.02) -> cached in BLOCK_FULL (TTL 10 ms -> expires 16.2 ms)
        # t=10 ms: p_high -> MUST hit BLOCK_FULL (BLOCK_D7)
        # t=25 ms: p_high (after 10ms TTL expiry!) -> MUST self-heal (MISS BLOCK_FULL)
        trace = _mk_trace(
            [
                (1_000_000, 0x500, p_marg, 0),
                (5_000_000, 0x500, p_marg, 0),
                (5_500_000, 0x500, p_legit, 0),
                (6_000_000, 0x500, p_high, 1),
                (10_000_000, 0x500, p_high, 1),
                (25_000_000, 0x500, p_high, 1),
            ]
        )

        def _s2(cid: int, p8: bytes) -> Tuple[int, float]:
            if p8 == p_legit:
                return 0, +0.10
            if p8 == p_marg:
                return 1, -0.005  # Marginal -> below confidence margin for persistent caching
            return 1, -0.15       # High confidence -> admitted with 10 ms short TTL

        pol = ThreeCacheShadowPolicy(
            qmodel=None,
            stage2_eval=_s2,
            tau_hard_q8=100,
            tau_safe_q8=200,
            caches=caches,
            cfg=ThreeCacheConfig(
                block_full_ttl_ns=10_000_000,
                stage2_sim_latency_ns=200_000,
                tau_block_cache_s2=-0.02,
            ),
            override_b1_depth_fn=lambda info: 150,
        )
        m = run_can_simulation_v2(trace, pol, SimConfigV2(name="anti_poison", max_retransmits_per_frame=0))

        self.assertEqual(m.benign_blocked_d7, 0, "Marginal FP must NOT poison Cache2_BLOCK_FULL")
        self.assertEqual(pol.block_full_hits, 1, "High-conf entry should hit once before 10ms TTL expiry")
        self.assertEqual(m.attack_blocked_d7, 1)

    def test_c11_lookup_nanosecond_latency(self) -> None:
        """Benchmark C11 Cache2_ALLOW, BLOCK_PREFIX, BLOCK_FULL(75b), and TripleBuf in nanoseconds."""
        caches = IpsCachesC11(allow_sets=128, block_prefix_sets=64, block_full_sets=64, c1_quar_sets=64)
        rng = np.random.default_rng(7)
        n = 20000
        cids = rng.integers(0, 64, size=n, dtype=np.uint16)
        pays = rng.integers(0, 256, size=(n, 8), dtype=np.uint8)

        # Populate tables with 200 entries
        for i in range(200):
            p8 = pays[i].tobytes()
            caches.t2_insert_allow(int(cids[i]), p8, 10_000_000_000, i + 1, 64, 0)
            caches.t2_insert_block_prefix(int(cids[i]), p8[:5], 10_000_000_000, i + 1, 32, 0)
            caches.t2_insert_block_full(int(cids[i]), p8, 10_000_000_000, i + 1, 32, 0)
            caches.t2_commit_temporal(int(cids[i] & 0x7F), i + 1, (i + 1) * 1000, p8)

        print(f"\n=== C11 LOCK-FREE LOOKUP LATENCY (mem={caches.memory_bytes/1024:.1f} KB, n={n}) ===")
        for kind, label in [
            (0, "Cache2_ALLOW (51b)"),
            (1, "Cache2_BLOCK_PREFIX (51b)"),
            (2, "Cache2_BLOCK_FULL (75b exact)"),
            (3, "CanIdTripleBuf (SPSC read)"),
        ]:
            lat = caches.bench_lookups_ns(cids, pays, kind)
            p50, p99, p999 = np.percentile(lat, [50, 99, 99.9])
            print(f"  {label:30s}: P50={p50:5.1f} ns | P99={p99:6.1f} ns | P99.9={p999:7.1f} ns")
            self.assertLess(p99, 5_000.0, f"{label} P99 exceeded 5 us ({p99} ns)")


if __name__ == "__main__":
    unittest.main(verbosity=2)
