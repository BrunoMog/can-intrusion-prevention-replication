#!/usr/bin/env python3
"""Marco 3 TDD Contract Verification Suite (T2 through T10, including T6b and T8 blocking).

Tests every invariant frozen in Section 6 of `docs/marco3_spec.md`:
  - T2:  Strict causality (`slot.frame_seq < seq_t`) and monotonic KV commit (`seq > last_committed_seq`)
  - T3:  Age expiration (`age > T_max`) and deterministic `valid_count == 0` fallback (no NaN, no FP)
  - T4:  Exact C11 vs. NumPy numerical parity (`< 1e-4`) for `L3_ATTN`, `L3_ATTN_FIFO16`, `L3_LINEAR`
  - T5:  `uint16_t` `IPS_SRC_R_L3` parity in C11 & Python; `S2_L3_CROSSID` never enters `BLOCK_PREFIX`/`BLOCK_FULL`
  - T6a: Blame isolation via `suspect_masked` + Thread-1 local mask prevents partner FP cascades
  - T6b: Clean partner recovery after an isolated unconfirmed `SOFT_SUSPECT` judged benign by Stage 2
  - T7:  Deferred `PerIdKVCache` commit on `SRC_SHADOW_ADMIT` until Stage 2 confirms `is_anom == 0`
  - T8:  [BLOCKING] Stage 2 uses ONLY immutable `L3CausalSnapshot` captured at `frame_seq` (zero future leak)
  - T9:  `sim_can_v2.py` enforces `code_budget_phase_a_ns` and adds physical spillover to `b1_out.exec_ns`
  - T10: Cadence-adaptive `confirm_window_l3` & `TTL_L3_guard` block fast (12.5ms) & slow (250ms) Freeze
         and self-heal immediately on the 1st coherent benign frame (`0` post-attack Bus-Off)

Usage:
    /home/bruno/venvs/cin0114_venv/bin/python v2/test_marco3_contracts.py
"""

from __future__ import annotations

import math
import os
import sys
import unittest
from typing import Dict, List, Optional, Tuple

import numpy as np

V2_DIR = os.path.dirname(os.path.abspath(__file__))
if V2_DIR not in sys.path:
    sys.path.insert(0, V2_DIR)

from datasets_chrono import CanTrace, ChronoSplit
from ips_caches import (
    IpsCachesC11,
    SRC_R_L3,
    ThreeCacheConfig,
    c11_may_admit_block_prefix,
)
from level1_temporal import (
    L1_MODE_OPEN_PNP,
    SRC_L0_STATIC,
    SRC_R_DT,
    fit_and_calibrate_level0_level1,
)
from level2_policy import (
    Marco2Config,
    Stage2TemporalHybrid,
)
from level3_cross_id import (
    L3_ATTN_DK,
    L3_ATTN_HEADS,
    L3_KEY_DIM,
    L3_MAX_PARTNERS,
    L3_OUT_DIM,
    L3_VAR_ATTN,
    L3_VAR_ATTN_FIFO,
    L3_VAR_LINEAR,
    L3_ZONE_SAFE,
    L3_ZONE_SOFT,
    Level3CrossIdC,
    benjamini_hochberg_fdr,
    circular_block_shift_pvalue,
    circular_block_shift_test,
    numpy_eval_phase_a_reference,
    split_bloco1_four_way,
    split_bloco1_three_way,
)
from level3_policy import (
    Level3CrossIdPolicy,
    Marco3Config,
    Stage2CrossIdHybrid,
    build_stage2_cross_id_hybrid,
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


def _make_synthetic_coupled_split(
    n_train: int = 1200,
    n_cal: int = 400,
    n_test: int = 400,
    slow_target_period_ms: float = 250.0,
) -> ChronoSplit:
    """Build a clean deterministic multi-ID synthetic trace with fast (12.5ms) & slow (250ms) coupled IDs."""
    # IDs: 0x100 (fast target, 12.5ms), 0x101 (partner 1, 12.5ms), 0x102 (partner 2, 25ms),
    #      0x200 (slow target, 250ms)
    def _gen_block(n_steps: int, t0_ns: int, name: str) -> CanTrace:
        ts_l: List[int] = []
        id_l: List[int] = []
        pay_l: List[List[int]] = []
        for k in range(n_steps):
            t_base = t0_ns + k * 12_500_000
            # Smooth physical wave in [30..130]
            sig = int(round(80.0 + 45.0 * math.sin(2.0 * math.pi * (k / 160.0))))
            # Partner 1 (0x101) arrives 1ms BEFORE 0x100
            ts_l.append(t_base)
            id_l.append(0x101)
            pay_l.append([sig, sig, 20, 30, 40, 50, 60, 70])
            # Partner 2 (0x102) every 25ms
            if k % 2 == 0:
                ts_l.append(t_base + 500_000)
                id_l.append(0x102)
                pay_l.append([sig, 15, 25, 35, 45, 55, 65, 75])
            # Fast target (0x100) every 12.5ms
            ts_l.append(t_base + 1_000_000)
            id_l.append(0x100)
            pay_l.append([sig, 10, 20, 30, 40, 50, 60, 70])
            # Slow target (0x200) every 250ms (20 * 12.5ms)
            slow_div = max(1, int(round(slow_target_period_ms / 12.5)))
            if k % slow_div == 0:
                ts_l.append(t_base + 1_500_000)
                id_l.append(0x200)
                pay_l.append([sig, 11, 21, 31, 41, 51, 61, 71])

        n = len(ts_l)
        return CanTrace(
            name=name,
            ts_ns=np.asarray(ts_l, dtype=np.int64),
            can_id=np.asarray(id_l, dtype=np.uint16),
            payload=np.asarray(pay_l, dtype=np.uint8),
            label=np.zeros(n, dtype=np.uint8),
            attack_group=np.zeros(n, dtype=np.int32),
        )

    tr = _gen_block(n_train, 0, "syn_train")
    ca = _gen_block(n_cal, int(tr.ts_ns[-1]) + 20_000_000, "syn_cal")
    te = _gen_block(n_test, int(ca.ts_ns[-1]) + 20_000_000, "syn_test")
    sp = ChronoSplit("SyntheticCoupled", tr, ca, te)
    sp.verify_no_leakage()
    return sp


def _build_handcrafted_l3_attn(
    id_to_slot: Dict[int, int],
    variant: int = L3_VAR_ATTN,
    tau_soft: float = 3.0,
    tau_s2: float = 4.0,
) -> Level3CrossIdC:
    """Construct a deterministic C11 L3 engine where 0x100 & 0x200 predict D0 directly from 0x101 & 0x102."""
    eng = Level3CrossIdC(variant=variant, max_calibrated=4, eps_res=0.5)
    eng.id_to_slot = dict(id_to_slot)

    mu = np.array([80, 20, 20, 30, 40, 50, 60, 70], dtype=np.float32)
    inv_std = np.array([1.0 / 30.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0], dtype=np.float32)

    for cid, sl in id_to_slot.items():
        dt = 250_000_000.0 if cid == 0x200 else (25_000_000.0 if cid == 0x102 else 12_500_000.0)
        eng.slot_mu_dt_ns[sl] = dt
        eng.set_slot_stats(sl, mu, inv_std, int(np.clip(5.0 * dt, 100_000_000.0, 1_000_000_000.0)))

    W_K = np.zeros((L3_KEY_DIM, 8), dtype=np.float32)
    b_K = np.zeros(L3_KEY_DIM, dtype=np.float32)
    eng.set_shared_key(W_K, b_K)

    s_p1 = id_to_slot[0x101]
    s_p2 = id_to_slot[0x102]
    partners = [s_p1, s_p2]

    q = np.zeros((L3_ATTN_HEADS, L3_ATTN_DK), dtype=np.float32)
    a_bias = np.zeros((L3_ATTN_HEADS, L3_MAX_PARTNERS), dtype=np.float32)
    gamma = np.array([0.2, 0.2], dtype=np.float32)
    hg = np.full(L3_OUT_DIM, 0.5, dtype=np.float32)
    W_V = np.zeros((L3_MAX_PARTNERS, L3_OUT_DIM, 8), dtype=np.float32)
    b_V = np.zeros((L3_MAX_PARTNERS, L3_OUT_DIM), dtype=np.float32)
    # Exact identity mapping D0_target = 30 * x_norm[0] + 80 = D0_partner
    for p in range(2):
        W_V[p, 0, 0] = 30.0
        b_V[p, 0] = 80.0

    sigma = np.array([1.0, 1.0, 1.0, 1.0, 1.0], dtype=np.float32)
    for target_cid in (0x100, 0x200):
        sl_t = id_to_slot[target_cid]
        eng.set_attn_weights(sl_t, partners, q, a_bias, gamma, hg, W_V, b_V)
        eng.set_id_cal(sl_t, sigma, tau_soft, tau_s2, 0x01)  # D0 active

    return eng


class TestMarco3Contracts(unittest.TestCase):
    def test_t2_causal_frame_seq_and_monotonic_commit(self) -> None:
        """T2: slot.frame_seq >= seq_t MUST be masked; late seq <= last_committed_seq rejected."""
        id_to_slot = {0x100: 0, 0x101: 1, 0x102: 2, 0x200: 3}
        eng = _build_handcrafted_l3_attn(id_to_slot)

        p_val100 = bytes([100, 20, 20, 30, 40, 50, 60, 70])
        self.assertTrue(eng.t2_commit_kv(1, frame_seq=10, ts_ns=10_000_000, payload_8=p_val100))

        # Causal bound: evaluating at seq_t=10 (<= committed seq 10) MUST mask slot 1 -> unavailable!
        ra_same = eng.eval_phase_a(0, seq_t=10, ts_ns=10_500_000)
        self.assertEqual(ra_same.l3_available, 0)

        # Evaluating at seq_t=11 (> 10) sees slot 1 and predicts D0 == 100.0
        ra_ok = eng.eval_phase_a(0, seq_t=11, ts_ns=11_000_000)
        self.assertEqual(ra_ok.l3_available, 1)
        self.assertEqual(ra_ok.valid_partners_count, 1)
        self.assertAlmostEqual(float(ra_ok.pred_l3[0]), 100.0, places=3)

        # Late commit (seq=8 <= 10) MUST be rejected and NEVER roll back slot 1!
        p_stale = bytes([40, 20, 20, 30, 40, 50, 60, 70])
        self.assertFalse(eng.t2_commit_kv(1, frame_seq=8, ts_ns=8_000_000, payload_8=p_stale))
        self.assertFalse(eng.t2_commit_kv(1, frame_seq=10, ts_ns=10_000_000, payload_8=p_stale))
        ra_after = eng.eval_phase_a(0, seq_t=12, ts_ns=12_000_000)
        self.assertAlmostEqual(float(ra_after.pred_l3[0]), 100.0, places=3)

    def test_t3_age_expiration_and_valid_count_zero_fallback(self) -> None:
        """T3: age > T_max masked (e=-inf); valid_count==0 -> l3_available=0, no NaN, no FP."""
        id_to_slot = {0x100: 0, 0x101: 1, 0x102: 2, 0x200: 3}
        eng = _build_handcrafted_l3_attn(id_to_slot)
        # Slot 1 T_max = 100ms, Slot 2 T_max = 125ms
        mu = np.array([80, 20, 20, 30, 40, 50, 60, 70], dtype=np.float32)
        inv_std = np.array([1.0 / 30.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0], dtype=np.float32)
        eng.set_slot_stats(1, mu, inv_std, 100_000_000)
        eng.set_slot_stats(2, mu, inv_std, 200_000_000)

        eng.t2_commit_kv(1, frame_seq=1, ts_ns=0, payload_8=bytes([60, 20, 20, 30, 40, 50, 60, 70]))
        eng.t2_commit_kv(2, frame_seq=2, ts_ns=0, payload_8=bytes([120, 20, 20, 30, 40, 50, 60, 70]))

        # At t=150ms: slot 1 expired (>100ms), slot 2 alive (<=200ms) -> pred must equal slot 2 (120.0)!
        ra_mid = eng.eval_phase_a(0, seq_t=10, ts_ns=150_000_000)
        self.assertEqual(ra_mid.l3_available, 1)
        self.assertEqual(ra_mid.valid_partners_count, 1)
        self.assertAlmostEqual(float(ra_mid.pred_l3[0]), 120.0, places=3)

        # At t=250ms: ALL partners expired -> valid_count==0 deterministic fallback!
        ra_exp = eng.eval_phase_a(0, seq_t=11, ts_ns=250_000_000)
        self.assertEqual(ra_exp.l3_available, 0)
        self.assertEqual(ra_exp.valid_partners_count, 0)
        for b in range(5):
            self.assertFalse(math.isnan(float(ra_exp.pred_l3[b])))
            self.assertFalse(math.isinf(float(ra_exp.pred_l3[b])))

        rb_exp = eng.eval_phase_b1(0, 0x100, 11, bytes([255, 0, 0, 0, 0]), ra_exp)
        self.assertEqual(rb_exp.l3_available, 0)
        self.assertEqual(rb_exp.l3_zone, L3_ZONE_SAFE)
        self.assertEqual(float(rb_exp.r_l3), 0.0)

    def test_t4_c11_vs_numpy_numerical_parity(self) -> None:
        """T4: Exact C11 vs NumPy numerical parity (< 1e-4) for L3_ATTN, L3_ATTN_FIFO16, L3_LINEAR."""
        rng = np.random.default_rng(1234)
        K = 6
        partners = [1, 2, 3, 4, 5, 6]
        mu = rng.uniform(20.0, 120.0, size=(10, 8)).astype(np.float32)
        inv_std = rng.uniform(0.02, 0.2, size=(10, 8)).astype(np.float32)

        W_K = rng.normal(0.0, 0.3, size=(L3_KEY_DIM, 8)).astype(np.float32)
        b_K = rng.normal(0.0, 0.1, size=(L3_KEY_DIM,)).astype(np.float32)
        q = rng.normal(0.0, 0.4, size=(L3_ATTN_HEADS, L3_ATTN_DK)).astype(np.float32)
        a_bias = np.zeros((L3_ATTN_HEADS, L3_MAX_PARTNERS), dtype=np.float32)
        a_bias[:, :K] = rng.normal(0.0, 0.5, size=(L3_ATTN_HEADS, K)).astype(np.float32)
        gamma = np.array([0.35, 0.80], dtype=np.float32)
        hg = rng.uniform(0.1, 0.9, size=(L3_OUT_DIM,)).astype(np.float32)
        W_V = np.zeros((L3_MAX_PARTNERS, L3_OUT_DIM, 8), dtype=np.float32)
        W_V[:K] = rng.normal(0.0, 5.0, size=(K, L3_OUT_DIM, 8)).astype(np.float32)
        b_V = np.zeros((L3_MAX_PARTNERS, L3_OUT_DIM), dtype=np.float32)
        b_V[:K] = rng.uniform(10.0, 200.0, size=(K, L3_OUT_DIM)).astype(np.float32)
        sigma = np.ones(L3_OUT_DIM, dtype=np.float32)

        # 1) L3_ATTN parity (including 1 expired partner)
        eng_a = Level3CrossIdC(variant=L3_VAR_ATTN, max_calibrated=2)
        for s in range(10):
            eng_a.set_slot_stats(s, mu[s], inv_std[s], 100_000_000 if s == 2 else 500_000_000)
        eng_a.set_shared_key(W_K, b_K)
        eng_a.set_attn_weights(0, partners, q, a_bias, gamma, hg, W_V, b_V)
        eng_a.set_id_cal(0, sigma, 3.0, 4.0, 0x1F)

        pays = rng.integers(0, 256, size=(K, 8), dtype=np.uint8)
        ts_p = np.array([100, 50, 120, 140, 160, 175], dtype=np.int64) * 1_000_000
        for idx, psl in enumerate(partners):
            eng_a.t2_commit_kv(psl, idx + 1, int(ts_p[idx]), pays[idx].tobytes())

        t_eval = 180_000_000
        ra_c = eng_a.eval_phase_a(0, seq_t=100, ts_ns=t_eval)
        self.assertEqual(ra_c.l3_available, 1)
        self.assertEqual(ra_c.valid_partners_count, 5)  # slot 2 expired (180-50=130ms > 100ms)

        x_norm = np.stack([(pays[i].astype(np.float32) - mu[partners[i]]) * inv_std[partners[i]] for i in range(K)])
        valid = np.array([True, False, True, True, True, True], dtype=bool)
        ages_ms = ((t_eval - ts_p) * 1e-6).astype(np.float32)
        ok_np, pred_np = numpy_eval_phase_a_reference(
            L3_VAR_ATTN, x_norm, valid, ages_ms,
            W_K=W_K, b_K=b_K, q=q, a_bias=a_bias[:, :K], gamma=gamma, head_gate=hg,
            W_V=W_V[:K], b_V=b_V[:K],
        )
        self.assertTrue(ok_np)
        pred_c = np.array([ra_c.pred_l3[b] for b in range(5)], dtype=np.float32)
        self.assertLess(float(np.max(np.abs(pred_c - pred_np))), 1e-4)

        # 2) L3_ATTN_FIFO16 parity & eviction check: push 16 frames of slot 9 -> evicts all partners!
        eng_f = Level3CrossIdC(variant=L3_VAR_ATTN_FIFO, max_calibrated=2)
        for s in range(10):
            eng_f.set_slot_stats(s, mu[s], inv_std[s], 100_000_000 if s == 2 else 500_000_000)
        eng_f.set_shared_key(W_K, b_K)
        eng_f.set_attn_weights(0, partners, q, a_bias, gamma, hg, W_V, b_V)
        eng_f.set_id_cal(0, sigma, 3.0, 4.0, 0x1F)
        for idx, psl in enumerate(partners):
            eng_f.t2_commit_kv(psl, idx + 1, int(ts_p[idx]), pays[idx].tobytes())
        rf_c = eng_f.eval_phase_a(0, seq_t=100, ts_ns=t_eval)
        pred_f = np.array([rf_c.pred_l3[b] for b in range(5)], dtype=np.float32)
        self.assertLess(float(np.max(np.abs(pred_f - pred_np))), 1e-4)
        # Flood 16 frames of unrelated slot 9 -> evicts partners 1..6 out of FIFO-16!
        for j in range(16):
            eng_f.t2_commit_kv(9, 200 + j, t_eval + (j + 1) * 100_000, bytes(8))
        rf_evicted = eng_f.eval_phase_a(0, seq_t=300, ts_ns=t_eval + 2_000_000)
        self.assertEqual(rf_evicted.l3_available, 0)

        # 3) L3_LINEAR parity (with partner 2 expired -> mean imputation 0.0)
        eng_l = Level3CrossIdC(variant=L3_VAR_LINEAR, max_calibrated=2)
        for s in range(10):
            eng_l.set_slot_stats(s, mu[s], inv_std[s], 100_000_000 if s == 2 else 500_000_000)
        W_lin = np.zeros((L3_OUT_DIM, L3_MAX_PARTNERS * 8), dtype=np.float32)
        W_lin[:, : K * 8] = rng.normal(0.0, 2.0, size=(L3_OUT_DIM, K * 8)).astype(np.float32)
        b_lin = rng.uniform(10.0, 150.0, size=(L3_OUT_DIM,)).astype(np.float32)
        eng_l.set_linear_weights(0, partners, W_lin, b_lin)
        eng_l.set_id_cal(0, sigma, 3.0, 4.0, 0x1F)
        for idx, psl in enumerate(partners):
            eng_l.t2_commit_kv(psl, idx + 1, int(ts_p[idx]), pays[idx].tobytes())
        rl_c = eng_l.eval_phase_a(0, seq_t=100, ts_ns=t_eval)
        ok_lnp, pred_lnp = numpy_eval_phase_a_reference(
            L3_VAR_LINEAR, x_norm, valid, ages_ms, W_lin=W_lin, b_lin=b_lin
        )
        self.assertTrue(ok_lnp)
        pred_lc = np.array([rl_c.pred_l3[b] for b in range(5)], dtype=np.float32)
        self.assertLess(float(np.max(np.abs(pred_lc - pred_lnp))), 1e-4)

        # Validate 4-way Bloco 1 split (ZERO reuse between B1_es and B1_gate!), circular block-shift
        # effective_min_shift_s auditing, and global Benjamini-Hochberg FDR control
        b1_fit, b1_es, b1_gate, b1_cal = split_bloco1_four_way(_make_synthetic_coupled_split(400, 50, 50).train)
        self.assertLessEqual(int(b1_fit.ts_ns[-1]), int(b1_es.ts_ns[0]))
        self.assertLessEqual(int(b1_es.ts_ns[-1]), int(b1_gate.ts_ns[0]))
        self.assertLessEqual(int(b1_gate.ts_ns[-1]), int(b1_cal.ts_ns[0]))

        t_line = np.arange(1500, dtype=np.int64) * 20_000_000  # 30s at 50 Hz -> n//4 = 7.5s >= 5.0s
        y_sig = 80.0 + 40.0 * np.sin(np.linspace(0, 8 * np.pi, 1500))
        r2_o, p_o, eff_s, shift_ok = circular_block_shift_test(
            y_sig, y_sig + 0.5, t_line, n_perm=1000, min_shift_s=5.0, seed=42
        )
        self.assertGreater(r2_o, 0.99)
        self.assertLess(p_o, 0.002)
        self.assertGreaterEqual(eff_s, 5.0)
        self.assertTrue(shift_ok)

        # Non-integer cadence (12.49 ms -> 5.0s / 12.49ms = 400.32 -> ceil=401 -> 5.0085s >= 5.0s!)
        t_nonint = np.arange(2000, dtype=np.int64) * 12_490_000
        y_nonint = 80.0 + 40.0 * np.sin(np.linspace(0, 8 * np.pi, 2000))
        _r2_ni, p_ni, eff_ni, ok_ni = circular_block_shift_test(
            y_nonint, y_nonint + 0.5, t_nonint, n_perm=1000, min_shift_s=5.0, seed=42
        )
        self.assertTrue(ok_ni)
        self.assertGreaterEqual(eff_ni, 5.0)
        self.assertLess(p_ni, 0.002)

        # Short trace (4s total) MUST flag min_shift_satisfied == False for min_shift_s=5.0!
        _r2_s, _p_s, eff_short, ok_short = circular_block_shift_test(
            y_sig[:200], y_sig[:200] + 0.5, t_line[:200], n_perm=200, min_shift_s=5.0, seed=42
        )
        self.assertFalse(ok_short)
        self.assertLess(eff_short, 5.0)

        # Global BH-FDR at q=0.01 must accept true signals and reject marginal/null p-values
        flags, q_adj = benjamini_hochberg_fdr([0.0005, 0.0005, 0.008, 0.25, 0.80], q=0.01)
        self.assertEqual(flags, [True, True, False, False, False])
        self.assertLess(q_adj[0], 0.01)
        self.assertGreater(q_adj[2], 0.01)

    def test_t5_l3_never_populates_block_prefix_or_block_full(self) -> None:
        """T5: uint16_t IPS_SRC_R_L3 forbidden in C11 & Python; S2_L3_CROSSID never enters BLOCK_*."""
        # C11 exported uint16_t contract check
        self.assertTrue(c11_may_admit_block_prefix(SRC_L0_STATIC))
        self.assertFalse(c11_may_admit_block_prefix(SRC_R_L3))
        self.assertFalse(c11_may_admit_block_prefix(SRC_L0_STATIC | SRC_R_L3))
        self.assertFalse(c11_may_admit_block_prefix(SRC_R_DT | SRC_R_L3))

        # End-to-end policy check: 5 confirmed Cross-ID anomalies on 0x100 MUST arm guard
        # and NEVER insert into Cache2_BLOCK_PREFIX or Cache2_BLOCK_FULL!
        sp = _make_synthetic_coupled_split(400, 100, 100)
        art_l1 = fit_and_calibrate_level0_level1(sp, id_mode=L1_MODE_OPEN_PNP)
        id_to_slot = art_l1.l1_engine.id_to_slot
        s2_base = Stage2TemporalHybrid(sp, id_to_slot)
        l3_eng = _build_handcrafted_l3_attn(id_to_slot, tau_soft=3.0, tau_s2=4.0)
        s2_xid = build_stage2_cross_id_hybrid(s2_base, l3_eng)
        caches = IpsCachesC11(128, 64, 64, 64, 64)
        pol = Level3CrossIdPolicy(art_l1, s2_xid, None, l3_eng, caches, m3_cfg=Marco3Config(k_confirm_l3=2))
        pol.warmup_from_trace(sp.cal.can_id[-100:], sp.cal.ts_ns[-100:], sp.cal.payload[-100:])
        # Base static/AR8 returns benign so the verdict is purely S2_L3_CROSSID
        pol.override_s2_fn = lambda cid, p8, ts_ns, g_eff: (0, 0.25, "S2_BASE_OK")

        t_base = int(sp.cal.ts_ns[-1]) + 12_500_000
        # Partners report 120, while 0x100 spoofs valid in-range value 40!
        p_partner = bytes([120, 20, 20, 30, 40, 50, 60, 70])
        p_spoof = bytes([40, 10, 20, 30, 40, 50, 60, 70])
        seq = 1
        for k in range(5):
            tk = t_base + k * 12_500_000
            pol.advance_time(tk)
            # Commit healthy partners
            pol._commit_benign_state(0x101, seq + pol._seq_offset, tk - 1_000_000, p_partner)
            seq += 1
            pol._commit_benign_state(0x102, seq + pol._seq_offset, tk - 500_000, p_partner)
            seq += 1
            # Run 0x100 through Phase A -> B1 -> B2 -> C
            pol.on_phase_a(PhaseAInfo(frame_seq=seq, ts_ns=tk, can_id=0x100))
            b1 = pol.on_phase_b1(PhaseB1Info(frame_seq=seq, ts_ns=tk, can_id=0x100, prefix_5=p_spoof[:5]))
            if b1.decision != Decision.BLOCK_D4:
                b2_info = PhaseB2Info(frame_seq=seq, ts_ns=tk, can_id=0x100, payload_8=p_spoof, b1_decision=b1.decision)
                b2 = pol.on_phase_b2(b2_info)
                if b2.decision != Decision.BLOCK_D7:
                    pol.on_phase_c_eof(b2_info, b2.decision)
            seq += 1
            pol.advance_time(tk + 1_000_000)

        self.assertGreaterEqual(pol.l3_s2_confirmations, 1)
        self.assertGreaterEqual(pol.l3_guard_blocks, 1)
        # MUST NOT be in Cache2_BLOCK_PREFIX or Cache2_BLOCK_FULL!
        now_chk = t_base + 5 * 12_500_000
        self.assertEqual(caches.lookup_block_prefix(0x100, p_spoof[:5], now_chk).hit, 0)
        self.assertEqual(caches.lookup_block_full(0x100, p_spoof, now_chk).hit, 0)

    def test_t6a_and_t6b_blame_isolation_and_partner_recovery(self) -> None:
        """T6a & T6b: suspect_masked + T1 local mask isolate corrupted partner A; benign verdict recovers A."""
        id_to_slot = {0x100: 0, 0x101: 1, 0x102: 2, 0x200: 3}
        eng = _build_handcrafted_l3_attn(id_to_slot)

        # Partner 1 (0x101) has corrupted value 20; Partner 2 (0x102) has true value 120
        eng.t2_commit_kv(1, 1, 10_000_000, bytes([20, 20, 20, 30, 40, 50, 60, 70]), clear_suspect=True)
        eng.t2_commit_kv(2, 2, 10_000_000, bytes([120, 20, 20, 30, 40, 50, 60, 70]), clear_suspect=True)

        # Without blame isolation: average of 20 and 120 = 70
        ra_both = eng.eval_phase_a(0, seq_t=5, ts_ns=11_000_000)
        self.assertAlmostEqual(float(ra_both.pred_l3[0]), 70.0, places=2)

        # T6a (Thread-1 local micro-window): masks partner 1 immediately before Thread 2 publishes
        eng.t1_set_local_suspect(1, 13_000_000)
        ra_t1 = eng.eval_phase_a(0, seq_t=6, ts_ns=11_500_000)
        self.assertEqual(ra_t1.valid_partners_count, 1)
        self.assertAlmostEqual(float(ra_t1.pred_l3[0]), 120.0, places=2)
        eng.t1_set_local_suspect(1, 0)

        # T6a (Thread-2 sole-writer suspect_masked=1): masks partner 1 for all other IDs
        eng.t2_set_suspect_mask(1, True)
        ra_t2 = eng.eval_phase_a(0, seq_t=7, ts_ns=12_000_000)
        self.assertEqual(ra_t2.valid_partners_count, 1)
        self.assertAlmostEqual(float(ra_t2.pred_l3[0]), 120.0, places=2)

        # T6b: Clean recovery in full policy after isolated unconfirmed SOFT_SUSPECT on partner 0x101!
        sp = _make_synthetic_coupled_split(400, 100, 100)
        art_l1 = fit_and_calibrate_level0_level1(sp, id_mode=L1_MODE_OPEN_PNP)
        its = art_l1.l1_engine.id_to_slot
        s2_base = Stage2TemporalHybrid(sp, its)
        l3_pol_eng = _build_handcrafted_l3_attn(its, tau_soft=3.0, tau_s2=4.0)
        s2_xid = build_stage2_cross_id_hybrid(s2_base, l3_pol_eng)
        caches = IpsCachesC11(128, 64, 64, 64, 64)
        pol = Level3CrossIdPolicy(art_l1, s2_xid, None, l3_pol_eng, caches)
        pol.warmup_from_trace(sp.cal.can_id[-100:], sp.cal.ts_ns[-100:], sp.cal.payload[-100:])

        # Force Stage 2 to return benign (is_anom=0) for an isolated suspect on 0x101
        pol.override_s2_fn = lambda cid, p8, ts_ns, g_eff: (0, 0.25, "S2_BENIGN_OVERRIDE")
        t0 = int(sp.cal.ts_ns[-1]) + 12_500_000
        p_ok = bytes([95, 20, 20, 30, 40, 50, 60, 70])
        seq_ev = 5 + pol._seq_offset
        pol._enqueue_stage2(ts_ns=t0, seq=seq_ev, cid=0x101, p8=p_ok, src_mask=SRC_R_L3, g_eff=1)

        # While pending in Q_max, 0x101 MUST be masked (only partner 0x102 contributes)
        ra_pend = l3_pol_eng.eval_phase_a(its[0x100], seq_t=seq_ev + 5, ts_ns=t0 + 50_000)
        self.assertEqual(ra_pend.valid_partners_count, 1)

        # After Stage 2 finishes benign verdict -> Thread 2 clears suspect_masked[0x101] = 0!
        pol.advance_time(t0 + 500_000)
        ra_rec = l3_pol_eng.eval_phase_a(its[0x100], seq_t=seq_ev + 6, ts_ns=t0 + 600_000)
        self.assertEqual(ra_rec.valid_partners_count, 2)

    def test_t7_shadow_admit_deferred_kv_commit(self) -> None:
        """T7: SRC_SHADOW_ADMIT MUST NOT update PerIdKVCache before Stage 2 confirms is_anom==0."""
        sp = _make_synthetic_coupled_split(400, 100, 100)
        art_l1 = fit_and_calibrate_level0_level1(sp, id_mode=L1_MODE_OPEN_PNP)
        its = art_l1.l1_engine.id_to_slot
        s2_base = Stage2TemporalHybrid(sp, its)
        l3_eng = _build_handcrafted_l3_attn(its)
        s2_xid = build_stage2_cross_id_hybrid(s2_base, l3_eng)
        caches = IpsCachesC11(128, 64, 64, 64, 64)
        pol = Level3CrossIdPolicy(art_l1, s2_xid, None, l3_eng, caches, enable_shadow_allow_admission=True)
        pol.warmup_from_trace(sp.cal.can_id[-100:], sp.cal.ts_ns[-100:], sp.cal.payload[-100:])

        t0 = int(sp.cal.ts_ns[-1]) + 12_500_000
        # Seed known baseline value 80 in both partners
        p80 = bytes([80, 20, 20, 30, 40, 50, 60, 70])
        pol._commit_benign_state(0x101, 1 + pol._seq_offset, t0 - 2_000_000, p80)
        pol._commit_benign_state(0x102, 2 + pol._seq_offset, t0 - 2_000_000, p80)

        # Send poisoned 0x101 frame (D0=140) under clean B1 -> enters SRC_SHADOW_ADMIT, rejected by S2!
        pol.override_s2_fn = lambda cid, p8, ts_ns, g_eff: (1, -0.55, "S2_POISON_REJECT")
        p_bad = bytes([140, 20, 20, 30, 40, 50, 60, 70])
        pol._cur_allow_hit = False
        pol._cur_suffix_diverged = False
        pol._cur_in_quarantine = False
        pol.on_phase_c_eof(
            PhaseB2Info(frame_seq=10, ts_ns=t0, can_id=0x101, payload_8=p_bad, b1_decision=Decision.ALLOW),
            Decision.ALLOW,
        )
        # Immediately after EOF (before S2 finishes), KV MUST still hold 80 (not 140)!
        ra_mid = l3_eng.eval_phase_a(its[0x100], seq_t=20 + pol._seq_offset, ts_ns=t0 + 50_000)
        self.assertAlmostEqual(float(ra_mid.pred_l3[0]), 80.0, places=2)

        # After S2 rejects it, KV MUST STILL hold 80!
        pol.advance_time(t0 + 500_000)
        ra_rej = l3_eng.eval_phase_a(its[0x100], seq_t=21 + pol._seq_offset, ts_ns=t0 + 600_000)
        self.assertAlmostEqual(float(ra_rej.pred_l3[0]), 80.0, places=2)

        # Now send truly benign 0x101 frame (D0=120) confirmed is_anom==0 -> updates KV ONLY after S2!
        pol.override_s2_fn = lambda cid, p8, ts_ns, g_eff: (0, 0.25, "S2_OK")
        p120 = bytes([120, 20, 20, 30, 40, 50, 60, 70])
        pol.on_phase_c_eof(
            PhaseB2Info(frame_seq=30, ts_ns=t0 + 1_000_000, can_id=0x101, payload_8=p120, b1_decision=Decision.ALLOW),
            Decision.ALLOW,
        )
        ra_before = l3_eng.eval_phase_a(its[0x100], seq_t=40 + pol._seq_offset, ts_ns=t0 + 1_050_000)
        self.assertAlmostEqual(float(ra_before.pred_l3[0]), 80.0, places=2)

        pol.advance_time(t0 + 1_500_000)
        ra_after = l3_eng.eval_phase_a(its[0x100], seq_t=41 + pol._seq_offset, ts_ns=t0 + 1_600_000)
        # Partner 1 now 120, partner 2 still 80 -> avg ~100!
        self.assertGreater(float(ra_after.pred_l3[0]), 95.0)

    def test_t8_blocking_stage2_uses_immutable_causal_snapshot(self) -> None:
        """T8 [BLOCKING]: Mutating PerIdKVCache with future frames while job sits in Q_max MUST NOT alter S2 verdict."""
        sp = _make_synthetic_coupled_split(400, 100, 100)
        art_l1 = fit_and_calibrate_level0_level1(sp, id_mode=L1_MODE_OPEN_PNP)
        its = art_l1.l1_engine.id_to_slot
        s2_base = Stage2TemporalHybrid(sp, its)
        l3_eng = _build_handcrafted_l3_attn(its, tau_soft=3.0, tau_s2=4.0)
        s2_xid = build_stage2_cross_id_hybrid(s2_base, l3_eng)

        # Structural verification: Stage2CrossIdHybrid holds ZERO reference to Level3CrossIdC / PerIdKVCache!
        for attr_val in vars(s2_xid).values():
            self.assertNotIsInstance(attr_val, Level3CrossIdC)

        caches = IpsCachesC11(128, 64, 64, 64, 64)
        tcfg = ThreeCacheConfig(stage2_sim_latency_ns=2_000_000)  # 2 ms async Stage-2 queue delay
        pol = Level3CrossIdPolicy(
            art_l1, s2_xid, None, l3_eng, caches,
            m3_cfg=Marco3Config(k_confirm_l3=1),
            cache_cfg=tcfg,
        )
        pol.warmup_from_trace(sp.cal.can_id[-100:], sp.cal.ts_ns[-100:], sp.cal.payload[-100:])
        # Make static/AR8 base say benign so verdict depends 100% on L3CausalSnapshot!
        pol.override_s2_fn = lambda cid, p8, ts_ns, g_eff: (0, 0.25, "S2_BASE_OK")

        t0 = int(sp.cal.ts_ns[-1]) + 12_500_000
        # Partners at t0 report 120; 0x100 spoofs 40 -> huge Cross-ID contradiction!
        p120 = bytes([120, 20, 20, 30, 40, 50, 60, 70])
        p40 = bytes([40, 10, 20, 30, 40, 50, 60, 70])
        pol._commit_benign_state(0x101, 1 + pol._seq_offset, t0 - 1_000_000, p120)
        pol._commit_benign_state(0x102, 2 + pol._seq_offset, t0 - 1_000_000, p120)

        pol.on_phase_a(PhaseAInfo(frame_seq=5, ts_ns=t0, can_id=0x100))
        b1 = pol.on_phase_b1(PhaseB1Info(frame_seq=5, ts_ns=t0, can_id=0x100, prefix_5=p40[:5]))
        self.assertEqual(b1.decision, Decision.SOFT_SUSPECT)
        pol.on_phase_c_eof(
            PhaseB2Info(frame_seq=5, ts_ns=t0, can_id=0x100, payload_8=p40, b1_decision=b1.decision),
            Decision.SOFT_SUSPECT,
        )

        # WHILE the job sits in Q_max (before t0 + 2ms), mutate PerIdKVCache with FUTURE frames
        # agreeing completely with D0=40 (so live KV re-read would return R_L3 == 0.0!)
        p40_p = bytes([40, 20, 20, 30, 40, 50, 60, 70])
        l3_eng.t2_commit_kv(its[0x101], 100 + pol._seq_offset, t0 + 500_000, p40_p, clear_suspect=True)
        l3_eng.t2_commit_kv(its[0x102], 101 + pol._seq_offset, t0 + 500_000, p40_p, clear_suspect=True)
        # Confirm live PerIdKVCache now predicts 40.0!
        ra_mut = l3_eng.eval_phase_a(its[0x100], seq_t=105 + pol._seq_offset, ts_ns=t0 + 1_000_000)
        self.assertAlmostEqual(float(ra_mut.pred_l3[0]), 40.0, places=2)

        # Advance time to t0 + 2.5ms: Stage 2 MUST STILL confirm S2_L3_CROSSID from immutable snapshot!
        pol.advance_time(t0 + 2_500_000)
        self.assertEqual(pol.l3_s2_confirmations, 1)

    def test_t9_sim_phase_a_budget_and_d4_spillover(self) -> None:
        """T9: sim_can_v2 tracks `deadline_misses_phase_a` and adds physical spillover to `b1_out.exec_ns`."""
        trace = CanTrace(
            name="t9_trace",
            ts_ns=np.array([1_000_000, 20_000_000], dtype=np.int64),
            can_id=np.array([0x100, 0x100], dtype=np.uint16),
            payload=np.zeros((2, 8), dtype=np.uint8),
            label=np.array([1, 1], dtype=np.uint8),
            attack_group=np.array([1, 1], dtype=np.int32),
        )

        class _MockSpillPolicy:
            def __init__(self, pa_ns: int, pb1_ns: int) -> None:
                self.pa_ns = pa_ns
                self.pb1_ns = pb1_ns

            def advance_time(self, sim_t_ns: int) -> None:
                pass

            def on_phase_a(self, info: PhaseAInfo) -> Optional[PhaseOutcome]:
                return PhaseOutcome(Decision.ALLOW, exec_ns=self.pa_ns)

            def on_phase_b1(self, info: PhaseB1Info) -> PhaseOutcome:
                return PhaseOutcome(Decision.BLOCK_D4, exec_ns=self.pb1_ns)

            def on_phase_b2(self, info: PhaseB2Info) -> PhaseOutcome:
                return PhaseOutcome(Decision.ALLOW, exec_ns=0)

            def on_phase_c_eof(self, info: PhaseB2Info, final_decision: Decision) -> None:
                pass

            def on_wire_abort(self, frame_seq: int, ts_ns: int, can_id: int, aborted_at: str) -> None:
                pass

            def get_policy_counters(self) -> Dict[str, int]:
                return {"stage2_dispatches": 0, "stage2_queue_drops": 0, "late_s2_state_skips": 0}

        # With hw_overhead=10us, phase_a_margin=10us: code_budget_phase_a=60us, code_budget_d4=76us
        cfg = SimConfigV2(hw_overhead_ns=10_000, separate_attacker_ecu=True)
        self.assertEqual(cfg.code_budget_phase_a_ns, 60_000)
        self.assertEqual(cfg.code_budget_d4_ns, 76_000)

        # Case 1: Phase A = 75us (overflow = 15us) + Phase B1 = 65us -> effective 80us > 76us -> D4 miss!
        m_miss = run_can_simulation_v2(trace, _MockSpillPolicy(75_000, 65_000), cfg)
        self.assertEqual(m_miss.deadline_misses_phase_a, 2)
        self.assertEqual(m_miss.deadline_misses_d4, 2)
        self.assertEqual(m_miss.attack_frames_delivered_total, 2)

        # Case 2: Phase A = 75us (overflow = 15us) + Phase B1 = 50us -> effective 65us <= 76us -> D4 OK!
        m_ok = run_can_simulation_v2(trace, _MockSpillPolicy(75_000, 50_000), cfg)
        self.assertGreaterEqual(m_ok.deadline_misses_phase_a, 2)
        self.assertEqual(m_ok.deadline_misses_d4, 0)
        self.assertEqual(m_ok.attack_frames_delivered_total, 0)

    def test_t10_cadence_adaptive_confirm_guard_and_zero_latchup(self) -> None:
        """T10: Fast (12.5ms) & slow (250ms) IDs both reach k_confirm=2, block Freeze, and self-heal."""
        sp = _make_synthetic_coupled_split(n_train=600, n_cal=200, n_test=400)
        art_l1 = fit_and_calibrate_level0_level1(sp, id_mode=L1_MODE_OPEN_PNP, alpha_hard_total=0.0001)
        # Disable L0_HARD on the 4-ID synthetic sine wave so benign Bus-Off==0 tests strictly Level 3!
        art_l1.tau_l0_hard_q8 = 0
        its = art_l1.l1_engine.id_to_slot
        s2_base = Stage2TemporalHybrid(sp, its)

        for target_cid, expected_min_blocks in [(0x100, 15), (0x200, 3)]:
            l3_eng = _build_handcrafted_l3_attn(its, tau_soft=3.0, tau_s2=4.0)
            s2_xid = build_stage2_cross_id_hybrid(s2_base, l3_eng)
            caches = IpsCachesC11(128, 64, 64, 64, 64)
            pol = Level3CrossIdPolicy(
                art_l1, s2_xid, None, l3_eng, caches,
                m3_cfg=Marco3Config(k_confirm_l3=2),
                exec_l3_phase_a_sampler=lambda: 1_500,
                exec_l3_phase_b1_sampler=lambda: 60,
            )
            pol.warmup_from_trace(sp.cal.can_id[-150:], sp.cal.ts_ns[-150:], sp.cal.payload[-150:])
            # Base static/AR8 returns benign so T10 isolates L3 adaptive confirm/guard & self-healing!
            pol.override_s2_fn = lambda cid, p8, ts_ns, g_eff: (0, 0.25, "S2_BASE_OK")

            # True Plateau-Freeze on target_cid during the active rising/falling wave,
            # followed by clean benign recovery!
            pay = sp.test.payload.copy()
            lbl = np.zeros(len(sp.test), dtype=np.uint8)
            grp = np.zeros(len(sp.test), dtype=np.int32)
            pos = np.flatnonzero(sp.test.can_id == target_cid)
            sk = 20 if target_cid == 0x100 else 1
            ek = sk + (120 if target_cid == 0x100 else 8)
            anchor_val = pay[int(pos[sk - 1]), 0]
            for k in range(sk, ek):
                idx = int(pos[k])
                pay[idx, 0] = anchor_val
                lbl[idx] = 1
                grp[idx] = 1

            tr_atk = CanTrace(
                name=f"t10_0x{target_cid:03X}",
                ts_ns=sp.test.ts_ns,
                can_id=sp.test.can_id,
                payload=pay,
                label=lbl,
                attack_group=grp,
            )
            sim_cfg = SimConfigV2(hw_overhead_ns=10_000, separate_attacker_ecu=True)
            m = run_can_simulation_v2(tr_atk, pol, sim_cfg)

            self.assertEqual(m.deadline_misses_phase_a, 0)
            self.assertEqual(m.deadline_misses_d4, 0)
            self.assertGreaterEqual(pol.l3_s2_confirmations, 1, f"Failed k_confirm=2 on 0x{target_cid:03X}")
            self.assertGreaterEqual(pol.l3_guard_blocks, expected_min_blocks, f"Too few L3 guard blocks on 0x{target_cid:03X}")
            self.assertEqual(m.benign_ecu_bus_off_events, 0, f"Benign Bus-Off latch-up on 0x{target_cid:03X}!")
            self.assertGreaterEqual(pol.l3_guard_self_heals, 1, f"Guard did not self-heal on 0x{target_cid:03X}")

        # Orthogonal L3 confirmation guard: an unrelated static/domain anomaly on the same slow ID
        # (`0x200`) MUST NOT shadow `S2_L3_CROSSID` confirmation or populate `Cache2_BLOCK_PREFIX`!
        l3_orth = _build_handcrafted_l3_attn(its, tau_soft=3.0, tau_s2=4.0)
        s2_orth = build_stage2_cross_id_hybrid(s2_base, l3_orth)
        caches_orth = IpsCachesC11(128, 64, 64, 64, 64)
        pol_orth = Level3CrossIdPolicy(
            art_l1, s2_orth, None, l3_orth, caches_orth,
            m3_cfg=Marco3Config(k_confirm_l3=2),
            exec_l3_phase_a_sampler=lambda: 1_500,
            exec_l3_phase_b1_sampler=lambda: 60,
        )
        pol_orth.warmup_from_trace(sp.cal.can_id[-150:], sp.cal.ts_ns[-150:], sp.cal.payload[-150:])
        pol_orth.override_s2_fn = lambda cid, p8, ts_ns, g_eff: (
            (1, -0.05, "S2_DOMAIN_VIOL_PREFIX") if cid == 0x200 else (0, 0.25, "S2_BASE_OK")
        )
        m_orth = run_can_simulation_v2(tr_atk, pol_orth, SimConfigV2(hw_overhead_ns=10_000, separate_attacker_ecu=True))
        self.assertGreaterEqual(pol_orth.l3_s2_confirmations, 1, "Unrelated S2_DOMAIN_VIOL_PREFIX shadowed L3!")
        self.assertGreaterEqual(pol_orth.l3_guard_blocks, 3, "Orthogonal L3 guard did not block slow ID!")
        self.assertEqual(pol_orth.block_prefix_hits, 0, "SRC_R_L3 must NEVER admit into Cache2_BLOCK_PREFIX!")
        self.assertEqual(m_orth.benign_ecu_bus_off_events, 0)

    def test_t11_min_partner_support_and_t2_sole_writer_guard(self) -> None:
        """T11: Minimum Partner Support (`valid_partners_count >= 2`) suppresses 1-vs-1 ties;
        verifies `TTL_L3_guard >= 100 ms` AND strict Thread-2 sole-writer on `_id_l3_guard_until_ns`."""
        sp = _make_synthetic_coupled_split(n_train=400, n_cal=100, n_test=100)
        art_l1 = fit_and_calibrate_level0_level1(sp, id_mode=L1_MODE_OPEN_PNP, alpha_hard_total=0.0001)
        art_l1.tau_l0_hard_q8 = 0
        its = art_l1.l1_engine.id_to_slot
        s2_base = Stage2TemporalHybrid(sp, its)
        l3_eng = _build_handcrafted_l3_attn(its, tau_soft=3.0, tau_s2=4.0)
        s2_xid = build_stage2_cross_id_hybrid(s2_base, l3_eng)
        caches = IpsCachesC11(128, 64, 64, 64, 64)
        pol = Level3CrossIdPolicy(
            art_l1, s2_xid, None, l3_eng, caches,
            m3_cfg=Marco3Config(k_confirm_l3=2, min_valid_partners=2),
        )
        pol.override_s2_fn = lambda cid, p8, ts_ns, g_eff: (0, 0.25, "S2_BASE_OK")

        # Verify TTL_L3_guard floor >= 100 ms (>= 2x 50 ms Bus-Off recovery cooldown)
        self.assertGreaterEqual(pol._guard_ttl_l3_ns(0x100), 100_000_000)

        # Commit ONLY 1 partner (0x101) — partner 0x102 is silent (valid_partners_count == 1)!
        t0 = 10_000_000_000
        p120 = bytes([120, 20, 20, 30, 40, 50, 60, 70])
        p40 = bytes([40, 10, 20, 30, 40, 50, 60, 70])
        l3_eng.t2_commit_kv(its[0x101], 1, t0 - 1_000_000, p120, clear_suspect=True)

        # Send 5 contradicting frames of 0x100 with ONLY 1 witness (1-vs-1 tie!)
        for k in range(5):
            tk = t0 + k * 12_500_000
            pol.advance_time(tk)
            l3_eng.t2_commit_kv(its[0x101], 2 + 2 * k, tk - 500_000, p120, clear_suspect=True)
            pol.on_phase_a(PhaseAInfo(frame_seq=3 + 2 * k, ts_ns=tk, can_id=0x100))
            b1 = pol.on_phase_b1(PhaseB1Info(frame_seq=3 + 2 * k, ts_ns=tk, can_id=0x100, prefix_5=p40[:5]))
            self.assertNotEqual(b1.reason, "L3_CROSSID_GUARD_BLOCK")
            pol.advance_time(tk + 500_000)

        # 1-vs-1 tie MUST be suppressed by minimum partner support (never confirm, never block!)
        self.assertGreaterEqual(pol.l3_low_support_suppressed, 5)
        self.assertEqual(pol.l3_s2_confirmations, 0)
        self.assertEqual(pol.l3_guard_blocks, 0)
        # Stage 2 direct check also rejects 1-partner snapshot as S2_L3_INSUFFICIENT_SUPPORT
        an, _sc, rsn = s2_xid.eval_l3_snapshot_only(0x100, pol._cur_l3_snap, min_valid_partners=2)
        self.assertEqual(an, 0)
        self.assertEqual(rsn, "S2_L3_INSUFFICIENT_SUPPORT")

        # Strict Thread-2 sole-writer invariant on `_id_l3_guard_until_ns`:
        # Thread 1 (`on_phase_b1`) MUST NEVER mutate `_id_l3_guard_until_ns` directly!
        t_g = t0 + 100_000_000
        l3_eng.t2_commit_kv(its[0x101], 100, t_g - 500_000, p120, clear_suspect=True)
        l3_eng.t2_commit_kv(its[0x102], 101, t_g - 500_000, p120, clear_suspect=True)
        pol._id_l3_guard_gen[0x100] = 1
        pol._id_l3_guard_until_ns[0x100] = t_g + 100_000_000
        snap_before = dict(pol._id_l3_guard_until_ns)
        # 1) Guard block emits T1->T2 REFRESH event without mutating `_id_l3_guard_until_ns` in T1
        pol.on_phase_a(PhaseAInfo(frame_seq=102, ts_ns=t_g + 10_000_000, can_id=0x100))
        b_blk = pol.on_phase_b1(PhaseB1Info(frame_seq=102, ts_ns=t_g + 10_000_000, can_id=0x100, prefix_5=p40[:5]))
        self.assertEqual(b_blk.reason, "L3_CROSSID_GUARD_BLOCK")
        self.assertEqual(pol._id_l3_guard_until_ns, snap_before)
        pol.advance_time(t_g + 10_500_000)  # Thread 2 drains REFRESH event
        self.assertGreater(pol._id_l3_guard_until_ns[0x100], snap_before[0x100])
        # 2) Coherent benign frame self-heals immediately in T1 without mutating `_id_l3_guard_until_ns`
        snap_pre_heal = dict(pol._id_l3_guard_until_ns)
        pol.on_phase_a(PhaseAInfo(frame_seq=103, ts_ns=t_g + 22_000_000, can_id=0x100))
        b_ok = pol.on_phase_b1(PhaseB1Info(frame_seq=103, ts_ns=t_g + 22_000_000, can_id=0x100, prefix_5=p120[:5]))
        self.assertEqual(b_ok.decision, Decision.ALLOW)
        self.assertEqual(pol._id_l3_guard_until_ns, snap_pre_heal)  # T1 did NOT pop directly!
        pol.advance_time(t_g + 22_500_000)  # Thread 2 drains HEAL event
        self.assertNotIn(0x100, pol._id_l3_guard_until_ns)


if __name__ == "__main__":
    unittest.main(verbosity=2)
