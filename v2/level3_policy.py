"""Marco 3 — Stage2CrossIdHybrid and Level3CrossIdPolicy (Integrated L0+L1+L2+L3).

Enforces every contract frozen in `docs/marco3_spec.md` Sections 3, 4, and 6:
  - Phase A (`ID+DLC -> D4`, 60 us budget): ID-triggered C11 `level3_eval_phase_a()`
    over lock-free `PerIdKvTripleBuf` (or `L3Fifo16TripleBuf` ablation), with real C
    `CLOCK_MONOTONIC_RAW` latency sampling and physical spillover to Phase B1.
  - Phase B1 (after `D4`): O(1) C11 residual `R_L3` evaluated BEFORE `Cache2_ALLOW`
    so frozen/stale valid payloads cannot hide behind `Cache2_ALLOW`.
    Anti-latch-up: NEVER hard-blocks frame 1; fires `BLOCK_D4` (`L3_CROSSID_GUARD_BLOCK`)
    ONLY when a Stage-2-confirmed cadence-adaptive guard is active AND live `R_L3 > tau_L3_soft`.
    Instant benign self-healing on the first coherent frame (`R_L3 <= tau_L3_soft`).
  - Single-writer blame attribution: Thread 2 is the SOLE writer of `_Atomic suspect_masked[128]`;
    Thread 1 maintains private `t1_local_suspect_until_ns[128]` (`2 ms`) covering the T1->T2 window.
  - Immutable `L3CausalSnapshot` (blocking contract T8): `Stage2CrossIdHybrid` evaluates Cross-ID
    confirmation STRICTLY from the immutable `L3CausalSnapshot` captured at `frame_seq`, holding
    ZERO reference to `PerIdKVCache` or `Level3CrossIdC`.
  - Cadence-adaptive hysteresis (`k_confirm = 2`):
      `confirm_window_l3(i) = clip(3.0 * mu_dt_i, 150 ms, 1000 ms)`
      `TTL_L3_guard(i)      = clip(2.5 * mu_dt_i,  30 ms,  650 ms)`
  - Strict anti-poisoning: `SRC_R_L3` and `S2_L3_CROSSID` NEVER populate `Cache2_BLOCK_PREFIX`
    or `Cache2_BLOCK_FULL`; `PerIdKVCache` commits ONLY confirmed benign frames monotonically
    (`seq > last_committed_seq`), deferred on `SRC_SHADOW_ADMIT`.
"""

from __future__ import annotations

import heapq
from dataclasses import dataclass
from typing import Any, Callable, Dict, List, Optional, Tuple

import numpy as np

from ips_caches import IPS_C1_PENDING_SUFFIX, IpsCachesC11, ThreeCacheConfig
from level1_temporal import (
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
    Marco1CalibratedArtifacts,
)
from level2_policy import (
    SRC_DOMAIN_EXCL,
    SRC_R_L2,
    SRC_R_L3,
    Marco2Config,
    Marco2IntegratedPolicy,
    Stage2TemporalHybrid,
)
from level2_predictor import L2_ZONE_SOFT, Level2PredictorC
from level3_cross_id import (
    ImmutableL3Snapshot,
    L3_ZONE_SOFT,
    L3PhaseAResultC,
    Level3CrossIdC,
)
from sim_can_v2 import (
    Decision,
    PhaseAInfo,
    PhaseB1Info,
    PhaseB2Info,
    PhaseOutcome,
)


class Stage2CrossIdHybrid:
    """Stage-2 Hybrid Verifier (`iForest_8B + AR8 + Immutable L3CausalSnapshot`).

    STRUCTURAL T8 GUARANTEE:
      This verifier holds ONLY read-only calibrated thresholds (`tau_l3_soft`, `tau_l3_s2`)
      and NEVER holds a reference to `Level3CrossIdC`, `PerIdKVCache`, `L3Fifo16Ring`, or
      `suspect_masked`. All Cross-ID verdicts depend EXCLUSIVELY on the immutable
      `ImmutableL3Snapshot` captured at `frame_seq`.
    """

    def __init__(
        self,
        base_stage2: Stage2TemporalHybrid,
        tau_l3_soft_by_cid: Dict[int, float],
        tau_l3_s2_by_cid: Dict[int, float],
        mu_dt_ns_by_cid: Dict[int, float],
    ) -> None:
        self.base = base_stage2
        self.tau_l3_soft_by_cid = {int(k): float(v) for k, v in tau_l3_soft_by_cid.items()}
        self.tau_l3_s2_by_cid = {int(k): float(v) for k, v in tau_l3_s2_by_cid.items()}
        self.mu_dt_ns_by_cid = {int(k): float(v) for k, v in mu_dt_ns_by_cid.items()}

    @property
    def memory_bytes(self) -> int:
        return int(self.base.memory_bytes)

    def reset_live_history(self) -> None:
        self.base.reset_live_history()

    def warmup_live(self, ids: np.ndarray, ts: np.ndarray, payloads: np.ndarray) -> None:
        self.base.warmup_live(ids, ts, payloads)

    def commit_live_benign(self, can_id: int, ts_ns: int, payload_8: bytes, seq: int) -> bool:
        return self.base.commit_live_benign(can_id, ts_ns, payload_8, seq=seq)

    def eval_l3_snapshot_only(
        self,
        can_id: int,
        l3_snapshot: Optional[ImmutableL3Snapshot],
        min_valid_partners: int = 2,
    ) -> Tuple[int, float, str]:
        """Evaluate Cross-ID contradiction strictly from immutable `l3_snapshot` (zero KV access!).

        Enforces Minimum Partner Support (`valid_partners_count >= min_valid_partners`, default 2)
        so a 1-vs-1 tie between two nodes cannot falsely blame or Bus-Off a healthy partner.
        Note: this is a minimum context-support requirement (anti-1v1 tie guard), NOT formal
        Byzantine agreement across independent ECUs.
        """
        if l3_snapshot is None or not l3_snapshot.l3_available:
            return 0, 0.20, "S2_L3_UNAVAIL"
        if int(l3_snapshot.valid_partners_count) < int(min_valid_partners):
            return 0, 0.20, "S2_L3_INSUFFICIENT_SUPPORT"
        tau_soft = self.tau_l3_soft_by_cid.get(int(can_id))
        tau_s2 = self.tau_l3_s2_by_cid.get(int(can_id))
        if tau_soft is None or tau_s2 is None:
            return 0, 0.20, "S2_L3_UNCAL"
        r = float(l3_snapshot.r_l3_prefix)
        if r > tau_s2:
            sc = -min(0.65, 0.30 + 0.05 * (r - tau_s2))
            return 1, sc, "S2_L3_CROSSID"
        if r > tau_soft:
            return 1, -0.25, "S2_L3_CROSSID"
        return 0, 0.20, "S2_L3_OK"

    def eval_one(
        self,
        can_id: int,
        payload_8: bytes,
        ts_ns: int = 0,
        g_eff: int = 1,
        l3_snapshot: Optional[ImmutableL3Snapshot] = None,
    ) -> Tuple[int, float, str]:
        """Unified Stage-2 check: static 8B + AR8 + immutable Cross-ID snapshot."""
        is_anom, score, reason = self.base.eval_one(can_id, payload_8, ts_ns=ts_ns, g_eff=g_eff)
        if is_anom == 1:
            return is_anom, score, reason
        l3_anom, l3_score, l3_reason = self.eval_l3_snapshot_only(can_id, l3_snapshot)
        if l3_anom == 1:
            return 1, l3_score, l3_reason
        return is_anom, score, reason


def build_stage2_cross_id_hybrid(
    base_stage2: Stage2TemporalHybrid,
    l3_eng: Level3CrossIdC,
) -> Stage2CrossIdHybrid:
    """Extract immutable read-only calibration parameters from `l3_eng` without passing `l3_eng`."""
    slot_to_id = {sl: cid for cid, sl in l3_eng.id_to_slot.items()}
    tau_soft: Dict[int, float] = {}
    tau_s2: Dict[int, float] = {}
    mu_dt: Dict[int, float] = {}
    for sl, cdict in l3_eng.calibrated_slots.items():
        cid = slot_to_id.get(sl)
        if cid is None:
            continue
        tau_soft[cid] = float(cdict["tau_l3_soft"])
        tau_s2[cid] = float(cdict["tau_l3_s2"])
        mu_dt[cid] = float(l3_eng.slot_mu_dt_ns.get(sl, 20_000_000.0))
    return Stage2CrossIdHybrid(base_stage2, tau_soft, tau_s2, mu_dt)


@dataclass
class Marco3Config:
    """Policy parameters for Level 3 Cross-ID integrated with Marco 2 (`AR4_i16_k2`)."""

    k_confirm_l3: int = 2
    min_valid_partners: int = 2                  # Minimum partner support (>=2 valid partners; anti-1v1 tie guard)
    t1_local_suspect_window_ns: int = 2_000_000  # 2 ms T1->T2 micro-window
    enable_l3_guard: bool = True
    enable_blame_isolation: bool = True


class Level3CrossIdPolicy(Marco2IntegratedPolicy):
    """Full Marco 3 Integrated Policy (`L0 + L1 + C11 Caches + L2 AR4_i16 + L3 Cross-ID`)."""

    def __init__(
        self,
        art_l1: Marco1CalibratedArtifacts,
        stage2_xid: Stage2CrossIdHybrid,
        l2_eng: Optional[Level2PredictorC],
        l3_eng: Level3CrossIdC,
        caches: IpsCachesC11,
        m2_cfg: Optional[Marco2Config] = None,
        m3_cfg: Optional[Marco3Config] = None,
        cache_cfg: Optional[ThreeCacheConfig] = None,
        enable_shadow_allow_admission: bool = True,
        exec_d4_sampler: Optional[Callable[[], int]] = None,
        exec_l1_sampler: Optional[Callable[[], int]] = None,
        exec_l2_sampler: Optional[Callable[[], int]] = None,
        exec_cache_sampler: Optional[Callable[[], int]] = None,
        exec_d7_sampler: Optional[Callable[[], int]] = None,
        exec_l3_phase_a_sampler: Optional[Callable[[], int]] = None,
        exec_l3_phase_b1_sampler: Optional[Callable[[], int]] = None,
    ) -> None:
        resolved_m2_cfg = m2_cfg or Marco2Config(
            k_confirm_block=2, id_traj_guard_ttl_ns=30_000_000, enable_id_traj_guard=True
        )
        if cache_cfg is not None:
            resolved_m2_cfg = Marco2Config(
                k_confirm_block=resolved_m2_cfg.k_confirm_block,
                confirm_window_ns=resolved_m2_cfg.confirm_window_ns,
                id_traj_guard_ttl_ns=resolved_m2_cfg.id_traj_guard_ttl_ns,
                enable_id_traj_guard=resolved_m2_cfg.enable_id_traj_guard,
                cache_cfg=cache_cfg,
            )
        super().__init__(
            l1_artifacts=art_l1,
            stage2=stage2_xid.base,
            l2_eng=l2_eng,
            caches=caches,
            cfg=resolved_m2_cfg,
            enable_shadow_allow_admission=enable_shadow_allow_admission,
            exec_d4_sampler=exec_d4_sampler,
            exec_l1_sampler=exec_l1_sampler,
            exec_l2_sampler=exec_l2_sampler,
            exec_cache_sampler=exec_cache_sampler,
            exec_d7_sampler=exec_d7_sampler,
        )
        self.stage2_xid = stage2_xid
        self.l3 = l3_eng
        self.m3_cfg = m3_cfg or Marco3Config()
        self._exec_l3_a_sampler = exec_l3_phase_a_sampler
        self._exec_l3_b1_sampler = exec_l3_phase_b1_sampler

        # Thread-1 private Phase A result, snapshot, and local self-heal generation map
        # (Thread 1 NEVER mutates Thread-2-owned `_id_l3_guard_until_ns`!)
        self._cur_l3_a: Optional[L3PhaseAResultC] = None
        self._cur_l3_snap: Optional[ImmutableL3Snapshot] = None
        self._t1_guard_healed_gen: Dict[int, int] = {}
        self._t1_to_t2_guard_events: List[Tuple[str, int, int, int]] = []  # (kind, cid, ts_ns, gen)

        # Thread-2 SOLE-WRITER cadence-adaptive confirmation & Cross-ID guard tables
        self._id_l3_confirm: Dict[int, Tuple[int, int]] = {}
        self._id_l3_guard_until_ns: Dict[int, int] = {}
        self._id_l3_guard_gen: Dict[int, int] = {}
        self._s2_l3_snapshots: Dict[Tuple[int, int], Optional[ImmutableL3Snapshot]] = {}
        self._t2_pending_suspect_by_slot: Dict[int, int] = {}

        # Level 3 telemetry counters
        self.l3_phase_a_evals = 0
        self.l3_phase_a_available = 0
        self.l3_valid_zero_fallbacks = 0
        self.l3_soft_triggers = 0
        self.l3_low_support_suppressed = 0
        self.l3_guard_blocks = 0
        self.l3_guard_self_heals = 0
        self.l3_s2_confirmations = 0
        self.l3_kv_commits = 0
        self.l3_kv_late_skips = 0

    def _sample_l3_a_ns(self) -> int:
        return int(self._exec_l3_a_sampler()) if self._exec_l3_a_sampler is not None else 1_500

    def _sample_l3_b1_ns(self) -> int:
        return int(self._exec_l3_b1_sampler()) if self._exec_l3_b1_sampler is not None else 60

    def _confirm_window_l3_ns(self, cid: int) -> int:
        mu_dt = self.stage2_xid.mu_dt_ns_by_cid.get(cid, 20_000_000.0)
        return int(np.clip(3.0 * mu_dt, 150_000_000.0, 1_000_000_000.0))

    def _guard_ttl_l3_ns(self, cid: int) -> int:
        # Floor = 100 ms (>= 2x CAN 2.0A 50 ms Bus-Off recovery cooldown so guard never
        # expires while attacker ECU recovers from Bus-Off; instant self-heal on R_L3 <= tau!)
        mu_dt = self.stage2_xid.mu_dt_ns_by_cid.get(cid, 20_000_000.0)
        return int(np.clip(2.5 * mu_dt, 100_000_000.0, 650_000_000.0))

    def _bump_confirm_adaptive(
        self, table: Dict[int, Tuple[int, int]], cid: int, now_ns: int, win_ns: int
    ) -> int:
        prev_cnt, prev_t = table.get(cid, (0, -1))
        if prev_t >= 0 and (now_ns - prev_t) <= win_ns:
            cnt = prev_cnt + 1
        else:
            cnt = 1
        table[cid] = (cnt, now_ns)
        return cnt

    def warmup_from_trace(self, ids: np.ndarray, ts: np.ndarray, payloads: np.ndarray) -> None:
        self.l3.reset_state()
        super().warmup_from_trace(ids, ts, payloads)
        for i in range(len(ids)):
            cid = int(ids[i])
            sl = self.l1.id_to_slot.get(cid, -1)
            if sl >= 0:
                self.l3.t2_commit_kv(sl, i + 1, int(ts[i]), payloads[i].tobytes(), clear_suspect=True)

    def _commit_benign_state(self, cid: int, seq: int, ts_ns: int, p8: bytes) -> None:
        sl = self.l1.id_to_slot.get(cid, -1)
        if sl >= 0:
            if self.l2 is not None:
                ok = self.l2.t2_commit_and_precompute(self.caches, sl, seq, ts_ns, p8)
            else:
                ok = self.caches.t2_commit_temporal(sl, seq, ts_ns, p8)
            if not ok:
                self.late_s2_state_skips += 1
                self.l3_kv_late_skips += 1
                return
            # Sole writer (Thread 2): strictly monotonic KV commit & clear blame mask if unguarded
            guard_active = ts_ns <= self._id_l3_guard_until_ns.get(cid, -1)
            kv_ok = self.l3.t2_commit_kv(
                sl, seq, ts_ns, p8, clear_suspect=(not guard_active)
            )
            if kv_ok:
                self.l3_kv_commits += 1
            else:
                self.l3_kv_late_skips += 1
        self.stage2.commit_live_benign(cid, ts_ns, p8, seq=seq)

    def _drain_t1_guard_events_t2(self) -> None:
        """Sole writer (Thread 2): apply queued T1->T2 self-heal & sliding-TTL refresh events."""
        if not self._t1_to_t2_guard_events:
            return
        events = self._t1_to_t2_guard_events
        self._t1_to_t2_guard_events = []
        for kind, cid, ev_ts_ns, ev_gen in events:
            cur_gen = self._id_l3_guard_gen.get(cid, 0)
            if ev_gen != cur_gen:
                continue  # Stale event from an older guard generation
            if kind == "HEAL":
                self._id_l3_guard_until_ns.pop(cid, None)
                sl = self.l1.id_to_slot.get(cid, -1)
                if sl >= 0 and self._t2_pending_suspect_by_slot.get(sl, 0) <= 0:
                    self.l3.t2_set_suspect_mask(sl, False)
            elif kind == "REFRESH":
                if cid in self._id_l3_guard_until_ns:
                    new_until = ev_ts_ns + self._guard_ttl_l3_ns(cid)
                    if new_until > self._id_l3_guard_until_ns[cid]:
                        self._id_l3_guard_until_ns[cid] = new_until

    def _clear_expired_guards_t2(self, sim_t_ns: int) -> None:
        """Sole writer (Thread 2): expire elapsed Cross-ID guards and clear suspect_masked."""
        if not self._id_l3_guard_until_ns:
            return
        expired = [cid for cid, until in self._id_l3_guard_until_ns.items() if sim_t_ns > until]
        for cid in expired:
            self._id_l3_guard_until_ns.pop(cid, None)
            sl = self.l1.id_to_slot.get(cid, -1)
            if sl >= 0 and self._t2_pending_suspect_by_slot.get(sl, 0) <= 0:
                self.l3.t2_set_suspect_mask(sl, False)

    def advance_time(self, sim_t_ns: int) -> None:
        self._drain_t1_guard_events_t2()
        self._clear_expired_guards_t2(sim_t_ns)

        while self._s2_heap and self._s2_heap[0][0] <= sim_t_ns:
            done_t, frame_ts_ns, seq, cid, p8, src_mask, is_anom, s2_score, reason = heapq.heappop(self._s2_heap)
            self._s2_pending_keys.discard((cid, p8))
            snap = self._s2_l3_snapshots.pop((cid, seq), None)
            p5 = p8[:5]

            pk = (cid, p5)
            rem_p = self._s2_pending_prefix_cnt.get(pk, 0) - 1
            if rem_p <= 0:
                self._s2_pending_prefix_cnt.pop(pk, None)
                self.caches.t2_clear_quarantine(cid, p5)
                self.caches.t1_quarantine_clear_key(cid, p5)
            else:
                self._s2_pending_prefix_cnt[pk] = rem_p

            sl = self.l1.id_to_slot.get(cid, -1)
            was_blame_suspect = bool(src_mask & (SRC_R_L2 | SRC_R_L3))
            if was_blame_suspect and sl >= 0:
                rem_s = max(0, self._t2_pending_suspect_by_slot.get(sl, 0) - 1)
                if rem_s == 0:
                    self._t2_pending_suspect_by_slot.pop(sl, None)
                else:
                    self._t2_pending_suspect_by_slot[sl] = rem_s

            from_cad = bool(src_mask & SRC_R_DT)
            from_shadow = bool(src_mask & SRC_SHADOW_ADMIT)

            # T8 BLOCKING CONTRACT: Evaluate Cross-ID confirmation strictly AT `done_t`
            # using EXCLUSIVELY the immutable `snap` captured at `frame_seq` (zero KV access!).
            # Runs orthogonally to `stage2.eval_one()` so an unrelated static/domain flag on
            # another byte (e.g. `0x3F9`) never shadows a valid Cross-ID confirmation.
            l3_confirmed = False
            if (not from_shadow) and bool(src_mask & SRC_R_L3):
                l3_anom, l3_sc, l3_rsn = self.stage2_xid.eval_l3_snapshot_only(
                    cid, snap, min_valid_partners=self.m3_cfg.min_valid_partners
                )
                if l3_anom == 1 and l3_sc <= self.ccfg.tau_block_cache_s2:
                    l3_confirmed = True
                    if is_anom == 0:
                        is_anom = 1
                        s2_score = l3_sc
                        reason = l3_rsn

            if is_anom == 0:
                self._id_traj_confirm.pop(cid, None)
                self._id_traj_guard_until_ns.pop(cid, None)
                self._id_l3_confirm.pop(cid, None)
                if not from_cad:
                    self.caches.t2_insert_allow(cid, p8, done_t + self.ccfg.allow_ttl_ns, seq, 64, done_t)
                if reason == "S2_REANCHOR_ALLOW":
                    traj = self.stage2._last_reanchor_hist.pop(sl, None) if sl >= 0 else None
                    if traj and sl >= 0:
                        if seq <= self.stage2._live_last_seq.get(sl, -1):
                            self.late_s2_state_skips += 1
                            self.l3_kv_late_skips += 1
                        else:
                            if self.l2 is not None:
                                any_ok = False
                                base_seq = seq
                                last_seq = base_seq
                                for k_step, (pb, t_v) in enumerate(traj, start=1):
                                    if k_step > 1:
                                        self._seq_offset += 1
                                    last_seq = base_seq + (k_step - 1)
                                    if self.l2.t2_commit_and_precompute(
                                        self.caches, sl, last_seq, int(t_v), pb
                                    ):
                                        any_ok = True
                                        self.l3.t2_commit_kv(sl, last_seq, int(t_v), pb, clear_suspect=True)
                                if not any_ok:
                                    self.late_s2_state_skips += 1
                                else:
                                    self.stage2._live_hist[sl] = [
                                        np.frombuffer(pb, dtype=np.uint8).copy() for pb, _ in reversed(traj)
                                    ]
                                    self.stage2._live_last_ts[sl] = int(traj[-1][1])
                                    self.stage2._live_last_seq[sl] = int(last_seq)
                                    self.stage2._reanchor_cand.pop(sl, None)
                            else:
                                if not self.caches.t2_commit_temporal(sl, seq, frame_ts_ns, p8):
                                    self.late_s2_state_skips += 1
                                else:
                                    self.l3.t2_commit_kv(sl, seq, frame_ts_ns, p8, clear_suspect=True)
                                    self.stage2._live_hist[sl] = [
                                        np.frombuffer(pb, dtype=np.uint8).copy() for pb, _ in reversed(traj)
                                    ]
                                    self.stage2._live_last_ts[sl] = int(traj[-1][1])
                                    self.stage2._live_last_seq[sl] = int(seq)
                                    self.stage2._reanchor_cand.pop(sl, None)
                    else:
                        self._commit_benign_state(cid, seq, frame_ts_ns, p8)
                else:
                    self._commit_benign_state(cid, seq, frame_ts_ns, p8)

                # T6b: Clean recovery of suspect_masked after isolated unconfirmed suspect!
                if sl >= 0 and self._t2_pending_suspect_by_slot.get(sl, 0) == 0:
                    if done_t > self._id_l3_guard_until_ns.get(cid, -1):
                        self.l3.t2_set_suspect_mask(sl, False)
            else:
                if from_shadow:
                    s2_thr = -0.40 if reason == "S2_IFOREST_8B" else -0.25
                else:
                    s2_thr = self.ccfg.tau_block_cache_s2

                # STRICT CONTRACT T5: L3 confirmation NEVER populates Cache2_BLOCK_PREFIX
                # or Cache2_BLOCK_FULL — it arms ONLY the cadence-adaptive per-ID guard!
                # Thread 2 sole writer increments guard generation so Thread 1 sees the new guard cleanly.
                if l3_confirmed and self.m3_cfg.enable_l3_guard:
                    win_ns = self._confirm_window_l3_ns(cid)
                    id_cnt = self._bump_confirm_adaptive(self._id_l3_confirm, cid, done_t, win_ns)
                    if id_cnt >= self.m3_cfg.k_confirm_l3:
                        self.l3_s2_confirmations += 1
                        ttl_ns = self._guard_ttl_l3_ns(cid)
                        self._id_l3_guard_gen[cid] = self._id_l3_guard_gen.get(cid, 0) + 1
                        self._id_l3_guard_until_ns[cid] = done_t + ttl_ns
                        if sl >= 0 and self.m3_cfg.enable_blame_isolation:
                            self.l3.t2_set_suspect_mask(sl, True)

                if s2_score <= s2_thr and reason != "S2_L3_CROSSID":
                    if reason == "S2_AR8_TRAJ":
                        if self.cfg.enable_id_traj_guard and (not from_shadow) and s2_score <= -0.20:
                            id_cnt = self._bump_confirm(self._id_traj_confirm, cid, done_t)
                            if id_cnt >= self.cfg.k_confirm_block:
                                self._id_traj_guard_until_ns[cid] = done_t + self.cfg.id_traj_guard_ttl_ns
                    else:
                        is_explicit_prefix_viol = reason in ("S2_UNSEEN_ID", "S2_DOMAIN_VIOL_PREFIX")
                        is_explicit_suffix_viol = reason == "S2_DOMAIN_VIOL_SUFFIX" or bool(
                            src_mask & SRC_SUFFIX_DIV
                        )
                        has_static_prefix_src = bool(
                            src_mask & (SRC_L0_STATIC | SRC_UNSEEN_ID | SRC_DOMAIN_EXCL | SRC_R_L1)
                        )
                        prefix_evidence = has_static_prefix_src or is_explicit_prefix_viol
                        forbid_prefix = (
                            bool(src_mask & (SRC_R_DT | SRC_R_L3 | SRC_SUFFIX_DIV | SRC_SHADOW_ADMIT))
                            or is_explicit_suffix_viol
                            or (
                                bool(src_mask & SRC_R_L2)
                                and not (has_static_prefix_src or is_explicit_prefix_viol)
                            )
                        )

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

    def _enqueue_stage2(
        self,
        ts_ns: int,
        seq: int,
        cid: int,
        p8: bytes,
        src_mask: int,
        g_eff: int = 1,
        l3_snapshot: Optional[ImmutableL3Snapshot] = None,
    ) -> bool:
        key_full = (cid, p8)
        if key_full in self._s2_pending_keys:
            return True
        if self._stage2_queue_full():
            self.stage2_queue_drops += 1
            return False

        # Thread 2 (sole writer) marks suspect_masked[slot]=1 upon receiving L2/L3 suspect event
        sl = self.l1.id_to_slot.get(cid, -1)
        if sl >= 0 and self.m3_cfg.enable_blame_isolation and bool(src_mask & (SRC_R_L2 | SRC_R_L3)):
            self._t2_pending_suspect_by_slot[sl] = self._t2_pending_suspect_by_slot.get(sl, 0) + 1
            self.l3.t2_set_suspect_mask(sl, True)

        if self.override_s2_fn is not None:
            is_anom, s2_score, reason = self.override_s2_fn(cid, p8, ts_ns, g_eff)
        else:
            is_anom, s2_score, reason = self.stage2.eval_one(cid, p8, ts_ns=ts_ns, g_eff=g_eff)

        self._s2_pending_keys.add(key_full)
        pk = (cid, p8[:5])
        self._s2_pending_prefix_cnt[pk] = self._s2_pending_prefix_cnt.get(pk, 0) + 1
        self._s2_l3_snapshots[(cid, seq)] = l3_snapshot
        self.stage2_dispatches += 1
        if src_mask & SRC_SHADOW_ADMIT:
            self.stage2_shadow_dispatches += 1
        heapq.heappush(
            self._s2_heap,
            (
                ts_ns + self.ccfg.stage2_sim_latency_ns,
                ts_ns,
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
        self._cur_l3_a = None
        self._cur_l3_snap = None

        if ra.id_action_zone == L1_ZONE_HARD:
            return PhaseOutcome(Decision.BLOCK_D4, exec_ns=self._sample_l1_ns(), reason="L1_PROVISIONED_UNSEEN_ID")

        # ID-Triggered Phase A Cross-ID evaluation (runs in 80 us ID+DLC -> D4 window!)
        if ra.slot >= 0 and ra.slot in self.l3.calibrated_slots:
            seq_t = info.frame_seq + self._seq_offset
            self.l3_phase_a_evals += 1
            res_a = self.l3.eval_phase_a(ra.slot, seq_t, info.ts_ns)
            self._cur_l3_a = res_a
            if res_a.l3_available:
                self.l3_phase_a_available += 1
            else:
                self.l3_valid_zero_fallbacks += 1
            return PhaseOutcome(Decision.ALLOW, exec_ns=self._sample_l3_a_ns(), reason="L3_PHASE_A_PRECOMP")

        return None

    def on_phase_b1(self, info: PhaseB1Info) -> PhaseOutcome:
        self._cur_allow_hit = False
        self._cur_expected_suffix = 0
        self._cur_src_mask = SRC_NONE
        self._cur_in_quarantine = False
        self._cur_suffix_diverged = False
        self._cur_l3_snap = None

        cid = info.can_id
        p5 = info.prefix_5
        now = info.ts_ns
        seq_t = info.frame_seq + self._seq_offset
        ra = self._ra or self.l1.eval_phase_a(self.caches, cid, now)
        self._cur_g_eff = int(ra.g_eff)

        # 1. Negative prefix cache (Fail-Closed on hit OR Seqlock read contention!)
        r_bp = self.caches.lookup_block_prefix(cid, p5, now)
        if r_bp.hit:
            self.block_prefix_hits += 1
            return PhaseOutcome(Decision.BLOCK_D4, exec_ns=self._sample_cache_ns(), reason="CACHE2_BLOCK_PREFIX")
        if r_bp.contended:
            self.contended_fail_closed += 1
            return PhaseOutcome(Decision.BLOCK_D4, exec_ns=self._sample_cache_ns(), reason="CACHE2_BLOCK_PREFIX_CONTENDED_FC")

        # 2. Cadence Guard R_dt BEFORE Cache2_ALLOW
        if ra.cadence_zone == L1_ZONE_HARD:
            self.l1_dt_hard_blocks += 1
            self._cur_src_mask |= SRC_R_DT
            return PhaseOutcome(Decision.BLOCK_D4, exec_ns=self._sample_l1_ns() + self._sample_cache_ns(), reason="L1_DT_HARD")

        if ra.cadence_zone == L1_ZONE_SOFT:
            self._cur_src_mask |= SRC_R_DT
            if self._stage2_queue_full():
                self.stage2_queue_drops += 1
                return PhaseOutcome(Decision.BLOCK_D4, exec_ns=self._sample_l1_ns() + self._sample_cache_ns(), reason="L1_DT_QFULL")
            return PhaseOutcome(Decision.SOFT_SUSPECT, exec_ns=self._sample_l1_ns() + self._sample_cache_ns(), reason="L1_DT_SOFT")

        # 3. Quarantine check (PENDING_SUFFIX_AUDIT)
        in_local_q = self.caches.t1_quarantine_check(cid, p5, now)
        r_c1 = self.caches.lookup_quarantine(cid, p5, now)
        if in_local_q or r_c1.contended or (r_c1.hit and r_c1.state_code == IPS_C1_PENDING_SUFFIX):
            self.quarantine_hits += 1
            self._cur_in_quarantine = True
            self._cur_src_mask |= SRC_SUFFIX_DIV
            q_exec = self._sample_l1_ns() + self._sample_cache_ns()
            if self.ccfg.strict_quarantine_block or self._stage2_queue_full():
                if self._stage2_queue_full():
                    self.stage2_queue_drops += 1
                return PhaseOutcome(Decision.BLOCK_D4, exec_ns=q_exec, reason="QUAR_FAIL_CLOSED")
            return PhaseOutcome(Decision.SOFT_SUSPECT, exec_ns=q_exec, reason="QUAR_OBSERVE")

        # 4a. Level 2 causal intra-ID residual + phase-invariant domain guard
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

        # 4b. Level 3 O(1) Cross-ID residual check (BEFORE Cache2_ALLOW!)
        #     Enforces Minimum Partner Support (`valid_partners_count >= min_valid_partners`, default 2)
        #     so a 1-vs-1 tie never arms suspect_masked or L3_CROSSID_GUARD_BLOCK on a healthy ECU.
        #     Thread 1 strictly READS Thread-2-owned `_id_l3_guard_until_ns` (ZERO direct writes!).
        z_l3 = L1_ZONE_SAFE
        used_l3_b1 = False
        cur_guard_until = self._id_l3_guard_until_ns.get(cid, -1)
        cur_guard_gen = self._id_l3_guard_gen.get(cid, 0)
        guard_locally_healed = (cur_guard_gen > 0 and self._t1_guard_healed_gen.get(cid, 0) == cur_guard_gen)
        if self._cur_l3_a is not None and self._cur_l3_a.l3_available and ra.slot >= 0:
            used_l3_b1 = True
            rb3 = self.l3.eval_phase_b1(ra.slot, cid, seq_t, p5, self._cur_l3_a)
            self._cur_l3_snap = ImmutableL3Snapshot.from_c(rb3.snapshot)
            has_support = int(rb3.valid_partners_count) >= int(self.m3_cfg.min_valid_partners)
            if rb3.l3_zone >= L3_ZONE_SOFT:
                if has_support:
                    z_l3 = L1_ZONE_SOFT
                    self._cur_src_mask |= SRC_R_L3
                    self.l3_soft_triggers += 1
                else:
                    # 1-vs-1 tie with insufficient partner support: telemetry only, never blame/block!
                    self.l3_low_support_suppressed += 1
            else:
                # Instant self-healing without mutating Thread-2 state: suppress locally in T1
                # and emit an asynchronous T1->T2 HEAL event for Thread 2 sole-writer cleanup!
                if cur_guard_until >= 0 and not guard_locally_healed:
                    self._t1_guard_healed_gen[cid] = cur_guard_gen
                    self._t1_to_t2_guard_events.append(("HEAL", cid, now, cur_guard_gen))
                    guard_locally_healed = True
                    self.l3_guard_self_heals += 1
                if self.m3_cfg.enable_blame_isolation:
                    self.l3.t1_set_local_suspect(ra.slot, 0)

        l3_b1_ns = self._sample_l3_b1_ns() if used_l3_b1 else 0

        # Active Cross-ID temporary guard (strictly live-gated by R_L3 > tau_L3_soft; T1 read-only!)
        if z_l3 == L1_ZONE_SOFT and self.m3_cfg.enable_l3_guard:
            if (not guard_locally_healed) and now <= cur_guard_until:
                self.l3_guard_blocks += 1
                # Request Thread-2 sliding TTL refresh via T1->T2 event queue (no T1 write!)
                self._t1_to_t2_guard_events.append(("REFRESH", cid, now, cur_guard_gen))
                if ra.slot >= 0 and self.m3_cfg.enable_blame_isolation:
                    self.l3.t1_set_local_suspect(ra.slot, now + self.m3_cfg.t1_local_suspect_window_ns)
                return PhaseOutcome(
                    Decision.BLOCK_D4,
                    exec_ns=(
                        self._sample_l1_ns()
                        + self._sample_cache_ns()
                        + (self._sample_l2_ns() if used_l2 else 0)
                        + l3_b1_ns
                    ),
                    reason="L3_CROSSID_GUARD_BLOCK",
                )

        # Short-TTL Stage-2-confirmed per-ID L2 trajectory guard
        if z_temp == L1_ZONE_SOFT and self.cfg.enable_id_traj_guard:
            guard_until = self._id_traj_guard_until_ns.get(cid, -1)
            if now <= guard_until:
                self.id_traj_guard_blocks += 1
                return PhaseOutcome(
                    Decision.BLOCK_D4,
                    exec_ns=(
                        self._sample_l1_ns()
                        + self._sample_cache_ns()
                        + (self._sample_l2_ns() if used_l2 else 0)
                        + l3_b1_ns
                    ),
                    reason="L2_CONFIRMED_TRAJ_GUARD",
                )

        # Thread-1 private local suspect micro-window when flagging L2/L3 suspicion
        if (z_temp == L1_ZONE_SOFT or z_l3 == L1_ZONE_SOFT) and ra.slot >= 0 and self.m3_cfg.enable_blame_isolation:
            if bool(self._cur_src_mask & (SRC_R_L2 | SRC_R_L3)):
                self.l3.t1_set_local_suspect(ra.slot, now + self.m3_cfg.t1_local_suspect_window_ns)

        # 5. Positive Cache2_ALLOW (only if cadence, trajectory, AND Cross-ID are SAFE!)
        if z_temp == L1_ZONE_SAFE and z_l3 == L1_ZONE_SAFE:
            r_al = self.caches.lookup_allow(cid, p5, now)
            if r_al.hit:
                self.allow_hits += 1
                self._cur_allow_hit = True
                self._cur_expected_suffix = int(r_al.suffix_u24)
                return PhaseOutcome(
                    Decision.ALLOW,
                    exec_ns=(
                        self._sample_l1_ns()
                        + self._sample_cache_ns()
                        + (self._sample_l2_ns() if used_l2 else 0)
                        + l3_b1_ns
                    ),
                    reason="CACHE2_ALLOW_D7_AUDIT",
                )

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

        exec_ns = (
            self._sample_d4_ns()
            + self._sample_l1_ns()
            + self._sample_cache_ns()
            + (self._sample_l2_ns() if used_l2 else 0)
            + l3_b1_ns
        )
        z_max = max(z0, z_temp, z_l3, z_unseen)

        if z_max == L1_ZONE_HARD:
            self.l0_hard_blocks += 1
            return PhaseOutcome(Decision.BLOCK_D4, exec_ns=exec_ns, reason="L0_HARD")

        if z_max == L1_ZONE_SOFT:
            if self._stage2_queue_full():
                self.stage2_queue_drops += 1
                return PhaseOutcome(
                    Decision.BLOCK_D4,
                    exec_ns=exec_ns,
                    reason="S2_QFULL_FAIL_CLOSED",
                    stage2_queue_drop=True,
                )
            return PhaseOutcome(Decision.SOFT_SUSPECT, exec_ns=exec_ns, reason="MARCO3_SOFT_SUSPECT")

        return PhaseOutcome(Decision.ALLOW, exec_ns=exec_ns, reason="MARCO3_ALLOW")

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
                l3_snapshot=self._cur_l3_snap,
            )
            return

        # Deferred commit on SRC_SHADOW_ADMIT (T7: zero PerIdKVCache poisoning!)
        if (
            self.enable_shadow_allow_admission
            and not self._cur_allow_hit
            and info.b1_decision == Decision.ALLOW
            and len(self._s2_heap) < (self.ccfg.stage2_q_max // 2)
        ):
            if self._enqueue_stage2(
                ts_ns=now,
                seq=seq,
                cid=cid,
                p8=p8,
                src_mask=SRC_SHADOW_ADMIT,
                g_eff=self._cur_g_eff,
                l3_snapshot=self._cur_l3_snap,
            ):
                return

        self._commit_benign_state(cid, seq, now, p8)

    def get_policy_counters(self) -> Dict[str, int]:
        d = super().get_policy_counters()
        d.update(
            {
                "l3_phase_a_evals": self.l3_phase_a_evals,
                "l3_phase_a_available": self.l3_phase_a_available,
                "l3_valid_zero_fallbacks": self.l3_valid_zero_fallbacks,
                "l3_soft_triggers": self.l3_soft_triggers,
                "l3_low_support_suppressed": self.l3_low_support_suppressed,
                "l3_guard_blocks": self.l3_guard_blocks,
                "l3_guard_self_heals": self.l3_guard_self_heals,
                "l3_s2_confirmations": self.l3_s2_confirmations,
                "l3_kv_commits": self.l3_kv_commits,
                "l3_kv_late_skips": self.l3_kv_late_skips,
            }
        )
        return d
