"""Physically Faithful CAN 2.0A Chronological Event Simulator (v2.0 — Step 1b).

Enforces every wire-level and error-confinement invariant specified in
`docs/v2_arquitetura_matematica.md`:
  1. Strict Physical Wire Visibility (NO D5..D7 Oracle After D4 Abort):
     - Phase A (after bit 19): sees `(frame_seq, ts_ns, can_id)` only.
     - Phase B1 (after D4, 86 us nominal wire ceiling): sees ONLY 5 bytes `D0..D4`.
       If Phase B1 returns `BLOCK_D4`, the Active Error Flag aborts transmission
       on the physical wire; `D5..D7` are NEVER passed to Phase B2, Phase C, or
       Stage 2!
     - Phase B2 (after D7, 38 us nominal wire ceiling): invoked ONLY if Phase B1
       did not block; sees full 8 bytes `D0..D7` and may trigger `BLOCK_D7`
       (pre-EOF prevention via `Cache2_BLOCK_FULL` or suffix audit).
     - Phase C (post-EOF): invoked ONLY if the frame finished transmission on the
       wire without pre-EOF abort (delivered to ECUs).
  2. Explicit Code Budget & Deadline Enforcement:
     - `code_budget_d4_ns = 86_000 - hw_overhead_ns`
     - `code_budget_d7_ns = 38_000 - hw_overhead_ns`
     - If a policy exceeds its budget (`exec_ns > code_budget_*`), the Error Flag
       misses its physical window and the frame finishes on the wire!
  3. CAN 2.0A Error Confinement (`per_can_id` proxy OR `multi-ID ECU grouping`):
     - `TEC += 8` on wire abort (`BLOCK_D4` or `BLOCK_D7`), `TEC = max(0, TEC - 1)`
       on clean EOF delivery.
     - `Error Warning >= 96`, `Error Passive > 127` (+16 us Suspend Transmission),
       `Bus-Off > 255` (flushing pending TX of that ECU until recovery cooldown).
  4. Separated v2.0 Metrics:
     - Immediate Pre-EOF Prevention (episode frame 1)
     - Subsequent Burst Prevention (episode frames 2+, D4 vs D7)
     - First-Frame Exposure (`FFE`)
     - End-to-End Benign Disruption Rate (`FPR_e2e`, global and worst CAN ID)
     - Operational counters (`d4_aborts_no_s2_bytes`, `stage2_queue_drops`,
       `late_s2_state_skips`, `suffix_divergences`, deadline misses).
"""

from __future__ import annotations

import heapq
from collections import defaultdict, deque
from dataclasses import asdict, dataclass, field
from enum import Enum
from typing import Any, Deque, Dict, List, Optional, Protocol, Set, Tuple

import numpy as np

from datasets_chrono import CanTrace


class Decision(str, Enum):
    ALLOW = "ALLOW"
    SOFT_SUSPECT = "SOFT_SUSPECT"  # Allowed to continue to D7/EOF for Shadow-Verify (Mode B)
    BLOCK_D4 = "BLOCK_D4"          # Active Error Flag after D4 (aborts D5..D7 on wire!)
    BLOCK_D7 = "BLOCK_D7"          # Active Error Flag after D7 (pre-EOF full-frame block)


@dataclass(frozen=True)
class PhaseAInfo:
    frame_seq: int
    ts_ns: int
    can_id: int


@dataclass(frozen=True)
class PhaseB1Info:
    frame_seq: int
    ts_ns: int
    can_id: int
    prefix_5: bytes  # Strictly 5 bytes (D0..D4) — D5..D7 do NOT exist yet!


@dataclass(frozen=True)
class PhaseB2Info:
    frame_seq: int
    ts_ns: int
    can_id: int
    payload_8: bytes  # Full 8 bytes (D0..D7), only available if not aborted at D4
    b1_decision: Decision


@dataclass(frozen=True)
class PhaseOutcome:
    decision: Decision
    exec_ns: int = 0
    reason: str = ""
    suffix_divergence: bool = False
    stage2_queue_drop: bool = False


@dataclass(frozen=True)
class SimConfigV2:
    """CAN 2.0A physical & timing configuration."""

    name: str = "v2_sim"
    wire_budget_phase_a_ns: int = 80_000   # 80 us nominal at 500 kbps (ID+DLC -> D4: 40 bits)
    phase_a_margin_ns: int = 10_000        # Extra Phase A jitter/safety margin (with 10us hw -> 60us)
    wire_budget_d4_ns: int = 86_000        # 86 us nominal at 500 kbps (43 bits)
    wire_budget_d7_ns: int = 38_000        # 38 us nominal at 500 kbps (19 bits)
    hw_overhead_ns: int = 0                # T_rx_decode + T_io/ipc + T_tx_prop + T_jitter
    retransmit_slot_ns: int = 260_000      # 260 us CAN 2.0A slot at 500 kbps
    passive_suspend_ns: int = 16_000       # 8 recessive bits (16 us) in Error Passive
    bus_off_recovery_ns: int = 50_000_000  # 50 ms ECU recovery cooldown (configurable to 2.8 ms)
    max_retransmits_per_frame: int = 64    # Guard against infinite retransmit loops if TEC disabled
    ecu_map: Optional[Dict[int, int]] = None  # None => per-CAN-ID proxy; dict => multi-ID ECU
    separate_attacker_ecu: bool = False    # True => external rogue ECU (-1) has its own TEC/Bus-Off

    @property
    def code_budget_phase_a_ns(self) -> int:
        return max(0, self.wire_budget_phase_a_ns - self.hw_overhead_ns - self.phase_a_margin_ns)

    @property
    def code_budget_d4_ns(self) -> int:
        return max(0, self.wire_budget_d4_ns - self.hw_overhead_ns)

    @property
    def code_budget_d7_ns(self) -> int:
        return max(0, self.wire_budget_d7_ns - self.hw_overhead_ns)


class IpsPolicyV2(Protocol):
    """Pluggable IPS policy interface respecting strict CAN 2.0A physical wire visibility."""

    def advance_time(self, sim_t_ns: int) -> None:
        """Advance asynchronous workers / stage-2 completions up to `sim_t_ns`."""
        ...

    def on_phase_a(self, info: PhaseAInfo) -> Optional[PhaseOutcome]:
        """Optional early decision at CAN ID arrival (e.g., Provisioned whitelist HARD_BLOCK)."""
        ...

    def on_phase_b1(self, info: PhaseB1Info) -> PhaseOutcome:
        """Decision after D4 using ONLY `info.prefix_5` (5 bytes)."""
        ...

    def on_phase_b2(self, info: PhaseB2Info) -> PhaseOutcome:
        """Decision after D7 using full 8 bytes (ONLY called if B1 did not abort)."""
        ...

    def on_phase_c_eof(self, info: PhaseB2Info, final_decision: Decision) -> None:
        """Called ONLY when the frame completed EOF on the wire (delivered to ECUs)."""
        ...

    def on_wire_abort(self, frame_seq: int, ts_ns: int, can_id: int, aborted_at: str) -> None:
        """Called when the frame was aborted on the wire ('D4' or 'D7'). Note: NO payload_8 on D4!"""
        ...

    def get_policy_counters(self) -> Dict[str, int]:
        """Return policy-specific counters (stage2_dispatches, stage2_queue_drops, late_s2_state_skips, ...)."""
        ...


@dataclass
class _EcuErrorState:
    tec: int = 0
    in_warning: bool = False
    in_passive: bool = False
    in_bus_off: bool = False
    bus_off_until_ns: int = -1
    generation: int = 0  # Incremented on Bus-Off to flush stale queued retransmissions


@dataclass
class SimulationMetricsV2:
    config_name: str
    dataset_name: str
    ecu_grouping_mode: str

    total_frames: int
    total_benign_frames: int
    total_attack_frames: int
    attack_episodes: int

    # Attack prevention separated by regime
    immediate_pre_eof_prevented_episodes: int
    immediate_pre_eof_prevention_rate: float
    first_frame_exposure_count: int  # FFE: attack episodes where frame 1 reached EOF
    subsequent_attack_frames_total: int
    subsequent_burst_prevented_frames: int
    subsequent_burst_prevention_rate: float
    overall_attack_prevention_rate: float
    attack_frames_delivered_total: int
    attack_blocked_d4: int
    attack_blocked_d7: int
    attack_dropped_bus_off: int

    # Benign disruption (explicitly separating 1st-attempt disruption vs. permanent loss)
    e2e_benign_disruption_rate_global: float
    first_attempt_benign_disruption_rate: float
    permanent_benign_loss_frames: int
    permanent_benign_loss_rate: float
    worst_can_id_benign_disruption_rate: float
    worst_can_id: Optional[str]
    benign_blocked_d4: int
    benign_blocked_d7: int
    benign_dropped_bus_off: int
    benign_delivered_total: int

    # CAN 2.0A error confinement
    tec_max: int
    error_warning_events: int
    error_passive_events: int
    bus_off_events: int
    attacker_bus_off_events: int
    benign_ecu_bus_off_events: int
    retransmissions_scheduled: int

    # Physical wire & operational counters
    d4_aborts_no_s2_bytes: int
    deadline_misses_d4: int
    deadline_misses_d7: int
    suffix_divergences: int
    stage2_dispatches: int
    stage2_queue_drops: int
    late_s2_state_skips: int
    deadline_misses_phase_a: int = 0
    episode_prevention_rates: Dict[int, float] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


def run_can_simulation_v2(
    trace: CanTrace,
    policy: IpsPolicyV2,
    cfg: SimConfigV2,
) -> SimulationMetricsV2:
    """Run strictly chronological CAN 2.0A simulation with physical wire semantics."""
    n = len(trace)
    ts_arr = trace.ts_ns
    id_arr = trace.can_id
    pay_arr = trace.payload
    lbl_arr = trace.label
    grp_arr = trace.attack_group

    ecu_states: Dict[int, _EcuErrorState] = defaultdict(_EcuErrorState)

    # Min-heap of scheduled retransmissions:
    # (sim_t_ns, tie_seq, can_id, payload_bytes, is_attack, episode_id, orig_idx, retry_num, ecu_gen)
    retransmit_heap: List[Tuple[int, int, int, bytes, int, int, int, int, int]] = []
    heap_tie = 0

    # Per-original-frame tracking (so retransmissions of the same original frame don't double-count totals)
    orig_ever_blocked_pre_eof = np.zeros(n, dtype=np.uint8)
    orig_ever_delivered = np.zeros(n, dtype=np.uint8)
    orig_dropped_bus_off = np.zeros(n, dtype=np.uint8)
    orig_block_point: Dict[int, str] = {}

    # Episode-level tracking (frame 1 vs frames 2+ of each attack episode)
    episode_first_orig_idx: Dict[int, int] = {}
    for i in range(n):
        ep = int(grp_arr[i])
        if ep > 0 and ep not in episode_first_orig_idx:
            episode_first_orig_idx[ep] = i

    # Per-CAN-ID benign disruption counters (original frames)
    benign_total_by_id: Dict[int, int] = defaultdict(int)
    benign_disrupted_by_id: Dict[int, int] = defaultdict(int)

    # Aggregate counters
    tec_max = 0
    error_warning_events = 0
    error_passive_events = 0
    bus_off_events = 0
    attacker_bus_off_events = 0
    benign_ecu_bus_off_events = 0
    retransmissions_scheduled = 0

    d4_aborts_no_s2_bytes = 0
    deadline_misses_phase_a = 0
    deadline_misses_d4 = 0
    deadline_misses_d7 = 0
    suffix_divergences = 0

    frame_seq = 0
    trace_idx = 0

    def _get_ecu_id(cid: int, is_attack: int) -> int:
        if cfg.separate_attacker_ecu and is_attack == 1:
            return -1  # Dedicated external rogue transceiver ECU
        if cfg.ecu_map is None:
            return cid
        return cfg.ecu_map.get(cid, cid)

    def _process_tx_attempt(
        sim_t_ns: int,
        cid: int,
        payload_bytes: bytes,
        is_attack: int,
        ep_id: int,
        orig_idx: int,
        retry_num: int,
        expected_gen: int,
    ) -> None:
        nonlocal frame_seq, heap_tie, tec_max, error_warning_events, error_passive_events
        nonlocal bus_off_events, retransmissions_scheduled, d4_aborts_no_s2_bytes
        nonlocal deadline_misses_phase_a, deadline_misses_d4, deadline_misses_d7, suffix_divergences

        ecu_id = _get_ecu_id(cid, is_attack)
        st = ecu_states[ecu_id]

        # Stale retransmission flushed by Bus-Off
        if retry_num > 0 and expected_gen != st.generation:
            return

        # Check Bus-Off recovery or drop
        if st.in_bus_off:
            if sim_t_ns >= st.bus_off_until_ns:
                st.in_bus_off = False
                st.tec = 0
                st.in_warning = False
                st.in_passive = False
            else:
                if retry_num == 0:
                    orig_dropped_bus_off[orig_idx] = 1
                    if is_attack == 0:
                        benign_disrupted_by_id[cid] += 1
                return

        frame_seq += 1
        policy.advance_time(sim_t_ns)

        # --- Phase A (CAN ID + DLC arrival, 80 us wire window -> 60 us code budget) ---
        a_out = policy.on_phase_a(PhaseAInfo(frame_seq=frame_seq, ts_ns=sim_t_ns, can_id=cid))
        a_exec_ns = a_out.exec_ns if a_out is not None else 0
        phase_a_overflow_ns = 0
        if a_exec_ns > cfg.code_budget_phase_a_ns:
            deadline_misses_phase_a += 1
            phase_a_overflow_ns = a_exec_ns - cfg.code_budget_phase_a_ns

        # --- Phase B1 (D4 arrival: strictly 5 bytes only!) ---
        if a_out is not None and a_out.decision == Decision.BLOCK_D4:
            b1_out = a_out
            effective_b1_exec_ns = b1_out.exec_ns
        else:
            b1_info = PhaseB1Info(
                frame_seq=frame_seq,
                ts_ns=sim_t_ns,
                can_id=cid,
                prefix_5=payload_bytes[:5],
            )
            b1_out = policy.on_phase_b1(b1_info)
            effective_b1_exec_ns = b1_out.exec_ns + phase_a_overflow_ns

        # Enforce physical D4 code budget (including any physical Phase A spillover!)
        b1_dec = b1_out.decision
        if b1_dec == Decision.BLOCK_D4 and effective_b1_exec_ns > cfg.code_budget_d4_ns:
            deadline_misses_d4 += 1
            b1_dec = Decision.ALLOW  # Missed wire deadline -> cannot inject Error Flag at D4

        if b1_dec == Decision.BLOCK_D4:
            # PHYSICAL WIRE ABORT AT D4: D5..D7 NEVER APPEAR ON THE WIRE!
            d4_aborts_no_s2_bytes += 1
            policy.on_wire_abort(frame_seq=frame_seq, ts_ns=sim_t_ns, can_id=cid, aborted_at="D4")
            orig_ever_blocked_pre_eof[orig_idx] = 1
            orig_block_point.setdefault(orig_idx, "D4")
            if is_attack == 0 and retry_num == 0:
                benign_disrupted_by_id[cid] += 1
            _apply_wire_error_and_retransmit(
                st, sim_t_ns, cid, payload_bytes, is_attack, ep_id, orig_idx, retry_num
            )
            return

        # --- Phase B2 (D7 arrival: full 8 bytes visible on wire, 38 us nominal ceiling) ---
        b2_info = PhaseB2Info(
            frame_seq=frame_seq,
            ts_ns=sim_t_ns,
            can_id=cid,
            payload_8=payload_bytes,
            b1_decision=b1_dec,
        )
        b2_out = policy.on_phase_b2(b2_info)
        if b2_out.suffix_divergence:
            suffix_divergences += 1

        b2_dec = b2_out.decision
        if b2_dec == Decision.BLOCK_D7 and b2_out.exec_ns > cfg.code_budget_d7_ns:
            deadline_misses_d7 += 1
            b2_dec = Decision.ALLOW  # Missed D7 deadline -> finishes EOF on wire

        if b2_dec == Decision.BLOCK_D7:
            policy.on_wire_abort(frame_seq=frame_seq, ts_ns=sim_t_ns, can_id=cid, aborted_at="D7")
            orig_ever_blocked_pre_eof[orig_idx] = 1
            orig_block_point.setdefault(orig_idx, "D7")
            if is_attack == 0 and retry_num == 0:
                benign_disrupted_by_id[cid] += 1
            _apply_wire_error_and_retransmit(
                st, sim_t_ns, cid, payload_bytes, is_attack, ep_id, orig_idx, retry_num
            )
            return

        # --- Phase C (EOF reached cleanly: frame delivered to ECUs!) ---
        orig_ever_delivered[orig_idx] = 1
        if st.tec > 0:
            st.tec -= 1
            if st.tec < 96:
                st.in_warning = False
            if st.tec <= 127:
                st.in_passive = False
        policy.on_phase_c_eof(b2_info, final_decision=b2_dec)

    def _apply_wire_error_and_retransmit(
        st: _EcuErrorState,
        sim_t_ns: int,
        cid: int,
        payload_bytes: bytes,
        is_attack: int,
        ep_id: int,
        orig_idx: int,
        retry_num: int,
    ) -> None:
        nonlocal heap_tie, tec_max, error_warning_events, error_passive_events
        nonlocal bus_off_events, attacker_bus_off_events, benign_ecu_bus_off_events
        nonlocal retransmissions_scheduled

        st.tec += 8
        if st.tec > tec_max:
            tec_max = st.tec
        if st.tec >= 96 and not st.in_warning:
            st.in_warning = True
            error_warning_events += 1
        if st.tec > 127 and not st.in_passive:
            st.in_passive = True
            error_passive_events += 1
        if st.tec > 255:
            st.in_bus_off = True
            st.bus_off_until_ns = sim_t_ns + cfg.bus_off_recovery_ns
            st.generation += 1  # Flush pending TX of this ECU
            bus_off_events += 1
            if is_attack == 1:
                attacker_bus_off_events += 1
            else:
                benign_ecu_bus_off_events += 1
            return

        if retry_num < cfg.max_retransmits_per_frame:
            delay = cfg.retransmit_slot_ns + (cfg.passive_suspend_ns if st.in_passive else 0)
            heap_tie += 1
            retransmissions_scheduled += 1
            heapq.heappush(
                retransmit_heap,
                (
                    sim_t_ns + delay,
                    heap_tie,
                    cid,
                    payload_bytes,
                    is_attack,
                    ep_id,
                    orig_idx,
                    retry_num + 1,
                    st.generation,
                ),
            )

    # Main chronological global event loop merging trace arrivals and CAN retransmissions
    while trace_idx < n or retransmit_heap:
        next_trace_t = int(ts_arr[trace_idx]) if trace_idx < n else (1 << 62)
        next_retry_t = retransmit_heap[0][0] if retransmit_heap else (1 << 62)

        if next_retry_t <= next_trace_t and retransmit_heap:
            r_t, _, r_cid, r_pay, r_atk, r_ep, r_orig, r_num, r_gen = heapq.heappop(retransmit_heap)
            _process_tx_attempt(r_t, r_cid, r_pay, r_atk, r_ep, r_orig, r_num, r_gen)
        else:
            t_ns = int(ts_arr[trace_idx])
            cid = int(id_arr[trace_idx])
            pay_b = pay_arr[trace_idx].tobytes()
            is_atk = int(lbl_arr[trace_idx])
            ep_id = int(grp_arr[trace_idx])
            if is_atk == 0:
                benign_total_by_id[cid] += 1
            _process_tx_attempt(t_ns, cid, pay_b, is_atk, ep_id, trace_idx, 0, -1)
            trace_idx += 1

    # --- Compute v2.0 Separated Metrics ---
    benign_mask = lbl_arr == 0
    attack_mask = lbl_arr == 1
    total_benign = int(np.sum(benign_mask))
    total_attack = int(np.sum(attack_mask))

    # Attack episodes: frame 1 (immediate pre-EOF prevention vs FFE) vs frames 2+ (subsequent burst)
    n_episodes = len(episode_first_orig_idx)
    imm_prevented = 0
    ffe_count = 0
    for ep, first_idx in episode_first_orig_idx.items():
        if orig_ever_delivered[first_idx] == 1:
            ffe_count += 1
        elif orig_ever_blocked_pre_eof[first_idx] == 1 or orig_dropped_bus_off[first_idx] == 1:
            imm_prevented += 1

    first_indices_set = set(episode_first_orig_idx.values())
    subseq_total = 0
    subseq_prevented = 0
    atk_delivered = 0
    atk_blocked_d4 = 0
    atk_blocked_d7 = 0
    atk_dropped_bo = 0

    ep_tot: Dict[int, int] = defaultdict(int)
    ep_prev: Dict[int, int] = defaultdict(int)
    for i in np.flatnonzero(attack_mask):
        idx = int(i)
        ep_k = int(grp_arr[idx])
        delivered = orig_ever_delivered[idx] == 1
        blocked = orig_ever_blocked_pre_eof[idx] == 1
        dropped = orig_dropped_bus_off[idx] == 1
        if ep_k > 0:
            ep_tot[ep_k] += 1
            if not delivered and (blocked or dropped):
                ep_prev[ep_k] += 1
        if delivered:
            atk_delivered += 1
        elif blocked:
            bp = orig_block_point.get(idx, "D4")
            if bp == "D7":
                atk_blocked_d7 += 1
            else:
                atk_blocked_d4 += 1
        elif dropped:
            atk_dropped_bo += 1

        if idx not in first_indices_set:
            subseq_total += 1
            if not delivered and (blocked or dropped):
                subseq_prevented += 1

    # Benign disruption
    benign_blocked_d4 = 0
    benign_blocked_d7 = 0
    benign_dropped_bo = 0
    benign_delivered = 0
    for i in np.flatnonzero(benign_mask):
        idx = int(i)
        if orig_dropped_bus_off[idx] == 1:
            benign_dropped_bo += 1
        elif orig_ever_blocked_pre_eof[idx] == 1:
            bp = orig_block_point.get(idx, "D4")
            if bp == "D7":
                benign_blocked_d7 += 1
            else:
                benign_blocked_d4 += 1
        if orig_ever_delivered[idx] == 1:
            benign_delivered += 1

    benign_disrupted_total = sum(benign_disrupted_by_id.values())
    e2e_benign_global = (benign_disrupted_total / float(total_benign)) if total_benign > 0 else 0.0

    worst_rate = 0.0
    worst_cid_str: Optional[str] = None
    for cid_k, tot_k in benign_total_by_id.items():
        if tot_k >= 50:
            r = benign_disrupted_by_id[cid_k] / float(tot_k)
            if r >= worst_rate:
                worst_rate = r
                worst_cid_str = f"0x{cid_k:03X}"

    overall_atk_prev = (
        (total_attack - atk_delivered) / float(total_attack) if total_attack > 0 else 0.0
    )
    imm_prev_rate = (imm_prevented / float(n_episodes)) if n_episodes > 0 else 0.0
    subseq_prev_rate = (subseq_prevented / float(subseq_total)) if subseq_total > 0 else 0.0

    pc = policy.get_policy_counters()

    return SimulationMetricsV2(
        config_name=cfg.name,
        dataset_name=trace.name,
        ecu_grouping_mode="per_can_id_proxy" if cfg.ecu_map is None else f"multi_id_ecu({len(set(cfg.ecu_map.values()))})",
        total_frames=n,
        total_benign_frames=total_benign,
        total_attack_frames=total_attack,
        attack_episodes=n_episodes,
        immediate_pre_eof_prevented_episodes=imm_prevented,
        immediate_pre_eof_prevention_rate=round(imm_prev_rate, 6),
        first_frame_exposure_count=ffe_count,
        subsequent_attack_frames_total=subseq_total,
        subsequent_burst_prevented_frames=subseq_prevented,
        subsequent_burst_prevention_rate=round(subseq_prev_rate, 6),
        overall_attack_prevention_rate=round(overall_atk_prev, 6),
        attack_frames_delivered_total=atk_delivered,
        attack_blocked_d4=atk_blocked_d4,
        attack_blocked_d7=atk_blocked_d7,
        attack_dropped_bus_off=atk_dropped_bo,
        e2e_benign_disruption_rate_global=round(e2e_benign_global, 6),
        first_attempt_benign_disruption_rate=round(e2e_benign_global, 6),
        permanent_benign_loss_frames=max(0, total_benign - benign_delivered),
        permanent_benign_loss_rate=round(
            max(0, total_benign - benign_delivered) / float(total_benign), 6
        ) if total_benign > 0 else 0.0,
        worst_can_id_benign_disruption_rate=round(worst_rate, 6),
        worst_can_id=worst_cid_str,
        benign_blocked_d4=benign_blocked_d4,
        benign_blocked_d7=benign_blocked_d7,
        benign_dropped_bus_off=benign_dropped_bo,
        benign_delivered_total=benign_delivered,
        tec_max=tec_max,
        error_warning_events=error_warning_events,
        error_passive_events=error_passive_events,
        bus_off_events=bus_off_events,
        attacker_bus_off_events=attacker_bus_off_events,
        benign_ecu_bus_off_events=benign_ecu_bus_off_events,
        retransmissions_scheduled=retransmissions_scheduled,
        d4_aborts_no_s2_bytes=d4_aborts_no_s2_bytes,
        deadline_misses_d4=deadline_misses_d4,
        deadline_misses_d7=deadline_misses_d7,
        suffix_divergences=suffix_divergences,
        stage2_dispatches=int(pc.get("stage2_dispatches", 0)),
        stage2_queue_drops=int(pc.get("stage2_queue_drops", 0)),
        late_s2_state_skips=int(pc.get("late_s2_state_skips", 0)),
        deadline_misses_phase_a=deadline_misses_phase_a,
        episode_prevention_rates={
            int(ep_k): round(ep_prev[ep_k] / float(tot_k), 6)
            for ep_k, tot_k in sorted(ep_tot.items())
            if tot_k > 0
        },
    )


# ==============================================================================
# Reference Level 0 Policies for Step 1b Honest Baseline
# ==============================================================================


class Level0HardBlockPolicy:
    """Mode A (Strict Pre-EOF Hard-Block at D4) using quantized Level 0 `iForest_5F`.

    Physically faithful: when `depth_sum_q8 < thresh_q8`, emits `BLOCK_D4` (FFE=0)
    and NEVER receives `D5..D7` or calls Stage 2.
    """

    def __init__(
        self,
        qmodel: Any,
        thresh_depth_q8: Optional[int] = None,
        sim_exec_ns: int = 8_500,
    ) -> None:
        self.qmodel = qmodel
        self.thresh_q8 = (
            int(thresh_depth_q8)
            if thresh_depth_q8 is not None
            else int(qmodel.thresh_depth_sum_q8)
        )
        self.sim_exec_ns = int(sim_exec_ns)
        self._buf = np.empty(5, dtype=np.uint8)
        self._ptr = self._buf.ctypes.data_as(
            __import__("ctypes").POINTER(__import__("ctypes").c_uint8)
        )

    def advance_time(self, sim_t_ns: int) -> None:
        pass

    def on_phase_a(self, info: PhaseAInfo) -> Optional[PhaseOutcome]:
        return None

    def on_phase_b1(self, info: PhaseB1Info) -> PhaseOutcome:
        p = info.prefix_5
        buf = self._buf
        buf[0], buf[1], buf[2], buf[3], buf[4] = p[0], p[1], p[2], p[3], p[4]
        d_q8 = int(self.qmodel._lib.quant_iforest_depth_sum_q8_one(self.qmodel._handle, self._ptr))
        if d_q8 < self.thresh_q8:
            return PhaseOutcome(decision=Decision.BLOCK_D4, exec_ns=self.sim_exec_ns, reason="L0_HARD")
        return PhaseOutcome(decision=Decision.ALLOW, exec_ns=self.sim_exec_ns, reason="L0_ALLOW")

    def on_phase_b2(self, info: PhaseB2Info) -> PhaseOutcome:
        return PhaseOutcome(decision=Decision.ALLOW, exec_ns=0)

    def on_phase_c_eof(self, info: PhaseB2Info, final_decision: Decision) -> None:
        pass

    def on_wire_abort(self, frame_seq: int, ts_ns: int, can_id: int, aborted_at: str) -> None:
        pass

    def get_policy_counters(self) -> Dict[str, int]:
        return {"stage2_dispatches": 0, "stage2_queue_drops": 0, "late_s2_state_skips": 0}
