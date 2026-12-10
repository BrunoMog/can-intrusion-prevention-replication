"""Strictly Chronological CAN Dataset Loader, 3-Block Splitter, and Attack Injectors (v2.0).

Enforces zero temporal leakage across all datasets:
    Bloco 1 (Train Normal: 75% of chronological normal prefix)
    <= Bloco 2 (Cal Normal Held-Out: 25% of chronological normal prefix)
    <= Bloco 3 (Blind Continuous Test: contiguous normal + attack frames)

Every returned split asserts:
    max(train.ts_ns) <= min(cal.ts_ns) <= max(cal.ts_ns) <= min(test.ts_ns)
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from typing import Dict, List, Optional, Set, Tuple

import numpy as np

V2_DIR = os.path.dirname(os.path.abspath(__file__))
ROOT_DIR = os.path.dirname(V2_DIR)


@dataclass
class CanTrace:
    """Contiguous, strictly chronological CAN 2.0A (DLC=8) trace."""

    name: str
    ts_ns: np.ndarray        # int64, monotonic non-decreasing nanoseconds
    can_id: np.ndarray       # uint16, 11-bit CAN ID (0..2047)
    payload: np.ndarray      # uint8, shape (N, 8)
    label: np.ndarray        # uint8, 0=benign, 1=attack
    attack_group: np.ndarray # int32, 0=benign, >0 contiguous attack episode ID

    def __len__(self) -> int:
        return int(len(self.ts_ns))

    def slice(self, start: int, end: int, suffix: str = "") -> "CanTrace":
        return CanTrace(
            name=f"{self.name}{suffix}",
            ts_ns=np.ascontiguousarray(self.ts_ns[start:end]),
            can_id=np.ascontiguousarray(self.can_id[start:end]),
            payload=np.ascontiguousarray(self.payload[start:end]),
            label=np.ascontiguousarray(self.label[start:end]),
            attack_group=np.ascontiguousarray(self.attack_group[start:end]),
        )


@dataclass
class ChronoSplit:
    """Strictly chronological 3-block split with zero overlap."""

    dataset_name: str
    train: CanTrace  # 100% benign
    cal: CanTrace    # 100% benign, strictly after train
    test: CanTrace   # continuous blind test (benign + attacks), strictly after cal

    def verify_no_leakage(self) -> None:
        assert len(self.train) > 0 and len(self.cal) > 0 and len(self.test) > 0
        assert int(np.sum(self.train.label)) == 0, "Train block must be 100% benign"
        assert int(np.sum(self.cal.label)) == 0, "Calibration block must be 100% benign"
        assert int(self.train.ts_ns[-1]) <= int(self.cal.ts_ns[0]), (
            f"Temporal leakage train->cal: {self.train.ts_ns[-1]} > {self.cal.ts_ns[0]}"
        )
        assert int(self.cal.ts_ns[-1]) <= int(self.test.ts_ns[0]), (
            f"Temporal leakage cal->test: {self.cal.ts_ns[-1]} > {self.test.ts_ns[0]}"
        )


def compute_attack_episodes(
    ts_ns: np.ndarray,
    label: np.ndarray,
    episode_gap_ns: int = 500_000_000,  # 500 ms silence separates distinct attack episodes
) -> np.ndarray:
    """Assign episode IDs (1, 2, ...) to contiguous attack bursts separated by > episode_gap_ns."""
    n = len(label)
    groups = np.zeros(n, dtype=np.int32)
    cur_ep = 0
    last_atk_ts = -1
    for i in range(n):
        if label[i] == 1:
            if last_atk_ts < 0 or (int(ts_ns[i]) - last_atk_ts) > episode_gap_ns:
                cur_ep += 1
            groups[i] = cur_ep
            last_atk_ts = int(ts_ns[i])
    return groups


def _enforce_monotonic_ns(raw_ts_sec: List[float]) -> np.ndarray:
    """Convert raw float seconds to strictly non-decreasing int64 nanoseconds."""
    arr = np.asarray(raw_ts_sec, dtype=np.float64)
    if len(arr) == 0:
        return np.empty(0, dtype=np.int64)
    t0 = arr[0]
    ns = np.rint((arr - t0) * 1e9).astype(np.int64)
    # Clamp rare 1-us candump timestamp jitter so simulator time never steps backward
    np.maximum.accumulate(ns, out=ns)
    return ns


def _load_csv_trace(
    filepath: str,
    name: str,
    max_frames: Optional[int] = None,
) -> CanTrace:
    """Stream Car-Hacking / Speedometer CSV (`ts,id,dlc,D0..D7,flag`), filtering DLC == 8."""
    ts_list: List[float] = []
    id_list: List[int] = []
    pay_list: List[List[int]] = []
    lbl_list: List[int] = []

    with open(filepath, "r", encoding="utf-8", errors="replace") as f:
        for line in f:
            parts = line.strip().split(",")
            if len(parts) != 12 or parts[2] != "8":
                continue
            ts_list.append(float(parts[0]))
            id_list.append(int(parts[1], 16) & 0x7FF)
            pay_list.append([int(b, 16) for b in parts[3:11]])
            lbl_list.append(1 if parts[11] == "T" else 0)
            if max_frames is not None and len(ts_list) >= max_frames:
                break

    ts_ns = _enforce_monotonic_ns(ts_list)
    can_id = np.asarray(id_list, dtype=np.uint16)
    payload = np.asarray(pay_list, dtype=np.uint8)
    label = np.asarray(lbl_list, dtype=np.uint8)
    groups = compute_attack_episodes(ts_ns, label)
    return CanTrace(name=name, ts_ns=ts_ns, can_id=can_id, payload=payload, label=label, attack_group=groups)


def _load_candump_log(
    filepath: str,
    name: str,
    dlc_only_8: bool = True,
    max_frames: Optional[int] = None,
    t0_ref_sec: Optional[float] = None,
) -> Tuple[CanTrace, float]:
    """Parse candump log `(ts) iface ID#HEX` and return (CanTrace with label=0, t0_sec)."""
    ts_list: List[float] = []
    id_list: List[int] = []
    pay_list: List[List[int]] = []

    with open(filepath, "r", encoding="utf-8", errors="replace") as f:
        for line in f:
            s = line.strip()
            if not s or "#" not in s:
                continue
            parts = s.split()
            ts_val = float(parts[0].strip("()"))
            cid_hex, hex_pay = parts[-1].split("#", 1)
            dlc = len(hex_pay) // 2
            if dlc_only_8 and dlc != 8:
                continue
            b = [int(hex_pay[2 * i : 2 * i + 2], 16) for i in range(min(dlc, 8))]
            while len(b) < 8:
                b.append(0)
            ts_list.append(ts_val)
            id_list.append(int(cid_hex, 16) & 0x7FF)
            pay_list.append(b)
            if max_frames is not None and len(ts_list) >= max_frames:
                break

    t0 = t0_ref_sec if t0_ref_sec is not None else (ts_list[0] if ts_list else 0.0)
    arr = np.asarray(ts_list, dtype=np.float64)
    ts_ns = np.rint((arr - t0) * 1e9).astype(np.int64) if len(arr) > 0 else np.empty(0, dtype=np.int64)
    if len(ts_ns) > 0:
        np.maximum.accumulate(ts_ns, out=ts_ns)
    n = len(ts_ns)
    trace = CanTrace(
        name=name,
        ts_ns=ts_ns,
        can_id=np.asarray(id_list, dtype=np.uint16),
        payload=np.asarray(pay_list, dtype=np.uint8),
        label=np.zeros(n, dtype=np.uint8),
        attack_group=np.zeros(n, dtype=np.int32),
    )
    return trace, t0


def load_speedometer_chrono(train_frac: float = 0.75) -> ChronoSplit:
    """Load Prototype Speedometer chronologically (pre-attack normal split 75/25 -> test from attack onset)."""
    csv_path = os.path.join(ROOT_DIR, "datasets", "Speedometer_dataset.csv")
    full = _load_csv_trace(csv_path, name="Speedometer")
    first_atk = int(np.flatnonzero(full.label == 1)[0])

    # Pre-attack prefix is 100% benign
    n_pre = first_atk
    n_train = int(n_pre * train_frac)
    split = ChronoSplit(
        dataset_name="Speedometer",
        train=full.slice(0, n_train, "_train"),
        cal=full.slice(n_train, n_pre, "_cal"),
        test=full.slice(n_pre, len(full), "_test"),
    )
    split.verify_no_leakage()
    return split


def load_car_hacking_chrono(
    dataset_key: str = "Fuzzing",
    n_train_normal: int = 120_000,
    n_cal_normal: int = 40_000,
    n_test_frames: int = 150_000,
) -> ChronoSplit:
    """Strictly chronological 3-block loader for Car-Hacking CSVs (Fuzzing, Drive Gear, RPM Gauge, DoS).

    Takes the first `n_train_normal` benign frames (ignoring interleaved early attacks if any,
    recording the cutoff timestamp), then the next `n_cal_normal` benign frames strictly after
    train, and then a contiguous blind block of `n_test_frames` (both normal + attack) strictly
    after cal.
    """
    file_map = {
        "Fuzzing": "datasets/Fuzzy_dataset.csv",
        "Drive Gear": "datasets/gear_dataset.csv",
        "RPM Gauge": "datasets/RPM_dataset.csv",
        "DoS": "datasets/DoS_dataset.csv",
    }
    if dataset_key not in file_map:
        raise ValueError(f"Unknown Car-Hacking dataset_key: {dataset_key}")
    filepath = os.path.join(ROOT_DIR, file_map[dataset_key])

    tr_ts: List[float] = []
    tr_id: List[int] = []
    tr_pay: List[List[int]] = []

    cal_ts: List[float] = []
    cal_id: List[int] = []
    cal_pay: List[List[int]] = []

    te_ts: List[float] = []
    te_id: List[int] = []
    te_pay: List[List[int]] = []
    te_lbl: List[int] = []

    t0_sec: Optional[float] = None
    phase = 0  # 0=train benign, 1=cal benign, 2=blind test (all frames)

    with open(filepath, "r", encoding="utf-8", errors="replace") as f:
        for line in f:
            parts = line.strip().split(",")
            if len(parts) != 12 or parts[2] != "8":
                continue
            ts = float(parts[0])
            if t0_sec is None:
                t0_sec = ts
            cid = int(parts[1], 16) & 0x7FF
            pay = [int(b, 16) for b in parts[3:11]]
            is_atk = 1 if parts[11] == "T" else 0

            if phase == 0:
                if is_atk == 0:
                    tr_ts.append(ts)
                    tr_id.append(cid)
                    tr_pay.append(pay)
                    if len(tr_ts) >= n_train_normal:
                        phase = 1
            elif phase == 1:
                if is_atk == 0:
                    cal_ts.append(ts)
                    cal_id.append(cid)
                    cal_pay.append(pay)
                    if len(cal_ts) >= n_cal_normal:
                        phase = 2
            else:
                te_ts.append(ts)
                te_id.append(cid)
                te_pay.append(pay)
                te_lbl.append(is_atk)
                if len(te_ts) >= n_test_frames:
                    break

    assert t0_sec is not None

    def _mk(name: str, tsl: List[float], idl: List[int], payl: List[List[int]], lbll: Optional[List[int]]) -> CanTrace:
        arr = np.asarray(tsl, dtype=np.float64)
        ns = np.rint((arr - t0_sec) * 1e9).astype(np.int64)
        np.maximum.accumulate(ns, out=ns)
        lbl = np.asarray(lbll, dtype=np.uint8) if lbll is not None else np.zeros(len(ns), dtype=np.uint8)
        grp = compute_attack_episodes(ns, lbl) if lbll is not None else np.zeros(len(ns), dtype=np.int32)
        return CanTrace(
            name=name,
            ts_ns=ns,
            can_id=np.asarray(idl, dtype=np.uint16),
            payload=np.asarray(payl, dtype=np.uint8),
            label=lbl,
            attack_group=grp,
        )

    split = ChronoSplit(
        dataset_name=dataset_key,
        train=_mk(f"{dataset_key}_train", tr_ts, tr_id, tr_pay, None),
        cal=_mk(f"{dataset_key}_cal", cal_ts, cal_id, cal_pay, None),
        test=_mk(f"{dataset_key}_test", te_ts, te_id, te_pay, te_lbl),
    )
    split.verify_no_leakage()
    return split


def load_opel_astra_chrono(
    attack_scenario: str = "replay",
    train_frac: float = 0.75,
    max_train_cal_frames: int = 200_000,
    max_test_frames: Optional[int] = None,
) -> ChronoSplit:
    """Load OpelAstra chronologically using official `training.log` (75/25) and attack test log.

    Supported `attack_scenario`: 'testing' (pure benign), 'replay', 'dosattack',
    'fuzzing_payload', 'fuzzing_canid', 'diagnostic'.
    All ground-truth labels strictly follow `datasets/data/OpelAstra/README`.
    """
    base_dir = os.path.join(ROOT_DIR, "datasets", "data", "OpelAstra")
    train_log = os.path.join(base_dir, "training.log")
    test_log = os.path.join(base_dir, f"{attack_scenario}.log")
    if not os.path.exists(test_log):
        raise FileNotFoundError(f"OpelAstra log not found: {test_log}")

    # Load tail of training.log (or prefix up to max_train_cal_frames) keeping chronological order
    tr_full, t0_sec = _load_candump_log(
        train_log,
        name="OpelAstra_train_full",
        dlc_only_8=True,
        max_frames=max_train_cal_frames,
    )
    n_tr = int(len(tr_full) * train_frac)
    train_trace = tr_full.slice(0, n_tr, "_train")
    cal_trace = tr_full.slice(n_tr, len(tr_full), "_cal")

    # Load test trace using exact same t0_sec so timestamps are strictly > cal_trace
    te_trace, _ = _load_candump_log(
        test_log,
        name=f"OpelAstra_{attack_scenario}",
        dlc_only_8=True,
        max_frames=max_test_frames,
        t0_ref_sec=t0_sec,
    )

    # Apply exact ground-truth labels from OpelAstra/README
    lbl = np.zeros(len(te_trace), dtype=np.uint8)
    ts_abs = (te_trace.ts_ns.astype(np.float64) / 1e9) + t0_sec

    if attack_scenario == "replay":
        # README: CAN ID 0x1A1, payload 000041407D614900, 1536575013.172200 .. 1536575013.247372
        target_pay = np.array([0x00, 0x00, 0x41, 0x40, 0x7D, 0x61, 0x49, 0x00], dtype=np.uint8)
        in_win = (ts_abs >= 1536575013.1720) & (ts_abs <= 1536575013.2475)
        match_id = te_trace.can_id == 0x1A1
        match_pay = np.all(te_trace.payload == target_pay[None, :], axis=1)
        lbl[in_win & match_id & match_pay] = 1
    elif attack_scenario == "dosattack":
        # README: CAN ID 0x000, payload 0000000000000000, 1536574995.000091 .. 1536575004.999811
        in_win = (ts_abs >= 1536574995.0000) & (ts_abs <= 1536575005.0000)
        lbl[in_win & (te_trace.can_id == 0x000)] = 1
    elif attack_scenario == "fuzzing_payload":
        # README: CAN ID 0x0C9, payload FFFFFFFFFFFFFFFF, 1536574999.332..1536574999.446
        ff = np.full(8, 0xFF, dtype=np.uint8)
        match_pay = np.all(te_trace.payload == ff[None, :], axis=1)
        lbl[(te_trace.can_id == 0x0C9) & match_pay] = 1
    elif attack_scenario == "fuzzing_canid":
        # README: unseen IDs 0x111, 0x222, 0x333, 0x444 with payload FFFFFFFFFFFFFFFF
        ff = np.full(8, 0xFF, dtype=np.uint8)
        match_id = np.isin(te_trace.can_id, [0x111, 0x222, 0x333, 0x444])
        match_pay = np.all(te_trace.payload == ff[None, :], axis=1)
        lbl[match_id & match_pay] = 1
    elif attack_scenario == "diagnostic":
        # README: diagnostic IDs 0x760, 0x7E0, 0x726 with zero payload
        zz = np.zeros(8, dtype=np.uint8)
        match_id = np.isin(te_trace.can_id, [0x760, 0x7E0, 0x726])
        match_pay = np.all(te_trace.payload == zz[None, :], axis=1)
        lbl[match_id & match_pay] = 1
    elif attack_scenario != "testing":
        raise ValueError(f"Unsupported OpelAstra scenario: {attack_scenario}")

    te_trace.label = lbl
    te_trace.attack_group = compute_attack_episodes(te_trace.ts_ns, lbl)

    split = ChronoSplit(
        dataset_name=f"OpelAstra_{attack_scenario}",
        train=train_trace,
        cal=cal_trace,
        test=te_trace,
    )
    split.verify_no_leakage()
    return split


def inject_suffix_only_attack(
    benign_trace: CanTrace,
    target_can_id: Optional[int] = None,
    n_bursts: int = 5,
    burst_len: int = 20,
    suffix_xor_mask: Tuple[int, int, int] = (0x5A, 0xA5, 0xFF),
    preserve_live_prefix: bool = False,
) -> CanTrace:
    """Create a controlled suffix tampering trace mutating D5..D7.

    Two explicit modes:
      - `preserve_live_prefix=False` (`suffix_tamper_recurring_75b`): repeats the anchor's benign
        prefix + tampered suffix across the burst (tests exact 75-bit recurrence via `Cache2_ALLOW`
        + `Cache2_BLOCK_FULL`).
      - `preserve_live_prefix=True` (`suffix_tamper_live_prefix`): mutates ONLY D5..D7 of each
        live frame while preserving its original live D0..D4 (exposes the N=5 informational limit
        when prefixes vary every frame).
    """
    assert len(benign_trace) > 0
    if target_can_id is None:
        # Pick the most frequent CAN ID in the trace
        vals, cnts = np.unique(benign_trace.can_id, return_counts=True)
        target_can_id = int(vals[int(np.argmax(cnts))])

    ts = benign_trace.ts_ns.copy()
    cid = benign_trace.can_id.copy()
    pay = benign_trace.payload.copy()
    lbl = benign_trace.label.copy()
    grp = benign_trace.attack_group.copy()

    id_pos = np.flatnonzero(cid == target_can_id)
    if len(id_pos) < n_bursts * burst_len + 20:
        raise ValueError(f"Not enough frames for target_can_id=0x{target_can_id:03X}")

    ep_id = int(np.max(grp)) if len(grp) > 0 else 0
    stride = len(id_pos) // (n_bursts + 1)
    mask = np.array(suffix_xor_mask, dtype=np.uint8)

    for b in range(n_bursts):
        ep_id += 1
        start_k = (b + 1) * stride
        anchor_idx = int(id_pos[start_k])
        anchor_prefix = pay[anchor_idx, :5].copy()
        anchor_bad_suffix = np.bitwise_xor(pay[anchor_idx, 5:8], mask)
        for j in range(burst_len):
            idx = int(id_pos[start_k + j])
            if preserve_live_prefix:
                pay[idx, 5:8] = np.bitwise_xor(pay[idx, 5:8], mask)
            else:
                pay[idx, :5] = anchor_prefix
                pay[idx, 5:8] = anchor_bad_suffix
            lbl[idx] = 1
            grp[idx] = ep_id

    tag = "suffix_live_prefix" if preserve_live_prefix else "suffix_recurring_75b"
    return CanTrace(
        name=f"{benign_trace.name}_{tag}_0x{target_can_id:03X}",
        ts_ns=ts,
        can_id=cid,
        payload=pay,
        label=lbl,
        attack_group=grp,
    )


def build_synthetic_ecu_grouping(
    can_ids: np.ndarray,
    n_ecus: int = 8,
    seed: int = 42,
) -> Dict[int, int]:
    """Deterministically group multiple CAN IDs into synthetic physical ECUs for TEC sensitivity."""
    unique_ids = sorted(int(x) for x in np.unique(can_ids))
    rng = np.random.default_rng(seed)
    perm = rng.permutation(len(unique_ids))
    ecu_map: Dict[int, int] = {}
    for rank, idx in enumerate(perm):
        ecu_map[unique_ids[int(idx)]] = rank % max(1, n_ecus)
    return ecu_map


def select_smooth_physical_target(
    ref_trace: CanTrace,
    min_frames: int = 1000,
) -> Tuple[int, int]:
    """Select (can_id, byte_idx in 0..4) with high dynamic span and smooth step-to-step evolution."""
    best_score = -1.0
    best_pair = (int(ref_trace.can_id[0]), 0)
    for cid in sorted(int(x) for x in np.unique(ref_trace.can_id)):
        m = ref_trace.can_id == cid
        if int(np.sum(m)) < min_frames:
            continue
        p = ref_trace.payload[m, :5].astype(np.float64)
        spans = p.max(axis=0) - p.min(axis=0)
        mean_d = np.mean(np.abs(np.diff(p, axis=0)), axis=0)
        for b in range(5):
            if spans[b] >= 40.0 and mean_d[b] <= 15.0:
                sc = float(spans[b] / (mean_d[b] + 1.0))
                if sc > best_score:
                    best_score = sc
                    best_pair = (cid, b)
    return best_pair


def inject_in_range_step_attack(
    benign_trace: CanTrace,
    train_cal_trace: CanTrace,
    target_can_id: Optional[int] = None,
    target_byte: Optional[int] = None,
    n_bursts: int = 5,
    burst_len: int = 20,
) -> CanTrace:
    """In-place, in-cadence, strictly in-range step/masquerade spoofing.

    Preserves exact frame timestamps (`R_dt == 0`) and injects authentic normal payloads
    drawn from `train_cal_trace` for `target_can_id` whose `target_byte` is maximally
    distant from the live value at burst onset (100% inside `[min_b, max_b]`!).
    """
    if target_can_id is None or target_byte is None:
        auto_cid, auto_b = select_smooth_physical_target(train_cal_trace)
        target_can_id = auto_cid if target_can_id is None else target_can_id
        target_byte = auto_b if target_byte is None else target_byte

    ref_pay = train_cal_trace.payload[train_cal_trace.can_id == target_can_id]
    if len(ref_pay) == 0:
        raise ValueError(f"No reference frames for target_can_id=0x{target_can_id:03X}")

    ts = benign_trace.ts_ns.copy()
    cid = benign_trace.can_id.copy()
    pay = benign_trace.payload.copy()
    lbl = benign_trace.label.copy()
    grp = benign_trace.attack_group.copy()

    id_pos = np.flatnonzero(cid == target_can_id)
    if len(id_pos) < n_bursts * burst_len + 40:
        raise ValueError(f"Not enough frames for target_can_id=0x{target_can_id:03X}")

    ep_id = int(np.max(grp)) if len(grp) > 0 else 0
    stride = len(id_pos) // (n_bursts + 1)
    ref_col = ref_pay[:, target_byte].astype(np.int32)

    for b in range(n_bursts):
        ep_id += 1
        start_k = (b + 1) * stride
        live_val = int(pay[int(id_pos[start_k]), target_byte])
        # Pick authentic historical target_byte value from train_cal maximally distant
        # in circular distance (if wrapping) and strictly in [min_b, max_b], mutating ONLY
        # target_byte while preserving all other 7 live bytes intact!
        circ_d = np.minimum(np.abs(ref_col - live_val), 256 - np.abs(ref_col - live_val))
        best_ref_idx = int(np.argmax(circ_d))
        spoof_val = np.uint8(ref_pay[best_ref_idx, target_byte])
        for j in range(burst_len):
            idx = int(id_pos[start_k + j])
            pay[idx, target_byte] = spoof_val
            lbl[idx] = 1
            grp[idx] = ep_id

    return CanTrace(
        name=f"{benign_trace.name}_inrange_step_0x{target_can_id:03X}_D{target_byte}",
        ts_ns=ts,
        can_id=cid,
        payload=pay,
        label=lbl,
        attack_group=grp,
    )


def inject_in_range_gradual_ramp_attack(
    benign_trace: CanTrace,
    train_cal_trace: CanTrace,
    target_can_id: Optional[int] = None,
    target_byte: Optional[int] = None,
    slope_per_frame: int = 6,
    n_bursts: int = 5,
    burst_len: int = 30,
) -> CanTrace:
    """In-place, in-cadence, strictly in-range gradual ramp/drift spoofing.

    Preserves exact frame timestamps (`R_dt == 0`) and smoothly ramps `target_byte`
    away from the true trajectory at `±slope_per_frame` while clamping strictly inside
    the authentic `[min_b, max_b]` observed in `train_cal_trace`.
    """
    if target_can_id is None or target_byte is None:
        auto_cid, auto_b = select_smooth_physical_target(train_cal_trace)
        target_can_id = auto_cid if target_can_id is None else target_can_id
        target_byte = auto_b if target_byte is None else target_byte

    ref_pay = train_cal_trace.payload[train_cal_trace.can_id == target_can_id]
    if len(ref_pay) == 0:
        raise ValueError(f"No reference frames for target_can_id=0x{target_can_id:03X}")
    lo_b = int(np.min(ref_pay[:, target_byte]))
    hi_b = int(np.max(ref_pay[:, target_byte]))

    ts = benign_trace.ts_ns.copy()
    cid = benign_trace.can_id.copy()
    pay = benign_trace.payload.copy()
    lbl = benign_trace.label.copy()
    grp = benign_trace.attack_group.copy()

    id_pos = np.flatnonzero(cid == target_can_id)
    if len(id_pos) < n_bursts * burst_len + 40:
        raise ValueError(f"Not enough frames for target_can_id=0x{target_can_id:03X}")

    ep_id = int(np.max(grp)) if len(grp) > 0 else 0
    stride = len(id_pos) // (n_bursts + 1)

    for b in range(n_bursts):
        ep_id += 1
        start_k = (b + 1) * stride
        anchor_val = int(pay[int(id_pos[start_k]), target_byte])
        # Ramp toward whichever end of [lo_b, hi_b] offers more headroom
        direction = 1 if (hi_b - anchor_val) >= (anchor_val - lo_b) else -1
        for j in range(burst_len):
            idx = int(id_pos[start_k + j])
            drifted = anchor_val + direction * (j + 1) * slope_per_frame
            drifted = max(lo_b, min(hi_b, drifted))
            pay[idx, target_byte] = np.uint8(drifted)
            lbl[idx] = 1
            grp[idx] = ep_id

    return CanTrace(
        name=f"{benign_trace.name}_inrange_ramp_0x{target_can_id:03X}_D{target_byte}",
        ts_ns=ts,
        can_id=cid,
        payload=pay,
        label=lbl,
        attack_group=grp,
    )


def inject_in_cadence_stale_replay_attack(
    benign_trace: CanTrace,
    target_can_id: Optional[int] = None,
    target_byte: Optional[int] = None,
    n_bursts: int = 5,
    burst_len: int = 25,
    lookback_frames: int = 300,
) -> CanTrace:
    """In-place, in-cadence stale-state replay (masquerade with authentic past trajectory).

    Replaces `burst_len` consecutive frames of `target_can_id` with a contiguous authentic
    segment recorded `lookback_frames` earlier, preserving exact timestamps (`R_dt == 0`)
    and 100% authentic payloads.
    """
    if target_can_id is None or target_byte is None:
        auto_cid, auto_b = select_smooth_physical_target(benign_trace, min_frames=500)
        target_can_id = auto_cid if target_can_id is None else target_can_id
        target_byte = auto_b if target_byte is None else target_byte

    ts = benign_trace.ts_ns.copy()
    cid = benign_trace.can_id.copy()
    pay = benign_trace.payload.copy()
    lbl = benign_trace.label.copy()
    grp = benign_trace.attack_group.copy()

    id_pos = np.flatnonzero(cid == target_can_id)
    if len(id_pos) < lookback_frames + n_bursts * burst_len + 20:
        raise ValueError(f"Not enough frames for stale replay on 0x{target_can_id:03X}")

    ep_id = int(np.max(grp)) if len(grp) > 0 else 0
    usable = len(id_pos) - lookback_frames - burst_len
    stride = max(burst_len + 10, usable // (n_bursts + 1))

    # Keep unmodified copy of payloads so lookback always reads authentic benign history
    orig_pay = benign_trace.payload

    for b in range(n_bursts):
        ep_id += 1
        start_k = lookback_frames + (b + 1) * stride
        if start_k + burst_len >= len(id_pos):
            start_k = len(id_pos) - burst_len - 1
        # Choose lookback offset inside [lookback_frames//2 .. lookback_frames] maximizing initial discrepancy
        live_v = int(orig_pay[int(id_pos[start_k]), target_byte])
        best_src = start_k - lookback_frames
        best_diff = -1
        for cand_off in range(lookback_frames // 2, lookback_frames + 1, 20):
            src_k = start_k - cand_off
            if src_k < 0:
                continue
            d = abs(int(orig_pay[int(id_pos[src_k]), target_byte]) - live_v)
            if d > best_diff:
                best_diff = d
                best_src = src_k

        for j in range(burst_len):
            dst_idx = int(id_pos[start_k + j])
            src_idx = int(id_pos[best_src + j])
            pay[dst_idx] = orig_pay[src_idx]
            lbl[dst_idx] = 1
            grp[dst_idx] = ep_id

    return CanTrace(
        name=f"{benign_trace.name}_incadence_replay_0x{target_can_id:03X}_D{target_byte}",
        ts_ns=ts,
        can_id=cid,
        payload=pay,
        label=lbl,
        attack_group=grp,
    )
