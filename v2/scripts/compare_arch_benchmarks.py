#!/usr/bin/env python3
"""Validate and compare multi-architecture C11 benchmark JSON reports (schema v1.3).

Zero external dependencies (Python 3 standard library only).
"""

from __future__ import annotations

import argparse
import glob
import json
import os
import statistics
import sys
from typing import Any, Dict, List, Tuple

MICROKERNELS: List[str] = [
    "k_l0_s512",
    "k_l0_s16384",
    "k_cache_allow",
    "k_cache_block_full",
    "k_l1_a_b1",
    "k_l2_b1_ar4_i16",
    "k_l2_c_ar4_i16",
    "k_l3_a_attn_k16",
    "k_l3_a_linear_k16",
    "k_l3_b1_attn",
    "k_l3_c_attn",
]

ISOLATED_PATHS: List[str] = [
    "path_phase_a",
    "path_d4_fast_hit",
    "path_d4_miss_s512",
    "path_d4_miss_s16384",
    "path_d7_audit",
]

CONTENDED_PATHS: List[str] = [
    "contended_phase_a",
    "contended_d4_miss_s512",
    "contended_d7_audit",
    "contended_d7_block_lookup",
]

ALL_BENCH_KEYS: List[str] = MICROKERNELS + ISOLATED_PATHS + CONTENDED_PATHS


def _check_subwindows(obj: Dict[str, Any], label: str, errors: List[str]) -> None:
    wc = obj.get("writer_commits_during_reader")
    if not (isinstance(wc, int) and wc > 0):
        errors.append(f"{label} writer_commits_during_reader={wc!r} <= 0")
    sw_tot = obj.get("subwindows_total")
    sw_prog = obj.get("subwindows_with_writer_progress")
    if not (isinstance(sw_tot, int) and sw_tot > 0):
        errors.append(f"{label} subwindows_total={sw_tot!r} <= 0")
    if not (isinstance(sw_prog, int) and sw_prog > 0):
        errors.append(f"{label} subwindows_with_writer_progress={sw_prog!r} <= 0")
    elif isinstance(sw_tot, int) and sw_prog > sw_tot:
        errors.append(f"{label} subwindows_with_writer_progress={sw_prog} > subwindows_total={sw_tot}")
    sw_min = obj.get("writer_commits_per_subwindow_min")
    sw_max = obj.get("writer_commits_per_subwindow_max")
    if not (isinstance(sw_min, int) and sw_min >= 0):
        errors.append(f"{label} writer_commits_per_subwindow_min={sw_min!r}")
    if not (isinstance(sw_max, int) and sw_max >= 0):
        errors.append(f"{label} writer_commits_per_subwindow_max={sw_max!r}")
    elif isinstance(sw_min, int) and sw_max < sw_min:
        errors.append(f"{label} writer_commits_per_subwindow_max={sw_max} < min={sw_min}")


def validate_report(data: Dict[str, Any], path: str, allow_single_core: bool = False) -> List[str]:
    errors: List[str] = []

    if data.get("schema_version") != "1.3":
        errors.append(f"{path}: schema_version={data.get('schema_version')!r} != '1.3'")

    if "timer_overhead_ns" not in data:
        errors.append(f"{path}: missing timer_overhead_ns")

    rt_env = data.get("runtime_env")
    if not isinstance(rt_env, dict):
        errors.append(f"{path}: missing runtime_env object")
    else:
        if not allow_single_core and rt_env.get("distinct_cores_verified") is not True:
            errors.append(
                f"{path}: runtime_env.distinct_cores_verified={rt_env.get('distinct_cores_verified')!r} "
                f"(pass --allow-single-core only for non-multicore smoke tests)"
            )
        if not allow_single_core and rt_env.get("allow_single_core_override") is True:
            errors.append(f"{path}: runtime_env.allow_single_core_override is True without --allow-single-core")
        pf = rt_env.get("prefault_summary")
        if not isinstance(pf, dict) or not (isinstance(pf.get("regions_touched"), int) and pf["regions_touched"] > 0):
            errors.append(f"{path}: invalid or missing runtime_env.prefault_summary")

    integ = data.get("integrity_2t")
    if not isinstance(integ, dict):
        errors.append(f"{path}: missing integrity_2t object")
    else:
        if integ.get("gate_passed") is not True:
            errors.append(f"{path}: integrity_2t.gate_passed={integ.get('gate_passed')!r}")
        if integ.get("temporal_torn_read_errors") != 0:
            errors.append(f"{path}: temporal_torn_read_errors={integ.get('temporal_torn_read_errors')}")
        if integ.get("kv_torn_read_errors") != 0:
            errors.append(f"{path}: kv_torn_read_errors={integ.get('kv_torn_read_errors')}")
        if not (isinstance(integ.get("kv_updates_observed"), int) and integ["kv_updates_observed"] > 0):
            errors.append(f"{path}: kv_updates_observed={integ.get('kv_updates_observed')} <= 0")
        _check_subwindows(integ, f"{path}: integrity_2t", errors)
        if not allow_single_core and integ.get("distinct_cores_verified") is not True:
            errors.append(f"{path}: integrity_2t.distinct_cores_verified={integ.get('distinct_cores_verified')!r}")

    fix = data.get("fixtures", {})
    d512 = fix.get("l0_s512_avg_depth_observed")
    d16k = fix.get("l0_s16384_avg_depth_observed")
    if not isinstance(d512, (int, float)) or abs(float(d512) - 7.0) > 1e-4:
        errors.append(f"{path}: l0_s512_avg_depth_observed={d512!r} != 7.0")
    if not isinstance(d16k, (int, float)) or abs(float(d16k) - 10.0) > 1e-4:
        errors.append(f"{path}: l0_s16384_avg_depth_observed={d16k!r} != 10.0")

    benches = data.get("benchmarks")
    if not isinstance(benches, dict):
        errors.append(f"{path}: missing benchmarks object")
        return errors

    for key in ALL_BENCH_KEYS:
        entry = benches.get(key)
        if not isinstance(entry, dict):
            errors.append(f"{path}: missing benchmark '{key}'")
            continue
        cov = entry.get("coverage", {})
        if cov.get("gate_passed") is not True:
            errors.append(f"{path}: benchmark '{key}' gate_passed={cov.get('gate_passed')!r}")
        if key in CONTENDED_PATHS:
            ov = entry.get("overlap", {})
            n_samp = entry.get("per_call_ns", {}).get("n_samples")
            if not allow_single_core and ov.get("distinct_cores_verified") is not True:
                errors.append(f"{path}: '{key}' distinct_cores_verified={ov.get('distinct_cores_verified')!r}")
            _check_subwindows(ov, f"{path}: '{key}'", errors)
            upd = ov.get("updates_observed_by_reader")
            if not (isinstance(upd, int) and upd > 0):
                errors.append(f"{path}: '{key}' updates_observed_by_reader={upd!r} <= 0")
            if key in ("contended_d4_miss_s512", "contended_d7_audit") and ov.get("set_overlap_verified") is not True:
                errors.append(f"{path}: '{key}' set_overlap_verified={ov.get('set_overlap_verified')!r}")

            if key == "contended_d4_miss_s512":
                na = entry.get("per_call_full_path_ns", {}).get("n_samples")
                nb = entry.get("per_call_contended_early_exit_ns", {}).get("n_samples")
                if na != cov.get("l0_evals") or nb != cov.get("prefix_contended_early_exit"):
                    errors.append(f"{path}: '{key}' sub-distribution counts ({na}, {nb}) mismatch coverage")
                if isinstance(na, int) and isinstance(nb, int) and na + nb != n_samp:
                    errors.append(f"{path}: '{key}' sub-distribution sum {na}+{nb} != n_samples={n_samp}")
            elif key == "contended_d7_audit":
                na = entry.get("per_call_audit_completed_ns", {}).get("n_samples")
                nb = entry.get("per_call_contended_early_exit_ns", {}).get("n_samples")
                if na != cov.get("suffix_audits") or nb != cov.get("seqlock_contended"):
                    errors.append(f"{path}: '{key}' sub-distribution counts ({na}, {nb}) mismatch coverage")
                if isinstance(na, int) and isinstance(nb, int) and na + nb != n_samp:
                    errors.append(f"{path}: '{key}' sub-distribution sum {na}+{nb} != n_samples={n_samp}")
            elif key == "contended_d7_block_lookup":
                na = entry.get("per_call_hit_ns", {}).get("n_samples")
                nb = entry.get("per_call_contended_ns", {}).get("n_samples")
                if na != cov.get("block_full_hits") or nb != cov.get("seqlock_contended"):
                    errors.append(f"{path}: '{key}' sub-distribution counts ({na}, {nb}) mismatch coverage")
                if isinstance(na, int) and isinstance(nb, int) and na + nb != n_samp:
                    errors.append(f"{path}: '{key}' sub-distribution sum {na}+{nb} != n_samples={n_samp}")

    return errors


def expand_spec(spec: str) -> List[str]:
    if os.path.isdir(spec):
        return sorted(glob.glob(os.path.join(spec, "bench_*.json")))
    if os.path.isfile(spec):
        return [spec]
    matched = sorted(glob.glob(spec))
    return [m for m in matched if os.path.isfile(m)]


def load_json(path: str) -> Dict[str, Any]:
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def fmt_agg(vals: List[float], unit: str = "") -> str:
    if not vals:
        return "n/a"
    med = statistics.median(vals)
    if len(vals) == 1:
        return f"{med:.1f}{unit}"
    lo = min(vals)
    hi = max(vals)
    return f"{med:.1f}{unit} ({lo:.1f}..{hi:.1f})"


def agg_median(runs: List[Dict[str, Any]], bench_key: str, section: str, metric: str) -> float:
    vals = [float(r["benchmarks"][bench_key][section][metric]) for r in runs]
    return statistics.median(vals)


def agg_vals(runs: List[Dict[str, Any]], bench_key: str, section: str, metric: str) -> List[float]:
    out: List[float] = []
    for r in runs:
        sec = r["benchmarks"][bench_key].get(section, {})
        val = sec.get(metric)
        if val is not None:
            out.append(float(val))
    return out


def render_markdown(groups: List[Tuple[str, List[Dict[str, Any]]]]) -> str:
    lines: List[str] = []
    lines.append("# CAN-IPS v2.0 C11 Multi-Architecture Benchmark Comparison")
    lines.append("")

    # 1. Overview table
    lines.append("## 1. Environment, Integrity & Memory Overview")
    lines.append("")
    lines.append("| Group | Runs | Arch / Model | Profile | Distinct Cores | Torn Errors (Temp / KV) | RT Mem Logical / Alloc / RSS (KiB) |")
    lines.append("| :--- | :---: | :--- | :--- | :---: | :---: | :---: |")
    for label, runs in groups:
        r0 = runs[0]
        cpu = r0.get("cpu_info", {})
        bi = r0.get("build_info", {})
        integ = r0.get("integrity_2t", {})
        mem = r0.get("memory_bytes", {})
        log_k = mem.get("logical_bytes", {}).get("rt_total_with_s512", 0) / 1024.0
        alloc_k = mem.get("allocated_bytes", {}).get("rt_total_with_s512", 0) / 1024.0
        rss_k = mem.get("process_bytes", {}).get("proc_vm_rss_bytes", 0) / 1024.0
        arch_model = f"{bi.get('arch_macro', '?')} / {cpu.get('model_name', '?')}"
        dist = all(bool(r["integrity_2t"].get("distinct_cores_verified")) for r in runs)
        t_err = sum(int(r["integrity_2t"]["temporal_torn_read_errors"]) for r in runs)
        k_err = sum(int(r["integrity_2t"]["kv_torn_read_errors"]) for r in runs)
        lines.append(
            f"| {label} | {len(runs)} | {arch_model} | {bi.get('profile', '?')} | "
            f"{'Yes' if dist else 'No'} | {t_err} / {k_err} | "
            f"{log_k:.1f} / {alloc_k:.1f} / {rss_k:.1f} |"
        )
    lines.append("")

    # 2. Per-call latency comparison
    lines.append("## 2. Individual Call Latency (`per_call_ns`)")
    lines.append("")
    base_label, base_runs = groups[0]
    header = "| Benchmark | " + " | ".join(f"{lbl} P50 / P99 / Max (ns)" for lbl, _ in groups)
    if len(groups) >= 2:
        header += " | " + " | ".join(f"{lbl}/{base_label} P50 / P99" for lbl, _ in groups[1:])
    header += " | Deadline Misses (wire/hw0/hw2/hw10) |"
    lines.append(header)

    sep = "| :--- | " + " | ".join(":---:" for _ in groups)
    if len(groups) >= 2:
        sep += " | " + " | ".join(":---:" for _ in groups[1:])
    sep += " | :---: |"
    lines.append(sep)

    for key in ALL_BENCH_KEYS:
        row = f"| `{key}` |"
        for _, runs in groups:
            p50_s = fmt_agg(agg_vals(runs, key, "per_call_ns", "p50_ns"))
            p99_s = fmt_agg(agg_vals(runs, key, "per_call_ns", "p99_ns"))
            max_s = fmt_agg(agg_vals(runs, key, "per_call_ns", "max_ns"))
            row += f" {p50_s} / {p99_s} / {max_s} |"
        if len(groups) >= 2:
            b50 = agg_median(base_runs, key, "per_call_ns", "p50_ns")
            b99 = agg_median(base_runs, key, "per_call_ns", "p99_ns")
            for _, runs in groups[1:]:
                t50 = agg_median(runs, key, "per_call_ns", "p50_ns")
                t99 = agg_median(runs, key, "per_call_ns", "p99_ns")
                r50 = f"{t50 / b50:.2f}x" if b50 > 0 else "n/a"
                r99 = f"{t99 / b99:.2f}x" if b99 > 0 else "n/a"
                row += f" {r50} / {r99} |"
        if key in ISOLATED_PATHS or key in CONTENDED_PATHS:
            miss_parts = []
            for lbl, runs in groups:
                mw = max(int(r["benchmarks"][key]["misses"]["wire_raw"]) for r in runs)
                m0 = max(int(r["benchmarks"][key]["misses"]["code_hw_0us"]) for r in runs)
                m2 = max(int(r["benchmarks"][key]["misses"]["code_hw_2us"]) for r in runs)
                m10 = max(int(r["benchmarks"][key]["misses"]["code_hw_10us"]) for r in runs)
                miss_parts.append(f"{lbl}:{mw}/{m0}/{m2}/{m10}")
            row += " " + "; ".join(miss_parts) + " |"
        else:
            row += " - |"
        lines.append(row)
    lines.append("")

    # 3. Batch amortized cost (11 microkernels)
    lines.append("## 3. Amortized Block Cost (`batch_amortized_ns` — 11 Microkernels)")
    lines.append("")
    lines.append("> **Note:** Values below are batch-averaged cost per call across independent batches (`K` consecutive calls per timer pair) and are **not** equivalent to single-call tail percentiles.")
    lines.append("")
    lines.append("| Microkernel | " + " | ".join(f"{lbl} Mean / P50 / P99 (ns)" for lbl, _ in groups) + " |")
    lines.append("| :--- | " + " | ".join(":---:" for _ in groups) + " |")
    for key in MICROKERNELS:
        row = f"| `{key}` |"
        for _, runs in groups:
            mn = fmt_agg(agg_vals(runs, key, "batch_amortized_ns", "mean_ns"))
            p50 = fmt_agg(agg_vals(runs, key, "batch_amortized_ns", "p50_ns"))
            p99 = fmt_agg(agg_vals(runs, key, "batch_amortized_ns", "p99_ns"))
            row += f" {mn} / {p50} / {p99} |"
        lines.append(row)
    lines.append("")

    # 4. Contention factor (pure completed path vs isolated baseline)
    lines.append("## 4. Seqlock / Triple-Buffer Contention Factor (Pure Path vs. Isolated)")
    lines.append("")
    lines.append("> **Note:** Ratios compare the **pure completed-path sub-distribution** under contention against the matching isolated baseline, excluding early-exit fail-closed samples. Aggregate operational latencies (`per_call_ns`) are shown in Section 2, and the completed vs. early-exit breakdown is shown in Section 5.")
    lines.append("")
    lines.append("| Path Pair (Pure Sub-Dist vs. Isolated) | " + " | ".join(f"{lbl} P99 Ratio / Max Ratio (Subwin Prog, Distinct)" for lbl, _ in groups) + " |")
    lines.append("| :--- | " + " | ".join(":---:" for _ in groups) + " |")
    pairs = [
        ("phase_a", "contended_phase_a", "per_call_ns", "path_phase_a"),
        ("d4_miss_s512 (full)", "contended_d4_miss_s512", "per_call_full_path_ns", "path_d4_miss_s512"),
        ("d7_audit (completed)", "contended_d7_audit", "per_call_audit_completed_ns", "path_d7_audit"),
        ("d7_block_lookup (hit)", "contended_d7_block_lookup", "per_call_hit_ns", "k_cache_block_full"),
    ]
    for name, c_key, c_sec, p_key in pairs:
        row = f"| `{name}` |"
        for _, runs in groups:
            c99_v = agg_vals(runs, c_key, c_sec, "p99_ns")
            p99_v = agg_vals(runs, p_key, "per_call_ns", "p99_ns")
            cmx_v = agg_vals(runs, c_key, c_sec, "max_ns")
            pmx_v = agg_vals(runs, p_key, "per_call_ns", "max_ns")
            c99 = statistics.median(c99_v) if c99_v else 0.0
            p99 = statistics.median(p99_v) if p99_v else 0.0
            cmx = statistics.median(cmx_v) if cmx_v else 0.0
            pmx = statistics.median(pmx_v) if pmx_v else 0.0
            dist = all(bool(r["benchmarks"][c_key]["overlap"].get("distinct_cores_verified")) for r in runs)
            sw_min_p = min(int(r["benchmarks"][c_key]["overlap"]["subwindows_with_writer_progress"]) for r in runs)
            sw_tot = int(runs[0]["benchmarks"][c_key]["overlap"]["subwindows_total"])
            r99 = f"{c99 / p99:.2f}x" if (c99_v and p99 > 0) else "n/a"
            rmx = f"{cmx / pmx:.2f}x" if (cmx_v and pmx > 0) else "n/a"
            row += f" {r99} / {rmx} ({sw_min_p}/{sw_tot}, {'Yes' if dist else 'No'}) |"
        lines.append(row)
    lines.append("")

    # 5. Contended path breakdown (pure vs early-exit sub-distributions)
    lines.append("## 5. Contended Path Sub-Distributions (Completed vs. Early-Exit Fail-Closed)")
    lines.append("")
    lines.append("| Benchmark / Branch | " + " | ".join(f"{lbl} n_samples / P50 / P99 / Max (ns)" for lbl, _ in groups) + " |")
    lines.append("| :--- | " + " | ".join(":---:" for _ in groups) + " |")
    sub_rows = [
        ("contended_d4_miss_s512", "per_call_full_path_ns", "full_path"),
        ("contended_d4_miss_s512", "per_call_contended_early_exit_ns", "early_exit_prefix_cnt"),
        ("contended_d7_audit", "per_call_audit_completed_ns", "audit_completed"),
        ("contended_d7_audit", "per_call_contended_early_exit_ns", "early_exit_bf_cnt"),
        ("contended_d7_block_lookup", "per_call_hit_ns", "hit"),
        ("contended_d7_block_lookup", "per_call_contended_ns", "contended"),
    ]
    for c_key, sec, s_lbl in sub_rows:
        row = f"| `{c_key}` · `{s_lbl}` |"
        for _, runs in groups:
            ns_vals = [int(r["benchmarks"][c_key][sec]["n_samples"]) for r in runs]
            ns_s = f"{min(ns_vals)}..{max(ns_vals)}" if min(ns_vals) != max(ns_vals) else str(ns_vals[0])
            p50_s = fmt_agg(agg_vals(runs, c_key, sec, "p50_ns"))
            p99_s = fmt_agg(agg_vals(runs, c_key, sec, "p99_ns"))
            max_s = fmt_agg(agg_vals(runs, c_key, sec, "max_ns"))
            row += f" {ns_s} / {p50_s} / {p99_s} / {max_s} |"
        lines.append(row)
    lines.append("")

    return "\n".join(lines)


def main() -> int:
    parser = argparse.ArgumentParser(description="Validate and compare CAN-IPS v2.0 C11 benchmark JSONs.")
    parser.add_argument("inputs", nargs="*", help="JSON files or directories containing bench_*.json")
    parser.add_argument("--validate", nargs="+", metavar="FILE", help="Validate JSON schema and 22 gates only")
    parser.add_argument("--group", action="append", default=[], metavar="LABEL=SPEC",
                        help="Named group of runs (file, directory, or glob)")
    parser.add_argument("--markdown-out", metavar="PATH", help="Optional output path for Markdown summary")
    parser.add_argument("--allow-single-core", action="store_true",
                        help="Accept reports with distinct_cores_verified=false (non-multicore smoke tests only)")
    args = parser.parse_args()

    if args.validate:
        all_errs: List[str] = []
        paths: List[str] = []
        for spec in args.validate:
            expanded = expand_spec(spec)
            if not expanded:
                all_errs.append(f"No files matched: {spec}")
            paths.extend(expanded)
        for p in paths:
            try:
                data = load_json(p)
            except Exception as exc:
                all_errs.append(f"{p}: JSON load error: {exc}")
                continue
            all_errs.extend(validate_report(data, p, allow_single_core=args.allow_single_core))
        if all_errs:
            for e in all_errs:
                print(f"[FAIL] {e}", file=sys.stderr)
            return 1
        print(f"[PASS] Validated {len(paths)} benchmark report(s) (schema v1.3, 22 gates, integrity_2t).")
        return 0

    groups: List[Tuple[str, List[Dict[str, Any]]]] = []
    if args.group:
        for gspec in args.group:
            if "=" not in gspec:
                print(f"Invalid --group '{gspec}', expected LABEL=SPEC", file=sys.stderr)
                return 1
            label, spec = gspec.split("=", 1)
            paths = expand_spec(spec)
            if not paths:
                print(f"No files matched for group '{label}': {spec}", file=sys.stderr)
                return 1
            runs = []
            for p in paths:
                data = load_json(p)
                errs = validate_report(data, p, allow_single_core=args.allow_single_core)
                if errs:
                    for e in errs:
                        print(f"[FAIL] {e}", file=sys.stderr)
                    return 1
                runs.append(data)
            groups.append((label, runs))
    elif args.inputs:
        all_paths: List[str] = []
        for spec in args.inputs:
            expanded = expand_spec(spec)
            if not expanded:
                print(f"No files matched: {spec}", file=sys.stderr)
                return 1
            all_paths.extend(expanded)
        by_arch: Dict[str, List[Dict[str, Any]]] = {}
        for p in all_paths:
            data = load_json(p)
            errs = validate_report(data, p)
            if errs:
                for e in errs:
                    print(f"[FAIL] {e}", file=sys.stderr)
                return 1
            bi = data.get("build_info", {})
            cpu = data.get("cpu_info", {})
            lbl = f"{bi.get('arch_macro', 'unk')}_{bi.get('profile', 'unk')}_{cpu.get('model_name', 'unk')}"
            by_arch.setdefault(lbl, []).append(data)
        groups = list(by_arch.items())
    else:
        parser.print_help()
        return 1

    md = render_markdown(groups)
    print(md)
    if args.markdown_out:
        with open(args.markdown_out, "w", encoding="utf-8") as f:
            f.write(md)
    return 0


if __name__ == "__main__":
    sys.exit(main())
