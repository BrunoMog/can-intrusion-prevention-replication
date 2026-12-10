#!/usr/bin/env python3
"""Run all 8 v2 Python unit/contract test suites and save a versioned JSON report.

Generates `v2/results/unit_tests_report.json` with exact exit codes, durations,
and full unittest outputs for independent audit reproducibility.

Usage:
    /home/bruno/venvs/cin0114_venv/bin/python v2/run_all_tests.py
"""

from __future__ import annotations

import datetime
import json
import os
import subprocess
import sys
import time
from typing import Any, Dict, List

V2_DIR = os.path.dirname(os.path.abspath(__file__))

TEST_SUITES: List[str] = [
    "test_level0_parity.py",
    "test_sim_v2.py",
    "test_step1c_caches.py",
    "test_step1d_level1.py",
    "test_step2a_stealthy.py",
    "test_step2b_level2.py",
    "test_step2c_level2_policy.py",
    "test_audit_contracts.py",
    "test_marco3_contracts.py",
]


def main() -> None:
    report: Dict[str, Any] = {
        "generated_at_utc": datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "python_executable": sys.executable,
        "all_passed": True,
        "suites": {},
    }

    for fname in TEST_SUITES:
        fpath = os.path.join(V2_DIR, fname)
        t0 = time.monotonic()
        p = subprocess.run([sys.executable, fpath], capture_output=True, text=True)
        dt = round(time.monotonic() - t0, 3)
        ok = p.returncode == 0
        if not ok:
            report["all_passed"] = False
        report["suites"][fname] = {
            "exit_code": p.returncode,
            "duration_s": dt,
            "passed": ok,
            "stdout_lines": [line for line in p.stdout.splitlines() if line.strip()],
            "stderr_lines": [line for line in p.stderr.splitlines() if line.strip()],
        }
        status = "PASS" if ok else "FAIL"
        print(f"[{status}] {fname:30s} ({dt:6.2f}s, exit={p.returncode})", flush=True)
        if not ok:
            print(p.stdout)
            print(p.stderr)

    out_path = os.path.join(V2_DIR, "results", "unit_tests_report.json")
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)
    print(f"\nSaved Python unit test report to: {out_path}")
    if not report["all_passed"]:
        sys.exit(1)


if __name__ == "__main__":
    main()
