# SPDX-FileCopyrightText: 2026 ljm-233
# SPDX-License-Identifier: AGPL-3.0-only
"""Run the public CPU visual contracts from the repository root."""

import os
import time
import unittest
from pathlib import Path

SUITES = (
    ("Shared visual", "test_shared_visual*.py", 10),
    ("Visual CLI", "test_ball_visual_train.py", 4),
    ("Curriculum", "test_curriculum*.py", 17),
)


def run_contracts(directory="tests", suites=SUITES, summary=None):
    rows = ["### Visual CPU contracts", "",
            "| Suite | Run | Minimum | Failed | Errors | Skipped | Seconds | Result |",
            "|---|---:|---:|---:|---:|---:|---:|---|"]
    passed = True
    for name, pattern, minimum in suites:
        print(f"Running {name} ({pattern})", flush=True)
        start = time.monotonic()
        suite = unittest.TestLoader().discover(directory, pattern=pattern)
        result = unittest.TextTestRunner(verbosity=2).run(suite)
        ok = result.wasSuccessful() and result.testsRun >= minimum and not result.skipped
        passed &= ok
        rows.append(
            f"| {name} | {result.testsRun} | {minimum} | {len(result.failures)} | "
            f"{len(result.errors)} | {len(result.skipped)} | {time.monotonic() - start:.1f} | "
            f"{'PASS' if ok else 'FAIL'} |"
        )
    report = "\n".join(rows) + "\n"
    print(report)
    if summary:
        with Path(summary).open("a", encoding="utf-8") as output:
            output.write(report)
    return passed


if __name__ == "__main__":
    import torch

    print(f"PyTorch {torch.__version__}", flush=True)
    if torch.version.cuda is not None or getattr(torch.version, "hip", None) is not None:
        raise SystemExit("This job expects a CPU-only PyTorch wheel.")
    raise SystemExit(0 if run_contracts(summary=os.getenv("GITHUB_STEP_SUMMARY")) else 1)
