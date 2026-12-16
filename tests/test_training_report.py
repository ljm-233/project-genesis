# SPDX-FileCopyrightText: 2026 ljm-233
# SPDX-License-Identifier: AGPL-3.0-only
"""Exercise training report generation through its command-line entry point."""

import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest


ROOT = Path(__file__).resolve().parents[1]
SCRIPT = ROOT / "scripts" / "training_report.py"
METRIC = "mean_position_error_grid_units"
HORIZONS = ("1", "5", "15", "30")
PAYLOAD = "<img src=x>\n| injected column | [Click me](https://example.invalid/) |"


class TrainingReportTests(unittest.TestCase):
    def setUp(self):
        workspace = tempfile.TemporaryDirectory()
        self.addCleanup(workspace.cleanup)
        self.root = Path(workspace.name)
        self.output = self.root / "bilingual reports"
        # Exact archived first-model metrics at Genesis a61cf1c; not a claim
        # that a new run has the same fit time, epochs, or errors.
        self.metrics = {
            "seed": 42, "test_episodes": 100,
            METRIC: {
                "mlp": dict(zip(HORIZONS, (0.1161, 0.7994, 2.3482, 4.076))),
                "motion_table": dict(zip(HORIZONS, (0.01, 0.4043, 1.9072, 3.5956))),
            },
            "training": {"fit_seconds": 5.66, "iterations": 69, "max_iter": 150, "axis_samples": 32256},
        }
        self.candidate = self.write_json("metrics.json", self.metrics)

    def write_json(self, file, data):
        path = self.root / file
        path.write_text(json.dumps(data), encoding="utf-8")
        return path

    def run_report(self, *options, output=None):
        return subprocess.run(
            [sys.executable, SCRIPT, "--candidate", self.candidate, *options,
             "--output", output or self.output],
            cwd=self.root, capture_output=True, text=True, encoding="utf-8", check=False, timeout=10)

    def read_reports(self, result, directory=None):
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(result.stderr, "")
        directory = directory or self.output
        reports = tuple((directory / f"report.{lang}.md").read_bytes() for lang in ("zh", "en"))
        for raw in reports:
            self.assertTrue(raw.endswith(b"\n"))
            self.assertNotIn(b"\r", raw)
            self.assertNotIn(PAYLOAD.encode(), raw)
        return tuple(raw.decode("utf-8") for raw in reports)

    def regression(self):
        return {
            "schema_version": 1, "status": "passed", "metric": METRIC + ".mlp",
            "seed": 42, "test_episodes": 100, "limit_relative_increase": 0.05, "error": None,
            "horizons": [
                {"horizon": int(horizon), "baseline_mean_error": value, "candidate_mean_error": value,
                 "relative_change": 0, "passed": True}
                for horizon, value in reversed(self.metrics[METRIC]["mlp"].items())
            ],
        }

    def resource(self, phase):
        return {
            "schema_version": 1, "phase": phase, "exit_code": 0,
            "wall_seconds": 8.3 if phase == "train" else 0.0,
            "process_usage_source": "wait4" if phase == "train" else None,
            "cpu_user_seconds": 0.0 if phase == "train" else None,
            "cpu_system_seconds": 0.001 if phase == "train" else None,
            "peak_rss_bytes": 4096 if phase == "train" else None,
            "system_memory": {
                "source": "linux_proc_meminfo",
                "before": {"available_ram_bytes": 6000, "free_swap_bytes": 0},
                "after": {"available_ram_bytes": 5800, "free_swap_bytes": None},
            },
            "gpu": {"status": "not_measured", "peak_memory_bytes": None},
        }

    def test_archived_metrics_and_deterministic_reports(self):
        zh, en = self.read_reports(self.run_report())
        self.assertIn("实际训练轮数: 69", zh)
        self.assertIn("Training epochs: 69", en)
        self.assertIn("Test trajectories: 100", en)
        self.assertIn("Model fit time (s): 5.66", en)
        self.assertIn("| 30 | 4.0760 | 3.5956 |", en)
        self.assertIn("| 1 | 0.1161 | 0.0100 |", zh)
        self.assertIn("| 5 | 0.7994 | 0.4043 |", zh)
        self.assertIn("| 15 | 2.3482 | 1.9072 |", zh)
        self.assertIn("**Not provided**", en)
        self.assertIn("| Peak GPU memory | Not provided | Not provided |", en)
        self.assertNotIn("Passed", en)
        second = self.root / "different directory"
        self.assertEqual((zh, en), self.read_reports(self.run_report(output=second), second))

    def test_regression_and_resources_are_reported_from_their_own_files(self):
        regression = self.regression()
        regression["horizons"][0]["error"] = PAYLOAD
        train = self.resource("train")
        train["command"] = PAYLOAD
        reload = self.resource("reload")
        reload["exit_code"] = 23
        self.metrics["ignored"] = PAYLOAD
        self.write_json("metrics.json", self.metrics)
        zh, en = self.read_reports(self.run_report(
            "--regression", self.write_json("regression.json", regression),
            "--train", self.write_json("train.json", train),
            "--reload", self.write_json("reload.json", reload)))
        self.assertIn("| 30 | 4.0760 | 4.0760 | +0.00% | Passed |", en)
        self.assertIn("| 30 | 4.0760 | 4.0760 | +0.00% | 通过 |", zh)
        self.assertIn("Allowed relative error increase: 5.00%", en)
        self.assertLess(en.index("| 1 | 0.1161 | 0.1161"), en.index("| 30 | 4.0760 | 4.0760"))
        self.assertIn("| Process exit code | 0 | 23 |", en)
        self.assertIn("| Wall time (s) | 8.30 | 0.00 |", en)
        self.assertIn("| User CPU time (s) | 0.00 | Not measured |", en)
        self.assertIn("| System CPU time (s) | 0.001 | Not measured |", en)
        self.assertIn("| Monitored process peak RSS (bytes) | 4096 | Not measured |", en)
        self.assertIn("| System free swap: start (bytes) | 0 | 0 |", en)
        self.assertIn("| System free swap: end (bytes) | Not measured | Not measured |", en)
        self.assertIn("| Peak GPU memory | Not measured | Not measured |", en)
        self.assertIn("do not compare hosts or imply GPU use", en)
        self.assertNotIn("https://example.invalid", en)
        self.assertNotIn("https://example.invalid", zh)

    def test_regression_at_zero_reference_is_not_displayed_as_zero_change(self):
        regression = self.regression()
        regression["status"] = "regressed"
        regression["horizons"][0].update(baseline_mean_error=0, relative_change=None, passed=False)
        result = self.run_report("--regression", self.write_json("regression.json", regression))
        zh, en = self.read_reports(result)
        self.assertIn("**Regressed**", en)
        self.assertIn("| 30 | 0.0000 | 4.0760 | Not computable | Regressed |", en)
        self.assertIn("| 30 | 0.0000 | 4.0760 | 不可计算 | 退步 |", zh)

    def test_malformed_regression_and_swapped_resource_receipts_do_not_suggest_success(self):
        regression = self.regression()
        regression["seed"] = 17
        result = self.run_report("--regression", self.write_json("regression.json", regression),
                                 "--train", self.write_json("train.json", self.resource("reload")))
        _, en = self.read_reports(result)
        self.assertIn("**No valid evidence**", en)
        self.assertIn("| Wall time (s) | No valid evidence | Not provided |", en)
        self.assertNotIn("Passed", en)

    def test_regression_invalid_receipt_is_supported_without_echoing_error_text(self):
        invalid = {"schema_version": 1, "status": "invalid", "horizons": [], "error": PAYLOAD}
        result = self.run_report("--regression", self.write_json("invalid.json", invalid))
        _, en = self.read_reports(result)
        self.assertIn("**No valid evidence**", en)
        self.assertNotIn("https://example.invalid", en)

    def test_candidate_reports_do_not_accept_malformed_or_nonfinite_metrics(self):
        for value in (None, True, -1, float("inf"), float("nan"), PAYLOAD):
            with self.subTest(value=value):
                self.metrics[METRIC]["mlp"]["5"] = value
                self.write_json("metrics.json", self.metrics)
                result = self.run_report()
                self.assertEqual(result.returncode, 2)
                self.assertEqual(result.stderr, "Invalid or unreadable candidate metrics.\n")
                self.assertFalse(self.output.exists())

    def test_duplicate_fields_in_optional_receipt_are_rejected(self):
        ambiguous = self.root / "ambiguous.json"
        ambiguous.write_text('{"schema_version":1,"status":"regressed","status":"passed"}',
                             encoding="utf-8")
        _, en = self.read_reports(self.run_report("--regression", ambiguous))
        self.assertIn("**No valid evidence**", en)

    def test_refuses_output_that_would_replace_candidate_input(self):
        self.candidate = self.write_json("report.en.md", self.metrics)
        data = self.candidate.read_bytes()
        result = self.run_report(output=self.root)
        self.assertEqual(result.returncode, 2)
        self.assertEqual(self.candidate.read_bytes(), data)
        self.assertFalse((self.root / "report.zh.md").exists())


if __name__ == "__main__":
    unittest.main()
