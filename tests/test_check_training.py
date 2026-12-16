# SPDX-FileCopyrightText: 2026 ljm-233
# SPDX-License-Identifier: AGPL-3.0-only
"""Check that the CPU pipeline preserves failures and diagnostics."""

from contextlib import redirect_stdout, redirect_stderr
import io
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from scripts import check_training


class TrainingPipelineTests(unittest.TestCase):
    def pipeline_case(self, regression_exit=0, report_exit=0, mismatch=False):
        with tempfile.TemporaryDirectory() as temp, redirect_stdout(io.StringIO()), redirect_stderr(io.StringIO()):
            def script(name, *args):
                if name == "measure_training.py":
                    phase = args[args.index("--phase") + 1]
                    # The last --output belongs to the wrapped first_model command.
                    dest = Path(args[-1])
                    dest.mkdir()
                    metrics = {
                        "seed": 43 if phase == "reload" and mismatch else 42,
                        "test_episodes": 100,
                        "mean_position_error_grid_units": {
                            "mlp": {step: 1.0 for step in ("1", "5", "15", "30")},
                            "motion_table": {step: 0.5 for step in ("1", "5", "15", "30")},
                        },
                        "training": {"iterations": 69},
                    }
                    (dest / ("metrics.json" if phase == "train" else "evaluation.json")).write_text(
                        json.dumps(metrics), encoding="utf-8"
                    )
                    if phase == "reload":
                        self.assertEqual(args[args.index("--weights") + 1], Path(temp) / "train/weights.npz")
                    return 0
                return {"model_regression.py": regression_exit, "training_report.py": report_exit}[name]

            with patch.object(check_training, "run_script", side_effect=script) as run:
                status = check_training.main(["--output", temp])
                return status, [item.args[0] for item in run.call_args_list], (Path(temp) / "summary.md").is_file()

    def test_regression_fails_but_still_requests_bilingual_reports(self):
        self.assertEqual(self.pipeline_case(regression_exit=1),
                         (1, ["measure_training.py", "measure_training.py",
                              "model_regression.py", "training_report.py"], True))

    def test_report_failure_stays_red(self):
        self.assertEqual(self.pipeline_case(report_exit=2),
                         (2, ["measure_training.py", "measure_training.py",
                              "model_regression.py", "training_report.py"], True))

    def test_different_replay_cannot_be_reported_as_verified(self):
        self.assertEqual(self.pipeline_case(mismatch=True),
                         (1, ["measure_training.py", "measure_training.py"], False))

    def test_failed_training_does_not_replay_or_report_a_pass(self):
        with tempfile.TemporaryDirectory() as temp:
            with patch.object(check_training, "run_script", return_value=7) as run:
                self.assertEqual(check_training.main(["--output", temp]), 7)
                run.assert_called_once()
                self.assertFalse((Path(temp) / "summary.md").exists())

    def test_existing_outputs_cannot_be_mistaken_for_fresh_evidence(self):
        with tempfile.TemporaryDirectory() as temp, redirect_stderr(io.StringIO()):
            (Path(temp) / "report.zh.md").write_text("old", encoding="utf-8")
            with patch.object(check_training, "run_script") as run, self.assertRaises(SystemExit) as failure:
                check_training.main(["--output", temp])
            self.assertEqual(failure.exception.code, 2)
            run.assert_not_called()
