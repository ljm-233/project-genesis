# SPDX-FileCopyrightText: 2026 ljm-233
# SPDX-License-Identifier: AGPL-3.0-only

from importlib.util import find_spec
import json
import os
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
import unittest


ROOT = Path(__file__).resolve().parents[1]
ARCHIVE = ROOT / "results" / "first_model"
ARCHIVED_METRICS = ARCHIVE / "metrics.json"
GROUP = "mean_position_error_grid_units"


class ModelRegressionTests(unittest.TestCase):
    def setUp(self):
        self.temp = TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.path = Path(self.temp.name)
        self.baseline = self.path / "baseline.json"
        self.candidate = self.path / "candidate.json"
        self.output = self.path / "regression.json"

    @staticmethod
    def metrics(scores, seed=42, episodes=100):
        return {"seed": seed, "test_episodes": episodes, GROUP: {"mlp": scores}}

    @staticmethod
    def save(path, value):
        path.write_text(json.dumps(value), encoding="utf-8")

    def run_gate(self, baseline=None, candidate=None, output=None):
        return subprocess.run(
            [sys.executable, str(ROOT / "scripts/model_regression.py"),
             "--baseline", str(baseline or self.baseline),
             "--candidate", str(candidate or self.candidate),
             "--output", str(output or self.output)],
            cwd=ROOT, text=True, capture_output=True, check=False,
        )

    def read_evidence(self):
        return json.loads(self.output.read_text(encoding="utf-8"))

    def assert_invalid(self, error):
        run = self.run_gate()
        self.assertEqual(run.returncode, 2, run.stderr)
        evidence = self.read_evidence()
        self.assertEqual(evidence["status"], "invalid")
        self.assertEqual(evidence["error"], error)
        self.assertEqual(evidence["horizons"], [])

    def test_actual_matching_horizons_in_numeric_order_and_inclusive_limit(self):
        self.save(self.baseline, self.metrics({"11": 4, "2": 0.1, "1": 1}))
        self.save(self.candidate, self.metrics({"1": 0.9, "11": 4.2, "2": 0.105}))
        run = self.run_gate()
        self.assertEqual(run.returncode, 0, run.stderr)
        evidence = self.read_evidence()
        self.assertEqual(evidence["metric"], f"{GROUP}.mlp")
        self.assertEqual(evidence["schema_version"], 1)
        self.assertEqual(evidence["status"], "passed")
        self.assertEqual(evidence["limit_relative_increase"], 0.05)
        self.assertEqual(evidence["seed"], 42)
        self.assertEqual(evidence["test_episodes"], 100)
        self.assertEqual([row["horizon"] for row in evidence["horizons"]], [1, 2, 11])
        self.assertEqual([row["relative_change"] for row in evidence["horizons"]],
                         [-0.1, 0.05, 0.05])

    def test_any_regressed_horizon_fails_and_preserves_aggregate_evidence(self):
        self.save(self.baseline, self.metrics({"5": 0.1, "30": 10}))
        candidate = self.metrics({"5": 0.1050000000000001, "30": 0})
        candidate["per_sample"] = ["not-for-the-report"]
        self.save(self.candidate, candidate)
        self.output.write_text("stale evidence", encoding="utf-8")
        run = self.run_gate()
        self.assertEqual(run.returncode, 1, run.stderr)
        evidence = self.read_evidence()
        self.assertEqual(evidence["status"], "regressed")
        self.assertEqual([row["passed"] for row in evidence["horizons"]], [False, True])
        self.assertNotIn("not-for-the-report", self.output.read_text(encoding="utf-8"))
        self.assertEqual(list(self.path.glob(".regression-*.tmp")), [])

    def test_zero_baseline_and_finite_json_on_ratio_overflow(self):
        self.save(self.baseline, self.metrics({"1": 0, "5": 0, "30": 5e-324}))
        self.save(self.candidate, self.metrics({"1": 0, "5": 0.1, "30": 1e300}))
        run = self.run_gate()
        self.assertEqual(run.returncode, 1, run.stderr)
        rows = self.read_evidence()["horizons"]
        self.assertEqual([row["passed"] for row in rows], [True, False, False])
        self.assertEqual([row["relative_change"] for row in rows], [None, None, None])

    def test_missing_input_or_mismatched_metadata_replaces_stale_evidence(self):
        good = self.metrics({"1": 0.1, "5": 1})
        self.save(self.baseline, good)
        self.assert_invalid("candidate_unreadable")
        for value, error in [
            (self.metrics({"1": 0.1}), "horizons_mismatch"),
            (self.metrics({"1": 0.1, "2": 1}), "horizons_mismatch"),
            (self.metrics({"1": 0.1, "5": 1}, seed=43), "evaluation_mismatch"),
            (self.metrics({"1": 0.1, "5": 1}, episodes=99), "evaluation_mismatch"),
            (self.metrics({"1": 0.1, "5": 1}, seed=True), "candidate_invalid_metrics"),
            (self.metrics({"1": 0.1, "5": 1}, episodes=0), "candidate_invalid_metrics"),
            ({GROUP: good[GROUP]}, "candidate_invalid_metrics"),
            ({"seed": 42, "test_episodes": 100}, "candidate_invalid_metrics"),
            (self.metrics(None), "candidate_invalid_metrics"),
            (self.metrics([]), "candidate_invalid_metrics"),
            (self.metrics({}), "candidate_invalid_metrics"),
        ]:
            with self.subTest(value=value):
                self.save(self.candidate, value)
                self.assert_invalid(error)

    def test_malformed_nonfinite_negative_and_duplicate_data_fail_closed(self):
        self.save(self.baseline, self.metrics({"1": 0.1}))
        envelope = '{"seed":42,"test_episodes":100,"' + GROUP + '":{"mlp":{%s}}}'
        for horizon in ("0", "-1", "01", "1.0", "١", "+1"):
            with self.subTest(horizon=horizon):
                self.save(self.candidate, self.metrics({horizon: 0.1}))
                self.assert_invalid("candidate_invalid_metrics")
        for fields in ('"1":NaN', '"1":Infinity', '"1":-Infinity', '"1":1e999',
                       '"1":1e-999', '"1":true', '"1":null', '"1":"0.1"', '"1":-0.1',
                       '"1":0.2,"1":0.1', '"1":{"oops":0.1}', ''):
            with self.subTest(fields=fields):
                self.candidate.write_text(envelope % fields, encoding="utf-8")
                self.assert_invalid("candidate_invalid_metrics")
        self.candidate.write_bytes(b"\xff broken data")
        self.assert_invalid("candidate_invalid_metrics")

    def test_direct_hardlink_and_symlink_output_cannot_destroy_input(self):
        self.save(self.baseline, self.metrics({"1": 0.1}))
        self.save(self.candidate, self.metrics({"1": 0.2}))
        original = self.baseline.read_bytes()
        self.assertEqual(self.run_gate(output=self.baseline).returncode, 2)
        self.assertEqual(self.run_gate(output=self.candidate).returncode, 2)
        os.link(self.baseline, self.output)
        self.assertEqual(self.run_gate().returncode, 2)
        self.assertEqual(self.output.read_bytes(), original)
        self.output.unlink()
        try:
            self.output.symlink_to(self.baseline)
        except (OSError, NotImplementedError):
            pass  # Windows developer mode/privilege may not allow a symlink.
        else:
            self.assertEqual(self.run_gate().returncode, 2)
            self.assertTrue(self.output.is_symlink())
        self.assertEqual(self.baseline.read_bytes(), original)

    @unittest.skipUnless(find_spec("numpy"), "NumPy required for archived weight replay")
    def test_archived_69_epoch_weights_pass_with_a_fresh_replay(self):
        archived = json.loads(ARCHIVED_METRICS.read_text(encoding="utf-8"))
        self.assertEqual(archived["training"]["iterations"], 69)
        run = subprocess.run(
            [sys.executable, str(ROOT / "first_model.py"), "--lang", "en",
             "--weights", str(ARCHIVE / "weights.npz"), "--seed", str(archived["seed"]),
             "--output", str(self.path / "replay")],
            cwd=ROOT, capture_output=True, text=True, check=False,
        )
        self.assertEqual(run.returncode, 0, run.stderr)
        gate = self.run_gate(baseline=ARCHIVED_METRICS,
                             candidate=self.path / "replay" / "evaluation.json")
        self.assertEqual(gate.returncode, 0, gate.stderr)
        self.assertEqual([row["relative_change"] for row in self.read_evidence()["horizons"]],
                         [0.0, 0.0, 0.0, 0.0])

    def test_transcribed_60_epoch_run_fails_at_checked_longer_horizons(self):
        archived = json.loads(ARCHIVED_METRICS.read_text(encoding="utf-8"))
        earlier = json.loads((ARCHIVE / "previous_runs.json").read_text(encoding="utf-8"))
        # The 60-epoch weights were not saved. Reformat recorded aggregates only.
        self.assertEqual((earlier["seed"], earlier["test_episodes"], earlier["axis_samples"]),
                         (archived["seed"], archived["test_episodes"],
                          archived["training"]["axis_samples"]))
        self.assertEqual(earlier["motion_table_mean_position_error_grid_units"],
                         archived[GROUP]["motion_table"])
        scores = earlier["runs"][0]
        self.assertEqual(scores["iterations"], 60)
        self.save(self.candidate, self.metrics(scores["mlp_mean_position_error_grid_units"],
                                               earlier["seed"], earlier["test_episodes"]))
        run = self.run_gate(baseline=ARCHIVED_METRICS)
        self.assertEqual(run.returncode, 1, run.stderr)
        failed = [row["horizon"] for row in self.read_evidence()["horizons"] if not row["passed"]]
        self.assertEqual(failed, [15, 30])


if __name__ == "__main__":
    unittest.main()
