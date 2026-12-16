# SPDX-FileCopyrightText: 2026 ljm-233
# SPDX-License-Identifier: AGPL-3.0-only

import csv
import json
from pathlib import Path
import unittest
from importlib.util import find_spec

ARCHIVE = Path(__file__).resolve().parents[1] / "results" / "first_model"


class LessonTests(unittest.TestCase):
    def test_rerun_matches_reported_errors(self):
        report = json.loads((ARCHIVE / "metrics.json").read_text())
        earlier = json.loads((ARCHIVE / "previous_runs.json").read_text())
        scores = report["mean_position_error_grid_units"]
        self.assertEqual(report["seed"], earlier["seed"])
        self.assertEqual(scores["mlp"], earlier["runs"][-1]["mlp_mean_position_error_grid_units"])
        self.assertEqual(scores["motion_table"], earlier["motion_table_mean_position_error_grid_units"])
        with (ARCHIVE / "loss.csv").open() as source:
            epochs = [int(row["epoch"]) for row in csv.DictReader(source)]
        self.assertEqual(epochs, list(range(1, report["training"]["iterations"] + 1)))

    @unittest.skipUnless(find_spec("numpy"), "NumPy required for weight replay")
    def test_weight_replay(self):
        from first_model import evaluate, load_predictor

        report = json.loads((ARCHIVE / "metrics.json").read_text())
        actual = evaluate(load_predictor(ARCHIVE / "weights.npz"), report["seed"])
        self.assertEqual(actual["test_episodes"], report["test_episodes"])
        self.assertEqual(actual["mean_position_error_grid_units"],
                         report["mean_position_error_grid_units"])


if __name__ == "__main__":
    unittest.main()
