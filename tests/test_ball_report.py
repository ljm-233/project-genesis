# SPDX-FileCopyrightText: 2026 ljm-233
# SPDX-License-Identifier: AGPL-3.0-only

from pathlib import Path
import json
import subprocess
import sys
from tempfile import TemporaryDirectory
import unittest
from xml.etree import ElementTree

from experiments.ball import benchmark
from experiments.ball_report import _bin, draw, evaluate


class BallReportTests(unittest.TestCase):
    def test_default_protocol_matches_canonical_evaluator_and_observed_distribution(self):
        result = evaluate()
        canonical, _ = benchmark(test_count=1000)
        for key, original in (("inertia", "inertia"), ("no_action", "no_action"), ("action", "learned")):
            metrics = result["methods"][key]
            self.assertEqual(round(metrics["mean"], 4),
                             canonical["mean_position_error_grid_units"][original]["30"])
            self.assertEqual(sum(metrics["bins"]), 1000)
            self.assertEqual(metrics["endpoint_exact"], metrics["bins"][0])
        self.assertEqual(result["collision_count"], 890)
        action = result["methods"]["action"]
        self.assertEqual(action["bins"], [486, 30, 207, 235, 42])
        self.assertEqual(action["path_exact"], 481)
        self.assertAlmostEqual(action["p95"], 19.4165, places=4)
        self.assertEqual(result["methods"]["inertia"]["out_of_bounds"], 906)

    def test_examples_have_explicit_distinct_selection_and_labels(self):
        result = evaluate()
        first, worst = result["examples"].values()
        self.assertEqual((first["index"], first["error"], first["first_mismatch"]), (2, 0, None))
        self.assertEqual((worst["index"], worst["error"], worst["first_mismatch"]), (113, 37, 18))
        for lang, title, example in (("zh", "终点误差分布", "第 18 步首次偏离"),
                                    ("en", "endpoint error", "First mismatch at step 18")):
            svg = draw(result, lang)
            root = ElementTree.fromstring(svg)
            self.assertIn(title, svg)
            self.assertIn(example, svg)
            self.assertEqual(len(root.findall("{http://www.w3.org/2000/svg}polyline")), 4)
        self.assertEqual([_bin(x) for x in (0, .5, 1, 1.01, 5, 5.01, 20, 20.01)], [0, 1, 1, 2, 2, 3, 3, 4])

    def test_cli_produces_a_new_output_without_overwriting(self):
        with TemporaryDirectory() as tmp:
            dst = Path(tmp) / "report"
            cmd = [sys.executable, "-B", "-m", "experiments.ball_report",
                   "--lang", "en", "--test-count", "10", "--output", str(dst)]
            self.assertEqual(subprocess.run(cmd, capture_output=True).returncode, 0)
            data = dst / "distribution.json"
            self.assertEqual(json.loads(data.read_text())["test_count"], 10)
            original = data.read_bytes()
            self.assertEqual(subprocess.run(cmd, capture_output=True).returncode, 2)
            self.assertEqual(data.read_bytes(), original)


if __name__ == "__main__":
    unittest.main()
