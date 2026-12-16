# SPDX-FileCopyrightText: 2026 ljm-233
# SPDX-License-Identifier: AGPL-3.0-only

import json
from pathlib import Path
from random import Random
import unittest
from xml.etree import ElementTree

from experiments.ball import SIZE, MotionTable, axis_step, benchmark, chart, episode, rollout


class BallTests(unittest.TestCase):
    def test_overshoot_is_reflected_on_both_walls(self):
        self.assertEqual(axis_step(1, -2, -1), (2, 3, True))
        self.assertEqual(axis_step(62, 2, 1), (61, -3, True))

    def test_simulator_bounds_and_alignment(self):
        sample = episode(Random(9), 1000)
        self.assertEqual(len(sample.points), len(sample.actions) + 1)
        self.assertEqual(len(sample.actions), len(sample.hits))
        self.assertTrue(all(0 <= p < SIZE for point in sample.points for p in point))

    def test_uses_action_at_current_time(self):
        model = MotionTable()
        for direction in (-1, 1):
            model.fit([(4, 4), (4, 4), (4+direction, 4)], [(0, 0), (direction, 0)])
        self.assertEqual(model.predict((4, 4), (4, 4), (-1, 0)), (3, 4))
        self.assertEqual(model.predict((4, 4), (4, 4), (1, 0)), (5, 4))

    def test_unseen_state_uses_inertia_without_changing_table(self):
        model = MotionTable()
        self.assertEqual(model.predict((2, 4), (3, 2), (1, 0)), (4, 0))
        self.assertFalse(model.counts)

    def test_feedback_uses_predictions(self):
        def double_delta(prev, cur, action):
            return (cur[0] + 2 * (cur[0] - prev[0]), cur[1])
        path = rollout(double_delta, (0, 0), (1, 0), [(0, 0)] * 3)
        self.assertEqual(path, [(1, 0), (3, 0), (7, 0), (15, 0)])

    def test_archive_is_reproducible(self):
        results = Path(__file__).resolve().parents[1] / "results"
        metrics, example = benchmark()
        self.assertEqual(metrics, json.loads((results / "baseline.json").read_text()))
        self.assertEqual(chart(example), (results / "trajectory.svg").read_text(encoding="utf-8"))
        ElementTree.fromstring(chart(example))


if __name__ == "__main__":
    unittest.main()
