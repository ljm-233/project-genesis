import json
from fractions import Fraction as F
import subprocess
import sys
import unittest
from unittest.mock import patch

from experiments import exact_zero_g, generate_exact_rebound as replay


class ReboundEntryTest(unittest.TestCase):
    def setUp(self):
        self.state = exact_zero_g.State(F(3, 2), F(125, 2), F(-7, 2), F(1, 2))

    def test_actual_cli_routes_to_repaired_path(self):
        cmd = [sys.executable, "-B", "-m", "experiments.generate_exact_rebound",
               "--state", "1.5", "62.5", "-3.5", "0.5", "--durations", "1"]
        process = subprocess.run(cmd, check=True, text=True, capture_output=True)
        record = json.loads(process.stdout)
        self.assertEqual(record["solver"], "experiments.exact_zero_g")
        self.assertEqual(record["role"], "simulator_truth")
        self.assertEqual(record["steps"][0]["state"],
                         {"position_m": ["4", "63"], "velocity_m_s": ["7/2", "-1/2"]})
        self.assertEqual([(e["time_s"], e["walls"]) for e in record["steps"][0]["impacts"]],
                         [("1/7", ["left"]), ("1", ["top"])])
        self.assertEqual(len(record["solver_sha256"]), 64)

    def test_split_preserves_absolute_events(self):
        a = replay.build_trace(self.state, (1,))
        b = replay.build_trace(self.state, (F(1, 7), F(6, 7)))
        self.assertEqual(a["steps"][-1]["state"], b["steps"][-1]["state"])
        self.assertEqual(a["steps"][0]["impacts"],
                         [event for step in b["steps"] for event in step["impacts"]])

    def test_actual_solver_called_per_step_without_fallback(self):
        with patch.object(exact_zero_g, "advance", wraps=exact_zero_g.advance) as advance:
            replay.build_trace(self.state, (F(1, 2), F(1, 2)))
            self.assertEqual(advance.call_count, 2)
        with patch.object(exact_zero_g, "advance", side_effect=ValueError("outside exact domain")):
            with self.assertRaisesRegex(ValueError, "outside exact domain"):
                replay.build_trace(self.state, (1,))

    def test_invalid_steps_reject_before_solver(self):
        with patch.object(exact_zero_g, "advance") as advance:
            for dt in ((), (1, 0), (True,), (0.5,), (2,), (1,) * 33):
                with self.subTest(durations=dt), self.assertRaises(ValueError):
                    replay.build_trace(self.state, dt)
            advance.assert_not_called()

    def test_cli_requires_complete_state_and_rejects_unsupported_rules(self):
        prefix = [sys.executable, "-B", "-m", "experiments.generate_exact_rebound"]
        valid = ["--state", "32", "32", "1", "0", "--durations", "1"]
        for args in ([], valid + ["--radius", "2"], valid + ["--gravity", "9.81"],
                     valid + ["--durations", "4"], ["--state", "32", "32", "8", "0", "--durations", "1"]):
            with self.subTest(args=args):
                result = subprocess.run(prefix + args, text=True, capture_output=True)
                self.assertEqual(result.returncode, 2)
                self.assertEqual(result.stdout, "")


if __name__ == "__main__":
    unittest.main()
