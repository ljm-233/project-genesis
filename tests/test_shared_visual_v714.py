# SPDX-FileCopyrightText: 2026 ljm-233
# SPDX-License-Identifier: AGPL-3.0-only
"""No archived models or private scenes required."""
from contextlib import redirect_stdout
from io import BytesIO, StringIO
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

try:
    import torch
except ModuleNotFoundError as exc:
    if exc.name != "torch":
        raise
    raise unittest.SkipTest("optional PyTorch not installed") from exc

from experiments import motion_v714_run as cli
from experiments.motion_v714_run import study as s, v7
from experiments import motion_v713 as prior


class NoiseTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        v7.engine.configure("cpu")
        cls.base = s.base(limit=8)
        cls.model = v7.engine.fresh(1).eval().requires_grad_(False)
        cls.probe = (torch.zeros(1, 12, 32, 32), torch.zeros(16, 12, 5, 5))

    def test_base_and_noise_generation(self):
        b = self.base
        self.assertEqual(b["clean"].shape[1:], (6, 1, 64, 64))
        self.assertEqual(len(b["targets"]), 8)
        self.assertTrue(torch.equal(b["noise_unit"][::2], b["noise_unit"][1::2]))
        self.assertTrue(torch.equal(b["noisy_last"], prior.fixture(2, True, limit=8)["groups"]["M6"][:, 5]))
        positive = b["noise_unit"]*s.RULES["query_noise"]
        zero_mean = (b["noise_unit"]-.5)*s.RULES["query_noise"]
        self.assertGreater(float(positive.double().mean()), 0.)
        self.assertLess(abs(float(zero_mean.double().mean())), .01)
        self.assertEqual(len(s.exp1_specs()), 6)
        specs = s.exp2_specs()
        self.assertEqual(len(specs), 10)
        self.assertEqual(sum(1 for _, _, level in specs if level == 0.), 2)

    def test_history_positions(self):
        b = self.base
        noise = b["noise_unit"]*s.RULES["query_noise"]
        h = s.noisy_history(b["clean"], noise, (1, 3, 5, 6))
        for j in range(6):
            if j+1 in (1, 3, 5, 6):
                self.assertFalse(torch.equal(h[:, j], b["clean"][:, j]))
            else:
                self.assertTrue(torch.equal(h[:, j], b["clean"][:, j]))
        one = s.noisy_history(b["clean"], noise, (6,))
        self.assertTrue(torch.equal(one[:, 5], b["noisy_last"]))
        self.assertTrue(torch.equal(one[:, :5], b["clean"][:, :5]))
        all6 = s.noisy_history(b["clean"], noise, (1, 2, 3, 4, 5, 6))
        for j in range(6):
            self.assertFalse(torch.equal(all6[:, j], b["clean"][:, j]))

    def test_rollout_and_reproduction(self):
        b = self.base
        forecasts, states = s.rollout_horizon(self.model, b["clean"], 8)
        native = self.model(b["clean"], 8)
        for h in range(8):
            self.assertTrue(torch.equal(forecasts[h], native[:, h]))
        self.assertEqual(len(states), 8)
        repro = s.check_reproduction(self.model, b, forecasts)
        self.assertTrue(all(repro.values()))
        noisy = s.noisy_history(b["clean"], b["noise_unit"]*s.RULES["query_noise"], (6,))
        nf, _ = s.rollout_horizon(self.model, noisy, 8)
        ref = prior.rollout_sequence(self.model, noisy, 2)
        self.assertTrue(torch.equal(nf[2], ref[0]))
        self.assertTrue(torch.equal(nf[3], ref[1]))

    def test_metrics_exact_targets(self):
        b = self.base
        n = b["n"]
        xys = b["targets"]
        zeros = [torch.zeros(n) for _ in range(8)]
        steps = s.summarize_steps(b, xys, zeros, zeros)
        self.assertEqual(set(steps), {str(h) for h in range(1, 9)})
        for h in range(1, 9):
            row = steps[str(h)]
            self.assertEqual(row["coverage"], 1.)
            self.assertEqual(row["hit_rate"], 1.)
            self.assertEqual(row["double_rate"], 1.)
            self.assertEqual(row["mae_m"], 0.)
            self.assertEqual(row["p95_m"], 0.)
            self.assertEqual(row["valid_only_mae_m"], 0.)
            self.assertEqual(row["valid_only_p95_m"], 0.)
            self.assertEqual(row["valid_adjacent_endpoints"], n)
            self.assertEqual(row["direction_denominator"], n)
            self.assertEqual(row["stride_denominator"], n)
            self.assertEqual(row["direction"], 1.)
            self.assertEqual(row["stride"], 1.)
            self.assertEqual(row["feature_rmse"], 0.)
            self.assertEqual(row["state_deviation"], 0.)
            self.assertEqual(set(row["by_speed"]), {"slow", "fast"})
            self.assertEqual(row["by_speed"]["slow"]["hit_rate"], 1.)
            self.assertEqual(row["by_speed"]["fast"]["hit_rate"], 1.)

    def test_coverage_and_adjacent_denominators(self):
        b = self.base
        n = b["n"]
        xys = [t.clone() for t in b["targets"]]
        xys[0][0] = float("nan")
        zeros = [torch.zeros(n) for _ in range(8)]
        steps = s.summarize_steps(b, xys, zeros, zeros)
        first = steps["1"]
        self.assertLess(first["coverage"], 1.)
        self.assertIsNone(first["mae_m"])
        self.assertIsNone(first["p95_m"])
        self.assertEqual(first["valid_only_mae_m"], 0.)
        self.assertEqual(first["valid_only_p95_m"], 0.)
        self.assertEqual(first["valid_adjacent_endpoints"], n-1)
        self.assertEqual(first["direction_denominator"], n-1)
        self.assertEqual(first["stride_denominator"], n-1)
        second = steps["2"]
        self.assertEqual(second["coverage"], 1.)
        self.assertEqual(second["mae_m"], 0.)
        self.assertEqual(second["valid_adjacent_endpoints"], n-1)
        self.assertEqual(second["direction_denominator"], n-1)
        self.assertEqual(second["stride_denominator"], n-1)

    def test_noise_stats_after_clipping(self):
        b = self.base
        self.assertEqual(s.perturbation_stats(b["clean"], b["clean"], ()),
                         dict(mean=0., rms=0., pixels=0))
        pos = s.noisy_history(b["clean"], b["noise_unit"]*s.RULES["query_noise"], (6,))
        st = s.perturbation_stats(b["clean"], pos, (6,))
        diff = (pos[:, 5]-b["clean"][:, 5]).double()
        self.assertEqual(st["pixels"], b["n"]*4096)
        self.assertAlmostEqual(st["mean"], float(diff.mean()))
        self.assertAlmostEqual(st["rms"], float(diff.square().mean().sqrt()))
        zm = s.noisy_history(b["clean"], (b["noise_unit"]-.5)*s.RULES["query_noise"], (6,))
        sz = s.perturbation_stats(b["clean"], zm, (6,))
        diffz = (zm[:, 5]-b["clean"][:, 5]).double()
        self.assertAlmostEqual(sz["mean"], float(diffz.mean()))
        self.assertAlmostEqual(sz["rms"], float(diffz.square().mean().sqrt()))
        self.assertGreater(sz["rms"], 0.)

    def test_interventions_match_clean_and_noisy(self):
        b = self.base
        clean_f, clean_states = s.rollout_full(self.model, b["clean"])
        real = s.encode_learned(self.model, b)
        clean = s.evaluate_forecasts(self.model, self.probe, b, clean_f, clean_states,
                                     clean_states, real)
        noisy_hist = s.noisy_history(b["clean"], b["noise_unit"]*s.RULES["query_noise"], (6,))
        noisy = s.evaluate_history(self.model, self.probe, b, noisy_hist, clean_states, real)
        out = s.evaluate_interventions(self.model, self.probe, b, clean_states, real)
        self.assertEqual(set(out), set(s.EXP3_GROUPS))
        self.assertEqual(out["z_clear_h_clear"], clean)
        self.assertEqual(out["z_noisy_h_noisy"], noisy)


class RunnerTests(unittest.TestCase):
    def test_self_test_and_refuse_existing_output(self):
        with patch.object(cli, "archive", side_effect=AssertionError):
            self.assertTrue(cli.self_test()["intervention_match"])
        with TemporaryDirectory() as directory:
            p = Path(directory)
            with self.assertRaises(ValueError):
                cli.run(p, p, p)

    def test_report_with_synthetic_weights(self):
        def dump(obj):
            buf = BytesIO()
            torch.save(obj, buf)
            return buf.getvalue()
        probe = (torch.zeros(1, 12, 32, 32), torch.zeros(16, 12, 5, 5))
        archive = {i: dict(weights=dump(v7.engine.fresh(i).state_dict()), probe=dump(probe))
                   for i in range(1, 6)}
        small = s.base(limit=8)
        with TemporaryDirectory() as tmp, patch.object(cli, "archive", return_value=archive), \
                patch.object(cli, "self_test", return_value={}), \
                patch.object(s, "base", side_effect=lambda limit=None: small), \
                patch.object(cli.subprocess, "check_output", return_value=b""), \
                patch.object(v7, "protocol", return_value={"commit": "mock"}), redirect_stdout(StringIO()):
            out = Path(tmp)/"report"
            cli.run(Path(tmp)/"archive", Path(tmp)/"pins", out)
            for name in ("protocol", "summary"):
                pin = out/(name+".sha256")
                self.assertEqual(pin.read_text().strip(), v7.v1.digest(out/(name+".json")))
                self.assertFalse(pin.stat().st_mode & 0o222)
            data = json.loads((out/"summary.json").read_text())
            self.assertEqual(len(data["runs"]), 5)
            self.assertEqual(set(data["runs"][0]["exp3"]), set(s.EXP3_GROUPS))
            self.assertEqual(set(data["runs"][0]["exp1"]),
                             {"clean", "frame1", "frame3", "frame5", "frame6", "all6"})
            self.assertEqual(len(data["runs"][0]["exp2"]), 10)
            self.assertEqual(len(data["noise_stats"]["exp1"]), 6)
            self.assertEqual(len(data["noise_stats"]["exp2"]), 10)
