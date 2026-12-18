# SPDX-FileCopyrightText: 2026 ljm-233
# SPDX-License-Identifier: AGPL-3.0-only
"""Public geometry and reduced synthetic tests only. No official split."""
from contextlib import redirect_stderr, redirect_stdout
from copy import deepcopy
from io import StringIO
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

from experiments import motion_v4 as cli
from experiments.motion_v4 import base, data, engine, score, train, v1


class V4Contracts(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        engine.configure("cpu")

    def test_public_geometry_budget_and_preflight(self):
        with (patch.object(torch.optim, "AdamW", side_effect=AssertionError),
              patch.object(base, "draw_groups", side_effect=AssertionError),
              redirect_stdout(StringIO()) as output):
            cli.main(["preflight", "--device", "cpu"])
        report = json.loads(output.getvalue())
        self.assertEqual(report["checks"]["optimizer_updates"], 0)
        self.assertTrue(report["checks"]["third_to_both"])
        audit = report["audit"]
        self.assertEqual(audit["unique_histories"], 1600)
        self.assertEqual(audit["historical_input_frames"], 0)
        self.assertEqual(audit["historical_future_frames"], 800)
        self.assertEqual(audit["historical_future_by_step"], [0, 160, 480, 800, 800])
        config = cli.protocol()
        self.assertEqual(config["half_steps"], 1000)
        self.assertEqual(config["primary"], "D_vs_A")
        self.assertEqual(len(set(train.runs())), 15)
        for arm, n in zip("ACD", (32000, 48000, 64000), strict=True):
            self.assertEqual(config["budget"][arm], dict(steps=2000, windows=32000,
                                                         target_frames=n, state_updates=32000+n))

    def test_four_frame_references_and_actual_third_target(self):
        paths = list(base.family(*data.FIXTURE))[:16]
        x = train.clips(paths)
        old = engine.clips(paths)
        torch.testing.assert_close(x[:, :4], old)
        model = engine.fresh(1)
        obj = v1.VisualObjective(model)
        for arm in "AC":
            self.assertEqual(train.WEIGHTS[arm], train.v3.WEIGHTS[arm])
            for w in train.WEIGHTS[arm]:
                ref = train.v3.loss_terms(model, obj, old, w)
                test = train.v3.loss_terms(model, obj, x, w)
                torch.testing.assert_close(test, ref, rtol=0, atol=0)
        history = []
        model.register_forward_pre_hook(lambda mod, args: history.append(args[0].clone()))
        w = train.WEIGHTS["D"][1]
        loss, parts = train.v3.loss_terms(model, obj, x, w)
        self.assertEqual(len(parts), 3)
        torch.testing.assert_close(loss, .8*parts[0]+.1*parts[1]+.1*parts[2])
        x[:, 4] = 0
        changed, after = train.v3.loss_terms(model, obj, x, w)
        torch.testing.assert_close(parts[:2], after[:2], rtol=0, atol=0)
        self.assertNotEqual(loss.item(), changed.item())
        self.assertEqual(len(history), 2)
        for observed in history:
            torch.testing.assert_close(observed, x[:, :2], rtol=0, atol=0)

    def test_quantization_sensitivity_and_missing(self):
        # The first row admits v=.8 under nearest-half rounding. Row two cannot:
        # H2=2 requires v >= .875, while H4=3 requires v <= .8125.
        x = torch.tensor([[1., 1.5, 2.5, 3., 4.], [1., 2., 2.5, 3., 4.],
                          [1., 2., 3., 4., 5.], [1., float("nan"), 3., 4., 5.]])
        disp = torch.stack((x, torch.zeros_like(x)), -1)
        result = score.rounding_sensitivity(disp, disp.isfinite().all(-1).all(-1))
        self.assertEqual(result["unknown"], 1)
        self.assertEqual(result["0.0"]["compatible"], 1)
        self.assertEqual(result["0.25"]["compatible"], 2)
        self.assertEqual(result["0.5"]["compatible"], 3)

    def test_transitions_and_first_failure(self):
        unit = torch.tensor([[1., 0.], [-1., 0.], [0., 1.], [0., -1.]])
        velocity = unit*torch.tensor([1., 1., .5, .5])[:, None]
        p = velocity[:, None]*torch.arange(1, 6)[None, :, None]
        p[0, :, 0] = torch.tensor([1., 1.5, 2.5, 3., 4.])
        p[2, 1] = float("nan")
        p[3, 3:, 0] = .5
        result = score.trajectories(p, torch.zeros_like(unit), velocity)
        fast, slow = result["1.0"], result["0.5"]
        self.assertEqual(fast["first_error_H1_to_H5"], [0, 1, 0, 0, 0])
        self.assertEqual(fast["correct_all_5"], 1)
        self.assertEqual(fast["transitions"][1]["switch_rate"], .5)
        self.assertEqual(slow["first_missing_before_any_error_H1_to_H5"], [0, 1, 0, 0, 0])
        self.assertEqual(slow["first_error_H1_to_H5"], [0, 0, 0, 1, 0])
        self.assertEqual(slow["missing_step"], [0, 1, 1, 0, 0])
        self.assertIsNone(slow["transitions"][1]["switch_rate"])
        self.assertEqual(slow["transitions"][1]["counts"]["MISS>MISS"], 1)
        self.assertEqual(slow["transitions"][2]["counts"]["F05>SIDE"], 1)
        for row in (fast, slow):
            for edge in row["transitions"]:
                self.assertEqual(sum(edge["counts"].values()), 2)

    def test_missing_ablation_is_not_model_failure_or_formal_win(self):
        row = dict(complete=False, passed=False, controls_ok=True, by_speed={"0.5": {"latent_bad": 0}},
                   model=dict(invalid=0, normalized=0., pairs=1., same_early_rate=1., mae_m=0.,
                              per_speed={"0.5": 0., "1.0": 0.}),
                   static=dict(normalized=1.), last_only=dict(invalid=1), swap=dict(invalid=0))
        score.split_evidence(row)
        self.assertTrue(row["model_ok_without_ablations"])
        self.assertFalse(row["ablation_coverage_ok"])
        self.assertIsNone(row["history_margin_ok"])
        self.assertFalse(row["passed"])
        a = [dict(deepcopy(row), step=h) for h in range(1, 6)]
        d = deepcopy(a)
        for h in d:
            h.update(complete=True, passed=True, last_only=dict(invalid=0, normalized=1.),
                     swap=dict(invalid=0, normalized=2.))
            score.split_evidence(h)
            self.assertTrue(h["history_margin_ok"])
        pairs = {s: dict(A=a, C=d, D=d) for s in base.SEEDS}
        verdict = score.comparison(pairs, "D")["verdict"]
        self.assertEqual(verdict["stable"], {"A": False, "D": True})
        self.assertFalse(verdict["all_prerequisites"])
        self.assertFalse(verdict["paired_benefit"])
        self.assertNotIn("fifth_mean_D_m", verdict)

    def test_no_reward_for_stopping_instead_of_switching(self):
        unit = torch.tensor([[1., 0.], [0., 1.]])
        v = unit*torch.tensor([1., .5])[:, None]
        p = v[:, None]*torch.arange(1, 6)[None, :, None]
        p[0, :, 0] = torch.tensor([1., 1.5, 2.5, 3., 4.])
        start = torch.zeros_like(unit)
        c = score.trajectories(p, start, v)["1.0"]
        p[0, :, 0] = 1.
        d = score.trajectories(p, start, v)["1.0"]
        self.assertLess(d["transitions"][1]["switch_rate"], c["transitions"][1]["switch_rate"])
        self.assertEqual(d["transitions"][1]["counts"], {"STOP>STOP": 1})
        self.assertEqual(d["confirmed_rate"], 0.)

    def test_stages_need_explicit_flags(self):
        for args in (["prepare", "--device", "cpu"], ["train", "--device", "cpu", "--pin", "x"],
                     ["score", "--pin", "x", "--frozen-pin", "x"]):
            with redirect_stderr(StringIO()), self.assertRaises(SystemExit):
                cli.main(args+["--root", "unused"])

    def test_reduced_pipeline_and_archive_lock(self):
        # Fixed artificial fixture: two updates per run, one before/after the switch.
        groups = dict(train=[0, 1, 2, 3], calibration=[4], evaluation=[5, 6, 7])

        def fixture(ids):
            length = {4: 16, 1: 200, 3: 40}[len(ids)]
            anchor = {4: (12, 12), 1: (28, 28), 3: (44, 44)}[len(ids)]
            return list(base.family(*anchor))[:length]

        with (TemporaryDirectory() as tmp, redirect_stdout(StringIO()),
              patch.object(base, "EPOCHS", 2), patch.object(base, "WINDOWS", 4),
              patch.object(base, "draw_groups", return_value=groups),
              patch.object(data, "paths_for", side_effect=fixture),
              patch.object(data, "audit", return_value={"fixture": True})):
            root = Path(tmp)/"fixture"
            env = engine.configure("cpu")
            cli.prepare(root, env)
            pin = v1.digest(root/"plan.json")
            with self.assertRaises(ValueError):
                cli.prepare(root, env)
            with self.assertRaisesRegex(ValueError, "SHA mismatch"):
                cli.train_all(root, "wrong", env)
            with (patch.object(data, "checked_paths", wraps=data.checked_paths) as visited,
                  patch.object(torch.optim, "AdamW", wraps=torch.optim.AdamW) as optim):
                cli.train_all(root, pin, env)
                self.assertEqual(optim.call_count, 15)
                self.assertEqual([c.args[1] for c in visited.call_args_list], ["train", "calibration"])
            lock = v1.digest(root/"frozen.json")
            runs = json.loads((root/"frozen.json").read_text())["runs"]
            self.assertEqual(len(runs), 15)
            self.assertEqual([r["target_frames"] for r in runs[:3]], [32, 48, 64])
            self.assertEqual(runs[0]["midpoint"], runs[2]["midpoint"])
            self.assertNotEqual(runs[0]["weights"], runs[2]["weights"])
            runs[2]["midpoint"]["ema"] = "broken"
            with self.assertRaisesRegex(ValueError, "midpoint"):
                cli.validate_runs(runs, cli.read_plan(root, pin))
            with self.assertRaisesRegex(ValueError, "SHA mismatch"):
                cli.evaluate_all(root, pin, "bad")
            for filename in ("train/3-D.pt", "probes/4-A.pt"):
                path = root/filename
                raw = path.read_bytes()
                path.write_bytes(b"corrupt fixture")
                with self.assertRaisesRegex(ValueError, "changed"):
                    cli.evaluate_all(root, pin, lock)
                self.assertFalse((root/"score").exists())
                path.write_bytes(raw)
            cli.evaluate_all(root, pin, lock)
            dest = root/"score"
            manifest = json.loads((dest/"manifest.json").read_text())
            self.assertEqual(len(manifest["files"]), 16)
            for name, digest in manifest["files"].items():
                self.assertEqual(v1.digest(dest/name), digest)
            summary = json.loads((dest/"handoff.json").read_text())
            self.assertEqual(len(summary["runs"]), 15)
            self.assertIn("ES_motion", summary["runs"][2]["horizons"][1])
            self.assertNotIn(pin, json.dumps(summary))
            self.assertEqual(set(summary["comparisons"]), {"C_vs_A", "D_vs_A"})
            self.assertEqual(len(summary["exploratory_D_minus_C"]), 5)
            for record in summary["runs"]:
                self.assertEqual(record["cost"]["steps"], 2)
                self.assertEqual(len(record["trajectories"]["1.0"]["transitions"]), 4)
                self.assertIn("model_ok_without_ablations", record["horizons"][2])
                if record["arm"] == "D":
                    self.assertEqual(len(record["cost"]["phases"][1]["mean_by_horizon"]), 3)
            with self.assertRaises(FileExistsError):
                cli.evaluate_all(root, pin, lock)
