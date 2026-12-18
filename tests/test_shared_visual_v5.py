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

from experiments import motion_v5 as cli
from experiments.motion_v5 import base, data, engine, score, train, v1


class V5Contracts(unittest.TestCase):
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
        self.assertEqual(report["checks"]["state_weight"], .25)
        self.assertTrue(report["checks"]["zero_equals_d"])
        audit = report["audit"]
        self.assertEqual(audit["unique_histories"], 1600)
        self.assertEqual(audit["prior_input_to_input"], 0)
        self.assertEqual(audit["prior_adjacent_to_history"], 0)
        self.assertEqual(audit["historical_input_frames"], 120)
        self.assertEqual(audit["historical_future_by_step"], [120, 400, 720, 1040, 1280])
        config = cli.protocol()
        self.assertEqual(config["primary"], "E_vs_D")
        self.assertEqual(len(set(train.runs())), 10)
        for k in "DE":
            b = config["budget"][k]
            self.assertEqual((b["steps"], b["target_frames"]), (2000, 64000))
            self.assertEqual(b["reference_updates"], 64000 if k == "E" else 0)

    def test_alignment_time_and_leakage(self):
        x = train.v4.clips(list(base.family(*data.v4.FIXTURE))[:16])
        model = engine.fresh(2)
        obj = v1.VisualObjective(model)
        x.requires_grad_()
        vis, parts, mse, student, teacher = train.components(model, obj, x)
        self.assertFalse(any(t.requires_grad for t in teacher))
        self.assertTrue(all(t.requires_grad for t in student))
        self.assertEqual(len(model.predict_delta._forward_pre_hooks), 0)
        torch.testing.assert_close(student[0], teacher[0])
        for t in (1, 2):
            # Directly recreate teacher state from the actual history prefix.
            _, direct = train.capture(model, lambda: model(x[:, :t+2], horizon=1))
            torch.testing.assert_close(teacher[t], direct[0])
            torch.testing.assert_close(mse[t-1], (student[t]-direct[0]).square().mean())
        total = train.objective(vis, mse, train.LAMBDA)
        torch.testing.assert_close(total, .8*parts[0]+.1*parts[1]+.1*parts[2]+.125*mse.sum())
        total.backward()
        self.assertEqual(x.grad[:, 2:].abs().max().item(), 0)
        self.assertGreater(x.grad[:, :2].abs().max().item(), 0)
        for index in (2, 3, 4):
            changed = x.detach().clone()
            changed[:, index] = 0
            _, after, _, new, target = train.components(model, obj, changed)
            torch.testing.assert_close(student, new, rtol=0, atol=0)
            torch.testing.assert_close(teacher[:index-1], target[:index-1], rtol=0, atol=0)
            self.assertNotEqual(parts[index-2].item(), after[index-2].item())

    def test_zero_weight_reproduces_v4_checkpoint(self):
        x = train.v4.clips(list(base.family(*data.v4.FIXTURE))[:16])
        order = base.schedule(1, len(x), 2)
        expected = dict(init=train.initialization_sha(engine.fresh(1)), order=base.schedule_hash(order))
        with TemporaryDirectory() as tmp, patch.object(train, "LAMBDA", 0.):
            root = Path(tmp)
            ref = train.v4.fit(x, 1, "D", order, "cpu", root/"v4", expected)
            for arm in "DE":
                result = train.fit(x, 1, arm, order, "cpu", root/arm, expected, ref["midpoint"])
                self.assertEqual(result["midpoint"], ref["midpoint"])
                torch.testing.assert_close(torch.load(root/arm, weights_only=True),
                                           torch.load(root/"v4", weights_only=True), atol=0, rtol=0)
            with self.assertRaisesRegex(ValueError, "midpoint"):
                train.fit(x, 1, "E", order, "cpu", root/"bad", expected, {})
            self.assertFalse((root/"bad").exists())

    def test_preservation_and_paired_gates(self):
        def rows(h5):
            return [dict(step=i, complete=True, passed=True, controls_ok=True,
                         model=dict(mae_m=m, pairs=1., same_early_rate=1.),
                         by_speed={"0.5": dict(valid=300)})
                    for i, m in enumerate([0., .1, .2, .3, h5], 1)]

        arms = {s: dict(D=rows(.5), E=rows(.35)) for s in base.SEEDS}
        def verdict():
            return score.comparison(arms)["verdict"]

        e = arms[1]["E"]
        e[0]["model"]["mae_m"] = .01
        e[2]["model"]["mae_m"] = .225
        e[4]["model"]["mae_m"] = .46
        self.assertTrue(verdict()["paired_benefit"])
        self.assertEqual(verdict()["fifth_wins"], 4)
        with patch.dict(e[2], passed=False):
            self.assertFalse(verdict()["paired_benefit"])
        for j, bad in ((0, .0101), (2, .2251)):
            with patch.dict(e[j]["model"], mae_m=bad):
                self.assertFalse(verdict()["paired_benefit"])
        with patch.dict(arms[2]["E"][4]["model"], mae_m=.49):
            self.assertFalse(verdict()["paired_benefit"])
        for s in base.SEEDS:
            arms[s]["E"][4]["model"]["mae_m"] = .45
        self.assertEqual(verdict()["fifth_wins"], 5)
        self.assertFalse(verdict()["paired_benefit"])
        e[4].update(complete=False, passed=False)
        del e[4]["model"]["mae_m"]
        self.assertNotIn("fifth_mean_E_m", verdict())
        self.assertFalse(verdict()["all_prerequisites"])
        self.assertEqual(verdict()["stable"], {"D": True, "E": False})
        del arms[5]
        with self.assertRaises(ValueError):
            verdict()

    def test_exact_reference_and_speed_breakdown(self):
        paths = list(base.family(*data.ANCHORS[0]))
        pts = torch.tensor(paths, dtype=torch.double)/2
        pred = pts[:, 2:].clone()
        rows = [dict(by_speed={s: dict(n=100, valid=100) for s in ("0.5", "1.0")},
                     motion={s: dict(n=100, transition_valid=100) for s in ("0.5", "1.0")})
                for _ in range(5)]
        with patch.object(score.v4, "evaluate", return_value=(rows, {"model": pred}, {})):
            result, _, _ = score.evaluate(None, None, paths)
        for row in result:
            self.assertEqual(sum(s["same_early_n"] for s in row["by_speed"].values()), 40)
            for speed in ("0.5", "1.0"):
                self.assertEqual(row["by_speed"][speed]["same_last_rate"], 1.)
                self.assertEqual(row["by_speed"][speed]["same_early_rate"], 1.)
                self.assertEqual(row["motion"][speed]["vector_error_m"], 0.)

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
                self.assertEqual(optim.call_count, 10)
                self.assertEqual([c.args[1] for c in visited.call_args_list], ["train", "calibration"])
            lock = v1.digest(root/"frozen.json")
            runs = json.loads((root/"frozen.json").read_text())["runs"]
            self.assertEqual(len(runs), 10)
            self.assertEqual([r["target_frames"] for r in runs[:2]], [64, 64])
            self.assertEqual(runs[0]["midpoint"], runs[1]["midpoint"])
            self.assertNotEqual(runs[0]["weights"], runs[1]["weights"])
            runs[1]["midpoint"]["ema"] = "broken"
            with self.assertRaisesRegex(ValueError, "midpoint"):
                cli.validate_runs(runs, cli.read_plan(root, pin))
            with self.assertRaisesRegex(ValueError, "SHA mismatch"):
                cli.evaluate_all(root, pin, "bad")
            for filename in ("train/3-D.pt", "probes/4-E.pt"):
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
            self.assertEqual(len(manifest["files"]), 11)
            for name, digest in manifest["files"].items():
                self.assertEqual(v1.digest(dest/name), digest)
            summary = json.loads((dest/"handoff.json").read_text())
            self.assertEqual(len(summary["runs"]), 10)
            self.assertIn("ES_motion", summary["runs"][2]["horizons"][1])
            self.assertNotIn(pin, json.dumps(summary))
            self.assertEqual(summary["primary"], "E_vs_D")
            self.assertEqual(len(summary["comparison"]["pairs"]), 5)
            for record in summary["runs"]:
                self.assertEqual(record["cost"]["steps"], 2)
                self.assertEqual(len(record["trajectories"]["1.0"]["transitions"]), 4)
                self.assertIn("model_ok_without_ablations", record["horizons"][2])
                self.assertEqual(len(record["public_states"]["0.5"]["difference_rms"]), 5)
                if record["arm"] == "E":
                    self.assertEqual(record["cost"]["phases"][1]["state_weight"], .25)
                    self.assertEqual(len(record["cost"]["phases"][1]["mean_state_mse"]), 2)
                    self.assertEqual(len(record["cost"]["phases"][1]["mean_by_horizon"]), 3)
            with self.assertRaises(FileExistsError):
                cli.evaluate_all(root, pin, lock)
