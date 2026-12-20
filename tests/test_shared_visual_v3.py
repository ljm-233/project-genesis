# SPDX-FileCopyrightText: 2026 ljm-233
# SPDX-License-Identifier: AGPL-3.0-only
"""No official splits, private data, or full-budget runs."""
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

from experiments import motion_v3 as cli
from experiments.motion_v3 import base, data, engine, score, train, v1


class V3Contracts(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        engine.configure("cpu")

    def test_public_domain_and_schedules(self):
        audit = data.audit()
        self.assertEqual(audit["unique_histories"], 1600)
        self.assertEqual(audit["historical_input_frames"], 0)
        self.assertEqual(audit["historical_future_frames"], 800)
        self.assertEqual(len(set(train.runs())), 15)
        protocol = cli.protocol()
        self.assertEqual(protocol["half_steps"], 1000)
        for arm, n in zip("ABC", (32000, 64000, 48000), strict=True):
            c = protocol["budget"][arm]
            self.assertEqual(c, dict(steps=2000, windows=32000, target_frames=n, state_updates=n+32000))

    def test_preflight_cannot_optimize_or_draw(self):
        with (patch.object(torch.optim, "AdamW", side_effect=AssertionError),
              patch.object(base, "draw_groups", side_effect=AssertionError)):
            self.assertEqual(train.preflight("cpu")["optimizer_updates"], 0)

    def test_unchanged_A_B_gradient_and_weighted_C(self):
        model = engine.fresh(4)
        obj = v1.VisualObjective(model)
        x = engine.clips(list(base.family(*data.FIXTURE))[:16])

        def grad(loss):
            return torch.autograd.grad(loss, tuple(model.parameters()))

        for arm in "AB":
            ref = engine.training_loss(model, obj, x, arm)
            loss, _ = train.loss_terms(model, obj, x, train.WEIGHTS[arm][0])
            torch.testing.assert_close(loss, ref, rtol=0, atol=0)
            torch.testing.assert_close(grad(loss), grad(ref), rtol=0, atol=0)
        first, second = train.WEIGHTS["C"]
        self.assertAlmostEqual(train.combine([1., 3.], second), 1.4)
        y = x.clone()
        y[:, 3] = float("nan")
        torch.testing.assert_close(train.loss_terms(model, obj, y, first)[0],
                                   engine.training_loss(model, obj, x, "A"), rtol=0, atol=0)
        loss, _ = train.loss_terms(model, obj, x, second)
        pred = model(x[:, :2], horizon=2, actions=None)
        with torch.no_grad():
            target = obj.target.encode_frame(x[:, 2:].flatten(0, 1)).unflatten(0, (16, 2))
        exact = sum(w*(pred[:, i]-target[:, i]).square().mean() for i, w in enumerate((.8, .2)))
        torch.testing.assert_close(loss, exact)
        torch.testing.assert_close(grad(loss), grad(exact))

    def test_future_never_enters_rollout(self):
        model = engine.fresh(2)
        obj = v1.VisualObjective(model)
        x = engine.clips(list(base.family(*data.FIXTURE))[:16])
        visible = []
        model.register_forward_pre_hook(lambda mod, args: visible.append(args[0].clone()))
        normal, parts = train.loss_terms(model, obj, x, train.WEIGHTS["C"][1])
        x[:, 3] = 0
        changed, after = train.loss_terms(model, obj, x, train.WEIGHTS["C"][1])
        self.assertEqual(len(visible), 2)
        for history in visible:
            torch.testing.assert_close(history, x[:, :2], rtol=0, atol=0)
        self.assertEqual(parts[0].item(), after[0].item())
        self.assertNotEqual(normal.item(), changed.item())

    def test_motion_signed_and_gap(self):
        v = torch.tensor([[1., 0], [-1., 0], [0, -.5], [0, .5]], dtype=torch.double)
        before = torch.zeros_like(v)
        p = torch.tensor([[.5, 0], [-.5, .5], [0, -1.], [0, .5]], dtype=torch.double)
        rows = score.motion(p, before, v, v)
        self.assertEqual(rows["1.0"]["confusion_rate"], .5)
        self.assertEqual(rows["1.0"]["bias_m"], -.5)
        self.assertEqual(rows["1.0"]["lateral"], 1)
        self.assertEqual(rows["0.5"]["confusion_rate"], .5)
        shifted = p+v
        self.assertEqual(score.motion(shifted, p, 2*v, v)["1.0"]["step_ratio"], 1)
        p[0] = float("nan")
        self.assertNotIn("bias_m", score.motion(p, before, v, v)["1.0"])
        row = score.motion(shifted, p, 2*v, v)["1.0"]
        self.assertEqual(row["endpoint_valid"], 2)
        self.assertEqual(row["transition_valid"], 1)
        self.assertNotIn("confusion_rate", row)

    def test_stages_need_explicit_flags(self):
        for args in (["prepare", "--device", "cpu"], ["train", "--device", "cpu", "--pin", "x"],
                     ["score", "--pin", "x", "--frozen-pin", "x"]):
            with redirect_stderr(StringIO()), self.assertRaises(SystemExit):
                cli.main(args+["--root", "unused"])

    def test_v2_gates_independent_of_B(self):
        row = dict(complete=True, controls_ok=True, passed=True,
                   model=dict(mae_m=0., pairs=1., same_early_rate=1.,
                              per_speed={"0.5": .4, "1.0": .2}))
        a = [dict(deepcopy(row), step=h) for h in range(1, 6)]
        a[1]["passed"] = False
        a[4]["model"]["mae_m"] = 1.
        c = deepcopy(a)
        c[1]["model"]["per_speed"]["0.5"] = .2
        c[1]["passed"] = True
        c[4]["model"]["mae_m"] = .75
        b = deepcopy(a)
        b[0]["model"]["mae_m"] = .1
        seeds = {s: dict(A=a, B=b, C=c) for s in base.SEEDS}
        self.assertFalse(score.comparison(seeds, "B")["verdict"]["all_prerequisites"])
        verdict = score.comparison(seeds, "C")["verdict"]
        self.assertTrue(verdict["paired_benefit"])
        self.assertEqual(verdict["stable"], {"A": False, "C": True})
        self.assertEqual(verdict["fifth_mean_C_m"], .75)
        c[0]["model"]["mae_m"] = .011
        self.assertFalse(score.comparison(seeds, "C")["verdict"]["paired_benefit"])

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
            self.assertEqual([r["target_frames"] for r in runs[:3]], [32, 64, 48])
            self.assertEqual(runs[0]["midpoint"], runs[2]["midpoint"])
            self.assertNotEqual(runs[0]["weights"], runs[2]["weights"])
            runs[2]["midpoint"]["ema"] = "broken"
            with self.assertRaisesRegex(ValueError, "midpoint"):
                cli.validate_runs(runs, cli.read_plan(root, pin))
            with self.assertRaisesRegex(ValueError, "SHA mismatch"):
                cli.evaluate_all(root, pin, "bad")
            for filename in ("train/3-C.pt", "probes/4-A.pt"):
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
            with self.assertRaises(FileExistsError):
                cli.evaluate_all(root, pin, lock)
