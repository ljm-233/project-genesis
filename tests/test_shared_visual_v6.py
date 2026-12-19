# SPDX-FileCopyrightText: 2026 ljm-233
# SPDX-License-Identifier: AGPL-3.0-only
"""Public geometry and reduced synthetic tests only. No official split."""
from contextlib import redirect_stderr, redirect_stdout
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

from experiments import motion_v6 as cli
from experiments.motion_v6 import base, data, engine, score, train, v1


class V6Contracts(unittest.TestCase):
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
        for check in ("matched_prefix", "gradients_repeat", "fifth_to_all_four", "future_target_only"):
            self.assertTrue(report["checks"][check])
        self.assertEqual(report["checks"]["weighted_example"], 2.)
        audit = report["audit"]
        self.assertEqual(audit["unique_histories"], 1600)
        self.assertEqual(audit["prior_input_to_input"], 0)
        self.assertEqual(audit["prior_adjacent_to_history"], 0)
        self.assertEqual(audit["historical_input_frames"], 160)
        self.assertEqual(audit["historical_future_frames"], 1440)
        self.assertEqual(audit["historical_future_by_step"], [160, 480, 800, 1120, 1440])
        config = cli.protocol()
        self.assertEqual(config["primary"], "F_vs_D")
        self.assertEqual(len(set(train.runs())), 10)
        self.assertEqual(config["weights"]["F"], [[1.], [.8, .05, .05, .05, .05]])
        self.assertNotIn("state_weight", config)
        for arm, targets in (("D", 64000), ("F", 96000)):
            b = config["budget"][arm]
            self.assertEqual((b["steps"], b["target_frames"]), (2000, targets))
            self.assertEqual(b["state_updates"], 32000+targets)

    def test_family_and_pixel_isolation(self):
        seen = set()
        for i in range(8):
            paths = data.paths_for([i])
            self.assertEqual(len(paths), 200)
            pixels = {base.frame_hash(p) for path in paths for p in path}
            self.assertTrue(seen.isdisjoint(pixels))
            seen.update(pixels)
            self.assertEqual(len(pixels), 225)
        with self.assertRaisesRegex(ValueError, "ordered frame"):
            data.checked_paths(dict(groups={"train": [0]}, frame_sha256={"train": "wrong"}), "train")
        with self.assertRaisesRegex(ValueError, "five targets"):
            train.clips([paths[0][:5]])

    def test_targets_are_aligned_and_never_fed_back(self):
        x = train.clips(list(base.family(*data.v4.FIXTURE))[:16]).requires_grad_()
        model = engine.fresh(2)
        obj = v1.VisualObjective(model)
        for arm in "DF":
            weights = train.WEIGHTS[arm][1]
            loss, parts = train.v3.loss_terms(model, obj, x, weights)
            self.assertEqual(len(parts), len(weights))
            g, = torch.autograd.grad(loss, x)
            self.assertEqual(g[:, 2:].abs().max().item(), 0)
            self.assertGreater(g[:, :2].abs().max().item(), 0)
            for h in range(5):
                changed = x.detach().clone()
                changed[:, h+2] = 0
                _, after = train.v3.loss_terms(model, obj, changed, weights)
                self.assertEqual((after != parts).nonzero().flatten().tolist(),
                                 [h] if h < len(weights) else [])

    def test_d_reproduces_v4_and_f_checks_midpoint(self):
        paths = list(base.family(*data.v4.FIXTURE))[:16]
        x = train.clips(paths)
        order = base.schedule(1, len(x), 2)
        expected = dict(init=train.initialization_sha(engine.fresh(1)), order=base.schedule_hash(order))
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            ref = train.v4.fit(train.v4.clips(paths), 1, "D", order, "cpu", root/"v4", expected)
            train.fit(x, 1, "D", order, "cpu", root/"D", expected, ref["midpoint"])
            torch.testing.assert_close(torch.load(root/"D", weights_only=True),
                                       torch.load(root/"v4", weights_only=True), atol=0, rtol=0)
            with self.assertRaisesRegex(ValueError, "midpoint"):
                train.fit(x, 1, "F", order, "cpu", root/"bad", expected, {})
            self.assertFalse((root/"bad").exists())

    def test_recovery_and_refusal_are_distinct(self):
        paths = list(base.family(*data.v4.FIXTURE))
        d = torch.tensor(paths, dtype=torch.double)[:, 2:]/2
        f = d.clone()
        d[:2, 4] = torch.nan
        f[1, 4] += 1
        f[4, 4] = torch.nan
        counts = score.paired_counts(paths, d, f)
        slow, fast = counts["0.5"], counts["1.0"]
        self.assertEqual(slow["n"], 100)
        self.assertEqual(slow["new_answer"], [0, 0, 0, 0, 2])
        self.assertEqual(slow["hits_F"][-1], 99)
        self.assertEqual(slow["recovered_hit"][-1], 1)
        self.assertEqual(fast["lost_answer"][-1], 1)
        self.assertEqual(fast["lost_hit"][-1], 1)

    def test_preservation_and_paired_gates(self):
        def rows(h5):
            return [dict(step=i, complete=True, passed=True, controls_ok=True,
                         model=dict(mae_m=m, pairs=1., same_early_rate=1.),
                         by_speed={"0.5": dict(valid=300)})
                    for i, m in enumerate([0., .1, .2, .3, h5], 1)]

        arms = {s: dict(D=rows(.5), F=rows(.35)) for s in base.SEEDS}
        def verdict():
            return score.comparison(arms)["verdict"]

        f = arms[1]["F"]
        f[0]["model"]["mae_m"] = .01
        f[2]["model"]["mae_m"] = .225
        f[4]["model"]["mae_m"] = .46
        self.assertTrue(verdict()["paired_benefit"])
        self.assertEqual(verdict()["fifth_wins"], 4)
        with patch.dict(f[2], passed=False):
            self.assertFalse(verdict()["paired_benefit"])
        for j, bad in ((0, .0101), (2, .2251)):
            with patch.dict(f[j]["model"], mae_m=bad):
                self.assertFalse(verdict()["paired_benefit"])
        with patch.dict(arms[2]["F"][4]["model"], mae_m=.49):
            self.assertFalse(verdict()["paired_benefit"])
        for s in base.SEEDS:
            arms[s]["F"][4]["model"]["mae_m"] = .45
        self.assertEqual(verdict()["fifth_wins"], 5)
        self.assertFalse(verdict()["paired_benefit"])
        f[4].update(complete=False, passed=False)
        del f[4]["model"]["mae_m"]
        self.assertEqual(verdict()["fifth_comparable_count"], 4)
        self.assertNotIn("fifth_mean_F_m", verdict())
        self.assertFalse(verdict()["all_prerequisites"])
        self.assertEqual(verdict()["stable"], {"D": True, "F": False})
        del arms[5]
        with self.assertRaises(ValueError):
            verdict()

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
            with patch.dict(train.WEIGHTS, F=[[1.], [.8, .1, .1]]), self.assertRaisesRegex(ValueError, "protocol"):
                cli.train_all(root, pin, env)
            self.assertFalse((root/"train").exists())
            with (patch.object(data, "checked_paths", wraps=data.checked_paths) as visited,
                  patch.object(torch.optim, "AdamW", wraps=torch.optim.AdamW) as optim):
                cli.train_all(root, pin, env)
                self.assertEqual(optim.call_count, 10)
                self.assertEqual([c.args[1] for c in visited.call_args_list], ["train", "calibration"])
            lock = v1.digest(root/"frozen.json")
            runs = json.loads((root/"frozen.json").read_text())["runs"]
            self.assertEqual(len(runs), 10)
            self.assertEqual([r["target_frames"] for r in runs[:2]], [64, 96])
            self.assertEqual(runs[0]["midpoint"], runs[1]["midpoint"])
            self.assertNotEqual(runs[0]["weights"], runs[1]["weights"])
            runs[1]["midpoint"]["ema"] = "broken"
            with self.assertRaisesRegex(ValueError, "midpoint"):
                cli.validate_runs(runs, cli.read_plan(root, pin))
            with self.assertRaisesRegex(ValueError, "SHA mismatch"):
                cli.evaluate_all(root, pin, "bad")
            for filename in ("train/3-D.pt", "probes/4-F.pt"):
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
            self.assertEqual(summary["primary"], "F_vs_D")
            self.assertEqual(len(summary["comparison"]["pairs"]), 5)
            for record in summary["runs"]:
                self.assertEqual(record["cost"]["steps"], 2)
                self.assertEqual(len(record["trajectories"]["1.0"]["transitions"]), 4)
                self.assertIn("model_ok_without_ablations", record["horizons"][2])
                expected = 5 if record["arm"] == "F" else 3
                self.assertEqual(len(record["cost"]["phases"][1]["mean_by_horizon"]), expected)
            self.assertEqual(len(summary["paired_counts"]), 5)
            self.assertNotIn('"E"', json.dumps(summary))
            with self.assertRaises(FileExistsError):
                cli.evaluate_all(root, pin, lock)
