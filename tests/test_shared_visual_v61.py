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

from experiments import motion_v61 as cli
from experiments.motion_v61 import base, data, engine, score, train, v1


class V61Contracts(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        engine.configure("cpu")

    def test_default_audits_without_optimizer_or_draw(self):
        with (patch.object(torch.optim, "AdamW", side_effect=AssertionError),
              patch.object(base, "draw_groups", side_effect=AssertionError),
              redirect_stdout(StringIO()) as output):
            cli.main([])
        report = json.loads(output.getvalue())
        checks, audit = report["checks"], report["audit"]
        self.assertEqual(checks["optimizer_updates"], 0)
        for flag in ("f2_matches_v6", "gradients_repeat", "fifth_to_all_four", "future_target_only",
                     "chronological_feedback", "batch_permutation", "matched_prefix"):
            self.assertTrue(checks[flag])
        self.assertEqual(audit["windows"], 1600)
        self.assertEqual(audit["distinct_frames"], 1800)
        self.assertEqual(audit["inter_family_overlap"]+audit["fixture_overlap"], 0)
        self.assertEqual(audit["pixel_max_error_m"], 0)
        self.assertEqual(audit["historical_future_by_step"], [120, 360, 600, 840, 1080])
        for arm, n, old in (("F2", 1600, 0), ("F4", 2560, 360), ("F6", 3520, 840)):
            row = audit["histories"][arm]
            self.assertEqual((row["unique_histories"], row["historical_histories"]), (1600, 0))
            self.assertEqual((row["adjacent_pairs"], row["historical_adjacent_pairs"]), (n, old))

    @torch.inference_mode()
    def test_public_edge_readout(self):
        # No split: fresh CPU encoder calibrated on a separate public fixture.
        points = sorted({p for path in data.paths_for(range(8)) for p in path})
        self.assertEqual(len(points), 1800)
        for seed in base.SEEDS:
            model = engine.fresh(seed).eval().requires_grad_(False)
            probe = cli.v2.score.calibrate(model, list(base.family(*data.FIXTURE)))
            energy = score.template_energy(probe)
            for start in range(0, len(points), 64):
                part = points[start:start+64]
                xy, _ = score.decode(model.encode_frame(v1.images(part)), probe, energy)
                torch.testing.assert_close(xy, torch.tensor(part)/2, atol=0, rtol=0)

    def test_visible_energy_and_rejection_rules(self):
        bg = torch.zeros(1, 12, 32, 32)
        bank = torch.ones(16, 12, 5, 5)
        energy = score.template_energy((bg, bank))
        self.assertEqual(energy[0, 0, 0, 0], 12*3*3)
        self.assertEqual(energy[0, 0, 8, -1], 12*5*3)
        self.assertEqual(energy[0, 0, 8, 8], 12*5*5)
        z = torch.zeros(3, 16, 32, 32)
        z[1] = 1.
        z[2] = torch.nan
        xy, why = score.decode(z, (bg, bank), energy)
        self.assertTrue(xy.isnan().all())
        for i, name in enumerate(("nonpositive", "tie", "learned_nonfinite")):
            self.assertTrue(why["reject_"+name][i])

    def test_order_and_compute(self):
        config = cli.protocol()
        self.assertEqual(config["primary"], "F6_vs_F2")
        self.assertEqual(config["training_order"], ["246", "462", "624", "264", "642"])
        self.assertEqual(set(train.runs()), {(s, a) for s in range(1, 6) for a in ("F2", "F4", "F6")})
        for arm, k in (("F2", 2), ("F4", 4), ("F6", 6)):
            self.assertEqual(config["weights"][arm], [[1.], [.8, .05, .05, .05, .05]])
            self.assertEqual(config["budget"][arm], dict(history=k, steps=2000, windows=32000,
                             input_frames=k*32000, target_frames=96000, state_updates=(k+2)*32000))

    def test_nested_histories_and_independent_hashes(self):
        paths = data.paths_for([0])
        self.assertEqual(data.common(paths), list(base.family(*data.ANCHORS[0])))
        self.assertEqual(len(v1.same_early_pairs(data.common(paths))), 40)
        locks = data.hashes(paths)
        plan = dict(groups={"train": [0]}, frame_sha256={"train": locks})
        self.assertEqual(data.checked_paths(plan, "train"), paths)
        for field, key in [(locks, "parent"), (locks, "targets")]+[
                (locks["histories"], k) for k in data.LENGTH]:
            with patch.dict(field, {key: "bad"}), self.assertRaisesRegex(ValueError, "ordered"):
                data.checked_paths(plan, "train")
        self.assertNotEqual(locks["parent"], data.hashes(paths[::-1])["parent"])
        with self.assertRaisesRegex(ValueError, "eleven"):
            train.clips(data.common(paths))

    def test_only_selected_observations_have_gradients_and_target_alignment(self):
        batch = train.clips(list(data.family(*data.FIXTURE))[:8]).requires_grad_()
        model = engine.fresh(2)
        obj = v1.VisualObjective(model)
        for arm, k in data.LENGTH.items():
            for weights in train.WEIGHTS[arm]:
                loss, parts, pred = train.loss_terms(model, obj, batch, k, weights)
                g, = torch.autograd.grad(loss, batch)
                active = g.abs().sum((0, 2, 3, 4)).nonzero().flatten().tolist()
                self.assertEqual(active, list(range(6-k, 6)))
                for i in range(5):
                    changed = batch.detach().clone()
                    changed[:, 6+i] = 0
                    _, after, new = train.loss_terms(model, obj, changed, k, weights)
                    torch.testing.assert_close(pred, new, rtol=0, atol=0)
                    self.assertEqual((parts != after).nonzero().flatten().tolist(),
                                     [i] if i < len(weights) else [])

    def test_f2_reproduces_v6_f_checkpoint(self):
        paths = list(data.family(*data.FIXTURE))[:16]
        schedule = base.schedule(1, 16, 2)
        expected = dict(init=train.initialization_sha(engine.fresh(1)), order=base.schedule_hash(schedule))
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            ref = train.v6.fit(train.v6.clips(data.common(paths)), 1, "F", schedule, "cpu",
                               root/"F", expected, None)
            run = train.fit(train.clips(paths), 1, "F2", schedule, "cpu", root/"F2", expected)
            self.assertEqual(ref["midpoint"], run["midpoint"])
            torch.testing.assert_close(torch.load(root/"F", weights_only=True),
                                       torch.load(root/"F2", weights_only=True), rtol=0, atol=0)

    def test_control_prefixes_and_es_cut(self):
        paths = list(data.family(*data.FIXTURE))[:32]
        batch = train.clips(paths)
        model = engine.fresh(2).eval().requires_grad_(False)
        probe = cli.v2.score.calibrate(model, list(base.family(16, 16)))
        for arm, k in data.LENGTH.items():
            calls = []
            handle = model.register_forward_pre_hook(lambda mod, args: calls.append(args[0]))
            try:
                rows, _, _ = score.evaluate(model, probe, paths, arm)
            finally:
                handle.remove()
            self.assertTrue(all(r["controls_ok"] for r in rows))
            x, first, repeated, swapped, es = calls
            self.assertTrue(torch.equal(x, batch[:, 6-k:6]))
            self.assertTrue(torch.equal(first, x))
            self.assertTrue(torch.equal(repeated, batch[:, 5:6].expand_as(x)))
            self.assertTrue(torch.equal(swapped, x[torch.arange(len(paths)) ^ 1]))
            self.assertTrue(torch.equal(es, batch[:, 7-k:7]))

    def test_f2_matches_v6_scoring_including_incomplete_outputs(self):
        paths = list(data.family(*data.FIXTURE))[:40]
        model = engine.fresh(1).eval().requires_grad_(False)
        probe = cli.v2.score.calibrate(model, list(base.family(16, 16)))
        ref, before, tracks = cli.v6.v5.score.evaluate(model, probe, data.common(paths))
        rows, after, diag = score.evaluate(model, probe, paths, "F2")
        torch.testing.assert_close(before, after, rtol=0, atol=0, equal_nan=True)
        self.assertEqual(tracks, diag)
        for row in rows:
            for group in row["by_speed"].values():
                self.assertLessEqual(group.pop("hits"), group["valid"])
        self.assertEqual(rows, ref)

    def test_only_f6_versus_f2_decides_benefit(self):
        def rows(m):
            return [dict(step=h, complete=True, controls_ok=True, passed=True,
                         model=dict(mae_m=m if h == 5 else 0., pairs=1., same_early_rate=1.),
                         by_speed={"0.5": dict(valid=300)}) for h in range(1, 6)]

        triples = {s: dict(F2=rows(.5), F4=rows(.1), F6=rows(.35)) for s in base.SEEDS}
        def verdict():
            return score.comparison(triples)["verdict"]

        triples[1]["F4"][4].update(complete=False, passed=False)
        self.assertTrue(verdict()["paired_benefit"])
        self.assertEqual(verdict()["stable"], {"F2": True, "F4": False, "F6": True})
        for i, bound in ((0, .01), (2, .025)):
            with patch.dict(triples[1]["F6"][i]["model"], mae_m=bound+.0001):
                self.assertFalse(verdict()["paired_benefit"])
        triples[1]["F6"][4]["model"]["mae_m"] = .48
        self.assertEqual(verdict()["fifth_wins"], 4)
        self.assertTrue(verdict()["paired_benefit"])
        triples[2]["F6"][4].update(complete=False, passed=False)
        self.assertFalse(verdict()["paired_benefit"])
        self.assertNotIn("fifth_mean_F6_m", verdict())
        self.assertEqual(verdict()["fifth_comparable_count"], 4)
        del triples[5]["F4"]
        with self.assertRaises(ValueError):
            verdict()

    def test_missing_endpoint_is_not_a_hit(self):
        paths = list(data.family(*data.FIXTURE))
        f2 = torch.tensor(paths, dtype=torch.double)[:, 6:]/2
        f6 = f2.clone()
        f6[4, -1] = torch.nan  # first fast path
        f2[:2, -1] = torch.nan
        f6[1, -1] += 1
        counts = score.paired_counts(paths, dict(F2=f2, F6=f6), "F6")
        slow = counts["0.5"]
        self.assertEqual(slow["new_answer"][-1], 2)
        self.assertEqual(slow["recovered_hit"][-1], 1)
        self.assertEqual(slow["net_hit"], [0, 0, 0, 0, 1])
        self.assertEqual(counts["1.0"]["lost_answer"][-1], 1)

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
            return list(data.family(*anchor))[:length]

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
            with patch.dict(train.WEIGHTS, F6=[[1.], [.8, .1, .1]]), self.assertRaisesRegex(ValueError, "protocol"):
                cli.train_all(root, pin, env)
            self.assertFalse((root/"train").exists())
            with (patch.object(data, "checked_paths", wraps=data.checked_paths) as visited,
                  patch.object(torch.optim, "AdamW", wraps=torch.optim.AdamW) as optim):
                cli.train_all(root, pin, env)
                self.assertEqual(optim.call_count, 15)
                self.assertEqual([c.args[1] for c in visited.call_args_list], ["train", "calibration"])
            lock = v1.digest(root/"frozen.json")
            runs = json.loads((root/"frozen.json").read_text())["runs"]
            self.assertEqual(len(runs), 15)
            self.assertEqual([r["target_frames"] for r in runs[:3]], [96, 96, 96])
            self.assertNotEqual(runs[0]["midpoint"], runs[1]["midpoint"])
            self.assertNotEqual(runs[0]["weights"], runs[1]["weights"])
            runs[1]["midpoint"]["ema"] = "broken"
            with self.assertRaisesRegex(ValueError, "midpoint"):
                cli.validate_runs(runs, cli.read_plan(root, pin))
            with self.assertRaisesRegex(ValueError, "SHA mismatch"):
                cli.evaluate_all(root, pin, "bad")
            for filename in ("train/3-F2.pt", "probes/4-F6.pt"):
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
            self.assertEqual(summary["primary"], "F6_vs_F2")
            self.assertEqual(len(summary["comparison"]["pairs"]), 5)
            for record in summary["runs"]:
                self.assertEqual(record["cost"]["steps"], 2)
                self.assertEqual(len(record["trajectories"]["1.0"]["transitions"]), 4)
                self.assertIn("model_ok_without_ablations", record["horizons"][2])
                self.assertEqual(len(record["cost"]["phases"][1]["mean_by_horizon"]), 5)
            self.assertEqual(len(summary["paired_counts"]), 5)
            self.assertNotIn('"E"', json.dumps(summary))
            with self.assertRaises(FileExistsError):
                cli.evaluate_all(root, pin, lock)
