# SPDX-FileCopyrightText: 2026 ljm-233
# SPDX-License-Identifier: AGPL-3.0-only
"""V7.0 public, temporary tests only. Never draw a real split or read archived weights."""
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

from experiments import motion_v7 as cli
from experiments.motion_v7 import base, data, engine, score, train, v1, v2


class OcclusionTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.env = engine.configure("cpu")
        cls.paths = list(data.family(*data.FIXTURE))
        cls.model = engine.fresh(5).eval().requires_grad_(False)
        cls.probe = v2.score.calibrate(cls.model, [p[3:10] for p in cls.paths])

    def test_public_geometry_and_ownership(self):
        audit = data.audit()
        self.assertEqual((audit["unique_prefixes"], audit["distinct_frames"]), (1600, 3080))
        self.assertEqual((audit["contacts"], audit["inter_family_overlap"], audit["fixture_overlap"]),
                         (0, 0, 0))
        self.assertEqual((audit["historical_frames"], audit["historical_prefixes"]), (2112, 284))
        with patch.object(data, "ANCHORS", (data.ANCHORS[0],)*8):
            with self.assertRaisesRegex(ValueError, "overlap"):
                data.audit()

    def test_window_timing_and_hashes(self):
        pts, last, v, _ = score.geometry(self.paths)
        self.assertEqual(pts.shape, (200, 14, 2))
        for i in range(14):
            self.assertTrue(torch.equal(pts[:, i], last+(i-4)*v))
        real, mask = train.bank(self.paths[:16]).chunk(2)
        self.assertTrue(torch.equal(real[:, :5], mask[:, :5]))
        self.assertTrue(torch.equal(real[:, 6:], mask[:, 6:]))
        self.assertTrue((mask[:, 5] == 127/255).all())
        self.assertTrue(torch.equal(v1.pixel_position(mask[:, 6]), last[:16]+2*v[:16]))
        plan = dict(groups={"train": [0]}, frame_sha256={"train": data.hashes(self.paths)})
        with self.assertRaisesRegex(ValueError, "digest"):
            data.checked(plan, "train")

    def test_paired_schedule_and_budget(self):
        for s in base.SEEDS:
            order = base.schedule(s, 800, 40)
            a = train.indices(order, s, "clear")
            b = train.indices(order, s, "mixed")
            self.assertTrue(torch.equal(torch.stack(a), torch.stack(b) % 800))
            self.assertTrue(torch.equal(torch.stack(a[:20]), torch.stack(b[:20])))
            for epoch in b[20:]:
                mask = torch.bincount(epoch, minlength=1600)[800:]
                self.assertEqual(mask.sum(), 400)
                self.assertTrue(torch.equal(mask[::2], mask[1::2]))
            self.assertTrue((torch.bincount(torch.cat(b))[800:] == 10).all())
        p = cli.protocol()
        self.assertEqual(json.loads(json.dumps(p)), p)
        self.assertEqual(len(train.runs()), 10)
        for arm, row in p["budget"].items():
            self.assertEqual((row["steps"], row["target_frames"], row["state_updates"]),
                             (2000, 96000, 256000))
            self.assertEqual(row["masked_windows"], 0 if arm == "clear" else 8000)

    def test_preflight_never_steps_or_draws(self):
        with (patch.object(torch.optim, "AdamW", side_effect=AssertionError),
              patch.object(base, "draw_groups", side_effect=AssertionError),
              patch.object(data, "audit", return_value={}), redirect_stdout(StringIO()) as out):
            cli.main([])
        self.assertEqual(json.loads(out.getvalue())["checks"]["optimizer_updates"], 0)

    def test_blind_inputs_and_resets(self):
        x = train.bank(self.paths[:8])[:8, :5]
        for k in data.GAPS:
            branches = score.masked_predictions(self.model, x, k)
            masked = torch.cat((x, x.new_full((8, k, 1, 64, 64), 127/255)), 1)
            self.assertTrue(torch.equal(branches["masked"], self.model(masked, 1)[:, 0]))
            if k:
                altered = x.clone()
                altered[:, :4] = 0.
                control = score.masked_predictions(self.model, altered, k)
                for mode in ("recent", "reset"):
                    self.assertTrue(torch.equal(branches[mode], control[mode]))
                    self.assertTrue(torch.equal(branches[mode][::2], branches[mode][1::2]))
        broken = x.clone()
        broken[1, -1] = 1.
        with self.assertRaisesRegex(ValueError, "pair order"):
            score.masked_predictions(self.model, broken, 1)

    def test_horizons_are_aligned_and_causal(self):
        paths = self.paths[:8]
        rows, pred = score.evaluate(self.model, self.probe, paths)
        prefix = train.bank(paths)[:8, :5]
        rollout = self.model(prefix, 9)
        energy = score.readout.template_energy(self.probe)
        for row, k in zip(rows, data.GAPS, strict=True):
            self.assertEqual(row["seconds_since_visible"], k+1)
            xy = pred[str(k)]
            for name in ("pixel", "analytic", "real"):
                self.assertEqual(row["overall"][name]["hits"], 8)
            self.assertTrue(torch.equal(xy["analytic"], torch.tensor([p[k+5] for p in paths])/2))
            visible = v1.images(q for p in paths for q in p[:5+k]).view(8, 5+k, 1, 64, 64)
            for mode, z in (("visible", self.model(visible, 1)[:, 0]), ("free", rollout[:, k])):
                want = score.readout.decode(z, self.probe, energy)[0].double()
                torch.testing.assert_close(want, xy[mode], rtol=0, atol=0, equal_nan=True)
            if k:
                self.assertEqual(row["overall"]["recent"]["both_hit"], 0)
                self.assertEqual(row["overall"]["reset"]["both_hit"], 0)

    def test_missing_and_full_denominators(self):
        pts, last, _, _ = score.geometry(self.paths[:8])
        t = pts[:, 6]
        a, b = t.clone(), t.clone()
        a[0] = torch.nan
        b[2:4] = torch.nan
        b[4] = last[4]
        d = score.difference(a, b, t)
        self.assertEqual((d["pairs"], d["gained"], d["lost"], d["net"]), (4, 2, 1, 1))
        self.assertEqual((d["recovered_hits"], d["lost_to_rejection"]), (1, 1))
        row = score.metrics(a, last, t)
        self.assertEqual((row["both_hit_rate"], row["valid"], row["mae_m"], row["p95_m"]),
                         (.75, 7, None, None))

    def test_verdict_same_seed_and_k1_only(self):
        pts, last, _, speed = score.geometry(self.paths)
        arms = {}
        for arm in train.ARMS:
            arms[arm] = {str(k): dict(masked=last.clone(), free=pts[:, 5+k].clone(),
                                      visible=pts[:, 5+k].clone(), reset=last.clone()) for k in data.GAPS}
        mixed = arms["mixed"]["1"]
        mixed["masked"] = pts[:, 6].clone()
        rows = [score.compare_seed(s, arms, self.paths) for s in base.SEEDS]
        self.assertTrue(score.verdict(rows)["primary_pass"])
        mixed["masked"][speed == .5] = last[speed == .5]
        rows[0] = score.compare_seed(1, arms, self.paths)
        self.assertFalse(rows[0]["checks"]["both_speeds"])
        self.assertTrue(score.verdict(rows)["primary_pass"])
        mixed["masked"] = pts[:, 6].clone()
        mixed["free"][0] = torch.nan
        rows[1] = score.compare_seed(2, arms, self.paths)
        self.assertFalse(score.verdict(rows)["primary_pass"])
        with self.assertRaisesRegex(ValueError, "five"):
            score.verdict(rows[:-1])

    def test_explicit_stage_and_pin_guards(self):
        with redirect_stderr(StringIO()):
            for args in (["train"], ["prepare", "--root", "x", "--device", "cpu"],
                         ["score", "--root", "x", "--pin", "x", "--execute-score"]):
                with self.assertRaises(SystemExit):
                    cli.main(args)
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            with self.assertRaisesRegex(ValueError, "new private"):
                cli.prepare(root, self.env)
            v1.save(root/"plan.json", {})
            with self.assertRaisesRegex(ValueError, "SHA mismatch"):
                cli.train_all(root, "0"*64, self.env)
            self.assertFalse((root/"train").exists())

    def test_tiny_public_pipeline_and_tamper_stops(self):
        # One paired seed, four toy updates per arm. No draw, no real split or archived data.
        order = base.schedule(1, 16, 4)
        lock = dict(init=train.initialization_sha(engine.fresh(1)), order=base.schedule_hash(order),
                    mixed=base.schedule_hash(train.indices(order, 1, "mixed")))
        cfg = cli.protocol()
        cfg.update(half_steps=2, budget={a: train.budget(a, 64) for a in train.ARMS})
        groups = dict(train=[0, 1, 2, 3], calibration=[4], evaluation=[5, 6, 7])
        plan = dict(groups=groups, pairs={"1": lock}, protocol=cfg, environment=self.env)
        sample = {"train": self.paths[:16], "calibration": self.paths, "evaluation": self.paths[:8]}
        with (TemporaryDirectory() as tmp, patch.object(cli, "protocol", return_value=cfg),
              patch.object(train, "SEEDS", (1,)), patch.object(base, "EPOCHS", 4),
              patch.object(data, "checked", side_effect=lambda _, split: sample[split]) as read,
              redirect_stdout(StringIO())):
            root = Path(tmp)
            v1.save(root/"plan.json", plan)
            pin = v1.digest(root/"plan.json")
            cli.train_all(root, pin, self.env)
            self.assertEqual([call.args[1] for call in read.call_args_list], ["train", "calibration"])
            frozen = v1.digest(root/"frozen.json")
            runs = v2.read_lock(root/"frozen.json", frozen)["runs"]
            self.assertEqual(runs[0]["midpoint"], runs[1]["midpoint"])
            self.assertNotEqual(runs[0]["weights"], runs[1]["weights"])
            runs[1]["midpoint"]["ema"] = "wrong"
            with self.assertRaisesRegex(ValueError, "midpoint"):
                cli.validate_runs(runs, plan)
            path = root/"probes"/v2.filename(1, "mixed")
            payload = path.read_bytes()
            path.write_bytes(b"changed")
            with self.assertRaisesRegex(ValueError, "changed probe"):
                cli.evaluate_all(root, pin, frozen)
            self.assertFalse((root/"score").exists())
            path.write_bytes(payload)
            cli.evaluate_all(root, pin, frozen)
            manifest = json.loads((root/"score"/"manifest.json").read_text())
            for name, digest in manifest["files"].items():
                self.assertEqual(v1.digest(root/"score"/name), digest)
            self.assertEqual(len(manifest["files"]), 3)
            with self.assertRaises(FileExistsError):
                cli.evaluate_all(root, pin, frozen)
