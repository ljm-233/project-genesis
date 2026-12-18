# SPDX-FileCopyrightText: 2026 ljm-233
# SPDX-License-Identifier: AGPL-3.0-only
"""Only disposable synthetic controls and simulated manifests; never open a V4 split."""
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

from experiments import motion_v41 as cli
from experiments.motion_v41 import metrics, ro, v1, v4


class PublicDiagnostics(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        v4.engine.configure("cpu")
        cls.paths = ro.public_set()
        cls.model = v4.engine.fresh(3).eval().requires_grad_(False)
        cls.probe = v4.v2.score.calibrate(cls.model, list(v4.base.family(8, 8)))
        cls.cal = ro.calibrate(cls.model)

    def test_public_only_and_no_optimization(self):
        self.assertEqual(len(self.paths), 200)
        with (patch.object(torch.optim, "AdamW", side_effect=AssertionError),
              patch.object(cli, "read_artifacts", side_effect=AssertionError),
              patch.object(v4.data, "checked_paths", side_effect=AssertionError),
              patch.object(v4.base, "draw_groups", side_effect=AssertionError),
              redirect_stdout(StringIO()) as stream):
            cli.main([])
        result = json.loads(stream.getvalue())
        self.assertEqual(result["optimizer_updates"], 0)
        self.assertEqual(result["archive_reads"], 0)
        self.assertLess(result["off_grid"]["max_m"], .125)
        with redirect_stderr(StringIO()), self.assertRaises(SystemExit):
            cli.main(["diagnose", "--root", ".", "--plan-pin", "a", "--frozen-pin", "b", "--out", "x"])

    def test_position_and_independence_from_pixel_channels(self):
        pts = ro.controls()
        truth = torch.tensor(pts, dtype=torch.double)/4
        z = self.model.encode_frame(ro.pictures(pts))
        xy, confidence = ro.continuous(z, self.cal)
        self.assertLess(metrics.check_real(xy, truth)["max_m"], .125)
        self.assertTrue((confidence > .8).all())
        self.assertTrue((xy != ro.half_grid(xy)).any())
        z[:, :4] = float("nan")
        torch.testing.assert_close(ro.continuous(z, self.cal)[0], xy, atol=0, rtol=0)
        with self.assertRaisesRegex(ValueError, "control failed"):
            metrics.check_real(xy+1, truth)

    def test_attenuation_control_and_degenerate_maps(self):
        z = self.model.encode_frame(v1.images([(72, 56), (73, 55)]))
        original, scores = ro.original(z, self.probe)
        torch.testing.assert_close(original, v1.decode(z, self.probe).double())
        self.assertTrue((scores["margin"] > 0).all())
        bg = self.cal[0]
        faint = z.clone()
        faint[:, 4:] = bg+.1*(z[:, 4:]-bg)
        faded, failure = ro.original(faint, self.probe)
        self.assertTrue(faded.isnan().all() and failure["nonpositive"].all())
        estimate, _ = ro.continuous(faint, self.cal)
        self.assertLess(ro.norm(estimate-original).max(), .125)
        features = ro.feature_stats(faint, z, bg)
        for k, value in (("gain_on_truth", .1), ("norm_ratio", .1), ("cosine_to_truth", 1.)):
            torch.testing.assert_close(features[k], torch.full_like(features[k], value))
        faint[0, 4:] = bg[0]
        faint[1, 4:] = float("nan")
        self.assertTrue(ro.continuous(faint, self.cal)[0].isnan().all())
        self.assertIsNone(metrics.describe(torch.tensor([1., float("nan")])))

    def test_gain_intervention_and_rejection_denominator(self):
        z = self.model.encode_frame(v1.images([(72, 56), (73, 55)]))
        truth = v1.decode(z, self.probe).double()
        bg, _ = self.probe
        z[:, 4:] = bg+.4*(z[:, 4:]-bg)
        z[1, 4:] = bg[0]
        copy = z.clone()
        rejected = ~v1.decode(z, self.probe).isfinite().all(1)
        self.assertEqual(int(rejected.sum()), 2)
        intervention = ro.doubled(z, self.probe)
        torch.testing.assert_close(z, copy, atol=0, rtol=0)
        row = metrics.conditional_distance(intervention, truth, rejected)
        self.assertEqual((row["n"], row["valid"], row["confirmed_within_025m"]), (2, 1, 1))
        self.assertNotIn("mae_m", row)

    def test_rounding_and_gap(self):
        # A smooth .8 m step can alternate between half-grid bins.
        start = torch.zeros(1, 2, dtype=torch.double)
        velocity = torch.tensor([[1., 0.]], dtype=torch.double)
        xy = velocity[:, None]*torch.arange(1, 6, dtype=torch.double)[None, :, None]*.8
        delta, _ = metrics.steps(xy, start, velocity)
        raw = metrics.step_changes(delta, velocity, False)
        self.assertLess(raw[1]["mean_change_m"], 1e-12)
        grid, _ = metrics.steps(ro.half_grid(xy), start, velocity)
        self.assertEqual(metrics.step_changes(grid, velocity, True)[1]["switches"], 1)
        xy[:, 1] = float("nan")
        delta, e = metrics.steps(xy, start, velocity)
        self.assertEqual(e.isnan().tolist(), [[False, True, True, False, False]])
        self.assertNotIn("forward_m", metrics.step_metrics(delta[:, 2], e[:, 2], velocity))
        self.assertIsNone(metrics.step_changes(delta, velocity, True)[1]["switch_rate"])

    def test_no_future_in_rollout_and_no_state_mutation(self):
        history = []
        before = {k: v.clone() for k, v in self.model.state_dict().items()}
        hook = self.model.register_forward_pre_hook(lambda mod, args: history.append(args[0].clone()))
        try:
            r = metrics.diagnose(self.model, self.probe, self.paths[:16])
        finally:
            hook.remove()
        self.assertEqual(len(history), 1)
        x = v1.images(p for path in self.paths[:16] for p in path[:2]).view(16, 2, 1, 64, 64)
        torch.testing.assert_close(history[0], x, atol=0, rtol=0)
        torch.testing.assert_close(before, self.model.state_dict(), atol=0, rtol=0)
        self.assertEqual(r["by_speed"]["0.5"]["five_steps"]["continuous"]["n"], 8)
        self.assertEqual(len(r["by_speed"]["1.0"]["edges"]["original"]), 4)
        json.dumps(r, allow_nan=False)

    def fixture(self, root):
        (root/"train").mkdir()
        (root/"probes").mkdir()
        cfg, _ = cli.protocol()
        rows = []
        for seed, arm in v4.train.runs():
            name = v4.v2.filename(seed, arm)
            torch.save(self.model.state_dict(), root/"train"/name)
            torch.save(self.probe, root/"probes"/name)
            rows.append(dict(seed=seed, arm=arm, init=str(seed), order=str(seed), midpoint={"mock": seed},
                             phases=[dict(weights=w, steps=1000) for w in cfg["weights"][arm]],
                             weights=v1.digest(root/"train"/name), probe=v1.digest(root/"probes"/name),
                             **cfg["budget"][arm]))
        v1.save(root/"frozen.json", dict(plan_pin="a"*64, runs=rows))
        return "a"*64, v1.digest(root/"frozen.json")

    def test_all_30_hashes_before_inference(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)/"fixture"
            root.mkdir()
            pin, frozen = self.fixture(root)
            out = root.parent/"out.json"
            with patch.object(metrics, "diagnose", side_effect=AssertionError):
                with self.assertRaisesRegex(ValueError, "wrong original"):
                    cli.run(root, "b"*64, frozen, out)
                with self.assertRaisesRegex(ValueError, "SHA mismatch"):
                    cli.run(root, pin, "wrong", out)
                with self.assertRaisesRegex(ValueError, "outside"):
                    cli.run(root, pin, frozen, root/"forbidden.json")
                for file in ("probes/5-A.pt", "train/5-D.pt"):
                    path = root/file
                    buf = path.read_bytes()
                    path.write_bytes(b"changed")
                    with self.assertRaisesRegex(ValueError, "changed"):
                        cli.run(root, pin, frozen, out)
                    path.write_bytes(buf)
                self.assertFalse(out.exists())

    def test_mock_archive_without_plan_or_score(self):
        with TemporaryDirectory() as tmp, redirect_stdout(StringIO()):
            root = Path(tmp)/"fixture"
            root.mkdir()
            pin, frozen = self.fixture(root)
            out = root.parent/"out.json"
            with (patch.object(ro, "public_set", return_value=self.paths[:8]),
                  patch.object(v4, "evaluate_all", side_effect=AssertionError),
                  patch.object(v4, "train_all", side_effect=AssertionError)):
                cli.run(root, pin, frozen, out)
                with self.assertRaisesRegex(ValueError, "new summary"):
                    cli.run(root, pin, frozen, out)
            text = out.read_text()
            report = json.loads(text)
            self.assertEqual(len(report["comparison"]), 15)
            self.assertEqual([(r["seed"], r["arm"]) for r in report["runs"]], sorted(v4.train.runs()))
            self.assertNotIn(pin, text)
            self.assertNotIn(frozen, text)
            self.assertNotIn(str(root), text)
            self.assertEqual({p.name for p in root.iterdir()}, {"frozen.json", "train", "probes"})
