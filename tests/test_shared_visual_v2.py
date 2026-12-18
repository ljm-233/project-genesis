# SPDX-FileCopyrightText: 2026 ljm-233
# SPDX-License-Identifier: AGPL-3.0-only
"""Synthetic V2 contracts. No official split, private artifacts or full budget."""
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

from experiments import motion_v2 as cli
from experiments.motion_v2 import data, score, train, v1


class MotionV2Contracts(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        train.configure("cpu")

    def test_public_domain_and_budget(self):
        self.assertEqual(data.audit()["unique_histories"], 1600)
        self.assertEqual(data.run_order()[:4], [(1, "A"), (1, "B"), (2, "B"), (2, "A")])
        self.assertEqual(data.WINDOWS * data.SIZES["train"] * data.EPOCHS // data.BATCH, 2000)
        with self.assertRaisesRegex(ValueError, "repeated"):
            data.validate_groups(dict(train=[0,1,2,3], calibration=[4], evaluation=[5,6,0]))
        paths = list(data.family(32, 32))
        self.assertNotEqual(data.ordered_hash(paths), data.ordered_hash(paths[::-1]))
        self.assertEqual(data.ordered_hash(list(data.family(8, 8))),
                         v1.data.audit({"test": [0]})["splits"]["test"]["ordered_frames_sha256"])

    def test_gradients_without_optimizer(self):
        with patch.object(torch.optim, "AdamW", side_effect=AssertionError("unexpected optimizer")):
            self.assertEqual(train.preflight("cpu")["optimizer_updates"], 0)
        x = train.clips(list(data.family(32, 32))[:16])
        model = train.fresh(9)
        obj = v1.VisualObjective(model)
        loss = train.training_loss(model, obj, x, "A")
        x[:, 3] = float("nan")
        torch.testing.assert_close(loss, train.training_loss(model, obj, x, "A"), rtol=0, atol=0)

    def test_readout_identity_rejections_and_missing_data(self):
        model = train.fresh(1).eval().requires_grad_(False)
        probe = score.calibrate(model, list(data.family(8, 8)))
        torch.testing.assert_close(probe, v1.calibrate(model, [0]), atol=0, rtol=0)
        z = torch.zeros(5,16,32,32)
        bg = torch.zeros(1,12,1,1)
        bank = torch.zeros(16,12,5,5)
        bank[:,0,2,2] = torch.arange(1,17)
        z[0,4,15,15] = 1.
        z[1,4,15,15] = .25
        z[2,4,15,15:17] = 1.
        z[3,4,0,0] = 1.
        z[4,4,15,15] = float("nan")
        xy = v1.decode(z, (bg,bank))
        flags = score.diagnostics(z, (bg,bank), xy, torch.zeros_like(z))
        for idx, key in enumerate(("nonpositive","tie","outside","learned_nonfinite"), start=1):
            self.assertTrue(flags["reject_"+key][idx])
        report = score.position(xy, torch.zeros_like(xy))
        self.assertEqual(report["valid"], 1)
        self.assertNotIn("mae_m", report)

    def test_diagnostic_matches_v1_on_same_geometry(self):
        model = train.fresh(3).eval().requires_grad_(False)
        probe = v1.calibrate(model, [0])
        original, _ = v1.evaluate(model, probe, [1], 5)
        rows, outputs = score.evaluate(model, probe, list(data.family(24, 8)))
        self.assertEqual(len(rows), 5)
        for a,b in zip(original, rows, strict=True):
            self.assertEqual(a["passed"], b["passed"])
            self.assertTrue(b["controls_ok"])
            for arm in score.ARMS:
                self.assertEqual(a[arm]["invalid"], b[arm]["invalid"])
                if not a[arm]["invalid"]:
                    self.assertAlmostEqual(a[arm]["mae_m"], b[arm]["mae_m"], places=5)
            for speed in ("0.5","1.0"):
                r = b["by_speed"][speed]
                self.assertEqual(sum(n for k,n in r.items() if k.startswith("reject_")) + r["valid"], 100)
        self.assertEqual(outputs["ES"].shape, (200,2))
        self.assertIn("ES_diagnostic_only", rows[1])
        self.assertNotIn("ES_diagnostic_only", rows[0])

    def test_explicit_execution_required(self):
        with self.assertRaisesRegex(ValueError, "outside the project"):
            cli.prepare(Path(cli.__file__).parent / "forbidden-v2-output", {})
        for args in (["train","--device","cpu"], ["score","--frozen-pin","test"]):
            with redirect_stderr(StringIO()), self.assertRaises(SystemExit):
                cli.main(args + ["--pin","test","--root","unused"])
        with patch.object(train.torch.cuda, "is_available", return_value=False):
            with self.assertRaisesRegex(ValueError, "CUDA unavailable"):
                train.configure("cuda")

    def test_private_pipeline_on_reduced_public_fixture(self):
        # Three synthetic anchors outside the official family set; 2 updates per arm/run.
        fixture = dict(train=[0], calibration=[1], evaluation=[2])
        def paths(ids):
            all_paths = list(data.family(*data.ANCHORS[ids[0]]))
            return all_paths[:(16, 200, 40)[ids[0]]]

        with (TemporaryDirectory() as tmp, redirect_stdout(StringIO()),
              patch.object(data, "ANCHORS", ((12,12),(28,28),(44,44))),
              patch.object(data, "SIZES", dict(train=1, calibration=1, evaluation=1)),
              patch.object(data, "EPOCHS", 2), patch.object(data, "WINDOWS", 16),
              patch.object(data, "paths_for", side_effect=paths),
              patch.object(data, "draw_groups", return_value=fixture),
              patch.object(data, "audit", return_value={"test_only": True})):
            root = Path(tmp)/"fixture"
            env = train.configure("cpu")
            cli.prepare(root, env)
            pin = v1.digest(root/"plan.json")
            with self.assertRaisesRegex(ValueError, "SHA mismatch"):
                cli.train_all(root, "bad", env)
            with self.assertRaisesRegex(ValueError, "new private directory"):
                cli.prepare(root, env)
            with patch.object(data, "checked_paths", wraps=data.checked_paths) as checked:
                cli.train_all(root, pin, env)
                self.assertEqual([call.args[1] for call in checked.call_args_list], ["train","calibration"])
            frozen_pin = v1.digest(root/"frozen.json")
            plan = cli.read_plan(root, pin)
            runs = cli.verify_frozen(root, pin, frozen_pin, plan)["runs"]
            self.assertEqual(len(runs), 10)
            for a,b in zip(runs[::2], runs[1::2], strict=True):
                self.assertEqual(a["init"], b["init"])
                self.assertEqual(a["order"], b["order"])
                self.assertEqual(a["steps"], 2)
                self.assertEqual({a["target_frames"], b["target_frames"]}, {32,64})
                self.assertNotEqual(a["weights"], b["weights"])
            with self.assertRaisesRegex(ValueError, "SHA mismatch"):
                cli.evaluate_all(root, pin, "bad")
            for filename in ("train/2-B.pt","probes/5-A.pt"):
                path = root/filename
                original = path.read_bytes()
                path.write_bytes(b"corrupt synthetic fixture")
                with self.assertRaisesRegex(ValueError, "changed"):
                    cli.evaluate_all(root, pin, frozen_pin)
                self.assertFalse((root/"score").exists())
                path.write_bytes(original)
            cli.evaluate_all(root, pin, frozen_pin)
            report = json.loads((root/"score/report.json").read_text())
            self.assertEqual(len(report["pairs"]), 5)
            handoff = json.loads((root/"score/handoff.json").read_text())
            self.assertEqual(handoff["verdict"], report["verdict"])
            self.assertEqual(len(handoff["runs"]), 10)
            for private in (pin, frozen_pin, runs[0]["weights"], runs[0]["probe"], str(root)):
                self.assertNotIn(private, json.dumps(handoff))
            with self.assertRaises(FileExistsError):
                cli.evaluate_all(root, pin, frozen_pin)


class Gates(unittest.TestCase):
    def arms(self):
        a = [dict(step=h, complete=True, controls_ok=True, passed=True,
                  model=dict(pairs=.99, same_early_rate=.99, mae_m=0.,
                             per_speed={"0.5":.35, "1.0":.20})) for h in range(1,6)]
        a[1]["passed"] = False
        a[4]["model"]["mae_m"] = 1.
        b = deepcopy(a)
        b[0]["model"].update(pairs=.98, same_early_rate=.98, mae_m=.01)
        b[1]["model"]["per_speed"] = {"0.5":.25, "1.0":.23}
        b[1]["passed"] = True
        b[4]["model"]["mae_m"] = .8
        return a, b

    def test_gain_does_not_prove_stability(self):
        a, b = self.arms()
        b[2]["passed"] = False
        pair = score.pair_decision(a, b)
        self.assertTrue(pair["first_retained"] and pair["second_win"])
        result = score.verdict([pair]*5)
        self.assertTrue(result["paired_benefit"])
        self.assertFalse(result["stable"]["B"])
        b[0]["model"]["mae_m"] = .0101
        self.assertFalse(score.pair_decision(a, b)["first_retained"])

    def test_no_seed_selection_or_partial_means(self):
        a, b = self.arms()
        good = score.pair_decision(a, b)
        b[1]["model"]["per_speed"]["1.0"] = .2301
        bad = score.pair_decision(a, b)
        self.assertTrue(score.verdict([good]*4+[bad])["second_pass"])
        self.assertFalse(score.verdict([good]*3+[bad]*2)["second_pass"])
        b[4].update(complete=False, passed=False)
        result = score.verdict([good]*4+[score.pair_decision(a, b)])
        self.assertNotIn("fifth_mean_B_m", result)
        self.assertFalse(result["paired_benefit"])
        with self.assertRaises(ValueError):
            score.verdict([good]*4)
