# SPDX-FileCopyrightText: 2026 ljm-233
# SPDX-License-Identifier: AGPL-3.0-only
"""Public-only crossover tests. No private plans, trained weights or archived predictions."""
from contextlib import redirect_stdout, redirect_stderr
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

from experiments import motion_v621 as cli
from experiments.motion_v621 import old, study, v61


class OcclusionTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        v61.engine.configure("cpu")
        cls.model = v61.engine.fresh(1).eval().requires_grad_(False)
        cls.probe = v61.v2.score.calibrate(cls.model, list(v61.base.family(16, 16)))
        cls.full = old.state.fixture()
        cls.x, cls.visible, cls.last, cls.target = [v[:8].clone() for v in cls.full]

    def test_native_rollouts_and_independent_residuals(self):
        for k in (4, 6):
            x = self.x[:, -k:]
            p = study.cross(self.model, x)
            a = self.model(x, horizon=1)[:, 0]
            free = self.model(x[:, :-1], horizon=2)
            mask = self.model.encode_frame(x[:, -1])
            self.assertTrue(torch.equal(p["A"], a))
            self.assertTrue(torch.equal(p["P0"], free[:, 0]))
            self.assertTrue(torch.equal(p["D"], free[:, 1]))
            torch.testing.assert_close(p["B"]-free[:, 0], a-mask, atol=1e-6, rtol=0)
            torch.testing.assert_close(p["C"]-mask, free[:, 1]-free[:, 0], atol=1e-6, rtol=0)
            self.assertFalse(torch.equal(p["B"], p["C"]))

    def test_suffix_and_no_visible_frame_dependency(self):
        masked, last, target = cli.fixture()
        with patch.object(old.state, "fixture", return_value=(
                self.full[0], torch.full_like(self.full[1], torch.nan), last, target)):
            self.assertTrue(torch.equal(masked, cli.fixture()[0]))
        p = study.cross(self.model, self.x[:, -2:])
        self.assertTrue(all(torch.equal(v, old.state.partner(v)) for v in p.values()))
        bad = self.x.clone()
        bad[:, -1] = self.visible
        with self.assertRaisesRegex(ValueError, "suffix"):
            study.cross(self.model, bad)
        with self.assertRaisesRegex(ValueError, "paired"):
            study.cross(self.model, self.x[:3])

    def test_batch_permutation_and_frozen_parameters(self):
        before = {k: v.clone() for k, v in self.model.state_dict().items()}
        order = [4, 5, 2, 3, 6, 7, 0, 1]
        a = study.cross(self.model, self.x)
        b = study.cross(self.model, self.x[order])
        for key, val in a.items():
            self.assertTrue(torch.equal(val[order], b[key]))
        self.assertTrue(all(torch.equal(v, before[k]) for k, v in self.model.state_dict().items()))
        with self.assertRaisesRegex(ValueError, "freeze"):
            study.diagnose(v61.engine.fresh(1), self.probe, cli.fixture(), "F6")

    def test_paired_counts_and_missingness(self):
        a, b = self.target.clone(), self.target.clone()
        a[:2] = self.last[:2]
        a[2:4] = torch.nan
        b[4:6] = self.last[4:6]
        b[6] = torch.nan
        midpoint = (self.last+self.target)/2
        r = study.summarize(dict(A=a, B=b, C=self.last, D=self.target, P0=midpoint),
                            self.last, self.target)
        self.assertEqual(r["P0"]["both_hit"], 4)
        self.assertEqual(r["A"]["rejected"], 2)
        self.assertIsNone(r["location"]["A"]["mae_m"])
        self.assertEqual(r["location"]["D"]["p95_m"], 0)
        self.assertEqual(r["changes"]["BA"], dict(net=0, gained=2, lost=2, shared_both_valid=2,
                         gained_shared=1, lost_shared=1, gained_recovered=1, lost_rejected=1,
                         coverage_delta=0))
        self.assertEqual(r["changes"]["DA"]["net"], 2)
        self.assertEqual(r["interaction_pairs"], 4)

    def test_screen_requires_both_speeds_and_coverage_in_same_seed(self):
        def group(gain):
            return dict(changes={c: dict(net=gain, coverage_delta=0) for c in study.CONTRASTS})
        runs = [dict(seed=s, arm=a, overall=group(10), by_speed={"0.5": group(3), "1.0": group(7)})
                for s, a in v61.train.runs()]
        main = [r for r in runs if r["arm"] == "F6"]
        main[0]["by_speed"]["0.5"]["changes"]["BA"]["net"] = 2
        self.assertTrue(study.screen(runs)["BA"]["supported"])
        main[1]["overall"]["changes"]["BA"]["coverage_delta"] = -1
        self.assertFalse(study.screen(runs)["BA"]["supported"])
        self.assertTrue(study.screen(runs)["CA"]["supported"])
        with self.assertRaises(ValueError):
            study.screen(runs[:-1])

    def test_cli_gates_and_reference_pin(self):
        with (patch.object(old, "read_artifacts", side_effect=AssertionError),
              patch.object(cli, "self_test", return_value={}) as check, redirect_stdout(StringIO())):
            cli.main([])
            check.assert_called_once()
        with redirect_stderr(StringIO()), self.assertRaises(SystemExit):
            cli.main(["diagnose"])
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            ref = root/"summary.json"
            ref.write_text("{}")
            with self.assertRaisesRegex(ValueError, "new external"):
                cli.run(root, ref, root/"out")
            with self.assertRaisesRegex(ValueError, "SHA mismatch"):
                cli.reference(ref)

    def test_public_replay_and_aggregate_only(self):
        sample = self.x, self.last, self.target
        data = self.x, self.visible, self.last, self.target
        controls = {arm: old.state.diagnose(self.model, self.probe, data, arm)
                    for arm in v61.data.LENGTH}
        refs = [dict(seed=s, arm=a, **controls[a]) for s, a in v61.train.runs()]
        with (TemporaryDirectory() as tmp, patch.object(cli, "fixture", return_value=sample),
              patch.object(cli, "reference", return_value=refs),
              patch.object(old, "read_artifacts", return_value=dict.fromkeys(v61.train.runs())),
              patch.object(old, "deserialize", return_value=(self.model, self.probe)),
              redirect_stdout(StringIO())):
            root = Path(tmp)/"checkpoints"
            prior = Path(tmp)/"previous"/"summary.json"
            out = Path(tmp)/"summary.json"
            cli.run(root, prior, out)
            result = json.loads(out.read_text())
            self.assertEqual((result["verified_pairs"], result["matched_replay_groups"]), (15, 45))
            self.assertEqual(result["optimizer_updates"], 0)
            self.assertNotIn("predictions", result)
            with self.assertRaisesRegex(ValueError, "new external"):
                cli.run(root, prior, out)
            refs[0]["by_speed"]["1.0"]["keep"]["hits"] += 1
            with self.assertRaisesRegex(ValueError, "replay mismatch"):
                cli.run(root, prior, out.with_suffix(".new"))
            self.assertFalse(out.with_suffix(".new").exists())
