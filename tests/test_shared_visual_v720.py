# SPDX-FileCopyrightText: 2026 ljm-233
# SPDX-License-Identifier: AGPL-3.0-only
"""Public CPU regression tests, no checkpoint access."""
from copy import deepcopy
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch
import json
from types import SimpleNamespace

try:
    import torch
except ModuleNotFoundError as exc:
    if exc.name != "torch":
        raise
    raise unittest.SkipTest("optional PyTorch not installed") from exc

from experiments import motion_v720 as study
from experiments import motion_v720_run as runner


class NoiseScreen(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        old_threads = torch.get_num_threads()
        cls.addClassCleanup(torch.set_num_threads, old_threads)
        torch.set_num_threads(1)
        cls.case = study.fixture.base(8)
        cls.model = study.v7.engine.fresh(42).eval().requires_grad_(False)

    def test_per_image_median_no_mutation(self):
        x = study.inputs(self.case)["noisy"]
        before = x.clone()
        y = study.correct_last(x)
        self.assertTrue(torch.equal(x, before))
        self.assertTrue(torch.equal(y[:, :-1], x[:, :-1]))
        self.assertTrue(torch.equal(y[:1], study.correct_last(x[:1])))
        self.assertLess(y[:, -1].mean(), x[:, -1].mean())
        self.assertTrue(torch.equal(y[::2, -1], y[1::2, -1]))

    def test_lower_median_even_ties_and_odd_pixels(self):
        for values in ([0., .25, .75, 1.], [.5, .5, .5, 1.], [0., .5, 1.]):
            last = torch.tensor(values).view(1, 1, 1, -1)
            expected = (last - last.median()).clamp(0, 1)
            result = study.correct_last(last.unsqueeze(1))
            self.assertTrue(torch.equal(result[:, -1], expected))

    def test_raw_only(self):
        z = torch.linspace(-2, 3, 32).view(2, 16, 1, 1)
        before = z.clone()
        projected = study.feedback(z)
        self.assertTrue(torch.equal(z, before))
        self.assertTrue(torch.equal(projected[:, 4:], z[:, 4:]))
        self.assertTrue(torch.equal(projected[:, :4], z[:, :4].clamp(0, 1)))

    def test_native_and_intervention_timing(self):
        for x in study.inputs(self.case).values():
            z, h = study.rollout(self.model, x, False)
            self.assertTrue(torch.equal(z, self.model(x, 8)))
            y, memory = study.rollout(self.model, x, True)
            self.assertTrue(torch.equal(z[:, 0], y[:, 0]))
            self.assertTrue(torch.equal(h[:, 0], memory[:, 0]))
            for j in range(1, 8):
                prev = study.feedback(y[:, j-1])
                updated = self.model._update(prev, memory[:, j-1], None)
                self.assertTrue(torch.equal(memory[:, j], updated))
                self.assertTrue(torch.equal(y[:, j], prev+self.model.predict_delta(updated)))
            with self.assertRaises(ValueError):
                study.rollout(self.model, torch.cat((x, x[:, -1:]), 1), False)

    def test_reference_no_future_input_and_rejections(self):
        probe = torch.zeros(1, 12, 32, 32), torch.zeros(16, 12, 5, 5)
        case = dict(self.case)
        del case["future_frames"]
        rows = study.evaluate(self.model, probe, case)
        self.assertEqual(rows["clean"]["scores"]["A"], rows["clean"]["scores"]["B"])
        self.assertEqual(rows["clean"]["scores"]["C"], rows["clean"]["scores"]["D"])
        self.assertEqual(rows["noisy"]["scores"]["A"]["1"], rows["noisy"]["scores"]["C"]["1"])
        self.assertEqual(rows["noisy"]["scores"]["B"]["1"], rows["noisy"]["scores"]["D"]["1"])
        self.assertIsNone(rows["noisy"]["scores"]["A"]["1"]["mae_m"])
        self.assertEqual(rows["clean"]["scores"]["A"]["8"]["hidden_gap"], 0)
        with self.assertRaises(ValueError):
            study.assess(rows)

    def test_nonfinite_abort(self):
        bad = torch.full((16, 12, 5, 5), float("nan"))
        with self.assertRaises(ValueError):
            study.evaluate(self.model, (torch.zeros(1, 12, 32, 32), bad), self.case)

    def test_pair_and_radius(self):
        x = torch.stack(self.case["targets"], 1)
        x[0, 0, 0] += .25
        x[1, 1] = float("nan")
        x[3, 1, 1] += .251
        scores, paired = study.summarize(self.case, x, torch.zeros(8, 8, 5))
        self.assertEqual(scores["1"]["double"], 4)
        self.assertEqual(scores["2"]["double"], 2)
        self.assertEqual(scores["2"]["valid"], 7)
        self.assertIsNone(scores["2"]["mae_m"])
        self.assertEqual(paired[:, 1].tolist(), [False, False, True, True])
        x[2, 0, 0] = float("nan")
        with self.assertRaises(ValueError):
            study.summarize(self.case, x, torch.zeros(8, 8, 5))

    @staticmethod
    def example():
        speed = dict(n=300, hits=160, valid=300)
        row = dict(n=600, pairs=300, double=100, slow=speed, fast=deepcopy(speed))
        x = {s: dict(scores={a: {str(j): deepcopy(row) for j in range(1, 9)}
                             for a in study.ARMS}) for s in ("clean", "noisy")}
        for a in "BD":
            x["noisy"]["scores"][a]["6"]["double"] += 30
        for a in "CD":
            x["clean"]["scores"][a]["8"]["double"] += 15
        return x

    def test_gates(self):
        x = self.example()
        self.assertTrue(all(a["support"] for a in study.assess(x).values()))
        x["noisy"]["scores"]["B"]["6"]["double"] -= 1
        x["clean"]["scores"]["C"]["8"]["double"] -= 1
        x["noisy"]["scores"]["D"]["4"]["fast"]["valid"] -= 4
        self.assertFalse(any(a["support"] for a in study.assess(x).values()))
        x = self.example()
        x["noisy"]["scores"]["B"]["6"]["double"] += 7
        self.assertFalse(study.assess(x)["D"]["support"])
        x["clean"]["scores"]["B"]["6"]["slow"]["hits"] -= 10
        self.assertFalse(study.assess(x)["B"]["support"])

    def test_seed_inventory_and_threshold(self):
        rows = [dict(seed=i, checks=study.assess(self.example())) for i in range(1, 6)]
        rows[0]["checks"]["D"]["support"] = False
        self.assertTrue(study.screen(rows)["D"]["follow_up"])
        rows[1]["checks"]["D"]["support"] = False
        self.assertFalse(study.screen(rows)["D"]["follow_up"])
        with self.assertRaises(ValueError):
            study.screen(rows[:-1]+rows[:1])

    def test_no_overwrite(self):
        with TemporaryDirectory() as tmp:
            path = Path(tmp)/"report.json"
            digest = runner.save(path, {"a": 1})
            self.assertEqual(path.with_suffix(".sha256").read_text(), digest+"  report.json\n")
            with self.assertRaises(FileExistsError):
                runner.save(path, {})

    def test_public_mock_handoff(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            out = root/"result"
            args = SimpleNamespace(out=out, root=root/"unused", pins=root/"unused-pins",
                                   device="cpu", commit="mock")
            with (patch.object(runner.subprocess, "check_output", return_value=b""),
                  patch.object(runner.v7, "protocol", return_value={"commit": "mock"}),
                  patch.object(runner, "self_test", return_value={}),
                  patch.object(study.fixture, "audit", return_value={"pairs": 300}),
                  patch.object(study.fixture, "base", return_value={"n": 600}),
                  patch.object(runner, "archive", return_value=dict.fromkeys(range(1, 6))),
                  patch.object(runner, "deserialize", return_value=(self.model, ())),
                  patch.object(study, "evaluate", return_value=self.example())):
                report = runner.run(args)
                summary = json.loads((out/"summary.json").read_text())
                self.assertEqual(summary["protocol_pin"], report["protocol_sha256"])
                self.assertEqual(len(summary["runs"]), 5)
                self.assertEqual(summary["exploratory_screen"]["D"]["seeds"], 5)
                with self.assertRaises(ValueError):
                    runner.run(args)
