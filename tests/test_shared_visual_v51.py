# SPDX-FileCopyrightText: 2026 ljm-233
# SPDX-License-Identifier: AGPL-3.0-only
"""No private inputs, split draws or optimizer steps."""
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

from experiments import motion_v51 as cli
from experiments.motion_v51 import state, v5


class StateDiagnostics(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        v5.engine.configure("cpu")
        cls.paths = state.fixture()
        cls.model = cli.fresh(1)
        cls.probe = v5.v2.score.calibrate(cls.model, list(v5.base.family(8, 8)))

    def test_default_cannot_draw_train_or_read(self):
        with (patch.object(cli, "read_artifacts", side_effect=AssertionError),
              patch.object(v5.base, "draw_groups", side_effect=AssertionError),
              patch.object(torch.optim, "AdamW", side_effect=AssertionError),
              redirect_stdout(StringIO()) as stream):
            cli.main([])
        self.assertTrue(json.loads(stream.getvalue())["t0_control"])
        with redirect_stderr(StringIO()), self.assertRaises(SystemExit):
            cli.main(["diagnose", "--root", ".", "--out", "x", "--plan-pin", "p",
                      "--manifest-pin", "m", "--frozen-pin", "f", "--handoff-pin", "h"])

    def test_matched_cuts_and_support(self):
        for t in state.TIMES:
            controls = state.matched(self.paths, t)
            self.assertEqual(len({p[:2] for p in controls}), 200)
            for i, path in enumerate(controls):
                self.assertEqual(len(path), t+2)
                self.assertEqual(path[-1], self.paths[i-i%8][1])
                for a, b in zip(path, path[1:]):
                    self.assertEqual((b[0]-a[0], b[1]-a[1]), state.VELOCITIES[i%8])
                self.assertTrue(all(max(abs(x-72), abs(y-56)) <= 14 for x, y in path))

    def test_pair_denominators_and_constant_offsets(self):
        x = torch.arange(8.).view(8, 1, 1, 1)
        for y, field in ((x+100, "aligned"), (-x, "reversed"), (x*0, "degenerate")):
            rows = state.pair_report([state.contrast(x, y)])
            for k, pairs in state.PAIRS.items():
                self.assertEqual(rows[k][field], len(pairs))
                if field == "degenerate":
                    self.assertIsNone(rows[k]["cosine"])
        self.assertEqual(rows["opposite_slow"]["free_rms"], 1.)
        self.assertEqual(rows["same_direction_different_speed"]["free_rms"], 4.)

    def test_unmodified_forward_and_cleanup(self):
        x = state.frames(self.paths[:8], 2)
        before = {k: v.clone() for k, v in self.model.state_dict().items()}
        calls = []
        handle = self.model.register_forward_pre_hook(lambda m, args: calls.append(args[0].clone()))
        try:
            pred, states, records = state.trace(self.model, x, lambda: state.frames(self.paths[:8], 7))
        finally:
            handle.remove()
        self.assertEqual(len(calls), 1)
        self.assertTrue(torch.equal(calls[0], x))
        self.assertTrue(torch.equal(pred, self.model(x, horizon=5)))
        torch.testing.assert_close(before, self.model.state_dict(), atol=0, rtol=0)
        for seq, rec in zip(states, records):
            for t in range(1, 6):
                torch.testing.assert_close(state.rms(seq[t]-seq[t-1]), rec["update_rms"][:, t])
        with self.assertRaises(ValueError):
            state.free(self.model, state.frames(self.paths[:8], 3), 3)
        with self.assertRaises(RuntimeError):
            state.instrument(self.model, lambda: self.fail_hook())
        self.assertFalse(self.model.transition._forward_hooks)

    def fail_hook(self):
        raise RuntimeError("test")

    def test_gate_extremes_and_blank(self):
        model = cli.fresh(2)
        model.transition.weight.zero_()
        model.transition.bias.fill_(10.)
        x = torch.zeros(8, 7, 1, 64, 64)
        _, (free, teacher), (a, b) = state.trace(model, x[:, :2], lambda: x)
        self.assertTrue((a["candidate_saturated"] == 1).all())
        self.assertTrue((b["gate_high"] == 1).all())
        self.assertTrue((a["gate_low"] == 0).all())
        torch.testing.assert_close(free, teacher, atol=0, rtol=0)

    def test_reference_mismatch(self):
        paths = self.paths[:8]
        with patch.object(state.train, "family", return_value=paths):
            ref = v5.score.public_states(self.model)
        ref["1.0"]["teacher_rms"][4] += .0001
        with self.assertRaisesRegex(ValueError, "replay mismatch"):
            state.diagnose(self.model, None, paths, ref)

    def archive(self, root):
        for name in ("train", "probes", "score"):
            (root/name).mkdir(parents=True)
        cfg, _ = cli.protocol()
        locks = v5.v2.pair_locks()
        rows, reports = [], []
        reference = v5.score.public_states(self.model)
        for seed, arm in state.train.runs():
            name = v5.v2.filename(seed, arm)
            torch.save(self.model.state_dict(), root/"train"/name)
            torch.save(self.probe, root/"probes"/name)
            phases = [dict(steps=1000, weights=w) for w in cfg["weights"][arm]]
            if arm == "E":
                phases[1]["state_weight"] = cfg["state_weight"]
            rows.append(dict(seed=seed, arm=arm, **locks[str(seed)], **cfg["budget"][arm],
                             midpoint={"mock": seed}, phases=phases,
                             weights=v5.v1.digest(root/"train"/name), probe=v5.v1.digest(root/"probes"/name)))
            reports.append(dict(seed=seed, arm=arm, public_states=reference))
        pin = "e"*64
        v5.v1.save(root/"frozen.json", dict(plan_pin=pin, runs=rows))
        frozen = v5.v1.digest(root/"frozen.json")
        v5.v1.save(root/"score"/"handoff.json", dict(commit=cli.BASE, primary="E_vs_D",
                   state_weight=cfg["state_weight"], rules=cfg["rules"], runs=reports))
        handoff = v5.v1.digest(root/"score"/"handoff.json")
        files = {v5.v2.filename(*k): "not opened" for k in v5.train.runs()}
        files["handoff.json"] = handoff
        v5.v1.save(root/"score"/"manifest.json", dict(plan_pin=pin, frozen_pin=frozen, files=files))
        return dict(plan_pin=pin, frozen_pin=frozen, handoff_pin=handoff,
                    manifest_pin=v5.v1.digest(root/"score"/"manifest.json"))

    def test_archive_without_plan_exam_or_predictions(self):
        paths = self.paths[:8]
        with (TemporaryDirectory() as tmp, redirect_stdout(StringIO()),
              patch.object(state, "fixture", return_value=paths),
              patch.object(state.train, "family", return_value=paths),
              patch.object(v5, "evaluate_all", side_effect=AssertionError),
              patch.object(v5, "train_all", side_effect=AssertionError)):
            root = Path(tmp)/"archive"
            pins = self.archive(root)
            out = root.parent/"out.json"
            with patch.object(cli, "deserialize", side_effect=AssertionError):
                for key in pins:
                    with self.assertRaises(ValueError):
                        cli.run(root, out, **{**pins, key: "wrong"})
                for name in ("train/5-E.pt", "probes/5-E.pt"):
                    path = root/name
                    raw = path.read_bytes()
                    path.write_bytes(b"damaged")
                    with self.assertRaisesRegex(ValueError, "SHA mismatch"):
                        cli.run(root, out, **pins)
                    path.write_bytes(raw)
                with self.assertRaisesRegex(ValueError, "outside"):
                    cli.run(root, root/"private.json", **pins)
                self.assertFalse(out.exists())
            cli.run(root, out, **pins)
            with self.assertRaisesRegex(ValueError, "outside"):
                cli.run(root, out, **pins)
            text = out.read_text()
            self.assertTrue(all(pin not in text for pin in pins.values()))
            self.assertNotIn(str(root), text)
            rows = json.loads(text)["runs"]
            self.assertEqual(len(rows), 15)
            self.assertNotIn("valid", rows[0]["by_speed"]["0.5"])
            self.assertEqual(len(rows[1]["by_speed"]["0.5"]["valid"]), 5)
