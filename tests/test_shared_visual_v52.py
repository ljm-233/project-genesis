# SPDX-FileCopyrightText: 2026 ljm-233
# SPDX-License-Identifier: AGPL-3.0-only
"""Only public synthetic paths and disposable, simulated archive data."""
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

from experiments import motion_v52 as cli
from experiments.motion_v52 import blank, previous, v5


class BlankControls(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        v5.engine.configure("cpu")
        cls.model = previous.fresh(1)
        cls.paths = previous.state.fixture()[:8]
        cls.past = previous.state.frames(cls.paths, 2)
        cls.probe = v5.v2.score.calibrate(cls.model, list(v5.base.family(8, 8)))
        cls.bank, cls.scales = blank.reference_bank(cls.model, cls.past)

    def test_default_no_private_inputs(self):
        with (patch.object(previous, "read_artifacts", side_effect=AssertionError),
              patch.object(cli, "read_reference", side_effect=AssertionError),
              patch.object(torch.optim, "AdamW", side_effect=AssertionError),
              redirect_stdout(StringIO()) as stream):
            cli.main([])
        result = json.loads(stream.getvalue())
        self.assertEqual((result["archive_reads"], result["optimizer_updates"]), (0, 0))
        with redirect_stderr(StringIO()), self.assertRaises(SystemExit):
            cli.main(["diagnose", "--root", ".", "--out", "x", "--reference", "y",
                      "--plan-pin", "a", "--frozen-pin", "b", "--manifest-pin", "c",
                      "--handoff-pin", "d", "--reference-pin", "e"])

    def test_balanced_derangements(self):
        for order in blank.WRONG:
            self.assertEqual(sorted(order), list(range(5)))
        for t in blank.MATCH:
            self.assertEqual({o[t] for o in blank.WRONG}, set(blank.MATCH)-{t})

    def test_affine_bias_and_zero_input(self):
        head = self.model.predict_delta
        bias = head.bias.view(1, -1, 1, 1)
        for h, delta in self.bank:
            hidden = blank.increment(head, h, "hidden", (h, delta))
            centered = blank.increment(head, h, "delta", (h, delta))
            torch.testing.assert_close(hidden, bias.expand_as(hidden))
            self.assertEqual(centered.abs().max().item(), 0.)
            torch.testing.assert_close(blank.increment(head, h, "bias_only", None), delta-bias)

    def test_single_cuts_and_independent_rollouts(self):
        before = {k: v.clone() for k, v in self.model.state_dict().items()}
        x = self.past.clone()
        with self.assertRaises(ValueError):
            list(blank.paths_and_controls(self.model, x[:, :1], self.bank))
        raw, states = previous.state.free(self.model, x, 5)
        outputs = {k: y for k, y, _ in blank.paths_and_controls(self.model, x, self.bank)}
        self.assertEqual(len(outputs), 23)
        self.assertTrue(torch.equal(outputs["original"], raw))
        for t in range(1, 5):
            expected = raw[:, t-1]+(self.model.predict_delta(states[t])-self.bank[t][1])
            self.assertTrue(torch.equal(outputs["single", "delta"][:, t], expected))
        # Changing only the first blank cannot affect later independent cuts.
        altered = list(self.bank)
        altered[0] = self.bank[1]
        args = (self.model, self.model.encode_frame(x[:, 1]), raw, states, altered, "delta", blank.MATCH)
        single, rolling = [blank.branch(*args, flag) for flag in (False, True)]
        self.assertTrue(torch.equal(single[:, 1:], outputs["single", "delta"][:, 1:]))
        self.assertFalse(torch.equal(rolling[:, 1:], outputs["continuous", "delta"][:, 1:]))
        self.assertTrue(torch.equal(x, self.past))
        torch.testing.assert_close(before, self.model.state_dict(), atol=0, rtol=0)

    def test_missing_and_motion_origin(self):
        xy = torch.tensor(self.paths, dtype=torch.double)[:, 2:]/2
        values = {"original": xy}
        for mode in blank.MODES:
            for kind in ("bias_only", *blank.KINDS):
                for j in range(5):
                    values[mode, kind if not j else f"{kind}_wrong{j}"] = xy.clone()
            values[mode, "delta"][0, 0] = float("nan")
        report = blank.summarize(values, self.paths, None)["0.5"]
        self.assertNotIn("mae_m", report[0]["single"]["delta"])
        self.assertEqual(report[0]["single"]["delta"]["vs_original"]["lost_answer"], 1)
        self.assertEqual(report[1]["single"]["delta"]["motion"]["valid"], 4)
        self.assertEqual(report[1]["continuous"]["delta"]["motion"]["valid"], 3)
        self.assertNotIn("forward_m", report[1]["continuous"]["delta"]["motion"])
        self.assertEqual(report[0]["single"]["delta"]["wrong_time"]["hit_gain_vs_mean"], -1)

    def test_frozen_public_replay_and_bad_reference(self):
        with patch.object(previous.state.train, "family", return_value=self.paths):
            stats = v5.score.public_states(self.model)
        old = previous.state.diagnose(self.model, self.probe, self.paths, stats)
        self.assertEqual(old["blank"]["free"]["state_rms"][:5], self.scales)
        values, _, _ = blank.decode(self.model, self.probe, self.paths)
        blank.summarize(values, self.paths, old["by_speed"])
        old["by_speed"]["0.5"]["within_025m"][-1] += 1
        with self.assertRaisesRegex(ValueError, "readout mismatch"):
            blank.summarize(values, self.paths, old["by_speed"])

    def test_screen_requires_same_four_seeds(self):
        def row(gain):
            delta = dict(hits=50+gain, valid=100, wrong_time=dict(hit_gain_vs_mean=1.))
            return dict(original=dict(hits=50, valid=100),
                        **{k: dict(delta=delta.copy(), bias_only=dict(hits=54)) for k in blank.MODES})
        runs = [dict(seed=i, arm="E", by_speed={"0.5": [row(-1), {}, {}, {}, row(5)]})
                for i in range(1, 6)]
        runs[0]["by_speed"]["0.5"][0]["single"]["delta"]["hits"] = 48
        runs[1]["by_speed"]["0.5"][4]["single"]["delta"]["valid"] = 99
        runs[2]["by_speed"]["0.5"][4]["continuous"]["bias_only"]["hits"] = 55
        result = cli.screen(runs)
        self.assertEqual(result["single"]["supporting_seeds"], 3)
        self.assertFalse(result["single"]["follow_up"])
        self.assertTrue(result["continuous"]["follow_up"])
        with self.assertRaises(ValueError):
            cli.screen(runs[:-1])

    def test_cli_locks_and_aggregate_only(self):
        with (TemporaryDirectory() as tmp, redirect_stdout(StringIO()),
              patch.object(previous.state, "fixture", return_value=self.paths),
              patch.object(previous.state.train, "family", return_value=self.paths),
              patch.object(v5, "train_all", side_effect=AssertionError),
              patch.object(v5, "evaluate_all", side_effect=AssertionError)):
            root = Path(tmp)/"archive"
            root.mkdir()
            out, ref = root.parent/"summary.json", root.parent/"reference.json"
            stats = v5.score.public_states(self.model)
            old = previous.state.diagnose(self.model, self.probe, self.paths, stats)
            runs = [dict(seed=s, arm=a, **old) for s in v5.base.SEEDS for a in ("init", "D", "E")]
            ref.write_text(json.dumps(dict(schema="genesis-v5.1-public", base=previous.BASE,
                commit=cli.V51, threads=1, torch=str(torch.__version__), public_windows=200,
                verified_pairs=10, reference_match=True, optimizer_updates=0,
                state_times=list(range(6)), readout_steps=list(range(1, 6)), runs=runs)))
            pin = v5.v1.digest(ref)
            with patch.object(previous, "read_artifacts", side_effect=AssertionError):
                with self.assertRaisesRegex(ValueError, "outside"):
                    cli.run(root, root/"bad.json", ref, pin)
                with self.assertRaisesRegex(ValueError, "SHA"):
                    cli.run(root, out, ref, "wrong")
                self.assertFalse(out.exists())
            artifacts = {k: ({}, stats) for k in v5.train.runs()}
            with (patch.object(previous, "read_artifacts", return_value=(artifacts, {})),
                  patch.object(previous, "deserialize", return_value=(self.model, self.probe))):
                cli.run(root, out, ref, pin)
                with self.assertRaisesRegex(ValueError, "outside"):
                    cli.run(root, out, ref, pin)
            text = out.read_text()
            self.assertNotIn(pin, text)
            self.assertNotIn(str(root), text)
            self.assertTrue(json.loads(text)["reference_match"])
