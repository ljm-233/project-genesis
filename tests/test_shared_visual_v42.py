# SPDX-FileCopyrightText: 2026 ljm-233
# SPDX-License-Identifier: AGPL-3.0-only
"""Public synthetic histories only. No official train, exam, or scores."""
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

from experiments import motion_v42 as cli
from experiments.motion_v42 import state, v41
from experiments.motion_v41 import ro, v1, v4


class StateCuts(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        v4.engine.configure("cpu")
        cls.model = v4.engine.fresh(3).eval().requires_grad_(False)
        cls.probe = v4.v2.score.calibrate(cls.model, list(v4.base.family(8, 8)))
        cls.paths = ro.public_set()[:24]  # also test the final short batch
        cls.frames = v1.images(p for path in cls.paths for p in path).view(-1, 7, 1, 64, 64)
        cls.ref = v41.metrics.diagnose(cls.model, cls.probe, cls.paths)

    def test_safe_default(self):
        with (patch.object(v41, "read_artifacts", side_effect=AssertionError),
              patch.object(cli, "reference_rows", side_effect=AssertionError),
              patch.object(torch.optim, "AdamW", side_effect=AssertionError),
              redirect_stdout(StringIO()) as stream):
            cli.main([])
        r = json.loads(stream.getvalue())
        self.assertEqual((r["optimizer_updates"], r["archive_reads"]), (0, 0))
        self.assertTrue(r["pl_reference_match"])
        with redirect_stderr(StringIO()), self.assertRaises(SystemExit):
            cli.main(["diagnose", "--root", ".", "--plan-pin", "a", "--frozen-pin", "b",
                      "--reference", "x", "--reference-pin", "c", "--out", "y"])

    def test_independent_cuts_and_causal_prefix(self):
        model = self.model
        before = {k: v.clone() for k, v in model.state_dict().items()}
        seen = []
        original = state.intervene

        def audit(m, past, prefix):
            seen.append(past.shape[1]-1)
            self.assertTrue(torch.equal(past, self.frames[:16, :seen[-1]+1]))
            self.assertTrue(torch.equal(prefix, m(self.frames[:16, :2], horizon=seen[-1]-1)))
            return original(m, past, prefix)

        with patch.object(state, "intervene", side_effect=audit), torch.inference_mode():
            state.batch_values(model, self.probe, ro.calibrate(model), self.paths[:16])
        self.assertEqual(seen, [3, 4, 5])
        torch.testing.assert_close(before, model.state_dict(), atol=0, rtol=0)

    def test_crossed_inputs_and_memory(self):
        m = self.model
        free = m(self.frames[:, :2], horizon=5)
        for h in state.CUTS:
            past, prefix = self.frames[:, :h+1], free[:, :h-1]
            base, _ = state.intervene(m, past, prefix)
            self.assertTrue(torch.equal(base["PL"], free[:, h-1]))
            self.assertTrue(torch.equal(base["ES"], m(past, horizon=1)[:, 0]))
            self.assertTrue(torch.equal(base["Reset"], m(past[:, -2:], horizon=1)[:, 0]))
            for index, affected in [(-1, {"PL", "PS"}), (-2, {"PL", "EL"})]:
                changed = prefix.clone()
                changed[:, index] += .1
                out, _ = state.intervene(m, past, changed)
                self.assertEqual({k for k in out if not torch.equal(out[k], base[k])}, affected)
            # If all earlier features are real the two memory paths coincide.
            real = m.encode_frame(past[:, 2:].flatten(0, 1)).unflatten(0, (len(past), h-1))
            out, drift = state.intervene(m, past, real)
            self.assertTrue(all(torch.equal(out[k], base["ES"]) for k in ("PL", "EL", "PS", "ES")))
            self.assertEqual(drift["memory_rms"].max().item(), 0)

    def test_aggregate_replay_and_anchor(self):
        result = state.diagnose(self.model, self.probe, self.paths, self.ref)
        json.dumps(result, allow_nan=False)
        for speed, rows in result["by_speed"].items():
            for row in rows:
                for k in state.READERS:
                    self.assertEqual(row["real"][k]["valid"], 12)
                    self.assertEqual(row["effects"][k]["PL_PS"]["n"], 12)
                # EL, ES and Reset start at the real decoded point, exact on the grid.
                for b in ("EL", "ES", "Reset"):
                    pos = row["branches"][b]["original"]
                    if pos["valid"] == 12:
                        self.assertEqual(pos["step_motion"]["vector_error_m"], pos["mae_m"])
        bad = json.loads(json.dumps(self.ref))
        bad["by_speed"]["1.0"]["horizons"][4]["continuous"]["valid"] = 0
        with self.assertRaisesRegex(ValueError, "PL aggregate mismatch"):
            state.diagnose(self.model, self.probe, self.paths, bad)

    def test_recovering_an_answer_is_not_recovering_location(self):
        missing = [float("nan")]*2
        a = torch.tensor([missing, missing, [0., 0.], [1., 0.]])
        b = torch.tensor([[2., 0.], [.25, 0.], missing, [1., 0.]])
        r = state.contrast(a, b, torch.zeros_like(a))
        self.assertEqual((r["n"], r["both_valid"], r["new_answer"], r["lost_answer"]), (4, 1, 2, 1))
        self.assertEqual((r["gained_hit"], r["lost_hit"]), (1, 1))
        self.assertEqual(r["new_answer_within_025m"], 1)
        self.assertIsNone(r["mae_reduction_m"])

    def test_reference_lock_and_output_guard(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)/"archive"
            root.mkdir()
            ref, out = root.parent/"public.json", root.parent/"new.json"
            header = dict(schema="genesis-v4.1-public", base=v41.V4, commit=cli.V41,
                          threads=1, torch=str(torch.__version__), public_windows=200,
                          verified_pairs=15, optimizer_updates=0, step_tolerance_m=.125,
                          calibration_frames=64, control_limit_m=.125)
            runs = [dict(seed=s, arm=a) for s, a in sorted(v4.train.runs())]
            ref.write_text(json.dumps(dict(**header, runs=runs)))
            pin = v1.digest(ref)
            self.assertEqual(len(cli.reference_rows(ref, pin, root)), 15)
            with patch.object(v41, "read_artifacts", side_effect=AssertionError):
                for dest in (ref, root/"forbidden.json"):
                    with self.assertRaisesRegex(ValueError, "outside"):
                        cli.run(root, "a", "b", ref, pin, dest)
                with self.assertRaisesRegex(ValueError, "summary SHA"):
                    cli.run(root, "a", "b", ref, "wrong", out)
                ref.write_text(json.dumps(dict(**header, runs=runs[:-1])))
                with self.assertRaisesRegex(ValueError, "missing or reordered"):
                    cli.run(root, "a", "b", ref, v1.digest(ref), out)
            self.assertFalse(out.exists())
