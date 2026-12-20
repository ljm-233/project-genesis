# SPDX-FileCopyrightText: 2026 ljm-233
# SPDX-License-Identifier: AGPL-3.0-only
"""V6.2 synthetic checks. Never use a private plan or scored predictions."""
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

from experiments import motion_v62 as cli
from experiments.motion_v62 import state, v61


class MemoryTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        v61.engine.configure("cpu")
        cls.data = state.fixture()

    def test_timing_and_mask(self):
        x, visible, last, target = self.data
        self.assertEqual(x.shape, (200, 6, 1, 64, 64))
        self.assertTrue((x[:, -1] == 127/255).all())
        self.assertTrue(torch.equal(x[:, -2:], state.partner(x[:, -2:])))
        v = (target-last)/2
        for i in range(5):
            self.assertTrue(torch.equal(v61.v1.pixel_position(x[:, i]), last+(i-4)*v))
        self.assertTrue(torch.equal(v61.v1.pixel_position(visible), last+v))
        self.assertTrue(torch.equal(v, -state.partner(v)))

    def test_state_cut_and_donor(self):
        model = v61.engine.fresh(1).eval().requires_grad_(False)
        x = self.data[0][:8].clone()
        p = state.masked_predictions(model, x)
        self.assertFalse(torch.equal(p["keep"], p["reset"]))
        self.assertTrue(torch.equal(state.partner(p["keep"]), p["swap"]))
        x[:, :-2] = 0
        self.assertTrue(torch.equal(state.intervene(model, x, "reset"), p["reset"]))
        x[0, -1] = 0
        with self.assertRaisesRegex(ValueError, "invalid paired"):
            state.masked_predictions(model, x)

    def test_missing_and_recovered_are_separate(self):
        last, target = [t[:6] for t in self.data[2:]]
        reset = last.clone()
        reset[2:4] = torch.nan
        keep = target.clone()
        keep[4:] = torch.nan
        out = dict(keep=keep, swap=state.partner(keep), reset=reset, visible=target)
        d = state.summarize(out, last, target)
        self.assertEqual(d["keep"]["both_hit"], 2)
        self.assertEqual(d["reset"]["direction"], 0)
        self.assertEqual(d["swap"]["hits"], 0)
        self.assertEqual(d["swap_donor"]["both_hit"], 2)
        self.assertEqual((d["shared_both_valid"], d["gained_on_shared"], d["gained_on_recovery"]),
                         (1, 1, 1))
        self.assertEqual((d["changed_xy"], d["changed_validity"]), (2, 4))
        with self.assertRaisesRegex(ValueError, "impossible"):
            state.summarize(dict(out, reset=target), last, target)

    def test_screen_same_seed_all_conditions(self):
        rows = [dict(seed=s, arm=a, overall=dict(net_gain=10, gained_on_shared=0,
                     keep=dict(both_valid=90), reset=dict(both_valid=90)),
                     by_speed={"0.5": dict(net_gain=3), "1.0": dict(net_gain=7)})
                for s, a in v61.train.runs()]
        main = [r for r in rows if r["arm"] == "F6"]
        main[0]["by_speed"]["0.5"]["net_gain"] = 2
        self.assertTrue(state.screen(rows)["follow_up"])
        main[1]["overall"]["keep"]["both_valid"] = 89
        self.assertFalse(state.screen(rows)["follow_up"])
        main[2]["overall"]["net_gain"] = 9
        self.assertEqual(state.screen(rows)["support_count"], 2)
        with self.assertRaises(ValueError):
            state.screen(rows[:-1])

    def test_default_and_stops(self):
        with (patch.object(cli, "read_artifacts", side_effect=AssertionError),
              patch.object(torch.optim, "AdamW", side_effect=AssertionError),
              patch.object(cli, "self_test", return_value={}) as call, redirect_stdout(StringIO())):
            cli.main([])
            call.assert_called_once()
        with redirect_stderr(StringIO()), self.assertRaises(SystemExit):
            cli.main(["diagnose"])
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            with self.assertRaisesRegex(ValueError, "new file"):
                cli.run(root, root/"summary.json")

    def test_archive_hashes_before_inference(self):
        cfg, _ = cli.protocol()
        plan = "a"*64
        model = v61.engine.fresh(1)
        probe = v61.v2.score.calibrate(model, list(v61.base.family(16, 16)))
        with TemporaryDirectory() as tmp:
            root = Path(tmp)/"archive"
            out = Path(tmp)/"summary.json"
            for folder in ("train", "probes", "score"):
                (root/folder).mkdir(parents=True)
            rows, reports, files = [], [], {}
            locks = v61.v2.pair_locks()
            for seed, arm in v61.train.runs():
                name = v61.v2.filename(seed, arm)
                files[name] = "0"*64  # No corresponding prediction or plan on disk.
                torch.save(model.state_dict(), root/"train"/name)
                torch.save(probe, root/"probes"/name)
                phases = [dict(weights=w, steps=1000, mean_by_horizon=[0.]*len(w))
                          for w in cfg["weights"][arm]]
                rows.append(dict(seed=seed, arm=arm, **locks[str(seed)], **cfg["budget"][arm],
                                 midpoint=dict(online=plan, ema=plan), phases=phases,
                                 weights=v61.v1.digest(root/"train"/name),
                                 probe=v61.v1.digest(root/"probes"/name)))
                reports.append(dict(seed=seed, arm=arm))

            def save(name, obj):
                v61.v1.save(root/name, obj)
                return v61.v1.digest(root/name)

            frozen = save("frozen.json", dict(plan_pin=plan, runs=rows))
            handoff = save("score/handoff.json", dict(commit=cli.BASE, runs=reports,
                           **{k: cfg[k] for k in ("primary", "rules", "readout")}))
            files["handoff.json"] = handoff
            manifest = save("score/manifest.json", dict(plan_pin=plan, frozen_pin=frozen, files=files))
            pins = dict(plan_pin=plan, frozen_pin=frozen, handoff_pin=handoff, manifest_pin=manifest)
            with self.assertRaisesRegex(ValueError, "binding"):
                cli.run(root, out, **dict(pins, plan_pin="b"*64))
            path = root/"probes"/v61.v2.filename(*v61.train.runs()[-1])
            original = path.read_bytes()
            path.write_bytes(b"changed")
            with patch.object(cli, "deserialize", side_effect=AssertionError), self.assertRaisesRegex(
                    ValueError, "SHA mismatch"):
                cli.run(root, out, **pins)
            self.assertFalse(out.exists())
            path.write_bytes(original)
            small = tuple(x[:8] for x in self.data)
            with patch.object(state, "fixture", return_value=small), redirect_stdout(StringIO()):
                cli.run(root, out, **pins)
            report = json.loads(out.read_text())
            self.assertEqual(len(report["runs"]), 15)
            self.assertEqual(report["optimizer_updates"], 0)
            self.assertNotIn(plan, out.read_text())
            with self.assertRaisesRegex(ValueError, "new file"):
                cli.run(root, out, **pins)
