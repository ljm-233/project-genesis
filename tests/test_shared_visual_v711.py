# SPDX-FileCopyrightText: 2026 ljm-233
# SPDX-License-Identifier: AGPL-3.0-only
"""No archived models or private scenes required."""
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

from dataclasses import replace
from experiments import motion_v711_run as cli
from experiments.motion_v711_run import study as s, v7
from experiments.observation_memory import Forecast, Ledger, Observation, Scope


class LedgerTests(unittest.TestCase):
    def setUp(self):
        self.key = Scope("seed1", "public", "scene", "a")
        self.store = Ledger()
        self.rows = [Observation(t, t, bytes([x])*4096, t != 1, t//2)
                     for t, x in zip(range(-4, 2), (0, 9, 4, 50, 10, 127))]
        for row in self.rows:
            self.store.append(self.key, row)

    def test_content_fixed_empty(self):
        self.assertEqual(self.store.recall(self.key, 1), tuple(self.rows[:2]))
        self.assertEqual(self.store.recall(self.key, 1, "latest"), tuple(self.rows[2:4]))
        self.assertIsNone(self.store.recall(self.key, 1, "empty"))
        self.assertIsNone(self.store.recall(self.key, 0))

    def test_isolation(self):
        for field in vars(self.key):
            other = replace(self.key, **{field: "pollution"})
            for row in self.rows[:2]:
                self.store.append(other, replace(row, pixels=bytes([10])*4096))
            self.assertIsNone(self.store.recall(other, 1))
            self.assertEqual(self.store.recall(self.key, 1), tuple(self.rows[:2]))
        self.store.clear(self.key)
        self.assertIsNone(self.store.recall(self.key, 1))

    def test_future_late_and_forecast(self):
        for t in (-10, -9, 2, 3):
            self.store.append(self.key, Observation(t, max(2, t), bytes([10])*4096, True, 9))
        self.store.append(self.key, Forecast(-5, -1, "wrong", (-6,), bytes([10])*4096))
        self.assertEqual(self.store.recall(self.key, 1), tuple(self.rows[:2]))

    def test_boundaries(self):
        for bad in (replace(self.rows[0], visible=False), replace(self.rows[0], visit=9),
                    replace(self.rows[0], time=-6)):
            self.store.clear(self.key)
            for row in (bad, self.rows[1], *self.rows[-2:]):
                self.store.append(self.key, row)
            self.assertIsNone(self.store.recall(self.key, 1))

    def test_immutable(self):
        with self.assertRaises(ValueError):
            self.store.append(self.key, self.rows[0])
        with self.assertRaises(ValueError):
            replace(self.rows[0], pixels=bytearray(4096))
        with self.assertRaises(ValueError):
            self.store.append(self.key, Forecast(0, 1, "test", (1,), b""))


class ExperimentTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        v7.engine.configure("cpu")
        cls.f = s.fixture(True)

    def test_recall(self):
        self.assertEqual(self.f["audit"]["recalled"], dict(content=600, latest=200, far=0, empty=0))
        self.assertEqual(self.f["audit"]["pixel_hits"], 600)
        self.assertTrue(torch.equal(self.f["query"][::2], self.f["query"][1::2]))

    def test_native(self):
        with patch.object(cli, "archive", side_effect=AssertionError):
            self.assertTrue(cli.self_test()["native_match"])

    def test_synthetic_decode(self):
        f = {k: ({name: val[:8] for name, val in v.items()} if k == "replay" else v[:8])
             for k, v in self.f.items() if k != "audit"}
        model = v7.engine.fresh(1).eval().requires_grad_(False)
        probe = (torch.zeros(1, 12, 32, 32), torch.zeros(16, 12, 5, 5))
        row = s.evaluate(model, probe, {"noise": f})["noise"]
        self.assertIsNone(row["metrics"]["content"]["mae_m"])
        self.assertEqual(row["metrics"]["content"]["valid"], 0)
        self.assertEqual(row["contrasts"]["content"]["latest"]["net"], 0)

    def test_screen_and_stale(self):
        x = self.f["target"]
        results = {k: x for k in s.COMPARISONS}
        for controls in s.COMPARISONS.values():
            results.update({k: x[::2].repeat_interleave(2, 0) for k in controls})
        row = s.summarize(results, self.f)
        self.assertEqual(row["metrics"]["content"]["stale_hits"], 0)
        self.assertEqual(row["metrics"]["content"]["double"], 300)
        cases = dict(clean=row, noise=row)
        self.assertTrue(s.assess(cases)["content"])
        row["metrics"]["content"]["valid"] = 569
        self.assertFalse(s.assess(cases)["content"])
        rows = [dict(seed=i, assessment=s.assess(cases)) for i in range(1, 6)]
        self.assertFalse(s.screen(rows)["follow_up"])
        self.assertTrue(s.screen(rows)["recurrent_follow_up"])

    def test_refuse_existing_output(self):
        with TemporaryDirectory() as directory:
            p = Path(directory)
            with self.assertRaises(ValueError):
                cli.run(p, p, p)

    def test_report_with_synthetic_weights(self):
        import json
        from io import BytesIO
        from contextlib import redirect_stdout
        from io import StringIO

        def dump(obj):
            buf = BytesIO()
            torch.save(obj, buf)
            return buf.getvalue()

        probe = (torch.zeros(1, 12, 32, 32), torch.zeros(16, 12, 5, 5))
        archive = {i: dict(weights=dump(v7.engine.fresh(i).state_dict()), probe=dump(probe))
                   for i in range(1, 6)}
        f = {k: ({name: val[:8] for name, val in v.items()} if k == "replay" else v[:8])
             for k, v in self.f.items() if k != "audit"}
        f["audit"] = {"synthetic": True}
        with TemporaryDirectory() as tmp, patch.object(cli, "archive", return_value=archive), \
                patch.object(cli, "self_test", return_value={}), patch.object(s, "fixture", return_value=f), \
                patch.object(cli.subprocess, "check_output", return_value=b""), \
                patch.object(v7, "protocol", return_value={"commit": "mock"}), redirect_stdout(StringIO()):
            out = Path(tmp)/"report"
            cli.run(Path(tmp)/"archive", Path(tmp)/"pins", out)
            for name in ("protocol", "summary"):
                pin = out/(name+".sha256")
                self.assertEqual(pin.read_text().strip(), v7.v1.digest(out/(name+".json")))
                self.assertFalse(pin.stat().st_mode & 0o222)
            data = json.loads((out/"summary.json").read_text())
            self.assertEqual(len(data["runs"]), 5)
            self.assertFalse(data["exploratory_screen"]["follow_up"])
