# SPDX-FileCopyrightText: 2026 ljm-233
# SPDX-License-Identifier: AGPL-3.0-only
"""No archived models or private scenes required."""
from contextlib import redirect_stdout
from dataclasses import replace
from io import BytesIO, StringIO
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

from experiments import motion_v713_run as cli
from experiments.motion_v713_run import study as s, v7
from experiments.observation_memory import Forecast, Ledger, Observation, Scope


class GapWindowTests(unittest.TestCase):
    def setUp(self):
        self.key = Scope("clear", "public", "scene", "traj")

    def _fill(self, ledger, scope, byte_base=10):
        for t in range(-5, 1):
            ledger.append(scope, Observation(t, t, bytes([byte_base + (t+5)])*4096, True, 1))
        for t in range(1, 4):
            ledger.append(scope, Observation(t, t, bytes([127])*4096, False, 1))

    def test_visible_before_gap(self):
        ledger, key = Ledger(), self.key
        self._fill(ledger, key)
        for length in (2, 4, 6):
            rows = ledger.recall_visible_before_gap(key, 3, 3, length)
            self.assertEqual([r.time for r in rows], list(range(-length+1, 1)))
            self.assertEqual(rows[-1].pixels[0], 15)
        self.assertIsNone(ledger.recall_visible_before_gap(key, 3, 3, 6, max_age=5))
        self.assertEqual(len(ledger.recall_visible_before_gap(key, 3, 3, 6, max_age=8)), 6)
        with self.assertRaises(ValueError):
            ledger.recall_visible_before_gap(key, 3, 3, 3)

    def test_missing_visibility_and_scope(self):
        ledger, key = Ledger(), self.key
        self._fill(ledger, key)
        # A separate scope is isolated; own scope remains intact.
        other = replace(key, trajectory="other")
        self._fill(ledger, other, 50)
        self.assertEqual(ledger.recall_visible_before_gap(key, 3, 3, 6)[-1].pixels[0], 15)
        self.assertEqual(ledger.recall_visible_before_gap(other, 3, 3, 6)[-1].pixels[0], 55)
        no_gap = Ledger()
        for t in range(-5, 4):
            no_gap.append(key, Observation(t, t, bytes([10])*4096, True, 1))
        self.assertIsNone(no_gap.recall_visible_before_gap(key, 3, 3, 6))

    def test_future_late_and_forecast(self):
        ledger, key = Ledger(), self.key
        self._fill(ledger, key)
        ledger.append(key, Observation(4, 4, bytes([15])*4096, True, 1))
        ledger.append(key, Forecast(-2, 1, "v", (-3,), bytes([15])*4096))
        rows = ledger.recall_visible_before_gap(key, 3, 3, 6)
        self.assertEqual([r.time for r in rows], list(range(-5, 1)))


class ExperimentTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        v7.engine.configure("cpu")
        cls.f2c = s.fixture(2, False, limit=8)
        cls.f2n = s.fixture(2, True, limit=8)
        cls.f4 = s.fixture(4, False, limit=8)
        cls.f6 = s.fixture(6, False, limit=8)
        cls.model = v7.engine.fresh(1).eval().requires_grad_(False)
        cls.probe = (torch.zeros(1, 12, 32, 32), torch.zeros(16, 12, 5, 5))

    def test_audit(self):
        row = s.audit()
        self.assertEqual(row["pairs"], 300)
        self.assertEqual(row["unique_histories"], 600)
        self.assertEqual(row["input_overlap"], 0)
        self.assertTrue(row["recent_identical"])
        self.assertTrue(all(v >= 4. for v in row["min_target_distance_m"].values()))

    def test_fixture_geometry(self):
        for case in (self.f2c, self.f2n, self.f4, self.f6):
            self.assertEqual(set(case["groups"]), {"S", "M2", "M4", "M6", "O", "W_wrong", "W_reverse"})
            self.assertEqual(case["audit"]["recall_counts"], {"M2": 8, "M4": 8, "M6": 8})
            self.assertTrue(torch.equal(case["groups"]["M6"], case["groups"]["S"]))
        self.assertTrue(self.f2c["audit"]["m6_o_equal"])
        self.assertFalse(self.f2n["audit"]["m6_o_equal"])
        self.assertFalse(torch.equal(self.f2c["groups"]["W_wrong"], self.f2c["groups"]["M6"]))
        self.assertFalse(torch.equal(self.f2c["groups"]["W_reverse"], self.f2c["groups"]["M6"]))
        self.assertTrue(torch.equal(self.f2c["fixed"]["X_analytic"][0], self.f2c["target1"]))
        self.assertTrue(torch.equal(self.f2c["fixed"]["X_analytic"][1], self.f2c["target2"]))
        paths = s._pairs()[:8]
        a1, a2 = s._analytic_targets(paths, 2)
        self.assertTrue(torch.equal(a1, torch.tensor([p[7] for p in paths], dtype=torch.double)/2))
        self.assertTrue(torch.equal(a2, torch.tensor([p[8] for p in paths], dtype=torch.double)/2))
        self.assertEqual(self.f4["groups"]["M6"].shape[1], 6)
        self.assertEqual(self.f6["groups"]["M6"].shape[1], 6)

    def test_rollout_native_and_equality(self):
        gap = 2
        for key in ("S", "M2", "M4", "M6", "O", "W_wrong", "W_reverse"):
            first, second, state = s.rollout_sequence(self.model, self.f2c["groups"][key], gap)
            native = self.model(self.f2c["groups"][key], gap+2)
            self.assertTrue(torch.equal(first, native[:, gap]))
            self.assertTrue(torch.equal(second, native[:, gap+1]))
        m6 = s.rollout_sequence(self.model, self.f2c["groups"]["M6"], gap)
        seq = s.rollout_sequence(self.model, self.f2c["groups"]["S"], gap)
        ref = s.rollout_sequence(self.model, self.f2c["groups"]["O"], gap)
        for a, b, c in zip(m6, seq, ref, strict=True):
            self.assertTrue(torch.equal(a, b))
            self.assertTrue(torch.equal(a, c))
        m6n = s.rollout_sequence(self.model, self.f2n["groups"]["M6"], gap)
        seqn = s.rollout_sequence(self.model, self.f2n["groups"]["S"], gap)
        for a, b in zip(m6n, seqn, strict=True):
            self.assertTrue(torch.equal(a, b))

    def test_zero_controls_and_assert(self):
        row = s.evaluate_case(self.model, self.probe, self.f2c)
        self.assertEqual(set(row["groups"]), set(s.GROUPS))
        self.assertEqual(row["groups"]["R"]["double_h1"], 0)
        self.assertEqual(row["groups"]["R"]["double_h2"], 0)
        self.assertEqual(row["groups"]["E"]["double_h1"], 0)
        self.assertEqual(row["groups"]["E"]["double_h2"], 0)
        self.assertTrue(s.assert_zero_controls(row))
        bad = json.loads(json.dumps(row))
        bad["groups"]["R"]["double_h2"] = 1
        with self.assertRaises(ValueError):
            s.assert_zero_controls(bad)

    def test_assess_and_screen(self):
        def groups(m6h1=.85, m6h2=.75, cov=.96, rh2=0., eh2=0., wh2=.2, resh2=.2,
                   rd1=0, rd2=0, ed1=0, ed2=0):
            def b(**kw):
                base = dict(double_rate_h1=0., double_rate_h2=0., coverage_h1=1., coverage_h2=1.,
                            double_h1=0, double_h2=0)
                base.update(kw)
                return base
            return dict(M6=b(double_rate_h1=m6h1, double_rate_h2=m6h2,
                             coverage_h1=cov, coverage_h2=cov),
                        R=b(double_rate_h2=rh2, double_h1=rd1, double_h2=rd2),
                        E=b(double_rate_h2=eh2, double_h1=ed1, double_h2=ed2),
                        W_wrong=b(double_rate_h2=wh2),
                        W_reverse=b(double_rate_h2=resh2))
        base = dict(groups=groups())
        cases = dict(clean=base, noise=json.loads(json.dumps(base)))
        self.assertTrue(all(v["supports"] for v in s.assess(cases).values()))
        for bad in (dict(m6h2=.69), dict(cov=.94), dict(rh2=.5), dict(rd2=1)):
            row = dict(groups=groups(**bad))
            self.assertFalse(s.assess(dict(clean=row, noise=row))["clean"]["supports"])
        diagnostic = s.assess(dict(clean=dict(groups=groups(resh2=.74)),
                                   noise=dict(groups=groups(resh2=.74))))
        self.assertTrue(diagnostic["clean"]["supports"])
        self.assertFalse(diagnostic["clean"]["diagnostics"]["m6_vs_reverse"])
        rows = [dict(seed=i, supports=(i <= 4)) for i in range(1, 6)]
        self.assertTrue(s.screen(rows)["follow_up"])

    def test_refuse_existing_output(self):
        with TemporaryDirectory() as directory:
            p = Path(directory)
            with self.assertRaises(ValueError):
                cli.run(p, p, p)

    def test_self_test(self):
        with patch.object(cli, "archive", side_effect=AssertionError):
            self.assertTrue(cli.self_test()["native_match"])

    def test_report_with_synthetic_weights(self):
        def dump(obj):
            buf = BytesIO()
            torch.save(obj, buf)
            return buf.getvalue()
        probe = (torch.zeros(1, 12, 32, 32), torch.zeros(16, 12, 5, 5))
        archive = {i: dict(weights=dump(v7.engine.fresh(i).state_dict()), probe=dump(probe))
                   for i in range(1, 6)}
        fixtures = {(g, n): s.fixture(g, n, limit=8) for g in s.RULES["gaps"] for n in (False, True)}
        with TemporaryDirectory() as tmp, patch.object(cli, "archive", return_value=archive), \
                patch.object(cli, "self_test", return_value={}), \
                patch.object(s, "fixture", side_effect=lambda g, n: fixtures[(g, n)]), \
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
            self.assertIn("exploratory_screen", data)
            self.assertEqual(set(data["runs"][0]["gaps"]), {"2", "4", "6"})
