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

from experiments import motion_v712_run as cli
from experiments.motion_v712_run import study as s, v7
from experiments.observation_memory import Forecast, Ledger, Observation, Scope


class WindowTests(unittest.TestCase):
    def setUp(self):
        self.key = Scope("clear", "public", "scene", "traj")

    def _add(self, ledger, key, start, end, visit, byte, visible=True):
        for t in range(start, end+1):
            ledger.append(key, Observation(t, t, bytes([byte])*4096, visible, visit))

    def test_window_and_trigger(self):
        ledger, key = Ledger(), self.key
        self._add(ledger, key, -7, -2, 1, 10)
        ledger.append(key, Observation(-1, -1, bytes([10])*4096, True, 2))
        ledger.append(key, Observation(0, 0, bytes([10])*4096, True, 2))
        ledger.append(key, Observation(1, 1, bytes([127])*4096, False, 2))
        for length in (2, 4, 6):
            rows = ledger.recall_window(key, 1, length)
            self.assertEqual([r.time for r in rows], list(range(-2-length+1, -1)))
        self.assertIsNone(ledger.recall_window(key, 1, 6, mode="empty"))
        with self.assertRaises(ValueError):
            ledger.recall_window(key, 1, 3)
        ledger.append(key, Observation(2, 2, bytes([10])*4096, True, 2))
        self.assertEqual(len(ledger.recall_window(key, 1, 6, mode="latest")), 6)
        visible = Ledger()
        visible.append(key, Observation(-1, -1, bytes([10])*4096, True, 2))
        visible.append(key, Observation(0, 0, bytes([10])*4096, True, 2))
        self.assertIsNone(visible.recall_window(key, 1, 2))

    def test_continuity_visibility_visit_and_age(self):
        ledger, key = Ledger(), self.key
        self._add(ledger, key, -100, -95, 1, 1)  # expired
        for t in (-80, -79, -78, -77, -75, -74):
            ledger.append(key, Observation(t, t, bytes([2])*4096, True, 2))  # gap -76
        for t in range(-70, -64):
            ledger.append(key, Observation(t, t, bytes([3])*4096, t != -68, 3))
        for t in range(-60, -54):
            ledger.append(key, Observation(t, t, bytes([4])*4096, True, 5 if t == -57 else 4))
        self._add(ledger, key, -15, -10, 6, 6)
        ledger.append(key, Observation(-1, -1, bytes([6])*4096, True, 9))
        ledger.append(key, Observation(0, 0, bytes([6])*4096, True, 9))
        ledger.append(key, Observation(1, 1, bytes([127])*4096, False, 9))
        rows = ledger.recall_window(key, 1, 6, mode="latest", max_age=20)
        self.assertEqual([r.time for r in rows], list(range(-15, -9)))
        rows = ledger.recall_window(key, 1, 6, mode="latest", max_age=5)
        self.assertIsNone(rows)

    def test_future_late_and_forecast(self):
        ledger, key = Ledger(), self.key
        self._add(ledger, key, -7, -2, 1, 5)
        for t in range(-14, -8):
            ledger.append(key, Observation(t, 4 if t == -10 else t, bytes([5])*4096, True, 2))
        ledger.append(key, Observation(-1, -1, bytes([5])*4096, True, 3))
        ledger.append(key, Observation(0, 0, bytes([5])*4096, True, 3))
        ledger.append(key, Observation(1, 1, bytes([127])*4096, False, 3))
        ledger.append(key, Observation(2, 2, bytes([5])*4096, True, 3))
        ledger.append(key, Forecast(-5, -1, "v", (-6,), bytes([5])*4096))
        rows = ledger.recall_window(key, 1, 6)
        self.assertEqual([r.time for r in rows], list(range(-7, -1)))

    def test_scope_isolation(self):
        ledger = Ledger()
        def fill(scope, byte):
            self._add(ledger, scope, -20, -15, 1, byte)
            ledger.append(scope, Observation(-1, -1, bytes([byte])*4096, True, 2))
            ledger.append(scope, Observation(0, 0, bytes([byte])*4096, True, 2))
            ledger.append(scope, Observation(1, 1, bytes([127])*4096, False, 2))
        fill(self.key, 6)
        self.assertEqual(ledger.recall_window(self.key, 1, 6)[-1].pixels[0], 6)
        for field in vars(self.key):
            other = replace(self.key, **{field: "pollution"})
            fill(other, 9)
            self.assertEqual(ledger.recall_window(self.key, 1, 6)[-1].pixels[0], 6)
            self.assertEqual(ledger.recall_window(other, 1, 6)[-1].pixels[0], 9)

    def test_sequence_visible_suffix(self):
        ledger, key = Ledger(), self.key
        # Correct candidate is earlier than the decoy with the same last frame.
        for t, b in zip(range(-20, -14), (7, 7, 8, 9, 11, 12), strict=True):
            ledger.append(key, Observation(t, t, bytes([b])*4096, True, 1))
        for t, b in zip(range(-10, -4), (7, 7, 8, 9, 10, 12), strict=True):
            ledger.append(key, Observation(t, t, bytes([b])*4096, True, 2))
        ledger.append(key, Observation(-1, -1, bytes([11])*4096, True, 9))
        ledger.append(key, Observation(0, 0, bytes([12])*4096, True, 9))
        ledger.append(key, Observation(1, 1, bytes([127])*4096, False, 9))
        sse = ledger.recall_window(key, 1, 6, mode="content")
        self.assertEqual(sse[-1].time, -5)
        seq = ledger.recall_window(key, 1, 6, mode="sequence")
        self.assertEqual(seq[-1].time, -15)


class ExperimentTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        v7.engine.configure("cpu")
        cls.f1 = s.fixture1(False, limit=8)
        cls.f2 = s.fixture2(False, limit=16)
        cls.fa = s.fixture_ambiguous(False, limit=8)
        cls.model = v7.engine.fresh(1).eval().requires_grad_(False)
        cls.probe = (torch.zeros(1, 12, 32, 32), torch.zeros(16, 12, 5, 5))

    def test_audit(self):
        row = s.audit()
        self.assertEqual(row["v7_clean_overlap"], 0)
        self.assertEqual(row["pairs"], 300)
        self.assertEqual(row["unique_histories"], 600)

    def test_fixture1(self):
        groups = self.f1["groups"]
        self.assertEqual([groups[k].shape[1] for k in s.EXP1_GROUPS], [2, 4, 6, 6, 6, 6])
        self.assertTrue(torch.equal(groups["C"], groups["E"]))
        for i in range(0, len(groups["C"]), 1):
            self.assertTrue(torch.equal(groups["D"][i, 0], groups["D"][i, 2]))
            self.assertTrue(torch.equal(groups["D"][i, 2], groups["D"][i, 4]))
            self.assertTrue(torch.equal(groups["D"][i, 1], groups["D"][i, 3]))
            self.assertTrue(torch.equal(groups["F"][i, 0], groups["C"][i, 3]))
            self.assertTrue(torch.equal(groups["F"][i, 1], groups["C"][i, 2]))
            self.assertTrue(torch.equal(groups["F"][i, 2], groups["C"][i, 1]))
            self.assertTrue(torch.equal(groups["F"][i, 3], groups["C"][i, 0]))
            self.assertTrue(torch.equal(groups["F"][i, 4:], groups["C"][i, 4:]))
        self.assertEqual(int(self.f1["recall_ok"]["C"].sum()), 8)

    def test_native_and_ce_equal(self):
        seqs = self.f1["groups"]
        for key in s.EXP1_GROUPS:
            first, second = s.rollout(self.model, seqs[key])
            native = self.model(seqs[key], 2)
            torch.testing.assert_close(first.forecast, native[:, 0], atol=0, rtol=0)
            torch.testing.assert_close(second.forecast, native[:, 1], atol=0, rtol=0)
        c1, c2 = s.rollout(self.model, seqs["C"])
        e1, e2 = s.rollout(self.model, seqs["E"])
        self.assertTrue(torch.equal(c1.forecast, e1.forecast))
        self.assertTrue(torch.equal(c2.forecast, e2.forecast))
        self.assertTrue(torch.equal(c1.memory, e1.memory))

    def test_fixture2_and_ambiguous(self):
        self.assertEqual(int(self.f2["recall_ok"]["sequence"].sum()), 16)
        self.assertEqual(int(self.f2["recall_ok"]["latest"].sum()), 0)
        self.assertLess(int(self.f2["recall_ok"]["sse"].sum()), 16)
        self.assertEqual(sum(self.f2["audit"]["correct_ranks"]), 16)
        self.assertEqual(self.f2["audit"]["correct_ranks"],
                         [2*x for x in self.f2["audit"]["correct_rank_pairs"]])
        self.assertEqual(sum(self.f2["audit"]["correct_rank_pairs"]), 8)
        balance = self.f2["audit"]["slot_order_balance"]
        self.assertEqual(set(balance), {"correct", "direction", "speed", "irrelevant", "expired"})
        self.assertTrue(all(sum(v) == 16 for v in balance.values()))
        self.assertEqual(self.fa["audit"]["pair_checks"], 4)
        self.assertTrue(self.fa["audit"]["pair_identical"])
        for vals in self.fa["recall_ok"].values():
            self.assertEqual(int(vals.sum()), 4)
        self.assertEqual(self.fa["audit"]["theoretical_ceiling_recall"], .5)
        self.assertEqual(self.fa["audit"]["theoretical_ceiling_double_h2"], 0.)

    def test_slot_order_balance(self):
        row = s.fixture2(False, limit=10)
        for slots in row["audit"]["slot_order_balance"].values():
            self.assertEqual(slots, [2, 2, 2, 2, 2])

    def test_step_metrics(self):
        case = self.f1
        mask = torch.ones(len(case["center"]), dtype=torch.bool)
        good = s._block(case["target1"], case["target2"], case, mask, None, None)
        self.assertEqual(good["step_valid_endpoints"], 8)
        self.assertEqual(good["step_direction"], 1.)
        self.assertEqual(good["step_stride"], 1.)
        xy2 = case["target2"].clone()
        xy2[0] = float("nan")
        bad = s._block(case["target1"], xy2, case, mask, None, None)
        self.assertEqual(bad["step_valid_endpoints"], 7)
        self.assertEqual(bad["step_direction"], 1.)
        self.assertEqual(bad["step_stride"], 1.)

    def test_ambiguous_assert(self):
        row = s.evaluate_ambiguous(self.model, self.probe, noisy=False, limit=8)
        self.assertTrue(s.assert_ambiguous(row))
        bad = json.loads(json.dumps({k: v for k, v in row.items() if k != "audit"}))
        bad["groups"]["latest"]["recall_correct_rate"] = .6
        with self.assertRaises(ValueError):
            s.assert_ambiguous(bad)
        bad = json.loads(json.dumps({k: v for k, v in row.items() if k != "audit"}))
        bad["groups"]["sequence"]["double_h2"] = 1
        with self.assertRaises(ValueError):
            s.assert_ambiguous(bad)

    def test_evaluate_and_assess(self):
        r1 = s.evaluate1(self.model, self.probe, noisy=False, limit=8)
        r2 = s.evaluate2(self.model, self.probe, noisy=False, limit=8)
        self.assertEqual(set(r1["groups"]), set(s.EXP1_GROUPS))
        self.assertEqual(set(r2["groups"]), {*s.EXP2_MODES, "oracle", "pixel_cv"})
        self.assertEqual(r2["groups"]["pixel_cv"]["double_h2"], 4)
        self.assertIn("by_speed", r1["groups"]["C"])
        self.assertIn("step_valid_endpoints", r1["groups"]["C"])
        self.assertIn("lookup_s_total", r1["groups"]["C"])
        base1 = {k: dict(double_rate_h2=.95, coverage=.995) for k in s.EXP1_GROUPS}
        base1["A"]["double_rate_h2"] = .70
        base1["D"]["double_rate_h2"] = .70
        cases1 = dict(clean={"groups": base1}, noise={"groups": json.loads(json.dumps(base1))})
        a1 = s.assess1(cases1)
        self.assertTrue(all(v["supports"] for v in a1.values()))
        base1["A"]["double_rate_h2"] = .80
        self.assertFalse(s.assess1(dict(clean={"groups": base1}, noise={"groups": base1}))["clean"]["supports"])
        base2 = {k: dict(double_rate_h2=.85, coverage=.96, recall_correct_rate=.95)
                 for k in (*s.EXP2_MODES, "oracle")}
        base2["sequence"]["double_rate_h2"] = .92
        base2["latest"]["double_rate_h2"] = .80
        base2["sse"]["double_rate_h2"] = .80
        cases2 = dict(clean={"groups": base2}, noise={"groups": json.loads(json.dumps(base2))})
        a2 = s.assess2(cases2)
        self.assertTrue(all(v["supports"] for v in a2.values()))
        base2["sse"]["double_rate_h2"] = .88
        self.assertFalse(s.assess2(dict(clean={"groups": base2}, noise={"groups": base2}))["clean"]["supports"])
        rows = [dict(seed=i, exp1_supports=(i <= 4), exp2_supports=(i <= 4)) for i in range(1, 6)]
        self.assertTrue(s.screen(rows, "exp1_supports")["follow_up"])
        self.assertEqual(s.screen(rows, "exp2_supports")["support"], 4)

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
        f1 = s.fixture1(False, limit=8)
        f1n = s.fixture1(True, limit=8)
        f2 = s.fixture2(False, limit=8)
        f2n = s.fixture2(True, limit=8)
        fa = s.fixture_ambiguous(False, limit=8)
        fan = s.fixture_ambiguous(True, limit=8)
        sinks = {
            "fixture1": {False: f1, True: f1n},
            "fixture2": {False: f2, True: f2n},
            "fixture_ambiguous": {False: fa, True: fan},
        }
        with TemporaryDirectory() as tmp, patch.object(cli, "archive", return_value=archive), \
                patch.object(cli, "self_test", return_value={}), \
                patch.object(s, "fixture1", side_effect=lambda noisy: sinks["fixture1"][noisy]), \
                patch.object(s, "fixture2", side_effect=lambda noisy: sinks["fixture2"][noisy]), \
                patch.object(s, "fixture_ambiguous", side_effect=lambda noisy: sinks["fixture_ambiguous"][noisy]), \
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
            self.assertIn("exp1_screen", data)
            self.assertIn("exp2_screen", data)
