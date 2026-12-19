# SPDX-FileCopyrightText: 2026 ljm-233
# SPDX-License-Identifier: AGPL-3.0-only
"""No archived models or private scenes required."""
from contextlib import redirect_stdout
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

from experiments import motion_v715_run as cli
from experiments.motion_v715_run import study as s, v7
from experiments import motion_v714 as prev


class FactorTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        v7.engine.configure("cpu")
        cls.base = s.base(limit=8)
        cls.model = v7.engine.fresh(1).eval().requires_grad_(False)
        cls.probe = (torch.zeros(1, 12, 32, 32), torch.zeros(16, 12, 5, 5))
        cls.real = s.encode_real_full(cls.model, cls.base)
        cls.clean_f, cls.clean_states = prev.rollout_full(cls.model, cls.base["clean"])
        cls.exp1, cls.exp2, cls.repro = s.evaluate_combos(
            cls.model, cls.probe, cls.base, cls.clean_f, cls.clean_states, cls.real)
        cls.exp3 = s.evaluate_references(
            cls.model, cls.probe, cls.base, cls.clean_f, cls.clean_states, cls.real)

    def test_audit_and_inventory(self):
        row = s.audit()
        self.assertEqual(len(row["combos"]), 8)
        self.assertEqual(len(row["endpoints"]), 4)
        self.assertEqual(row["raw_channels"] + row["learned_channels"], 16)
        self.assertEqual(len(s.EXP3_GROUPS), 3)
        self.assertEqual(set(self.exp1), set(s.COMBO_NAMES))
        self.assertEqual(set(self.exp2), set(s.COMBO_NAMES))
        self.assertEqual(set(self.exp3), set(s.EXP3_GROUPS))

    def test_endpoint_reproduction_and_propagation(self):
        self.assertTrue(all(self.repro.values()))
        self.assertEqual(self.exp1["r_clear_l_clear_h_clear"], self.exp2["r_clear_l_clear_h_clear"]["metrics"])
        prop = self.exp2["r_clear_l_clear_h_clear"]["propagation"]["1"]
        self.assertIsNone(prop["visual_cosine"])
        self.assertIsNone(prop["visual_inner_product"])
        self.assertEqual(prop["visual_zero_norm_rows"], self.base["n"])
        noisy_prop = self.exp2["r_noisy_l_noisy_h_noisy"]["propagation"]["1"]
        self.assertIsNone(noisy_prop["hidden_rmse_vs_real"])
        self.assertEqual(noisy_prop["next_increment_available"], True)
        last = self.exp2["r_noisy_l_noisy_h_noisy"]["propagation"]["8"]
        self.assertIsNone(last["visual_cosine"])
        self.assertFalse(last["next_increment_available"])
        for key in ("raw_rmse_vs_clear", "learned_rmse_vs_clear", "hidden_rmse_vs_clear",
                    "pred_delta_rmse_vs_clear", "raw_rmse_vs_real",
                    "learned_rmse_vs_real", "pred_delta_rmse_vs_real"):
            self.assertIn(key, noisy_prop)
        self.assertIn("slow", noisy_prop["by_speed"])
        self.assertIn("fast", noisy_prop["by_speed"])

    def test_energy_delta_and_no_hidden_cosine(self):
        for combo in s.COMBO_NAMES:
            for step in range(1, 8):
                prop = self.exp2[combo]["propagation"][str(step)]
                self.assertNotIn("hidden_cosine", prop)
                self.assertNotIn("hidden_inner_product", prop)
                self.assertNotIn("hidden_cos", prop)
                self.assertNotIn("hidden_inner", prop)
                for comp in s.ENERGY_COMPONENTS:
                    self.assertTrue(prop[f"{comp}_formula_matches"])
                    self.assertEqual(prop[f"{comp}_valid_samples"], self.base["n"])
                    self.assertIsNotNone(prop[f"{comp}_delta_e"])
                    self.assertIsNotNone(prop[f"{comp}_formula_delta_e"])
                    self.assertGreaterEqual(prop[f"{comp}_amplified_ratio"], 0.)
                    self.assertGreaterEqual(prop[f"{comp}_attenuated_ratio"], 0.)
                    self.assertLessEqual(
                        prop[f"{comp}_amplified_ratio"] + prop[f"{comp}_attenuated_ratio"],
                        1. + 1e-6)
                    self.assertLessEqual(prop[f"{comp}_formula_max_abs_error"], 1e-3)
            last = self.exp2[combo]["propagation"]["8"]
            for comp in s.ENERGY_COMPONENTS:
                self.assertIsNone(last[f"{comp}_delta_e"])
                self.assertIsNone(last[f"{comp}_formula_matches"])
                self.assertEqual(last[f"{comp}_valid_samples"], 0)

    def test_cos_inner_zero_norm(self):
        p = torch.zeros(4, 16, 32, 32)
        q = torch.ones(4, 16, 32, 32)
        cos, inner = s._cos_inner(p, q)
        self.assertTrue(torch.isnan(cos).all())
        self.assertTrue(torch.isnan(inner).all())

    def test_factorial_effects(self):
        exp1 = {name: {} for name in s.COMBO_NAMES}
        for name, (r, l, h) in s.COMBOS:
            value = 1. if r else 0.
            for step in range(1, 9):
                base = {m: value for m in s.RULES["effect_metrics"]}
                base["by_speed"] = {"slow": {m: value for m in s.RULES["effect_metrics"] if m != "double_rate"},
                                    "fast": {m: value for m in s.RULES["effect_metrics"] if m != "double_rate"}}
                exp1[name][str(step)] = base
        fx = s.factorial_effects(exp1)
        for step in range(1, 9):
            overall = fx[str(step)]["hit_rate"]["overall"]
            self.assertEqual(overall["raw"], 1.)
            self.assertEqual(overall["learned"], 0.)
            self.assertEqual(overall["hidden"], 0.)
            self.assertEqual(overall["raw_x_learned"], 0.)
            self.assertEqual(overall["raw_x_hidden"], 0.)
            self.assertEqual(overall["learned_x_hidden"], 0.)
            self.assertEqual(overall["raw_x_learned_x_hidden"], 0.)


class RunnerTests(unittest.TestCase):
    def test_self_test_and_refuse_existing_output(self):
        with patch.object(cli, "archive", side_effect=AssertionError):
            self.assertTrue(cli.self_test()["intervention_match"])
        with TemporaryDirectory() as directory:
            p = Path(directory)
            with self.assertRaises(ValueError):
                cli.run(p, p, p)

    def test_report_with_synthetic_weights(self):
        def dump(obj):
            buf = BytesIO()
            torch.save(obj, buf)
            return buf.getvalue()
        probe = (torch.zeros(1, 12, 32, 32), torch.zeros(16, 12, 5, 5))
        archive = {i: dict(weights=dump(v7.engine.fresh(i).state_dict()), probe=dump(probe))
                   for i in range(1, 6)}
        small = s.base(limit=8)
        with TemporaryDirectory() as tmp, patch.object(cli, "archive", return_value=archive), \
                patch.object(cli, "self_test", return_value={}), \
                patch.object(s, "base", side_effect=lambda limit=None: small), \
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
            self.assertEqual(set(data["runs"][0]["exp1"]), set(s.COMBO_NAMES))
            self.assertEqual(set(data["runs"][0]["exp2"]), set(s.COMBO_NAMES))
            self.assertEqual(set(data["runs"][0]["exp3"]), set(s.EXP3_GROUPS))
            self.assertEqual(set(data["runs"][0]["factorial_effects"]),
                             {str(h) for h in range(1, 9)})
