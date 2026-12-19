# SPDX-FileCopyrightText: 2026 ljm-233
# SPDX-License-Identifier: AGPL-3.0-only
"""Public synthetic V7.1.6 tests. No old archive, no formal split, no training run."""
from io import StringIO
from contextlib import redirect_stdout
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

from experiments import motion_v716_data as data
from experiments import motion_v716_run as cli
from experiments import motion_v716_score as score
from experiments import motion_v716_train as train
from experiments import motion_v2_data as base
from experiments import motion_v2_train as engine


class DataTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.audit = data.audit()

    def test_inventory_isolation_and_unavoidable_overlap(self):
        self.assertEqual(len(data.ANCHORS), 8)
        self.assertEqual(sum(data.SIZES.values()), 8)
        self.assertEqual(len(data.pairs_for([0, 1, 2])), 600)
        self.assertEqual(len(data.diagonal_paths()), 32)
        self.assertEqual(self.audit["inter_family_overlap"], 0)
        self.assertTrue(self.audit["unavoidable_historical_overlap"])
        self.assertEqual(self.audit["motion_types"]["overlap"], 8)
        self.assertGreater(self.audit["overlap"]["train_input"]["historical_overlap"], 0)
        self.assertEqual(self.audit["overlap"]["all"]["distinct"], 8*385)
        with self.assertRaisesRegex(ValueError, "missing|repeated|wrong"):
            data.validate_groups(dict(train=[0, 1, 2, 3], calibration=[4, 5], evaluation=[6, 7]))
        with self.assertRaisesRegex(ValueError, "missing|repeated|wrong"):
            data.validate_groups(dict(train=[0, 1, 2, 3], calibration=[4], evaluation=[5, 6, 6]))


class TrainingTests(unittest.TestCase):
    def test_noise_schedule_once_per_pair_and_independent_stream(self):
        a = train.noise_masks(1, 16)
        b = train.noise_masks(1, 16)
        self.assertEqual(len(a), 20)
        self.assertTrue(all(torch.equal(x, y) for x, y in zip(a, b, strict=True)))
        for i in range(0, len(a), 2):
            self.assertTrue(bool((a[i] ^ a[i+1]).all()))
            self.assertTrue(torch.equal(a[i][::2], a[i][1::2]))
            self.assertEqual(int(a[i].sum()), 8)
            self.assertEqual(int(a[i+1].sum()), 8)
        self.assertEqual(train.noise_schedule_hash(1, 16), train.noise_schedule_hash(1, 16))
        torch.manual_seed(13)
        expected = torch.rand(4)
        torch.manual_seed(13)
        train.noise_masks(1, 16)
        self.assertTrue(torch.equal(expected, torch.rand(4)))

    def test_preflight_zero_updates(self):
        checks = train.preflight("cpu")
        self.assertEqual(checks["optimizer_updates"], 0)
        self.assertTrue(checks["online_unchanged"] and checks["ema_unchanged"])
        self.assertTrue(checks["noise_once_per_window"] and checks["noise_pair_shared"])
        self.assertTrue(checks["noise_independent_stream"])
        self.assertEqual(checks["steps_per_arm"], 2000)
        self.assertEqual(checks["noise_windows_per_epoch"], 400)

    def test_tiny_paired_fit_has_equal_midpoint_and_noise_only_in_b(self):
        paths = list(data.family(*data.ANCHORS[0]))[:16]
        with TemporaryDirectory() as tmp, \
                patch.object(train, "HALF_EPOCHS", 2), \
                patch.object(train, "EPOCHS", 4):
            x = train.bank(paths)
            order = base.schedule(1, 16, 4)
            lock = dict(init=train.initialization_sha(engine.fresh(1)),
                        order=base.schedule_hash(order),
                        noise=train.noise_schedule_hash(1, 16))
            r_a = train.fit(x, 1, "A", order, "cpu", Path(tmp)/"a.pt", lock)
            r_b = train.fit(x, 1, "B", order, "cpu", Path(tmp)/"b.pt", lock,
                            paired_midpoint=r_a["midpoint"])
            self.assertEqual(r_a["midpoint"], r_b["midpoint"])
            self.assertEqual(r_a["steps"], r_b["steps"])
            self.assertEqual(r_a["phases"][1]["noise_windows"], 0)
            self.assertGreater(r_b["phases"][1]["noise_windows"], 0)
            self.assertNotEqual(r_a["weights"], r_b["weights"])
            self.assertTrue(torch.equal(
                torch.load(Path(tmp)/"a.pt", map_location="cpu", weights_only=True)["predict_delta.weight"],
                torch.load(Path(tmp)/"a.pt", map_location="cpu", weights_only=True)["predict_delta.weight"]))


class ScoreTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        engine.configure("cpu")
        cls.base = score.make_base(data.pairs_for([0, 1, 2])[:16], 716)
        cls.model = engine.fresh(1).eval().requires_grad_(False)
        cls.probe = score.calibrate(cls.model, list(data.family(*data.ANCHORS[0])))
        cls.main = score.evaluate_main(cls.model, cls.probe, cls.base)

    def test_main_baselines_and_rejections(self):
        self.assertIn("clear", self.main)
        self.assertIn("noisy", self.main)
        self.assertGreater(self.main["noise_stats"]["noisy"]["pixels"], 0)
        for condition in ("clear", "noisy"):
            self.assertEqual(set(self.main[condition]), {str(h) for h in range(1, 9)})
            self.assertEqual(set(self.main["baselines"][condition]),
                             {"analytic", "real", "pixel", "static"})
            block = self.main[condition]["1"]
            self.assertIn("rejections", block)
            self.assertIn("hit_rate", block)
            self.assertIn("double_rate", block)
        self.assertEqual(self.main["baselines"]["clear"]["real"]["1"]["stride_start"],
                         "truth_previous_target")
        self.assertEqual(self.main["baselines"]["clear"]["analytic"]["1"]["stride_start"],
                         "previous_prediction")

    def test_propagation_energy_and_no_hidden_cosine(self):
        prop = self.main["propagation"]
        for step in range(1, 8):
            block = prop[str(step)]
            self.assertNotIn("hidden_cosine", block)
            self.assertNotIn("hidden_inner_product", block)
            self.assertNotIn("hidden_cos", block)
            self.assertNotIn("hidden_inner", block)
            self.assertIsNotNone(block["hidden_rmse_vs_clear"])
            self.assertIsNone(block["hidden_rmse_vs_real"])
            for comp in ("raw", "learned", "all"):
                self.assertTrue(block[f"{comp}_formula_matches"])
                self.assertEqual(block[f"{comp}_valid_samples"], self.base["n"])
                self.assertIsNotNone(block[f"{comp}_delta_e"])
                self.assertIsNotNone(block[f"{comp}_formula_delta_e"])
                self.assertLessEqual(block[f"{comp}_formula_max_abs_error"], 1e-3)
                self.assertLessEqual(
                    block[f"{comp}_amplified_ratio"] + block[f"{comp}_attenuated_ratio"], 1.000001)
        last = prop["8"]
        self.assertFalse(last["next_increment_available"])
        for comp in ("raw", "learned", "all"):
            self.assertIsNone(last[f"{comp}_delta_e"])
            self.assertEqual(last[f"{comp}_valid_samples"], 0)

    def test_observed_histories_and_exploratory_inventory(self):
        for kind in ("positive", "zero_mean", "six_frame_independent", "fixed_background"):
            obs, stats = score.observed_history(self.base, kind, .06, 777)
            self.assertFalse(torch.equal(obs, self.base["clean"]))
            self.assertGreater(stats["pixels"], 0)
        out = score.evaluate_exploratory(self.model, self.probe, self.base)
        for name in ("positive_0.00", "positive_0.01", "positive_0.03", "positive_0.12",
                     "zero_mean_0.06", "six_frame_independent_0.06",
                     "fixed_background_0.06", "diagonal_clear", "diagonal_positive_0.06"):
            self.assertIn(name, out)
            self.assertIn("1", out[name]["metrics"])

    def test_pre_registered_gate_and_h8(self):
        def make_main(clear_boost=0., noisy_boost=0.):
            out = {"clear": {}, "noisy": {}}
            for condition in ("clear", "noisy"):
                for step in range(1, 9):
                    out[condition][str(step)] = dict(
                        hit_rate=0.8, double_rate=0.5, coverage=1.0,
                        by_speed=dict(slow=dict(hit_rate=0.8), fast=dict(hit_rate=0.8)))
            for step in (4, 6):
                out["noisy"][str(step)]["double_rate"] += noisy_boost
                for speed in ("slow", "fast"):
                    out["noisy"][str(step)]["by_speed"][speed]["hit_rate"] += noisy_boost
            for step in (1, 4, 6):
                out["clear"][str(step)]["double_rate"] += clear_boost
            return out

        def arms(clear_boost=0., noisy_boost=0.):
            a = make_main()
            b = make_main(clear_boost=clear_boost, noisy_boost=noisy_boost)
            return {"A": {"main": a}, "B": {"main": b}}

        row = score.compare_seed(1, arms(noisy_boost=0.05))
        self.assertTrue(row["supports"])
        self.assertIn("A_clear", row["h8"])
        self.assertFalse(score.compare_seed(2, arms(noisy_boost=0.01))["supports"])
        rows = [score.compare_seed(s, arms(noisy_boost=0.05 if s != 5 else 0.01))
                for s in range(1, 6)]
        self.assertTrue(score.verdict(rows)["passed"])
        self.assertEqual(score.verdict(rows)["supporting_seeds"], [1, 2, 3, 4])
        with self.assertRaisesRegex(ValueError, "five"):
            score.verdict(rows[:-1])


class RunnerTests(unittest.TestCase):
    def test_self_test_is_public_only(self):
        with (patch.object(data, "audit", return_value={"ok": True}),
              patch.object(cli, "preflight", return_value={
                  "environment": {"device": "cpu"}, "checks": {"optimizer_updates": 0}}),
              redirect_stdout(StringIO())):
            result = cli.self_test()
        self.assertEqual(result["optimizer_updates"], 0)
        self.assertFalse(result["formal_split_drawn"])
        self.assertEqual(result["archive_reads"], 0)

    def test_prepare_and_one_time_split_locks(self):
        groups = dict(train=[0, 1, 2, 3], calibration=[4], evaluation=[5, 6, 7])
        cfg = {"version": "test", "rules": {}}
        env = {"device": "cpu", "torch": str(torch.__version__)}
        with TemporaryDirectory() as tmp, \
                patch.object(cli, "preflight", return_value={"optimizer_updates": 0}), \
                patch.object(data, "draw_groups", return_value=groups), \
                patch.object(data, "audit", return_value={"ok": True}), \
                patch.object(data, "paths_for", return_value=[]), \
                patch.object(data, "hashes", return_value={"h": "x"}), \
                patch.object(train, "locks", return_value={"1": {}}), \
                patch.object(cli, "protocol", return_value=cfg):
            root = Path(tmp)/"archive"
            result = cli.prepare(root, env)
            plan = cli.read_plan(root, result["plan_pin"])
            self.assertEqual(plan["groups"], groups)
            self.assertIn("train", plan["split_locks"])
            lock = cli._claim(root, "train", result["plan_pin"])
            self.assertTrue(lock.is_file())
            with self.assertRaises(FileExistsError):
                cli._claim(root, "train", result["plan_pin"])
            plan_path = root/"plan.json"
            plan_path.chmod(0o600)
            plan_path.write_text("{}")
            with self.assertRaisesRegex(ValueError, "SHA mismatch"):
                cli.read_plan(root, result["plan_pin"])

    def test_frozen_lock_tamper(self):
        with TemporaryDirectory() as tmp:
            path = Path(tmp)/"frozen.json"
            digest = cli._write_lock(path, {"a": 1})
            self.assertEqual(cli._read_lock(path, digest), {"a": 1})
            path.chmod(0o600)
            path.write_text('{"a": 2}')
            with self.assertRaisesRegex(ValueError, "SHA mismatch"):
                cli._read_lock(path, digest)
