# SPDX-FileCopyrightText: 2026 ljm-233
# SPDX-License-Identifier: AGPL-3.0-only
"""Public CPU regression tests for V7.2.2, no checkpoint or archive access."""
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import json
import unittest
from unittest.mock import patch

try:
    import torch
except ModuleNotFoundError as exc:
    if exc.name != "torch":
        raise
    raise unittest.SkipTest("optional PyTorch not installed") from exc

from experiments import motion_v722 as study
from experiments import motion_v722_run as runner
from experiments import motion_v2_data as v2_data
from experiments import motion_v2_score as v2_score


def example_result(digests):
    return {
        "scores": {}, "main": {}, "fork_stats": {}, "section3": {},
        "key_digests": digests,
        "compute": dict(full_paths=8, h3_forks=13, paths=21, trajectories=600,
                        windows=12600, future_steps=77400),
    }


class VisualContractV722(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        old_threads = torch.get_num_threads()
        cls.addClassCleanup(torch.set_num_threads, old_threads)
        torch.set_num_threads(1)
        cls.case = study.fixture.base(limit=8)
        cls.prep = study.prepare_inputs(cls.case)
        cls.model = study.v7.engine.fresh(42).eval().requires_grad_(False)
        cls.probe = tuple(v2_score.calibrate(cls.model, list(v2_data.family(32, 32))))
        cls.energy = study.v7.prior.score.template_energy(cls.probe)

    def test_reference_continuous_and_h2(self):
        x = study.prev.history(self.case, "clean", self.prep)
        x_before = x.clone()
        z_a, h_a = study.prev.rollout(self.model, x, "A")
        z_n, h_n = study.prev.rollout(self.model, x, "N")
        z_u, h_u = study.rollout_continuous(self.model, x, True, False)
        z_p, h_p = study.rollout_continuous(self.model, x, False, True)
        for z, h, modes in ((z_a, h_a, (None, None)), (z_n, h_n, ("lower", "lower")),
                            (z_u, h_u, ("lower", None)), (z_p, h_p, (None, "lower"))):
            zm, hm = runner._manual_rollout(self.model, x, *modes)
            self.assertTrue(torch.equal(z, zm) and torch.equal(h, hm))
        for z, h in ((z_n, h_n), (z_u, h_u), (z_p, h_p)):
            self.assertTrue(torch.equal(z[:, 0], z_a[:, 0])
                            and torch.equal(h[:, 0], h_a[:, 0]))
        self.assertTrue(torch.equal(h_p[:, 1], h_a[:, 1])
                        and torch.equal(z_p[:, 1, 4:], z_a[:, 1, 4:]))
        runner._readout_equal(self.model, self.probe, self.energy,
                              z_a[:, 1], z_p[:, 1])
        self.assertTrue(torch.equal(h_u[:, 1], h_n[:, 1])
                        and torch.equal(z_u[:, 1, 4:], z_n[:, 1, 4:]))
        runner._readout_equal(self.model, self.probe, self.energy,
                              z_u[:, 1], z_n[:, 1])
        self.assertTrue(torch.equal(x, x_before))

    def test_batch_keys_odd_offset(self):
        table = self.prep["keys"][study.PERM_SEEDS[0]]
        expected = table[[0, 1, 1, 2, 2, 3]]
        for device in (["cpu", "cuda"] if torch.cuda.is_available() else ["cpu"]):
            actual = study.batch_keys(table, 1, 6, device)
            self.assertEqual(actual.device.type, device)
            self.assertTrue(torch.equal(actual.cpu(), expected))

    def test_conservative_counts_rejected_pairs_once(self):
        arrays = runner._fake_main_arrays(dict.fromkeys(study.COMPARISONS, 16), pairs=300)
        for perm in study.PERM_SEEDS:
            for branch in study.MAIN_BRANCHES:
                arrays["clear", f"{branch}_{perm}"] = arrays["clear", branch]
        for missing, expected in ((2, 15), (3, 14)):
            arrays["clear", "X"]["valid"][-missing:, 5] = False
            result = study.main_seed({}, arrays)
            item = result["permutations"]["72201"]["comparisons"]["A_minus_X"]
            self.assertEqual(item["conservative"], expected)
            self.assertEqual(result["seed_vote"], expected >= 15)

    def test_variants_keys_and_purity(self):
        runner._custom_variant_checks()
        runner._key_checks()
        x = study.prev.history(self.case, "clean", self.prep)
        z_a, h_a = study.prev.rollout(self.model, x, "A")
        r3 = z_a[:, 2, :4]
        pair_index = torch.arange(len(x))//2
        keys = self.prep["keys"][study.PERM_SEEDS[0]][pair_index]
        z_before, h_before, r_before = z_a.clone(), h_a.clone(), r3.clone()
        variants, stats, _ = study.build_fork_variants(r3, keys)
        self.assertTrue(torch.equal(z_a, z_before) and torch.equal(h_a, h_before)
                        and torch.equal(r3, r_before))
        identity_z, identity_h = study.fork_star(self.model, z_a, h_a, r3)
        self.assertTrue(torch.equal(identity_z, z_a) and torch.equal(identity_h, h_a))
        for name in study.MAIN_BRANCHES:
            z, h = study.fork_star(self.model, z_a, h_a, variants[name])
            self.assertTrue(torch.equal(z[:, :3], z_a[:, :3])
                            and torch.equal(h[:, :3], h_a[:, :3]))
        self.assertLess(max(stats["branch_max_abs_error"].values()), 1e-6)

    def test_brightness_motion_regions_and_gates(self):
        runner._motion_checks()
        runner._main_checks()
        runner._histogram_checks()
        bright = self.prep["brightness"]
        x = self.case["clean"][:, 5]
        full, bg, fg = bright["last"]["Full"], bright["last"]["BG"], bright["last"]["FG"]
        self.assertTrue(torch.equal(torch.where(x == 0, bg, fg), full))
        self.assertTrue(torch.equal((bg != x) | (fg != x), full != x))
        self.assertFalse(bool(((bg != x) & (fg != x)).any()))
        x_seq = study.prev.history(self.case, "clean", self.prep)
        z_a, _ = study.prev.rollout(self.model, x_seq, "A")
        area, count, energy, total = study._negative_region_batch(
            z_a, self.case, slice(None))
        self.assertTrue(bool((area.sum(-1) == 4096).all()))
        gray = torch.nn.functional.pixel_shuffle(
            z_a[:, :, :4].reshape(-1, 4, 32, 32), 2).reshape(len(z_a), 8, 64, 64)
        self.assertTrue(torch.equal(count.sum(-1), (gray < 0).sum((-1, -2)).cpu()))
        torch.testing.assert_close(energy.sum(-1), total, atol=1e-5, rtol=1e-6)

    def test_evaluate_structure_and_histogram_identity(self):
        result = study.evaluate(self.model, self.probe, self.case, prepared=self.prep)
        self.assertEqual(set(result["scores"]["clear"]), {
            "A", "N", "U_minus", "P_minus", "N3",
            *[f"{b}_{p}" for p in study.PERM_SEEDS for b in study.MAIN_BRANCHES]})
        self.assertEqual(set(result["scores"]["brightness"]), set(study.BRIGHTNESS_GROUPS))
        self.assertEqual(result["compute"]["paths"], 21)
        self.assertEqual(result["compute"]["windows"], len(self.case["clean"])*21)
        self.assertEqual(result["compute"]["future_steps"], len(self.case["clean"])*129)
        for step in map(str, range(1, 9)):
            hist = result["section3"]["histograms"][step]
            self.assertEqual(sum(hist["counts"]), len(self.case["clean"])//2)
            self.assertEqual(hist["interaction_from_histogram"],
                             result["section3"]["contrasts"][step]["interaction"]["double"])
        for perm, item in result["fork_stats"].items():
            self.assertTrue(item["invariants_ok"])
            self.assertLess(item["norm_max_abs_error"], 1e-6)
            self.assertEqual(item["alpha"]["n"], item["units"])
            self.assertEqual(item["alpha_negative"]["n"], item["negative_units"])
        self.assertIn("a_prediction_sha256", result)
        self.assertIn("pixel_stats", result["brightness"])
        self.assertIn("motion_forward_diff", result["brightness"])
        for group in study.BRIGHTNESS_GROUPS:
            self.assertIn(group, result["motion"]["brightness"])
            self.assertIn("8", result["motion"]["brightness"][group])

    def test_order_and_runner_self_test(self):
        swap = [0, 3, 2, 1, 4, 5, 6, 7]
        with self.assertRaisesRegex(ValueError, "history row order"):
            study.prepare_inputs(dict(self.case, clean=self.case["clean"][swap]))
        pairs = [2, 3, 0, 1, 4, 5, 6, 7]
        with self.assertRaisesRegex(ValueError, "noise order changed for 715"):
            study.prepare_inputs(dict(self.case,
                                      noisy_last=self.case["noisy_last"][pairs]))
        targets = list(self.case["targets"])
        targets[-1] = targets[-1].roll(2, 0)
        with self.assertRaisesRegex(ValueError, "target order"):
            study.prepare_inputs(dict(self.case, targets=targets))
        future = self.case["future_frames"].clone()
        future[:, 3] = future[:, 3].roll(2, 0)
        with self.assertRaisesRegex(ValueError, "future row order"):
            study.prepare_inputs(dict(self.case, future_frames=future))
        units = dict(self.prep["base"]["units"])
        units[72102] = units[72102][pairs]
        with self.assertRaisesRegex(ValueError, "noise order changed for 72102"):
            study.prev._check_noise_order(self.case, units)
        flags = runner.self_test("cpu")
        self.assertTrue(all(flags[key] for key in (
            "reference_match", "h1_match", "h2_identity", "fork_prefix",
            "zero_perturbation", "norm_and_invariants", "random_key_isolation",
            "non_mutating", "brightness_recombination", "spatial_region_conservation",
            "histogram_interaction", "rejection_and_stride", "gate_boundaries",
            "future_independent", "tail_batch", "mismatch_order")))
        self.assertEqual(flags["archive_reads"], 0)
        self.assertEqual(flags["optimizer_updates"], 0)

    def test_anchor_check_and_save_no_overwrite(self):
        rows = []
        for index, seed in enumerate(study.RULES["seeds"]):
            scores = {"clear": {}, "brightness": {}}
            for name, spec in study.ANCHORS["groups"].items():
                cond = "clear" if spec["clear"] else "brightness"
                scores[cond][name] = {}
                for step in ("6", "8"):
                    scores[cond][name][step] = {"double": spec[step][index]}
            for name, expected in study.ANCHORS["fast_hits_h6"].items():
                scores["clear"][name]["6"]["fast"] = {"hits": expected[index]}
            rows.append(dict(seed=seed, scores=scores))
        runner.check_anchors(rows)
        rows[0]["scores"]["clear"]["A"]["6"]["double"] += 1
        with self.assertRaises(ValueError):
            runner.check_anchors(rows)
        rows[0]["scores"]["clear"]["A"]["6"]["double"] -= 1
        rows[0]["scores"]["clear"]["A"]["6"]["fast"]["hits"] += 1
        with self.assertRaises(ValueError):
            runner.check_anchors(rows)
        with TemporaryDirectory() as tmp:
            path = Path(tmp)/"report.json"
            digest = runner.save(path, {"a": 1})
            self.assertEqual(path.with_suffix(".sha256").read_text(),
                             digest+"  report.json\n")
            with self.assertRaises(FileExistsError):
                runner.save(path, {})

    def test_runner_mock_run(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            out = root/"result"
            args = SimpleNamespace(out=out, root=root/"unused", pins=root/"unused-pins",
                                   device="cuda", commit="mock", execute_diagnostic=True)
            calls = {"status": 0}

            def call(cmd, **kwargs):
                if cmd[:2] == ["git", "status"]:
                    calls["status"] += 1
                    return b""
                return "mock-branch\n"

            mock_keys, mock_digests = study.generate_keys(1)
            prepared = {
                "stats": {},
                "base": {"stats": {}},
                "brightness": {"stats": {}},
                "keys": mock_keys,
                "key_digests": mock_digests,
            }
            with (patch.object(runner.subprocess, "check_output", side_effect=call),
                  patch.object(runner.v7, "protocol", return_value={"commit": "mock"}),
                  patch.object(runner, "self_test", return_value={}),
                  patch.object(study.fixture, "audit", return_value={"pairs": 300}),
                  patch.object(study.fixture, "base", return_value={"n": 600}),
                  patch.object(study, "prepare_inputs", return_value=prepared),
                  patch.object(runner, "archive", return_value=dict.fromkeys(range(1, 6))),
                  patch.object(runner, "deserialize",
                               side_effect=lambda _blob: (
                                   SimpleNamespace(to=lambda _device: None), ())),
                  patch.object(study, "evaluate", return_value=example_result(mock_digests)),
                  patch.object(study, "main_screen", return_value={"spatial_follow_up": False}),
                  patch.object(runner, "check_anchors", return_value=None),
                  patch.object(runner.torch.cuda, "synchronize", return_value=None),
                  patch.object(runner.torch.cuda, "reset_peak_memory_stats", return_value=None),
                  patch.object(runner.torch.cuda, "max_memory_allocated", return_value=0),
                  patch.object(runner.torch.cuda, "max_memory_reserved", return_value=0)):
                report = runner.run(args)
                summary = json.loads((out/"summary.json").read_text())
                self.assertEqual(summary["protocol_pin"], report["protocol_sha256"])
                self.assertEqual(len(summary["runs"]), 5)
                self.assertEqual(summary["compute_counts"]["windows"], 63000)
                self.assertEqual(summary["compute_counts"]["future_steps"], 387000)
                self.assertEqual(summary["key_digests"],
                                 {str(k): v for k, v in mock_digests.items()})
                self.assertEqual(summary["design_baseline_commit"], runner.DESIGN_BASE)
                self.assertEqual(summary["worktree_base_commit"], runner.WORKTREE_BASE)
                self.assertEqual(summary["v721_results_aggregate_sha256"],
                                 runner.V721_SUMMARY_SHA)
                self.assertIn("stage_wall_s", report)
                self.assertIn("cuda_peak_bytes", report)
                self.assertEqual(report["exit_code"], 0)
                with self.assertRaises(ValueError):
                    runner.run(args)
            self.assertEqual(calls["status"], 1)


if __name__ == "__main__":
    unittest.main()
