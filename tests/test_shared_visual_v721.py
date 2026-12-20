# SPDX-FileCopyrightText: 2026 ljm-233
# SPDX-License-Identifier: AGPL-3.0-only
"""Public CPU regression tests for V7.2.1, no checkpoint or archive access."""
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

from experiments import motion_v720 as previous
from experiments import motion_v721 as study
from experiments import motion_v721_run as runner
from experiments import motion_v2_data as v2_data
from experiments import motion_v2_score as v2_score


def example_result():
    return {
        "scores": {},
        "main": dict(direction="update", strong_interaction=False),
        "qj": dict(forward=True, reverse=False),
        "anchors": {},
        "noise_stats": {},
    }


class ConsistencyScreen(unittest.TestCase):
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

    def test_reference_and_h1_h2_invariants(self):
        for cond in ("clean", "noisy"):
            x = study.history(self.case, cond, self.prep)
            z_a, h_a = study.rollout(self.model, x, "A")
            z_c, h_c = study.rollout(self.model, x, "C")
            old_z, old_h = previous.rollout(self.model, x, False)
            old_z_c, old_h_c = previous.rollout(self.model, x, True)
            self.assertTrue(torch.equal(z_a, old_z) and torch.equal(h_a, old_h))
            self.assertTrue(torch.equal(z_c, old_z_c) and torch.equal(h_c, old_h_c))
            z_u, h_u = study.rollout(self.model, x, "U")
            z_p, h_p = study.rollout(self.model, x, "P")
            for z, h in ((z_u, h_u), (z_p, h_p), (z_c, h_c)):
                self.assertTrue(torch.equal(z[:, 0], z_a[:, 0]))
                self.assertTrue(torch.equal(h[:, 0], h_a[:, 0]))
            self.assertTrue(torch.equal(h_p[:, 1], h_a[:, 1]))
            self.assertTrue(torch.equal(z_p[:, 1, 4:], z_a[:, 1, 4:]))
            self.assertTrue(torch.equal(h_c[:, 1], h_u[:, 1]))
            self.assertTrue(torch.equal(z_c[:, 1, 4:], z_u[:, 1, 4:]))
            for a, b in ((z_a[:, 1], z_p[:, 1]), (z_u[:, 1], z_c[:, 1]),
                         (z_a[:, 0], z_p[:, 0])):
                xa, fa = study.v7.prior.score.decode(a, self.probe, self.energy)
                xb, fb = study.v7.prior.score.decode(b, self.probe, self.energy)
                torch.testing.assert_close(xa, xb, atol=0, rtol=0, equal_nan=True)
                for key in fa:
                    if key != "peak":
                        self.assertTrue(torch.equal(fa[key], fb[key]))
            self.assertFalse(torch.equal(z_p[:, 2, 4:], z_a[:, 2, 4:]))

    def test_h3_fork_algebra_and_purity(self):
        x = study.history(self.case, "clean", self.prep)
        x_before = x.clone()
        z_a, h_a = study.rollout(self.model, x, "A")
        z_before, h_before = z_a.clone(), h_a.clone()
        for alpha in (-study.RULES["probe_alpha"], 0.0, study.RULES["probe_alpha"]):
            z, h = study.fork_after_h3(self.model, z_a, h_a, alpha)
            if alpha == 0.0:
                self.assertTrue(torch.equal(z, z_a) and torch.equal(h, h_a))
            else:
                self.assertTrue(torch.equal(z[:, :3], z_a[:, :3]))
                self.assertTrue(torch.equal(h[:, :3], h_a[:, :3]))
        # Q/J H1-H3 scores equal A; residual algebra is checked in the implementation.
        self.assertTrue(torch.equal(x, x_before))
        self.assertTrue(torch.equal(z_a, z_before) and torch.equal(h_a, h_before))
        # Q and J alter only the H3->H4 update input; residual moves 0.5e / 1.5e.
        z_q, _ = study.fork_after_h3(self.model, z_a, h_a, -study.RULES["probe_alpha"])
        z_j, _ = study.fork_after_h3(self.model, z_a, h_a, study.RULES["probe_alpha"])
        self.assertFalse(torch.equal(z_q[:, 3], z_a[:, 3]))
        self.assertFalse(torch.equal(z_j[:, 3], z_a[:, 3]))
        self.assertFalse(torch.equal(z_q[:, 3], z_j[:, 3]))
        zero = torch.zeros(2, 8, 16, 32, 32)
        h_zero = torch.zeros_like(zero)
        for alpha in (-study.RULES["probe_alpha"], study.RULES["probe_alpha"]):
            study.fork_after_h3(self.model, zero, h_zero, alpha)

    def test_transform_sign_metrics_and_noise_stats(self):
        z = torch.linspace(-2, 3, 2*16*2*2).view(2, 16, 2, 2)
        before = z.clone()
        lower = study.transform(z, "lower")
        upper = study.transform(z, "upper")
        self.assertTrue(torch.equal(z, before))
        self.assertTrue(torch.equal(lower[:, 4:], z[:, 4:]))
        self.assertTrue(torch.equal(upper[:, 4:], z[:, 4:]))
        self.assertTrue(torch.equal(lower[:, :4], z[:, :4].clamp_min(0)))
        self.assertTrue(torch.equal(upper[:, :4], z[:, :4].clamp_max(1)))
        self.assertFalse(torch.equal(lower, upper))
        raw_z = torch.zeros(1, 8, 16, 2, 2)
        raw_z[0, :, 0] = -2.0
        raw_z[0, :, 1] = 0.5
        raw_z[0, :, 2] = 2.0
        raw_z[0, :, 3] = 0.0
        metrics = study.raw_metrics(raw_z)
        self.assertEqual(tuple(metrics.shape), (1, 8, 5))
        values = metrics[0, 0].tolist()
        expected = [0.25, 0.25, 1.0, 0.5, (20.0/16.0)**0.5]
        for got, want in zip(values, expected, strict=True):
            self.assertAlmostEqual(got, want, places=6)
        stats = self.prep["stats"]
        self.assertEqual(set(stats), {"clean", "noisy", "noise_72101", "noise_72102",
                                     "noise_72103", "constant_003"})
        self.assertLess(stats["clean"]["rms"], 1e-12)
        for name in ("noisy", "noise_72101", "noise_72102", "noise_72103", "constant_003"):
            self.assertGreater(stats[name]["rms"], 0)
            self.assertGreater(stats[name]["mean"], 0)

    def test_main_interaction_and_threshold_boundaries(self):
        self.assertTrue(study.main_assess_counts(100, 80, 95, 84)["votes"]["update"])
        self.assertFalse(study.main_assess_counts(100, 81, 95, 84)["votes"]["update"])
        self.assertTrue(study.main_assess_counts(100, 79, 95, 84)["votes"]["update"])
        self.assertFalse(study.main_assess_counts(100, 80, 95, 86)["votes"]["update"])
        self.assertTrue(study.main_assess_counts(100, 80, 95, 85)["votes"]["update"])
        self.assertFalse(study.main_assess_counts(100, 101, 95, 84)["votes"]["update"])
        self.assertFalse(study.main_assess_counts(100, 100, 105, 84)["votes"]["base"])
        self.assertFalse(study.main_assess_counts(100, 50, 50, 14)["strong_interaction"])
        self.assertTrue(study.main_assess_counts(100, 50, 50, 15)["strong_interaction"])
        self.assertTrue(study.main_assess_counts(100, 50, 50, 16)["strong_interaction"])
        self.assertFalse(study.main_assess_counts(100, 94, 80, 84)["votes"]["base"])
        self.assertTrue(study.main_assess_counts(100, 95, 80, 84)["votes"]["base"])
        self.assertTrue(study.main_assess_counts(100, 80, 95, 84)["damage"]["sum_check"])
        self.assertEqual(study.main_assess_counts(100, 50, 50, 15)["interaction"], 15)
        rows = [dict(seed=i, main=dict(direction="update" if i <= 3 else "unresolved",
                                      strong_interaction=False)) for i in range(1, 6)]
        self.assertFalse(study.main_screen(rows)["follow_up"]["update"])
        rows[3]["main"]["direction"] = "update"
        self.assertTrue(study.main_screen(rows)["follow_up"]["update"])
        strong_rows = [dict(seed=i, main=dict(direction="unresolved",
                                              strong_interaction=i <= 3)) for i in range(1, 6)]
        self.assertFalse(study.main_screen(strong_rows)["strong_interaction"]["joint_follow_up"])
        strong_rows[3]["main"]["strong_interaction"] = True
        self.assertTrue(study.main_screen(strong_rows)["strong_interaction"]["joint_follow_up"])
        probe_rows = [dict(seed=i, qj=dict(forward=i <= 3, reverse=False)) for i in range(1, 6)]
        self.assertFalse(study.qj_screen(probe_rows)["forward"]["follow_up"])
        probe_rows[3]["qj"]["forward"] = True
        self.assertTrue(study.qj_screen(probe_rows)["forward"]["follow_up"])
        reverse_rows = [dict(seed=i, qj=dict(forward=False, reverse=i <= 3))
                        for i in range(1, 6)]
        self.assertFalse(study.qj_screen(reverse_rows)["reverse"]["follow_up"])
        reverse_rows[3]["qj"]["reverse"] = True
        self.assertTrue(study.qj_screen(reverse_rows)["reverse"]["follow_up"])
        self.assertFalse(study.qj_assess_counts(114, 100, 100)["forward"])
        self.assertTrue(study.qj_assess_counts(115, 100, 85)["forward"])
        self.assertTrue(study.qj_assess_counts(116, 100, 84)["forward"])
        self.assertFalse(study.qj_assess_counts(115, 100, 86)["forward"])
        self.assertFalse(study.qj_assess_counts(86, 100, 115)["reverse"])
        self.assertTrue(study.qj_assess_counts(85, 100, 115)["reverse"])
        self.assertFalse(study.qj_assess_counts(116, 100, 85)["reverse"])

    def test_evaluate_structure_and_noise_recheck(self):
        result = study.evaluate(self.model, self.probe, self.case, prepared=self.prep)
        self.assertEqual(set(result["scores"]["clean"]), set(study.CLEAN_GROUPS))
        self.assertEqual(set(result["scores"]["noisy"]), set(study.NOISY_GROUPS))
        self.assertEqual(set(result["aux"]["clean"]), set(study.MAIN_ARMS))
        self.assertEqual(set(result["aux"]["clean"]["A"]["e"]), {str(i) for i in range(9)})
        self.assertEqual(result["aux"]["clean"]["A"]["e"]["0"]["overall"]["mean"], 0.0)
        for arm in ("A", "U", "P", "C"):
            self.assertIn("true_gap", result["aux"]["clean"][arm])
            self.assertIn("hit_transitions", result["aux"]["clean"][arm])
        self.assertEqual(set(result["probes"]["clean"]), {"4", "6", "8"})
        self.assertEqual(set(result["probes"]["noisy"]), {"4", "6", "8"})
        for cond in ("clean", "noisy"):
            for step in ("1", "2", "3"):
                self.assertEqual(result["scores"][cond]["Q"][step],
                                 result["scores"][cond]["A"][step])
                self.assertEqual(result["scores"][cond]["J"][step],
                                 result["scores"][cond]["A"][step])
        for step in ("1", "4", "6", "8"):
            self.assertIn(step, result["main_contrasts"]["clean"])
            self.assertIn(step, result["sign"]["contrasts"])
        self.assertEqual(set(result["replication"]),
                         set(study.REPLICATION_CONDITIONS))
        for name in study.REPLICATION_CONDITIONS:
            self.assertEqual(set(result["noise_recheck"]["per_condition"][name]), {"6", "8"})
            self.assertEqual(set(result["noise_recheck"]["per_condition"][name]["6"]),
                             {"overall", "slow", "fast"})
        self.assertEqual(set(result["noise_recheck"]["historical_715_reference"]), {"6", "8"})
        hist = result["noise_recheck"]["histograms"]["6"]
        for speed in ("overall", "slow", "fast"):
            for key in ("clear_hit", "clear_valid_miss", "clear_rejection"):
                self.assertEqual(len(hist[speed][key]), 4)
        self.assertEqual(sum(sum(v) for v in hist["overall"].values()),
                         len(self.case["clean"]))
        self.assertEqual(sum(sum(v) for v in hist["slow"].values()),
                         len(self.case["clean"]) // 2)
        self.assertEqual(result["main"]["damage"]["sum_check"], True)
        self.assertEqual(set(result["sign"]["raw"]), {"A", "C", "N", "G"})
        for arm in ("A", "C", "N", "G"):
            self.assertEqual(set(result["sign"]["raw"][arm]["6"]), {"overall", "slow", "fast"})
            self.assertEqual(set(result["sign"]["raw"][arm]["6"]["overall"]), set(study.RAW_KEYS))

    def test_same_last_wrong_direction_and_whole_pair_reordering(self):
        # Switch two slow rows from different pairs. Speed and last frame agree.
        swap = [0, 3, 2, 1, 4, 5, 6, 7]
        clean = self.case["clean"][swap]
        self.assertTrue(torch.equal(clean[:, -1], self.case["clean"][:, -1]))
        self.assertTrue(torch.equal(self.case["slow"][swap], self.case["slow"]))
        with self.assertRaisesRegex(ValueError, "history row order"):
            study.prepare_inputs(dict(self.case, clean=clean))
        pairs = [2, 3, 0, 1, 4, 5, 6, 7]
        bad = self.case["noisy_last"][pairs]
        self.assertTrue(torch.equal(bad[::2], bad[1::2]))
        with self.assertRaisesRegex(ValueError, "noise order changed for 715"):
            study.prepare_inputs(dict(self.case, noisy_last=bad))
        units = dict(self.prep["units"])
        units[72102] = units[72102][pairs]
        with self.assertRaisesRegex(ValueError, "noise order changed for 72102"):
            study._check_noise_order(self.case, units)

    def test_future_and_label_alignment_before_prediction(self):
        labels = list(self.case["targets"])
        labels[-1] = labels[-1].roll(2, 0)
        with self.assertRaisesRegex(ValueError, "target order"):
            study.prepare_inputs(dict(self.case, targets=labels))
        future = self.case["future_frames"].clone()
        future[:, 3] = future[:, 3].roll(2, 0)
        with self.assertRaisesRegex(ValueError, "future row order"):
            study.prepare_inputs(dict(self.case, future_frames=future))

    def test_tail_batch_mismatch_and_rejection_denominator(self):
        case = study.fixture.base(limit=26)
        prep = study.prepare_inputs(case)
        result = study.evaluate(self.model, self.probe, case, prepared=prep)
        self.assertEqual(result["scores"]["clean"]["A"]["1"]["n"], 26)
        self.assertEqual(result["scores"]["clean"]["A"]["1"]["pairs"], 13)
        self.assertEqual(result["scores"]["clean"]["A"]["1"]["slow"]["n"], 13)
        self.assertEqual(result["scores"]["clean"]["A"]["1"]["fast"]["n"], 13)
        bad = study.fixture.base(limit=4)
        bad["noisy_last"][1] = bad["noisy_last"][0] + 1
        with self.assertRaises(ValueError):
            study.prepare_inputs(bad)
        n = 6
        small = dict(slow=torch.tensor([True, False, True, False, True, False]),
                     targets=[torch.zeros(n, 2, dtype=torch.float64) for _ in range(8)])
        xy = torch.zeros(n, 8, 2, dtype=torch.float64)
        xy[1, 0, 0] = float("nan")
        valid = xy.isfinite().all(-1)
        hits = valid & (xy.norm(dim=-1) <= study.RULES["radius_m"])
        reject = {key: torch.zeros(n, 8, dtype=torch.bool) for key in study.REJECT_KEYS}
        reject["reject_nonpositive"][1, 0] = True
        scores = study.summarize(small, dict(xy=xy, valid=valid, hits=hits, reject=reject))
        self.assertEqual(scores["1"]["pairs"], 3)
        self.assertEqual(scores["1"]["valid"], 5)
        self.assertEqual(scores["1"]["double"], 2)
        self.assertIsNone(scores["1"]["mae_m"])
        self.assertEqual(scores["1"]["reject_reasons"]["reject_nonpositive"], 1)

    def test_runner_self_test_and_mock_run(self):
        flags = runner.self_test("cpu")
        self.assertTrue(all(flags[key] for key in (
            "reference_match", "h1_match", "h2_identity", "p_first_h3",
            "fork_prefix", "non_mutating", "future_independent", "sign_separation",
            "interaction_and_thresholds", "mismatch_tail_rejections")))
        self.assertEqual(flags["archive_reads"], 0)
        self.assertEqual(flags["optimizer_updates"], 0)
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

            with (patch.object(runner.subprocess, "check_output", side_effect=call),
                  patch.object(runner.v7, "protocol", return_value={"commit": "mock"}),
                  patch.object(runner, "self_test", return_value={}),
                  patch.object(study.fixture, "audit", return_value={"pairs": 300}),
                  patch.object(study.fixture, "base", return_value={"n": 600}),
                  patch.object(study, "prepare_inputs", return_value={"stats": {}}),
                  patch.object(runner, "archive", return_value=dict.fromkeys(range(1, 6))),
                  patch.object(runner, "deserialize",
                               side_effect=lambda _blob: (
                                   SimpleNamespace(to=lambda _device: None), ())),
                  patch.object(study, "evaluate", return_value=example_result()),
                  patch.object(runner, "check_anchors", return_value=None),
                  patch.object(runner.torch.cuda, "synchronize", return_value=None),
                  patch.object(runner.torch.cuda, "reset_peak_memory_stats", return_value=None),
                  patch.object(runner.torch.cuda, "max_memory_allocated", return_value=0),
                  patch.object(runner.torch.cuda, "max_memory_reserved", return_value=0)):
                report = runner.run(args)
                summary = json.loads((out/"summary.json").read_text())
                self.assertEqual(summary["protocol_pin"], report["protocol_sha256"])
                self.assertEqual(len(summary["runs"]), 5)
                self.assertTrue(summary["main_screen"]["follow_up"]["update"])
                self.assertIn("stage_wall_s", report)
                self.assertIn("cuda_peak_bytes", report)
                self.assertEqual(report["exit_code"], 0)
                with self.assertRaises(ValueError):
                    runner.run(args)
            self.assertEqual(calls["status"], 1)

    def test_anchor_check_and_save_no_overwrite(self):
        rows = []
        for index, seed in enumerate(study.RULES["seeds"]):
            scores = {}
            for cond, steps in study.ANCHORS.items():
                scores[cond] = {}
                for step, arms in steps.items():
                    for arm, expected in arms.items():
                        scores[cond].setdefault(arm, {})[step] = {"double": expected[index]}
            rows.append(dict(seed=seed, scores=scores))
        runner.check_anchors(rows)
        rows[0]["scores"]["clean"]["A"]["6"]["double"] += 1
        with self.assertRaises(ValueError):
            runner.check_anchors(rows)
        with TemporaryDirectory() as tmp:
            path = Path(tmp)/"report.json"
            digest = runner.save(path, {"a": 1})
            self.assertEqual(path.with_suffix(".sha256").read_text(), digest+"  report.json\n")
            with self.assertRaises(FileExistsError):
                runner.save(path, {})
