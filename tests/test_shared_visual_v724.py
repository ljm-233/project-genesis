# SPDX-FileCopyrightText: 2026 ljm-233
# SPDX-License-Identifier: AGPL-3.0-only
"""Public CPU regression tests for V7.2.4; no private archive or weights."""
from contextlib import contextmanager, ExitStack
from copy import deepcopy
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch
import json
import unittest

try:
    import torch
except ModuleNotFoundError as exc:
    if exc.name != "torch":
        raise
    raise unittest.SkipTest("optional PyTorch not installed") from exc

from experiments import motion_v723_data as d723
from experiments import motion_v723_score as s723
from experiments import motion_v723_train as train723
from experiments import motion_v724 as core
from experiments import motion_v724_run as runner
from experiments import two_frame_motion as v1
from experiments.motion_v2_data import require


def unique_calibration_paths(anchor):
    seen = {}
    for path in d723.family(*anchor):
        seen.setdefault(path[4], path)
    require(len(seen) == 25, "calibration family should contain 25 centres")
    return list(seen.values())


def compact_neighbor_neighbors(paths):
    positions = [paths[i][4] for i in range(0, len(paths), 8)]
    offsets = ((1, 0), (0, 1), (-1, 0), (0, -1))
    points = [(cx + dx, cy + dy) for cx, cy in positions for dx, dy in offsets]
    return v1.images(points).view(len(positions), 4, 1, 64, 64)


def empty_condition():
    many_true = [True] * 100
    many_false = [False] * 100
    h0 = dict(
        P={"median": 1.0, "p95": 1.0, "null_count": 0},
        S={"median": 1.0, "p95": 1.0, "null_count": 0},
        P_over_S={"median": 1.0, "p95": 1.0, "null_count": 0},
        N_over_P={"median": 0.1, "p95": 0.1, "null_count": 0},
        readout={"valid": 25, "hits": 25, "total": 25,
                 "rejections": {k: 0 for k in s723.REJECT_KEYS}},
        readout_clear={"valid": 25, "hits": 25, "total": 25,
                       "rejections": {k: 0 for k in s723.REJECT_KEYS}},
        five_way_noisy={"correct": 25, "ties": 0, "wrong": 0, "total": 25,
                        "self_unique": True},
        five_way_clear={"correct": 25, "ties": 0, "wrong": 0, "total": 25,
                        "self_unique": True},
    )
    motion = {}
    motion_masks = {}
    for step in range(1, 9):
        motion[str(step)] = dict(
            S=dict(double_count=0, separation_correct=0, pair_valid=100,
                   pair_coverage=1.0, n_pairs=100),
            O=dict(double_count=0, separation_correct=0, pair_valid=100,
                   pair_coverage=1.0, n_pairs=100),
        )
        motion_masks[str(step)] = dict(
            S_valid=many_true, S_double=many_false, S_sep=many_false,
            O_valid=many_true, O_double=many_false, O_sep=many_false,
        )
    intervention_masks = {
        branch: dict(S_valid=many_true, S_double=many_false, S_sep=many_false,
                     O_valid=many_true, O_double=many_false, O_sep=many_false)
        for branch in core.BRANCHES
    }
    return dict(h0=h0, motion=motion, motion_masks=motion_masks,
                internal_state={}, interventions={}, intervention_masks=intervention_masks)


def empty_seed_row(seed):
    cond = empty_condition()
    arms = {
        arm: dict(real_readout={"ok": True, "hits": 1600, "total": 1600},
                  conditions={name: deepcopy(cond) for name in core.CONDITIONS})
        for arm in core.ARMS
    }
    return dict(seed=seed, arms=arms)


def empty_per_seed():
    return {str(seed): empty_seed_row(seed) for seed in core.SEEDS}


def old_verdict():
    return dict(core.EXPECTED_OLD_VERDICT)


def build_old_summary(medians=None):
    """Synthetic V7.2.3 aggregate consistent with the old schema and counts."""
    medians = medians or {}
    clear = {"A": [200, 200, 200, 200, 110], "B": [60, 50, 60, 50, 60],
             "C": [40, 40, 40, 40, 49], "D": [50, 55, 55, 55, 54]}
    noisy = {"A": [20, 25, 25, 25, 22], "B": [85, 85, 85, 85, 86],
             "C": [65, 65, 65, 65, 70], "D": [87, 86, 87, 86, 86]}
    runs = []
    for si, seed in enumerate(core.SEEDS):
        arms = {}
        for arm in core.ARMS:
            main = {}
            for cond, counts in (("clear", clear), ("noisy", noisy)):
                main[cond] = {
                    str(step): {"double_count": counts[arm][si] if step == 6 else 0,
                                "valid": 600}
                    for step in range(1, 9)
                }
            med = medians.get(arm, dict(noise=1.0, signal=1.0))
            steps = {}
            for step in range(9):
                steps[str(step)] = {}
                for scope in ("overall", "slow", "fast"):
                    steps[str(step)][scope] = {
                        "noise_diff_rms": {"n": 200, "n_valid": 200,
                                           "median": med.get("noise", 1.0),
                                           "p95": med.get("noise", 1.0),
                                           "null_count": 0},
                        "signal_rms": {"n": 200, "n_valid": 200,
                                       "median": med.get("signal", 1.0),
                                       "p95": med.get("signal", 1.0),
                                       "null_count": 0},
                        "ratio": {"n": 200, "n_valid": 200,
                                  "median": 1.0, "p95": 1.0, "null_count": 0},
                    }
            arms[arm] = {
                "main": main, "mechanism": dict(
                    steps=steps, h0_regions={"clear": {"ball": {"median": 1.0}}},
                    template_energy={"median": 1.0},
                    h6_fast_half_meter_rate={"overall": {"hits": 0}}),
                "real_readout": {"ok": True, "hits": 1600, "total": 1600},
            }
        shrinkage = s723.shrinkage_report(arms)
        runs.append(dict(seed=seed, arms=arms, shrinkage=shrinkage))
    summary = dict(
        version=core.OLD_VERSION, commit=core.OLD_COMMIT, base=core.OLD_BASE,
        rules=s723.RULES,
        training_optimizer_updates=40000, scoring_optimizer_updates=0,
        exit_code=0, verdict=old_verdict(),
        comparison_checklist={
            "verdict": old_verdict(),
            "per_seed": {str(seed): {"shrinkage": row["shrinkage"]}
                         for seed, row in zip(core.SEEDS, runs)},
        },
        runs=runs,
    )
    return summary


def build_synthetic_archive(root, medians=None):
    (root / "score").mkdir(parents=True)
    (root / "train").mkdir()
    (root / "probes").mkdir()
    plan_pin = "1" * 64
    binding = dict(
        original_plan_pin=plan_pin,
        protocol=dict(version=core.OLD_VERSION, commit=core.OLD_COMMIT,
                      base=core.OLD_BASE),
    )
    (root / "binding.json").write_text(json.dumps(binding))
    binding_sha = v1.digest(root / "binding.json")
    summary = build_old_summary(medians)
    summary["plan_pin"] = binding_sha
    cp, pp = {}, {}
    for name in runner.CHECKPOINT_NAMES:
        wpath = root / "train" / name
        torch.save({"w": torch.arange(4, dtype=torch.float32)}, wpath)
        cp[name] = v1.digest(wpath)
        ppath = root / "probes" / name
        torch.save((torch.zeros(2), torch.ones(2)), ppath)
        pp[name] = v1.digest(ppath)
    frozen = dict(plan_pin=binding_sha, optimizer_updates=40000, checkpoints=cp)
    (root / "frozen.json").write_text(json.dumps(frozen))
    frozen_sha = v1.digest(root / "frozen.json")
    summary["frozen_pin"] = frozen_sha
    summary["checkpoint_sha256"] = cp
    calibration = dict(plan_pin=binding_sha, frozen_pin=frozen_sha,
                       calibration_optimizer_updates=0, probes=pp)
    (root / "calibration.json").write_text(json.dumps(calibration))
    calibration_sha = v1.digest(root / "calibration.json")
    summary["calibration_pin"] = calibration_sha
    summary["probe_sha256"] = pp
    (root / "score" / "summary.json").write_text(
        json.dumps(summary, allow_nan=False))
    summary_sha = v1.digest(root / "score" / "summary.json")
    return dict(root=root, summary=summary, summary_sha=summary_sha,
                binding_sha=binding_sha, plan_pin=plan_pin,
                frozen_sha=frozen_sha, calibration_sha=calibration_sha,
                cp=cp, pp=pp)


@contextmanager
def patch_old_constants(info):
    with ExitStack() as stack:
        stack.enter_context(patch.object(core, "OLD_SUMMARY_SHA256", info["summary_sha"]))
        stack.enter_context(patch.object(core, "OLD_BINDING_PIN", info["binding_sha"]))
        stack.enter_context(patch.object(core, "OLD_PLAN_PIN", info["plan_pin"]))
        yield


class VisualContractV724(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        old_threads = torch.get_num_threads()
        cls.addClassCleanup(torch.set_num_threads, old_threads)
        torch.set_num_threads(1)
        cls.model = train723.engine.fresh(42).eval().requires_grad_(False)
        cls.probe = s723.calibrate(
            cls.model, unique_calibration_paths(d723.ANCHORS[4]))
        cls.paths16 = list(core.fixture_paths())[:16]
        cls.base16 = core.make_base(cls.paths16)
        cls.obs16 = core.condition_observations(cls.base16)
        cls.pairS16, cls.pairO16 = core.pairings(cls.paths16)
        cls.true16 = core.encode_true_frames(cls.model, cls.base16, "cpu")
        cls.neighbors16 = compact_neighbor_neighbors(cls.paths16)

    def test_protocol_and_fixture_public_audit(self):
        cfg = runner.protocol()
        self.assertEqual(cfg["version"], core.VERSION)
        self.assertEqual(cfg["base"], core.BASE)
        self.assertEqual(cfg["target_branch"], core.TARGET_BRANCH)
        self.assertEqual(len(cfg["commit"]), 40)
        for rel, digest in cfg["source_files"].items():
            self.assertEqual(v1.digest(runner.REPO / rel), digest, rel)
        self.assertIn("experiments/motion_v724.py", cfg["source_files"])
        self.assertIn("experiments/motion_v724_run.py", cfg["source_files"])
        self.assertIn("tests/test_shared_visual_v724.py", cfg["source_files"])
        audit = core.fixture_audit()
        self.assertEqual(audit["paths"], 200)
        self.assertEqual(audit["unique_histories"], 200)
        self.assertEqual(audit["unique_clean_images"], 345)
        self.assertEqual(audit["history_sha256"], core.EXPECTED_HISTORY_HASH)
        self.assertEqual(audit["full14_sha256"], core.EXPECTED_FULL_HASH)
        self.assertEqual(audit["old_domain_unique"], 3080)
        self.assertEqual(audit["old_domain_overlap"], 0)
        self.assertEqual(audit["pair_S"], 100)
        self.assertEqual(audit["pair_O"], 100)
        neigh = core.neighbor_audit()
        self.assertEqual(neigh["neighbor_images"], 100)
        self.assertEqual(neigh["unique_images"], 45)
        self.assertEqual(neigh["pixel_min"], 0.0)
        self.assertEqual(neigh["pixel_max"], 1.0)
        self.assertEqual(neigh["old_domain_overlap"], 0)
        self.assertEqual(neigh["new_fixture_overlap"], 45)

    def test_fixture_pairings_noise_and_baselines(self):
        paths = list(core.fixture_paths())
        pair_s, pair_o = core.pairings(paths)
        self.assertEqual(len(pair_s), 100)
        for slow, fast in pair_s:
            p, q = paths[slow], paths[fast]
            self.assertEqual(p[4], q[4])
            vp = core.velocity_ticks(p)
            vq = core.velocity_ticks(q)
            self.assertEqual(vp[0] ** 2 + vp[1] ** 2, 1)
            self.assertEqual(vq[0] ** 2 + vq[1] ** 2, 4)
            self.assertEqual((vp[0], vp[1]), (vq[0] // 2, vq[1] // 2))
        for left, right in pair_o:
            self.assertEqual(paths[left][4], paths[right][4])
            vl, vr = core.velocity_ticks(paths[left]), core.velocity_ticks(paths[right])
            self.assertEqual(sorted((vl[0] ** 2 + vl[1] ** 2,
                                     vr[0] ** 2 + vr[1] ** 2)), [1, 4])
            self.assertLess(vl[0] * vr[0] + vl[1] * vr[1], 0)
        obs = core.condition_observations(core.make_base(paths))
        for name in ("noise_72401", "noise_72402"):
            stat = obs[name]["stats"]
            self.assertTrue(stat["group_pixel_identical"])
            self.assertTrue(stat["history_unchanged"])
            self.assertGreater(stat["h0_diff"]["rms"], 0.0)
            self.assertGreater(stat["history_diff"]["rms"], 0.0)
            observed = obs[name]["observed"]
            for start in range(0, 200, 8):
                self.assertTrue(torch.equal(observed[start:start + 8, 5],
                                            observed[start, 5].expand(8, 1, 64, 64)))
        self.assertNotEqual(obs["noise_72401"]["stats"]["unit_sha256"],
                            obs["noise_72402"]["stats"]["unit_sha256"])
        baseline = core.verify_condition_baselines(core.make_base(paths), obs)
        for block in baseline.values():
            self.assertEqual(block["pixel_analytic_max_abs"], 0.0)
            self.assertTrue(block["pixel_analytic_equal"])
            self.assertEqual(block["static_hits"], 0)
            self.assertEqual(block["static_double"], 0)

    def test_h0_metrics_and_synthetic_counterexamples(self):
        base = core.make_base()
        obs = core.condition_observations(base)
        neighbors = core.neighbor_images_by_position()
        h0 = core.h0_metrics(self.model, self.probe, base, obs, neighbors, "cpu")
        self.assertEqual(h0["clear"]["positions"], 25)
        self.assertTrue(h0["clear"]["five_way_clear"]["self_unique"])
        self.assertEqual(h0["clear"]["five_way_clear"]["correct"], 25)
        self.assertEqual(h0["clear"]["N_over_P"]["median"], 0.0)
        self.assertEqual(h0["clear"]["readout"]["total"], 25)
        self.assertIn("ball", h0["clear"]["h0_regions"]["regions"])
        self.assertIn("background", h0["clear"]["h0_regions"]["regions"])
        self.assertGreater(
            h0["clear"]["h0_regions"]["regions"]["ball"]["clear_rms"]["median"], 0.0)
        self.assertIsNotNone(h0["noise_72401"]["N_over_P"]["median"])
        checks = core.synthetic_decision_checks()
        self.assertTrue(checks["spatial_counterexample"])
        self.assertTrue(checks["proportional_scale"])
        self.assertTrue(checks["zero_signal"])

    def test_cross_batch_tail_matches_combined(self):
        paths = list(core.fixture_paths())[:32]
        base = core.make_base(paths)
        obs = core.condition_observations(base)
        pair_s, pair_o = core.pairings(paths)
        true_enc = core.encode_true_frames(self.model, base, "cpu")
        combined = core.evaluate_condition(
            self.model, self.probe, base, obs["clear"]["observed"],
            pair_s, pair_o, true_enc, "cpu", batch_size=24)
        tail_paths = paths[24:]
        tail_base = core.make_base(tail_paths)
        tail_s, tail_o = core.pairings(tail_paths)
        tail_true = core.encode_true_frames(self.model, tail_base, "cpu")
        tail = core.evaluate_condition(
            self.model, self.probe, tail_base,
            obs["clear"]["observed"][24:].clone(),
            tail_s, tail_o, tail_true, "cpu", batch_size=24)
        for key in ("xy", "valid", "hits"):
            self.assertTrue(torch.equal(combined["arrays"][key][24:],
                                        tail["arrays"][key]))
        for key in s723.REJECT_KEYS:
            self.assertTrue(torch.equal(combined["arrays"]["reject"][key][24:],
                                        tail["arrays"]["reject"][key]))
        for branch in core.BRANCHES:
            self.assertTrue(torch.equal(combined["interventions"][branch]["xy"][24:],
                                        tail["interventions"][branch]["xy"]))
            self.assertTrue(torch.equal(combined["interventions"][branch]["valid"][24:],
                                        tail["interventions"][branch]["valid"]))
        self.assertTrue(combined["pp_native_equal"] and combined["tt_loop_equal"])
        self.assertTrue(tail["pp_native_equal"] and tail["tt_loop_equal"])

    def test_interventions_pp_tt_and_future_truth_does_not_change_prediction(self):
        ev = core.evaluate_condition(
            self.model, self.probe, self.base16, self.obs16["clear"]["observed"],
            self.pairS16, self.pairO16, self.true16, "cpu", batch_size=8)
        self.assertTrue(ev["pp_native_equal"])
        self.assertTrue(ev["tt_loop_equal"])
        # Perturb H6 and later truth frames; four-branch H6 inputs are H1..H5 only.
        base2 = dict(self.base16)
        future = self.base16["future_frames"].clone()
        future[:, 5:] = torch.zeros_like(future[:, 5:])
        base2["future_frames"] = future
        base2["targets"] = [t.clone() for t in self.base16["targets"]]
        base2["targets"][5] = torch.zeros_like(base2["targets"][5])
        ev2 = core.evaluate_condition(
            self.model, self.probe, base2, self.obs16["clear"]["observed"],
            self.pairS16, self.pairO16, self.true16, "cpu", batch_size=8)
        for branch in core.BRANCHES:
            self.assertTrue(torch.equal(ev["interventions"][branch]["xy"],
                                        ev2["interventions"][branch]["xy"]))
            self.assertTrue(torch.equal(ev["interventions"][branch]["valid"],
                                        ev2["interventions"][branch]["valid"]))
        # The true-frame module only encodes H1..H5.
        self.assertEqual(self.true16.shape[1], 5)

    def test_pair_sign_common_shift_abstention_and_summary_helpers(self):
        base = dict(velocity=torch.tensor([[.5, 0.], [1., 0.],
                                           [0., -.5], [0., -1.]], dtype=torch.double))
        pairs = [(0, 1), (2, 3)]
        valid = torch.ones((4,), dtype=torch.bool)
        hits = torch.zeros((4,), dtype=torch.bool)
        xy_ok = torch.tensor([[0., 0.], [.5, 0.], [0., 0.], [0., -.5]],
                             dtype=torch.double)
        cnt, masks = core._pair_classification(base, xy_ok, valid, hits, pairs, 1)
        self.assertEqual(cnt["separation_correct"], 2)
        self.assertEqual(cnt["pair_valid"], 2)
        self.assertEqual(masks["sep"], [True, True])
        # A common translation must not change relative separation or double hits
        # (it can still make absolute double hits fail via the hit mask).
        shifted = xy_ok + torch.tensor([2., 3.])
        cnt2, masks2 = core._pair_classification(base, shifted, valid, hits, pairs, 1)
        self.assertEqual(cnt2["separation_correct"], 2)
        self.assertEqual(masks2["sep"], [True, True])
        # Swapping fast/slow changes the signed vector and must fail separation.
        swapped = torch.tensor([[0., 0.], [-.5, 0.], [0., 0.], [0., .5]],
                               dtype=torch.double)
        cnt3, _ = core._pair_classification(base, swapped, valid, hits, pairs, 1)
        self.assertEqual(cnt3["separation_correct"], 0)
        # Abstention is legal: NaN pair is missing, not a fabricated hit.
        xy_nan = xy_ok.clone()
        xy_nan[0, 0] = float("nan")
        valid_nan = torch.tensor([True, True, True, True])
        cnt4, masks4 = core._pair_classification(base, xy_nan, valid_nan & torch.isfinite(xy_nan).all(-1),
                                                  hits, pairs, 1)
        self.assertEqual(cnt4["pair_valid"], 1)
        self.assertEqual(cnt4["missing_pair_valid"], 1)
        self.assertEqual(masks4["valid"], [False, True])
        stats = core._summary_stats(torch.tensor([float("nan"), 1.0]))
        self.assertEqual(stats["null_count"], 1)
        self.assertEqual(stats["median"], 1.0)
        ratio = core._ratio_or_null(torch.tensor([1.0]), torch.tensor([1e-9]))
        self.assertTrue(bool(torch.isnan(ratio).all()))
        with self.assertRaises(ValueError):
            core._pair_classification(base, xy_ok, valid, hits, [(0, 1)], 1)
        with self.assertRaises(ValueError):
            core._bits_count([True] * 100, [True] * 99)
        # Common translation can break absolute double hits while separation stays.
        hits_ok = torch.ones((4,), dtype=torch.bool)
        hits_shifted = torch.zeros((4,), dtype=torch.bool)
        c_abs, _ = core._pair_classification(base, xy_ok, valid, hits_ok, pairs, 1)
        c_shift, _ = core._pair_classification(base, shifted, valid, hits_shifted, pairs, 1)
        self.assertEqual(c_abs["double_count"], 2)
        self.assertEqual(c_shift["double_count"], 0)
        self.assertEqual(c_abs["separation_correct"], 2)
        self.assertEqual(c_shift["separation_correct"], 2)
        # Non-finite observations stop immediately; no rollout is attempted.
        bad_obs = self.obs16["clear"]["observed"].clone()
        bad_obs[0, 0, 0, 0, 0] = float("nan")
        with self.assertRaises(ValueError):
            core.evaluate_condition(
                self.model, self.probe, self.base16, bad_obs,
                self.pairS16, self.pairO16, self.true16, "cpu", batch_size=8)
        energy = core.readout.template_energy(self.probe)
        with self.assertRaises(ValueError):
            s723._decode_step(torch.full((1, 16, 32, 32), float("nan")),
                              self.probe, energy)
        with TemporaryDirectory() as td:
            bad_probe = Path(td) / "bad-probe.pt"
            torch.save((torch.zeros(2), torch.tensor([float("nan")])), bad_probe)
            with self.assertRaises(ValueError):
                runner._load_safe_probe(bad_probe)

    def test_motion_internal_and_intervention_summaries(self):
        ev = core.evaluate_condition(
            self.model, self.probe, self.base16, self.obs16["clear"]["observed"],
            self.pairS16, self.pairO16, self.true16, "cpu", batch_size=8)
        motion = core.summarize_motion(self.base16, ev["arrays"],
                                       self.pairS16, self.pairO16)
        self.assertIn("S", motion["1"])
        self.assertIn("O", motion["1"])
        self.assertEqual(motion["1"]["S"]["n_pairs"], 8)
        masks = core.motion_masks_from_arrays(
            self.base16, ev["arrays"], self.pairS16, self.pairO16)
        self.assertEqual(len(masks["1"]["S_valid"]), len(self.pairS16))
        for step in ("1", "6"):
            for pairing in ("S", "O"):
                self.assertEqual(
                    sum(masks[step][f"{pairing}_double"]),
                    motion[step][pairing]["double_count"])
                self.assertEqual(
                    sum(masks[step][f"{pairing}_sep"]),
                    motion[step][pairing]["separation_correct"])
                self.assertEqual(
                    sum(masks[step][f"{pairing}_valid"]),
                    motion[step][pairing]["pair_valid"])
        raw = {"clear": {arm: ev["arrays"] for arm in core.ARMS}}
        transitions = core.motion_transitions(
            self.base16, raw, self.pairS16, self.pairO16)
        self.assertIn("D_vs_B",
                      transitions["conditions"]["clear"]["1"])
        self.assertIn("D_vs_B",
                      transitions["conditions"]["clear"]["6"])
        black_l, black_h = core.black_baseline(self.model, "cpu")
        internal = core.summarize_internal_state(
            self.model, ev["arrays"]["learned"], ev["arrays"]["hidden"],
            black_l, black_h, self.pairS16)
        self.assertEqual(internal["h0_learned_pair_max_abs_diff"], 0.0)
        self.assertEqual(len(internal["steps"]), 9)
        bumped = ev["arrays"]["learned"].clone()
        slow0, fast0 = self.pairS16[0]
        bumped[fast0, 0] = bumped[fast0, 0] + 1e-9
        with self.assertRaises(ValueError):
            core.summarize_internal_state(
                self.model, bumped, ev["arrays"]["hidden"],
                black_l, black_h, self.pairS16)
        iv = dict(ev["interventions"], pp_native_equal=ev["pp_native_equal"],
                  tt_loop_equal=ev["tt_loop_equal"])
        with self.assertRaises(ValueError):
            core.summarize_interventions(ev["interventions"], self.base16,
                                         self.pairS16, self.pairO16)
        summary = core.summarize_interventions(iv, self.base16,
                                               self.pairS16, self.pairO16)
        self.assertTrue(summary["pp_native_equal"])
        self.assertIn("interactions", summary)
        self.assertEqual(summary["branches"]["PP"]["S"]["n_pairs"], 8)
        self.assertEqual(summary["consumed_index"], 4)
        self.assertEqual(summary["prediction_index"], 5)
        iv_masks = core.intervention_masks(ev["interventions"], self.base16,
                                            self.pairS16, self.pairO16)
        self.assertEqual(set(iv_masks), set(core.BRANCHES))
        self.assertEqual(len(iv_masks["PP"]["S_valid"]), 8)

    def test_miss_is_not_a_rejection(self):
        yes = torch.tensor([True, True])
        mixed = torch.tensor([False, True])
        result = core._bit_transition(mixed, yes, yes, yes)
        self.assertEqual((result["lost"], result["valid_to_reject"]), (1, 0))
        result = core._bit_transition(mixed, mixed, mixed, yes)
        self.assertEqual((result["lost"], result["valid_to_reject"]), (0, 1))

    def test_control_scope_and_partial_null(self):
        row = empty_seed_row(1)
        d = row["arms"]["D"]["conditions"]["clear"]
        d["motion_masks"]["6"]["S_double"] = [i < 5 for i in range(100)]
        d["motion"]["6"]["S"]["double_count"] = 5
        row["arms"]["A"]["real_readout"]["ok"] = False
        a = row["arms"]["A"]["conditions"]["clear"]
        a["motion_masks"]["6"]["S_valid"] = [i < 94 for i in range(100)]
        a["intervention_masks"]["TT"]["S_valid"] = [i < 94 for i in range(100)]
        report = core.decide_seed(row)["references"]["D"]
        self.assertTrue(report["readout_ok"])
        self.assertTrue(report["reproduction"]["S"]["supported"])
        self.assertEqual(report["movement"]["clear"]["common_counts"]["cross"], 100)
        self.assertEqual(report["recovery"]["common_pairs"], 100)
        d["motion_masks"]["6"]["S_valid"] = [i < 94 for i in range(100)]
        self.assertFalse(core._reproduction_seed(row, "D")["S"]["supported"])
        d["h0"]["P_over_S"]["null_count"] = 1
        self.assertFalse(core._spatial_seed(row, "D")["spatial_contrast"]["defined"])

    def test_output_must_not_be_inside_source(self):
        with TemporaryDirectory() as td:
            with self.assertRaisesRegex(ValueError, "outside the old archive"):
                runner.lock(Path(td), Path(td)/"new", device="cpu", public_test=True)

    def test_decision_common_control_boundaries_and_recovery(self):
        # Early/late/common-answer control: 95 common pairs pass, 94 confound.
        for n_common, supported in ((95, True), (94, False)):
            seed = empty_seed_row(1)
            for arm in core.ARMS:
                for cond in core.CONDITIONS:
                    c = seed["arms"][arm]["conditions"][cond]
                    for step in ("1", "6"):
                        c["motion_masks"][step]["S_valid"] = [i < n_common for i in range(100)]
                        c["motion"][step]["S"]["pair_valid"] = n_common
            c = seed["arms"]["C"]["conditions"]["clear"]
            y = seed["arms"]["D"]["conditions"]["clear"]
            # Original and common differences are both -5; only the common
            # valid-pair count changes (95 passes, 94 is coverage-confounded).
            c_bits = [i < n_common - 5 for i in range(100)]
            y_bits = [i < n_common for i in range(100)]
            c["motion_masks"]["1"]["S_sep"] = c_bits
            c["motion"]["1"]["S"]["separation_correct"] = sum(c_bits)
            y["motion_masks"]["1"]["S_sep"] = y_bits
            y["motion"]["1"]["S"]["separation_correct"] = sum(y_bits)
            c["motion_masks"]["6"]["S_double"] = [i < n_common - 5 for i in range(100)]
            c["motion"]["6"]["S"]["double_count"] = n_common - 5
            y["motion_masks"]["6"]["S_double"] = y_bits
            y["motion"]["6"]["S"]["double_count"] = n_common
            movement = core._movement_seed(seed, "D", "clear")
            self.assertEqual(movement["early_gap"]["supported"], supported)
            if not supported:
                self.assertTrue(movement["early_gap"]["common"]["coverage_confounded"])
        # Late gap requires preserved H1 and -10 H6 double difference; cross-step
        # common mask must also satisfy both and keep at least 95 pairs.
        seed_late = empty_seed_row(1)
        for arm in core.ARMS:
            for cond in core.CONDITIONS:
                c = seed_late["arms"][arm]["conditions"][cond]
                for step in ("1", "6"):
                    c["motion_masks"][step]["S_valid"] = [True] * 100
        c = seed_late["arms"]["C"]["conditions"]["clear"]
        y = seed_late["arms"]["D"]["conditions"]["clear"]
        c["motion_masks"]["1"]["S_sep"] = [True] * 98 + [False] * 2
        y["motion_masks"]["1"]["S_sep"] = [True] * 100
        c["motion_masks"]["6"]["S_double"] = [True] * 90 + [False] * 10
        y["motion_masks"]["6"]["S_double"] = [True] * 100
        c["motion"]["1"]["S"]["separation_correct"] = 98
        y["motion"]["1"]["S"]["separation_correct"] = 100
        c["motion"]["6"]["S"]["double_count"] = 90
        y["motion"]["6"]["S"]["double_count"] = 100
        late = core._movement_seed(seed_late, "D", "clear")["late_gap"]
        self.assertTrue(late["supported"])
        self.assertEqual(late["common"]["n"], 100)
        # Cross-step common mask drops below 95 while all differences stay at
        # their original values; only coverage confounding changes the result.
        for arm in core.ARMS:
            seed_late["arms"][arm]["conditions"]["clear"]["motion_masks"]["6"]["S_valid"] = (
                [True] * 94 + [False] * 6)
        c = seed_late["arms"]["C"]["conditions"]["clear"]
        y = seed_late["arms"]["D"]["conditions"]["clear"]
        c["motion_masks"]["1"]["S_sep"] = [True] * 92 + [False] * 8
        y["motion_masks"]["1"]["S_sep"] = [True] * 94 + [False] * 6
        c["motion_masks"]["6"]["S_double"] = [True] * 84 + [False] * 16
        y["motion_masks"]["6"]["S_double"] = [True] * 94 + [False] * 6
        late2 = core._movement_seed(seed_late, "D", "clear")["late_gap"]
        self.assertEqual(late2["original"]["h1_separation_diff"], -2)
        self.assertEqual(late2["original"]["h6_double_diff"], -10)
        self.assertEqual(late2["common"]["h1_separation_diff"], -2)
        self.assertEqual(late2["common"]["h6_double_diff"], -10)
        self.assertFalse(late2["supported"])
        self.assertTrue(late2["common"]["coverage_confounded"])
        # Common-mask length mismatch is fail-closed.
        with self.assertRaises(ValueError):
            core._common_mask([[True] * 100, [True] * 99])
        # Recovery: TP lead 10 and lead over PT 5; TT universal is excluded.
        seed = empty_seed_row(1)
        for arm in core.ARMS:
            c = seed["arms"][arm]["conditions"]["clear"]
            if arm == "C":
                counts = {"PP": 10, "TP": 20, "PT": 15, "TT": 22}
            else:
                counts = {"PP": 10, "TP": 10, "PT": 10, "TT": 10}
            for branch, count in counts.items():
                c["intervention_masks"][branch]["S_double"] = [i < count for i in range(100)]
            self.assertTrue(len(c["intervention_masks"]["PP"]["S_valid"]) == 100)
        rec = core._recovery_seed(seed, "D")
        self.assertTrue(rec["arms"]["C"]["TP"]["supported"])
        self.assertTrue(rec["differential_recovery_supported"])
        # TT is universal (all arms gain >=10) and C-D branch condition passes,
        # but C is not differentially better than the strongest other arm; the
        # universal TT effect must not become the decisive C route.
        seed3 = empty_seed_row(1)
        for arm in core.ARMS:
            c = seed3["arms"][arm]["conditions"]["clear"]
            counts = {"PP": 10, "TP": 10, "PT": 10, "TT": 60}
            if arm == "D":
                counts["TT"] = 20
            elif arm == "C":
                counts["TT"] = 25
            for branch, count in counts.items():
                c["intervention_masks"][branch]["S_double"] = [i < count for i in range(100)]
        rec2 = core._recovery_seed(seed3, "D")
        self.assertTrue(rec2["tt_universal_effect"])
        self.assertFalse(rec2["tt_specific_to_C"])
        self.assertTrue(rec2["tt_universal_excluded"])
        self.assertTrue(rec2["branch_conditions"]["TT"]["supported"])
        self.assertNotIn("TT", rec2["leading_branches"])
        # Ceiling disclosure when both arms are at 95+ positive pairs.
        seed4 = empty_seed_row(1)
        for arm in core.ARMS:
            c = seed4["arms"][arm]["conditions"]["clear"]
            for branch in core.BRANCHES:
                count = 100 if arm in ("C", "D") else 10
                c["intervention_masks"][branch]["S_double"] = (
                    [True] * count + [False] * (100 - count))
        rec_ceiling = core._recovery_seed(seed4, "D")
        self.assertTrue(rec_ceiling["ceiling_limit"])

    def test_decision_4_of_5_and_reference_labels(self):
        def fake_seed(seed, spatial, stability, repro_s=True, repro_o=True):
            def ref_block():
                return dict(
                    routes=dict(spatial_training=spatial,
                                rollout_stability=stability),
                    reproduction={
                        "S": dict(supported=repro_s,
                                  seeds=list(core.SEEDS) if repro_s else [],
                                  count=5 if repro_s else 0),
                        "O": dict(supported=repro_o,
                                  seeds=list(core.SEEDS) if repro_o else [],
                                  count=5 if repro_o else 0),
                    },
                    overall=dict(supported=bool(spatial or stability)),
                )
            return dict(
                seed=seed, readout_ok=True,
                references={"D": ref_block(), "B": ref_block()},
                clear_h6_double_by_arm={arm: 0 for arm in core.ARMS},
                clear_h6_loss_vs_A={arm: {
                    "original": {"candidate": 0, "reference": 0, "difference": 0,
                                 "passed": False},
                    "common": {"n": 100, "candidate": 0, "reference": 0,
                               "difference": 0, "passed": False,
                               "coverage_confounded": False},
                    "supported": False} for arm in ("B", "C", "D")})
        per_seed = {str(seed): empty_seed_row(seed) for seed in core.SEEDS}
        reports = [fake_seed(seed, seed <= 4, False) for seed in core.SEEDS]
        with patch.object(core, "decide_seed", side_effect=reports):
            decision = core.decide(per_seed)
        self.assertTrue(decision["references"]["D"]["routes"]["spatial_training"]["supported"])
        self.assertTrue(decision["references"]["B"]["routes"]["spatial_training"]["supported"])
        self.assertEqual(decision["label"], "spatial_training")
        self.assertFalse(decision["training_permission"])
        self.assertTrue(decision["v725_new_training_recommendation"])
        # Only 3/5 does not pass the threshold.
        reports3 = [fake_seed(seed, seed <= 3, False) for seed in core.SEEDS]
        with patch.object(core, "decide_seed", side_effect=reports3):
            decision3 = core.decide(per_seed)
        self.assertFalse(decision3["references"]["D"]["routes"]["spatial_training"]["supported"])
        self.assertEqual(decision3["label"], "unresolved")
        # D-only support is limited to teacher-target condition difference.
        def fake_seed_by_ref(seed, spatial):
            rep = fake_seed(seed, False, False)
            rep["references"]["D"]["routes"]["spatial_training"] = spatial
            rep["references"]["B"]["routes"]["spatial_training"] = False
            rep["references"]["D"]["overall"]["supported"] = spatial
            return rep
        reports_d = [fake_seed_by_ref(seed, seed <= 4) for seed in core.SEEDS]
        with patch.object(core, "decide_seed", side_effect=reports_d):
            decision_d = core.decide(per_seed)
        self.assertEqual(decision_d["label"],
                         "teacher_target_condition_difference_only")
        self.assertTrue(decision_d["limited_to_teacher_target_condition_difference"])
        self.assertFalse(decision_d["v725_new_training_recommendation"])
        # Different routes in the two references are reported as mixed.
        def fake_seed_disagree(seed):
            rep = fake_seed(seed, False, False)
            rep["references"]["D"]["routes"]["spatial_training"] = True
            rep["references"]["B"]["routes"]["rollout_stability"] = True
            return rep
        with patch.object(core, "decide_seed",
                          side_effect=[fake_seed_disagree(s) for s in core.SEEDS]):
            decision_mixed = core.decide(per_seed)
        self.assertEqual(decision_mixed["label"], "mixed")
        self.assertFalse(decision_mixed["v725_new_training_recommendation"])
        self.assertEqual(decision_mixed["d_only_routes"], ["spatial_training"])
        self.assertEqual(decision_mixed["b_only_routes"], ["rollout_stability"])
        # O-only reproduction is disclosed as pairing dependence.
        o_only_reports = [fake_seed(s, False, False, repro_s=False, repro_o=True)
                          for s in core.SEEDS]
        with patch.object(core, "decide_seed", side_effect=o_only_reports):
            decision_o = core.decide(per_seed)
        self.assertEqual(decision_o["references"]["D"]["pairing_dependency"], "O_only")
        self.assertEqual(decision_o["references"]["B"]["pairing_dependency"], "O_only")

    def test_old_summary_analysis_and_warning_counterexamples(self):
        with TemporaryDirectory() as td:
            info = build_synthetic_archive(Path(td) / "old")
            with patch_old_constants(info):
                old = runner.verify_old_archive(info["root"])
                self.assertEqual(old["summary_sha256"], info["summary_sha"])
                self.assertEqual(old["analysis"]["counts"], core.EXPECTED_OLD_COUNTS)
                entries = old["analysis"]["shrinkage"]["entries"]
                self.assertEqual(len(entries), 30)
                self.assertEqual(old["analysis"]["mechanism"]["1"]["A"]["steps"]["0"]
                                 ["overall"]["ratio"]["median"], 1.0)
                # plan.json was deliberately absent; the archive still verifies.
                self.assertFalse((info["root"] / "plan.json").exists())
        summary = build_old_summary()
        bad = deepcopy(summary)
        bad["runs"][0]["shrinkage"]["references"]["D"]["6"]["shrinkage_risk"] = (
            not bad["runs"][0]["shrinkage"]["references"]["D"]["6"]["shrinkage_risk"])
        with self.assertRaises(ValueError):
            core.analyze_old_summary(bad)
        bad2 = deepcopy(summary)
        bad2["comparison_checklist"]["per_seed"]["1"]["shrinkage"] = {}
        with self.assertRaises(ValueError):
            core.analyze_old_summary(bad2)
        bad3 = deepcopy(summary)
        bad3["rules"] = {"bad": True}
        with self.assertRaises(ValueError):
            core.analyze_old_summary(bad3)
        # Direct old-warning logical counterexample on the original shrinkage helper.
        arms = summary["runs"][0]["arms"]
        # Copy and make noise drop without signal/real/localization worsening.
        test_arms = deepcopy(arms)
        c = test_arms["C"]
        y = test_arms["D"]
        for step in ("0", "6"):
            c["mechanism"]["steps"][step]["overall"]["noise_diff_rms"]["median"] = 0.5
            y["mechanism"]["steps"][step]["overall"]["noise_diff_rms"]["median"] = 1.0
        for cond in ("clear", "noisy"):
            c["main"][cond]["6"]["double_count"] = y["main"][cond]["6"]["double_count"]
        report = s723.shrinkage_report(test_arms)
        self.assertTrue(report["references"]["D"]["6"]["bias_reduced"])
        self.assertFalse(report["references"]["D"]["6"]["shrinkage_risk"])
        c["main"]["clear"]["6"]["double_count"] = y["main"]["clear"]["6"]["double_count"] - 1
        report2 = s723.shrinkage_report(test_arms)
        self.assertTrue(report2["references"]["D"]["6"]["shrinkage_risk"])

    def test_old_archive_tamper_and_plan_independence(self):
        with TemporaryDirectory() as td:
            info = build_synthetic_archive(Path(td) / "old")
            with patch_old_constants(info):
                # Tampered checkpoint is refused before any model loading.
                weight = info["root"] / "train" / runner.CHECKPOINT_NAMES[0]
                weight.write_bytes(weight.read_bytes() + b"x")
                with self.assertRaises(ValueError):
                    runner.verify_old_archive(info["root"])
            info2 = build_synthetic_archive(Path(td) / "old2")
            with patch_old_constants(info2):
                (info2["root"] / "score" / "summary.json").write_text("{}")
                with self.assertRaises(ValueError):
                    runner.verify_old_archive(info2["root"])
            info3 = build_synthetic_archive(Path(td) / "old3")
            with patch_old_constants(info3):
                (info3["root"] / "binding.json").write_text("{}")
                with self.assertRaises(ValueError):
                    runner.verify_old_archive(info3["root"])
            # Nonfinite weights are refused by safe loading.
            bad = Path(td) / "bad.pt"
            torch.save({"w": torch.tensor([float("nan")])}, bad)
            with self.assertRaises(ValueError):
                runner._load_safe_state(bad)

    def test_lock_and_verify_new_aggregate_chain(self):
        with TemporaryDirectory() as td:
            root = Path(td) / "old"
            out = Path(td) / "out"
            info = build_synthetic_archive(root)
            with patch_old_constants(info):
                locked = runner.lock(root, out, device="cpu", public_test=True)
                self.assertEqual(len(locked["protocol_pin"]), 64)
                self.assertEqual(locked["old_summary_sha256"], info["summary_sha"])
                self.assertEqual(locked["old_binding_pin"], info["binding_sha"])
                cfg = json.loads((out / "protocol.json").read_text())
                self.assertEqual(cfg["old_archive"]["analysis_sha256"],
                                 locked["old_analysis_sha256"])
                with self.assertRaises(ValueError):
                    runner.lock(root, out, device="cpu", public_test=True)
                with self.assertRaises(ValueError):
                    runner.lock(root, Path(td) / "out2", device="cpu")
                with self.assertRaises(ValueError):
                    runner.diagnose(root, out, locked["protocol_pin"],
                                    device="cpu")
                per_seed = empty_per_seed()
                full = core.decide(per_seed)
                criteria = full.pop("per_seed_reports")
                analysis = core.analyze_old_summary(info["summary"])
                summary = dict(
                    version=core.VERSION, commit=cfg["commit"], base=core.BASE,
                    protocol_pin=locked["protocol_pin"],
                    old_summary_sha256=cfg["old"]["summary_sha256"],
                    old_binding_pin=cfg["old"]["binding_pin"],
                    old_plan_pin=cfg["old"]["plan_pin"],
                    old_commit=cfg["old"]["commit"],
                    old_archive=cfg["old_archive"], rules=cfg["rules"],
                    fixture=cfg["fixture"], environment=cfg["environment"],
                    baselines={cond: dict(
                        pixel_analytic_equal=True, pixel_analytic_max_abs=0.0,
                        static_hits=0, static_double=0)
                        for cond in core.CONDITIONS},
                    old_analysis=analysis,
                    per_seed=per_seed, criteria=criteria, decision=full,
                    optimizer_updates=0, scoring_optimizer_updates=0,
                    model_count=20, seed_count=5, window_count=200,
                    condition_count=3, sequences=12000,
                )
                summary_pin = runner._write_lock(out / "summary.json", summary)
                runner._write_pin(out / "summary.sha256", summary_pin)
                manifest = dict(
                    version=core.VERSION, protocol_pin=locked["protocol_pin"],
                    old_summary_sha256=cfg["old"]["summary_sha256"],
                    old_binding_pin=cfg["old"]["binding_pin"],
                    old_analysis_sha256=cfg["old_archive"]["analysis_sha256"],
                    files={"summary.json": summary_pin,
                           "protocol.json": locked["protocol_pin"]},
                )
                manifest_pin = runner._write_lock(out / "manifest.json", manifest)
                runner._write_pin(out / "manifest.sha256", manifest_pin)
                with self.assertRaises(ValueError):
                    runner.verify(out, locked["protocol_pin"], "0" * 64)
                # A changed decision must fail recomputation without claiming verify.
                tampered = deepcopy(summary)
                tampered["decision"] = deepcopy(summary["decision"])
                tampered["decision"]["label"] = "mixed"
                (out / "summary.json").unlink()
                (out / "summary.sha256").unlink()
                tampered_pin = runner._write_lock(out / "summary.json", tampered)
                runner._write_pin(out / "summary.sha256", tampered_pin)
                (out / "manifest.json").unlink()
                (out / "manifest.sha256").unlink()
                tampered_manifest = deepcopy(manifest)
                tampered_manifest["files"]["summary.json"] = tampered_pin
                tampered_manifest_pin = runner._write_lock(
                    out / "manifest.json", tampered_manifest)
                runner._write_pin(out / "manifest.sha256", tampered_manifest_pin)
                with self.assertRaises(ValueError):
                    runner.verify(out, locked["protocol_pin"], tampered_manifest_pin)
                self.assertFalse((out / "locks" / "verify.lock").exists())
                (out / "summary.json").unlink()
                (out / "summary.sha256").unlink()
                (out / "manifest.json").unlink()
                (out / "manifest.sha256").unlink()
                summary_pin = runner._write_lock(out / "summary.json", summary)
                runner._write_pin(out / "summary.sha256", summary_pin)
                manifest["files"]["summary.json"] = summary_pin
                manifest_pin = runner._write_lock(out / "manifest.json", manifest)
                runner._write_pin(out / "manifest.sha256", manifest_pin)
                verified = runner.verify(out, locked["protocol_pin"], manifest_pin)
                self.assertTrue(verified["verified"])
                self.assertFalse(verified["inference_repeated"])
                self.assertEqual(verified["optimizer_updates"], 0)
                self.assertTrue((out / "verification.json").is_file())
                with self.assertRaises(ValueError):
                    runner.verify(out, locked["protocol_pin"], manifest_pin)

    def test_preflight_and_self_test_cpu_real_path(self):
        result = runner.self_test()
        checks = result["checks"]
        self.assertEqual(result["environment"]["device"], "cpu")
        self.assertEqual(checks["optimizer_updates"], 0)
        self.assertEqual(checks["archive_reads"], 0)
        self.assertTrue(checks["cpu_repeat_equal"])
        self.assertTrue(checks["pp_native_equal"])
        self.assertTrue(checks["tt_loop_equal"])
        self.assertTrue(checks["noise_group_pixel_identical"])
        self.assertTrue(checks["baseline_pixel_analytic_equal"])
        self.assertTrue(checks["baseline_static_zero"])
        self.assertFalse(checks["cpu_cuda_checked"])
        self.assertIsNone(checks["cpu_cuda_equal"])
        self.assertEqual(result["archive_reads"], 0)
        self.assertEqual(result["optimizer_updates"], 0)
        self.assertFalse(result["formal_split_drawn"])


if __name__ == "__main__":
    unittest.main()
