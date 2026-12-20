# SPDX-FileCopyrightText: 2026 ljm-233
# SPDX-License-Identifier: AGPL-3.0-only
"""Public CPU regression tests for V7.3.0; no private archive or weights."""
from copy import deepcopy
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch
import json
import shutil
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
from experiments import motion_v724 as v724
from experiments import motion_v730 as core
from experiments import motion_v730_run as runner
from experiments import two_frame_motion as v1


def make_masks(count):
    return [i < count for i in range(core.PAIRS)]


def empty_condition_entry():
    z = [False] * core.PAIRS
    t = [True] * core.PAIRS
    return dict(decision_masks={
        branch: {
            "6": {"double": list(z), "valid": list(t)},
            "8": {"double": list(z), "valid": list(t)},
        } for branch in core.BRANCHES
    })


def empty_seed_row(seed):
    cond = empty_condition_entry()
    full = {"total": core.WINDOWS, "valid": core.WINDOWS, "hits": core.WINDOWS}
    real = {step: dict(full) for step in ("5", "6", "8")}
    return dict(
        seed=seed,
        arms={
            arm: dict(
                real_readout=deepcopy(real),
                conditions={c: deepcopy(cond) for c in core.CONDITIONS},
            ) for arm in core.ARMS
        },
    )


def empty_per_seed():
    return {str(seed): empty_seed_row(seed) for seed in core.SEEDS}


def set_branch_count(row, arm, cond, step, branch, count):
    entry = row["arms"][arm]["conditions"][cond]
    entry["decision_masks"][branch][str(step)]["double"] = make_masks(count)


class VisualContractV730(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        old_threads = torch.get_num_threads()
        cls.addClassCleanup(torch.set_num_threads, old_threads)
        torch.set_num_threads(1)
        cls.model = train723.engine.fresh(42).eval().requires_grad_(False)
        seen = {}
        for path in d723.family(*d723.ANCHORS[4]):
            seen.setdefault(path[4], path)
        cls.probe = s723.calibrate(cls.model, list(seen.values()))
        cls.paths = list(core.fixture_paths())[:40]
        cls.base = core.make_base(cls.paths)
        cls.obs = core.condition_observations(cls.base, check_reference=False)
        cls.pair_s, cls.pair_o = core.pairings(cls.paths)
        cls.true_enc = core.encode_true_all(cls.model, cls.base, "cpu")
        cls.ev = core.evaluate_condition_v730(
            cls.model, cls.probe, cls.base, cls.obs["clear"]["observed"],
            cls.true_enc, "cpu", cls.pair_s, cls.pair_o,
            batch_size=core.BATCH, return_raw=True, check_explicit_111=True)

    def test_fixture_audit_hashes_phases_and_noise_reference(self):
        audit = core.fixture_audit()
        self.assertEqual(audit["paths"], 256)
        self.assertEqual(audit["positions"], 32)
        self.assertEqual(audit["unique_histories"], 256)
        self.assertEqual(audit["unique_frames"], 1084)
        self.assertEqual(audit["history_sha256"], core.EXPECTED_HISTORY_HASH)
        self.assertEqual(audit["full14_sha256"], core.EXPECTED_FULL_HASH)
        self.assertEqual(audit["old_v723_overlap"], 0)
        self.assertEqual(audit["old_v724_overlap"], 0)
        self.assertEqual(audit["phases"], 16)
        self.assertEqual(audit["pair_S"], 128)
        self.assertEqual(audit["pair_O"], 128)
        pair_s, pair_o = core.pairings()
        self.assertEqual(len(pair_s), 128)
        self.assertEqual(len(pair_o), 128)
        # S pairs are same-direction explicit indices; pair aggregation never
        # assumes adjacency (some S pairs are non-adjacent).
        paths = list(core.fixture_paths())
        nonadjacent = 0
        for slow, fast in pair_s:
            self.assertEqual(paths[slow][4], paths[fast][4])
            if abs(slow - fast) != 1:
                nonadjacent += 1
            vs = (paths[slow][4][0] - paths[slow][3][0],
                  paths[slow][4][1] - paths[slow][3][1])
            vf = (paths[fast][4][0] - paths[fast][3][0],
                  paths[fast][4][1] - paths[fast][3][1])
            self.assertEqual(vs[0] ** 2 + vs[1] ** 2, 1)
            self.assertEqual(vf[0] ** 2 + vf[1] ** 2, 4)
            self.assertEqual((vs[0], vs[1]), (vf[0] // 2, vf[1] // 2))
        self.assertGreater(nonadjacent, 0)
        # O keeps the original-order adjacent reference definition, while all
        # aggregation uses explicit pair indices rather than assuming adjacency.
        for i, pair in enumerate(pair_o):
            self.assertEqual(pair, (2 * i, 2 * i + 1))
        base = core.make_base()
        obs = core.condition_observations(base)
        self.assertEqual(obs["clear"]["stats"]["history_sha256"],
                         core.EXPECTED_CLEAR_HISTORY_DIGEST)
        self.assertEqual(obs["noise_73001"]["stats"]["history_sha256"],
                         core.EXPECTED_NOISE_HISTORY_DIGEST)
        self.assertTrue(obs["noise_73001"]["stats"]["group_pixel_identical"])
        self.assertTrue(obs["noise_73001"]["stats"]["history_unchanged"])
        baseline = core.verify_condition_baselines(base, obs)
        for block in baseline.values():
            self.assertTrue(block["pixel_analytic_equal"])
            self.assertEqual(block["static_hits"], 0)
            self.assertEqual(block["static_double"], 0)

    def test_reference_kernel_checks_000_r_identity_raw4_and_111(self):
        checks = self.ev["checks"]
        for key in ("native_000_equal", "native_delta_equal", "r_identity_ok",
                    "raw4_negative_ok", "continuous_identity_ok",
                    "explicit_111_equal"):
            self.assertTrue(checks[key], key)
        self.assertTrue(checks["explicit_111_checked"])
        self.assertLessEqual(checks["r_identity_max_abs"], 1e-6)
        self.assertLessEqual(checks["continuous_identity_max_abs"], 1e-6)
        raw = self.ev["raw"]
        self.assertEqual(set(raw["branch_arrays"]), set(core.BRANCHES))
        for branch in core.BRANCHES:
            self.assertEqual(raw["branch_arrays"][branch]["xy"].shape, (40, 3, 2))
            self.assertEqual(raw["branch_arrays"][branch]["valid"].shape, (40, 3))
        self.assertEqual(raw["native_arrays"]["xy"].shape, (40, 5, 2))
        # Direct kernel R identity on one batch.
        z5 = torch.randn(3, 16, 32, 32)
        m4 = torch.randn(3, 16, 32, 32)
        y5 = torch.randn(3, 16, 32, 32)
        mt4 = torch.randn(3, 16, 32, 32)
        out = core.fork5(self.model, z5, m4, y5, mt4)
        for u, m in ((0, 0), (0, 1), (1, 0), (1, 1)):
            self.assertTrue(torch.equal(out[f"0{u}{m}"][0], out[f"1{u}{m}"][0]))
            self.assertTrue(torch.equal(out[f"0{u}{m}"][1], out[f"1{u}{m}"][1]))
            diff = out[f"1{u}{m}"][2][:, 0] - out[f"0{u}{m}"][2][:, 0]
            torch.testing.assert_close(diff.double(), (y5 - z5).double(),
                                       atol=core.IDENTITY_ATOL, rtol=core.IDENTITY_RTOL)
        # Independent chronological 111 loop shape/finite check.
        true_b = self.true_enc[:4]
        x = self.obs["clear"]["observed"][:4]
        h_exp, d_exp, zs_exp = core.explicit_111(self.model, x, true_b[:, :5])
        self.assertEqual(zs_exp.shape, (4, 3, 16, 32, 32))
        self.assertTrue(bool(torch.isfinite(d_exp).all()))

    def test_future_perturbation_and_tail_batch(self):
        base2 = dict(self.base)
        future = self.base["future_frames"].clone()
        future[:, 5:] = torch.zeros_like(future[:, 5:])
        base2["future_frames"] = future
        base2["targets"] = list(self.base["targets"])
        # Future truth encodings must actually change and enter only error stats,
        # never branch predictions.
        true_enc2 = core.encode_true_all(self.model, base2, "cpu")
        self.assertFalse(torch.equal(true_enc2[:, 5:], self.true_enc[:, 5:]))
        self.assertTrue(torch.equal(true_enc2[:, :5], self.true_enc[:, :5]))
        ev2 = core.evaluate_condition_v730(
            self.model, self.probe, base2, self.obs["clear"]["observed"],
            true_enc2, "cpu", self.pair_s, self.pair_o,
            batch_size=core.BATCH, return_raw=True, check_explicit_111=True)
        for branch in core.BRANCHES:
            a = self.ev["raw"]["branch_arrays"][branch]
            b = ev2["raw"]["branch_arrays"][branch]
            self.assertTrue(torch.equal(a["valid"], b["valid"]))
            both = a["valid"] & b["valid"]
            if bool(both.any()):
                self.assertTrue(torch.equal(a["xy"][both], b["xy"][both]))
            for key in s723.REJECT_KEYS:
                self.assertTrue(torch.equal(a["reject"][key], b["reject"][key]))
        # 24 + tail 16 batch ordering: tail slice matches standalone tail.
        tail_paths = self.paths[24:]
        tail_base = core.make_base(tail_paths)
        tail_obs = self.obs["clear"]["observed"][24:].clone()
        tail_s, tail_o = core.pairings(tail_paths)
        tail_true = core.encode_true_all(self.model, tail_base, "cpu")
        tail_ev = core.evaluate_condition_v730(
            self.model, self.probe, tail_base, tail_obs, tail_true, "cpu",
            tail_s, tail_o, batch_size=core.BATCH, return_raw=True,
            check_explicit_111=True)
        for branch in core.BRANCHES:
            for key in ("xy", "valid", "hits"):
                self.assertTrue(torch.equal(
                    self.ev["raw"]["branch_arrays"][branch][key][24:],
                    tail_ev["raw"]["branch_arrays"][branch][key]))
        for key in ("xy", "valid", "hits"):
            self.assertTrue(torch.equal(self.ev["raw"]["native_arrays"][key][24:],
                                        tail_ev["raw"]["native_arrays"][key]))

    def test_metrics_denominators_effects_and_continuity(self):
        ev = {k: v for k, v in self.ev.items() if k != "raw"}
        json.dumps(ev, allow_nan=False)
        self.assertEqual(set(ev["branch_metrics"]), set(core.BRANCHES))
        for branch in core.BRANCHES:
            block = ev["branch_metrics"][branch]
            self.assertEqual(set(block), {"6", "7", "8"})
            for step in ("6", "7", "8"):
                self.assertEqual(block[step]["S"]["n_pairs"], len(self.pair_s))
                self.assertEqual(block[step]["O"]["n_pairs"], len(self.pair_o))
        self.assertEqual(set(ev["native_000_h1_h5"]), {"1", "2", "3", "4", "5"})
        self.assertEqual(set(ev["quadrants"]), set(core.BRANCHES))
        self.assertEqual(set(ev["quadrants"]["000"]), {"0", "1", "2", "3"})
        self.assertEqual(set(ev["behavioral_effects"]), {"6", "7", "8"})
        self.assertIn("RU_M0", ev["behavioral_effects"]["6"]["S_double"]["interactions_second"])
        self.assertIn("RUM", ev["behavioral_effects"]["6"]["S_double"]["interactions_third"])
        self.assertIn("h6_gained_kept_to_h8", ev["continuity"]["100"]["single"])
        self.assertIn("triple_double", ev["continuity"]["100"]["pairs"]["S"])
        self.assertEqual(len(ev["decision_masks"]), len(core.BRANCHES))
        for branch in core.BRANCHES:
            for step in ("6", "8"):
                self.assertEqual(len(ev["decision_masks"][branch][step]["double"]),
                                 len(self.pair_s))
                self.assertEqual(len(ev["decision_masks"][branch][step]["valid"]),
                                 len(self.pair_s))
        # Continuous identity stats include raw and learned channel groups.
        self.assertIn("step1.raw4.mse_e", ev["continuous"])
        self.assertIn("step8.learned.cross", ev["continuous"])
        self.assertIn("h6_delta_error.UM_00.learned.mse", ev["continuous"])
        self.assertIn("h6_branch_error.111.learned.cosine", ev["continuous"])

    def test_missing_wrong_nonfinite_and_json_safety(self):
        # Real rejection (NaN) vs valid miss (far coordinate) separation.
        base = self.base
        xy = torch.zeros((4, 2), dtype=torch.double)
        valid = torch.tensor([True, True, True, False])
        hits = torch.tensor([False, False, False, False])
        counts, masks = core._pair_counts(base, xy, valid, hits, [(0, 1), (2, 3)], 1)
        self.assertEqual(counts["pair_valid"], 1)
        self.assertEqual(counts["missing_pair_valid"], 1)
        self.assertEqual(counts["double_count"], 0)
        self.assertEqual(masks["valid"], [True, False])
        # Nonfinite forecast stops; legal rejection remains double NaN internally.
        energy = v724.readout.template_energy(self.probe)
        with self.assertRaises(ValueError):
            s723._decode_step(torch.full((1, 16, 32, 32), float("nan")),
                              self.probe, energy)
        # A rejected pair must be double-NaN, not one finite coordinate.
        bad_xy = torch.tensor([[float("nan"), 1.0]], dtype=torch.double)
        bad_flags = {k: torch.tensor([True]) for k in s723.REJECT_KEYS}
        with patch.object(core.s723, "_decode_step", return_value=(bad_xy, bad_flags)):
            with self.assertRaises(ValueError):
                core._decode_z(torch.zeros((1, 16, 32, 32)), self.probe, energy)
        # Legal rejected double-NaN rows count as missing, never as hits.
        n = self.base["n"]
        nan_xy = torch.full((n, 2), float("nan"), dtype=torch.double)
        def rejected_decode(z, _probe, _energy):
            m = z.shape[0]
            return (nan_xy[:m],
                    {k: torch.ones(m, dtype=torch.bool) for k in s723.REJECT_KEYS})
        with patch.object(core, "_decode_z", side_effect=rejected_decode):
            ro = core.real_readout_all(self.model, self.probe, self.base,
                                       self.true_enc, "cpu")
        for step in ("1", "5", "6", "8"):
            self.assertEqual(ro[step]["valid"], 0)
            self.assertEqual(ro[step]["hits"], 0)
        self.assertFalse(ro["eligible_h5_h6"])
        self.assertFalse(ro["eligible_h8"])
        # Nonfinite branch delta stops instead of producing a score.
        tiny_paths = list(core.fixture_paths())[:8]
        tiny_base = core.make_base(tiny_paths)
        tiny_obs = core.condition_observations(tiny_base, check_reference=False)
        tiny_s, tiny_o = core.pairings(tiny_paths)
        tiny_true = core.encode_true_all(self.model, tiny_base, "cpu")
        real_fork = core.fork5
        def bad_fork(model, z5, m4, y5, mt4):
            out = real_fork(model, z5, m4, y5, mt4)
            h5, delta, zs = out["000"]
            out["000"] = (h5, torch.full_like(delta, float("nan")), zs)
            return out
        with patch.object(core, "fork5", side_effect=bad_fork):
            with self.assertRaises(ValueError):
                core.evaluate_condition_v730(
                    self.model, self.probe, tiny_base, tiny_obs["clear"]["observed"],
                    tiny_true, "cpu", tiny_s, tiny_o, batch_size=core.BATCH)
        stats = core._summary_stats(torch.tensor([float("nan"), 1.0]))
        self.assertEqual(stats["null_count"], 1)
        # Missing-pair lower bound and direction.
        cand = {"double": make_masks(13), "valid": [True] * core.PAIRS}
        ref = {"double": [False] * core.PAIRS,
               "valid": [True] * (core.PAIRS - 1) + [False]}
        cmp = core.compare_masks(cand, ref, 13)
        self.assertTrue(cmp["raw_pass"])
        self.assertTrue(cmp["common_pass"])
        self.assertFalse(cmp["lower_pass"])
        self.assertTrue(cmp["coverage_sensitive"])
        self.assertEqual((cmp["range_lower"], cmp["range_upper"]), (12, 13))
        # Valid miss vs hit is not counted as rejection; legal NaN coordinates
        # are represented by null stats/counts, never JSON NaN.
        self.assertEqual(core.synthetic_checks()["missing_bounds"], True)

    def test_decision_13_7_4_bounds_sustainability_and_independent_arms(self):
        per = empty_per_seed()
        for seed in (1, 2, 3, 4):
            row = per[str(seed)]
            set_branch_count(row, "A", "clear", 6, "100", 13)
            set_branch_count(row, "A", "clear", 8, "100", 7)
        d = core.decide(per)
        self.assertEqual(d["primary_route"], "R")
        self.assertEqual(d["primary_supported_labels"], ["R"])
        self.assertTrue(d["primary_sustained_to_h8"]["R"])
        self.assertFalse(d["training_permission"])
        # 3/5 does not support.
        per3 = empty_per_seed()
        for seed in (1, 2, 3):
            set_branch_count(per3[str(seed)], "A", "clear", 6, "100", 13)
        self.assertEqual(core.decide(per3)["primary_route"], "unresolved")
        # 13/12 and 7/6 boundaries: 12 fails lead; 13 vs other 6 fails lead.
        per_bad = empty_per_seed()
        for seed in (1, 2, 3, 4):
            row = per_bad[str(seed)]
            set_branch_count(row, "A", "clear", 6, "100", 12)
        self.assertNotIn("R", core.decide(per_bad)["primary_supported_labels"])
        per_bad2 = empty_per_seed()
        for seed in (1, 2, 3, 4):
            row = per_bad2[str(seed)]
            set_branch_count(row, "A", "clear", 6, "100", 13)
            set_branch_count(row, "A", "clear", 6, "010", 7)
        self.assertNotIn("R", core.decide(per_bad2)["primary_supported_labels"])
        # Missing-pair lower bound: valid count 127 on reference yields lower 12.
        per_cov = empty_per_seed()
        for seed in (1, 2, 3, 4):
            row = per_cov[str(seed)]
            set_branch_count(row, "A", "clear", 6, "100", 13)
            row["arms"]["A"]["conditions"]["clear"]["decision_masks"]["000"]["6"]["valid"] = (
                [True] * 127 + [False])
        labels = core.decide(per_cov)["primary_supported_labels"]
        self.assertNotIn("R", labels)
        # H8 not sustained: only 3 of 4 supporting seeds pass H8 (7 needed).
        per_h8 = empty_per_seed()
        for seed in (1, 2, 3, 4, 5):
            row = per_h8[str(seed)]
            set_branch_count(row, "A", "clear", 6, "100", 13)
            if seed <= 3:
                set_branch_count(row, "A", "clear", 8, "100", 7)
        d_h8 = core.decide(per_h8)
        self.assertEqual(d_h8["primary_route"], "R")
        self.assertFalse(d_h8["primary_sustained_to_h8"]["R"])
        h8_block = d_h8["primary_result"]["sustained_to_h8"]["R"]
        self.assertEqual(h8_block["status"], "not_confirmed")
        self.assertIn(4, h8_block["net_gain_smaller_seeds"])
        self.assertIn("h6_headroom_min", h8_block)
        self.assertIn("h8_headroom_min", h8_block)
        # Exactly 6 at H8 fails the +7 boundary; 7 passes on three others.
        per_h8_6 = deepcopy(per)
        per_h8_6["1"]["arms"]["A"]["conditions"]["clear"]["decision_masks"]["100"]["8"]["double"] = (
            make_masks(6))
        self.assertFalse(core.decide(per_h8_6)["primary_sustained_to_h8"]["R"])
        # Coverage-sensitive H8: raw 7 but one missing reference pair gives lower 6.
        per_h8_cov = deepcopy(per)
        row = per_h8_cov["1"]["arms"]["A"]["conditions"]["clear"]
        row["decision_masks"]["000"]["8"]["valid"] = [True] * (core.PAIRS - 1) + [False]
        self.assertFalse(core.decide(per_h8_cov)["primary_sustained_to_h8"]["R"])
        cov_block = core.decide(per_h8_cov)["primary_result"]["sustained_to_h8"]["R"]
        self.assertIn(1, cov_block["coverage_sensitive_seeds"])
        # Sample swap present while still passing the H8 count threshold.
        per_swap = deepcopy(per)
        base_h8 = [i < 5 for i in range(core.PAIRS)]
        branch_h8 = [i < 16 for i in range(core.PAIRS)]
        base_h8[16] = True
        branch_h8[15] = True
        for seed in (1, 2, 3, 4):
            entry = per_swap[str(seed)]["arms"]["A"]["conditions"]["clear"]
            entry["decision_masks"]["000"]["8"]["double"] = list(base_h8)
            entry["decision_masks"]["100"]["8"]["double"] = list(branch_h8)
        d_swap = core.decide(per_swap)
        self.assertTrue(d_swap["primary_sustained_to_h8"]["R"])
        swap_block = d_swap["primary_result"]["sustained_to_h8"]["R"]
        self.assertEqual(swap_block["sample_swap_seeds"], [1, 2, 3, 4])
        self.assertGreater(swap_block["h8_headroom_min"], 0)
        # H8 real-frame readout fails on one supporter -> only 3 sustain.
        per_ro = deepcopy(per)
        per_ro["1"]["arms"]["A"]["real_readout"]["8"]["hits"] = core.WINDOWS - 1
        self.assertFalse(core.decide(per_ro)["primary_sustained_to_h8"]["R"])
        # Joint-only route when RU reaches 13 over 000 and 7 over single swaps.
        per_joint = empty_per_seed()
        for seed in (1, 2, 3, 4):
            row = per_joint[str(seed)]
            set_branch_count(row, "A", "clear", 6, "110", 13)
            set_branch_count(row, "A", "clear", 8, "110", 7)
        d_j = core.decide(per_joint)
        self.assertEqual(d_j["primary_route"], "joint_only")
        self.assertIn("RU_extra", d_j["primary_supported_labels"])
        # B/clear and A/noise independent outputs do not affect primary A/clear.
        per_ind = empty_per_seed()
        for seed in (1, 2, 3, 4):
            set_branch_count(per_ind[str(seed)], "A", "clear", 6, "100", 13)
            set_branch_count(per_ind[str(seed)], "B", "clear", 6, "010", 13)
            set_branch_count(per_ind[str(seed)], "A", "noise_73001", 6, "001", 13)
            set_branch_count(per_ind[str(seed)], "C", "clear", 6, "110", 13)
            set_branch_count(per_ind[str(seed)], "D", "noise_73001", 6, "111", 13)
        d_ind = core.decide(per_ind)
        self.assertEqual(d_ind["primary_route"], "R")
        self.assertEqual(set(d_ind["independent"]),
                         {f"{a}/{c}" for a in core.ARMS for c in core.CONDITIONS})
        self.assertEqual(d_ind["independent"]["B/clear"]["route"], "U")
        self.assertEqual(d_ind["independent"]["A/noise_73001"]["route"], "M")
        self.assertEqual(d_ind["independent"]["C/clear"]["route"], "joint_only")
        self.assertIn("RU_extra", d_ind["independent"]["C/clear"]["supported_labels"])
        self.assertEqual(d_ind["independent"]["D/noise_73001"]["route"], "joint_only")
        self.assertIn("RUM_extra",
                      d_ind["independent"]["D/noise_73001"]["supported_labels"])
        # Ineligible seed does not vote; denominator remains 5.
        per_inel = deepcopy(per)
        per_inel["1"]["arms"]["A"]["real_readout"]["5"]["valid"] = core.WINDOWS - 1
        self.assertEqual(core.decide(per_inel)["primary_result"]["support"]["R"]["count"], 3)
        self.assertEqual(core.decide(per_inel)["primary_route"], "unresolved")

    def test_old_endpoint_mapping_and_block_compare(self):
        z5 = torch.randn(4, 16, 32, 32)
        m4 = torch.randn(4, 16, 32, 32)
        y5 = torch.randn(4, 16, 32, 32)
        mt4 = torch.randn(4, 16, 32, 32)
        eps = core._old_endpoints(self.model, z5, m4, y5, mt4)
        fork = core.fork5(self.model, z5, m4, y5, mt4)
        self.assertEqual(set(eps), set(core.OLD_BRANCHES))
        for old_branch, branch in core.OLD_ENDPOINT_BRANCH.items():
            self.assertTrue(torch.equal(eps[old_branch], fork[branch][2][:, 0]))
        summary = dict(valid=1, hits=0, S={"n_pairs": 1}, O={"n_pairs": 1})
        masks = {"S_valid": [True], "S_double": [False], "S_sep": [False],
                 "O_valid": [True], "O_double": [False], "O_sep": [False]}
        computed = dict(summary=deepcopy(summary), masks=deepcopy(masks))
        self.assertEqual(core.compare_old_domain_block(
            computed, summary, masks), (True, None))
        bad_masks = deepcopy(masks)
        bad_masks["S_double"] = [True]
        self.assertEqual(core.compare_old_domain_block(
            computed, summary, bad_masks), (False, "masks"))
        bad_summary = deepcopy(summary)
        bad_summary["hits"] = 1
        self.assertEqual(core.compare_old_domain_block(
            computed, bad_summary, masks), (False, "summary"))

    def test_public_protocol_and_runner_helpers(self):
        cfg = runner.protocol()
        self.assertEqual(cfg["version"], core.VERSION)
        self.assertEqual(cfg["base"], core.BASE)
        self.assertEqual(cfg["target_branch"], core.TARGET_BRANCH)
        self.assertEqual(len(cfg["commit"]), 40)
        for rel, digest in cfg["source_files"].items():
            self.assertEqual(v1.digest(runner.REPO / rel), digest, rel)
        self.assertIn("experiments/motion_v730.py", cfg["source_files"])
        self.assertIn("tests/test_shared_visual_v730.py", cfg["source_files"])
        self.assertEqual(cfg["fixture"]["audit"]["paths"], 256)
        self.assertEqual(cfg["fixture"]["audit"]["pair_S"], 128)
        self.assertEqual(cfg["old_v724"]["summary_sha256"], core.V724_SUMMARY_SHA256)
        self.assertEqual(cfg["old_v724"]["manifest_sha256"], core.V724_MANIFEST_SHA256)
        self.assertEqual(cfg["old_v724"]["verification_sha256"],
                         core.V724_VERIFICATION_SHA256)
        with TemporaryDirectory() as td:
            root = Path(td)
            with self.assertRaises(ValueError):
                runner.lock(root, root, root / "out", device="cpu", public_test=True)
            with self.assertRaises(ValueError):
                runner._read_lock(root / "missing.json", "0" * 64)
            lock_root = root / "locktest"
            lock_root.mkdir()
            (lock_root / "locks").mkdir()
            pin = runner._write_lock(lock_root / "protocol.json", {"version": core.VERSION})
            runner._claim(lock_root, "lock", pin)
            with self.assertRaises(ValueError):
                runner._claim(lock_root, "lock", pin)

    def test_verify_v724_output_minimal_chain_and_tamper(self):
        with TemporaryDirectory() as td:
            root = Path(td)
            proto = dict(version=core.V724_VERSION, base=core.V724_BASE,
                         commit=core.V724_COMMIT,
                         environment={"device": "cpu"},
                         old={"summary_sha256": "a" * 64,
                              "binding_pin": "b" * 64},
                         old_archive={"checkpoint_sha256": {n: "0" * 64
                                                            for n in runner.CHECKPOINT_NAMES},
                                      "probe_sha256": {n: "1" * 64
                                                       for n in runner.CHECKPOINT_NAMES}})
            (root / "protocol.json").write_text(json.dumps(proto))
            ppin = v1.digest(root / "protocol.json")
            summary = dict(version=core.V724_VERSION, base=core.V724_BASE,
                           commit=core.V724_COMMIT, protocol_pin=ppin,
                           old_summary_sha256="a" * 64,
                           old_binding_pin="b" * 64,
                           old_archive=proto["old_archive"],
                           environment={"device": "cpu"},
                           decision={"label": core.V724_DECISION_LABEL})
            (root / "summary.json").write_text(json.dumps(summary))
            spin = v1.digest(root / "summary.json")
            manifest = dict(version=core.V724_VERSION, protocol_pin=ppin,
                            files={"summary.json": spin, "protocol.json": ppin})
            (root / "manifest.json").write_text(json.dumps(manifest))
            mpin = v1.digest(root / "manifest.json")
            verification = dict(
                version=core.V724_VERSION, protocol_pin=ppin,
                manifest_pin=mpin, summary_pin=spin, verified=True,
                optimizer_updates=0, inference_repeated=False,
                old_archive_reads=0, recomputed_decision=summary["decision"])
            (root / "verification.json").write_text(json.dumps(verification))
            vpin = v1.digest(root / "verification.json")
            with patch.object(core, "V724_SUMMARY_SHA256", spin), \
                 patch.object(core, "V724_MANIFEST_SHA256", mpin), \
                 patch.object(core, "V724_VERIFICATION_SHA256", vpin):
                out = runner.verify_v724_output(root)
                self.assertEqual(out["summary_sha256"], spin)
                (root / "summary.json").write_text(json.dumps(dict(summary, decision={"label": "R"})))
                with self.assertRaises(ValueError):
                    runner.verify_v724_output(root)

    def test_verify_new_aggregate_chain_and_tamper(self):
        with TemporaryDirectory() as td:
            out = Path(td) / "out"
            cfg = runner.protocol()
            env = fast_env = {"device": "cpu", "torch": str(torch.__version__),
                              "precision": "fp32", "deterministic": True,
                              "tf32": False, "amp": False,
                              "cuda_deterministic": False,
                              "cpu_threads": 6, "requested_cpu_threads": 6,
                              "batch_size": 24, "cublas": None,
                              "cuda_version": torch.version.cuda, "gpu": None}
            cfg["environment"] = env
            cfg["old_v724"].update(protocol_pin="1" * 64, summary_sha256="2" * 64,
                                   manifest_sha256="3" * 64,
                                   verification_sha256="4" * 64)
            cfg["old_v723"].update(summary_sha256="5" * 64, binding_sha256="6" * 64,
                                   plan_pin="7" * 64, frozen_sha256="8" * 64,
                                   calibration_sha256="9" * 64,
                                   analysis_sha256="a" * 64,
                                   checkpoint_sha256={n: "b" * 64 for n in runner.CHECKPOINT_NAMES},
                                   probe_sha256={n: "c" * 64 for n in runner.CHECKPOINT_NAMES})
            out.mkdir()
            (out / "locks").mkdir()
            pin = runner._write_lock(out / "protocol.json", cfg)
            runner._write_pin(out / "protocol.sha256", pin)
            per = empty_per_seed()
            decision = core.decide(per)
            summary = dict(
                version=core.VERSION, commit=cfg["commit"], base=core.BASE,
                protocol_pin=pin, old_v724=cfg["old_v724"],
                old_v723=cfg["old_v723"], rules=cfg["rules"],
                fixture=cfg["fixture"], environment=env,
                baselines={c: dict(pixel_analytic_equal=True,
                                   pixel_analytic_max_abs=0.0,
                                   static_hits=0, static_double=0)
                           for c in core.CONDITIONS},
                model_count=20, seed_count=5, new_windows=core.WINDOWS,
                condition_count=2, sequences=10240, branch_trajectories=81920,
                old_sequences=4000, old_endpoint_blocks=80,
                optimizer_updates=0, scoring_optimizer_updates=0,
                old_domain=dict(
                    windows=200, models=20, endpoints=80,
                    blocks_match=80, all_match=True,
                    rows=[dict(seed=s, arm=a, matched=4, all_match=True)
                          for s in core.SEEDS for a in core.ARMS]),
                per_seed=per, decision=decision,
            )
            spin = runner._write_lock(out / "summary.json", summary)
            runner._write_pin(out / "summary.sha256", spin)
            manifest = dict(
                version=core.VERSION, protocol_pin=pin,
                old_v724_protocol_pin=cfg["old_v724"]["protocol_pin"],
                old_v724_summary_sha256=cfg["old_v724"]["summary_sha256"],
                old_v724_manifest_sha256=cfg["old_v724"]["manifest_sha256"],
                old_v724_verification_sha256=cfg["old_v724"]["verification_sha256"],
                old_v723_summary_sha256=cfg["old_v723"]["summary_sha256"],
                old_v723_binding_pin=cfg["old_v723"]["binding_sha256"],
                old_v723_analysis_sha256=cfg["old_v723"]["analysis_sha256"],
                files={"summary.json": spin, "protocol.json": pin},
            )
            mpin = runner._write_lock(out / "manifest.json", manifest)
            runner._write_pin(out / "manifest.sha256", mpin)
            with self.assertRaises(ValueError):
                runner.verify(out, pin, "0" * 64)
            # Tampered stored decision must fail recomputation from counts.
            bad = Path(td) / "out_bad"
            shutil.copytree(out, bad)
            bad_summary_path = bad / "summary.json"
            bad_summary_path.chmod(0o600)
            bad_summary = json.loads(bad_summary_path.read_text())
            bad_summary["decision"]["primary_route"] = "R"
            bad_summary_path.write_text(json.dumps(bad_summary))
            bad_spin = v1.digest(bad_summary_path)
            bad_manifest_path = bad / "manifest.json"
            bad_manifest_path.chmod(0o600)
            bad_manifest = json.loads(bad_manifest_path.read_text())
            bad_manifest["files"]["summary.json"] = bad_spin
            bad_manifest_path.write_text(json.dumps(bad_manifest))
            bad_mpin = v1.digest(bad_manifest_path)
            with self.assertRaises(ValueError):
                runner.verify(bad, pin, bad_mpin)
            result = runner.verify(out, pin, mpin)
            self.assertTrue(result["verified"])
            self.assertFalse(result["inference_repeated"])
            with self.assertRaises(ValueError):
                runner.verify(out, pin, mpin)


    def test_lock_with_synthetic_old_archives_and_duplicate_claim(self):
        from tests import test_shared_visual_v724 as T724
        with TemporaryDirectory() as td:
            root = Path(td)
            v723 = root / "v723"
            info = T724.build_synthetic_archive(v723)
            for patcher in (
                patch.object(v724, "OLD_SUMMARY_SHA256", info["summary_sha"]),
                patch.object(v724, "OLD_BINDING_PIN", info["binding_sha"]),
                patch.object(v724, "OLD_PLAN_PIN", info["plan_pin"]),
            ):
                patcher.start()
                self.addCleanup(patcher.stop)
            analysis = v724.analyze_old_summary(info["summary"])
            olda = dict(
                summary_sha256=info["summary_sha"],
                binding_sha256=info["binding_sha"],
                frozen_sha256=info["frozen_sha"],
                calibration_sha256=info["calibration_sha"],
                plan_pin=info["plan_pin"],
                analysis_sha256=v724._json_digest(analysis),
                checkpoint_sha256=info["cp"],
                probe_sha256=info["pp"],
            )
            env = {"device": "cpu"}
            v724_root = root / "v724"
            v724_root.mkdir()
            old_cfg = dict(
                version=v724.OLD_VERSION, commit=v724.OLD_COMMIT,
                base=v724.OLD_BASE,
                summary_sha256=info["summary_sha"],
                plan_pin=info["plan_pin"], binding_pin=info["binding_sha"],
            )
            proto = dict(version=core.V724_VERSION, base=core.V724_BASE,
                         commit=core.V724_COMMIT, environment=env,
                         old=old_cfg, old_archive=olda)
            (v724_root / "protocol.json").write_text(json.dumps(proto))
            ppin = v1.digest(v724_root / "protocol.json")
            v724_summary = dict(
                version=core.V724_VERSION, base=core.V724_BASE,
                commit=core.V724_COMMIT, protocol_pin=ppin,
                old_summary_sha256=old_cfg["summary_sha256"],
                old_binding_pin=old_cfg["binding_pin"],
                old_archive=olda, environment=env,
                decision={"label": core.V724_DECISION_LABEL})
            (v724_root / "summary.json").write_text(json.dumps(v724_summary))
            spin = v1.digest(v724_root / "summary.json")
            manifest = dict(version=core.V724_VERSION, protocol_pin=ppin,
                            files={"summary.json": spin, "protocol.json": ppin})
            (v724_root / "manifest.json").write_text(json.dumps(manifest))
            mpin = v1.digest(v724_root / "manifest.json")
            verification = dict(
                version=core.V724_VERSION, protocol_pin=ppin,
                manifest_pin=mpin, summary_pin=spin, verified=True,
                optimizer_updates=0, inference_repeated=False,
                old_archive_reads=0,
                recomputed_decision=v724_summary["decision"])
            (v724_root / "verification.json").write_text(json.dumps(verification))
            vpin = v1.digest(v724_root / "verification.json")
            with patch.object(core, "V724_SUMMARY_SHA256", spin), \
                 patch.object(core, "V724_MANIFEST_SHA256", mpin), \
                 patch.object(core, "V724_VERIFICATION_SHA256", vpin):
                ctx = runner.verify_v724_output(v724_root)
                self.assertEqual(ctx["summary_sha256"], spin)
                meta = runner.verify_v723_metadata(v723, ctx)
                self.assertEqual(meta["summary_sha256"], info["summary_sha"])
                out = root / "out"
                with self.assertRaises(ValueError):
                    runner.lock(v724_root, v723, v724_root / "inside",
                                device="cpu", public_test=True)
                locked = runner.lock(v724_root, v723, out,
                                     device="cpu", public_test=True)
                self.assertEqual(locked["old_v723_binding_pin"], info["binding_sha"])
                with self.assertRaises(ValueError):
                    runner.lock(v724_root, v723, out,
                                device="cpu", public_test=True)
                # Tampered V7.2.3 weight stops before any inference.
                (v723 / "train" / runner.CHECKPOINT_NAMES[0]).write_bytes(b"x")
                with self.assertRaises(ValueError):
                    runner.verify_v723_metadata(v723, ctx)

    def test_preflight_cpu_real_path(self):
        pre = runner.preflight("cpu")
        checks = pre["checks"]
        self.assertEqual(checks["device"], "cpu")
        self.assertEqual(checks["optimizer_updates"], 0)
        self.assertEqual(checks["archive_reads"], 0)
        self.assertTrue(checks["noise_reference_match"])
        self.assertTrue(checks["normal_kernel_checks"])
        self.assertTrue(checks["cpu_repeat_equal"])
        self.assertTrue(checks["explicit_111_equal"])
        self.assertTrue(checks["baseline_pixel_analytic_equal"])
        self.assertTrue(checks["baseline_static_zero"])
        self.assertFalse(checks["cpu_cuda_checked"])
        self.assertIsNone(checks["cpu_cuda_equal"])


if __name__ == "__main__":
    unittest.main()
