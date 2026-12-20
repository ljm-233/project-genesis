# SPDX-FileCopyrightText: 2026 ljm-233
# SPDX-License-Identifier: AGPL-3.0-only
"""Public CPU regression tests for V7.3.1; no private archive or weights."""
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
from experiments import motion_v730 as v730
from experiments import motion_v731 as core
from experiments import motion_v731_run as runner
from experiments import two_frame_motion as v1


def states_from_hits(hits, valid=128, rejects=0):
    require_n = valid + rejects
    if require_n != 128:
        raise ValueError("bad state length")
    hits = int(hits)
    miss = int(valid - hits)
    if hits < 0 or miss < 0:
        raise ValueError("bad hit count")
    return [0] * hits + [1] * miss + [2] * int(rejects)


def table_better(hits, valid=128, rejects=0):
    """Candidate hits on rows where reference is a valid miss."""
    cand = states_from_hits(hits, valid, rejects)
    ref = [1] * 128
    return core.cross_table(cand, ref)


def table_worse(hits, valid=128, rejects=0):
    """Reference hits on rows where candidate is a valid miss."""
    cand = [1] * 128
    ref = states_from_hits(hits, valid, rejects)
    return core.cross_table(cand, ref)


def comp_from_table(table):
    rec = core.compare_cross(table)
    block = dict(rec)
    block["cross_table"] = table
    block["reverse_cross_table"] = core.transpose_table(table)
    block["reverse"] = core.compare_cross(block["reverse_cross_table"])
    return block


def empty_group_steps():
    steps = {}
    for step in ("1", "2", "3"):
        steps[step] = dict(
            single={
                "overall": dict(n=256, valid=256, hits=0,
                                rejections={k: 0 for k in s723.REJECT_KEYS}),
                "slow": dict(n=128, valid=128, hits=0,
                             rejections={k: 0 for k in s723.REJECT_KEYS}),
                "fast": dict(n=128, valid=128, hits=0,
                             rejections={k: 0 for k in s723.REJECT_KEYS}),
            },
            S=dict(n_pairs=128, pair_valid=128, double_count=0),
        )
    return steps


def make_full_entry(slow_table=None, fast_table=None, pair_tables=None,
                    valid_slow_6=128, valid_slow_11=128,
                    valid_fast_6=128, valid_fast_11=128,
                    readout_ok=True, continuous6=7, continuous11=0):
    if slow_table is None:
        slow_table = table_better(13)
    if fast_table is None:
        fast_table = [[0, 0, 0], [0, 128, 0], [0, 0, 0]]
    if pair_tables is None:
        pair_tables = {
            "1": [[0, 0, 0], [0, 128, 0], [0, 0, 0]],
            "2": [[0, 0, 0], [0, 128, 0], [0, 0, 0]],
            "3": table_better(7),
        }
    comparisons = {"L6_minus_L11": {}}
    for step in ("1", "2", "3"):
        comparisons["L6_minus_L11"][step] = {
            "slow": comp_from_table(slow_table if step == "3" else
                                    [[0, 0, 0], [0, 128, 0], [0, 0, 0]]),
            "fast": comp_from_table(fast_table if step == "3" else
                                    [[0, 0, 0], [0, 128, 0], [0, 0, 0]]),
            "pair_S": comp_from_table(pair_tables[step]),
        }
    groups = {}
    for g in core.GROUPS:
        steps = empty_group_steps()
        if g == "L6":
            steps["3"]["single"]["slow"]["valid"] = valid_slow_6
            steps["3"]["single"]["fast"]["valid"] = valid_fast_6
            steps["3"]["single"]["slow"]["hits"] = sum(slow_table[0])
            steps["3"]["single"]["fast"]["hits"] = sum(fast_table[0])
            for step in ("1", "2", "3"):
                steps[step]["S"]["pair_valid"] = 128
                # Copy table valid counts for pair coverage.
                rec = core.compare_cross(pair_tables[step])
                steps[step]["S"]["pair_valid"] = rec["candidate_valid"]
        elif g == "L11":
            steps["3"]["single"]["slow"]["valid"] = valid_slow_11
            steps["3"]["single"]["fast"]["valid"] = valid_fast_11
            steps["3"]["single"]["slow"]["hits"] = sum(
                slow_table[i][0] for i in range(3))
            steps["3"]["single"]["fast"]["hits"] = sum(
                fast_table[i][0] for i in range(3))
            for step in ("1", "2", "3"):
                rec = core.compare_cross(pair_tables[step])
                steps[step]["S"]["pair_valid"] = rec["reference_valid"]
        groups[g] = dict(
            steps=steps,
            continuous={"single": {"slow": 0, "fast": 0, "overall": 0},
                        "pair_S": {"double_count":
                                   continuous6 if g == "L6" else
                                   continuous11 if g == "L11" else 0}},
        )
    real = {
        "total": 768,
        "valid": 768 if readout_ok else 767,
        "hits": 768 if readout_ok else 767,
        "all_valid": readout_ok,
        "all_hit": readout_ok,
        "ok": readout_ok,
        "steps": {},
    }
    for step in ("1", "2", "3"):
        real["steps"][step] = {"single": {
            "overall": dict(n=256, valid=256, hits=256),
            "slow": dict(n=128, valid=128, hits=128),
            "fast": dict(n=128, valid=128, hits=128),
        }}
    if not readout_ok:
        real["steps"]["3"]["single"]["overall"].update(valid=255, hits=255)
    return dict(
        seed=1, groups=groups, comparisons=comparisons,
        descriptive={}, real_readout=real,
        state_diagnostics={"checkpoints": list(core.CHECKPOINT_NAMES),
                           "states": {}, "delta_diff": {}},
        checks={"reset_equal_l6": True, "half_executed": True,
                "first_step_identity_ok": True},
    )


def make_per_seed(maker=None):
    per = {}
    for seed in core.SEEDS:
        entry = maker(seed) if maker is not None else make_full_entry()
        entry["seed"] = seed
        per[str(seed)] = entry
    return per


class VisualContractV731(unittest.TestCase):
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
        cls.images = core.fixture_images()[:40]
        cls.encoded = core.encode_frames(cls.model, cls.images, "cpu", core.BATCH)
        cls.res = core.evaluate_new_domain(
            cls.model, cls.probe, cls.base, cls.encoded,
            batch_size=core.BATCH, need_state=True)

    def test_fixture_audit_hashes_distribution_and_slices(self):
        audit = core.fixture_audit()
        self.assertEqual(audit["paths"], 256)
        self.assertEqual(audit["unique_frames"], 1993)
        self.assertEqual(audit["hashes"], core.EXPECTED_HASHES)
        self.assertEqual(audit["old_v723_overlap"], 0)
        self.assertEqual(audit["old_v724_overlap"], 0)
        self.assertEqual(audit["old_v730_overlap"], 0)
        self.assertEqual(audit["target_separations_m"], [.5, 1., 1.5])
        with self.assertRaises(ValueError):
            core.validate_old_bridge_sequence(
                [tuple(s[1:]) + tuple(s[-1:]) for s in core.old_bridge_sequences()])
        old_base = core.old_bridge_base("X")
        self.assertEqual(old_base["n"], 256)
        self.assertEqual(len(old_base["pairs_S"]), 128)
        self.assertEqual(len(old_base["pairs_O"]), 128)

    def test_baselines_and_kernel_reset_half_native(self):
        base = core.make_base()
        baseline = core.verify_baselines(base, core.fixture_images())
        self.assertEqual(baseline["pixel_analytic_max_abs"], 0.0)
        self.assertEqual(baseline["static"]["hits"], 0)
        checks = self.res["checks"]
        for key in ("reset_equal_l6", "reset_prefix_nonzero", "half_executed",
                    "half_prefix_nonzero", "half_decay_applied",
                    "first_step_identity_ok", "state_checks"):
            self.assertTrue(checks[key], key)
        self.assertLessEqual(checks["first_step_identity_max_abs"], 1e-6)
        # Native forward comparison on 24 + tail 16 rows.
        native = core.native_forward_check(
            self.model, self.probe, self.base, self.images,
            self.encoded, "cpu", core.BATCH)
        self.assertLessEqual(native["feature_max_abs"], 1e-6)
        self.assertEqual(native["coord_max_abs"], 0.0)
        # RESET true prefix execution: update calls exceed L6's.
        calls = {"n": 0}
        original = self.model._update
        def counted(*args, **kwargs):
            calls["n"] += 1
            return original(*args, **kwargs)
        with patch.object(self.model, "_update", side_effect=counted):
            hist = self.encoded[:4, 0:11]
            calls["n"] = 0
            out_l6 = core.run_history(self.model, hist[:, 5:11], track=True)
            n_l6 = calls["n"]
            calls["n"] = 0
            out_rs = core.run_history(self.model, hist, reset=True, track=True)
            n_rs = calls["n"]
            out_half = core.run_history(self.model, hist, half=True, track=True)
        self.assertEqual(n_rs, n_l6 + 5)
        self.assertTrue(torch.equal(out_l6["preds"], out_rs["preds"]))
        self.assertGreater(float(out_rs["prefix_state"].abs().max()), 0.0)
        self.assertFalse(torch.equal(out_rs["prefix_state"],
                                     torch.zeros_like(out_rs["prefix_state"])))
        self.assertTrue(out_half["half"])
        self.assertEqual(len(out_rs["states"]), len(core.CHECKPOINT_NAMES))

    def test_future_perturbation_and_batch_invariance(self):
        encoded2 = self.encoded.clone()
        encoded2[:, 11:14] = 0
        res2 = core.evaluate_new_domain(
            self.model, self.probe, self.base, encoded2,
            batch_size=core.BATCH, need_state=True)
        for group in core.GROUPS:
            a = self.res["arrays"][group]
            b = res2["arrays"][group]
            self.assertTrue(torch.equal(a["valid"], b["valid"]))
            self.assertTrue(torch.equal(a["hits"], b["hits"]))
            for key in s723.REJECT_KEYS:
                self.assertTrue(torch.equal(a["reject"][key], b["reject"][key]))
            both = a["valid"] & b["valid"]
            if bool(both.any()):
                self.assertTrue(torch.equal(a["xy"][both], b["xy"][both]))
        # Tail 16 rows standalone must equal slice 24:40 of 24+16 run.
        tail_paths = self.paths[24:]
        tail_base = core.make_base(tail_paths)
        tail_images = self.images[24:]
        tail_enc = self.encoded[24:]
        tail_res = core.evaluate_new_domain(
            self.model, self.probe, tail_base, tail_enc,
            batch_size=core.BATCH, need_state=True)
        for group in core.GROUPS:
            a = self.res["arrays"][group]
            b = tail_res["arrays"][group]
            self.assertTrue(torch.equal(a["xy"][24:], b["xy"]))
            self.assertTrue(torch.equal(a["valid"][24:], b["valid"]))
            self.assertTrue(torch.equal(a["hits"][24:], b["hits"]))
        # Row permutation invariance: permuted run must equal original rows
        # reindexed, not merely another identically permuted run.
        order = torch.tensor(list(reversed(range(40))))
        image_perm = self.images[order]
        enc_perm = core.encode_frames(self.model, image_perm, "cpu", core.BATCH)
        self.assertTrue(torch.equal(enc_perm, self.encoded[order]))
        for group in core.GROUPS:
            L = core.LENGTHS[group]
            if group in core.HISTORY_GROUPS:
                base_out = core.run_history(
                    self.model, self.encoded[:, 11 - L:11])["preds"]
                perm_out = core.run_history(
                    self.model, enc_perm[:, 11 - L:11])["preds"]
            elif group == "RESET":
                base_out = core.run_history(
                    self.model, self.encoded[:, :11], reset=True)["preds"]
                perm_out = core.run_history(
                    self.model, enc_perm[:, :11], reset=True)["preds"]
            else:
                base_out = core.run_history(
                    self.model, self.encoded[:, :11], half=True)["preds"]
                perm_out = core.run_history(
                    self.model, enc_perm[:, :11], half=True)["preds"]
            self.assertTrue(torch.equal(perm_out, base_out[order]))
        # Cross-batch pairing: odd-sized batches split S pairs, yet the
        # concatenated metrics must equal the standard 24+16 batching.
        split = core.evaluate_new_domain(
            self.model, self.probe, self.base, self.encoded,
            batch_size=5, need_state=False)
        self.assertTrue(any(l // 5 != r // 5 for l, r in self.base["pairs_S"]))
        for group in core.GROUPS:
            a = self.res["arrays"][group]
            b = split["arrays"][group]
            self.assertTrue(torch.equal(a["valid"], b["valid"]))
            self.assertTrue(torch.equal(a["hits"], b["hits"]))
            both = a["valid"] & b["valid"]
            if bool(both.any()):
                self.assertTrue(torch.equal(a["xy"][both], b["xy"][both]))
            for step in ("1", "2", "3"):
                self.assertEqual(self.res["groups"][group]["steps"][step]["S"],
                                 split["groups"][group]["steps"][step]["S"])

    def test_full_fixture_descriptive_curves_and_direction_quadrant(self):
        full_base = core.make_base()
        full_images = core.fixture_images()
        enc_full = core.encode_frames(
            self.model, full_images, "cpu", core.BATCH)
        res = core.evaluate_new_domain(
            self.model, self.probe, full_base, enc_full,
            batch_size=core.BATCH, need_state=False)
        desc = res["descriptive"]
        self.assertIn("direction_step3", desc)
        self.assertIn("quadrant_step3", desc)
        self.assertEqual(len(desc["direction_quadrant_step3"]), 16)
        self.assertIn("half_slow_h3_between", desc)
        self.assertIn("half_slow_h3", desc)
        for g in ("L2", "L4", "L6", "L8", "L11"):
            self.assertIn("by_step", desc["length_curve"][g])
            for step in ("1", "2", "3"):
                self.assertIn("slow_hits", desc["length_curve"][g]["by_step"][step])
        for step in ("1", "2", "3"):
            for pop in ("slow", "fast", "pair_S"):
                self.assertEqual(
                    sum(map(sum, res["comparisons"][step][pop]["cross_table"])),
                    128)
        self.assertEqual(
            sum(v["pairs"] for v in desc["direction_quadrant_step3"].values()), 128)
        self.assertEqual(
            sum(v["pairs"] for v in desc["direction_step3"].values()), 128)
        self.assertEqual(
            sum(v["pairs"] for v in desc["quadrant_step3"].values()), 128)
        # Three-state guard and upper missing bound direction.
        with self.assertRaises(ValueError):
            core.cross_table([0, 1, 3], [0, 1, 2])
        table = [[0, 13, 0], [0, 114, 0], [0, 1, 0]]
        cmp = core.compare_cross(table)
        self.assertEqual((cmp["d"], cmp["c"], cmp["lower"], cmp["upper"]),
                         (13, 13, 13, 14))

    def test_metrics_cross_tables_state_diagnostics_and_json(self):
        res = self.res
        json.dumps({k: v for k, v in res.items() if k != "arrays"},
                   allow_nan=False)
        self.assertEqual(set(res["groups"]), set(core.GROUPS))
        for group in core.GROUPS:
            for step in ("1", "2", "3"):
                block = res["groups"][group]["steps"][step]
                self.assertEqual(block["single"]["overall"]["n"], 40)
                self.assertEqual(block["single"]["slow"]["n"], 20)
                self.assertEqual(block["S"]["n_pairs"], 20)
        for step in ("1", "2", "3"):
            for pop in ("slow", "fast", "pair_S"):
                block = res["comparisons"][step][pop]
                self.assertEqual(sum(map(sum, block["cross_table"])), 20)
                self.assertEqual(block["d"], block["candidate_hits"]
                                 - block["reference_hits"])
                self.assertEqual(block["lower"], block["d"]
                                 - block["reference_missing"])
                self.assertEqual(block["reverse_cross_table"],
                                 core.transpose_table(block["cross_table"]))
                for key in ("gained", "lost", "miss_to_hit",
                            "reject_to_hit", "hit_to_reject",
                            "valid_to_reject", "reject_to_valid"):
                    self.assertIn(key, block)
        diag = res["state_diagnostics"]
        self.assertEqual(diag["checkpoints"], list(core.CHECKPOINT_NAMES))
        for mode in ("L11", "RESET", "HALF"):
            for cp in core.CHECKPOINT_NAMES:
                for speed in ("slow", "fast"):
                    for metric in ("diff_rms", "mode_rms", "l6_rms", "cosine"):
                        stub = f"{mode}.{cp}.{metric}"
                        self.assertIn(stub, diag["states"])
                        self.assertIn(speed, diag["states"][stub])
        self.assertIn("L11.step1.delta_diff_rms", diag["delta_diff"])
        self.assertIn("RESET.step1.delta_diff_rms", diag["delta_diff"])
        self.assertIn("HALF.step1.delta_diff_rms", diag["delta_diff"])
        self.assertEqual(diag["states"]["RESET.before_minus5.cosine"]["slow"]["null_count"], 20)
        self.assertIn("slow", res["groups"]["L6"]["prediction_mse"]["1"])
        self.assertIn("raw4", res["groups"]["L6"]["prediction_mse"]["1"]["slow"])

    def test_nonfinite_and_malformed_outputs_stop(self):
        energy = v724_readout_energy = core.v724.readout.template_energy(self.probe)
        with self.assertRaises(ValueError):
            core._decode_z(torch.full((1, 16, 32, 32), float("nan")),
                           self.probe, energy)
        bad_xy = torch.tensor([[float("nan"), 1.0]], dtype=torch.double)
        bad_flags = {k: torch.tensor([True]) for k in s723.REJECT_KEYS}
        with patch.object(core.s723, "_decode_step",
                          return_value=(bad_xy, bad_flags)):
            with self.assertRaises(ValueError):
                core._decode_z(torch.zeros((1, 16, 32, 32)), self.probe, energy)
        real_fork = core.run_history
        def bad_history(model, history, reset=False, half=False, track=False):
            out = real_fork(model, history, reset=reset, half=half, track=track)
            out["deltas"] = torch.full_like(out["deltas"], float("nan"))
            return out
        with patch.object(core, "run_history", side_effect=bad_history):
            with self.assertRaises(ValueError):
                core.evaluate_new_domain(
                    self.model, self.probe, self.base, self.encoded,
                    batch_size=core.BATCH, need_state=True)
        with patch.object(
                self.model.predict_delta, "forward",
                side_effect=lambda h: torch.full_like(h, float("nan"))):
            with self.assertRaises(ValueError):
                core.run_history(self.model, self.encoded[:4, 5:11])
        # Legal rejected double-NaN coordinates are not hits.
        n = self.base["n"]
        nan_xy = torch.full((n, 2), float("nan"), dtype=torch.double)
        def rejected_decode(preds, probe, energy):
            m = preds.shape[0]
            flags = {k: torch.ones(m, dtype=torch.bool) for k in s723.REJECT_KEYS}
            return nan_xy[:m], flags
        with patch.object(core, "_decode_z", side_effect=rejected_decode):
            res = core.evaluate_new_domain(
                self.model, self.probe, self.base, self.encoded,
                batch_size=core.BATCH, need_state=True)
        self.assertEqual(res["real_readout"]["hits"], 0)
        for group in core.GROUPS:
            self.assertEqual(int(res["arrays"][group]["valid"].sum()), 0)
            self.assertEqual(int(res["arrays"][group]["hits"].sum()), 0)

    def test_decide_boundaries_coverage_and_followup(self):
        # Default: 5/5 main + protection -> shorter_supported + followup.
        per = make_per_seed()
        d = core.decide(per)
        self.assertEqual(d["decision_label"], "shorter_supported")
        self.assertTrue(d["follow_up_reset"])
        self.assertFalse(d["readout_unresolved"])
        self.assertFalse(d["training_permission"])
        # 12/13/14 main threshold.
        for gain, expected in ((12, False), (13, True), (14, True)):
            per_g = make_per_seed(lambda s: make_full_entry(
                slow_table=table_better(gain)))
            self.assertEqual(core.decide(per_g)["shorter_supported"], expected,
                             f"gain {gain}")
        # 3/5 vs 4/5 support and different-seed vote pooling.
        per3 = make_per_seed(lambda s: make_full_entry(
            slow_table=table_better(13) if s <= 3 else
            [[0, 0, 0], [0, 128, 0], [0, 0, 0]]))
        self.assertEqual(core.decide(per3)["decision_label"], "unresolved")
        per4 = make_per_seed(lambda s: make_full_entry(
            slow_table=table_better(13) if s <= 4 else
            [[0, 0, 0], [0, 128, 0], [0, 0, 0]]))
        self.assertEqual(core.decide(per4)["decision_label"], "shorter_supported")
        # Protection +6/+7/+8 boundary and same-seed conjunction.
        for gain, expected in ((6, False), (7, True), (8, True)):
            per_p = make_per_seed(lambda s: make_full_entry(
                pair_tables={
                    "1": [[0, 0, 0], [0, 128, 0], [0, 0, 0]],
                    "2": [[0, 0, 0], [0, 128, 0], [0, 0, 0]],
                    "3": table_better(gain)}))
            self.assertEqual(core.decide(per_p)["follow_up_reset"], expected,
                             f"pair gain {gain}")
        # Floor -7/-6/-5 boundary on fast ball.
        for delta, expected in ((-7, False), (-6, True), (-5, True)):
            table = table_worse(-delta) if delta < 0 else table_better(delta)
            per_f = make_per_seed(lambda s: make_full_entry(fast_table=table))
            self.assertEqual(core.decide(per_f)["follow_up_reset"], expected,
                             f"fast floor {delta}")
        # Pair protection floor -7/-6/-5 boundary (steps 1/2).
        for delta, expected in ((-7, False), (-6, True), (-5, True)):
            table = table_worse(-delta) if delta < 0 else table_better(delta)
            per_pf = make_per_seed(lambda s: make_full_entry(
                pair_tables={"1": table, "2": table, "3": table_better(7)}))
            self.assertEqual(core.decide(per_pf)["follow_up_reset"], expected,
                             f"pair floor {delta}")
        # Validity 121/122/123 boundary and coverage-sensitive range.
        for valid, expected in ((121, False), (122, True), (123, True)):
            per_v = make_per_seed(lambda s: make_full_entry(
                valid_slow_6=valid))
            self.assertEqual(core.decide(per_v)["shorter_supported"], expected,
                             f"valid {valid}")
        cov_table = [[0, 13, 0], [0, 114, 1], [0, 0, 0]]
        per_cov = make_per_seed(lambda s: make_full_entry(
            slow_table=cov_table))
        dcov = core.decide(per_cov)
        self.assertFalse(dcov["shorter_supported"])
        self.assertEqual(dcov["per_seed"]["1"]["short"]["lower"], 12)
        # Reverse direction -> longer_supported.
        per_rev = make_per_seed(lambda s: make_full_entry(
            slow_table=table_worse(13)))
        drev = core.decide(per_rev)
        self.assertEqual(drev["decision_label"], "longer_supported")
        # Readout miss stays in denominator and flags readout_unresolved.
        per_ro = make_per_seed(lambda s: make_full_entry(readout_ok=(s != 1)))
        dro = core.decide(per_ro)
        self.assertTrue(dro["readout_unresolved"])
        self.assertEqual(dro["readout_unresolved_seeds"], [1])
        self.assertEqual(dro["readout_ok_seeds"], [2, 3, 4, 5])
        self.assertEqual(dro["decision_label"], "shorter_supported")
        # Different-seed pooling: 4 seeds pass main, but each protection
        # combination fails; follow_up requires same 4 seeds.
        def mixed(seed):
            pair3 = (table_better(7) if seed in (1, 2, 3, 4) else
                     [[0, 0, 0], [0, 128, 0], [0, 0, 0]])
            fast = (table_worse(7) if seed == 1 else
                    [[0, 0, 0], [0, 128, 0], [0, 0, 0]])
            return make_full_entry(
                slow_table=table_better(13), fast_table=fast,
                pair_tables={"1": [[0, 0, 0], [0, 128, 0], [0, 0, 0]],
                             "2": [[0, 0, 0], [0, 128, 0], [0, 0, 0]],
                             "3": pair3})
        per_mix = make_per_seed(mixed)
        dmix = core.decide(per_mix)
        self.assertTrue(dmix["shorter_supported"])
        self.assertFalse(dmix["follow_up_reset"])
        self.assertEqual(dmix["followup_seeds"], [2, 3, 4])
        self.assertFalse(dmix["follow_up_reset"])

    def test_bridge_slice_guard_block_compare_and_decomposition(self):
        seq = core.old_bridge_sequences()
        self.assertTrue(core.validate_old_bridge_sequence(seq))
        with self.assertRaises(ValueError):
            core.validate_old_bridge_sequence(
                [tuple(s[1:]) + tuple(s[-1:]) for s in seq])
        self.assertEqual(core.bridge_archived_labels(0), ("1", "6"))
        self.assertEqual(core.bridge_archived_labels(1), ("2", "7"))
        self.assertEqual(core.bridge_archived_labels(2), ("3", "8"))
        with self.assertRaises(ValueError):
            core.bridge_archived_labels(3)
        computed = dict(
            single={
                "overall": dict(valid=256, hits=10,
                                rejections={k: 0 for k in s723.REJECT_KEYS}),
                "slow": dict(valid=128, hits=5,
                             rejections={k: 0 for k in s723.REJECT_KEYS}),
                "fast": dict(valid=128, hits=5,
                             rejections={k: 0 for k in s723.REJECT_KEYS}),
            },
            S=dict(n_pairs=128, pair_valid=128, double_count=3),
            O=dict(n_pairs=128, pair_valid=128, double_count=4),
        )
        archived = deepcopy(computed)
        self.assertTrue(core.compare_bridge_block(computed, archived, "x"))
        bad = deepcopy(archived)
        bad["single"]["overall"]["hits"] = 11
        with self.assertRaises(ValueError):
            core.compare_bridge_block(computed, bad, "x")
        bad2 = deepcopy(archived)
        bad2["S"]["double_count"] = 2
        with self.assertRaises(ValueError):
            core.compare_bridge_block(computed, bad2, "x")
        # Pair masks compare exactly.
        masks = {"valid": [True] * 128, "double": [i < 3 for i in range(128)]}
        core.compare_bridge_masks(masks, deepcopy(masks), "m")
        with self.assertRaises(ValueError):
            core.compare_bridge_masks(
                masks, {"valid": [True] * 128,
                        "double": [i < 2 for i in range(128)]}, "m")
        # Small synthetic decomposition identity and cross tables.
        img = core.old_bridge_images()
        enc = core.encode_frames(self.model, img, "cpu", core.BATCH)
        bases = {k: core.old_bridge_base(k) for k in ("X", "Y", "Z")}
        arrays = {k: core.evaluate_bridge_group(
            self.model, self.probe, bases[k], enc, k, core.BATCH)
            for k in ("X", "Y", "Z")}
        dec = core.bridge_decomposition(
            bases["X"], bases["Y"], bases["Z"],
            arrays["X"], arrays["Y"], arrays["Z"])
        for step in ("1", "2", "3"):
            for scope in ("overall", "slow", "fast"):
                block = dec[step][scope]
                self.assertTrue(block["algebra_ok"])
                self.assertEqual(block["X_minus_Z"],
                                 block["X_minus_Y"] + block["Y_minus_Z"])
                for cmp_name in ("X_vs_Z", "X_vs_Y", "Y_vs_Z"):
                    self.assertIn("common_answered", block["comparisons"][cmp_name])
                    self.assertIn("candidate_missing", block["comparisons"][cmp_name])

    def test_protocol_preflight_and_verify_tamper(self):
        cfg = runner.protocol()
        self.assertEqual(cfg["version"], core.VERSION)
        self.assertEqual(cfg["base"], core.BASE)
        self.assertEqual(cfg["target_branch"], core.TARGET_BRANCH)
        self.assertEqual(len(cfg["commit"]), 40)
        self.assertIn("experiments/motion_v731.py", cfg["source_files"])
        self.assertIn("tests/test_shared_visual_v731.py", cfg["source_files"])
        self.assertEqual(cfg["fixture"]["audit"]["hashes"], core.EXPECTED_HASHES)
        pre = runner.preflight("cpu")
        checks = pre["checks"]
        self.assertTrue(checks["archive_reads"] == 0
                        and checks["optimizer_updates"] == 0)
        for key in ("fixture_hashes", "old_bridge_slice_guard",
                    "future_target_invariant", "cross_batch_pairs", "baselines",
                    "small_baselines", "reset_equal_l6", "half_executed",
                    "first_step_identity_ok", "native_forward_equal",
                    "cpu_repeat_equal"):
            self.assertTrue(checks[key], key)
        self.assertFalse(checks["cpu_cuda_checked"])

    def test_verify_v730_and_v723_synthetic_chain_and_lock(self):
        with TemporaryDirectory() as td:
            root = Path(td)
            v723 = root / "v723"
            (v723 / "train").mkdir(parents=True)
            (v723 / "probes").mkdir()
            checkpoint_sha, probe_sha = {}, {}
            for name in runner.A_NAMES:
                (v723 / "train" / name).write_bytes(f"weight-{name}".encode())
                (v723 / "probes" / name).write_bytes(f"probe-{name}".encode())
                checkpoint_sha[name] = v1.digest(v723 / "train" / name)
                probe_sha[name] = v1.digest(v723 / "probes" / name)
            old_v723 = dict(
                version=core.OLD_V723_VERSION,
                summary_sha256="a" * 64, binding_sha256="b" * 64,
                plan_pin="c" * 64, frozen_sha256="d" * 64,
                calibration_sha256="e" * 64, analysis_sha256="f" * 64,
                checkpoint_sha256=checkpoint_sha, probe_sha256=probe_sha,
            )
            v730_root = root / "v730"
            v730_root.mkdir()
            decision = dict(
                primary_route="joint_only", training_permission=False,
                primary_supported_labels=["RU_extra"],
                primary_result=dict(
                    support={"RU_extra": dict(count=4, supported=True)},
                    sustained_to_h8={"RU_extra": dict(
                        sustained=False, sustain_seeds=[1, 2])},
                ),
            )
            proto = dict(version=core.OLD_V730_VERSION,
                         base=core.OLD_V730_BASE, commit=core.OLD_V730_COMMIT)
            (v730_root / "protocol.json").write_text(json.dumps(proto))
            ppin = v1.digest(v730_root / "protocol.json")
            summary = dict(
                version=core.OLD_V730_VERSION, base=core.OLD_V730_BASE,
                commit=core.OLD_V730_COMMIT, protocol_pin=ppin,
                old_v723=old_v723, decision=decision)
            (v730_root / "summary.json").write_text(json.dumps(summary))
            spin = v1.digest(v730_root / "summary.json")
            manifest = dict(
                version=core.OLD_V730_VERSION, protocol_pin=ppin,
                files={"summary.json": spin, "protocol.json": ppin})
            (v730_root / "manifest.json").write_text(json.dumps(manifest))
            mpin = v1.digest(v730_root / "manifest.json")
            verification = dict(
                version=core.OLD_V730_VERSION, protocol_pin=ppin,
                manifest_pin=mpin, summary_pin=spin, verified=True,
                optimizer_updates=0, inference_repeated=False,
                old_archive_reads=0, recomputed_decision=decision)
            (v730_root / "verification.json").write_text(json.dumps(verification))
            vpin = v1.digest(v730_root / "verification.json")
            with patch.object(core, "OLD_V730_PROTOCOL_SHA256", ppin), \
                 patch.object(core, "OLD_V730_SUMMARY_SHA256", spin), \
                 patch.object(core, "OLD_V730_MANIFEST_SHA256", mpin), \
                 patch.object(core, "OLD_V730_VERIFICATION_SHA256", vpin):
                ctx = runner.verify_v730_output(v730_root)
                self.assertEqual(ctx["summary_sha256"], spin)
                old = runner.verify_v723_a_files(v723, ctx)
                self.assertEqual(old["checkpoint_sha256"], checkpoint_sha)
                # Tampered V7.2.3 weight stops before loading.
                (v723 / "train" / runner.A_NAMES[0]).write_bytes(b"bad")
                with self.assertRaises(ValueError):
                    runner.verify_v723_a_files(v723, ctx)
                # Restore and run synthetic lock + duplicate claim.
                (v723 / "train" / runner.A_NAMES[0]).write_bytes(
                    f"weight-{runner.A_NAMES[0]}".encode())
                out = root / "out"
                locked = runner.lock(v730_root, v723, out,
                                     device="cpu", public_test=True)
                self.assertEqual(locked["protocol_pin"],
                                 v1.digest(out / "protocol.json"))
                self.assertTrue((out / "locks" / "lock.lock").is_file())
                with self.assertRaises(ValueError):
                    runner._claim(out, "lock", locked["protocol_pin"])
                with self.assertRaises(ValueError):
                    runner.lock(v730_root, v723, out,
                                device="cpu", public_test=True)
                with self.assertRaises(ValueError):
                    tampered = v730_root / "summary.json"
                    tampered.chmod(0o600)
                    tampered.write_text(tampered.read_text() + " ")
                    runner.verify_v730_output(v730_root)

    def test_verify_new_aggregate_and_tampered_decision(self):
        with TemporaryDirectory() as td:
            out = Path(td) / "out"
            cfg = runner.protocol()
            env = {"device": "cpu", "torch": str(torch.__version__),
                   "precision": "fp32", "deterministic": True,
                   "tf32": False, "amp": False,
                   "cuda_deterministic": False, "cpu_threads": 6,
                   "requested_cpu_threads": 6, "batch_size": 24,
                   "cublas": None, "cuda_version": torch.version.cuda,
                   "gpu": None}
            cfg["environment"] = env
            # Fake old maps for a structural verify test (no archive).
            old_v723 = dict(
                version=core.OLD_V723_VERSION,
                summary_sha256="1" * 64, binding_sha256="2" * 64,
                plan_pin="3" * 64, frozen_sha256="4" * 64,
                calibration_sha256="5" * 64, analysis_sha256="6" * 64,
                checkpoint_sha256={n: "7" * 64 for n in runner.A_NAMES},
                probe_sha256={n: "8" * 64 for n in runner.A_NAMES},
            )
            cfg["old_v723"] = old_v723
            out.mkdir()
            (out / "locks").mkdir()
            pin = runner._write_lock(out / "protocol.json", cfg)
            runner._write_pin(out / "protocol.sha256", pin)
            per = make_per_seed()
            decision = core.decide(per)
            summary = dict(
                version=core.VERSION, commit=cfg["commit"], base=core.BASE,
                protocol_pin=pin, old_v730=cfg["old_v730"],
                old_v723=old_v723, rules=cfg["rules"],
                switches=cfg["switches"],
                fixture=cfg["fixture"], environment=env,
                baselines=dict(
                    analytic=dict(valid=768, hits=768, total=768),
                    pixel=dict(valid=768, hits=768, total=768,
                               target_max_abs=0.0),
                    static=dict(valid=768, hits=0, total=768),
                    pixel_analytic_max_abs=0.0),
                model_count=5, seed_count=5, rows=256, pairs=128,
                group_count=7, old_trajectories=3840,
                new_trajectories=8960, total_trajectories=12800,
                old_bridge_blocks=30, optimizer_updates=0,
                scoring_optimizer_updates=0,
                old_bridge=dict(
                    rows=256, seeds=5, sequences=3840,
                    blocks=30, blocks_match=30, masks=10,
                    masks_match=10, all_match=True,
                    decomposition_algebra_ok=True,
                    per_seed={
                        str(seed): {"X": {}, "Y": {}, "Z": {}, "decomposition": {
                            step: {scope: dict(
                                algebra_ok=True, X_minus_Z=0,
                                X_minus_Y=0, Y_minus_Z=0)
                                for scope in ("overall", "slow", "fast")}
                            for step in ("1", "2", "3")}}
                        for seed in core.SEEDS}),
                per_seed=per, decision=decision,
            )
            spin = runner._write_lock(out / "summary.json", summary)
            runner._write_pin(out / "summary.sha256", spin)
            manifest = dict(
                version=core.VERSION, protocol_pin=pin,
                old_v730_protocol_sha256=core.OLD_V730_PROTOCOL_SHA256,
                old_v730_summary_sha256=core.OLD_V730_SUMMARY_SHA256,
                old_v730_manifest_sha256=core.OLD_V730_MANIFEST_SHA256,
                old_v730_verification_sha256=core.OLD_V730_VERIFICATION_SHA256,
                old_v723_summary_sha256=old_v723["summary_sha256"],
                old_v723_binding_pin=old_v723["binding_sha256"],
                old_v723_analysis_sha256=old_v723["analysis_sha256"],
                files={"summary.json": spin, "protocol.json": pin},
            )
            mpin = runner._write_lock(out / "manifest.json", manifest)
            runner._write_pin(out / "manifest.sha256", mpin)
            # Tampered stored decision fails recomputation from counts.
            bad = Path(td) / "bad"
            import shutil
            shutil.copytree(out, bad)
            bad_sum = bad / "summary.json"
            bad_sum.chmod(0o600)
            obj = json.loads(bad_sum.read_text())
            obj["decision"]["decision_label"] = "longer_supported"
            bad_sum.write_text(json.dumps(obj))
            bspin = v1.digest(bad_sum)
            bad_man = bad / "manifest.json"
            bad_man.chmod(0o600)
            mobj = json.loads(bad_man.read_text())
            mobj["files"]["summary.json"] = bspin
            bad_man.write_text(json.dumps(mobj))
            with self.assertRaises(ValueError):
                runner.verify(bad, pin, v1.digest(bad_man))
            with self.assertRaises(ValueError):
                runner.verify(out, pin, "0" * 64)
            result = runner.verify(out, pin, mpin)
            self.assertTrue(result["verified"])
            self.assertFalse(result["inference_repeated"])
            with self.assertRaises(ValueError):
                runner.verify(out, pin, mpin)


if __name__ == "__main__":
    unittest.main()
