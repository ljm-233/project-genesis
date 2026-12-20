# SPDX-FileCopyrightText: 2026 ljm-233
# SPDX-License-Identifier: AGPL-3.0-only
"""Public CPU/CUDA regression tests for V7.3.2; no private archive or weights."""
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
from experiments import motion_v7164_fast as fast
from experiments import motion_v730 as v730
from experiments import motion_v731 as v731
from experiments import motion_v732 as core
from experiments import motion_v732_run as runner
from experiments import two_frame_motion as v1


def _rejections():
    return {k: 0 for k in s723.REJECT_KEYS}


def _single_block(n, valid, hits):
    return dict(n=n, valid=valid, hits=hits, missing=n - valid,
                rejections=_rejections())


def _empty_steps(step_names):
    out = {}
    for step in step_names:
        out[step] = dict(
            single={
                "overall": _single_block(256, 256, 0),
                "slow": _single_block(128, 128, 0),
                "fast": _single_block(128, 128, 0),
            },
            S=dict(n_pairs=128, pair_valid=128, double_count=0),
            O=dict(n_pairs=128, pair_valid=128, double_count=0),
        )
    return out


def _comp_from_table(table):
    block = v731.compare_cross(table)
    block["cross_table"] = table
    block["reverse_cross_table"] = v731.transpose_table(table)
    block["reverse"] = v731.compare_cross(block["reverse_cross_table"])
    return block


def _neutral():
    return [[0, 0, 0], [0, 128, 0], [0, 0, 0]]


def _gain(gain):
    return [[128 - gain, gain, 0], [0, 0, 0], [0, 0, 0]]


def _loss_simple(loss):
    # Candidate misses where reference hits; both valid.
    return [[128 - loss, 0, 0], [loss, 0, 0], [0, 0, 0]]


def _table_from_hits(cand_hits, ref_hits):
    both = min(cand_hits, ref_hits)
    return [[both, cand_hits - both, 0],
            [ref_hits - both,
             128 - cand_hits - ref_hits + both, 0],
            [0, 0, 0]]


def _apply_table(arms, cand, ref, step, pop, table):
    rec = v731.compare_cross(table)
    for arm, prefix in ((cand, "candidate"), (ref, "reference")):
        block = arms[arm]["steps"][step]
        if pop in ("slow", "fast"):
            single = block["single"][pop]
            single["valid"] = rec[f"{prefix}_valid"]
            single["hits"] = rec[f"{prefix}_hits"]
            single["missing"] = single["n"] - single["valid"]
        else:
            info = block["S"]
            info["pair_valid"] = rec[f"{prefix}_valid"]
            info["double_count"] = rec[f"{prefix}_hits"]


def _make_entry(
        slow8=None, fast8=None, pair6=None, pair7=None, pair8=None,
        drop8=None, continuous_replay=7, continuous_keep=0,
        valid_slow_replay=None, valid_slow_keep=None,
        valid_fast_replay=None, valid_fast_keep=None,
        valid_drop=None, readout_ok=True):
    slow8 = _gain(13) if slow8 is None else slow8
    fast8 = _neutral() if fast8 is None else fast8
    pair6 = _neutral() if pair6 is None else pair6
    pair7 = _neutral() if pair7 is None else pair7
    pair8 = _gain(7) if pair8 is None else pair8
    drop8 = _gain(7) if drop8 is None else drop8
    arms = {}
    for arm in core.ARMS:
        arms[arm] = dict(
            steps=_empty_steps(("6", "7", "8")),
            continuous={"pair_S": {"double_count": 0},
                        "pair_O": {"double_count": 0},
                        "single": {"overall": 0, "slow": 0, "fast": 0}},
        )
    arms["REPLAY"]["continuous"]["pair_S"]["double_count"] = continuous_replay
    arms["KEEP"]["continuous"]["pair_S"]["double_count"] = continuous_keep
    special = {
        ("REPLAY_vs_KEEP", "8", "slow"): slow8,
        ("REPLAY_vs_KEEP", "8", "fast"): fast8,
        ("REPLAY_vs_KEEP", "6", "pair_S"): pair6,
        ("REPLAY_vs_KEEP", "7", "pair_S"): pair7,
        ("REPLAY_vs_KEEP", "8", "pair_S"): pair8,
        ("REPLAY_vs_DROP", "8", "slow"): drop8,
    }
    for (comp_name, step, pop), table in special.items():
        cand, ref = runner._COMP_ARMS[comp_name]
        _apply_table(arms, cand, ref, step, pop, table)
    # Recompute overall single margins from slow+fast.
    for arm in core.ARMS:
        for step in ("6", "7", "8"):
            single = arms[arm]["steps"][step]["single"]
            single["overall"]["valid"] = (single["slow"]["valid"]
                                           + single["fast"]["valid"])
            single["overall"]["hits"] = (single["slow"]["hits"]
                                          + single["fast"]["hits"])
            single["overall"]["missing"] = (single["overall"]["n"]
                                             - single["overall"]["valid"])
    if valid_slow_replay is not None:
        arms["REPLAY"]["steps"]["8"]["single"]["slow"]["valid"] = valid_slow_replay
    if valid_slow_keep is not None:
        arms["KEEP"]["steps"]["8"]["single"]["slow"]["valid"] = valid_slow_keep
    if valid_fast_replay is not None:
        arms["REPLAY"]["steps"]["8"]["single"]["fast"]["valid"] = valid_fast_replay
    if valid_fast_keep is not None:
        arms["KEEP"]["steps"]["8"]["single"]["fast"]["valid"] = valid_fast_keep
    if valid_drop is not None:
        arms["DROP"]["steps"]["8"]["single"]["slow"]["valid"] = valid_drop
    for arm in core.ARMS:
        for step in ("6", "7", "8"):
            single = arms[arm]["steps"][step]["single"]
            single["overall"]["valid"] = (single["slow"]["valid"]
                                           + single["fast"]["valid"])
            single["overall"]["hits"] = (single["slow"]["hits"]
                                          + single["fast"]["hits"])
            single["overall"]["missing"] = (single["overall"]["n"]
                                             - single["overall"]["valid"])
    comparisons = {}
    for comp_name, (cand, ref) in runner._COMP_ARMS.items():
        comparisons[comp_name] = {}
        for step in ("6", "7", "8"):
            comparisons[comp_name][step] = {}
            for pop in ("slow", "fast", "pair_S"):
                if pop in ("slow", "fast"):
                    cb = arms[cand]["steps"][step]["single"][pop]
                    rb = arms[ref]["steps"][step]["single"][pop]
                    ch, rh = cb["hits"], rb["hits"]
                else:
                    cb = arms[cand]["steps"][step]["S"]
                    rb = arms[ref]["steps"][step]["S"]
                    ch, rh = cb["double_count"], rb["double_count"]
                table = _table_from_hits(ch, rh)
                comparisons[comp_name][step][pop] = _comp_from_table(table)
    for (comp_name, step, pop), table in special.items():
        comparisons[comp_name][step][pop] = _comp_from_table(table)
    real_steps = {}
    total = valid = hits = 0
    all_valid = all_hit = True
    for step in map(str, range(1, 9)):
        bad = (not readout_ok) and step == "1"
        slow = _single_block(128, 127 if bad else 128, 127 if bad else 128)
        fast = _single_block(128, 128, 128)
        overall = _single_block(256, 255 if bad else 256, 255 if bad else 256)
        real_steps[step] = {"single": {
            "overall": overall, "slow": slow, "fast": fast}}
        total += overall["n"]
        valid += overall["valid"]
        hits += overall["hits"]
        all_valid = all_valid and overall["valid"] == overall["n"]
        all_hit = all_hit and overall["hits"] == overall["n"]
    real = dict(
        steps=real_steps, total=total, valid=valid, hits=hits,
        all_valid=all_valid, all_hit=all_hit,
        ok=all_valid and all_hit)
    return dict(arms=arms, comparisons=comparisons, real_readout=real)


def _make_per_seed(maker=None):
    per = {}
    for seed in core.SEEDS:
        entry = maker(seed) if maker is not None else _make_entry()
        entry["seed"] = seed
        per[str(seed)] = entry
    return per


def _v730_condition_table():
    per = {}
    for seed in core.SEEDS:
        row = core.R2_KEEP_000_TABLE[str(seed)]
        branch = {
            "6": {"S": {"pair_valid": row["H6_S_valid"],
                        "double_count": row["H6_S_hits"]}},
            "7": {"S": {"pair_valid": row["H7_S_valid"],
                        "double_count": row["H7_S_hits"]}},
            "8": {
                "single": {
                    "slow": {"valid": row["H8_slow_valid"],
                             "hits": row["H8_slow_hits"]},
                    "fast": {"valid": row["H8_fast_valid"],
                             "hits": row["H8_fast_hits"]},
                },
                "S": {"pair_valid": row["H8_S_valid"],
                      "double_count": row["H8_S_hits"]},
            },
        }
        per[str(seed)] = {"arms": {"A": {"conditions": {"clear": {
            "branch_metrics": {"000": branch}}}}}}
    return per


def _ideal_table(valid, hits):
    return [[hits, valid - hits, 128 - valid], [0, 0, 0], [0, 0, 0]]


def _make_ideal_entry(seed):
    row = core.R2_KEEP_000_TABLE[str(seed)]
    return _make_entry(
        slow8=_ideal_table(row["H8_slow_valid"], row["H8_slow_hits"]),
        fast8=_ideal_table(row["H8_fast_valid"], row["H8_fast_hits"]),
        pair6=_ideal_table(row["H6_S_valid"], row["H6_S_hits"]),
        pair7=_ideal_table(row["H7_S_valid"], row["H7_S_hits"]),
        pair8=_ideal_table(row["H8_S_valid"], row["H8_S_hits"]),
        drop8=_gain(7), continuous_replay=128,
        continuous_keep=row["H8_S_hits"])


def _make_ideal_per_seed():
    per = {}
    for seed in core.SEEDS:
        entry = _make_ideal_entry(seed)
        entry["seed"] = seed
        per[str(seed)] = entry
    return per


def _full_verify_entry(entry):
    entry = deepcopy(entry)
    entry["prefix"] = dict(steps=_empty_steps(("1", "2", "3", "4", "5")),
                           continuous={"pair_S": {"double_count": 0}})
    entry["h5_to_h8"] = {}
    for arm in core.ARMS:
        entry["h5_to_h8"][arm] = {}
        for scope, total in (("overall", 256), ("slow", 128), ("fast", 128)):
            table = [[0, 0, 0], [0, 0, 0], [0, 0, total]]
            entry["h5_to_h8"][arm][scope] = table
    entry["state_diagnostics"] = {"states": {}, "delta_diff": {},
                                  "prediction_mse": {}}
    entry["checks"] = {"restore_equal_keep": True, "restore_max_abs": 0.0,
                       "prefix_complete": True}
    return entry


class VisualContractV732(unittest.TestCase):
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
        cls.base_full = core.make_base()
        cls.base = core.slice_base(cls.base_full, range(40))
        cls.images = core.fixture_images()[:40]
        cls.encoded = core.encode_frames(
            cls.model, cls.images, "cpu", core.BATCH)
        cls.res = core.evaluate_v732(
            cls.model, cls.probe, cls.base, cls.encoded,
            batch_size=core.BATCH)

    def test_fixture_audit_and_non_adjacent_pairing(self):
        audit = core.fixture_audit()
        self.assertEqual(audit["rows"], 256)
        self.assertEqual(audit["pairs"], 128)
        self.assertEqual(audit["unique_frames"], 1084)
        self.assertEqual(audit["full_sha256"], core.EXPECTED_FIXTURE_HASH)
        self.assertEqual(audit["history_sha256"], core.EXPECTED_HISTORY_HASH)
        base = self.base_full
        pair_s, pair_o = v730.pairings()
        self.assertEqual(base["pairs_S"], pair_s)
        self.assertEqual(base["pairs_O"], pair_o)
        self.assertEqual(
            audit["pair_S_sha256"],
            "8b4a367aa3bbeefd963602a2aa8ad156341610727c6e1867708ba57fe0518757")
        self.assertEqual(
            audit["pair_O_sha256"],
            "bfdeaca695bb89f04b783ef90470014ec0bf5e676b0ba3819c477ef57ac4d209")
        self.assertTrue(any(abs(l - r) != 1 for l, r in pair_s))
        self.assertIn((3, 0), pair_s)
        # Explicit index masks, not batch-adjacent rows.
        n = 8
        pairs = [(3, 0), (1, 2)]
        hits = torch.tensor([[True, False]] * 8)
        hits[:, 0] = torch.tensor([True, False, False, True, False, False, False, False])
        arrays = dict(
            valid=torch.tensor([[True, True]] * 8),
            hits=hits,
        )
        masks = core.pair_masks_new(arrays, 0, pairs)
        self.assertEqual(masks["valid"], [True, True])
        self.assertEqual(masks["double"], [True, False])
        # Analytic / pixel / static baselines.
        baseline = core.verify_baselines(base, core.fixture_images())
        self.assertEqual(baseline["analytic"]["hits"], 2048)
        self.assertEqual(baseline["pixel"]["hits"], 2048)
        self.assertEqual(baseline["static"]["hits"], 0)
        self.assertEqual(baseline["pixel_analytic_max_abs"], 0.0)

    def test_future_true_frame_perturbation_changes_no_prediction(self):
        enc2 = self.encoded.clone()
        enc2[:, core.HISTORY:] = 1.0 - enc2[:, core.HISTORY:]
        self.assertFalse(torch.equal(enc2, self.encoded))
        res2 = core.evaluate_v732(
            self.model, self.probe, self.base, enc2, batch_size=core.BATCH)
        self.assertTrue(runner._prediction_arrays_equal(self.res, res2))
        # Future frames do affect the offline true-frame readout.
        self.assertTrue(
            not torch.equal(self.res["arrays"]["readout"]["hits"],
                            res2["arrays"]["readout"]["hits"])
            or not torch.equal(self.res["arrays"]["readout"]["valid"],
                               res2["arrays"]["readout"]["valid"]))
        # Prefix and every arm decoded arrays match exactly.
        runner._same_arrays(self.res["arrays"]["prefix"],
                            res2["arrays"]["prefix"], True)
        for arm in core.ARMS:
            runner._same_arrays(self.res["arrays"]["arms"][arm],
                                res2["arrays"]["arms"][arm], True)

    def test_restore_identity_half_start_drop_and_negatives(self):
        enc = self.encoded.to("cpu")
        y_hist = enc[:, :core.HISTORY]
        prefix = core.prefix_rollout(self.model, y_hist)
        self.assertIsNotNone(prefix["m_minus1"])
        self.assertEqual(prefix["states"].shape[1], 5)
        buffer = torch.stack(
            [y_hist[:, 5]] + [prefix["preds"][:, i] for i in range(5)], 1)
        z5 = buffer[:, -1]
        m_keep = core.arm_m5(self.model, "KEEP", prefix, buffer)
        keep = core.arm_suffix(self.model, z5, m_keep)
        m_restore = core.arm_m5(self.model, "RESTORE", prefix, buffer)
        restore = core.arm_suffix(self.model, z5, m_restore)
        self.assertTrue(torch.equal(m_keep, m_restore))
        self.assertTrue(torch.equal(keep["states"], restore["states"]))
        self.assertTrue(torch.equal(keep["deltas"], restore["deltas"]))
        self.assertTrue(torch.equal(keep["preds"], restore["preds"]))
        self.assertTrue(self.res["checks"]["restore_equal_keep"])
        self.assertEqual(self.res["checks"]["restore_max_abs"], 0.0)
        # HALF starts from exactly 0.5 * m[-1], not full m[-1] or zero.
        half_m5 = core.arm_m5(self.model, "HALF", prefix, buffer)
        half_expected = core.consume_buffer(
            self.model, 0.5 * prefix["m_minus1"], buffer)
        self.assertTrue(torch.equal(half_m5, half_expected))
        self.assertGreater(float((half_m5 - m_restore).abs().max()), 0.0)
        replay_m5 = core.arm_m5(self.model, "REPLAY", prefix, buffer)
        self.assertGreater(float((half_m5 - replay_m5).abs().max()), 0.0)
        drop_m5 = core.arm_m5(self.model, "DROP", prefix, buffer)
        drop_expected = self.model._update(
            buffer[:, -1], torch.zeros_like(prefix["m_minus1"]), None)
        self.assertTrue(torch.equal(drop_m5, drop_expected))
        self.assertTrue(self.res["checks"]["prefix_complete"])
        # Wrong m[-1] offset (using m0) must change predictions.
        m_wrong = core.consume_buffer(self.model, prefix["states"][:, 0], buffer)
        wrong = core.arm_suffix(self.model, z5, m_wrong)
        self.assertGreater(float((wrong["preds"] - keep["preds"]).abs().max()), 0.0)
        # Re-consuming z5 must change predictions.
        m_double = core.consume_buffer(
            self.model, prefix["m_minus1"], buffer, extra_z5=True)
        double = core.arm_suffix(self.model, z5, m_double)
        self.assertGreater(float((double["preds"] - keep["preds"]).abs().max()), 0.0)
        # DROP performs exactly one update (z5 from zero); KEEP one; REPLAY six.
        calls = {"n": 0}
        original = self.model._update

        def counted(*args, **kwargs):
            calls["n"] += 1
            return original(*args, **kwargs)

        with patch.object(self.model, "_update", side_effect=counted):
            for arm, expected in (("DROP", 1), ("KEEP", 1), ("REPLAY", 6),
                                  ("RESTORE", 6), ("HALF", 6)):
                calls["n"] = 0
                core.arm_m5(self.model, arm, prefix, buffer)
                self.assertEqual(calls["n"], expected, arm)
        # Evaluator H6-H8 must start from predicted z5, not y0 encoding.
        enc4 = self.encoded[:4]
        prefix4 = core.prefix_rollout(self.model, enc4[:, :core.HISTORY])
        buffer4 = torch.stack(
            [enc4[:, 5]] + [prefix4["preds"][:, i] for i in range(5)], 1)
        keep4 = core.arm_suffix(
            self.model, buffer4[:, -1],
            core.arm_m5(self.model, "KEEP", prefix4, buffer4))
        wrong_y0 = core.arm_suffix(
            self.model, enc4[:, 5],
            core.arm_m5(self.model, "KEEP", prefix4, buffer4))
        self.assertFalse(torch.equal(keep4["preds"], wrong_y0["preds"]))
        energy = core.v724.readout.template_energy(self.probe)
        for h in range(3):
            xy, flags = core._decode_z(keep4["preds"][:, h], self.probe, energy)
            valid = torch.isfinite(xy).all(-1)
            target = self.base_full["targets"][core.H6_INDEX + h][:4].double()
            hits = valid & ((xy - target).norm(dim=-1) <= core.RADIUS_M)
            got = self.res["arrays"]["arms"]["KEEP"]
            self.assertTrue(torch.equal(
                valid, got["valid"][:4, h]))
            self.assertTrue(torch.equal(hits, got["hits"][:4, h]))
            both = valid & got["valid"][:4, h]
            if bool(both.any()):
                self.assertTrue(torch.equal(
                    xy[both], got["xy"][:4, h][both]))
        # RESTORE relative diagnostics are exactly zero.
        diag = self.res["state_diagnostics"]
        self.assertIn("RESTORE.m5.state_diff_rms", diag["states"])
        self.assertEqual(
            diag["states"]["RESTORE.m5.state_diff_rms"]["slow"]["median"], 0.0)
        self.assertEqual(
            diag["delta_diff"]["RESTORE.m5.delta_diff_rms"]["fast"]["p95"], 0.0)

    def test_branch_order_and_sample_isolation(self):
        enc = self.encoded.to("cpu")
        y_hist = enc[:, :core.HISTORY]
        prefix = core.prefix_rollout(self.model, y_hist)
        buffer = torch.stack(
            [y_hist[:, 5]] + [prefix["preds"][:, i] for i in range(5)], 1)
        z5 = buffer[:, -1]

        def run_arms(order):
            out = {}
            for arm in order:
                m5 = core.arm_m5(self.model, arm, prefix, buffer)
                out[arm] = core.arm_suffix(self.model, z5, m5)
            return out

        first = run_arms(core.ARMS)
        second = run_arms(tuple(reversed(core.ARMS)))
        for arm in core.ARMS:
            self.assertTrue(torch.equal(first[arm]["preds"],
                                        second[arm]["preds"]), arm)
            self.assertTrue(torch.equal(first[arm]["states"],
                                        second[arm]["states"]), arm)
        # Sample isolation: a subset evaluated alone must equal the same rows
        # inside the 40-row run, including per-batch tail shapes.
        indices = [0, 3, 7, 12, 24, 39]
        sub_base = core.slice_base(self.base, indices)
        idx_t = torch.tensor(indices)
        # Reuse fixed-batch encodings so only the evaluated window changes;
        # batch composition must not change decoded predictions.
        sub_enc = self.encoded[idx_t]
        sub = core.evaluate_v732(
            self.model, self.probe, sub_base, sub_enc, batch_size=3)
        self.assertEqual((core.BATCH, core.TAIL_BATCH), (24, 16))
        for arm in core.ARMS:
            runner._same_arrays(
                runner._slice_arrays(self.res["arrays"]["arms"][arm], idx_t),
                sub["arrays"]["arms"][arm], True)
        runner._same_arrays(
            runner._slice_arrays(self.res["arrays"]["prefix"], idx_t),
            sub["arrays"]["prefix"], True)
        runner._same_arrays(
            runner._slice_arrays(self.res["arrays"]["readout"], idx_t),
            sub["arrays"]["readout"], True)
        # Tail 16 standalone equals the 24:40 tail slice.
        tail_base = core.slice_base(self.base, range(core.BATCH, 40))
        tail = core.evaluate_v732(
            self.model, self.probe, tail_base, self.encoded[core.BATCH:],
            batch_size=core.TAIL_BATCH)
        for arm in core.ARMS:
            runner._same_arrays(
                runner._slice_arrays(self.res["arrays"]["arms"][arm],
                                     slice(core.BATCH, None)),
                tail["arrays"]["arms"][arm], True)
        runner._same_arrays(
            runner._slice_arrays(self.res["arrays"]["prefix"],
                                 slice(core.BATCH, None)),
            tail["arrays"]["prefix"], True)
        # Cross-batch pairing with batch 5 splits at least one explicit S pair.
        split = core.evaluate_v732(
            self.model, self.probe, self.base, self.encoded, batch_size=5)
        self.assertTrue(any(l // 5 != r // 5 for l, r in self.base["pairs_S"]))
        for arm in core.ARMS:
            runner._same_arrays(self.res["arrays"]["arms"][arm],
                                split["arrays"]["arms"][arm], True)

    def test_old_block_and_mask_compare_contract(self):
        block = deepcopy(self.res["arms"]["KEEP"]["steps"]["6"])
        self.assertTrue(v731.compare_bridge_block(block, deepcopy(block), "self"))
        bad = deepcopy(block)
        bad["single"]["slow"]["hits"] += 1
        with self.assertRaises(ValueError):
            v731.compare_bridge_block(block, bad, "self")
        masks = core.pair_masks_new(
            self.res["arrays"]["arms"]["KEEP"], 0, self.base["pairs_S"])
        self.assertTrue(v731.compare_bridge_masks(
            masks, deepcopy(masks), "self"))
        bad_masks = deepcopy(masks)
        bad_masks["double"][0] = not bad_masks["double"][0]
        with self.assertRaises(ValueError):
            v731.compare_bridge_masks(masks, bad_masks, "self")

    def test_full_fixture_denominators_and_json(self):
        enc = core.encode_frames(
            self.model, core.fixture_images(), "cpu", core.BATCH)
        res = core.evaluate_v732(
            self.model, self.probe, self.base_full, enc,
            batch_size=core.BATCH)
        self.assertTrue(res["checks"]["restore_equal_keep"])
        self.assertEqual(res["checks"]["restore_max_abs"], 0.0)
        self.assertEqual(res["real_readout"]["total"], 2048)
        json.dumps({k: v for k, v in res.items() if k != "arrays"},
                   allow_nan=False)
        for step in ("1", "2", "3", "4", "5"):
            block = res["prefix"]["steps"][step]
            self.assertEqual(block["single"]["overall"]["n"], 256)
            self.assertEqual(block["single"]["slow"]["n"], 128)
            self.assertEqual(block["S"]["n_pairs"], 128)
        for arm in core.ARMS:
            for step in ("6", "7", "8"):
                block = res["arms"][arm]["steps"][step]
                self.assertEqual(block["single"]["overall"]["n"], 256)
                self.assertEqual(block["single"]["fast"]["n"], 128)
                self.assertEqual(block["S"]["n_pairs"], 128)
        for comp in res["comparisons"].values():
            for step in ("6", "7", "8"):
                for pop in ("slow", "fast", "pair_S"):
                    self.assertEqual(
                        sum(map(sum, comp[step][pop]["cross_table"])), 128)
        for arm in core.ARMS:
            for scope, total in (("overall", 256), ("slow", 128),
                                 ("fast", 128)):
                self.assertEqual(sum(map(sum, res["h5_to_h8"][arm][scope])),
                                 total)

    def test_metrics_three_state_missing_and_state_diagnostics(self):
        res = self.res
        json.dumps({k: v for k, v in res.items() if k != "arrays"},
                   allow_nan=False)
        for step in ("1", "2", "3", "4", "5"):
            block = res["prefix"]["steps"][step]
            self.assertEqual(block["single"]["overall"]["n"], 40)
            self.assertEqual(block["single"]["slow"]["n"], 20)
            self.assertEqual(block["S"]["n_pairs"], len(self.base["pairs_S"]))
        for arm in core.ARMS:
            for step in ("6", "7", "8"):
                block = res["arms"][arm]["steps"][step]
                self.assertEqual(block["single"]["overall"]["n"], 40)
                self.assertEqual(block["single"]["slow"]["n"], 20)
                self.assertEqual(block["S"]["n_pairs"], len(self.base["pairs_S"]))
                for scope in ("slow", "fast"):
                    single = block["single"][scope]
                    for key in ("direction", "direction_denominator", "stride",
                                "stride_denominator", "endpoint_valid"):
                        self.assertIn(key, single)
        # H6 direction/stride starts from common z5 readout.
        common = res["arrays"]["common_h5"]
        replay = res["arrays"]["arms"]["REPLAY"]
        m = core._single_metrics(
            self.base, replay, 0, core.H6_INDEX,
            torch.ones(self.base["n"], dtype=torch.bool),
            prev_xy=common["xy"], prev_valid=common["valid"])
        self.assertEqual(m["endpoint_valid"],
                         res["arms"]["REPLAY"]["steps"]["6"]["single"]["overall"]["endpoint_valid"])
        for comp_name in ("REPLAY_vs_KEEP", "HALF_vs_KEEP",
                          "RESTORE_vs_KEEP", "DROP_vs_KEEP",
                          "REPLAY_vs_DROP"):
            for step in ("6", "7", "8"):
                for pop in ("slow", "fast", "pair_S"):
                    block = res["comparisons"][comp_name][step][pop]
                    self.assertEqual(sum(map(sum, block["cross_table"])),
                                     len(self.base["pairs_S"])
                                     if pop == "pair_S" else 20)
                    self.assertEqual(block["reverse_cross_table"],
                                     v731.transpose_table(block["cross_table"]))
        # Three-state missing handling directly.
        arrays = dict(
            xy=torch.tensor([[[0., 0.]], [[float("nan"), float("nan")]],
                             [[1., 1.]], [[2., 2.]]], dtype=torch.double),
            valid=torch.tensor([[True], [False], [True], [True]]),
            hits=torch.tensor([[True], [False], [True], [True]]),
            reject={k: torch.tensor([[False], [True], [False], [False]])
                    for k in s723.REJECT_KEYS},
        )
        base_small = core.slice_base(self.base_full, range(4))
        metrics = core._single_metrics(
            base_small, arrays, 0, 0,
            torch.ones(4, dtype=torch.bool))
        self.assertEqual(metrics["valid"], 3)
        self.assertEqual(metrics["missing"], 1)
        self.assertEqual(metrics["hits"], 3)
        self.assertIsNone(metrics["mae_m"])
        self.assertIsNone(metrics["p95_m"])
        self.assertTrue(all(v == 1 for v in metrics["rejections"].values()))
        # Pair double requires both rows valid.
        pair_metrics = core._pair_metrics(arrays, 0, [(0, 1), (2, 3)])
        self.assertEqual(pair_metrics["pair_valid"], 1)
        self.assertEqual(pair_metrics["double_count"], 1)
        codes = core._pair_codes(arrays, 0, [(0, 1), (2, 3)])
        self.assertEqual(codes.tolist(), [2, 0])
        # H5 -> H8 transitions and state diagnostics are present.
        for arm in core.ARMS:
            for scope, total in (("overall", 40), ("slow", 20), ("fast", 20)):
                self.assertEqual(
                    sum(map(sum, res["h5_to_h8"][arm][scope])), total)
        self.assertIn("REPLAY.m5.state_diff_rms", res["state_diagnostics"]["states"])
        self.assertIn("REPLAY.m5.delta_diff_rms",
                      res["state_diagnostics"]["delta_diff"])
        self.assertIn("KEEP.H6.raw4.mse",
                      res["state_diagnostics"]["prediction_mse"])
        self.assertIn("KEEP.H6.learned.mse",
                      res["state_diagnostics"]["prediction_mse"])

    def test_nonfinite_and_all_rejected_latent_roll(self):
        energy = core.v724.readout.template_energy(self.probe)
        with self.assertRaises(ValueError):
            core._decode_z(torch.full((1, 16, 32, 32), float("nan")),
                           self.probe, energy)
        with patch.object(
                self.model.predict_delta, "forward",
                side_effect=lambda h: torch.full_like(h, float("nan"))):
            with self.assertRaises(ValueError):
                core.prefix_rollout(self.model, self.encoded[:4, :6])
        prefix4 = core.prefix_rollout(self.model, self.encoded[:4, :6])
        buffer4 = torch.stack(
            [self.encoded[:4, 5]]
            + [prefix4["preds"][:, i] for i in range(5)], 1)
        with patch.object(
                self.model.predict_delta, "forward",
                side_effect=lambda h: torch.full_like(h, float("nan"))):
            with self.assertRaises(ValueError):
                core.arm_suffix(self.model, buffer4[:, -1],
                                prefix4["states"][:, 4])
        with patch.object(
                self.model, "_update",
                side_effect=lambda *args, **kwargs: torch.full_like(args[0], float("nan"))):
            with self.assertRaises(ValueError):
                core.consume_buffer(
                    self.model, prefix4["m_minus1"], buffer4)
        bad_malformed = torch.tensor([[float("nan"), 1.0]], dtype=torch.double)
        bad_flags = {k: torch.tensor([True])
                     for k in s723.REJECT_KEYS}
        with patch.object(core.s723, "_decode_step",
                          return_value=(bad_malformed, bad_flags)):
            with self.assertRaises(ValueError):
                core._decode_z(torch.zeros((1, 16, 32, 32)), self.probe, energy)
        # All-rejected decode is legal: latent rolling continues, no hits.
        sub = core.slice_base(self.base, range(8))
        enc = self.encoded[:8]
        nan_xy = torch.full((8, 2), float("nan"), dtype=torch.double)

        def rejected_decode(preds, probe, energy):
            m = preds.shape[0]
            flags = {k: torch.ones(m, dtype=torch.bool)
                     for k in s723.REJECT_KEYS}
            return nan_xy[:m], flags

        with patch.object(core, "_decode_z", side_effect=rejected_decode):
            res = core.evaluate_v732(
                self.model, self.probe, sub, enc, batch_size=core.BATCH)
        self.assertEqual(int(res["arrays"]["prefix"]["valid"].sum()), 0)
        for arm in core.ARMS:
            self.assertEqual(int(res["arrays"]["arms"][arm]["valid"].sum()), 0)
            self.assertEqual(int(res["arrays"]["arms"][arm]["hits"].sum()), 0)
        self.assertFalse(res["real_readout"]["ok"])

    def test_decide_boundaries_protection_readout_and_drop(self):
        per = _make_per_seed()
        d = core.decide(per)
        self.assertEqual(d["decision_label"], "replay_supported")
        self.assertTrue(d["follow_up_reset"])
        self.assertFalse(d["readout_unresolved"])
        self.assertEqual(d["drop_comparison_status"], "replay_better")
        self.assertFalse(d["training_permission"])
        self.assertTrue(d["fixed_time_only"])
        self.assertTrue(d["no_independent_generalization_claim"])
        # Main +13 boundary.
        for gain, expected in ((12, False), (13, True), (14, True)):
            got = core.decide(_make_per_seed(
                lambda s: _make_entry(slow8=_gain(gain))))["replay_supported"]
            self.assertEqual(got, expected, f"main {gain}")
        # 4/5 seed threshold.
        per3 = _make_per_seed(
            lambda s: _make_entry(slow8=_gain(13) if s <= 3 else _neutral()))
        self.assertFalse(core.decide(per3)["replay_supported"])
        per4 = _make_per_seed(
            lambda s: _make_entry(slow8=_gain(13) if s <= 4 else _neutral()))
        self.assertTrue(core.decide(per4)["replay_supported"])
        # S pair +7 boundary at H8.
        for gain, expected in ((6, False), (7, True), (8, True)):
            got = core.decide(_make_per_seed(
                lambda s: _make_entry(pair8=_gain(gain))))["follow_up_reset"]
            self.assertEqual(got, expected, f"pair8 {gain}")
        # Fast ball -6 floor.
        for loss, expected in ((7, False), (6, True), (5, True)):
            got = core.decide(_make_per_seed(
                lambda s: _make_entry(fast8=_loss_simple(loss))))[
                "follow_up_reset"]
            self.assertEqual(got, expected, f"fast -{loss}")
        # S step 6/7 -6 floor.
        for loss, expected in ((7, False), (6, True), (5, True)):
            got = core.decide(_make_per_seed(
                lambda s: _make_entry(pair6=_loss_simple(loss),
                                      pair7=_loss_simple(loss))))[
                "follow_up_reset"]
            self.assertEqual(got, expected, f"pair floor -{loss}")
        # Continuous double must not decrease.
        got = core.decide(_make_per_seed(
            lambda s: _make_entry(continuous_replay=6,
                                  continuous_keep=7)))["follow_up_reset"]
        self.assertFalse(got)
        # Coverage 121/122/123 boundary.
        for valid, expected in ((121, False), (122, True), (123, True)):
            got = core.decide(_make_per_seed(
                lambda s: _make_entry(valid_slow_replay=valid)))[
                "replay_supported"]
            self.assertEqual(got, expected, f"valid {valid}")
        # Reverse same-line harm is reported separately.
        drev = core.decide(_make_per_seed(
            lambda s: _make_entry(slow8=_loss_simple(13))))
        self.assertFalse(drev["replay_supported"])
        self.assertTrue(drev["reverse_supported"])
        self.assertEqual(len(drev["reverse_support_seeds"]), 5)
        # Readout miss blocks follow-up while keeping raw counts.
        dro = core.decide(_make_per_seed(
            lambda s: _make_entry(readout_ok=(s != 1))))
        self.assertTrue(dro["readout_unresolved"])
        self.assertEqual(dro["readout_unresolved_seeds"], [1])
        self.assertFalse(dro["follow_up_reset"])
        self.assertEqual(dro["decision_label"], "replay_supported")
        self.assertEqual(dro["next_step"], "readout_unresolved")
        # DROP missing too much -> not comparable; sufficient -> boundary +7.
        per_drop_missing = _make_per_seed(
            lambda s: _make_entry(valid_drop=121 if s <= 2 else 128))
        self.assertEqual(core.decide(per_drop_missing)[
            "drop_comparison_status"], "not_comparable")
        for gain, expected in ((6, False), (7, True), (8, True)):
            got = core.decide(_make_per_seed(
                lambda s: _make_entry(drop8=_gain(gain))))[
                "drop_comparison_status"]
            self.assertEqual(got, "replay_better" if expected else "not_supported",
                             f"drop {gain}")
        # KEEP coverage boundary (including both sides of 122).
        for valid, expected in ((121, False), (122, True), (123, True)):
            got = core.decide(_make_per_seed(
                lambda s: _make_entry(valid_slow_keep=valid)))[
                "replay_supported"]
            self.assertEqual(got, expected, f"keep valid {valid}")
        # Fast-ball protection coverage boundary.
        for valid, expected in ((121, False), (122, True)):
            got = core.decide(_make_per_seed(
                lambda s: _make_entry(valid_fast_replay=valid)))[
                "follow_up_reset"]
            self.assertEqual(got, expected, f"fast valid {valid}")
        # S pair protection coverage boundary.
        for valid, expected in ((121, False), (122, True)):
            per_pc = _make_per_seed()
            for seed in core.SEEDS:
                per_pc[str(seed)]["arms"]["REPLAY"]["steps"]["8"]["S"][
                    "pair_valid"] = valid
            self.assertEqual(core.decide(per_pc)["follow_up_reset"], expected,
                             f"pair valid {valid}")
        # Conservative lower bound fails while d and c pass.
        cov_table = [[70, 13, 0], [0, 39, 1], [0, 5, 0]]
        cov_rec = v731.compare_cross(cov_table)
        self.assertEqual((cov_rec["d"], cov_rec["c"], cov_rec["lower"]),
                         (13, 13, 12))
        dcov = core.decide(_make_per_seed(
            lambda s: _make_entry(slow8=cov_table)))
        self.assertFalse(dcov["replay_supported"])
        # Follow-up needs 4/5 same seeds (not just main support).
        def make_follow(protect_count):
            def maker(seed):
                if seed <= 4:
                    pair8 = (_gain(7) if seed <= protect_count
                             else _neutral())
                    return _make_entry(pair8=pair8)
                return _make_entry(slow8=_neutral())
            return core.decide(_make_per_seed(maker))
        d_f3 = make_follow(3)
        d_f4 = make_follow(4)
        self.assertTrue(d_f3["replay_supported"])
        self.assertFalse(d_f3["follow_up_reset"])
        self.assertEqual(d_f3["followup_seeds_raw"], [1, 2, 3])
        self.assertTrue(d_f4["follow_up_reset"])
        self.assertEqual(d_f4["followup_seeds_raw"], [1, 2, 3, 4])
        # DROP exact 122 coverage boundary.
        self.assertEqual(core.decide(_make_per_seed(
            lambda s: _make_entry(valid_drop=122)))[
            "drop_comparison_status"], "replay_better")
        # HALF and RESTORE are descriptive/non-voting: mutations cannot
        # change the decision.
        per_half = _make_per_seed()
        per_restore = _make_per_seed()
        for seed in core.SEEDS:
            per_half[str(seed)]["comparisons"]["HALF_vs_KEEP"]["8"][
                "slow"] = _comp_from_table(_loss_simple(30))
            per_restore[str(seed)]["arms"]["RESTORE"]["steps"]["8"][
                "single"]["slow"]["hits"] = 0
            per_restore[str(seed)]["comparisons"]["RESTORE_vs_KEEP"]["8"][
                "slow"] = _comp_from_table(_loss_simple(30))
        self.assertEqual(core.decide(per_half), d)
        self.assertEqual(core.decide(per_restore), d)

    def test_r2_reachability_public_table_and_ideal_candidate(self):
        reach = core.threshold_reachability()
        self.assertEqual(core.R2_KEEP_000_TABLE_SHA256,
                         "8c55bf50c97081a229dc4be64ca9260f9dfbb57382663d13bf2d506f9d6d8321")
        self.assertEqual(reach["slow_conservative_upper"],
                         [78, 53, 50, 24, 92])
        self.assertEqual(reach["r1"]["count"], 1)
        self.assertEqual(reach["r2"]["count"], 5)
        self.assertEqual(reach["r1"]["eligible_seeds"], [4])
        self.assertEqual(reach["r2"]["eligible_seeds"], list(core.SEEDS))
        self.assertEqual(core.synthetic_checks()["reachability"], reach)
        expected_upper = []
        for seed in core.SEEDS:
            row = core.R2_KEEP_000_TABLE[str(seed)]
            valid = row["H8_slow_valid"]
            hits = row["H8_slow_hits"]
            table = _ideal_table(valid, hits)
            self.assertEqual(table[0], [hits, valid - hits, 128 - valid])
            self.assertEqual(table[1:], [[0, 0, 0], [0, 0, 0]])
            rec = v731.compare_cross(table)
            self.assertEqual(rec["d"], 128 - hits)
            self.assertEqual(rec["c"], valid - hits)
            self.assertEqual(rec["lower"], valid - hits)
            expected_upper.append(rec["c"])
        self.assertEqual(expected_upper, [78, 53, 50, 24, 92])
        per = _make_ideal_per_seed()
        r1 = core.decide(per)
        r2 = core.decide_r2(per)
        self.assertEqual(r1["main_support_seeds"], [4])
        self.assertEqual(r1["followup_seeds_raw"], [4])
        self.assertFalse(r1["follow_up_reset"])
        self.assertTrue(r1["per_seed"]["4"]["pass_main"])
        self.assertTrue(r1["per_seed"]["4"]["protection"]["all"])
        for seed in (1, 2, 3, 5):
            self.assertFalse(r1["per_seed"][str(seed)]["pass_main"])
            self.assertFalse(r1["per_seed"][str(seed)]["coverage_ok"])
        self.assertTrue(r2["replay_supported"])
        self.assertEqual(r2["decision_label"], "replay_supported_r2")
        self.assertEqual(r2["main_support_seeds"], list(core.SEEDS))
        self.assertEqual(r2["followup_seeds_raw"], list(core.SEEDS))
        self.assertTrue(r2["follow_up_reset"])
        self.assertEqual(r2["drop_comparison_status"], "replay_better")
        for seed in core.SEEDS:
            detail = r2["per_seed"][str(seed)]
            self.assertTrue(detail["coverage_ok_r2"])
            self.assertTrue(detail["pass_main"])
            self.assertTrue(detail["protection"]["all"])
        # The same public table verifies lock-time V7.3.0 000 counts.
        summary = {"per_seed": _v730_condition_table()}
        self.assertTrue(core.verify_v730_r2_table(summary))
        bad = deepcopy(summary)
        bad["per_seed"]["2"]["arms"]["A"]["conditions"]["clear"][
            "branch_metrics"]["000"]["8"]["single"]["slow"]["valid"] -= 1
        with self.assertRaises(ValueError):
            core.verify_v730_r2_table(bad)

    def test_r2_coverage_boundaries_pooling_readout_and_drop(self):
        # REPLAY/KEEP 121/122/123 eligibility boundary.
        for valid, expected in ((121, False), (122, True), (123, True)):
            per = _make_per_seed()
            for seed in core.SEEDS:
                arms = per[str(seed)]["arms"]
                arms["REPLAY"]["steps"]["8"]["single"]["slow"]["valid"] = valid
                arms["KEEP"]["steps"]["8"]["single"]["slow"]["valid"] = valid
            self.assertEqual(core.decide_r2(per)["replay_supported"],
                             expected, f"r2 valid {valid}")
        # KEEP has no absolute floor: REPLAY 122 >= KEEP 121 passes r2,
        # while r1 remains unchanged and fails its old >=122 both rule.
        per = _make_per_seed()
        for seed in core.SEEDS:
            arms = per[str(seed)]["arms"]
            arms["REPLAY"]["steps"]["8"]["single"]["slow"]["valid"] = 122
            arms["KEEP"]["steps"]["8"]["single"]["slow"]["valid"] = 121
        r1 = core.decide(per)
        r2 = core.decide_r2(per)
        self.assertFalse(r1["replay_supported"])
        self.assertTrue(r2["replay_supported"])
        self.assertTrue(r2["per_seed"]["1"]["coverage_ok_r2"])
        self.assertFalse(r1["per_seed"]["1"]["coverage_ok"])
        # Candidate fewer valid than KEEP fails r2 even when >=122.
        per = _make_per_seed()
        for seed in core.SEEDS:
            arms = per[str(seed)]["arms"]
            arms["REPLAY"]["steps"]["8"]["single"]["slow"]["valid"] = 122
            arms["KEEP"]["steps"]["8"]["single"]["slow"]["valid"] = 123
        r2 = core.decide_r2(per)
        self.assertFalse(r2["replay_supported"])
        self.assertFalse(r2["per_seed"]["1"]["coverage_ok_r2"])
        self.assertEqual(r2["unresolved_reasons"]["coverage_insufficient_seeds"],
                         list(core.SEEDS))
        # REPLAY below 122 fails even when KEEP is lower.
        per = _make_per_seed()
        for seed in core.SEEDS:
            arms = per[str(seed)]["arms"]
            arms["REPLAY"]["steps"]["8"]["single"]["slow"]["valid"] = 121
            arms["KEEP"]["steps"]["8"]["single"]["slow"]["valid"] = 121
        self.assertFalse(core.decide_r2(per)["replay_supported"])
        # Filling only KEEP rejections cannot pass c/lower.
        rej_table = [[58, 0, 17], [0, 53, 0], [0, 0, 0]]
        rec = v731.compare_cross(rej_table)
        self.assertEqual((rec["d"], rec["c"], rec["lower"]), (17, 0, 0))
        per = _make_per_seed(lambda s: _make_entry(slow8=rej_table))
        r2 = core.decide_r2(per)
        self.assertFalse(r2["replay_supported"])
        self.assertTrue(r2["per_seed"]["1"]["coverage_ok_r2"])
        self.assertFalse(r2["per_seed"]["1"]["pass_main"])
        # Common-answer passes (c=13) but conservative lower (12) fails.
        cov_table = [[50, 13, 0], [0, 64, 1], [0, 0, 0]]
        rec = v731.compare_cross(cov_table)
        self.assertEqual((rec["d"], rec["c"], rec["lower"]), (13, 13, 12))
        per = _make_per_seed(lambda s: _make_entry(slow8=cov_table))
        r2 = core.decide_r2(per)
        self.assertFalse(r2["replay_supported"])
        self.assertTrue(r2["per_seed"]["1"]["coverage_ok_r2"])
        self.assertEqual(r2["per_seed"]["1"]["main"]["lower"], 12)
        # Candidate counts and follow-up cross-seed pooling thresholds.
        for count, expected in ((3, False), (4, True)):
            per = _make_per_seed(lambda s: _make_entry(
                slow8=_gain(13) if s <= count else _neutral()))
            r2 = core.decide_r2(per)
            self.assertEqual(r2["replay_supported"], expected)
            self.assertEqual(r2["decision_label"],
                             "replay_supported_r2" if expected
                             else "unresolved_r2")
        for protect_count, expected in ((3, False), (4, True)):
            def maker(seed):
                if seed <= 4:
                    return _make_entry(pair8=(_gain(7) if seed <= protect_count
                                              else _neutral()))
                return _make_entry(slow8=_neutral())
            r2 = core.decide_r2(_make_per_seed(maker))
            self.assertTrue(r2["replay_supported"])
            self.assertEqual(r2["followup_seeds_raw"],
                             list(range(1, protect_count + 1)))
            self.assertEqual(r2["follow_up_reset"], expected)
        # True readout miss blocks r2 follow-up; r1 field stays present.
        per = _make_per_seed(lambda s: _make_entry(readout_ok=(s != 1)))
        r1 = core.decide(per)
        r2 = core.decide_r2(per)
        self.assertTrue(r2["replay_supported"])
        self.assertTrue(r2["readout_unresolved"])
        self.assertEqual(r2["readout_unresolved_seeds"], [1])
        self.assertFalse(r2["follow_up_reset"])
        self.assertEqual(r2["next_step"], "readout_unresolved_r2")
        self.assertTrue(r1["readout_unresolved"])
        self.assertEqual(r1["readout_unresolved_seeds"], [1])
        # DROP original rule is byte-for-byte identical in r1 and r2.
        for maker in (
                lambda s: _make_entry(),
                lambda s: _make_entry(valid_drop=121 if s <= 2 else 128),
                lambda s: _make_entry(drop8=_gain(6))):
            per = _make_per_seed(maker)
            r1 = core.decide(per)
            r2 = core.decide_r2(per)
            for key in ("drop_comparison_status", "drop_support_seeds",
                        "drop_comparable_seeds"):
                self.assertEqual(r2[key], r1[key], key)
            self.assertEqual(r2["drop_rule"], "original_r1_unchanged")

    def test_r2_reverse_harm_and_net_hit_change(self):
        # Transposed conservative reverse harm: d_rev=c_rev=lower_rev=13.
        per = _make_per_seed(lambda s: _make_entry(slow8=_loss_simple(13)))
        r1 = core.decide(per)
        r2 = core.decide_r2(per)
        self.assertTrue(r1["reverse_supported"])
        self.assertTrue(r2["reverse_harm_supported"])
        self.assertEqual(r2["reverse_harm_direction"],
                         "KEEP_minus_REPLAY_transposed")
        self.assertEqual(r2["reverse_harm_seeds"], list(core.SEEDS))
        for seed in core.SEEDS:
            rev = r2["per_seed"][str(seed)]["reverse_harm"]
            self.assertEqual((rev["d_rev"], rev["c_rev"], rev["lower_rev"]),
                             (13, 13, 13))
            self.assertFalse(rev["coverage_filtered"])
            net = r2["per_seed"][str(seed)]["net_hit_change"]
            self.assertEqual(net["d"], -13)
            self.assertTrue(net["d_le_minus13"])
            self.assertFalse(net["d_ge_13"])
        self.assertEqual(r2["net_hit_change_h8_slow"]["d_le_minus13_seeds"],
                         list(core.SEEDS))
        self.assertEqual(r2["net_hit_change_h8_slow"]["d_ge_13_seeds"], [])
        self.assertFalse(r2["net_hit_change_h8_slow"]["coverage_filtered"])
        # Reverse boundary 12/13/14 and 3/5 vs 4/5 without coverage.
        for loss, expected in ((12, False), (13, True), (14, True)):
            per = _make_per_seed(lambda s: _make_entry(
                slow8=_loss_simple(loss)))
            self.assertEqual(core.decide_r2(per)["reverse_harm_supported"],
                             expected, f"reverse {loss}")
        for count, expected in ((3, False), (4, True)):
            per = _make_per_seed(lambda s: _make_entry(
                slow8=(_loss_simple(13) if s <= count else _neutral())))
            self.assertEqual(core.decide_r2(per)["reverse_harm_supported"],
                             expected)
        # Low REPLAY coverage: r1 reverse stays failed under old rule,
        # r2 reverse harm still reports no coverage filter.
        per = _make_per_seed(lambda s: _make_entry(slow8=_loss_simple(13)))
        for seed in core.SEEDS:
            per[str(seed)]["arms"]["REPLAY"]["steps"]["8"]["single"][
                "slow"]["valid"] = 121
        r1 = core.decide(per)
        r2 = core.decide_r2(per)
        self.assertFalse(r1["reverse_supported"])
        self.assertTrue(r2["reverse_harm_supported"])
        self.assertEqual(r2["net_hit_change_h8_slow"]["d_le_minus13_seeds"],
                         list(core.SEEDS))
        # d>=13 net change also ignores coverage; main vote still fails.
        per = _make_per_seed(lambda s: _make_entry(slow8=_gain(13)))
        for seed in core.SEEDS:
            per[str(seed)]["arms"]["REPLAY"]["steps"]["8"]["single"][
                "slow"]["valid"] = 121
        r2 = core.decide_r2(per)
        self.assertFalse(r2["replay_supported"])
        self.assertEqual(r2["net_hit_change_h8_slow"]["d_ge_13_seeds"],
                         list(core.SEEDS))
        self.assertEqual(r2["net_hit_change_h8_slow"]["d_le_minus13_seeds"], [])
        # Candidate rejections do not hide all-denominator net change.
        rej_harm = [[30, 10, 0], [15, 45, 0], [10, 18, 0]]
        rec = v731.compare_cross(rej_harm)
        self.assertEqual((rec["d"], rec["c"], rec["lower"]), (-15, -5, -15))
        self.assertEqual((rec["candidate_valid"], rec["reference_valid"]), (100, 128))
        per = _make_per_seed(lambda s: _make_entry(slow8=rej_harm))
        for seed in core.SEEDS:
            per[str(seed)]["arms"]["REPLAY"]["steps"]["8"]["single"][
                "slow"]["valid"] = 100
        r2 = core.decide_r2(per)
        self.assertFalse(r2["per_seed"]["1"]["coverage_ok_r2"])
        self.assertEqual(r2["net_hit_change_h8_slow"]["d_le_minus13_seeds"],
                         list(core.SEEDS))
        self.assertFalse(r2["per_seed"]["1"]["reverse_harm"]["passes"])

    def test_protocol_preflight_and_lock_claims(self):
        cfg = runner.protocol()
        self.assertEqual(cfg["version"], core.VERSION)
        self.assertEqual(cfg["base"], core.BASE)
        self.assertEqual(cfg["target_branch"], core.TARGET_BRANCH)
        self.assertEqual(len(cfg["commit"]), 40)
        self.assertIn("experiments/motion_v732.py", cfg["source_files"])
        self.assertIn("tests/test_shared_visual_v732.py", cfg["source_files"])
        self.assertTrue(cfg["policy"]["no_claude"])
        self.assertEqual(cfg["revision"], "r2")
        self.assertEqual(cfg["revision_r1"], "r1")
        self.assertEqual(cfg["r2_review_table"], core.R2_KEEP_000_TABLE)
        self.assertEqual(cfg["r2_review_table_sha256"],
                         core.R2_KEEP_000_TABLE_SHA256)
        self.assertEqual(cfg["old_v731"]["summary_sha256"],
                         core.OLD_V731_SUMMARY_SHA256)
        self.assertFalse(cfg["old_v731"]["loaded"])
        pre = runner.preflight("cpu")
        self.assertEqual(pre["reachability"]["r1"]["count"], 1)
        self.assertEqual(pre["reachability"]["r2"]["count"], 5)
        with patch.object(runner, "preflight", return_value=pre):
            st = runner.self_test()
        self.assertEqual(st["reachability"], pre["reachability"])
        self.assertTrue(st["checks"]["threshold_reachability"])
        checks = pre["checks"]
        self.assertEqual(checks["archive_reads"], 0)
        self.assertEqual(checks["optimizer_updates"], 0)
        for key in ("fixture_hashes", "threshold_reachability",
                    "baselines", "small_baselines",
                    "restore_equal_keep", "half_start_matches",
                    "m_minus1_wrong_start_differs", "double_z5_differs",
                    "drop_single_update", "replay_six_updates",
                    "native_forward_equal", "future_target_invariant",
                    "tail_batch_equal", "cpu_repeat_equal"):
            self.assertTrue(checks[key], key)
        self.assertFalse(checks["cpu_cuda_checked"])
        with TemporaryDirectory() as td:
            out = Path(td)
            (out / "locks").mkdir()
            p = runner._claim(out, "verify", "a" * 64)
            self.assertTrue(p.is_file())
            with self.assertRaises(ValueError):
                runner._claim(out, "verify", "a" * 64)
            runner._write_lock(out / "protocol.json", {"x": 1})
            with self.assertRaises(ValueError):
                runner._read_lock(out / "protocol.json", "0" * 64)
            with self.assertRaises(ValueError):
                runner._read_lock(out / "missing.json", "0" * 64)

    # Collect one device-specific contract. CPU visual CI forbids skips.
    if torch.cuda.is_available():
        def test_cuda_small_discrete_coordinates_and_repeat(self):
            env = fast.configure_fast("cuda", cpu_threads=1,
                                      batch_size=core.BATCH)
            self.assertEqual(env["device"], "cuda")
            self.assertTrue(env["deterministic"] and not env["tf32"]
                            and not env["amp"])
            model = deepcopy(self.model).to("cuda").eval().requires_grad_(False)
            probe = tuple(t.to("cuda") for t in self.probe)
            enc = core.encode_frames(model, self.images, "cuda", core.BATCH)
            first = core.evaluate_v732(
                model, probe, self.base, enc, batch_size=core.BATCH)
            second = core.evaluate_v732(
                model, probe, self.base, enc, batch_size=core.BATCH)
            runner._compare_eval_arrays(first, second, "cuda_repeat", True)
            err = runner._compare_eval_arrays(
                self.res, first, "cpu_cuda", False)
            self.assertLessEqual(err, 1e-6)
            self.assertTrue(first["checks"]["restore_equal_keep"])
            self.assertEqual(first["checks"]["restore_max_abs"], 0.0)
            for arm in core.ARMS:
                self.assertTrue(torch.equal(
                    self.res["arrays"]["arms"][arm]["valid"],
                    first["arrays"]["arms"][arm]["valid"]))
                self.assertTrue(torch.equal(
                    self.res["arrays"]["arms"][arm]["hits"],
                    first["arrays"]["arms"][arm]["hits"]))
    else:
        def test_cpu_rejects_cuda_request_without_fallback(self):
            with patch.dict("os.environ", {"CUBLAS_WORKSPACE_CONFIG": ":4096:8"}):
                with self.assertRaisesRegex(ValueError, "CUDA unavailable; no CPU fallback"):
                    fast.configure_fast("cuda", cpu_threads=1, batch_size=core.BATCH)

    def test_verify_v730_v723_synthetic_chain_and_lock(self):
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
                old_v723=old_v723, decision=decision,
                per_seed=_v730_condition_table())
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
            patches = (
                patch.object(core, "OLD_V730_PROTOCOL_SHA256", ppin),
                patch.object(core, "OLD_V730_SUMMARY_SHA256", spin),
                patch.object(core, "OLD_V730_MANIFEST_SHA256", mpin),
                patch.object(core, "OLD_V730_VERIFICATION_SHA256", vpin),
                patch.object(v731, "OLD_V730_PROTOCOL_SHA256", ppin),
                patch.object(v731, "OLD_V730_SUMMARY_SHA256", spin),
                patch.object(v731, "OLD_V730_MANIFEST_SHA256", mpin),
                patch.object(v731, "OLD_V730_VERIFICATION_SHA256", vpin),
            )
            for p in patches:
                p.start()
            try:
                ctx = runner.verify_v730_output(v730_root)
                self.assertEqual(ctx["summary_sha256"], spin)
                old = runner.verify_v723_a_files(v723, ctx)
                self.assertEqual(old["checkpoint_sha256"], checkpoint_sha)
                (v723 / "train" / runner.A_NAMES[0]).write_bytes(b"bad")
                with self.assertRaises(ValueError):
                    runner.verify_v723_a_files(v723, ctx)
                (v723 / "train" / runner.A_NAMES[0]).write_bytes(
                    f"weight-{runner.A_NAMES[0]}".encode())
                out = root / "out"
                self.assertTrue(core.verify_v730_r2_table(summary))
                bad_table = deepcopy(summary)
                bad_table["per_seed"]["1"]["arms"]["A"][
                    "conditions"]["clear"]["branch_metrics"]["000"][
                    "8"]["single"]["slow"]["hits"] -= 1
                with self.assertRaises(ValueError):
                    core.verify_v730_r2_table(bad_table)
                bad_out = root / "bad_table_out"
                with patch.object(core, "verify_v730_r2_table",
                                  side_effect=ValueError("bad table")):
                    with self.assertRaises(ValueError):
                        runner.lock(v730_root, v723, bad_out,
                                    device="cpu", public_test=True)
                self.assertFalse(bad_out.exists())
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
            finally:
                for p in reversed(patches):
                    p.stop()

    def test_verify_new_aggregate_and_tampered_decision(self):
        with TemporaryDirectory() as td:
            out = Path(td) / "out"
            cfg = runner.protocol()
            old_v723 = dict(
                version=core.OLD_V723_VERSION,
                summary_sha256="1" * 64, binding_sha256="2" * 64,
                plan_pin="3" * 64, frozen_sha256="4" * 64,
                calibration_sha256="5" * 64, analysis_sha256="6" * 64,
                checkpoint_sha256={n: "7" * 64 for n in runner.A_NAMES},
                probe_sha256={n: "8" * 64 for n in runner.A_NAMES},
            )
            cfg["old_v723"] = old_v723
            cfg["environment"] = {"device": "cpu"}
            out.mkdir()
            (out / "locks").mkdir()
            pin = runner._write_lock(out / "protocol.json", cfg)
            runner._write_pin(out / "protocol.sha256", pin)
            per = _make_per_seed()
            for seed in core.SEEDS:
                per[str(seed)] = _full_verify_entry(per[str(seed)])
            decision = core.decide(per)
            decision_r2 = core.decide_r2(per)
            summary = dict(
                version=core.VERSION, revision=core.REVISION,
                revision_r1=core.REVISION_R1,
                revision_r2=core.REVISION_R2,
                commit=cfg["commit"], base=core.BASE,
                protocol_pin=pin, old_v730=cfg["old_v730"],
                old_v731=cfg["old_v731"], old_v723=old_v723,
                rules=cfg["rules"], r2_rules=cfg["r2_rules"],
                r2_review_table=cfg["r2_review_table"],
                r2_review_table_sha256=cfg["r2_review_table_sha256"],
                r2_reachability=core.threshold_reachability(),
                switches=cfg["switches"],
                policy=cfg["policy"], buffer=cfg["buffer"],
                fixture=cfg["fixture"],
                environment=cfg["environment"],
                baselines=dict(
                    analytic=dict(valid=2048, hits=2048, total=2048),
                    pixel=dict(valid=2048, hits=2048, total=2048,
                               target_max_abs=0.0),
                    static=dict(valid=2048, hits=0, total=2048),
                    pixel_analytic_max_abs=0.0),
                model_count=5, seed_count=5, arm_count=5,
                voting_arm_count=2, rows=256, pairs=128,
                history=6, horizon=8,
                prefix_trajectories=1280, suffix_trajectories=6400,
                suffix_step_records=19200, total_logical_records=7680,
                old_bridge_blocks=40, old_bridge_masks=10,
                optimizer_updates=0, scoring_optimizer_updates=0,
                restore_not_voting=True, fixed_time_only=True,
                no_independent_generalization_claim=True,
                training_permission=False,
                old_bridge=dict(
                    rows=256, seeds=5, blocks=40, blocks_match=40,
                    masks=10, masks_match=10, all_match=True,
                    per_seed={str(seed): dict(
                        blocks=8, masks=2, restore_equal_keep=True,
                        restore_max_abs=0.0) for seed in core.SEEDS}),
                true_reference=dict(
                    source="V7.3.0 clear A branch 111 H8 slow summary",
                    summary_field=("per_seed.*.arms.A.conditions.clear."
                                   "branch_metrics['111']['8']['single']['slow']"),
                    uses_extra_observations=True,
                    not_comparison_threshold=True,
                    not_theoretical_upper_bound=True,
                    old_v730_summary_sha256=core.OLD_V730_SUMMARY_SHA256,
                    branch_111_slow_h8=dict(hits=330, valid=640),
                    per_seed={str(seed): dict(
                        branch_111_slow_h8=dict(hits=h, valid=128),
                        branch_000_slow_h8=dict(hits=n0, valid=128))
                        for seed, h, n0 in zip(
                            core.SEEDS, (60, 60, 70, 70, 70),
                            (120, 120, 120, 121, 121))}),
                per_seed=per, decision=decision,
                decision_r2=decision_r2,
                decisions={"r1": decision, "r2": decision_r2},
            )
            spin = runner._write_lock(out / "summary.json", summary)
            runner._write_pin(out / "summary.sha256", spin)
            manifest = dict(
                version=core.VERSION, revision=core.REVISION,
                r2_review_table_sha256=core.R2_KEEP_000_TABLE_SHA256,
                protocol_pin=pin,
                old_v730_protocol_sha256=core.OLD_V730_PROTOCOL_SHA256,
                old_v730_summary_sha256=core.OLD_V730_SUMMARY_SHA256,
                old_v730_manifest_sha256=core.OLD_V730_MANIFEST_SHA256,
                old_v730_verification_sha256=core.OLD_V730_VERIFICATION_SHA256,
                old_v731_summary_sha256=core.OLD_V731_SUMMARY_SHA256,
                old_v723_summary_sha256=old_v723["summary_sha256"],
                old_v723_binding_pin=old_v723["binding_sha256"],
                old_v723_analysis_sha256=old_v723["analysis_sha256"],
                files={"summary.json": spin, "protocol.json": pin},
            )
            mpin = runner._write_lock(out / "manifest.json", manifest)
            runner._write_pin(out / "manifest.sha256", mpin)
            for label, mutate in (
                    ("r1_legacy", lambda o: o["decision"].__setitem__(
                        "decision_label", "tampered")),
                    ("r2_top", lambda o: o["decision_r2"].__setitem__(
                        "decision_label", "tampered")),
                    ("r1_map", lambda o: o["decisions"]["r1"].__setitem__(
                        "decision_label", "tampered")),
                    ("r2_map", lambda o: o["decisions"]["r2"].__setitem__(
                        "decision_label", "tampered"))):
                bad = Path(td) / f"bad_{label}"
                shutil.copytree(out, bad)
                bad_sum = bad / "summary.json"
                bad_sum.chmod(0o600)
                obj = json.loads(bad_sum.read_text())
                mutate(obj)
                bad_sum.write_text(json.dumps(obj))
                bad_man = bad / "manifest.json"
                bad_man.chmod(0o600)
                mobj = json.loads(bad_man.read_text())
                mobj["files"]["summary.json"] = v1.digest(bad_sum)
                bad_man.write_text(json.dumps(mobj))
                with self.assertRaises(ValueError):
                    runner.verify(bad, pin, v1.digest(bad_man))
            with self.assertRaises(ValueError):
                runner.verify(out, pin, "0" * 64)
            result = runner.verify(out, pin, mpin)
            self.assertTrue(result["verified"])
            self.assertFalse(result["inference_repeated"])
            self.assertEqual(result["optimizer_updates"], 0)
            with self.assertRaises(ValueError):
                runner.verify(out, pin, mpin)


if __name__ == "__main__":
    unittest.main()
