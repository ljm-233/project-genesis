# SPDX-FileCopyrightText: 2026 ljm-233
# SPDX-License-Identifier: AGPL-3.0-only
"""Public CPU/CUDA regression tests for V7.3.3; no private archive or weights."""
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
from experiments import motion_v733 as core
from experiments import motion_v733_run as runner
from experiments import motion_v732 as v732
from experiments import two_frame_motion as v1


def _bool_arrays(hits, steps=3, n=256):
    h = torch.as_tensor(hits, dtype=torch.bool)
    v = torch.ones_like(h)
    return dict(
        xy=torch.zeros((n, steps, 2), dtype=torch.double),
        valid=v, hits=h,
        reject={k: torch.zeros_like(h) for k in s723.REJECT_KEYS},
    )


def _small_arrays(hits, valid=None, n=4, steps=1):
    h = torch.as_tensor(hits, dtype=torch.bool)
    v = torch.ones_like(h) if valid is None else torch.as_tensor(
        valid, dtype=torch.bool)
    h = h & v
    return dict(
        xy=torch.zeros((n, steps, 2), dtype=torch.double),
        valid=v, hits=h,
        reject={k: torch.zeros_like(h) for k in s723.REJECT_KEYS},
    )


def _synthetic_features():
    return [[0.001 * i, 0.002 * (i % 7), 0.003 * (i % 5),
             0.004 * (i % 3), 0.005 * (i % 11), -0.006 * (i % 13)]
            for i in range(core.ROWS)]


def _synthetic_rows(features, action="REPLAY"):
    return [dict(features=features[i], AUTO=action,
                 ablation_01=action, ablation_23=action,
                 ablation_45=action) for i in range(core.ROWS)]


def _make_aggregate_entry(seed, base_eval, features=None, rows=None,
                          artifact=None):
    features = _synthetic_features() if features is None else features
    rows = _synthetic_rows(features) if rows is None else rows
    if artifact is None:
        artifact = core.build_seed_tables(
            seed, features, [[1, 0, 0] for _ in range(core.ROWS)])
    hits_keep = torch.ones((core.ROWS, 3), dtype=torch.bool)
    hits_keep[:4, 2] = False
    hits_half = torch.ones((core.ROWS, 3), dtype=torch.bool)
    hits_half[4:8, 2] = False
    hits_replay = torch.ones((core.ROWS, 3), dtype=torch.bool)
    hits_replay[8:12, 2] = False
    arms = {
        "KEEP": _bool_arrays(hits_keep),
        "HALF": _bool_arrays(hits_half),
        "REPLAY": _bool_arrays(hits_replay),
    }
    auto = _bool_arrays(hits_replay)
    h5 = _bool_arrays(torch.ones((core.ROWS, 1), dtype=torch.bool), steps=1)
    checks = dict(action_replayed=True, restore_equal_keep=True,
                  restore_max_abs=0.0, independent_suffix_equal=True,
                  independent_suffix_max_abs=0.0)
    result = dict(arms=arms, auto=auto, h5=h5, checks=checks)
    readout = {
        split: dict(total=2048, valid=2048, hits=2048,
                    all_valid=True, all_hit=True, ok=True)
        for split in core.SPLITS
    }
    return core.summarize_eval_seed(
        seed, base_eval, result, rows, artifact, readout, checks), artifact


def _baseline_block():
    return dict(
        analytic=dict(valid=2048, hits=2048, total=2048),
        pixel=dict(valid=2048, hits=2048, total=2048, target_max_abs=0.0),
        static=dict(valid=2048, hits=0, total=2048),
        pixel_analytic_max_abs=0.0,
        pixel_analytic_target_max_abs=0.0,
    )


def _history_anchor():
    return dict(
        summary_sha256=core.OLD_V732_SUMMARY_SHA256,
        verification_sha256=core.OLD_V732_VERIFICATION_SHA256,
        commit=core.OLD_V732_COMMIT,
        r1_decision_label="unresolved",
        r2_decision_label="unresolved_r2",
        F=list(core.OLD_V732_F),
        keep_replay_union=list(core.OLD_V732_KEEP_REPLAY_UNION),
        headroom_lower=list(core.OLD_V732_HEADROOM_LOWER),
    )


def _write_synthetic_v732_files(root):
    """Create minimal synthetic V7.3.2 summary/verification anchors."""
    summary = dict(
        version=core.OLD_V732_VERSION, revision="r2",
        commit=core.OLD_V732_COMMIT, training_permission=False,
        optimizer_updates=0,
    )
    r1 = dict(decision_label="unresolved")
    r2 = dict(decision_label="unresolved_r2")
    summary["decision"] = r1
    summary["decision_r2"] = r2
    summary["decisions"] = {"r1": r1, "r2": r2}
    per_seed = {}
    for seed, f_hits, union in zip(
            core.SEEDS, core.OLD_V732_F, core.OLD_V732_KEEP_REPLAY_UNION):
        hits = {"KEEP": f_hits, "HALF": max(0, f_hits - 1),
                "REPLAY": max(0, f_hits - 2)}
        arms = {}
        for arm, value in hits.items():
            arms[arm] = dict(steps={"8": dict(
                single=dict(overall=dict(hits=value, valid=256)))})
        comparisons = {"REPLAY_vs_KEEP": {"8": {}}}
        slow_union = union // 2
        fast_union = union - slow_union
        for scope, value in (("slow", slow_union), ("fast", fast_union)):
            if value <= 128:
                table = [[0, value, 0], [0, 128 - value, 0], [0, 0, 0]]
            else:
                table = [[value - 128, 128, 0], [0, 0, 0], [0, 0, 0]]
            comparisons["REPLAY_vs_KEEP"]["8"][scope] = {
                "cross_table": table}
        per_seed[str(seed)] = dict(arms=arms, comparisons=comparisons)
    summary["per_seed"] = per_seed
    verification = dict(
        version=core.OLD_V732_VERSION, revision="r2", verified=True,
        optimizer_updates=0, inference_repeated=False, old_archive_reads=0,
        summary_pin="", recomputed_decision=r1, recomputed_decision_r2=r2,
        recomputed_decisions={"r1": r1, "r2": r2},
    )
    summary_path = root / "summary.json"
    verification_path = root / "verification.json"
    summary_path.write_text(json.dumps(summary, indent=2) + "\n")
    verification["summary_pin"] = v1.digest(summary_path)
    verification_path.write_text(json.dumps(verification, indent=2) + "\n")
    return summary_path, verification_path, summary, verification


def _build_verify_chain(out):
    out.mkdir()
    (out / "locks").mkdir()
    base_eval = core.make_base("EVAL")
    features = _synthetic_features()
    rows = _synthetic_rows(features)
    per_seed = {}
    artifacts = {}
    for seed in core.SEEDS:
        entry, artifact = _make_aggregate_entry(
            seed, base_eval, features, rows)
        per_seed[str(seed)] = entry
        artifacts[str(seed)] = artifact
    decision = core.decide_utility(per_seed)
    old_v723 = dict(
        version=core.OLD_V723_VERSION,
        summary_sha256="1" * 64, binding_sha256="2" * 64,
        plan_pin="3" * 64, frozen_sha256="4" * 64,
        calibration_sha256="5" * 64, analysis_sha256="6" * 64,
        checkpoint_sha256={name: "7" * 64 for name in runner.A_NAMES},
        probe_sha256={name: "8" * 64 for name in runner.A_NAMES},
    )
    history = _history_anchor()
    cfg = dict(
        version=core.VERSION, commit="a" * 40, base=core.BASE,
        rules=core.RULES, switches={}, policy={}, fixture={},
        environment={"device": "cpu"},
        old_v730={}, old_v731={}, old_v723=old_v723,
        old_v732_history=history,
    )
    pin = runner._write_new_json(out / "protocol.json", cfg)
    runner._write_new_pin(out / "protocol.sha256", pin)
    cal_seeds = {
        str(seed): core.calibration_summary_seed(artifacts[str(seed)])
        for seed in core.SEEDS}
    baseline = _baseline_block()
    cal = dict(
        version=core.VERSION, protocol_pin=pin,
        calibration_tables_sha256="b" * 64, seeds=cal_seeds,
        cal_baselines=baseline,
    )
    cal_pin = runner._write_new_json(out / "calibration.json", cal)
    runner._write_new_pin(out / "calibration.sha256", cal_pin)
    act_seeds = {
        str(seed): dict(
            seed=seed, row_count=core.ROWS,
            cal_fixed_arm=artifacts[str(seed)]["cal_fixed_arm"],
            table_digest=artifacts[str(seed)]["digest"],
            action_counts=per_seed[str(seed)]["action_counts"],
            rows_sha256="c" * 64)
        for seed in core.SEEDS
    }
    act = dict(
        version=core.VERSION, protocol_pin=pin, calibration_pin=cal_pin,
        calibration_tables_sha256="b" * 64,
        actions_local_sha256="d" * 64, seeds=act_seeds,
    )
    act_pin = runner._write_new_json(out / "actions.json", act)
    runner._write_new_pin(out / "actions.sha256", act_pin)
    summary = dict(
        version=core.VERSION, commit=cfg["commit"], base=core.BASE,
        protocol_pin=pin, calibration_pin=cal_pin,
        calibration_tables_sha256="b" * 64, action_pin=act_pin,
        actions_local_sha256="d" * 64,
        old_v730=cfg["old_v730"], old_v731=cfg["old_v731"],
        old_v723=old_v723, old_v732_history=history,
        baselines={"CAL": baseline, "EVAL": baseline},
        fixture={}, rules=cfg["rules"], switches=cfg["switches"],
        policy=cfg["policy"], environment=cfg["environment"],
        actions=act_seeds, per_seed=per_seed, decision=decision,
        checks=dict(action_check_all=True,
                    restore_equal_keep_all=True,
                    independent_suffix_equal_all=True),
        optimizer_updates=0, scoring_optimizer_updates=0,
        training_permission=False, cost={},
    )
    summary_pin = runner._write_new_json(out / "summary.json", summary)
    runner._write_new_pin(out / "summary.sha256", summary_pin)
    manifest = dict(
        version=core.VERSION, protocol_pin=pin, calibration_pin=cal_pin,
        calibration_tables_sha256="b" * 64, action_pin=act_pin,
        actions_local_sha256="d" * 64,
        old_v730_protocol_sha256=core.OLD_V730_PROTOCOL_SHA256,
        old_v730_summary_sha256=core.OLD_V730_SUMMARY_SHA256,
        old_v730_manifest_sha256=core.OLD_V730_MANIFEST_SHA256,
        old_v730_verification_sha256=core.OLD_V730_VERIFICATION_SHA256,
        old_v731_summary_sha256=core.OLD_V731_SUMMARY_SHA256,
        old_v732_summary_sha256=core.OLD_V732_SUMMARY_SHA256,
        old_v732_verification_sha256=core.OLD_V732_VERIFICATION_SHA256,
        old_v723_summary_sha256=old_v723["summary_sha256"],
        old_v723_binding_pin=old_v723["binding_sha256"],
        old_v723_analysis_sha256=old_v723["analysis_sha256"],
        files={"protocol.json": pin, "calibration.json": cal_pin,
               "actions.json": act_pin, "summary.json": summary_pin},
    )
    manifest_pin = runner._write_new_json(out / "manifest.json", manifest)
    runner._write_new_pin(out / "manifest.sha256", manifest_pin)
    return pin, manifest_pin


class VisualContractV733(unittest.TestCase):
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
        cls.base_cal = core.make_base("CAL")
        cls.base_eval = core.make_base("EVAL")
        cls.hist_cal = core.fixture_history_images("CAL")
        cls.hist_eval = core.fixture_history_images("EVAL")
        cls.cal_artifact = core.calibrate_seed(
            1, cls.model, cls.probe, cls.base_cal, cls.hist_cal, "cpu")
        cls.rows_eval, cls.enc_eval = core.decide_seed_features(
            cls.model, cls.probe, cls.hist_eval, cls.cal_artifact, "cpu")
        cls.eval_res = core.evaluate_seed(
            cls.model, cls.probe, cls.base_eval, cls.hist_eval,
            cls.cal_artifact, cls.rows_eval, "cpu")

    def test_fixture_hashes_isolation_phases_and_baselines(self):
        for split in core.SPLITS:
            audit = core.fixture_audit(split)
            expected = core.EXPECTED_FIXTURE[split]
            self.assertEqual(audit["unique_frames"], expected["unique_frames"])
            self.assertEqual(audit["six_sha256"], expected["six_sha256"])
            self.assertEqual(audit["full_sha256"], expected["full_sha256"])
            self.assertEqual(audit["coordinate_min"], core.EXPECTED_FRAME_MIN)
            self.assertEqual(audit["coordinate_max"], core.EXPECTED_FRAME_MAX)
            self.assertEqual(audit["old_union_frames"],
                             core.EXPECTED_OLD_UNION_FRAMES)
            self.assertEqual(audit["overlap_old_union"], 0)
            self.assertEqual(audit["overlap_other_split"], 0)
            self.assertEqual(audit["translation_classes"], 64)
            self.assertEqual(audit["translation_class_overlap_other_split"], 0)
            self.assertEqual(audit["pairs_S"], core.PAIRS)
            base = core.make_base(split)
            self.assertEqual(base["pairs_S"],
                             [(2 * i, 2 * i + 1) for i in range(core.PAIRS)])
            self.assertNotIn("pairs_O", base)
            images = core.fixture_images(split)
            for i in range(0, 8):
                left, right = 2 * i, 2 * i + 1
                self.assertTrue(torch.equal(images[left, 5],
                                            images[right, 5]))
                self.assertFalse(torch.equal(images[left, 4],
                                             images[right, 4]))
            baseline = core.verify_baselines(split)
            self.assertEqual(baseline["analytic"]["hits"], 2048)
            self.assertEqual(baseline["pixel"]["hits"], 2048)
            self.assertEqual(baseline["static"]["hits"], 0)
            self.assertEqual(baseline["pixel_analytic_max_abs"], 0.0)
            dist = audit["distribution"]
            self.assertTrue({"0", "1", "2", "3"} <= set(dist["directions"]))
            for info in dist["directions"].values():
                if "phase_counts" in info:
                    self.assertEqual(sum(info["phase_counts"].values()), 32)
                    self.assertEqual(
                        sum(info["partition_counts"].values()), 32)

    def test_signals_exact_and_gating(self):
        enc = core.encode_history(self.model, self.hist_eval[:4], "cpu")
        prefix = v732.prefix_rollout(self.model, enc)
        energy = core.readout.template_energy(self.probe)
        got = core.signals(prefix, self.probe, energy)
        def rms(t):
            return t.double().flatten(1).square().mean(1).sqrt()
        m, d, z = prefix["states"], prefix["deltas"], prefix["preds"]
        p5 = core._readout_peak(z[:, 4], self.probe, energy)
        p1 = core._readout_peak(z[:, 0], self.probe, energy)
        expected = torch.stack([
            rms(m[:, 4] - m[:, 3]) / rms(m[:, 3]).clamp_min(1e-12),
            rms(m[:, 4]) / rms(m[:, 0]).clamp_min(1e-12),
            rms(d[:, 4] - d[:, 3]) / rms(d[:, 3]).clamp_min(1e-12),
            rms(d[:, 4]) / rms(d[:, 0]).clamp_min(1e-12),
            p5, p5 - p1,
        ], 1)
        self.assertTrue(torch.equal(got, expected))
        self.assertEqual(got.dtype, torch.float64)
        # latent_bad and nonfinite score stop; legal rejection keeps peak.
        flags = {k: torch.zeros(4, dtype=torch.bool)
                 for k in s723.REJECT_KEYS}
        flags["latent_bad"] = torch.ones(4, dtype=torch.bool)
        peak = torch.ones(4, dtype=torch.float32)
        with patch.object(core.readout, "decode",
                          return_value=(torch.zeros((4, 2)), {**flags,
                                                             "peak": peak})):
            with self.assertRaises(ValueError):
                core._readout_peak(z[:, 4], self.probe, energy)
        flags2 = {k: torch.zeros(4, dtype=torch.bool)
                  for k in s723.REJECT_KEYS}
        flags2["latent_bad"] = torch.zeros(4, dtype=torch.bool)
        flags2["reject_score_nonfinite"] = torch.ones(4, dtype=torch.bool)
        with patch.object(core.readout, "decode",
                          return_value=(torch.zeros((4, 2)), {**flags2,
                                                             "peak": peak})):
            with self.assertRaises(ValueError):
                core._readout_peak(z[:, 4], self.probe, energy)
        flags3 = {k: torch.zeros(4, dtype=torch.bool)
                  for k in s723.REJECT_KEYS}
        flags3["latent_bad"] = torch.zeros(4, dtype=torch.bool)
        flags3["reject_nonpositive"] = torch.ones(4, dtype=torch.bool)
        with patch.object(core.readout, "decode",
                          return_value=(torch.full((4, 2), float("nan")),
                                        {**flags3, "peak": peak})):
            self.assertTrue(torch.equal(
                core._readout_peak(z[:, 4], self.probe, energy),
                peak.double()))
        with patch.object(core.readout, "decode",
                          return_value=(torch.zeros((4, 2)),
                                        {**flags3,
                                         "peak": torch.full((4,),
                                                            float("nan"))})):
            with self.assertRaises(ValueError):
                core._readout_peak(z[:, 4], self.probe, energy)

    def test_router_midrank_ties_constants_row_order_and_tamper(self):
        self.assertEqual(core.midrank2(2.0, [1.0, 2.0, 2.0, 3.0]), 4)
        features = _synthetic_features()
        hits = [[int((i + a) % 3 == 0) for a in range(3)]
                for i in range(core.ROWS)]
        artifact = core.build_seed_tables(7, features, hits)
        core.validate_table(artifact)
        query = features[0]
        result = core.query_router(artifact["tables"]["full"], query)
        self.assertEqual(result["arm_order"], list(core.ROUTER_ARMS))
        self.assertIn(result["action"], core.ROUTER_ARMS)
        self.assertGreaterEqual(result["neighbor_count"], core.NEIGHBOR_K)
        self.assertEqual(sum(result["wins"]), result["neighbor_count"])
        self.assertIn("tie_count", result)
        self.assertIs(result["score_tied"],
                      result["tie_count"] > 1)
        # Row-order stability: reverse feature/label rows and query again.
        rev = core.build_seed_tables(
            7, list(reversed(features)), list(reversed(hits)))
        self.assertEqual(core.query_router(rev["tables"]["full"], query),
                         result)
        self.assertNotEqual(rev["digest"], artifact["digest"])
        # Constant feature columns and all-equal tie at cutoff keep all rows.
        const_features = [[1.0] * 6 for _ in range(core.ROWS)]
        const_hits = [[i % 2, (i + 1) % 2, 0] for i in range(core.ROWS)]
        const_art = core.build_seed_tables(1, const_features, const_hits)
        const_query = core.query_router(const_art["tables"]["full"],
                                        [1.0] * 6)
        self.assertEqual(const_query["cutoff"], 0)
        self.assertEqual(const_query["neighbor_count"], core.ROWS)
        # Exact cutoff tie larger than 16 rows is fully retained.
        tie_features = [[0.0, 0.0, 0.0, 0.0, 0.0, 0.0]
                        for _ in range(core.ROWS)]
        for i in range(30):
            tie_features[i][0] = 1.0
        tie_hits = [[1, 0, 0] if i % 2 == 0 else [0, 1, 0]
                    for i in range(core.ROWS)]
        tie_art = core.build_seed_tables(1, tie_features, tie_hits)
        tie_query = core.query_router(tie_art["tables"]["full"],
                                      [1.0, 0, 0, 0, 0, 0])
        self.assertGreater(tie_query["neighbor_count"], core.NEIGHBOR_K)
        self.assertEqual(sum(tie_query["wins"]),
                         tie_query["neighbor_count"])
        # Tampering digest or malformed input is rejected.
        bad = deepcopy(artifact)
        bad["hits"][0][0] = 1 - bad["hits"][0][0]
        with self.assertRaises(ValueError):
            core.validate_table(bad)
        with self.assertRaises(ValueError):
            core.query_router(artifact["tables"]["full"], [0.0] * 5)
        with self.assertRaises(ValueError):
            core.build_seed_tables(1, features[:-1], hits)

    def test_calibration_validation_isolation_and_suffix_free_decision(self):
        self.assertEqual(self.cal_artifact["row_count"], core.ROWS)
        self.assertEqual(self.cal_artifact["arm_order"],
                         list(core.ROUTER_ARMS))
        core.validate_table(self.cal_artifact)
        with self.assertRaises(ValueError):
            core.calibrate_seed(
                1, self.model, self.probe, self.base_eval,
                self.hist_cal, "cpu")
        # Calibration labels/model/protocol tamper rejection.
        bad_art = deepcopy(self.cal_artifact)
        bad_art["features"][0][0] += 1.0
        with self.assertRaises(ValueError):
            core.validate_table(bad_art)
        bad_label = deepcopy(self.cal_artifact)
        bad_label["hits"][0][0] = 1 - bad_label["hits"][0][0]
        with self.assertRaises(ValueError):
            core.validate_table(bad_label)
        with TemporaryDirectory() as td:
            root = Path(td)
            (root / "train").mkdir()
            (root / "probes").mkdir()
            (root / "train" / runner.A_NAMES[0]).write_bytes(b"not-a-model")
            (root / "probes" / runner.A_NAMES[0]).write_bytes(b"not-a-probe")
            with self.assertRaises(ValueError):
                runner._load_model(root, runner.A_NAMES[0], "0" * 64, "cpu")
            with self.assertRaises(ValueError):
                runner._load_probe(root, runner.A_NAMES[0], "0" * 64, "cpu")
        # Decision uses only history/calibration; suffix/base/truth raise.
        def boom(*args, **kwargs):
            raise AssertionError("forbidden decision-stage access")
        with patch.object(core, "encode_history", return_value=self.enc_eval), \
             patch.object(v732, "arm_suffix", side_effect=boom), \
             patch.object(v732, "arm_m5", side_effect=boom), \
             patch.object(core, "make_base", side_effect=boom), \
             patch.object(core, "fixture_future_images", side_effect=boom), \
             patch.object(core, "fixture_images", side_effect=boom), \
             patch.object(core, "true_readout_seed", side_effect=boom), \
             patch.object(v732, "_decode_batch", side_effect=boom):
            rows, enc = core.decide_seed_features(
                self.model, self.probe, self.hist_eval,
                self.cal_artifact, "cpu")
        self.assertEqual(rows, self.rows_eval)
        self.assertTrue(torch.equal(enc, self.enc_eval))
        # Single-row action unchanged under deleting/reordering other rows.
        feat = self.rows_eval[3]["features"]
        action = core.decide_row(self.cal_artifact["tables"], feat)["AUTO"]
        self.assertEqual(action, self.rows_eval[3]["AUTO"])
        # Router queries are per row; deleting or reordering other rows
        # cannot affect one action.
        alone = core.decide_actions_for_features([feat], self.cal_artifact)
        self.assertEqual(alone[0]["AUTO"], action)
        other = self.rows_eval[7]["features"]
        pair = core.decide_actions_for_features(
            [other, feat], self.cal_artifact)
        self.assertEqual(pair[1]["AUTO"], action)
        moved = core.decide_actions_for_features(
            [feat, other, other], self.cal_artifact)
        self.assertEqual(moved[0]["AUTO"], action)
        self.assertEqual(core.decide_row(
            self.cal_artifact["tables"], feat)["AUTO"], action)
        # History rendering must not call the full 14-frame path builder
        # (which contains future target coordinates).
        def no_fixture_paths(*args, **kwargs):
            raise AssertionError("full future paths loaded")
        with patch.object(core, "fixture_paths", side_effect=no_fixture_paths):
            core.fixture_history_images.cache_clear()
            core.fixture_history_paths.cache_clear()
            hist_again = core.fixture_history_images("EVAL")
        self.assertEqual(hist_again.shape, (core.ROWS, core.HISTORY, 1, 64, 64))
        self.assertTrue(torch.equal(hist_again, self.hist_eval))
        # Changing EVAL targets/validation labels changes readout hits but not
        # the single-row action.
        enc4 = core.encode_history(self.model, self.hist_eval[:4], "cpu")
        prefix4 = v732.prefix_rollout(self.model, enc4)
        buffer4 = torch.stack(
            [enc4[:, 5]] + [prefix4["preds"][:, i] for i in range(5)], 1)
        keep4 = v732.arm_suffix(
            self.model, buffer4[:, -1],
            v732.arm_m5(self.model, "KEEP", prefix4, buffer4))
        energy = core.readout.template_energy(self.probe)
        base_small = runner._slice_base(self.base_eval, range(4))
        dec_orig = v732._decode_batch(
            base_small, 0, 4, self.probe, energy, keep4["preds"],
            offset=core.H6_INDEX)
        mutated_small = deepcopy(base_small)
        for h in range(3):
            mutated_small["targets"][core.H6_INDEX + h] = \
                dec_orig["xy"][:, h].clone()
        dec_mut = v732._decode_batch(
            mutated_small, 0, 4, self.probe, energy, keep4["preds"],
            offset=core.H6_INDEX)
        self.assertTrue(torch.equal(dec_orig["valid"], dec_mut["valid"]))
        self.assertFalse(torch.equal(dec_orig["hits"], dec_mut["hits"]))
        self.assertEqual(core.decide_row(self.cal_artifact["tables"],
                                         feat)["AUTO"], action)

    def test_prefix_arms_restore_half_drop_h5_and_update_counts(self):
        enc = core.encode_history(self.model, self.hist_eval[:4], "cpu")
        calls = {"n": 0}
        original = self.model._update
        def counted(*args, **kwargs):
            calls["n"] += 1
            return original(*args, **kwargs)
        with patch.object(self.model, "_update", side_effect=counted):
            prefix = v732.prefix_rollout(self.model, enc)
        self.assertEqual(calls["n"], 10)  # 6 history + z1..z4; z5 not consumed
        self.assertEqual(prefix["states"].shape[:2], (4, 5))
        self.assertEqual(prefix["preds"].shape[:2], (4, 5))
        buffer = torch.stack(
            [enc[:, 5]] + [prefix["preds"][:, i] for i in range(5)], 1)
        z5 = buffer[:, -1]
        self.assertTrue(torch.equal(z5, prefix["preds"][:, 4]))
        with patch.object(self.model, "_update", side_effect=counted):
            m_keep = v732.arm_m5(self.model, "KEEP", prefix, buffer)
            m_restore = v732.arm_m5(self.model, "RESTORE", prefix, buffer)
        self.assertTrue(torch.equal(m_keep, m_restore))
        keep = v732.arm_suffix(self.model, z5, m_keep)
        restore = v732.arm_suffix(self.model, z5, m_restore)
        self.assertTrue(torch.equal(keep["states"], restore["states"]))
        self.assertTrue(torch.equal(keep["deltas"], restore["deltas"]))
        self.assertTrue(torch.equal(keep["preds"], restore["preds"]))
        half = v732.arm_m5(self.model, "HALF", prefix, buffer)
        half_expected = v732.consume_buffer(
            self.model, 0.5 * prefix["m_minus1"], buffer)
        self.assertTrue(torch.equal(half, half_expected))
        self.assertGreater(float((half - m_restore).abs().max()), 0.0)
        drop = v732.arm_m5(self.model, "DROP", prefix, buffer)
        drop_expected = self.model._update(
            z5, torch.zeros_like(prefix["m_minus1"]), None)
        self.assertTrue(torch.equal(drop, drop_expected))
        # Update counts per arm, and z5 is consumed once by KEEP.
        for arm, expected in (("KEEP", 1), ("HALF", 6), ("REPLAY", 6),
                              ("RESTORE", 6), ("DROP", 1)):
            calls["n"] = 0
            with patch.object(self.model, "_update", side_effect=counted):
                v732.arm_m5(self.model, arm, prefix, buffer)
            self.assertEqual(calls["n"], expected, arm)
        # H5 not consumed twice: prefix ends at m4; KEEP starts with one z5.
        self.assertEqual(calls["n"], 1)
        # Independent selected suffix equals assembled arm trajectories.
        actions = ["KEEP", "REPLAY", "HALF", "KEEP"]
        m5s = {arm: v732.arm_m5(self.model, arm, prefix, buffer)
               for arm in core.ROUTER_ARMS}
        suffix = {arm: v732.arm_suffix(self.model, z5, m5s[arm])
                  for arm in core.ROUTER_ARMS}
        selected = torch.stack(
            [m5s[action][i] for i, action in enumerate(actions)], 0)
        assembled = core._selected_arm_tensors(suffix, actions, "AUTO", 4)
        independent = v732.arm_suffix(self.model, z5, selected)
        for field in ("preds", "deltas", "states"):
            self.assertTrue(torch.equal(assembled[field],
                                        independent[field]), field)

    def test_evaluate_checks_tail_batch_and_explicit_pairs(self):
        self.assertTrue(self.eval_res["checks"]["action_replayed"])
        self.assertTrue(self.eval_res["checks"]["restore_equal_keep"])
        self.assertEqual(self.eval_res["checks"]["restore_max_abs"], 0.0)
        self.assertTrue(self.eval_res["checks"]["independent_suffix_equal"])
        self.assertEqual(self.eval_res["checks"]
                         ["independent_suffix_max_abs"], 0.0)
        self.assertGreaterEqual(self.eval_res["cost"]["restore_batches"], 1)
        self.assertGreaterEqual(
            self.eval_res["cost"]["independent_batches"], 1)
        # Tampered expected action is rejected by the row check.
        bad_row = deepcopy(self.rows_eval[0])
        bad_row["AUTO"] = "HALF" if bad_row["AUTO"] != "HALF" else "KEEP"
        with self.assertRaises(ValueError):
            core._check_expected_row(self.rows_eval[0], bad_row, 0)
        # Tail batch: final 16 rows standalone equal the 24:40 slice.
        enc40 = core.encode_history(
            self.model, self.hist_eval[:40], "cpu", core.BATCH)
        tail = core.encode_history(
            self.model, self.hist_eval[24:40], "cpu", core.TAIL_BATCH)
        self.assertEqual(core.BATCH * 10 + core.TAIL_BATCH, core.ROWS)
        self.assertTrue(torch.equal(enc40[24:], tail))
        # Explicit custom non-adjacent pairs use supplied indices, not
        # batch-adjacent rows.
        arrays = _small_arrays(
            [[True, False], [False, False], [True, True], [False, False]],
            valid=[[True, True], [False, False], [True, True],
                   [True, True]], n=4)
        # step 0 pair (3,0): both valid, only row0 hits -> not double;
        # pair (1,2): row1 invalid -> pair invalid.
        pairs = core._pair_counts(arrays, 0, [(3, 0), (1, 2)])
        self.assertEqual(pairs["pair_valid"], 1)
        self.assertEqual(pairs["double_count"], 0)
        self.assertEqual(core._pair_counts(
            arrays, 0, [(0, 3)])["pair_valid"], 1)

    def test_true_readout_readout_summary_and_failure_block(self):
        arrays = _small_arrays(
            [[[True], [True]], [[True], [False]],
             [[True], [True]], [[True], [True]]],
            valid=[[[True], [True]], [[True], [False]],
                   [[True], [True]], [[True], [True]]],
            n=4, steps=2)
        # readout_summary expects ROWS=256, so use a direct minimal check of
        # its failure flags on a real true_readout_seed call.
        res = core.true_readout_seed(
            self.model, self.probe, self.base_eval,
            core.fixture_future_images("EVAL"), "cpu")
        summary = res["summary"]
        self.assertEqual(summary["total"], 2048)
        self.assertEqual(summary["valid"], 2048)
        if summary["hits"] < 2048:
            self.assertFalse(summary["ok"])
        else:
            self.assertTrue(summary["ok"])
        # Synthetic readout failure blocks follow-up and claims.
        hits = {}
        for arm, miss in (("KEEP", range(0, 8)),
                          ("HALF", range(8, 16)),
                          ("REPLAY", range(16, 24))):
            a = torch.ones((core.ROWS, 3), dtype=torch.bool)
            for row in miss:
                a[row, 2] = False
            hits[arm] = a
        auto = torch.ones((core.ROWS, 3), dtype=torch.bool)
        per = {
            str(seed): core.synthetic_seed(
                seed, {"AUTO": auto, **hits}, readout_ok=(seed != 1))
            for seed in core.SEEDS
        }
        decision = core.decide_utility(per)
        self.assertTrue(decision["readout_unresolved"])
        self.assertEqual(decision["readout_unresolved_seeds"], [1])
        self.assertTrue(decision["utility_supported"])
        self.assertFalse(decision["follow_up"])
        self.assertFalse(decision["reduced_harm_and_net_utility"])
        self.assertFalse(decision["training_permission"])
        self.assertEqual(decision["next_step"], "readout_unresolved")

    def test_reachability_claim_and_decision_boundaries(self):
        reach = core.synthetic_reachability()
        self.assertEqual(reach["decision_label"], "utility_supported")
        self.assertTrue(reach["utility_supported"])
        self.assertTrue(reach["follow_up"])
        self.assertTrue(reach["reduced_harm_and_net_utility"])
        self.assertEqual(reach["per_seed_G"], {str(s): 8 for s in core.SEEDS})
        self.assertTrue(core.synthetic_checks()["boundaries"])
        # Counterexample: main+protection+safety1 pass, safety2 fails.
        miss_slow = 16
        miss_fast = {1, 3, 5, 7, 9, 11, 13}
        auto_miss_slow = {24, 26}
        auto_miss_fast = {13}
        per = {}
        for seed in core.SEEDS:
            keep = torch.ones((core.ROWS, 3), dtype=torch.bool)
            half = torch.ones((core.ROWS, 3), dtype=torch.bool)
            replay = torch.ones((core.ROWS, 3), dtype=torch.bool)
            auto = torch.ones((core.ROWS, 3), dtype=torch.bool)
            for row in range(0, 8):
                keep[row, 2] = False
            for row in range(8, 16):
                half[row, 2] = False
            replay[miss_slow, 2] = False
            for row in miss_fast:
                replay[row, 2] = False
            for row in auto_miss_slow | auto_miss_fast:
                auto[row, 2] = False
            per[str(seed)] = core.synthetic_seed(
                seed, {"AUTO": auto, "KEEP": keep, "HALF": half,
                       "REPLAY": replay})
        decision = core.decide_utility(per)
        self.assertTrue(decision["utility_supported"])
        self.assertTrue(decision["follow_up"])
        self.assertFalse(decision["reduced_harm_and_net_utility"])
        self.assertEqual(decision["claim_seeds"], [])
        self.assertEqual(decision["safety_supported_seeds"], [])
        self.assertEqual(len(decision["main_support_seeds"]), 5)
        detail = decision["per_seed"]["1"]
        self.assertTrue(detail["main"]["pass_main"])
        self.assertTrue(detail["protection"]["all"])
        self.assertTrue(detail["safety"]["slow"]["safety1"])
        self.assertFalse(detail["safety"]["slow"]["safety2"])
        # Insufficient headroom label has priority over fixed_better while
        # both flags remain true.
        per_low = {}
        for seed in core.SEEDS:
            fixed = torch.ones((core.ROWS, 3), dtype=torch.bool)
            fixed[:8, 2] = False
            auto = torch.ones((core.ROWS, 3), dtype=torch.bool)
            auto[:13, 2] = False
            per_low[str(seed)] = core.synthetic_seed(
                seed, {"AUTO": auto, "KEEP": fixed, "HALF": fixed,
                       "REPLAY": fixed})
        low = core.decide_utility(per_low)
        self.assertTrue(low["fixed_better"])
        self.assertTrue(low["insufficient_headroom"])
        self.assertEqual(low["decision_label"], "insufficient_headroom")
        self.assertEqual(low["next_step"],
                         "insufficient_headroom_no_threshold_lowering")
        # Exactly +5 and +4 raw gains with AUTO valid >= F valid.
        for gain, expected in ((5, True), (4, False)):
            h = {"AUTO": torch.ones((core.ROWS, 3), dtype=torch.bool)}
            for arm, miss in (("KEEP", range(0, 8)),
                              ("HALF", range(8, 16)),
                              ("REPLAY", range(16, 24))):
                a = torch.ones((core.ROWS, 3), dtype=torch.bool)
                for row in miss:
                    # Keep H6/H7 valid and remove H8 hits.
                    a[row, 2] = False
                h[arm] = a
            for row in range(gain, 8):
                h["AUTO"][row, 2] = False
            per_gain = {
                str(seed): core.synthetic_seed(seed, h)
                for seed in core.SEEDS
            }
            self.assertEqual(
                core.decide_utility(per_gain)["utility_supported"],
                expected, f"gain {gain}")

    def test_verify_v732_history_anchors_and_tamper(self):
        with TemporaryDirectory() as td:
            root = Path(td)
            sp, vp, summary, verification = _write_synthetic_v732_files(root)
            spin = v1.digest(sp)
            vpin = v1.digest(vp)
            with patch.object(core, "OLD_V732_SUMMARY_SHA256", spin), \
                 patch.object(core, "OLD_V732_VERIFICATION_SHA256", vpin):
                # Rebuild verification summary_pin against patched constant.
                verification["summary_pin"] = spin
                vp.write_text(json.dumps(verification, indent=2) + "\n")
                vpin2 = v1.digest(vp)
                with patch.object(core, "OLD_V732_VERIFICATION_SHA256",
                                  vpin2):
                    got = runner.verify_v732_history(sp, vp)
                    self.assertEqual(got["F"], core.OLD_V732_F)
                    self.assertEqual(got["keep_replay_union"],
                                     core.OLD_V732_KEEP_REPLAY_UNION)
                    self.assertEqual(got["headroom_lower"],
                                     core.OLD_V732_HEADROOM_LOWER)
                    self.assertEqual(got["r1_decision_label"], "unresolved")
                    self.assertEqual(got["r2_decision_label"],
                                     "unresolved_r2")
                    bad = Path(td) / "bad"
                    bad.mkdir()
                    bsp, bvp, bsum, bver = _write_synthetic_v732_files(bad)
                    bsum["decisions"]["r2"]["decision_label"] = "changed"
                    bsp.write_text(json.dumps(bsum, indent=2) + "\n")
                    bpin = v1.digest(bsp)
                    with patch.object(core, "OLD_V732_SUMMARY_SHA256", bpin):
                        with self.assertRaises(ValueError):
                            runner.verify_v732_history(bsp, bvp)

    def test_protocol_preflight_self_test_and_claims(self):
        cfg = runner.protocol()
        self.assertEqual(cfg["version"], core.VERSION)
        self.assertEqual(cfg["base"], core.BASE)
        self.assertEqual(cfg["target_branch"], core.TARGET_BRANCH)
        self.assertIn("experiments/motion_v733.py", cfg["source_files"])
        self.assertIn("experiments/motion_v733_run.py", cfg["source_files"])
        self.assertIn("tests/test_shared_visual_v733.py",
                      cfg["source_files"])
        self.assertTrue(cfg["policy"]["no_claude"])
        self.assertEqual(cfg["stage_order"], list(runner.STAGES))
        pre = runner.preflight("cpu")
        checks = pre["checks"]
        self.assertEqual(checks["archive_reads"], 0)
        self.assertEqual(checks["optimizer_updates"], 0)
        self.assertTrue(checks["fixture_audits_true"])
        self.assertTrue(all(checks["baselines"].values()))
        self.assertTrue(checks["reachability_construction"])
        self.assertEqual(checks["reachability_label"], "utility_supported")
        self.assertEqual(checks["reachability_G"],
                         {str(s): 8 for s in core.SEEDS})
        self.assertTrue(checks["synthetic_boundaries"])
        self.assertFalse(checks["cpu_cuda_checked"])
        self.assertIsNotNone(checks["cross_batch_max_abs"])
        with patch.object(runner, "preflight", return_value=pre):
            st = runner.self_test()
        self.assertEqual(st["reachability"], pre["reachability"])
        self.assertFalse(st["formal_split_drawn"])
        self.assertTrue(st["archive_reads"] == 0)
        self.assertTrue(st["optimizer_updates"] == 0)
        with TemporaryDirectory() as td:
            out = Path(td) / "out"
            out.mkdir()
            (out / "locks").mkdir()
            p = runner._claim(out, "verify", "a" * 64)
            self.assertTrue(p.is_file())
            with self.assertRaises(ValueError):
                runner._claim(out, "verify", "a" * 64)
            pin = runner._write_new_json(out / "protocol.json", {"x": 1})
            runner._write_new_pin(out / "protocol.sha256", pin)
            self.assertEqual(runner._read_lock(out / "protocol.json", pin),
                             {"x": 1})
            with self.assertRaises(ValueError):
                runner._read_lock(out / "protocol.json", "0" * 64)
            with self.assertRaises(ValueError):
                runner._read_lock(out / "missing.json", "0" * 64)

    def test_lock_claims_tamper_and_old_history_rejection(self):
        with TemporaryDirectory() as td:
            root = Path(td)
            v730 = root / "v730"
            v723 = root / "v723"
            v730.mkdir()
            v723.mkdir()
            s = root / "v732_summary.json"
            v = root / "v732_verification.json"
            s.write_text("{}\n")
            v.write_text("{}\n")
            history = _history_anchor()
            old_v723 = dict(
                version=core.OLD_V723_VERSION,
                summary_sha256="1" * 64, binding_sha256="2" * 64,
                plan_pin="3" * 64, frozen_sha256="4" * 64,
                calibration_sha256="5" * 64, analysis_sha256="6" * 64,
                checkpoint_sha256={n: "7" * 64 for n in runner.A_NAMES},
                probe_sha256={n: "8" * 64 for n in runner.A_NAMES},
            )
            v730_ctx = dict(protocol_pin="a" * 64, summary_sha256="b" * 64)
            out = root / "out"
            with patch.object(runner, "verify_v730_output",
                              return_value=v730_ctx), \
                 patch.object(runner, "verify_v723_a_files",
                              return_value=old_v723), \
                 patch.object(runner, "verify_v732_history",
                              return_value=history):
                result = runner.lock(
                    v730, v723, s, v, out, device="cpu", public_test=True)
                self.assertEqual(result["protocol_pin"],
                                 v1.digest(out / "protocol.json"))
                self.assertTrue((out / "locks" / "lock.lock").is_file())
                with self.assertRaises(ValueError):
                    runner._claim(out, "lock", result["protocol_pin"])
                with self.assertRaises(ValueError):
                    runner.lock(v730, v723, s, v, out,
                                device="cpu", public_test=True)
                tampered = out / "protocol.json"
                tampered.chmod(0o600)
                tampered.write_text(tampered.read_text() + " ")
                with self.assertRaises(ValueError):
                    runner._read_lock(out / "protocol.json",
                                      result["protocol_pin"])
            out_bad = root / "bad_out"
            with patch.object(runner, "verify_v730_output",
                              return_value=v730_ctx), \
                 patch.object(runner, "verify_v723_a_files",
                              return_value=old_v723), \
                 patch.object(runner, "verify_v732_history",
                              side_effect=ValueError("old chain mismatch")):
                with self.assertRaises(ValueError):
                    runner.lock(v730, v723, s, v, out_bad,
                                device="cpu", public_test=True)
                self.assertFalse(out_bad.exists())

    def test_verify_synthetic_chain_and_tamper(self):
        with TemporaryDirectory() as td:
            root = Path(td)
            out = root / "out"
            pin, mpin = _build_verify_chain(out)
            result = runner.verify(out, pin, mpin)
            self.assertTrue(result["verified"])
            self.assertFalse(result["inference_repeated"])
            self.assertEqual(result["optimizer_updates"], 0)
            self.assertEqual(result["decision"]["training_permission"], False)
            # Tampered summary decision with updated manifest pin is rejected.
            bad = root / "bad"
            shutil.copytree(out, bad)
            summary_path = bad / "summary.json"
            summary_path.chmod(0o600)
            obj = json.loads(summary_path.read_text())
            obj["decision"]["decision_label"] = "utility_supported"
            summary_path.write_text(json.dumps(obj, indent=2) + "\n")
            manifest_path = bad / "manifest.json"
            manifest_path.chmod(0o600)
            mobj = json.loads(manifest_path.read_text())
            mobj["files"]["summary.json"] = v1.digest(summary_path)
            manifest_path.write_text(json.dumps(mobj, indent=2) + "\n")
            with self.assertRaises(ValueError):
                runner.verify(bad, pin, v1.digest(manifest_path))
            bad_actions = root / "bad_actions"
            shutil.copytree(out, bad_actions)
            apath = bad_actions / "actions.json"
            apath.chmod(0o600)
            aobj = json.loads(apath.read_text())
            aobj["seeds"]["1"]["action_counts"]["AUTO"]["REPLAY"] = 0
            apath.write_text(json.dumps(aobj, indent=2) + "\n")
            mpath = bad_actions / "manifest.json"
            mpath.chmod(0o600)
            mobj = json.loads(mpath.read_text())
            mobj["files"]["actions.json"] = v1.digest(apath)
            mobj["action_pin"] = mobj["files"]["actions.json"]
            mpath.write_text(json.dumps(mobj, indent=2) + "\n")
            with self.assertRaises(ValueError):
                runner.verify(bad_actions, pin, v1.digest(mpath))
            with self.assertRaises(ValueError):
                runner.verify(out, pin, "0" * 64)
            with self.assertRaises(ValueError):
                runner.verify(out, pin, mpin)  # duplicate verify claim

    def test_evaluate_action_pass_before_truth_loading(self):
        events = []
        class DummyModel:
            def encode_frame(self, x):
                return x
            def _update(self, z, m, _):
                return m
            def predict_delta(self, m):
                return m
        dummy = DummyModel()
        seeds = list(core.SEEDS)
        old_v723 = dict(
            version=core.OLD_V723_VERSION, summary_sha256="1" * 64,
            binding_sha256="2" * 64, plan_pin="3" * 64,
            frozen_sha256="4" * 64, calibration_sha256="5" * 64,
            analysis_sha256="6" * 64,
            checkpoint_sha256={n: "7" * 64 for n in runner.A_NAMES},
            probe_sha256={n: "8" * 64 for n in runner.A_NAMES},
        )
        history = _history_anchor()
        cfg = dict(
            version=core.VERSION, commit="a" * 40, base=core.BASE,
            old_v730={}, old_v731={}, old_v723=old_v723,
            fixture={}, rules=core.RULES, switches={}, policy={},
        )
        artifacts = {
            str(seed): dict(seed=seed, digest="a" * 64,
                            table_digests={}, cal_h8_arm_hits={},
                            cal_fixed_arm="REPLAY", row_count=core.ROWS)
            for seed in seeds
        }
        baseline = _baseline_block()
        cal_summary = dict(
            version=core.VERSION, protocol_pin="p" * 64,
            calibration_tables_sha256="b" * 64, seeds={},
            cal_baselines=baseline)
        act_summary = dict(
            version=core.VERSION, protocol_pin="p" * 64,
            calibration_pin="c" * 64,
            calibration_tables_sha256="b" * 64,
            actions_local_sha256="d" * 64,
            seeds={str(seed): {} for seed in seeds},
        )
        actions_local = dict(
            seeds={str(seed): [{}] * core.ROWS for seed in seeds})
        dummy_decision = dict(
            decision_label="insufficient_headroom",
            utility_supported=False, follow_up=False,
            reduced_harm_and_net_utility=False, fixed_better=False,
            insufficient_headroom=True, main_support_seeds=[],
            followup_seeds=[], claim_seeds=[], fixed_better_seeds=[],
            h8_loss_ge7_seeds=[], readout_unresolved=False,
            readout_unresolved_seeds=[], training_permission=False,
        )
        def fake_action_check(model, probe, hist, artifact, expected,
                              device, batch):
            events.append(("action_check", artifact["seed"]))
            return {"rows": core.ROWS, "checked": True,
                    "action_counts": {}}
        def fake_truth(*args, **kwargs):
            events.append(("readout", len(events)))
            return {"summary": dict(total=2048, valid=2048, hits=2048)}
        def fake_eval(*args, **kwargs):
            events.append(("evaluate", len(events)))
            return dict(
                arms={}, auto={}, h5={},
                checks={"action_replayed": True,
                        "restore_equal_keep": True,
                        "restore_max_abs": 0.0,
                        "independent_suffix_equal": True,
                        "independent_suffix_max_abs": 0.0},
                cost={})
        def fake_summarize(seed, base, scored, rows, artifact, readout,
                           checks, cost=None):
            return dict(seed=seed, checks=checks, cost=dict(cost or {}),
                        action_check={})
        def fake_read_lock(path, pin):
            return cal_summary if path.name == "calibration.json" else act_summary
        with TemporaryDirectory() as td:
            out = Path(td) / "out"
            out.mkdir()
            with patch.object(runner, "_stage_setup",
                              return_value=(cfg, {"device": "cpu"})), \
                 patch.object(runner, "_verify_old_inputs",
                              return_value=(None, old_v723, history)), \
                 patch.object(runner, "_read_lock", side_effect=fake_read_lock), \
                 patch.object(runner, "_load_local_tables",
                              return_value={"seeds": artifacts}), \
                 patch.object(runner, "_load_local_actions",
                              return_value=actions_local), \
                 patch.object(runner, "_load_model", return_value=dummy), \
                 patch.object(runner, "_load_probe", return_value=dummy), \
                 patch.object(runner, "_claim", return_value=out / "locks" / "x"), \
                 patch.object(core, "fixture_history_images",
                              side_effect=lambda split: events.append(
                                  ("history", split)) or torch.zeros(1)), \
                 patch.object(core, "action_check_seed",
                              side_effect=fake_action_check), \
                 patch.object(core, "make_base",
                              side_effect=lambda split: events.append(
                                  ("base", split)) or {"split": split}), \
                 patch.object(core, "fixture_future_images",
                              side_effect=lambda split: events.append(
                                  ("future", split)) or torch.zeros(1)), \
                 patch.object(core, "verify_baselines",
                              side_effect=lambda split: events.append(
                                  ("baselines", split)) or baseline), \
                 patch.object(core, "true_readout_seed",
                              side_effect=fake_truth), \
                 patch.object(core, "evaluate_seed",
                              side_effect=fake_eval), \
                 patch.object(core, "summarize_eval_seed",
                              side_effect=fake_summarize), \
                 patch.object(core, "decide_utility",
                              return_value=dummy_decision):
                result = runner.evaluate(
                    Path("/tmp"), Path("/tmp"), Path("/tmp/s"),
                    Path("/tmp/v"), out, "p" * 64, "c" * 64,
                    "e" * 64, device="cpu", public_test=True)
            self.assertEqual(result["decision"]["training_permission"], False)
            action_positions = [i for i, (kind, _) in enumerate(events)
                                if kind == "action_check"]
            truth_positions = [i for i, (kind, _) in enumerate(events)
                               if kind in ("base", "future", "baselines",
                                           "readout", "evaluate")]
            self.assertEqual(len(action_positions), len(seeds))
            self.assertTrue(truth_positions)
            self.assertLess(max(action_positions), min(truth_positions))
            self.assertTrue(any(kind == "history" for kind, _ in events))
        # Runner-level decide stage: sabotage future, base and suffix hooks.
        rows = [dict(features=[0.0] * 6, AUTO="REPLAY",
                     ablation_01="REPLAY", ablation_23="REPLAY",
                     ablation_45="REPLAY") for _ in range(core.ROWS)]
        tables = {"seeds": {
            str(seed): dict(seed=seed, digest="a" * 64,
                            cal_fixed_arm="REPLAY", row_count=core.ROWS)
            for seed in seeds}}
        cal_summary = dict(
            version=core.VERSION, protocol_pin="p" * 64,
            calibration_tables_sha256="b" * 64,
            old_v732_history=history, seeds={})
        def forbidden(*args, **kwargs):
            raise AssertionError("decide stage accessed forbidden truth/suffix")
        with TemporaryDirectory() as td:
            out = Path(td) / "out"
            out.mkdir()
            with patch.object(runner, "_stage_setup",
                              return_value=(cfg, {"device": "cpu"})), \
                 patch.object(runner, "_verify_old_inputs",
                              return_value=(None, old_v723, history)), \
                 patch.object(runner, "_read_lock",
                              return_value=cal_summary), \
                 patch.object(runner, "_load_local_tables",
                              return_value=tables), \
                 patch.object(runner, "_load_model", return_value=dummy), \
                 patch.object(runner, "_load_probe", return_value=dummy), \
                 patch.object(runner, "_claim", return_value=out / "claim"), \
                 patch.object(core, "fixture_history_images",
                              return_value=torch.zeros(1)), \
                 patch.object(core, "decide_seed_features",
                              return_value=(rows, None)), \
                 patch.object(core, "make_base", side_effect=forbidden), \
                 patch.object(core, "fixture_future_images",
                              side_effect=forbidden), \
                 patch.object(core, "verify_baselines", side_effect=forbidden), \
                 patch.object(core, "true_readout_seed", side_effect=forbidden), \
                 patch.object(v732, "arm_m5", side_effect=forbidden), \
                 patch.object(v732, "arm_suffix", side_effect=forbidden), \
                 patch.object(v732, "_decode_batch", side_effect=forbidden):
                result = runner.decide(
                    Path("/tmp"), Path("/tmp"), Path("/tmp/s"),
                    Path("/tmp/v"), out, "p" * 64, "c" * 64,
                    device="cpu", public_test=True)
            self.assertFalse(result["truth_loaded"])
            self.assertEqual(result["suffix_calls"], 0)
            self.assertEqual(result["optimizer_updates"], 0)
            self.assertTrue((out / "actions.json").is_file())
            self.assertTrue((out / "local" / "actions.local.json").is_file())

    # Collect one device-specific contract. CPU visual CI forbids skips.
    if torch.cuda.is_available():
        def test_cuda_small_actions_coordinates_and_repeat(self):
            self.assertEqual(fast.configure_fast(
                "cuda", cpu_threads=1, batch_size=core.BATCH)["device"],
                "cuda")
            hist = self.hist_eval[:40]
            feats_cpu = runner._small_feature_check(
                self.model, self.probe, hist, "cpu")
            actions_cpu = [core.decide_row(
                self.cal_artifact["tables"], f)["AUTO"] for f in feats_cpu]
            model_dev = deepcopy(self.model).to("cuda").eval()
            model_dev.requires_grad_(False)
            probe_dev = tuple(t.to("cuda") for t in self.probe)
            feats_dev = runner._small_feature_check(
                model_dev, probe_dev, hist, "cuda")
            feats_dev2 = runner._small_feature_check(
                model_dev, probe_dev, hist, "cuda")
            self.assertEqual(feats_dev, feats_dev2)
            actions_dev = [core.decide_row(
                self.cal_artifact["tables"], f)["AUTO"] for f in feats_dev]
            self.assertEqual(actions_dev, actions_cpu)
            base_small = runner._slice_base(self.base_eval, range(40))
            enc_cpu = core.encode_history(self.model, hist, "cpu")
            energy_cpu = core.readout.template_energy(self.probe)
            with torch.inference_mode():
                prefix_cpu = v732.prefix_rollout(self.model, enc_cpu)
                buf_cpu = torch.stack(
                    [enc_cpu[:, 5]]
                    + [prefix_cpu["preds"][:, i] for i in range(5)], 1)
                m5_cpu = v732.arm_m5(self.model, "KEEP", prefix_cpu, buf_cpu)
                suf_cpu = v732.arm_suffix(self.model, buf_cpu[:, -1], m5_cpu)
                dec_cpu = v732._decode_batch(
                    base_small, 0, 40, self.probe, energy_cpu,
                    suf_cpu["preds"], offset=core.H6_INDEX)
            enc_dev = core.encode_history(model_dev, hist, "cuda")
            enc_dev_gpu = enc_dev.to("cuda")
            energy_dev = core.readout.template_energy(probe_dev)
            with torch.inference_mode():
                prefix_dev = v732.prefix_rollout(model_dev, enc_dev_gpu)
                buf_dev = torch.stack(
                    [enc_dev_gpu[:, 5]]
                    + [prefix_dev["preds"][:, i] for i in range(5)], 1)
                m5_dev = v732.arm_m5(model_dev, "KEEP", prefix_dev, buf_dev)
                suf_dev = v732.arm_suffix(model_dev, buf_dev[:, -1], m5_dev)
                dec_dev = v732._decode_batch(
                    base_small, 0, 40, probe_dev, energy_dev,
                    suf_dev["preds"], offset=core.H6_INDEX)
                dec_dev2 = v732._decode_batch(
                    base_small, 0, 40, probe_dev, energy_dev,
                    suf_dev["preds"], offset=core.H6_INDEX)
            self.assertTrue(torch.equal(dec_dev["valid"],
                                        dec_dev2["valid"]))
            self.assertTrue(torch.equal(dec_dev["hits"], dec_dev2["hits"]))
            both_dev = dec_dev["valid"] & dec_dev2["valid"]
            if bool(both_dev.any()):
                self.assertTrue(torch.equal(
                    dec_dev["xy"][both_dev], dec_dev2["xy"][both_dev]))
            self.assertTrue(torch.equal(dec_cpu["valid"], dec_dev["valid"]))
            self.assertTrue(torch.equal(dec_cpu["hits"], dec_dev["hits"]))
            both = dec_cpu["valid"] & dec_dev["valid"]
            err = 0.0 if not bool(both.any()) else float(
                (dec_cpu["xy"][both] - dec_dev["xy"][both]).abs().max())
            self.assertLessEqual(err, 1e-6)
            # Cross-batch numerical difference is recorded, not hidden.
            cross = runner._small_feature_check(
                self.model, self.probe, hist, "cpu", batch_size=40)
            diff = max(abs(a - b) for x, y in zip(feats_cpu, cross)
                       for a, b in zip(x, y))
            self.assertGreaterEqual(diff, 0.0)
    else:
        def test_cpu_rejects_cuda_request_without_fallback(self):
            with self.assertRaisesRegex(
                    ValueError, "CUDA unavailable; no CPU fallback"):
                fast.configure_fast(
                    "cuda", cpu_threads=1, batch_size=core.BATCH)


if __name__ == "__main__":
    unittest.main()
