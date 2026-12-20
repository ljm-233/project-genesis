# SPDX-FileCopyrightText: 2026 ljm-233
# SPDX-License-Identifier: AGPL-3.0-only
"""Public CPU/CUDA regression tests for V7.4.0; no private archive/weights."""
from contextlib import ExitStack
from copy import deepcopy
from hashlib import sha256
import io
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

from experiments import motion_v2_score as calibrator
from experiments import motion_v740_data as data
from experiments import motion_v740_score as score
from experiments import motion_v740_train as train
from experiments import motion_v740_run as runner
from experiments import motion_v723_score as old_score
from experiments import two_frame_motion as v1

_BUILD_SEED_ENTRY = score.build_seed_entry


def _neutral_table():
    return [[0, 0, 0], [0, 300, 0], [0, 0, 0]]


def _ideal_table():
    return [[100, 200, 0], [0, 0, 0], [0, 0, 0]]


def _table_d(d):
    return [[100, d, 0], [0, 200 - d, 0], [0, 0, 0]]


def _table_common(common):
    # d=15, common net 7/8 with V_A=250 and V_c=300.
    assert common in (7, 8)
    if common == 7:
        return [[70, 17, 8], [10, 153, 42], [0, 0, 0]]
    return [[70, 18, 7], [10, 152, 43], [0, 0, 0]]


def _table_vdrop(drop):
    # V_A=300, V_c=300-drop; T net=15, common net=15.
    assert drop in (3, 4)
    table = [[100, 15, 0], [0, 185 - drop, 0],
             [0, drop, 0]]
    return table


def _clone_seeds(base_seed, keep_seeds, **kwargs):
    per = {}
    for seed in data.SEEDS:
        if seed in keep_seeds:
            per[str(seed)] = base_seed(seed, **kwargs)
        else:
            per[str(seed)] = score.synthetic_seed(seed)
    return per


def _consistent_seed(seed):
    """Internally consistent per-seed summary for verify/_verify_per_seed."""
    n = score.ROWS
    pairs = data.pairs_for(n)
    pairs_s, pairs_o = pairs["S"], pairs["O"]
    slow = torch.zeros(n, dtype=torch.bool)
    slow[:n // 2] = True
    velocity = torch.zeros((n, 2), dtype=torch.double)
    velocity[:n // 2, 0] = 0.5
    velocity[n // 2:, 0] = 1.0
    speed = velocity.norm(dim=1)
    center = torch.zeros((n, 2), dtype=torch.double)
    steps = torch.arange(1, score.HORIZON + 1,
                         dtype=torch.double).view(1, -1, 1)
    targets = center[:, None, :] + steps * velocity[:, None, :]
    def pair_hits(counts):
        hits = torch.zeros((n, score.HORIZON), dtype=torch.bool)
        for step, count in enumerate(counts):
            for left, right in pairs_s[:count]:
                hits[left, step] = True
                hits[right, step] = True
        return hits
    # Each S pair has one slow and one fast member; first five steps all hit.
    hits_a = pair_hits([300, 300, 300, 300, 300, 100, 100, 100, 100, 100])
    hits_b = pair_hits([300, 300, 300, 300, 300, 120, 120, 120, 115, 115])
    hits_c = pair_hits([300, 300, 300, 300, 300, 0, 0, 0, 0, 0])
    valid = torch.ones((n, score.HORIZON), dtype=torch.bool)
    reject = {key: torch.zeros_like(valid) for key in score.REJECT_KEYS}
    def arm_arrays(hits):
        xy = targets.clone()
        xy[~hits] = xy[~hits] + 10.0
        arrays = dict(xy=xy, valid=valid, hits=hits, reject=reject)
        return {"clear": arrays, "noisy": arrays}
    arm_arrays_by_arm = {"A": arm_arrays(hits_a),
                         "B": arm_arrays(hits_b),
                         "C": arm_arrays(hits_c)}
    base = dict(n=n, pairs_S=pairs_s, pairs_O=pairs_o, slow=slow,
                targets=targets, center=center, velocity=velocity,
                speed=speed)
    readouts = {arm: dict(
        total=score.READOUT_TOTAL, valid=score.READOUT_TOTAL,
        hits=score.READOUT_TOTAL, ok=True,
        rejections={key: 0 for key in score.REJECT_KEYS})
        for arm in train.ARMS}
    return _BUILD_SEED_ENTRY(seed, arm_arrays_by_arm, base, readouts)


def _make_stage_ready_out(out):
    """Prepare out through parity with public synthetic weights/probes."""
    groups = dict(train=[0, 1, 2, 3], calibration=[4],
                  evaluation=[5, 6, 7])
    with patch.object(data, "audit",
                      return_value=dict(families=8, rows=1600)):
        prepared = runner.prepare(out, groups=groups, device="cpu",
                                  public_test=True)
    plan_pin = prepared["plan_pin"]
    plan_obj = json.loads((out / "plan.json").read_text())
    def fake_fit(x, seed, arm, order, device, path, expected=None,
                 gradient_logging=True):
        model = train.fresh(seed)
        with path.open("xb") as stream:
            torch.save(model.cpu().state_dict(), stream)
        return dict(
            seed=seed, arm=arm, init=expected["init"],
            order=expected["order"], midpoint=dict(
                online="a" * 64, ema="b" * 64, optimizer="c" * 64),
            weights=v1.digest(path), windows=32000, steps=2000,
            target_frames=train.TARGET_FRAMES[arm],
            gradient_logs=[], phases={}, fit_wall_s=0.0, arm_wall_s=0.0,
            peak_allocated_bytes=None, peak_reserved_bytes=None,
            clip_count=0, clip_frequency=0.0, null_ratio_count=0,
            null_cos_count=0,
        )
    with patch.object(train, "fit", side_effect=fake_fit):
        trained = runner.train_stage(out, plan_pin, "cpu", public_test=True)
    train_pin = trained["train_pin"]
    fake_probe = (torch.zeros(1, 12, 32, 32),
                  torch.ones(16, 12, 5, 5))
    with patch.object(calibrator, "calibrate", return_value=fake_probe):
        calibrated = runner.calibrate_stage(
            out, plan_pin, train_pin, public_test=True)
    cal_pin = calibrated["calibration_pin"]
    def fake_parity(model, probe, device="cuda", paths=None):
        return dict(paths=26, pairs=13,
                    conditions=list(score.CONDITIONS),
                    batch_shapes=[24, 2], cpu_repeat_equal=True,
                    cuda_repeat_equal=None, compared=None,
                    passed=True, note="test parity")
    with patch.object(score, "parity_model", side_effect=fake_parity):
        parity = runner.parity_stage(
            out, plan_pin, train_pin, cal_pin, device="cpu",
            public_test=True)
    return dict(out=out, plan_pin=plan_pin, train_pin=train_pin,
                calibration_pin=cal_pin, parity_pin=parity["parity_pin"],
                plan=plan_obj)


def _write_chain(out):
    out.mkdir()
    (out / "locks").mkdir()
    per = {str(seed): _consistent_seed(seed) for seed in data.SEEDS}
    decision = score.decide(per, baselines_ok=True, parity_ok=True)
    plan = dict(
        version=score.VERSION, base=runner.BASE,
        commit="a" * 40, environment={"device": "cpu"},
        rules=score.RULES, worktree_clean=True,
        policy={"no_claude": True},
        stage_order=list(runner.STAGES),
    )
    plan_pin = runner._write_new_json(out / "plan.json", plan)
    runner._write_new_pin(out / "plan.sha256", plan_pin)
    train_s = dict(version=score.VERSION, plan_pin=plan_pin,
                   commit=plan["commit"], receipts=[],
                   midpoints={str(s): {} for s in data.SEEDS})
    train_pin = runner._write_new_json(out / "train.json", train_s)
    runner._write_new_pin(out / "train.sha256", train_pin)
    cal_s = dict(version=score.VERSION, plan_pin=plan_pin,
                 train_pin=train_pin, entries=[])
    cal_pin = runner._write_new_json(out / "calibration.json", cal_s)
    runner._write_new_pin(out / "calibration.sha256", cal_pin)
    parity_s = dict(version=score.VERSION, plan_pin=plan_pin,
                    train_pin=train_pin, calibration_pin=cal_pin,
                    passed=True, model_count=15,
                    conditions=list(score.CONDITIONS),
                    batch_shapes=[24, 2],
                    note="public parity only; no full-domain equivalence claim")
    parity_pin = runner._write_new_json(out / "parity.json", parity_s)
    runner._write_new_pin(out / "parity.sha256", parity_pin)
    baselines = dict(
        ok=True, total=6000, analytic_hits=6000,
        pixel_cv_hits={c: 6000 for c in score.CONDITIONS},
        static_hits={c: 0 for c in score.CONDITIONS},
        metrics={c: dict(
            analytic=dict(total=6000, valid=6000, hits=6000),
            pixel_cv=dict(total=6000, valid=6000, hits=6000),
            static=dict(total=6000, valid=6000, hits=0),
        ) for c in score.CONDITIONS},
    )
    summary = dict(
        version=score.VERSION, base=runner.BASE,
        commit=plan["commit"], plan_pin=plan_pin,
        train_pin=train_pin, calibration_pin=cal_pin,
        parity_pin=parity_pin, environment=plan["environment"],
        rules=plan["rules"], baselines=baselines,
        parity=dict(passed=True, model_count=15,
                    conditions=list(score.CONDITIONS),
                    batch_shapes=[24, 2],
                    note=parity_s["note"]),
        per_seed=per, decision=decision, readout_bad=[],
        checks=dict(parity_passed=True, baselines_ok=True, all_models=15),
        cost={}, optimizer_updates=0, training_permission=False,
    )
    summary_pin = runner._write_new_json(out / "summary.json", summary)
    runner._write_new_pin(out / "summary.sha256", summary_pin)
    manifest = dict(
        version=score.VERSION, plan_pin=plan_pin, train_pin=train_pin,
        calibration_pin=cal_pin, parity_pin=parity_pin,
        summary_pin=summary_pin,
        files={"plan.json": plan_pin, "train.json": train_pin,
               "calibration.json": cal_pin, "parity.json": parity_pin,
               "summary.json": summary_pin},
    )
    manifest_pin = runner._write_new_json(out / "manifest.json", manifest)
    runner._write_new_pin(out / "manifest.sha256", manifest_pin)
    for stage in ("prepare", "train", "calibrate", "parity", "score"):
        runner._claim(out, stage, plan_pin)
    return plan_pin, manifest_pin, summary


class VisualContractV740(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        old_threads = torch.get_num_threads()
        cls.addClassCleanup(torch.set_num_threads, old_threads)
        torch.set_num_threads(1)
        cls.audit = data.audit()
        cls.model = train.fresh(7).eval().requires_grad_(False)
        cls.probe = calibrator.calibrate(
            cls.model, data.calibration_views(data.paths_for([0])))
        cls.parity_paths = data.parity()
        cls.parity_base = score.make_base(cls.parity_paths)
        cls.eval_paths = data.paths_for([5, 6, 7])
        cls.eval_base = score.make_base(cls.eval_paths)

    def test_geometry_audit_isolation_pairs_and_noise(self):
        audit = self.audit
        self.assertEqual(audit["families"], 8)
        self.assertEqual(audit["rows"], 1600)
        self.assertEqual(audit["unique_histories"], 1600)
        self.assertEqual(audit["parity_paths"], 26)
        self.assertEqual(audit["unique_frames"], 3400)
        self.assertEqual(audit["ordered_sha256"], data.EXPECTED_ORDERED_HASH)
        self.assertEqual(audit["old_domain_overlap"], 1717)
        self.assertEqual(audit["old_domain_frames"], 8165)
        self.assertIn("old_six_window_overlap", audit)
        self.assertIn("old_adjacent_pair_overlap", audit)
        self.assertTrue(audit["physics_step_ok"])
        self.assertTrue(audit["family_parity_disjoint"])
        family0 = data.family(*data.CENTERS[0])
        self.assertEqual(len(family0), 200)
        self.assertTrue(all(len(p) == 16 for p in family0))
        first_center = (data.CENTERS[0][0] - 2, data.CENTERS[0][1] - 2)
        self.assertEqual(family0[0][5], first_center)
        self.assertEqual(family0[0][6], (first_center[0] + 2,
                                         first_center[1]))
        pairs = data.pairs_for(600)
        self.assertEqual(len(pairs["S"]), 300)
        self.assertEqual(len(pairs["O"]), 300)
        self.assertEqual(pairs["S"][:4],
                         [(0, 3), (2, 1), (4, 7), (6, 5)])
        self.assertEqual(pairs["O"][:4],
                         [(0, 2), (1, 3), (4, 6), (5, 7)])
        data.verify_pairs(data.paths_for([5, 6, 7]), pairs["S"], "S")
        data.verify_pairs(data.paths_for([5, 6, 7]), pairs["O"], "O")
        base = self.eval_base
        stats = base["noise"]
        self.assertEqual(stats["quantized"], True)
        self.assertEqual(stats["seed"], 74001)
        self.assertEqual(stats["scale"], 0.06)
        self.assertTrue(stats["pair_members_share_noise"])
        self.assertGreater(stats["diff_rms"], 0.0)
        for left, right in base["pairs_S"][:20]:
            self.assertTrue(torch.equal(base["noisy"][left, 5],
                                        base["noisy"][right, 5]))
            self.assertTrue(torch.equal(base["clear"][left, 5],
                                        base["clear"][right, 5]))
        self.assertFalse(torch.equal(base["noisy"][0, 5],
                                     base["noisy"][1, 5]))
        self.assertEqual(len(set(base["pairs_S"])), 300)
        self.assertEqual(int(base["slow"].sum()), 300)

    def test_h1_origin_baselines_and_calibration_phases(self):
        base = self.eval_base
        paths = self.eval_paths
        center = torch.tensor([p[5] for p in paths], dtype=torch.double) / 2
        self.assertTrue(torch.equal(base["center"], center))
        h1 = torch.tensor([p[6] for p in paths], dtype=torch.double) / 2
        self.assertTrue(torch.equal(base["targets"][:, 0], h1))
        # Old V7.2.3 center path[4] is not the t=0 origin here.
        old_center = torch.tensor([p[4] for p in paths], dtype=torch.double) / 2
        self.assertFalse(torch.equal(center, old_center))
        verified = score.verify_baselines(base)
        self.assertTrue(verified["ok"])
        self.assertEqual(verified["analytic_hits"], 6000)
        self.assertEqual(verified["pixel_cv_hits"],
                         {"clear": 6000, "noisy": 6000})
        self.assertEqual(verified["static_hits"],
                         {"clear": 0, "noisy": 0})
        # Misaligned paths/pairs/targets are rejected, not silently accepted.
        eight = data.paths_for([5])[:8]
        pairs = data.pairs_for(8)
        shifted = list(eight)
        p0 = shifted[0]
        shifted[0] = p0[1:] + (p0[-1],)
        with self.assertRaises(ValueError):
            data.verify_pairs(shifted, pairs["S"], "S")
        bad_frame = list(self.parity_paths)
        point = bad_frame[0][6]
        bad_frame[0] = (bad_frame[0][:6]
                        + ((point[0] + 1, point[1]),)
                        + bad_frame[0][7:])
        with self.assertRaises(ValueError):
            score.make_base(bad_frame)
        views = data.calibration_views(data.paths_for([0]))
        self.assertEqual(len(views), 200)
        self.assertEqual(len({v[1] for v in views}), 25)
        self.assertEqual(self.probe[1].shape[0], 16)
        self.assertTrue(all(torch.isfinite(t).all() for t in self.probe))

    def test_losses_first_five_f6_tail_future_and_h9h10_isolation(self):
        paths = data.parity()[:4]
        batch = data.training_clips(paths)
        self.assertEqual(batch.shape[1], 14)
        model = train.fresh(1).eval().requires_grad_(False)
        obj = v1.VisualObjective(model, ema_decay=train.EMA)
        with torch.no_grad():
            goal = obj.target.encode_frame(
                batch[:, 6:].flatten(0, 1)).unflatten(0, (4, 8))
        out_a = train.loss_terms(model, obj, batch, "A", "main")
        out_b = train.loss_terms(model, obj, batch, "B", "main")
        out_c = train.loss_terms(model, obj, batch, "C", "main")
        old_total, old_parts, old_pred = __import__(
            "experiments.motion_v61_train", fromlist=["loss_terms"]
        ).loss_terms(model, obj, batch[:, :11], 6, list(train.F_WEIGHTS))
        torch.testing.assert_close(out_a["loss"], old_total, rtol=0, atol=0)
        torch.testing.assert_close(out_a["pred"], old_pred, rtol=0, atol=0)
        for out in (out_b, out_c):
            torch.testing.assert_close(out["pred"], old_pred, rtol=0, atol=0)
            torch.testing.assert_close(out["prefix_loss"], old_total,
                                       rtol=0, atol=0)
            native = torch.stack(out["trace"]["preds"], 1)
            torch.testing.assert_close(
                native, model(batch[:, :6], 8, actions=None),
                rtol=0, atol=0)
        torch.testing.assert_close(out_b["loss"], out_c["loss"],
                                   rtol=0, atol=0)
        torch.testing.assert_close(
            torch.stack(out_b["trace"]["preds"], 1),
            torch.stack(out_c["trace"]["preds"], 1), rtol=0, atol=0)
        # Changing H6-H8 target frames changes only tail losses, not prefix.
        changed = batch.clone()
        changed[:, 11:14] = 1.0 - changed[:, 11:14]
        out_b2 = train.loss_terms(model, obj, changed, "B", "main")
        torch.testing.assert_close(out_b2["prefix_loss"], out_b["prefix_loss"],
                                   rtol=0, atol=0)
        self.assertFalse(torch.equal(out_b2["tail_loss"], out_b["tail_loss"]))
        self.assertFalse(torch.equal(out_b2["loss"], out_b["loss"]))
        # Deleting H9/H10 from training paths changes nothing materialized.
        altered = [p[:14] + ((0, 0), (0, 0)) for p in paths]
        clips_alt = data.training_clips(altered)
        self.assertTrue(torch.equal(batch, clips_alt))
        # Training batches must reject H9/H10 (16 frames).
        too_long = data.future_images(paths, 10)
        bad_batch = torch.cat((batch, too_long[:, :2]), 1)
        with self.assertRaises(ValueError):
            train.loss_terms(model, obj, bad_batch, "B", "main")
        # Fixed budget constants and update counts.
        self.assertEqual((train.BATCH, train.WINDOWS, train.EPOCHS),
                         (16, 800, 40))
        self.assertEqual(train.WARMUP_UPDATES, 1000)
        self.assertEqual(train.TOTAL_UPDATES, 2000)
        self.assertEqual(train.WARMUP_EPOCHS * (train.WINDOWS // train.BATCH),
                         train.WARMUP_UPDATES)
        self.assertEqual(train.TARGET_FRAMES,
                         {"A": 96000, "B": 144000, "C": 144000})
        self.assertEqual(len(train.runs()), 15)
        # Wrong order/arm is rejected before any optimizer work.
        with self.assertRaises(ValueError):
            train.fit(batch, 1, "B", ("B", "A", "C"), "cpu",
                      Path("/tmp/never-written.pt"))

    def test_gradient_probe_full_cut_partial_and_ema(self):
        result = train.gradient_probe("cpu")
        self.assertEqual(result["optimizer_updates"], 0)
        for key in ("full_prefix_matches_f6", "full_matches_native",
                    "cut_values_equal", "cut_edge_grads_none",
                    "only_z_caught", "only_memory_caught",
                    "tail_direct_parameter_grads", "c_prefix_backprop",
                    "c_tail_no_encoder_leak", "ema_no_grad",
                    "gradients_repeat", "weights_and_ema_unchanged"):
            self.assertTrue(result[key], key)

    def test_real_optimizer_step_ema_and_logging_invariance(self):
        batch = data.training_clips(data.parity()[:4])
        def setup():
            model = train.fresh(11)
            obj = v1.VisualObjective(model, ema_decay=train.EMA)
            opt = torch.optim.AdamW(model.parameters(), lr=train.LR,
                                    weight_decay=train.DECAY)
            return model, obj, opt
        m1, o1, opt1 = setup()
        m2, o2, opt2 = setup()
        init_online = train.initialization_sha(m1)
        init_ema = train.initialization_sha(o1.target)
        r1 = train.train_step(m1, o1, opt1, batch, "B", "main", "cpu",
                              log=False, step=1001)
        r2 = train.train_step(m2, o2, opt2, batch, "B", "main", "cpu",
                              log=True, step=1001)
        self.assertNotEqual(train.initialization_sha(m1), init_online)
        self.assertNotEqual(train.initialization_sha(o1.target), init_ema)
        self.assertEqual(train.initialization_sha(m1),
                         train.initialization_sha(m2))
        self.assertEqual(train.initialization_sha(o1.target),
                         train.initialization_sha(o2.target))
        self.assertEqual(train.optimizer_sha(opt1),
                         train.optimizer_sha(opt2))
        self.assertIsNotNone(r2["log"])
        self.assertGreater(r2["log"]["prefix_norm"], 0.0)
        self.assertGreaterEqual(r2["log"]["tail_norm"], 0.0)
        self.assertEqual(len(r2["log"]["parts"]), 8)
        self.assertTrue(all(p.grad is not None for p in m1.parameters()))
        # gradient_log itself never writes .grad.
        m3, o3, opt3 = setup()
        opt3.zero_grad(set_to_none=True)
        out = train.loss_terms(m3, o3, batch, "B", "main")
        log = train.gradient_log(m3, out, 1001)
        self.assertTrue(all(p.grad is None for p in m3.parameters()))
        self.assertIsNotNone(log["ratio"])
        self.assertIsNotNone(log["cosine"])
        # Warmup step is real too and uses the single-step reduction.
        m4, o4, opt4 = setup()
        before = train.initialization_sha(m4)
        train.train_step(m4, o4, opt4, batch, "A", "warmup", "cpu")
        self.assertNotEqual(train.initialization_sha(m4), before)
        # Scalar and ordinary tensors hash identical raw bytes without NumPy.
        class _Recorder:
            def __init__(self):
                self.chunks = []
            def update(self, chunk):
                self.chunks.append(chunk)
        def expected_stream(tensor, raw):
            dtype = str(tensor.dtype).encode()
            shape = json.dumps(list(tensor.shape)).encode()
            return (len(dtype).to_bytes(4, "big") + dtype
                    + len(shape).to_bytes(4, "big") + shape + raw)
        with patch.object(torch.Tensor, "numpy",
                          side_effect=AssertionError("numpy disabled")):
            for tensor, raw in (
                    (torch.tensor(1.5, dtype=torch.float32),
                     bytes.fromhex("0000c03f")),
                    (torch.tensor([[1.0, -2.0], [0.5, 3.0]],
                                  dtype=torch.float32),
                     bytes.fromhex("0000803f000000c00000003f00004040"))):
                with self.subTest(shape=tuple(tensor.shape)):
                    recorder = _Recorder()
                    train._hash_update(recorder, tensor)
                    expected = expected_stream(tensor, raw)
                    self.assertEqual(b"".join(recorder.chunks), expected)
                    digest = sha256()
                    train._hash_update(digest, tensor)
                    self.assertEqual(digest.hexdigest(),
                                     sha256(expected).hexdigest())
        # Executed phase counts: actual optimizer updates/windows/frames.
        small_x = data.training_clips(data.parity()[:16])
        epochs = [torch.arange(16)]
        m5, o5, opt5 = setup()
        warm = train.run_phase(m5, o5, opt5, small_x, epochs, "A",
                               "warmup", "cpu", gradient_logging=False)
        self.assertEqual((warm["steps"], warm["windows"],
                          warm["target_frames"]), (1, 16, 16))
        m6, o6, opt6 = setup()
        main = train.run_phase(m6, o6, opt6, small_x, epochs, "B",
                               "main", "cpu", gradient_logging=False)
        self.assertEqual((main["steps"], main["windows"],
                          main["target_frames"]), (1, 16, 128))
        self.assertNotEqual(train.initialization_sha(m5), before)

    def test_synthetic_reachability_and_decision_boundaries(self):
        reach = score.synthetic_checks()
        self.assertTrue(reach["primary_supported"])
        self.assertTrue(reach["follow_up"])
        self.assertTrue(reach["beyond_horizon_supported"])
        self.assertTrue(reach["full_backprop_extra_supported"])
        self.assertFalse(reach["readout_unresolved"])
        self.assertFalse(reach["training_permission"])
        # Exact T +15 / +14 and common net +8 / +7.
        for d, expected in ((15, True), (14, False)):
            per = {str(s): score.synthetic_seed(
                s, b_table=_table_d(d),
                c_table=_neutral_table(), b_vs_c_table=_neutral_table(),
                c_vs_b_table=_neutral_table()) for s in data.SEEDS}
            dec = score.decide(per)
            self.assertEqual(dec["primary_supported"], expected, f"T {d}")
        for common, expected in ((8, True), (7, False)):
            per = {str(s): score.synthetic_seed(
                s, b_table=_table_common(common),
                c_table=_neutral_table(), b_vs_c_table=_neutral_table(),
                c_vs_b_table=_neutral_table()) for s in data.SEEDS}
            dec = score.decide(per)
            self.assertEqual(dec["primary_supported"], expected,
                             f"common {common}")
        # V drop -3 / -4 boundary.
        for drop, expected in ((3, True), (4, False)):
            per = {str(s): score.synthetic_seed(
                s, b_table=_table_vdrop(drop),
                c_table=_neutral_table(), b_vs_c_table=_neutral_table(),
                c_vs_b_table=_neutral_table()) for s in data.SEEDS}
            dec = score.decide(per)
            self.assertEqual(dec["primary_supported"], expected,
                             f"V drop {drop}")
        # Protection -6 / -7 boundary.
        for delta, expected in ((-6, True), (-7, False)):
            per = {str(s): score.synthetic_seed(
                s, b_table=_ideal_table(),
                c_table=_neutral_table(), b_vs_c_table=_neutral_table(),
                c_vs_b_table=_neutral_table(),
                protection_b_delta=delta) for s in data.SEEDS}
            dec = score.decide(per)
            self.assertEqual(dec["primary_supported"], expected,
                             f"protection {delta}")
        # 3/5 vs 4/5 counts and cross-seed pooling.
        for count, expected in ((3, False), (4, True)):
            per = {str(s): score.synthetic_seed(
                s, b_table=(_ideal_table() if s <= count else _neutral_table()),
                c_table=_neutral_table(), b_vs_c_table=_neutral_table(),
                c_vs_b_table=_neutral_table()) for s in data.SEEDS}
            self.assertEqual(score.decide(per)["primary_supported"], expected)
        pooled = {}
        for seed in data.SEEDS:
            if seed <= 4:
                pooled[str(seed)] = score.synthetic_seed(
                    seed, b_table=_ideal_table(),
                    c_table=_neutral_table(), b_vs_c_table=_neutral_table(),
                    c_vs_b_table=_neutral_table(),
                    protection_b_delta=(-7 if seed == 1 else 0))
            else:
                pooled[str(seed)] = score.synthetic_seed(
                    seed, b_table=_neutral_table(),
                    c_table=_neutral_table(), b_vs_c_table=_neutral_table(),
                    c_vs_b_table=_neutral_table())
        dec_pool = score.decide(pooled)
        self.assertFalse(dec_pool["primary_supported"])
        self.assertTrue(dec_pool["tradeoff"])
        self.assertEqual(dec_pool["decision_label"], "tradeoff")
        # Only filling rejections cannot pass common-net gain.
        fill = [[80, 0, 50], [0, 170, 0], [0, 0, 0]]
        per_fill = {str(s): score.synthetic_seed(
            s, b_table=fill, c_table=_neutral_table(),
            b_vs_c_table=_neutral_table(), c_vs_b_table=_neutral_table())
            for s in data.SEEDS}
        dec_fill = score.decide(per_fill)
        self.assertFalse(dec_fill["primary_supported"])
        self.assertFalse(dec_fill["tradeoff"])
        self.assertEqual(dec_fill["decision_label"], "unresolved")
        # Readout failure blocks all positive labels and preserves counts.
        per_ro = {str(s): score.synthetic_seed(
            s, b_table=_ideal_table(), c_table=_neutral_table(),
            b_vs_c_table=_ideal_table(), c_vs_b_table=_neutral_table(),
            beyond_delta=15, readout_ok=(s != 1))
            for s in data.SEEDS}
        dec_ro = score.decide(per_ro)
        self.assertTrue(dec_ro["readout_unresolved"])
        self.assertFalse(dec_ro["primary_supported"])
        self.assertFalse(dec_ro["tradeoff"])
        self.assertFalse(dec_ro["follow_up"])
        self.assertFalse(dec_ro["beyond_horizon_supported"])
        self.assertFalse(dec_ro["full_backprop_extra_supported"])
        self.assertEqual(dec_ro["decision_label"], "unresolved")
        self.assertEqual(dec_ro["next_step"], "readout_unresolved")
        self.assertEqual(len(dec_ro["readout_bad_arms"]), 1)
        # Beyond boundary +14/+15 and harm table.
        for gain, expected in ((15, True), (14, False)):
            per_b = {str(s): score.synthetic_seed(
                s, b_table=_ideal_table(), c_table=_neutral_table(),
                b_vs_c_table=_ideal_table(), c_vs_b_table=_neutral_table(),
                beyond_delta=gain) for s in data.SEEDS}
            self.assertEqual(score.decide(per_b)["beyond_horizon_supported"],
                             expected)
        per_harm = {str(s): score.synthetic_seed(
            s, b_table=_ideal_table(), c_table=_neutral_table(),
            b_vs_c_table=_neutral_table(), c_vs_b_table=_neutral_table(),
            harm_b_delta=15) for s in data.SEEDS}
        harm = score.decide(per_harm)["harm"]["B_vs_A"]
        self.assertTrue(harm)
        self.assertEqual(harm[0]["loss"], 15)

    def test_same_marginals_different_continuous_hits(self):
        # Four pairs, two pair-double hits at each of H6-H8 in both cases.
        pairs = [(0, 1), (2, 3), (4, 5), (6, 7)]
        hits1 = torch.zeros((8, 3), dtype=torch.bool)
        hits2 = torch.zeros((8, 3), dtype=torch.bool)
        for pair in (0, 2):
            hits1[2 * pair:2 * pair + 2, :] = True
        # Pair 0,2 hit at H6; pair 1,3 at H7; pair 2,0 at H8 (same margin).
        for step, pair_ids in ((0, (0, 2)), (1, (1, 3)), (2, (0, 2))):
            for pair in pair_ids:
                hits2[2 * pair:2 * pair + 2, step] = True
        valid = torch.ones((8, 3), dtype=torch.bool)
        def arr(h):
            return dict(valid=valid, hits=h)
        a1, a2 = arr(hits1), arr(hits2)
        for idx in range(3):
            self.assertEqual(score._pair_metrics(a1, pairs, idx)["double_count"], 2)
            self.assertEqual(score._pair_metrics(a2, pairs, idx)["double_count"], 2)
        c1 = score.pair_state_codes(a1, pairs, (0, 1, 2))
        c2 = score.pair_state_codes(a2, pairs, (0, 1, 2))
        self.assertEqual(int((c1 == 0).sum()), 2)
        self.assertEqual(int((c2 == 0).sum()), 0)
        self.assertEqual(score._pair_continuous(a1, pairs, (0, 1, 2))["double_count"], 2)
        self.assertEqual(score._pair_continuous(a2, pairs, (0, 1, 2))["double_count"], 0)
        # O pairing uses explicit non-adjacent indices, not row adjacency.
        rows = dict(valid=torch.ones((8, 1), dtype=torch.bool),
                    hits=torch.zeros((8, 1), dtype=torch.bool))
        rows["hits"][0, 0] = True
        rows["hits"][2, 0] = True
        o = score._pair_metrics(rows, [(0, 2), (1, 3)], 0)
        self.assertEqual(o["double_count"], 1)
        self.assertEqual(o["pair_valid"], 2)

    def test_score_arrays_metrics_tail_permutation_and_parity(self):
        base = self.parity_base
        arrays = score.predict_arrays(
            self.model, self.probe, base["clear"], "cpu", 24)
        self.assertEqual(arrays["batch_shapes"], [24, 2])
        self.assertEqual(arrays["xy"].shape, (26, 10, 2))
        score.add_hits(arrays, base)
        summary = score.summarize_condition(arrays, base)
        self.assertEqual(set(summary["steps"]), {str(i) for i in range(1, 11)})
        self.assertEqual(summary["steps"]["1"]["single"]["overall"]["n"], 26)
        self.assertEqual(summary["pairs"]["S"]["continuous"]["H6_H8"]["n_pairs"], 13)
        self.assertIn("direction_rate", summary["steps"]["1"]["single"]["overall"])
        # Missing row makes MAE/P95 unavailable (no valid-subset scoring).
        bad_valid = arrays["valid"].clone()
        bad_valid[0, 0] = False
        bad_arrays = dict(arrays, valid=bad_valid)
        single = score._single_metrics(
            bad_arrays, base, 0, torch.ones(26, dtype=torch.bool))
        self.assertIsNone(single["mae_m"])
        self.assertIsNone(single["p95_m"])
        # Row permutation leaves decoded arrays unchanged when unpermuted;
        # tail rows 24:26 are still processed.
        perm = list(reversed(range(26)))
        permuted = score.predict_arrays(
            self.model, self.probe, base["clear"][perm], "cpu", 24)
        inv = [0] * 26
        for new_i, old_i in enumerate(perm):
            inv[old_i] = new_i
        slot = torch.tensor(inv)
        self.assertTrue(torch.equal(permuted["xy"][slot], arrays["xy"]))
        self.assertTrue(torch.equal(permuted["valid"][slot], arrays["valid"]))
        # Explicit clear-minus-noisy counts are reported for every arm.
        readouts = {arm: dict(total=6000, valid=6000, hits=6000, ok=True)
                    for arm in train.ARMS}
        entry = score.build_seed_entry(
            1, {arm: {"clear": arrays, "noisy": arrays}
                for arm in train.ARMS}, base, readouts, mechanisms={})
        diffs = entry["condition_differences"]
        self.assertEqual(set(diffs), set(train.ARMS))
        self.assertEqual(set(diffs["A"]["steps"]),
                         {str(i) for i in range(1, 11)})
        self.assertEqual(diffs["B"]["steps"]["1"]["single"]["overall"]
                         ["hits_delta"], 0)
        self.assertEqual(
            diffs["C"]["continuous"]["S"]["H6_H8"]["double_delta"], 0)
        # Parity CPU-only repeat and synthetic mismatch detection.
        par = score.parity_model(self.model, self.probe, "cpu")
        self.assertTrue(par["passed"])
        self.assertTrue(par["cpu_repeat_equal"])
        self.assertEqual(par["batch_shapes"], [24, 2])
        a = dict(valid=torch.ones(2, 10, dtype=torch.bool),
                 hits=torch.zeros(2, 10, dtype=torch.bool),
                 xy=torch.zeros(2, 10, 2, dtype=torch.double),
                 reject={k: torch.zeros(2, 10, dtype=torch.bool)
                         for k in score.REJECT_KEYS})
        b = deepcopy(a)
        b["valid"][0, 0] = False
        with self.assertRaises(ValueError):
            score._compare_device_arrays(a, b, base)
        b2 = deepcopy(a)
        b2["xy"][0, 0, 0] = 1.0
        with self.assertRaises(ValueError):
            score._compare_device_arrays(a, b2, base)

    def test_true_readout_and_mechanism_fields(self):
        base = self.parity_base
        read = score.true_readout(self.model, self.probe, base, "cpu")
        self.assertEqual(read["total"], 260)
        self.assertGreaterEqual(read["valid"], 0)
        self.assertTrue(all(k in read["rejections"] for k in score.REJECT_KEYS))
        mech = score.mechanism_stats(
            self.model, self.probe, base, "clear", "cpu")
        self.assertFalse(mech["cross_model_subtraction"])
        self.assertEqual(set(mech["steps"]),
                         {str(i) for i in range(1, 11)})
        block = mech["steps"]["1"]["slow"]
        for key in ("raw4_rms", "learned12_rms", "true_learned_rms",
                    "pred_learned_rms", "cosine", "zero_true_norm_count",
                    "zero_pred_norm_count", "null_cosine_count",
                    "hidden_state_rms", "residual_rms"):
            self.assertIn(key, block)
        self.assertGreaterEqual(block["raw4_rms"], 0.0)
        self.assertGreaterEqual(block["hidden_state_rms"], 0.0)

    def test_lock_verify_synthetic_chain_and_tamper(self):
        with TemporaryDirectory() as td:
            root = Path(td)
            out = root / "out"
            plan_pin, manifest_pin, summary = _write_chain(out)
            result = runner.verify(out, plan_pin, manifest_pin)
            self.assertTrue(result["verified"])
            self.assertFalse(result["inference_repeated"])
            self.assertEqual(result["optimizer_updates"], 0)
            self.assertEqual(result["decision"]["training_permission"], False)
            # Tamper summary decision and update manifest pin -> reject.
            bad = root / "bad"
            shutil.copytree(out, bad)
            sp = bad / "summary.json"
            sp.chmod(0o600)
            obj = json.loads(sp.read_text())
            obj["decision"]["decision_label"] = "tradeoff"
            sp.write_text(json.dumps(obj, indent=2) + "\n")
            mp = bad / "manifest.json"
            mp.chmod(0o600)
            mobj = json.loads(mp.read_text())
            mobj["files"]["summary.json"] = v1.digest(sp)
            mobj["summary_pin"] = mobj["files"]["summary.json"]
            mp.write_text(json.dumps(mobj, indent=2) + "\n")
            with self.assertRaises(ValueError):
                runner.verify(bad, plan_pin, v1.digest(mp))
            with self.assertRaises(ValueError):
                runner.verify(out, plan_pin, "0" * 64)
            with self.assertRaises(ValueError):
                runner.verify(out, plan_pin, manifest_pin)  # duplicate claim
            # Missing/forged prior lock or sidecar pin must reject.
            nolock = root / "nolock"
            shutil.copytree(out, nolock)
            (nolock / "locks" / "train.lock").unlink()
            with self.assertRaises(ValueError):
                runner.verify(nolock, plan_pin, manifest_pin)
            noside = root / "noside"
            shutil.copytree(out, noside)
            (noside / "summary.sha256").unlink()
            with self.assertRaises(ValueError):
                runner.verify(noside, plan_pin, manifest_pin)
            badlock = root / "badlock"
            shutil.copytree(out, badlock)
            lp = badlock / "locks" / "calibrate.lock"
            lp.chmod(0o600)
            lobj = json.loads(lp.read_text())
            lobj["plan_pin"] = "0" * 64
            lp.write_text(json.dumps(lobj))
            with self.assertRaises(ValueError):
                runner.verify(badlock, plan_pin, manifest_pin)
        # Claim/pin helpers reject duplicates and wrong pins.
        with TemporaryDirectory() as td:
            out = Path(td)
            (out / "locks").mkdir()
            path = runner._claim(out, "verify", "a" * 64)
            self.assertTrue(path.is_file())
            runner._verify_claim(out, "verify", "a" * 64)
            with self.assertRaises(ValueError):
                runner._verify_claim(out, "verify", "b" * 64)
            with self.assertRaises(ValueError):
                runner._verify_claim(out, "train", "a" * 64)
            with self.assertRaises(ValueError):
                runner._claim(out, "verify", "a" * 64)
            pin = runner._write_new_json(out / "x.json", {"x": 1})
            runner._write_new_pin(out / "x.sha256", pin)
            self.assertEqual(runner._read_lock(out / "x.json", pin), {"x": 1})
            with self.assertRaises(ValueError):
                runner._read_lock(out / "x.json", "0" * 64)

    def test_prepare_protocol_and_source_tamper(self):
        cfg = runner.protocol()
        self.assertEqual(cfg["version"], score.VERSION)
        self.assertEqual(cfg["base"], runner.BASE)
        self.assertEqual(cfg["target_branch"], runner.TARGET_BRANCH)
        self.assertTrue(cfg["policy"]["no_claude"])
        self.assertEqual(cfg["stage_order"], list(runner.STAGES))
        self.assertIn("experiments/motion_v740_score.py", cfg["source_files"])
        with TemporaryDirectory() as td:
            out = Path(td) / "out"
            groups = dict(train=[0, 1, 2, 3], calibration=[4],
                          evaluation=[5, 6, 7])
            with patch.object(data, "audit",
                              return_value=dict(families=8, rows=1600)):
                result = runner.prepare(out, groups=groups, device="cpu",
                                        public_test=True)
            self.assertEqual(result["plan_pin"],
                             v1.digest(out / "plan.json"))
            self.assertTrue((out / "locks" / "prepare.lock").is_file())
            plan = json.loads((out / "plan.json").read_text())
            self.assertEqual(plan["groups"], groups)
            self.assertEqual(plan["splits"]["evaluation"]["paths"], 600)
            self.assertTrue(plan["splits"]["evaluation"]["noise"]["pair_members_share_noise"])
            self.assertEqual(plan["splits"]["evaluation"]["noise"]["seed"], 74001)
            with self.assertRaises(ValueError):
                runner.prepare(out, groups=groups, device="cpu",
                               public_test=True)
            # Tamper plan source hash -> source verification rejects.
            bad_plan = deepcopy(plan)
            bad_plan["source_files"]["experiments/motion_v740_score.py"] = "0" * 64
            with self.assertRaises(ValueError):
                runner.verify_sources(bad_plan)

    def test_scoring_asset_matrix_all_30_by_4_corruptions(self):
        with TemporaryDirectory() as td:
            out = Path(td) / "out"
            ready = _make_stage_ready_out(out)
            train_s = json.loads((out / "train.json").read_text())
            cal_s = json.loads((out / "calibration.json").read_text())
            def item(seq, seed, arm):
                return next(x for x in seq
                            if x["seed"] == seed and x["arm"] == arm)
            for kind in ("model", "probe"):
                for seed in data.SEEDS:
                    for arm in train.ARMS:
                        path = (out / "local" /
                                ("train" if kind == "model" else "probes") /
                                f"{seed}-{arm}.pt")
                        original = path.read_bytes()
                        for corruption in (
                                "inventory_missing", "inventory_duplicate",
                                "identity", "hash", "nonfinite"):
                            with self.subTest(kind=kind, seed=seed, arm=arm,
                                              corruption=corruption):
                                tr = deepcopy(train_s)
                                ca = deepcopy(cal_s)
                                try:
                                    seq = (tr["receipts"] if kind == "model"
                                           else ca["entries"])
                                    target = item(seq, seed, arm)
                                    if corruption == "inventory_missing":
                                        seq.remove(target)
                                    elif corruption == "inventory_duplicate":
                                        seq.append(deepcopy(target))
                                    elif corruption == "identity":
                                        entry = item(ca["entries"], seed, arm)
                                        entry["weights"] = (
                                            "0" * 64
                                            if entry["weights"] != "0" * 64
                                            else "1" * 64)
                                    elif corruption == "hash":
                                        path.write_bytes(original + b"\x00")
                                    else:
                                        if kind == "model":
                                            state = torch.load(
                                                io.BytesIO(original),
                                                map_location="cpu",
                                                weights_only=True)
                                            key = next(
                                                k for k, v in state.items()
                                                if torch.is_floating_point(v))
                                            bad = state[key].clone()
                                            bad.reshape(-1)[0] = float("nan")
                                            state[key] = bad
                                            buf = io.BytesIO()
                                            torch.save(state, buf)
                                            raw = buf.getvalue()
                                            digest = sha256(raw).hexdigest()
                                            path.write_bytes(raw)
                                            item(tr["receipts"], seed,
                                                 arm)["weights"] = digest
                                            item(ca["entries"], seed,
                                                 arm)["weights"] = digest
                                        else:
                                            probe = torch.load(
                                                io.BytesIO(original),
                                                map_location="cpu",
                                                weights_only=True)
                                            bad0 = probe[0].clone()
                                            bad0.reshape(-1)[0] = float("inf")
                                            buf = io.BytesIO()
                                            torch.save((bad0, probe[1]), buf)
                                            raw = buf.getvalue()
                                            digest = sha256(raw).hexdigest()
                                            path.write_bytes(raw)
                                            item(ca["entries"], seed,
                                                 arm)["probe"] = digest
                                    with self.assertRaises(ValueError):
                                        runner.verify_all_scoring_assets_or_raise(
                                            out, tr, ca)
                                finally:
                                    path.write_bytes(original)
                        self.assertEqual(path.read_bytes(), original)
            handles = runner.verify_all_scoring_assets_or_raise(
                out, train_s, cal_s)
            self.assertEqual(len(handles["models"]), 15)
            self.assertEqual(len(handles["probes"]), 15)

    def test_score_stage_asset_failure_blocks_lock_and_evaluation_io(self):
        with TemporaryDirectory() as td:
            out = Path(td) / "out"
            ready = _make_stage_ready_out(out)
            def forbidden(counter, label):
                def call(*args, **kwargs):
                    counter["eval"] += 1
                    raise AssertionError(f"evaluation data touched: {label}")
                return call
            def expect_blocked():
                calls = {"claim_score": 0, "eval": 0}
                original_claim = runner._claim
                def claim_spy(root, stage, pin):
                    if stage == "score":
                        calls["claim_score"] += 1
                    return original_claim(root, stage, pin)
                with ExitStack() as stack:
                    stack.enter_context(patch.object(
                        runner, "_claim", side_effect=claim_spy))
                    for obj, name in (
                            (data, "paths_for"), (data, "hashes"),
                            (data, "pairs_for"), (data, "observed_history"),
                            (data, "future_images"), (score, "make_base"),
                            (score, "verify_baselines"),
                            (score, "score_arm_arrays"),
                            (score, "true_readout"),
                            (score, "mechanism_stats"),
                            (score, "build_seed_entry")):
                        stack.enter_context(patch.object(
                            obj, name, side_effect=forbidden(calls, name)))
                    with self.assertRaises(ValueError):
                        runner.score_stage(
                            out, ready["plan_pin"], ready["train_pin"],
                            ready["calibration_pin"], ready["parity_pin"],
                            device="cpu", public_test=True)
                self.assertEqual(calls["claim_score"], 0)
                self.assertEqual(calls["eval"], 0)
                self.assertFalse((out / "locks" / "score.lock").exists())
            for label, rel in (("last_model", ("train", "5-C.pt")),
                               ("last_probe", ("probes", "5-C.pt"))):
                with self.subTest(label=label):
                    path = out / "local" / rel[0] / rel[1]
                    original = path.read_bytes()
                    try:
                        path.write_bytes(original + b"broken")
                        expect_blocked()
                    finally:
                        path.write_bytes(original)
            # Order guard: fail verification itself; lock/eval must not run.
            with patch.object(runner, "verify_all_scoring_assets_or_raise",
                              side_effect=ValueError("forced asset failure")):
                expect_blocked()

    def test_score_stage_verify_before_claim_and_verified_handle_reuse(self):
        with TemporaryDirectory() as td:
            out = Path(td) / "out"
            ready = _make_stage_ready_out(out)
            events = []
            tampered = [False]
            original_claim = runner._claim
            original_verify = runner.verify_all_scoring_assets_or_raise
            original_model = runner._load_model_state
            original_probe = runner._load_probe
            def verify_spy(*args, **kwargs):
                events.append(("verify_start",))
                result = original_verify(*args, **kwargs)
                events.append(("verify_end",))
                return result
            def model_spy(*args, **kwargs):
                events.append(("load_model", kwargs.get("label")))
                return original_model(*args, **kwargs)
            def probe_spy(*args, **kwargs):
                events.append(("load_probe", kwargs.get("label")))
                return original_probe(*args, **kwargs)
            def claim_spy(root, stage, pin):
                events.append(("claim", stage))
                if stage == "score":
                    probe_path = out / "local" / "probes" / "5-C.pt"
                    probe_path.write_bytes(b"post-verification-tamper")
                    tampered[0] = True
                return original_claim(root, stage, pin)
            original_paths = data.paths_for
            def paths_spy(groups):
                events.append(("paths_for",))
                return original_paths(groups)
            baseline = dict(
                ok=True, total=6000, analytic_hits=6000,
                pixel_cv_hits={c: 6000 for c in score.CONDITIONS},
                static_hits={c: 0 for c in score.CONDITIONS},
                metrics={c: dict(
                    analytic=dict(total=6000, valid=6000, hits=6000),
                    pixel_cv=dict(total=6000, valid=6000, hits=6000),
                    static=dict(total=6000, valid=6000, hits=0),
                ) for c in score.CONDITIONS})
            fake_base = dict(
                noise=ready["plan"]["splits"]["evaluation"]["noise"])
            def make_base_spy(*args, **kwargs):
                events.append(("make_base",))
                return fake_base
            probe_path = out / "local" / "probes" / "5-C.pt"
            original_probe_bytes = probe_path.read_bytes()
            try:
                with ExitStack() as stack:
                    stack.enter_context(patch.object(
                        runner, "_claim", side_effect=claim_spy))
                    stack.enter_context(patch.object(
                        runner, "verify_all_scoring_assets_or_raise",
                        side_effect=verify_spy))
                    stack.enter_context(patch.object(
                        runner, "_load_model_state", side_effect=model_spy))
                    stack.enter_context(patch.object(
                        runner, "_load_probe", side_effect=probe_spy))
                    stack.enter_context(patch.object(
                        data, "paths_for", side_effect=paths_spy))
                    stack.enter_context(patch.object(
                        score, "make_base", side_effect=make_base_spy))
                    stack.enter_context(patch.object(
                        score, "verify_baselines", return_value=baseline))
                    stack.enter_context(patch.object(
                        score, "score_arm_arrays",
                        return_value={"clear": {}, "noisy": {}}))
                    stack.enter_context(patch.object(
                        score, "true_readout",
                        return_value=dict(total=6000, valid=6000,
                                          hits=6000, ok=True)))
                    stack.enter_context(patch.object(
                        score, "mechanism_stats", return_value={}))
                    stack.enter_context(patch.object(
                        score, "build_seed_entry",
                        side_effect=lambda seed, *a, **k: _consistent_seed(seed)))
                    runner.score_stage(
                        out, ready["plan_pin"], ready["train_pin"],
                        ready["calibration_pin"], ready["parity_pin"],
                        device="cpu", public_test=True)
            finally:
                probe_path.write_bytes(original_probe_bytes)
            self.assertTrue(tampered[0])
            names = [e[0] for e in events]
            verify_start = names.index("verify_start")
            verify_end = names.index("verify_end")
            claim_idx = events.index(("claim", "score"))
            paths_idx = names.index("paths_for")
            base_idx = names.index("make_base")
            load_idx = [i for i, e in enumerate(events)
                        if e[0] in ("load_model", "load_probe")]
            self.assertEqual(len(load_idx), 30)
            self.assertTrue(all(verify_start < i < verify_end
                                for i in load_idx))
            self.assertLess(verify_end, claim_idx)
            self.assertLess(claim_idx, paths_idx)
            self.assertLess(paths_idx, base_idx)
            self.assertFalse(any(i > claim_idx for i in load_idx))

    def test_verify_per_seed_recomputes_all_aggregates_and_rejects_tamper(self):
        base = {str(seed): _consistent_seed(seed) for seed in data.SEEDS}
        self.assertTrue(runner._verify_per_seed(base, data.SEEDS, train.ARMS))
        def check(mutator, field, seed=1):
            per = deepcopy(base)
            mutator(per[str(seed)])
            with self.assertRaises(ValueError) as caught:
                runner._verify_per_seed(per, data.SEEDS, train.ARMS)
            message = str(caught.exception)
            self.assertIn(f"seed {seed}", message)
            self.assertIn(field, message)
        def add(path, delta):
            def mutate(entry):
                target = entry
                for key in path[:-1]:
                    target = target[key]
                target[path[-1]] += delta
            return mutate
        def remove(path):
            def mutate(entry):
                target = entry
                for key in path[:-1]:
                    target = target[key]
                del target[path[-1]]
            return mutate
        def set_none(path):
            def mutate(entry):
                target = entry
                for key in path[:-1]:
                    target = target[key]
                target[path[-1]] = None
            return mutate
        # T, V, common-answer net gain and marginal arm counts.
        for key, delta in (("candidate_T", 1), ("candidate_V", -1),
                           ("reference_T", 1), ("reference_V", -1),
                           ("common_net", 1)):
            check(add(("contrasts", "B_vs_A", "T_stats", "clear", key), delta),
                  f"contrasts.B_vs_A.T_stats.clear.{key}")
        check(add(("contrasts", "B_vs_A", "T_tables", "clear", 0, 0), 1),
              "contrasts.B_vs_A.T_tables.clear")
        check(add(("arms", "B", "conditions", "clear", "pairs", "S",
                   "continuous", "H6_H8", "double_count"), 1),
              "contrasts.B_vs_A.T_stats.clear.candidate_T")
        check(add(("arms", "A", "conditions", "clear", "pairs", "S",
                   "continuous", "H6_H8", "double_count"), 1),
              "contrasts.B_vs_A.T_stats.clear.reference_T")
        check(add(("arms", "B", "conditions", "clear", "pairs", "S",
                   "continuous", "H6_H8", "pair_valid"), -1),
              "arms.B.conditions.clear.pairs.S.continuous.H6_H10.pair_valid")
        check(set_none(("arms", "B", "conditions", "clear", "pairs", "S",
                        "continuous", "H6_H8", "double_count")),
              "arms.B.conditions.clear.pairs.S.continuous.H6_H8.double_count")
        check(remove(("contrasts", "B_vs_A", "T_stats", "clear",
                      "candidate_T")),
              "contrasts.B_vs_A.T_stats.clear")
        # Stepwise single counts and per-step pair counts for all ten steps.
        for step in range(1, 11):
            check(add(("arms", "A", "conditions", "clear", "steps",
                       str(step), "single", "overall", "hits"), 1),
                  f"arms.A.conditions.clear.steps.{step}.single.overall")
            check(add(("arms", "A", "conditions", "clear", "pairs", "S",
                       "steps", str(step), "double_count"), 1),
                  f"arms.A.conditions.clear.pairs.S.steps.{step}")
            if step <= 5:
                check(add(("arms", "B", "conditions", "clear", "steps",
                           str(step), "pairs", "S", "double_count"), -1),
                      f"arms.B.conditions.clear.pairs.S.steps.{step}")
            else:
                check(add(("arms", "B", "conditions", "clear", "steps",
                           str(step), "pairs", "S", "pair_valid"), -1),
                      f"arms.B.conditions.clear.pairs.S.steps.{step}")
            check(add(("contrasts", "B_vs_A", "stepwise", "clear",
                       str(step), "pair_S", 0, 0), 1),
                  f"contrasts.B_vs_A.stepwise.clear.{step}.pair_S")
        # B/C reverse tables and stepwise tables must be transposes.
        check(add(("contrasts", "C_vs_B", "T_tables", "clear", 0, 0), 1),
              "contrasts.C_vs_B.T_tables.clear[0][0]")
        check(add(("contrasts", "C_vs_B", "stepwise", "clear", "1",
                   "pair_S", 0, 0), 1),
              "contrasts.C_vs_B.stepwise.clear.1.pair_S[0][0]")
        # H9-H10 extrapolation deltas and raw counts.
        check(add(("contrasts", "B_vs_A", "changes", "clear", "H9_H10",
                   "double_delta"), 1),
              "contrasts.B_vs_A.changes.clear.H9_H10.double_delta")
        check(set_none(("contrasts", "B_vs_A", "changes", "clear", "H9_H10",
                        "pair_valid_delta")),
              "contrasts.B_vs_A.changes.clear.H9_H10.pair_valid_delta")
        check(add(("contrasts", "B_vs_A", "changes", "clear", "H9_H10",
                   "candidate", "double_count"), 1),
              "contrasts.B_vs_A.changes.clear.H9_H10.candidate.double_count")
        check(add(("condition_differences", "A", "steps", "6", "single",
                   "overall", "hits_delta"), 1),
              "condition_differences.A.steps.6.single.overall.hits_delta")

    def test_end_to_end_stage_lock_chain_synthetic_small_model(self):
        ideal = _ideal_table()
        neutral = _neutral_table()
        base_patcher = None
        with TemporaryDirectory() as td:
            out = Path(td) / "out"
            groups = dict(train=[0, 1, 2, 3], calibration=[4],
                          evaluation=[5, 6, 7])
            with patch.object(data, "audit",
                              return_value=dict(families=8, rows=1600)):
                prepared = runner.prepare(out, groups=groups, device="cpu",
                                          public_test=True)
            plan_pin = prepared["plan_pin"]
            def fake_fit(x, seed, arm, order, device, path, expected=None,
                         gradient_logging=True):
                self.assertEqual(order, train.ORDERS[seed])
                self.assertEqual(expected["init"],
                                 json.loads((out / "plan.json").read_text())[
                                     "initialization"][str(seed)])
                model = train.fresh(seed)
                with path.open("xb") as stream:
                    torch.save(model.cpu().state_dict(), stream)
                return dict(
                    seed=seed, arm=arm, init=expected["init"],
                    order=expected["order"], midpoint=dict(
                        online="a" * 64, ema="b" * 64,
                        optimizer="c" * 64),
                    weights=v1.digest(path), windows=32000, steps=2000,
                    target_frames=train.TARGET_FRAMES[arm],
                    gradient_logs=[], phases={},
                    fit_wall_s=0.0, arm_wall_s=0.0,
                    peak_allocated_bytes=None, peak_reserved_bytes=None,
                    clip_count=0, clip_frequency=0.0,
                    null_ratio_count=0, null_cos_count=0,
                )
            with patch.object(train, "fit", side_effect=fake_fit):
                trained = runner.train_stage(out, plan_pin, "cpu",
                                             public_test=True)
            train_pin = trained["train_pin"]
            fake_probe = (torch.zeros(1, 12, 32, 32),
                          torch.ones(16, 12, 5, 5))
            with patch.object(calibrator, "calibrate",
                              return_value=fake_probe):
                calibrated = runner.calibrate_stage(
                    out, plan_pin, train_pin, public_test=True)
            cal_pin = calibrated["calibration_pin"]
            def fake_parity(model, probe, device="cuda", paths=None):
                return dict(paths=26, pairs=13,
                            conditions=list(score.CONDITIONS),
                            batch_shapes=[24, 2], cpu_repeat_equal=True,
                            cuda_repeat_equal=None, compared=None,
                            passed=True, note="test parity")
            with patch.object(score, "parity_model",
                              side_effect=fake_parity):
                parity = runner.parity_stage(
                    out, plan_pin, train_pin, cal_pin, device="cpu",
                    public_test=True)
            parity_pin = parity["parity_pin"]
            plan_obj = json.loads((out / "plan.json").read_text())
            baseline = dict(
                ok=True, total=6000, analytic_hits=6000,
                pixel_cv_hits={c: 6000 for c in score.CONDITIONS},
                static_hits={c: 0 for c in score.CONDITIONS},
                metrics={c: dict(
                    analytic=dict(total=6000, valid=6000, hits=6000),
                    pixel_cv=dict(total=6000, valid=6000, hits=6000),
                    static=dict(total=6000, valid=6000, hits=0),
                ) for c in score.CONDITIONS})
            fake_base = dict(noise=plan_obj["splits"]["evaluation"]["noise"])
            def fake_build_seed(seed, arm_arrays, base, readouts, mechanisms=None):
                return _consistent_seed(seed)
            with patch.object(score, "make_base", return_value=fake_base), \
                 patch.object(score, "verify_baselines",
                              return_value=baseline), \
                 patch.object(score, "score_arm_arrays",
                              return_value={"clear": {}, "noisy": {}}), \
                 patch.object(score, "true_readout",
                              return_value=dict(total=6000, valid=6000,
                                                hits=6000, ok=True)), \
                 patch.object(score, "mechanism_stats", return_value={}), \
                 patch.object(score, "build_seed_entry",
                              side_effect=fake_build_seed):
                scored = runner.score_stage(
                    out, plan_pin, train_pin, cal_pin, parity_pin,
                    device="cpu", public_test=True)
            verified = runner.verify(out, plan_pin, scored["manifest_pin"])
            self.assertTrue(verified["verified"])
            self.assertTrue(verified["decision"]["primary_supported"])
            self.assertEqual(verified["optimizer_updates"], 0)
            for stage in ("prepare", "train", "calibrate", "parity",
                          "score", "verify"):
                self.assertTrue((out / "locks" / f"{stage}.lock").is_file())

    # Collect one device-specific contract. CPU visual CI forbids skips.
    if torch.cuda.is_available():
        def test_cuda_gradient_preflight_and_parity(self):
            pre = train.preflight("cuda")
            self.assertTrue(pre["cpu_cuda_checked"])
            for side in ("cpu", "cuda"):
                for key in ("full_prefix_matches_f6", "full_matches_native",
                            "cut_values_equal", "cut_edge_grads_none",
                            "only_z_caught", "only_memory_caught",
                            "tail_direct_parameter_grads",
                            "c_prefix_backprop", "c_tail_no_encoder_leak",
                            "ema_no_grad", "gradients_repeat",
                            "weights_and_ema_unchanged"):
                    self.assertTrue(pre["checks"][side][key], (side, key))
            par = score.parity_model(self.model, self.probe, "cuda")
            self.assertTrue(par["passed"])
            self.assertTrue(par["cpu_repeat_equal"])
            self.assertTrue(par["cuda_repeat_equal"])
            for condition in score.CONDITIONS:
                cmp = par["compared"][condition]
                self.assertTrue(cmp["valid_equal"])
                self.assertTrue(cmp["hits_equal"])
                self.assertTrue(cmp["rejections_equal"])
                self.assertTrue(cmp["pair_double_equal"])
                self.assertTrue(cmp["continuous_mask_equal"])
                self.assertLessEqual(cmp["coord_max_abs"], 1e-6)
    else:
        def test_cpu_rejects_cuda_request_without_fallback(self):
            with self.assertRaisesRegex(
                    ValueError, "CUDA unavailable; no CPU fallback"):
                train.configure("cuda", cpu_threads=1)


if __name__ == "__main__":
    unittest.main()
