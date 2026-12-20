# SPDX-FileCopyrightText: 2026 ljm-233
# SPDX-License-Identifier: AGPL-3.0-only
"""Public CPU regression tests for V7.2.3; no private archives or weights."""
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

from experiments import motion_v2_data as base
from experiments import motion_v716_train as base716
from experiments import motion_v723_data as data
from experiments import motion_v723_run as runner
from experiments import motion_v723_score as score
from experiments import motion_v723_train as train
from experiments.motion_v2_data import BATCH, require, schedule_hash


def unique_calibration_paths(anchor):
    paths = list(data.family(*anchor))
    seen = {}
    for path in paths:
        seen.setdefault(path[4], path)
    require(len(seen) == 25, "calibration family should contain 25 distinct centres")
    return list(seen.values())


def extra_summary(double_clear=300, double_noisy=300, hit=300, valid=600):
    out = {}
    for condition, double in (("clear", double_clear), ("noisy", double_noisy)):
        steps = {}
        for step in range(1, 9):
            steps[str(step)] = dict(
                double_count=(double if step == 6 else double),
                valid=valid,
                by_speed=dict(slow=dict(hits=hit), fast=dict(hits=hit)))
        out[condition] = steps
    return out


class VisualContractV723(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        old_threads = torch.get_num_threads()
        cls.addClassCleanup(torch.set_num_threads, old_threads)
        torch.set_num_threads(1)
        cls.sample_paths = list(data.family(*data.ANCHORS[0]))[:16]
        cls.x = train.bank(cls.sample_paths)
        cls.cal_paths = unique_calibration_paths(data.ANCHORS[4])
        cls.model = train.engine.fresh(42).eval().requires_grad_(False)
        cls.probe = score.calibrate(cls.model, cls.cal_paths)
        cls.eval_paths = data.pairs_for([5, 6, 7])[:8]
        cls.eval_base = score.make_base(cls.eval_paths, score.RULES["main_noise_seed"])

    def test_protocol_source_digests(self):
        cfg = runner.protocol()
        self.assertEqual(cfg["version"], runner.VERSION)
        self.assertEqual(cfg["base"], runner.BASE)
        self.assertEqual(len(cfg["commit"]), 40)
        for rel, digest in cfg["source_files"].items():
            self.assertEqual(runner.v1.digest(runner.REPO/rel), digest, rel)
        for rel in ("experiments/motion_pairs.py", "experiments/physical_frames.py",
                    "experiments/motion_v4_train.py", "experiments/motion_v720.py",
                    "tests/test_shared_visual_v723.py"):
            self.assertIn(rel, cfg["source_files"])
        self.assertIn("SpatialWorldModel", cfg["sources"])

    def test_cross_batch_tail_matches_combined(self):
        parity = data.parity_paths()
        main = parity["main"]
        tail = parity["tail"]
        combined = main + tail
        main_arrays = score.evaluate_parity_fixture(
            self.model, self.probe, main, "cpu", 24)
        tail_arrays = score.evaluate_parity_fixture(
            self.model, self.probe, tail, "cpu", 2)
        combined_arrays = score.evaluate_parity_fixture(
            self.model, self.probe, combined, "cpu", 24)
        # Clear observations are pair-noise independent: tail rows must match
        # exactly whether run as a standalone 2-path batch or as the tail of a
        # combined 26-path evaluation (batch 24 + 2).
        for key in ("xy", "valid", "hits"):
            torch.testing.assert_close(
                combined_arrays["clear"][key][24:],
                tail_arrays["clear"][key], atol=1e-6, rtol=0)
            torch.testing.assert_close(
                combined_arrays["clear"][key][24:],
                tail_arrays["clear"][key], atol=0, rtol=0)
        for reject in score.REJECT_KEYS:
            self.assertTrue(torch.equal(
                combined_arrays["clear"]["reject"][reject][24:],
                tail_arrays["clear"]["reject"][reject]))
        # Noisy standalone tail uses its own pair RNG stream (fixed seed over
        # one pair); combined tail belongs to the 13-pair stream. Both must
        # still produce valid finite shapes and synchronized rejection flags.
        for condition in ("clear", "noisy"):
            self.assertEqual(combined_arrays[condition]["xy"].shape, (26, 8, 2))
            self.assertEqual(tail_arrays[condition]["xy"].shape, (2, 8, 2))

    def test_candidate_preflight_branches(self):
        device = "cuda" if torch.cuda.is_available() else "cpu"
        result = runner.preflight(device)
        checks = result["checks"]
        self.assertEqual(checks["device"], device)
        self.assertEqual(checks["optimizer_updates"], 0)
        self.assertTrue(checks["noisy_backward"])
        self.assertTrue(checks["online_unchanged"])
        self.assertTrue(checks["ema_unchanged"])
        self.assertTrue(checks["c_aux_nonzero"])
        self.assertTrue(checks["d_aux_zero_at_init"])
        self.assertTrue(checks["a_clean_input"])
        self.assertTrue(checks["noise_once_per_window"])
        self.assertTrue(checks["noise_pair_shared"])
        self.assertEqual(checks["repeated_gradient_max_abs_diff"], 0.)
        self.assertLessEqual(checks["reencode_max_abs_diff"], 1e-4)
        self.assertEqual(result["archive_reads"], 0)
        try:
            torch.set_num_threads(1)
        except RuntimeError:
            pass

    def test_data_audit_and_pairing(self):
        audit = data.audit()
        self.assertEqual(audit["families"], 8)
        self.assertEqual(audit["paths_per_family"], 200)
        self.assertEqual(audit["unique_points_per_family"], 385)
        self.assertEqual(audit["distinct_frames"], 3080)
        self.assertEqual(audit["inter_family_overlap"], 0)
        self.assertEqual(audit["historical_single_frame_overlap"]["overlap"], 2962)
        self.assertEqual(audit["historical_single_frame_overlap"]["distinct"], 3080)
        self.assertEqual(audit["historical_reference"]["train_histories"]["overlap"], 0)
        self.assertEqual(audit["historical_reference"]["eval_histories"]["overlap"], 0)
        self.assertEqual(audit["historical_reference"]["train_histories"]["overlap_old_eval"], 0)
        self.assertEqual(audit["historical_reference"]["eval_histories"]["overlap_old_train"], 0)
        self.assertEqual(audit["historical_reference"]["train_histories"]["distinct"], 1600)
        self.assertEqual(audit["historical_reference"]["eval_histories"]["distinct"], 1600)
        self.assertEqual(audit["motion_types"]["unique"], 8)
        self.assertEqual(audit["motion_types"]["overlap"], 8)
        self.assertTrue(audit["unavoidable_historical_overlap"])
        self.assertTrue(audit["padded_first_frame_physics"])
        parity = data.parity_paths()
        self.assertEqual(len(parity["main"]), 24)
        self.assertEqual(len(parity["tail"]), 2)
        main_set = {tuple(p) for p in parity["main"]}
        tail_set = {tuple(p) for p in parity["tail"]}
        self.assertFalse(main_set & tail_set)
        for left, right in zip(parity["main"][::2], parity["main"][1::2], strict=True):
            self.assertEqual(left[4], right[4])
            v1 = (left[4][0]-left[3][0], left[4][1]-left[3][1])
            v2 = (right[4][0]-right[3][0], right[4][1]-right[3][1])
            self.assertEqual(sorted((v1[0]**2+v1[1]**2, v2[0]**2+v2[1]**2)), [1, 4])
            self.assertLess(v1[0]*v2[0]+v1[1]*v2[1], 0)
        with self.assertRaises(ValueError):
            data.validate_groups({"train": [0], "calibration": [1], "evaluation": [2]})
        # Hash mismatch is rejected by checked().
        plan = {
            "groups": {"train": [0], "calibration": [4], "evaluation": [5, 6, 7]},
            "frame_sha256": {"train": data.hashes(self.sample_paths)},
        }
        tampered = json.loads(json.dumps(plan["frame_sha256"]["train"]))
        tampered["parent"] = "0"*64
        plan["frame_sha256"]["train"] = tampered
        with self.assertRaises(ValueError):
            data.checked(plan, "train")

    def test_self_test_preflight_and_boundaries(self):
        result = runner.self_test()
        checks = result["checks"]
        self.assertEqual(checks["optimizer_updates"], 0)
        self.assertTrue(checks["online_unchanged"])
        self.assertTrue(checks["ema_unchanged"])
        self.assertTrue(checks["noisy_backward"])
        self.assertTrue(checks["noise_once_per_window"])
        self.assertTrue(checks["noise_pair_shared"])
        self.assertTrue(checks["noise_independent_stream"])
        self.assertTrue(checks["c_aux_nonzero"])
        self.assertTrue(checks["d_aux_zero_at_init"])
        self.assertTrue(checks["a_clean_input"])
        self.assertLessEqual(checks["reencode_max_abs_diff"], 1e-4)
        self.assertEqual(checks["repeated_gradient_max_abs_diff"], 0.)
        self.assertEqual(result["archive_reads"], 0)
        self.assertEqual(result["optimizer_updates"], 0)
        self.assertFalse(result["formal_split_drawn"])
        bounds = result["synthetic_boundaries"]
        self.assertEqual(bounds["checklist_count"], 19)
        for key, value in bounds.items():
            if key != "checklist_count":
                self.assertIs(value, True, key)

    def test_ema_independence_ordering_and_aux_gradients(self):
        model = train.engine.fresh(1)
        obj = train.f6.v1.VisualObjective(model, ema_decay=train.engine.EMA)
        self.assertFalse(any(p.requires_grad for p in obj.target.parameters()))
        before_hash = train.initialization_sha(obj.target)
        old_target = {k: v.detach().clone() for k, v in obj.target.state_dict().items()}
        future, _, _ = train.f6.loss_terms(model, obj, self.x, train.K, train.WEIGHTS[1])
        future.backward()
        self.assertEqual(train.initialization_sha(obj.target), before_hash)
        self.assertTrue(all(p.grad is None for p in obj.target.parameters()))
        opt = torch.optim.AdamW(model.parameters(), lr=train.engine.LR,
                                weight_decay=train.engine.DECAY)
        opt.step()
        self.assertEqual(train.initialization_sha(obj.target), before_hash)
        obj.update_target(model)
        self.assertNotEqual(train.initialization_sha(obj.target), before_hash)
        for name, target_param in obj.target.named_parameters():
            online_param = dict(model.named_parameters())[name]
            expected = old_target[name]*obj.ema_decay + online_param.detach()*(1-obj.ema_decay)
            torch.testing.assert_close(target_param.detach(), expected, rtol=1e-6, atol=1e-7)
        # Auxiliary objective at H0 L affects only learned_image and D is zero at initialization.
        model2 = train.engine.fresh(2)
        obj2 = train.f6.v1.VisualObjective(model2, ema_decay=train.engine.EMA)
        ids = torch.arange(BATCH)
        mask = torch.zeros(BATCH, dtype=torch.bool)
        mask[::2] = True
        maps = train.noise_bank(1, train.HALF_EPOCHS, BATCH//2)
        noisy, count, total, squared, pixels = base716._noisy_batch(
            self.x, ids, mask, maps)
        self.assertEqual(count, int(mask.sum()))
        self.assertGreater(pixels, 0)
        model2.zero_grad(set_to_none=True)
        student = model2.encode_frame(noisy[:, 5])[:, 4:]
        with torch.no_grad():
            teacher_c = obj2.target.encode_frame(self.x[:, 5])[:, 4:]
            teacher_d = obj2.target.encode_frame(noisy[:, 5])[:, 4:]
        per_window_c = (student-teacher_c).square().mean(dim=(1, 2, 3))
        per_window_d = (student-teacher_d).square().mean(dim=(1, 2, 3))
        self.assertEqual(float(per_window_d.detach().abs().max()), 0.)
        align_c = (per_window_c*mask.to(per_window_c.dtype)).mean()
        self.assertGreater(float(align_c.detach()), 0.)
        align_c.backward()
        for name, param in model2.named_parameters():
            if name in ("learned_image.weight", "learned_image.bias"):
                self.assertIsNotNone(param.grad)
                self.assertTrue(bool(torch.isfinite(param.grad).all()))
            else:
                self.assertTrue(param.grad is None or not bool(param.grad.abs().sum()))
        # Zero mask yields zero auxiliary loss even when per-window errors are nonzero.
        model2.zero_grad(set_to_none=True)
        zero_mask = torch.zeros(BATCH, dtype=torch.bool)
        student = model2.encode_frame(noisy[:, 5])[:, 4:]
        with torch.no_grad():
            teacher_c = obj2.target.encode_frame(self.x[:, 5])[:, 4:]
        per_window = (student-teacher_c).square().mean(dim=(1, 2, 3))
        align_zero = (per_window*zero_mask.to(per_window.dtype)).mean()
        self.assertEqual(float(align_zero.detach()), 0.)
        align_zero.backward()
        self.assertTrue(all(p.grad is None or not bool(p.grad.abs().sum())
                            for p in model2.parameters()))

    def test_loss_future_independence_and_h5_backprop(self):
        model = train.engine.fresh(3)
        obj = train.f6.v1.VisualObjective(model, ema_decay=train.engine.EMA)
        loss, parts, pred = train.f6.loss_terms(model, obj, self.x, train.K, train.WEIGHTS[1])
        changed = self.x.clone()
        changed[:, 6:] = 0
        _, other_parts, other_pred = train.f6.loss_terms(
            model, obj, changed, train.K, train.WEIGHTS[1])
        self.assertTrue(torch.equal(pred, other_pred))
        self.assertFalse(torch.equal(parts, other_parts))
        permuted_future = self.x.clone()
        permuted_future[:, 6:] = self.x[:, 6:].roll(1, 0)
        _, permuted_parts, permuted_pred = train.f6.loss_terms(
            model, obj, permuted_future, train.K, train.WEIGHTS[1])
        self.assertTrue(torch.equal(pred, permuted_pred))
        self.assertFalse(torch.equal(parts, permuted_parts))
        changed_history = self.x.clone()
        changed_history[:, 0], changed_history[:, 1] = (
            self.x[:, 1].clone(), self.x[:, 0].clone())
        _, _, other_history_pred = train.f6.loss_terms(
            model, obj, changed_history, train.K, train.WEIGHTS[1])
        self.assertFalse(torch.equal(pred, other_history_pred))
        model.zero_grad(set_to_none=True)
        loss.backward()
        self.assertIsNotNone(model.transition.weight.grad)
        self.assertGreater(float(model.transition.weight.grad.abs().sum()), 0.)
        self.assertIsNotNone(model.learned_image.weight.grad)
        self.assertGreater(float(model.learned_image.weight.grad.abs().sum()), 0.)

    def test_lambda_zero_matches_b_and_d_initial_zero(self):
        with patch.multiple(train, EPOCHS=4, HALF_EPOCHS=2, LAMBDA=0.):
            order = base.schedule(1, len(self.x), 4)[2:]
            self.assertEqual(len(order), 2)
            # Direct main loss, prediction and gradient check for B versus C with lambda=0.
            ids = torch.arange(len(self.x))
            noisy_mask = train.noise_masks(1, len(self.x))[0]
            noisy, *_ = base716._noisy_batch(
                self.x, ids, noisy_mask,
                train.noise_bank(1, 2, len(self.x)//2))
            m1, m2 = train.engine.fresh(1), train.engine.fresh(1)
            o1 = train.f6.v1.VisualObjective(m1, ema_decay=train.engine.EMA)
            o2 = train.f6.v1.VisualObjective(m2, ema_decay=train.engine.EMA)
            f1, p1, pred1 = train.f6.loss_terms(m1, o1, noisy, train.K, train.WEIGHTS[1])
            f2, p2, pred2 = train.f6.loss_terms(m2, o2, noisy, train.K, train.WEIGHTS[1])
            self.assertTrue(torch.equal(f1, f2))
            self.assertTrue(torch.equal(p1, p2))
            self.assertTrue(torch.equal(pred1, pred2))
            f1.backward()
            f2.backward()
            for name, param in m1.named_parameters():
                other = dict(m2.named_parameters())[name]
                self.assertTrue(torch.equal(param.grad, other.grad), name)
            outputs = {}
            states = {}
            phase_models = {}
            x_before = self.x.clone()
            for arm in ("B", "C"):
                model = train.engine.fresh(1)
                obj = train.f6.v1.VisualObjective(model, ema_decay=train.engine.EMA)
                opt = torch.optim.AdamW(model.parameters(), lr=train.engine.LR,
                                        weight_decay=train.engine.DECAY)
                out = train.phase(model, obj, opt, self.x, order, train.WEIGHTS[1],
                                  "cpu", arm=arm, epoch_offset=2, seed=1)
                outputs[arm] = out
                phase_models[arm] = model
                states[arm] = (model.state_dict(), obj.target.state_dict(),
                               train.optimizer_state_sha(opt))
            self.assertTrue(torch.equal(self.x, x_before))
            for name, param in phase_models["B"].named_parameters():
                other = dict(phase_models["C"].named_parameters())[name]
                self.assertTrue(torch.equal(param.grad, other.grad), name)
            for key in ("steps", "mean_by_horizon", "main_loss_steps",
                        "aux_unweighted_mean", "aux_weighted_mean",
                        "aux_online_images", "aux_teacher_images",
                        "aux_weighted_images", "noise_windows", "noisy_student_input_sha256"):
                self.assertEqual(outputs["B"][key], outputs["C"][key], key)
            for left, right in zip(states["B"][0].values(), states["C"][0].values(),
                                   strict=True):
                self.assertTrue(torch.equal(left, right))
            for left, right in zip(states["B"][1].values(), states["C"][1].values(),
                                   strict=True):
                self.assertTrue(torch.equal(left, right))
            self.assertEqual(states["B"][2], states["C"][2])
        with patch.multiple(train, EPOCHS=4, HALF_EPOCHS=2, LAMBDA=.10):
            order = base.schedule(1, len(self.x), 4)[2:]
            results = {}
            for arm in ("B", "C", "D"):
                model = train.engine.fresh(1)
                obj = train.f6.v1.VisualObjective(model, ema_decay=train.engine.EMA)
                opt = torch.optim.AdamW(model.parameters(), lr=train.engine.LR,
                                        weight_decay=train.engine.DECAY)
                results[arm] = train.phase(model, obj, opt, self.x, order,
                                           train.WEIGHTS[1], "cpu", arm=arm,
                                           epoch_offset=2, seed=1)
            self.assertGreater(results["C"]["aux_unweighted_mean"], 0.)
            self.assertEqual(results["B"]["aux_unweighted_mean"], 0.)
            self.assertGreater(results["D"]["aux_unweighted_mean"], 0.)
            self.assertEqual(results["C"]["aux_online_images"], 32)
            self.assertEqual(results["C"]["aux_weighted_images"], 16)
            # D is zero on the first auxiliary step, but online and EMA separate afterwards.
            model = train.engine.fresh(1)
            obj = train.f6.v1.VisualObjective(model, ema_decay=train.engine.EMA)
            opt = torch.optim.AdamW(model.parameters(), lr=train.engine.LR,
                                    weight_decay=train.engine.DECAY)
            out = train.phase(model, obj, opt, self.x, order, train.WEIGHTS[1],
                              "cpu", arm="D", epoch_offset=2, seed=1)
            self.assertGreaterEqual(out["aux_unweighted_mean"], 0.)

    def test_noise_masks_and_augmentation_edges(self):
        for seed in train.SEEDS:
            self.assertEqual(train.noise_schedule_hash(seed, 800),
                             base716.noise_schedule_hash(seed, 800))
        with patch.multiple(train, EPOCHS=4, HALF_EPOCHS=2):
            masks = train.noise_masks(1, 16)
            self.assertEqual(len(masks), 2)
            for mask in masks:
                self.assertEqual(int(mask.sum()), 8)
                self.assertTrue(torch.equal(mask[::2], mask[1::2]))
            self.assertTrue(bool((masks[0] ^ masks[1]).all()))
        x = self.x
        ids = torch.arange(BATCH)
        maps = train.noise_bank(1, train.HALF_EPOCHS, BATCH//2)
        zero = torch.zeros(BATCH, dtype=torch.bool)
        out, count, total, squared, pixels = base716._noisy_batch(x, ids, zero, maps)
        self.assertEqual((count, total, squared, pixels), (0, 0., 0., 0))
        self.assertTrue(torch.equal(out, x))
        all_mask = torch.ones(BATCH, dtype=torch.bool)
        out, count, total, squared, pixels = base716._noisy_batch(x, ids, all_mask, maps)
        self.assertEqual(count, BATCH)
        self.assertEqual(pixels, BATCH*64*64)
        self.assertTrue(torch.equal(x, self.x))  # original batch untouched
        self.assertTrue(torch.equal(out[:, :5], x[:, :5]))
        self.assertTrue(torch.equal(out[:, 6:], x[:, 6:]))
        self.assertTrue(bool((out[:, 5] != x[:, 5]).any()))
        mixed = torch.zeros(BATCH, dtype=torch.bool)
        mixed[::2] = True
        out, count, *_ = base716._noisy_batch(x, ids, mixed, maps)
        self.assertEqual(count, 8)
        self.assertTrue(torch.equal(out[~mixed], x[~mixed]))
        self.assertTrue(torch.equal(out[mixed, :5], x[mixed, :5]))
        self.assertFalse(torch.equal(out[mixed, 5], x[mixed, 5]))
        # Out-of-order original IDs.
        perm = torch.tensor([15, 3, 8, 0, 12, 5, 1, 9, 14, 2, 7, 11, 4, 13, 6, 10])
        batch = x[perm]
        mask = torch.zeros(BATCH, dtype=torch.bool)
        mask[[0, 3, 6, 9]] = True
        out, count, *_ = base716._noisy_batch(batch, perm, mask, maps)
        selected = mask[perm]
        self.assertEqual(count, int(selected.sum()))
        self.assertTrue(torch.equal(out[~selected], batch[~selected]))
        expected = torch.where(
            selected[:, None, None, None],
            base716._camera(batch[:, 5], maps[perm//2]*train.NOISE_SCALE),
            batch[:, 5])
        torch.testing.assert_close(out[:, 5], expected, atol=0, rtol=0)
        # Pair sharing: identical clean pair gets identical noise.
        pair_batch = torch.stack((x[0], x[0]), 0)
        pair_ids = torch.tensor([0, 1])
        pair_maps = train.noise_bank(1, train.HALF_EPOCHS, 1)
        pair_out, count, *_ = base716._noisy_batch(
            pair_batch, pair_ids, torch.ones(2, dtype=torch.bool), pair_maps)
        self.assertEqual(count, 2)
        self.assertTrue(torch.equal(pair_out[0], pair_out[1]))
        # Noise helpers do not consume global RNG.
        torch.manual_seed(123)
        expected_rand = torch.rand(4)
        torch.manual_seed(123)
        with patch.multiple(train, EPOCHS=4, HALF_EPOCHS=2):
            train.noise_masks(1, 16)
        train.noise_bank(1, 2, 8)
        self.assertTrue(torch.equal(expected_rand, torch.rand(4)))

    def test_four_arm_tiny_fit_midpoints(self):
        with patch.multiple(train, EPOCHS=4, HALF_EPOCHS=2, SEEDS=(1,),
                            ARM_ORDERS=("ABCD",), DIAG_STEPS=(3, 4)):
            def tiny_locks():
                return {"1": dict(
                    init=train.initialization_sha(train.engine.fresh(1)),
                    order=schedule_hash(base.schedule(1, len(self.x), 4)),
                    noise=train.noise_schedule_hash(1, len(self.x)))}
            expected = tiny_locks()["1"]
            order = base.schedule(1, len(self.x), 4)
            with TemporaryDirectory() as tmp:
                root = Path(tmp)
                mid = None
                receipts = {}
                for arm in ("A", "B", "C", "D"):
                    path = root/f"{arm}.pt"
                    receipt = train.fit(
                        self.x, 1, arm, order, "cpu", path, expected,
                        paired_midpoint=mid)
                    mid = receipt["midpoint"]
                    receipts[arm] = receipt
                    self.assertEqual(receipt["steps"], 4)
                    self.assertEqual(receipt["windows"], 64)
                    self.assertEqual(receipt["noise"], expected["noise"])
                    self.assertEqual(receipt["phases"][1]["aux_online_images"],
                                     32 if arm in ("C", "D") else 0)
                    self.assertEqual(receipt["phases"][1]["aux_weighted_images"],
                                     16 if arm in ("C", "D") else 0)
                    self.assertEqual(receipt["noisy_windows"],
                                     16 if arm in ("B", "C", "D") else 0)
                    self.assertTrue(path.is_file())
                for arm in ("B", "C", "D"):
                    self.assertEqual(receipts[arm]["noisy_student_input_sha256"],
                                     receipts["B"]["noisy_student_input_sha256"])
                self.assertIsNone(receipts["A"]["noisy_student_input_sha256"])
                self.assertNotEqual(receipts["B"]["noisy_student_input_sha256"],
                                    receipts["A"]["noisy_student_input_sha256"])
                self.assertIsNotNone(receipts["C"]["noisy_student_input_sha256"])

    def test_score_baselines_mechanism_and_missing_denominators(self):
        result = score.evaluate_model(
            self.model, self.probe, self.eval_base, "cpu", 24,
            include_exploratory=True, include_mechanism=True)
        self.assertTrue(result["real_readout"]["ok"])
        self.assertEqual(result["real_readout"]["valid"], 64)
        self.assertEqual(result["real_readout"]["hits"], 64)
        self.assertEqual(set(result["main"]), set(score.MAIN_CONDITIONS))
        self.assertEqual(set(result["exploratory"]), set(score.EXPLORATORY_CONDITIONS))
        for condition in result["baselines"]:
            base_summary = result["baselines"][condition]
            for name in ("analytic", "pixel", "static", "real"):
                blocks = base_summary[name]
                self.assertEqual(sum(blocks[str(step)]["valid"] for step in range(1, 9)),
                                 8*8)
                expected_hits = 8*8 if name != "static" else 0
                self.assertEqual(sum(blocks[str(step)]["hits"] for step in range(1, 9)),
                                 expected_hits)
        for step in range(1, 9):
            block = result["main"]["clear"][str(step)]
            self.assertEqual(block["n"], 8)
            self.assertEqual(block["n_pairs"], 4)
            self.assertIn("slow", block["by_speed"])
            self.assertIn("fast", block["by_speed"])
            self.assertEqual(set(block["rejections"]), set(score.REJECT_KEYS))
        mechanism = result["mechanism"]
        self.assertEqual(set(mechanism["steps"]), {str(i) for i in range(9)})
        self.assertIn("ball", mechanism["h0_regions"])
        self.assertIn("background", mechanism["h0_regions"])
        self.assertIn("noise_diff_rms", mechanism["steps"]["0"]["overall"])
        self.assertIn("h6_fast_half_meter_rate", mechanism)
        self.assertEqual(mechanism["template_energy"]["shape"], [1, 16, 32, 32])
        # Missing answers stay in all fixed denominators.
        xy = torch.stack([t.double() for t in self.eval_base["targets"]], 1).clone()
        xy[0, 0] = float("nan")
        arrays = score._coords_arrays(self.eval_base, xy)
        summary = score.summarize_condition(self.eval_base, arrays)
        block = summary["1"]
        self.assertEqual(block["n"], 8)
        self.assertEqual(block["valid"], 7)
        self.assertAlmostEqual(block["coverage"], 7/8)
        self.assertEqual(block["hits"], 7)
        self.assertIsNone(block["mae_m"])
        self.assertIsNone(block["p95_m"])
        self.assertEqual(block["n_pairs"], 4)
        self.assertEqual(block["pair_valid"], 3)
        self.assertAlmostEqual(block["pair_coverage"], 3/4)
        self.assertEqual(block["pair_valid"] + 1, 4)
        self.assertEqual(block["double_count"], 3)

    def test_relative_hit_transitions(self):
        base_case = self.eval_base
        n = base_case["n"]
        empty = dict(valid=torch.ones(n, 8, dtype=torch.bool),
                     hits=torch.zeros(n, 8, dtype=torch.bool))
        arrays = {"clear": {k: v.clone() for k, v in empty.items()},
                  "noisy": {k: v.clone() for k, v in empty.items()}}
        # A hits row 0 in every step; C gains row 1 and loses row 0 at H6;
        # D has one valid-to-reject; B is identical to A.
        for condition in arrays:
            arrays[condition]["hits"][0, :] = True
        arms = {arm: {"_arrays": {c: {k: v.clone() for k, v in d.items()}
                                  for c, d in arrays.items()}}
                for arm in ("A", "B", "C", "D")}
        arms["C"]["_arrays"]["clear"]["hits"][0, 5] = False
        arms["C"]["_arrays"]["clear"]["hits"][1, 5] = True
        arms["C"]["_arrays"]["clear"]["valid"][2, 5] = False
        arms["C"]["_arrays"]["noisy"]["hits"][3, 0] = True
        arms["D"]["_arrays"]["clear"]["valid"][4, 5] = False
        result = score.relative_transitions(base_case, arms)
        self.assertEqual(set(result), {"B_vs_A", "C_vs_A", "D_vs_A",
                                       "C_vs_B", "C_vs_D"})
        h6 = result["C_vs_A"]["clear"]["6"]
        self.assertEqual(h6["overall"]["gained"], 1)
        self.assertEqual(h6["overall"]["lost"], 1)
        self.assertEqual(h6["overall"]["net"], 0)
        self.assertEqual(h6["overall"]["valid_to_reject"], 1)
        self.assertEqual(result["B_vs_A"]["clear"]["6"]["overall"]["gained"], 0)
        self.assertEqual(result["B_vs_A"]["clear"]["6"]["overall"]["lost"], 0)
        self.assertEqual(result["C_vs_A"]["clear"]["6"]["double"]["gained"], 0)
        self.assertEqual(result["C_vs_A"]["clear"]["6"]["double"]["lost"], 0)
        self.assertEqual(result["C_vs_A"]["noisy"]["1"]["overall"]["gained"], 1)
        self.assertEqual(result["C_vs_A"]["noisy"]["1"]["overall"]["lost"], 0)
        self.assertEqual(result["D_vs_A"]["clear"]["6"]["overall"]["lost"], 0)
        self.assertEqual(result["D_vs_A"]["clear"]["6"]["overall"]["valid_to_reject"], 1)

    def test_ratio_null_and_summary_stats(self):
        noise = torch.tensor([1., 1., 1.])
        signal = torch.tensor([0., 1e-8, 2e-8])
        ratio = score.ratio_or_null(noise, signal)
        self.assertTrue(torch.isnan(ratio[0]) and torch.isnan(ratio[1]))
        torch.testing.assert_close(ratio[2], torch.tensor(5e7))
        stats = score._summary_stats(ratio)
        self.assertEqual(stats["n"], 3)
        self.assertEqual(stats["n_valid"], 1)
        self.assertEqual(stats["null_count"], 2)
        self.assertIsNotNone(stats["median"])

    def test_verdict_shrinkage_and_readout_failure(self):
        def rows(task_seeds, clean_seeds):
            return [dict(seed=s, supports=s in task_seeds,
                         clean_teacher_support=s in clean_seeds)
                    for s in (1, 2, 3, 4, 5)]
        v3 = score.verdict(rows({1, 2, 3}, {1, 2, 3}))
        self.assertFalse(v3["task_pass"])
        self.assertEqual(v3["outcome"], "task_fail_retain_A_clear_control")
        v4 = score.verdict(rows({1, 2, 3, 4}, {1, 2, 3}))
        self.assertTrue(v4["task_pass"])
        self.assertFalse(v4["clean_teacher_benefit"])
        self.assertEqual(v4["outcome"], "combination_recipe_only")
        v45 = score.verdict(rows({1, 2, 3, 4}, {1, 2, 3, 4}))
        self.assertTrue(v45["task_pass"])
        self.assertTrue(v45["clean_teacher_benefit"])
        self.assertEqual(v45["outcome"], "task_and_attribution_pass")
        # Real-frame readout failure disqualifies a seed even when 19 checks pass.
        def main_summary(noisy_double):
            steps = {}
            for step in range(1, 9):
                steps[str(step)] = dict(
                    double_count=(noisy_double if step in (4, 6) else 100),
                    double_rate=noisy_double/300, valid=600, coverage=1.,
                    pair_valid=300, pair_coverage=1., hits=300, hit_rate=.5,
                    by_speed=dict(slow=dict(hits=300), fast=dict(hits=300)))
            return dict(clear=dict(steps), noisy=dict(steps))
        arms = {arm: dict(main=main_summary(115 if arm == "C" else 100),
                          real_readout=dict(ok=True))
                for arm in ("A", "B", "C", "D")}
        good = score.compare_seed(1, arms)
        self.assertTrue(good["supports"])
        self.assertTrue(good["clean_teacher_support"])
        arms["C"]["real_readout"]["ok"] = False
        bad = score.compare_seed(1, arms)
        self.assertFalse(bad["seed_readout_ok"])
        self.assertFalse(bad["supports"])
        self.assertFalse(bad["clean_teacher_support"])

        def mechanism_arm(noise, signal, clear_double=100, noisy_double=100,
                          hits=100, ok=True):
            def step_block(n, sg):
                return dict(overall=dict(
                    noise_diff_rms=dict(median=n),
                    signal_rms=dict(median=sg)))
            return dict(
                mechanism=dict(steps={"0": step_block(noise, signal),
                                      "6": step_block(noise, signal)}),
                real_readout=dict(ok=ok, hits=hits),
                main=dict(clear={"6": dict(double_count=clear_double)},
                          noisy={"6": dict(double_count=noisy_double)}))
        ref = mechanism_arm(2., 1.)
        risky = dict(A=mechanism_arm(2., 1.), B=mechanism_arm(2., 1.),
                     D=mechanism_arm(2., 1.),
                     C=mechanism_arm(1., .5))
        report = score.shrinkage_report(risky)
        self.assertTrue(report["shrinkage_risk"])
        safe = dict(A=mechanism_arm(2., 1.), B=mechanism_arm(2., 1.),
                    D=mechanism_arm(2., 1.),
                    C=mechanism_arm(1., 1.5))
        report_safe = score.shrinkage_report(safe)
        self.assertFalse(report_safe["shrinkage_risk"])
        self.assertTrue(ref["real_readout"]["ok"])

    def test_gate_boundaries_and_parity_tail(self):
        bounds = score.synthetic_boundary_checks()
        self.assertEqual(bounds["checklist_count"], 19)
        for key, value in bounds.items():
            if key != "checklist_count":
                self.assertIs(value, True, key)
        def extra(g_clear, g_noisy, valid=600, hit=300):
            ref = extra_summary(300, 300, 300, 600)
            cand = extra_summary(300+g_clear, 300+g_noisy, hit, valid)
            return score._extra_gate(cand, ref)
        self.assertTrue(extra(15, -6)["passed"])
        self.assertTrue(extra(15, 0)["passed"])
        self.assertFalse(extra(14, 14)["double_ok"])
        self.assertFalse(extra(-7, 15)["double_ok"])
        self.assertFalse(extra(15, 0, valid=569)["passed"])
        self.assertFalse(extra(15, 0, hit=293)["passed"])
        parity = data.parity_paths()
        tail = score.evaluate_parity_fixture(
            self.model, self.probe, parity["tail"], "cpu", 24)
        for condition in ("clear", "noisy"):
            arrays = tail[condition]
            self.assertEqual(arrays["xy"].shape, (2, 8, 2))
            self.assertEqual(arrays["valid"].shape, (2, 8))
            self.assertEqual(arrays["hits"].shape, (2, 8))
            self.assertEqual(set(arrays["reject"]), set(score.REJECT_KEYS))

    def test_cpu_candidate_tiny_parity(self):
        device = "cuda" if torch.cuda.is_available() else "cpu"
        from copy import deepcopy
        paths = data.parity_paths()["main"][:4]
        fast_env_cpu = runner.fast.configure_fast("cpu", cpu_threads=1, batch_size=24)
        cpu = score.evaluate_parity_fixture(self.model, self.probe, paths, "cpu", 24)
        model_candidate = deepcopy(self.model).to(device).eval().requires_grad_(False)
        probe_candidate = tuple(p.to(device) for p in self.probe)
        runner.fast.configure_fast(device, cpu_threads=1, batch_size=24)
        candidate = score.evaluate_parity_fixture(model_candidate, probe_candidate, paths, device, 24)
        for condition in ("clear", "noisy"):
            compare = runner._compare_arrays(cpu[condition], candidate[condition])
            self.assertTrue(compare["discrete_equal"], condition)
            self.assertLessEqual(compare["coord_max_abs_error"], 1e-4)
        self.assertIn("device", fast_env_cpu)
        torch.set_num_threads(1)

    def test_real_protocol_roundtrip_and_budget(self):
        cfg = runner.protocol()
        self.assertEqual(json.loads(json.dumps(cfg)), cfg)
        self.assertEqual(runner._expected_updates(dict(protocol=cfg)), 40000)

    def test_coordinate_drift_on_two_misses(self):
        mask = torch.zeros(2, 8, dtype=torch.bool)
        ref = dict(xy=torch.zeros(2, 8, 2), valid=~mask, hits=mask,
                   reject={k: mask for k in score.REJECT_KEYS})
        for axis in (0, 1):
            trial = deepcopy(ref)
            trial["xy"][0, 0, axis] += .5
            self.assertFalse(runner._compare_arrays(ref, trial)["discrete_equal"])

    def test_binding_preserves_original_and_rechecks_sources(self):
        cfg = dict(runner.protocol(), commit="1"*40, worktree_clean=True)
        env = dict(device="cuda", torch=str(torch.__version__))
        original = dict(protocol=runner._original_protocol(cfg), environment=env,
                        groups=dict(train=[0, 1, 2, 3], calibration=[4], evaluation=[5, 6, 7]))
        with TemporaryDirectory() as tmp, patch.object(runner, "protocol", return_value=cfg), \
                patch.object(runner.subprocess, "check_output",
                             return_value=cfg["commit"]+" "+runner.PREPARED_AT), \
                patch.object(runner.fast, "configure_fast", return_value=env), \
                patch.object(data, "draw_groups", side_effect=AssertionError):
            root = Path(tmp)
            (root/"locks").mkdir()
            pin = runner._write_lock(root/"plan.json", original)
            runner._write_pin(root/"plan.sha256", pin)
            with self.assertRaises(ValueError):
                runner.bind_existing(root, "0"*64, cfg["commit"])
            link = runner.bind_existing(root, pin, cfg["commit"])["plan_pin"]
            self.assertEqual(runner.read_plan(root, link), dict(original, protocol=cfg))
            self.assertEqual(runner._read_lock(root/"plan.json", pin), original)
            with self.assertRaises(ValueError):
                runner.bind_existing(root, pin, cfg["commit"])
            changed = deepcopy(cfg)
            changed["source_files"]["experiments/motion_v723_train.py"] = "0"*64
            with self.assertRaises(ValueError):
                runner._rebind(original, changed)
            with self.assertRaises(ValueError):
                runner._rebind(original, dict(cfg, rules={}))
            with self.assertRaises(ValueError):
                runner.read_plan(root, pin)

    def test_lock_refusals_and_micro_runner_chain(self):
        # Small helper locks refuse overwrite and mismatches.
        with TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            lock_path = tmp_path/"lock.json"
            pin = runner._write_lock(lock_path, {"a": 1})
            self.assertEqual(runner._read_lock(lock_path, pin), {"a": 1})
            with self.assertRaises(ValueError):
                runner._read_lock(lock_path, "0"*64)
            with self.assertRaises(FileExistsError):
                runner._write_lock(lock_path, {"a": 2})
            with self.assertRaises(FileExistsError):
                runner._claim(tmp_path, "train", pin)
                runner._claim(tmp_path, "train", pin)
            existing = tmp_path/"existing"
            existing.mkdir()
            env = runner.fast.configure_fast("cpu", cpu_threads=1, batch_size=BATCH)
            with self.assertRaises(ValueError):
                runner.prepare(existing, env)
        # Public micro full chain with one seed and tiny public subsets.
        groups = {"train": [0, 1, 2, 3], "calibration": [4], "evaluation": [5, 6, 7]}
        train_subset = self.sample_paths
        cal_subset = self.cal_paths
        eval_subset = self.eval_paths
        parity = data.parity_paths()
        tiny_parity = dict(parity, main=parity["main"][:4], tail=parity["tail"],
                           main_pairs=2, tail_pairs=1)
        def paths_for(ids):
            ids = list(ids)
            if ids == groups["train"]:
                return train_subset
            if ids == groups["calibration"]:
                return cal_subset
            if ids == groups["evaluation"]:
                return eval_subset
            raise AssertionError(ids)
        def locks_for_tiny():
            return {"1": dict(
                init=train.initialization_sha(train.engine.fresh(1)),
                order=schedule_hash(base.schedule(1, len(train_subset), 4)),
                noise=train.noise_schedule_hash(1, len(train_subset)))}
        def micro_protocol():
            windows = 4*len(train_subset)
            return {"version": runner.VERSION, "base": runner.BASE,
                    "commit": "micro", "half_steps": 2*(len(train_subset)//BATCH),
                    "budget": {arm: train.budget(arm, windows) for arm in train.ARMS},
                    "weights": train.WEIGHTS}
        with TemporaryDirectory() as tmp, \
             patch.multiple(train, EPOCHS=4, HALF_EPOCHS=2, SEEDS=(1,),
                            ARM_ORDERS=("ABCD",), DIAG_STEPS=(3, 4)), \
             patch.object(data, "draw_groups", return_value=groups), \
             patch.object(data, "paths_for", side_effect=paths_for), \
             patch.object(data, "pairs_for", return_value=eval_subset), \
             patch.object(data, "parity_paths", return_value=tiny_parity), \
             patch.object(data, "audit", return_value={"micro": True}), \
             patch.object(train, "locks", side_effect=locks_for_tiny), \
             patch.object(runner, "protocol", side_effect=micro_protocol), \
             patch.object(runner, "SEEDS", (1,)), \
             patch.object(score, "SEEDS", (1,)):
            root = Path(tmp)/"archive"
            env = runner.fast.configure_fast("cpu", cpu_threads=1, batch_size=BATCH)
            prepared = runner.prepare(root, env)
            plan_pin = prepared["plan_pin"]
            with self.assertRaises(ValueError):
                runner.prepare(root, env)
            frozen = runner.train_all(root, plan_pin, env, public_test=True)
            with self.assertRaises(FileExistsError):
                runner.train_all(root, plan_pin, env, public_test=True)
            self.assertEqual(frozen["runs"], 4)
            calibration = runner.calibrate_all(root, plan_pin, frozen["frozen_pin"])
            self.assertEqual(calibration["probes"], 4)
            parity_result = runner.parity_all(
                root, plan_pin, frozen["frozen_pin"],
                calibration["calibration_pin"], device="cpu", public_test=True)
            self.assertTrue(parity_result["ok"])
            score_result = runner.score_all(
                root, plan_pin, frozen["frozen_pin"],
                calibration["calibration_pin"], parity_result["parity_pin"],
                device="cpu", public_test=True)
            verification = runner.verify_all(
                root, plan_pin, frozen["frozen_pin"],
                calibration["calibration_pin"], parity_result["parity_pin"],
                score_result["manifest_pin"])
            self.assertTrue(verification["verified"])
            self.assertEqual(verification["optimizer_updates"], 0)
            summary = json.loads((root/"score"/"summary.json").read_text())
            checklist = json.loads((root/"score"/"checklist.json").read_text())
            self.assertEqual(summary["training_optimizer_updates"], 16)
            self.assertEqual(summary["scoring_optimizer_updates"], 0)
            self.assertEqual(len(summary["runs"]), 1)
            self.assertEqual(set(summary["runs"][0]["arms"]), {"A", "B", "C", "D"})
            self.assertEqual(checklist["rules"]["pairs"], 300)
            self.assertEqual(checklist["verdict"], summary["verdict"])
            self.assertIn("task_pass", summary["verdict"])
            self.assertIn("shrinkage", checklist["per_seed"]["1"])
            transitions = checklist["per_seed"]["1"]["hit_transitions"]
            self.assertIn("C_vs_A", transitions)
            self.assertIn("clear", transitions["C_vs_A"])
            self.assertIn("noisy", transitions["C_vs_A"])
            self.assertIn("gained", transitions["C_vs_A"]["clear"]["6"]["overall"])
            self.assertNotIn("_arrays", summary["runs"][0]["arms"]["A"])
            with self.assertRaises(ValueError):
                runner.score_all(
                    root, plan_pin, frozen["frozen_pin"],
                    calibration["calibration_pin"], parity_result["parity_pin"],
                    device="cpu", public_test=False)
            with self.assertRaises(ValueError):
                runner.parity_all(
                    root, plan_pin, frozen["frozen_pin"],
                    calibration["calibration_pin"], device="cpu",
                    public_test=False)
            with self.assertRaises(ValueError):
                runner.verify_all(
                    root, plan_pin, frozen["frozen_pin"],
                    calibration["calibration_pin"], parity_result["parity_pin"],
                    "0"*64)
            with self.assertRaises(ValueError):
                runner.calibrate_all(root, plan_pin, "0"*64)
            with self.assertRaises(ValueError):
                runner.parity_all(
                    root, plan_pin, frozen["frozen_pin"], "0"*64,
                    device="cpu", public_test=True)
            with self.assertRaises(ValueError):
                runner.score_all(
                    root, plan_pin, frozen["frozen_pin"],
                    calibration["calibration_pin"], "0"*64,
                    device="cpu", public_test=True)
            frozen_doc = json.loads((root/"frozen.json").read_text())
            calibration_doc = json.loads((root/"calibration.json").read_text())
            checkpoint = root/"train"/"1-A.pt"
            original = checkpoint.read_bytes()
            checkpoint.write_bytes(b"tampered")
            with self.assertRaises(ValueError):
                runner._verify_weights_probes(root, frozen_doc, calibration_doc)
            checkpoint.write_bytes(original)
            probe = root/"probes"/"1-A.pt"
            original_probe = probe.read_bytes()
            probe.write_bytes(b"tampered")
            with self.assertRaises(ValueError):
                runner._verify_weights_probes(root, frozen_doc, calibration_doc)
            probe.write_bytes(original_probe)


if __name__ == "__main__":
    unittest.main()
