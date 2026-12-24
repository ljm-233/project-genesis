# SPDX-FileCopyrightText: 2026 ljm-233
# SPDX-License-Identifier: AGPL-3.0-only
"""Public CPU/CUDA regressions for V7.4.1; no private archive/weights."""
from copy import deepcopy
import json
from pathlib import Path
import shutil
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

try:
    import torch
except ModuleNotFoundError as exc:
    if exc.name != "torch":
        raise
    raise unittest.SkipTest("optional PyTorch not installed") from exc

from experiments import motion_v2_data as base_data
from experiments import motion_v740_data as d740
from experiments import motion_v741 as core
from experiments import motion_v741_run as runner
from experiments import motion_v740_data as data
from experiments import motion_v740_train as tr740
from experiments import two_frame_motion as v1
from experiments.motion_v2_data import require

V740_VERSION = "genesis-motion-v7.4.0"


def _probe_tuple():
    return (torch.zeros(1, 12, 32, 32),
            torch.ones(16, 12, 5, 5))


def _write_json(path, obj):
    path.parent.mkdir(parents=True, exist_ok=True)
    raw = (json.dumps(obj, indent=2, allow_nan=False) + "\n").encode()
    path.write_bytes(raw)
    return v1.digest(path)


def _write_old_root(root):
    local = root / "local"
    (local / "train").mkdir(parents=True)
    (local / "probes").mkdir(parents=True)
    receipts, entries = [], []
    probe = _probe_tuple()
    for seed in core.SEEDS:
        init = tr740.initialization_sha(tr740.fresh(seed))
        arm_entries = {}
        for arm in core.TRAINED_ARMS:
            model = tr740.fresh(seed)
            mpath = local / "train" / f"{seed}-{arm}.pt"
            torch.save(model.state_dict(), mpath)
            weights = v1.digest(mpath)
            ppath = local / "probes" / f"{seed}-{arm}.pt"
            torch.save(probe, ppath)
            pdig = v1.digest(ppath)
            if arm == "A":
                logs = []
            else:
                logs = []
                parts = [1.0] * 8
                pre, tail = core._history_losses(parts)
                for step in (1001, 1501, 2000):
                    logs.append(dict(
                        step=step, prefix_norm=2.0, tail_norm=1.0,
                        ratio=0.5, cosine=0.5, null_ratio=False,
                        null_cos=False, prefix_loss=pre, tail_loss=tail,
                        parts=parts,
                    ))
            receipts.append(dict(
                seed=seed, arm=arm, init=init, weights=weights,
                gradient_logs=logs,
            ))
            arm_entries[arm] = dict(
                seed=seed, arm=arm, weights=weights, probe=pdig)
        for arm in core.TRAINED_ARMS:
            entries.append(arm_entries[arm])
    plan_pin = "p" * 64
    train_pin = _write_json(root / "train.json", dict(
        version=V740_VERSION, plan_pin=plan_pin, receipts=receipts))
    cal_pin = _write_json(root / "calibration.json", dict(
        version=V740_VERSION, plan_pin=plan_pin, train_pin=train_pin,
        entries=entries))
    summary = dict(
        version=V740_VERSION, commit=runner.BASE,
        plan_pin=plan_pin, train_pin=train_pin,
        calibration_pin=cal_pin, optimizer_updates=0,
        training_permission=False,
        decision=dict(decision_label="unresolved", follow_up=False),
    )
    old_pin = _write_json(root / "summary.json", summary)
    return old_pin


def _counts(**over):
    counts = dict(
        true_readout=dict(
            total=2560, valid=2560, hits=2560, all_valid=True,
            all_hit=True, ok=True,
            rejections={k: 0 for k in runner.s740.REJECT_KEYS}),
        F0=256, R7=256, F7=256, X7=256, Z7=0,
        W_size=32, W_states=dict(hit=224, valid_miss=32, reject=0),
        H7_states=dict(hit=256, valid_miss=0, reject=0),
        F7_W=32, X7_W=32, W_F7_X7=[[0, 0], [0, 32]],
        by_state_speed={}, step_states=dict(hit=256, valid_miss=0,
                                            reject=0),
        step_motion=dict(
            n=256, both_valid=256, correct=256, wrong=0, missing=0,
            missing_not_static=True, mae_m=0.0, p95_m=0.0),
        W_joint=[], transfer_ok=True, transfer_gap=False,
    )
    counts.update(over)
    control_ok = bool(
        core._readout_ok(counts["true_readout"])
        and counts["F0"] >= core.MIN_F0_R7
        and counts["R7"] >= core.MIN_F0_R7
        and counts["Z7"] <= core.MAX_Z7)
    counts["transfer_ok"] = bool(
        control_ok and counts["W_size"] >= core.MIN_W
        and 4 * counts["X7_W"] >= 3 * counts["W_size"])
    counts["transfer_gap"] = bool(
        control_ok and counts["W_size"] >= core.MIN_W
        and 10 * (counts["F7_W"] - counts["X7_W"]) >= counts["W_size"])
    return counts


class VisualContractV741(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        old_threads = torch.get_num_threads()
        cls.addClassCleanup(torch.set_num_threads, old_threads)
        torch.set_num_threads(1)
        cls.audit = core.geometry_audit()
        cls.cal_base = core.make_base(core.cal_paths())
        cls.eval_base = core.make_base(core.eval_paths())
        cls.model = tr740.fresh(1).eval().requires_grad_(False)
        cls.probe = runner._public_probe(cls.model)
        cls.mini_base = core.make_base(core.eval_paths()[:16],
                                       strict_n=False)

    def test_geometry_baselines_and_actual_self_test(self):
        self.assertEqual(self.audit["unique_frames"], 1344)
        self.assertEqual(self.audit["old_frame_overlap"], 336)
        self.assertEqual(self.audit["old_six_prefix_overlap"], 0)
        self.assertEqual(self.audit["unique_prefixes"], 512)
        self.assertEqual(self.audit["cal_ordered_hash"], core.CAL_HASH)
        self.assertEqual(self.audit["eval_ordered_hash"], core.EVAL_HASH)
        for base in (self.cal_base, self.eval_base):
            self.assertTrue(core.baseline_checks(base)["ok"])
        result = runner.self_test()
        self.assertTrue(result["all_synthetic_ok"])
        for value in result["synthetic"].values():
            self.assertIsInstance(value, bool)
            self.assertTrue(value)
        self.assertEqual(result["optimizer_updates"], 0)
        self.assertTrue(all(result["lock_chain"].values()))

    def test_time_offset_and_time_match_controls(self):
        torch.manual_seed(741)
        n = 8
        truth = torch.randn(n, core.HORIZON, 16, 32, 32,
                            dtype=torch.float64)
        last = truth[:, 0].clone()
        pred = truth.clone()
        perfect = core.time_match_summary(pred, truth, last)
        self.assertEqual(perfect["raw4"]["tie_count"], 0)
        self.assertEqual(perfect["raw4"]["offset_counts"].get("0"),
                         n * core.HORIZON)
        self.assertLess(perfect["learned12"]["correct_mse_mean"], 1e-12)
        shifted = pred.clone()
        shifted[:, :-1] = truth[:, 1:]
        shifted[:, -1] = truth[:, -1]
        result = core.time_match_summary(shifted, truth, last)
        self.assertTrue(any(int(k) == 1 and v > 0
                            for k, v in result["raw4"]["offset_counts"].items()))
        zero = torch.zeros_like(truth)
        controls = core.time_match_summary(zero, zero, torch.zeros_like(last))
        self.assertTrue(controls["controls"]["raw4"]
                        ["truth_indistinguishable"])
        self.assertEqual(controls["raw4"]["correct_tied_count"],
                         n * core.HORIZON)

    def test_future_independence_r_causality_and_probe_freeze(self):
        altered1 = dict(self.mini_base)
        altered1["future"] = self.mini_base["future"].clone()
        altered1["future"][:, 0] = 1.0 - altered1["future"][:, 0]
        base_ext = core.extract_model(
            self.model, self.mini_base, batch_size=16,
            readout_probe=self.probe)
        alt1 = core.extract_model(
            self.model, altered1, batch_size=16, readout_probe=self.probe)
        for t in core.TIMES:
            self.assertTrue(torch.equal(
                base_ext["features"]["F"][t], alt1["features"]["F"][t]))
            self.assertTrue(torch.equal(
                base_ext["features"]["R"][0],
                alt1["features"]["R"][0]))
            if t >= 1:
                self.assertFalse(torch.equal(
                    base_ext["features"]["R"][t],
                    alt1["features"]["R"][t]))
        y = core.one_hot(self.mini_base["labels"])
        probe = core.fit_ridge(base_ext["features"]["F"][7], y, "F")
        self.assertTrue(torch.equal(
            core.apply_ridge(probe, base_ext["features"]["F"][7])["scores"],
            core.apply_ridge(probe, alt1["features"]["F"][7])["scores"]))
        # Changing true x_(t+1) must not change R's state through t.
        altered2 = dict(self.mini_base)
        altered2["future"] = self.mini_base["future"].clone()
        altered2["future"][:, 1] = 1.0 - altered2["future"][:, 1]
        alt2 = core.extract_model(
            self.model, altered2, batch_size=16, readout_probe=self.probe)
        for t in (0, 1):
            self.assertTrue(torch.equal(
                base_ext["features"]["R"][t], alt2["features"]["R"][t]))
        self.assertFalse(torch.equal(
            base_ext["features"]["R"][2], alt2["features"]["R"][2]))
        # Probe evaluation on EVAL does not refit or mutate probe.
        before = core._probe_sha(probe)
        _ = core.evaluate_probe(probe, alt2["features"]["F"][7],
                                self.mini_base["labels"])
        self.assertEqual(core._probe_sha(probe), before)

    def test_pairs_original_ids_and_shuffle_restore(self):
        paths = self.eval_base["paths"]
        pairs = data.pairs_for(len(paths))
        data.verify_pairs(paths, pairs["S"], "S")
        data.verify_pairs(paths, pairs["O"], "O")
        for left, right in pairs["S"][:16]:
            self.assertEqual(paths[left][5], paths[right][5])
        for left, right in pairs["O"][:16]:
            self.assertEqual(paths[left][5], paths[right][5])
        broken = list(paths)
        p0 = broken[0]
        broken[0] = p0[1:] + (p0[-1],)
        with self.assertRaises(ValueError):
            data.verify_pairs(broken, pairs["S"], "S")
        # row permutation preserves confusion counts and probe digest
        x = torch.randn(16, 152, dtype=torch.float64)
        y = core.one_hot(torch.arange(16) % 8)
        probe = core.fit_ridge(x, y, "F")
        perm = torch.tensor([15 - i for i in range(16)])
        pred_a, metrics_a = core.evaluate_probe(probe, x, torch.arange(16) % 8)
        pred_b, metrics_b = core.evaluate_probe(
            probe, x[perm], (torch.arange(16) % 8)[perm])
        self.assertEqual(metrics_a["confusion"], metrics_b["confusion"])
        with self.assertRaises(RuntimeError):
            with runner._cpu_single_thread(6):
                raise RuntimeError("expected")
        self.assertEqual(torch.get_num_threads(), 6)

    def test_ties_zero_std_transfer_freeze_and_save_load(self):
        zero = torch.zeros(8, 152, dtype=torch.float64)
        ties = core.fit_ridge(
            zero, core.one_hot(torch.arange(8)), "F")
        self.assertTrue(ties["constant"])
        res = core.apply_ridge(ties, torch.zeros(3, 152, dtype=torch.float64))
        self.assertEqual(res["tie_count"], 3)
        self.assertTrue(torch.equal(res["pred"], torch.zeros(3, dtype=torch.long)))
        const_x = torch.linspace(-1, 1, 152, dtype=torch.float64).unsqueeze(0).expand(
            8, 152).clone()
        const_probe = core.fit_ridge(
            const_x, core.one_hot(torch.arange(8)), "F")
        self.assertTrue(const_probe["constant"])
        with self.assertRaises(ValueError):
            core.fit_ridge(const_x.float(),
                           core.one_hot(torch.arange(8)), "F")
        # transfer uses the source probe's stored normalization
        torch.manual_seed(7)
        x = torch.randn(32, 152, dtype=torch.float64)
        y = core.one_hot(torch.arange(32) % 8)
        source_probe = core.fit_ridge(x, y, "R")
        x2 = torch.randn(5, 152, dtype=torch.float64)
        got = core.apply_ridge(source_probe, x2)
        keep = source_probe["keep"]
        manual = ((x2[:, keep] - source_probe["mean"][keep])
                  / source_probe["std"][keep]) @ source_probe["weight"] \
            + source_probe["target_mean"]
        torch.testing.assert_close(got["scores"], manual, rtol=0, atol=0)
        # calibration freeze: fit does not hold input references
        original_sha = core._probe_sha(source_probe)
        x_before = x.clone()
        x[:, :] = 0.0
        self.assertEqual(core._probe_sha(source_probe), original_sha)
        with TemporaryDirectory() as td:
            path = Path(td) / "probe.pt"
            probes = {}
            for t in core.TIMES:
                probes[str(t)] = {}
                for source in core.SOURCES:
                    item = deepcopy(source_probe)
                    item["source"] = source
                    probes[str(t)][source] = item
            bad = deepcopy(probes)
            bad["0"]["F"]["source"] = "R"
            with self.assertRaises(ValueError):
                core.validate_probe_slots(bad)
            digest = core.save_probes(path, probes)
            loaded = core.load_probes(path, digest)
            self.assertEqual(core._probe_sha(loaded["7"]["R"]), original_sha)
            path.chmod(0o600)
            path.write_bytes(path.read_bytes() + b"x")
            with self.assertRaises(ValueError):
                core.load_probes(path, digest)
        # dispersion constant rank and zero trace
        d = core.dispersion(torch.zeros(256, 8, dtype=torch.float64), [])
        self.assertTrue(d["constant"])
        self.assertIsNone(d["effective_rank"])
        self.assertEqual(d["trace"], 0.0)
        rank_one = (torch.arange(256, dtype=torch.float64)[:, None]
                    * torch.tensor([1.0, -1.0, 2.0, 0.5],
                                   dtype=torch.float64))
        d1 = core.dispersion(rank_one, [])
        self.assertFalse(d1["constant"])
        self.assertAlmostEqual(d1["effective_rank"], 1.0, places=10)

    def test_full_cut_branch_and_zero_gradient(self):
        clip = d740.training_clips(self.mini_base["paths"]).clone()
        net = deepcopy(self.model).eval()
        for p in net.parameters():
            p.requires_grad_(True)
        obj = SimpleNamespace(target=net, variance_weight=0)
        full = tr740.loss_terms(net, obj, clip, "B", "main")
        cut = tr740.loss_terms(net, obj, clip, "C", "main")
        self.assertTrue(torch.equal(torch.stack(full["trace"]["preds"], 1),
                                    torch.stack(cut["trace"]["preds"], 1)))
        self.assertTrue(torch.equal(full["prefix_loss"], cut["prefix_loss"]))
        params = list(net.parameters())
        names = [n for n, _ in net.named_parameters()]
        gp = torch.autograd.grad(full["prefix_loss"], params,
                                 retain_graph=True, allow_unused=True)
        gc = torch.autograd.grad(cut["prefix_loss"], params,
                                 retain_graph=True, allow_unused=True)
        gf = torch.autograd.grad(full["tail_loss"], params,
                                 retain_graph=True, allow_unused=True)
        gt = torch.autograd.grad(cut["tail_loss"], params,
                                 retain_graph=True, allow_unused=True)
        for a, b in zip(gp, gc):
            if a is None or b is None:
                self.assertTrue(a is None and b is None)
            else:
                self.assertTrue(torch.equal(a, b))
        for name, f, c in zip(names, gf, gt):
            if name.startswith("learned_image."):
                self.assertTrue(f is not None
                                and bool(torch.isfinite(f).all())
                                and float(f.abs().sum()) > 0)
                self.assertTrue(c is None or float(c.abs().sum()) == 0)
            if name.startswith("transition.") or name.startswith(
                    "predict_delta."):
                self.assertTrue(f is not None and c is not None)
                self.assertGreater(float(c.abs().sum()), 0)
        self.assertTrue(all(p.grad is None for p in params))
        # zero gradient group: structural None and zero denominators
        g = core._group_metrics(
            [None, None], [None, None], [None, None], [None, None],
            {"all": [0, 1]}, [0, 1], [4, 4])
        self.assertEqual(g["p_norm"], 0.0)
        self.assertEqual(g["p_missing"], 2)
        for name in ("f", "c", "b"):
            self.assertIsNone(g[name]["ratio"])
            self.assertIsNone(g[name]["cosine"])
            self.assertIsNone(g[name]["alpha"])

    def test_extract_model_multibatch_order(self):
        paths = core.eval_paths()[:32]
        base32 = core.make_base(paths, strict_n=False)
        base1 = core.make_base(paths[:16], strict_n=False)
        base2 = core.make_base(paths[16:], strict_n=False)
        e32 = core.extract_model(
            self.model, base32, batch_size=16, readout_probe=self.probe)
        e1 = core.extract_model(
            self.model, base1, batch_size=16, readout_probe=self.probe)
        e2 = core.extract_model(
            self.model, base2, batch_size=16, readout_probe=self.probe)
        for source in core.SOURCES:
            for t in core.TIMES:
                expect = torch.cat(
                    (e1["features"][source][t],
                     e2["features"][source][t]), 0)
                self.assertTrue(torch.equal(
                    expect, e32["features"][source][t]))
        for key in ("xy", "valid", "hits"):
            self.assertTrue(torch.equal(
                torch.cat((e1["coord"][key], e2["coord"][key]), 0),
                e32["coord"][key]))
        for key in runner.s740.REJECT_KEYS:
            self.assertTrue(torch.equal(
                torch.cat((e1["coord"]["reject"][key],
                           e2["coord"]["reject"][key]), 0),
                e32["coord"]["reject"][key]))

    def test_native_v740_history_roundtrip(self):
        net = tr740.fresh(1).eval()
        clips = d740.training_clips(core.cal_paths()[:16])
        obj = SimpleNamespace(target=net, variance_weight=0)
        receipts = []
        for arm in ("B", "C"):
            output = tr740.loss_terms(net, obj, clips, arm, "main")
            log = tr740.gradient_log(net, output, 1001)
            for seed in core.SEEDS:
                receipts.append(dict(seed=seed, arm=arm, gradient_logs=[
                    dict(log, step=t) for t in tr740.LOG_STEPS]))
        receipts.extend(dict(seed=i, arm="A", gradient_logs=[])
                        for i in core.SEEDS)
        train = json.loads(json.dumps(dict(receipts=receipts)))
        records = core.validate_history_logs(train)
        runner._verify_history_records(records)
        for key in ("prefix_loss", "tail_loss"):
            bad = deepcopy(records)
            bad[0][key] += 1e-6
            with self.assertRaises(ValueError):
                runner._verify_history_records(bad)

    def test_untrained_device_and_state(self):
        init = tr740.initialization_sha(tr740.fresh(1))
        for device in (["cpu", "cuda"] if torch.cuda.is_available() else ["cpu"]):
            model = runner._initial_model(1, device, init)
            self.assertTrue(all(p.device.type == device and not p.requires_grad
                                for p in model.parameters()))
            core.extract_model(model, self.mini_base, device=device)
        with self.assertRaises(ValueError):
            runner._initial_model(1, "cpu", "0" * 64)

    def test_contraction_hidden_channels_are_joint(self):
        latent = torch.zeros(1, 1, 16, 32, 32).expand(256, 10, -1, -1, -1)
        data = dict.fromkeys(("F_states", "R_states", "preds", "true_enc"),
                             latent)
        def dims(x, pairs):
            return x.shape[1]
        with patch.object(core, "dispersion", side_effect=dims):
            result = core.contraction_summary(data, [])
        for key in ("F", "R"):
            self.assertEqual(result[key]["7"], {"memory16": 16384})
        for key in ("prediction", "truth"):
            self.assertEqual(result[key]["7"], {"raw4": 4096, "learned12": 12288})

    def test_history_log_validation_failures(self):
        with TemporaryDirectory() as td:
            _write_old_root(Path(td))
            train = json.loads((Path(td) / "train.json").read_text())
            self.assertEqual(len(core.validate_history_logs(train)), 30)
            a_train = deepcopy(train)
            next(r for r in a_train["receipts"]
                 if r["arm"] == "A")["gradient_logs"] = [
                {"step": 1001}]
            with self.assertRaises(ValueError):
                core.validate_history_logs(a_train)
            b_train = deepcopy(train)
            b_receipt = next(r for r in b_train["receipts"]
                             if r["arm"] == "B")
            b_receipt["gradient_logs"][0]["step"] = 1002
            with self.assertRaises(ValueError):
                core.validate_history_logs(b_train)
            tail_train = deepcopy(train)
            b2 = next(r for r in tail_train["receipts"]
                      if r["arm"] == "C")
            b2["gradient_logs"][0]["tail_loss"] += 0.01
            with self.assertRaises(ValueError):
                core.validate_history_logs(tail_train)
            null_train = deepcopy(train)
            b3 = next(r for r in null_train["receipts"]
                      if r["arm"] == "B")
            b3["gradient_logs"][0]["null_ratio"] = True
            with self.assertRaises(ValueError):
                core.validate_history_logs(null_train)
            ratio_train = deepcopy(train)
            b4 = next(r for r in ratio_train["receipts"]
                      if r["arm"] == "C")
            b4["gradient_logs"][1]["ratio"] += 0.1
            with self.assertRaises(ValueError):
                core.validate_history_logs(ratio_train)

    def test_gradient_local_measure_zero_update(self):
        clips = d740.training_clips(self.eval_base["paths"])
        before = tr740.initialization_sha(self.model)
        result = core.gradient_local_measure(self.model, clips, "cpu")
        core.validate_gradient_entry(result)
        self.assertEqual(result["before_sha"], result["after_sha"])
        self.assertEqual(before, result["after_sha"])
        self.assertEqual(result["batch_count"], 16)
        self.assertEqual(result["surrogate"], "online_stopgrad_surrogate")
        self.assertTrue(result["weights_unchanged"])

    def test_decision_boundaries_and_pooling(self):
        def seed(counts):
            return core.seed_decision(counts)
        self.assertEqual(seed(_counts(W_size=31))["seed_label"],
                         "unresolved")
        self.assertEqual(seed(_counts(W_size=32))["seed_label"],
                         "recoverable_on_failures")
        w33 = _counts(W_size=33, F7_W=25, X7_W=25,
                      W_F7_X7=[[0, 0], [0, 33]])
        self.assertEqual(seed(w33)["seed_label"],
                         "recoverable_on_failures")
        w33bad = _counts(W_size=33, F7_W=24, X7_W=24,
                         W_F7_X7=[[0, 0], [0, 33]])
        self.assertEqual(seed(w33bad)["seed_label"], "unresolved")
        # F7 191/192 and difference 25/26
        d25 = _counts(F7=191, F0=216, R7=242, F7_W=16, X7_W=0,
                      W_F7_X7=[[16, 0], [16, 0]])
        self.assertEqual(seed(d25)["seed_label"], "unresolved")
        d26 = _counts(F7=191, F0=217, R7=217, F7_W=16, X7_W=0,
                      W_F7_X7=[[16, 0], [16, 0]])
        self.assertEqual(seed(d26)["seed_label"],
                         "reduced_decodability")
        f192 = _counts(F7=192, F7_W=24, X7_W=24,
                       W_F7_X7=[[8, 0], [0, 24]])
        self.assertEqual(seed(f192)["seed_label"],
                         "recoverable_on_failures")
        self.assertEqual(seed(_counts(Z7=64))["seed_label"],
                         "recoverable_on_failures")
        self.assertEqual(seed(_counts(Z7=65))["seed_label"],
                         "control_unresolved")
        f0_fail = seed(_counts(F0=191))
        self.assertEqual(f0_fail["seed_label"], "control_unresolved")
        self.assertIn("F0_lt_192", f0_fail["control_reasons"])
        self.assertEqual(seed(_counts(F0=192))["seed_label"],
                         "recoverable_on_failures")
        r7_fail = seed(_counts(R7=191))
        self.assertEqual(r7_fail["seed_label"], "control_unresolved")
        self.assertIn("R7_lt_192", r7_fail["control_reasons"])
        self.assertEqual(seed(_counts(R7=192))["seed_label"],
                         "recoverable_on_failures")
        self.assertFalse(seed(_counts(W_size=31))["transfer_ok"])
        # 75% integer boundary at W=32,33
        self.assertEqual(seed(_counts(F7_W=24, X7_W=24,
                                      W_F7_X7=[[8, 0], [0, 24]]))[
                                         "seed_label"],
                         "recoverable_on_failures")
        self.assertEqual(seed(_counts(F7_W=23, X7_W=23,
                                      W_F7_X7=[[9, 0], [0, 23]]))[
                                         "seed_label"], "unresolved")
        # 3/5 vs 4/5 and no cross-seed pooling of different labels
        per3 = {str(s): _counts() for s in core.SEEDS}
        for s in (1, 2):
            per3[str(s)] = _counts(F7=225, W_size=31)
        self.assertEqual(core.decide_main(per3)["decision_label"],
                         "unresolved")
        per4 = {str(s): _counts() for s in core.SEEDS}
        per4["5"] = _counts(F7=225, W_size=31)
        self.assertEqual(core.decide_main(per4)["decision_label"],
                         "recoverable_on_failures")
        mixed = {str(s): _counts() for s in core.SEEDS}
        mixed["1"] = _counts(F7=191, F0=217, R7=217, F7_W=16, X7_W=0,
                             W_F7_X7=[[16, 0], [16, 0]])
        mixed["2"] = _counts(F7=191, F0=217, R7=217, F7_W=16, X7_W=0,
                             W_F7_X7=[[16, 0], [16, 0]])
        mixed["3"] = _counts(W_size=31)
        mixed["4"] = _counts(W_size=31)
        self.assertEqual(core.decide_main(mixed)["decision_label"],
                         "unresolved")
        bad = {str(s): _counts() for s in core.SEEDS}
        bad["1"] = _counts(true_readout=dict(
            total=2560, valid=2559, hits=2560, all_valid=False,
            all_hit=False, ok=False,
            rejections={k: 0 for k in runner.s740.REJECT_KEYS}))
        self.assertEqual(core.decide_main(bad)["decision_label"],
                         "unresolved")
        bad_total = {str(s): _counts() for s in core.SEEDS}
        bad_total["1"] = _counts(true_readout=dict(
            total=2500, valid=2560, hits=2560, all_valid=True,
            all_hit=True, ok=True,
            rejections={k: 0 for k in runner.s740.REJECT_KEYS}))
        self.assertEqual(seed(bad_total["1"])["seed_label"],
                         "control_unresolved")
        self.assertEqual(core.decide_main(bad_total)["decision_label"],
                         "unresolved")
        # transfer flags are independent
        tr_ok = seed(_counts(W_size=32, F7_W=32, X7_W=24,
                             W_F7_X7=[[8, 0], [0, 24]]))
        self.assertTrue(tr_ok["transfer_ok"])
        self.assertTrue(tr_ok["transfer_gap"])
        not_ok = seed(_counts(W_size=32, F7_W=32, X7_W=23,
                              W_F7_X7=[[9, 0], [0, 23]]))
        self.assertFalse(not_ok["transfer_ok"])
        self.assertTrue(not_ok["transfer_gap"])

    def test_main_counts_missing_endpoints_and_step_cross(self):
        n = 256
        base = dict(
            n=n,
            slow=torch.zeros(n, dtype=torch.bool),
            velocity=torch.ones((n, 2), dtype=torch.double),
            targets=torch.zeros((n, core.HORIZON, 2), dtype=torch.double),
        )
        base["slow"][128:] = True
        xy = torch.zeros((n, core.HORIZON, 2), dtype=torch.double)
        valid = torch.ones((n, core.HORIZON), dtype=torch.bool)
        hits = torch.ones((n, core.HORIZON), dtype=torch.bool)
        valid[:4, 6] = False       # missing H7 endpoint
        valid[4:8, 7] = False      # missing H8 endpoint
        hits[8:12, 6] = False      # H7 wrong
        hits[12:16, 7] = False     # H8 wrong
        hits = hits & valid
        reject = {k: ~valid for k in runner.s740.REJECT_KEYS}
        coord = dict(xy=xy, valid=valid, hits=hits, reject=reject)
        probes = {name: hits[:, 7] for name in ("F7", "X7")}
        probes.update({"F0": hits[:, 0], "R7": hits[:, 7],
                       "Z7": torch.zeros(n, dtype=torch.bool),
                       "_true_readout": _counts()["true_readout"]})
        counts = core.main_counts_from_B(coord, probes, base)
        self.assertEqual(counts["W_size"], int((~hits[:, 7]).sum()))
        self.assertEqual(counts["W_size"], 8)
        self.assertEqual(counts["W_states"]["reject"], 4)
        self.assertEqual(counts["step_motion"]["missing"], 4)
        self.assertEqual(counts["step_states"]["reject"], 4)
        self.assertEqual(counts["step_states"]["valid_miss"], 4)
        self.assertIsNone(counts["step_motion"]["mae_m"])
        self.assertIsNone(counts["step_motion"]["p95_m"])
        self.assertIsNone(counts["step_motion"]["position_mae_m"])
        self.assertEqual(counts["step_motion"]["position_valid"], 4)
        self.assertTrue(counts["step_motion"]["missing_not_static"])
        runner._verify_main_counts(counts, 1)
        # all valid -> W-scope MAE/P95 present
        valid[:] = True
        reject = {k: torch.zeros_like(valid) for k in runner.s740.REJECT_KEYS}
        coord = dict(xy=xy, valid=valid, hits=hits, reject=reject)
        counts2 = core.main_counts_from_B(coord, probes, base)
        self.assertEqual(counts2["W_size"], 8)
        self.assertIsNotNone(counts2["step_motion"]["mae_m"])
        self.assertIsNotNone(counts2["step_motion"]["p95_m"])
        self.assertIsNotNone(counts2["step_motion"]["position_mae_m"])
        self.assertIsNotNone(counts2["step_motion"]["pred_stride_mean"])
        runner._verify_main_counts(counts2, 1)
        tampered = deepcopy(counts2)
        tampered["F7_W"] += 1
        with self.assertRaises(ValueError):
            runner._verify_main_counts(tampered, 1)
        tampered2 = deepcopy(counts2)
        tampered2["W_joint"][0]["speed"] = (
            "fast" if tampered2["W_joint"][0]["speed"] == "slow"
            else "slow")
        with self.assertRaises(ValueError):
            runner._verify_main_counts(tampered2, 1)
        with self.assertRaises(ValueError):
            core.state_codes(torch.tensor([False]), torch.tensor([True]))

    def test_lock_asset_corruption_forged_pin_aggregate_tamper_and_duplicate(self):
        # Exercise the blob check in an isolated synthetic repository.
        # CI can be shallow; the formal runner still pins the real ancestor.
        with TemporaryDirectory() as td:
            root = Path(td)
            repo = root / "fixture"
            (repo / "experiments").mkdir(parents=True)
            source = repo / "experiments" / "fixture.py"
            source.write_text("x = 1\n", encoding="utf-8")
            self.enterContext(patch.object(runner, "REPO", repo))
            runner._git("init", "-q")
            runner._git("add", "experiments/fixture.py")
            runner._git("-c", "user.name=Fixture", "-c", "user.email=test@example.invalid",
                        "-c", "commit.gpgSign=false", "commit", "-qm", "fixture")
            self.enterContext(patch.object(runner, "BASE",
                                           runner._git("rev-parse", "HEAD").strip()))
            source.write_text("x = 2\n", encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "baseline source changed"):
                runner.verify_v740_source_unchanged()
            source.write_text("x = 1\n", encoding="utf-8")
            old = root / "old"
            old.mkdir()
            old_pin = _write_old_root(old)
            # Formal forged pin fails before output creation.
            formal_out = root / "formal"
            with self.assertRaises(ValueError):
                runner.lock_stage(old, "0" * 64, formal_out,
                                  device="cpu", public_test=False)
            self.assertFalse(formal_out.exists())
            # Last model and last probe corruption -> zero formal lock.
            for rel in (("train", "5-C.pt"), ("probes", "5-C.pt")):
                target = old / "local" / rel[0] / rel[1]
                original = target.read_bytes()
                try:
                    target.write_bytes(original + b"corrupt")
                    out = root / ("bad_" + rel[0])
                    with self.assertRaises(ValueError):
                        runner.lock_stage(old, old_pin, out,
                                          device="cpu", public_test=True)
                    self.assertFalse(out.exists())
                finally:
                    target.write_bytes(original)
            # Aggregate one-cell tamper with matching forged pin.
            sp = old / "summary.json"
            original_summary = sp.read_text(encoding="utf-8")
            try:
                obj = json.loads(original_summary)
                obj["decision"]["follow_up"] = True
                tampered = json.dumps(obj, indent=2, allow_nan=False) + "\n"
                sp.write_text(tampered, encoding="utf-8")
                bad_pin = v1.digest(sp)
                out = root / "tampered"
                with self.assertRaises(ValueError):
                    runner.lock_stage(old, bad_pin, out,
                                      device="cpu", public_test=True)
                self.assertFalse(out.exists())
            finally:
                sp.write_text(original_summary, encoding="utf-8")
            # Successful synthetic lock then duplicate execution refused.
            out = root / "ok"
            locked = runner.lock_stage(old, old_pin, out,
                                       device="cpu", public_test=True)
            self.assertEqual(locked["protocol_pin"],
                             v1.digest(out / "protocol.json"))
            self.assertTrue((out / "locks" / "lock.lock").is_file())
            with self.assertRaises(ValueError):
                runner.lock_stage(old, old_pin, out,
                                  device="cpu", public_test=True)
            with self.assertRaises(ValueError):
                runner.r740._claim(out, "lock", locked["protocol_pin"])
            with self.assertRaises(ValueError):
                runner.r740._verify_claim(out, "lock", "0" * 64)

    def test_cuda_timer_requires_end_event_and_converts_ms(self):
        calls = []

        class Event:
            def __init__(self, enable_timing):
                self.timing = enable_timing

            def record(self):
                calls.append(("record", self))

            def synchronize(self):
                calls.append(("sync", self))

            def elapsed_time(self, end_event):
                calls.append(("elapsed", self, end_event))
                return 125.0

        self.assertIsNone(runner._event_end(runner._event_start("cpu"), "cpu"))
        with patch.object(torch.cuda, "is_available", return_value=True), \
                patch.object(torch.cuda, "synchronize"), \
                patch.object(torch.cuda, "reset_peak_memory_stats"), \
                patch.object(torch.cuda, "Event", Event):
            for _ in range(2):
                calls.clear()
                start = runner._event_start("cuda")
                self.assertEqual(runner._event_end(start, "cuda"), 0.125)
                end = calls[1][1]
                self.assertIsNot(start, end)
                self.assertTrue(start.timing and end.timing)
                self.assertEqual(calls, [("record", start), ("record", end),
                                         ("sync", end), ("elapsed", start, end)])
            with self.assertRaises(ValueError):
                runner._event_end(None, "cuda")
            for invalid in (-1, float("inf"), float("nan")):
                with patch.object(Event, "elapsed_time", return_value=invalid):
                    with self.assertRaises(ValueError):
                        runner._event_end(start, "cuda")

    def test_r1_snapshot_pins_every_slot_and_refuses_drift(self):
        with TemporaryDirectory() as td:
            root = Path(td) / "failed"
            folder = root / "local" / "probes_v741"
            folder.mkdir(parents=True)
            (root / "locks").mkdir()
            out = root.with_name("failed.r1")
            old = dict(commit=runner.FAILED_COMMIT, public_test=False,
                       worktree_clean=True, environment=dict(device="cuda"),
                       rules=dict(test=True), sources={"core": "old"},
                       source_files={"experiments/motion_v741.py": "stable"})
            pin = runner._write_json(root / "protocol.json", old)
            runner._write_pin(root / "protocol.sha256", pin)
            for stage in ("lock", "calibrate"):
                runner.r740._claim(root, stage, pin)
            current = dict(old, commit="a" * 40)
            self.enterContext(patch.object(runner, "FAILED_PROTOCOL", pin))
            self.enterContext(patch.object(
                runner, "_git", return_value=current["commit"] + " " + old["commit"]))
            snap = runner._recovery_snapshot
            with self.assertRaisesRegex(ValueError, "inventory"):
                snap(root, out, current)
            features = {k: [torch.zeros(256, 152, dtype=torch.float64)] * 10
                        for k in core.SOURCES}
            probes = runner._fit_all(features, self.cal_base["labels"])
            entries = []
            for seed, arm in runner.V741_MODELS:
                core.save_probes(folder / f"{seed}-{arm}.pt", probes)
                entries.append(dict(seed=seed, arm=arm,
                                    slots=runner._slot_metadata(probes)))
            current["recovery"] = snap(root, out, current)
            runner._check_recovery_slots(current, entries)
            entries[-1]["slots"][-1]["probe_sha"] = "0" * 64
            with self.assertRaisesRegex(ValueError, "mismatch 5-I"):
                runner._check_recovery_slots(current, entries)
            del current["recovery"]
            for field in ("rules", "environment", "sources", "source_files"):
                with self.assertRaisesRegex(ValueError, "drift"):
                    snap(root, out, dict(current, **{field: {}}))
            with self.assertRaisesRegex(ValueError, "sibling"):
                snap(root, root, current)
            with patch.object(runner, "FAILED_PROTOCOL", "0" * 64):
                with self.assertRaisesRegex(ValueError, "SHA mismatch"):
                    snap(root, out, current)
            (root / "calibration.json").touch()
            with self.assertRaisesRegex(ValueError, "prior receipt"):
                snap(root, out, current)
            (root / "calibration.json").unlink()
            runner.r740._claim(root, "diagnose", pin)
            with self.assertRaisesRegex(ValueError, "prior locks"):
                snap(root, out, current)
            self.assertFalse(out.exists())

    def test_preflight_public_cpu_and_conditional_cuda(self):
        result = runner.preflight("cpu")
        self.assertTrue(result["cpu"]["same_device_repeat_exact"])
        self.assertTrue(result["cpu"]["model_unchanged"])
        self.assertEqual(result["optimizer_updates"], 0)
        if torch.cuda.is_available():
            cuda = runner.preflight("cuda")
            times = cuda["cuda"]["timer_smoke_s"]
            self.assertEqual(set(times), {"calibration", "diagnosis"})
            for seconds in times.values():
                self.assertTrue(0 <= seconds < float("inf"))
            self.assertTrue(cuda["cuda"]["valid_equal"])
            self.assertTrue(cuda["cuda"]["hits_equal"])
            self.assertTrue(cuda["cuda"]["rejections_equal"])
            self.assertTrue(cuda["cuda"]["pair_states_equal"])
            self.assertTrue(cuda["cuda"]["same_device_repeat_exact"])
            report = cuda["cuda"]["probe_cross_device"]
            self.assertFalse(report["treated_as_model_change"])
            self.assertGreaterEqual(report["near_tie_count"], 0)


if __name__ == "__main__":
    unittest.main()
