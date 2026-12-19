# SPDX-FileCopyrightText: 2026 ljm-233
# SPDX-License-Identifier: AGPL-3.0-only
"""Public synthetic V7.1.6 tests. No old archive, no formal split, no training run."""
from io import StringIO
from contextlib import ExitStack, redirect_stdout, redirect_stderr
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

try:
    import torch
except ModuleNotFoundError as exc:
    if exc.name != "torch":
        raise
    raise unittest.SkipTest("optional PyTorch not installed") from exc

from experiments import motion_v716_data as data
from experiments import motion_v716_run as cli
from experiments import motion_v716_score as score
from experiments import motion_v716_train as train
from experiments import motion_v2_data as base
from experiments import motion_v2_train as engine


class DataTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.audit = data.audit()

    def test_inventory_isolation_and_unavoidable_overlap(self):
        self.assertEqual(len(data.ANCHORS), 8)
        self.assertEqual(sum(data.SIZES.values()), 8)
        self.assertEqual(len(data.pairs_for([0, 1, 2])), 600)
        self.assertEqual(len(data.diagonal_paths()), 32)
        self.assertEqual(self.audit["inter_family_overlap"], 0)
        self.assertTrue(self.audit["unavoidable_historical_overlap"])
        self.assertEqual(self.audit["motion_types"]["overlap"], 8)
        self.assertGreater(self.audit["overlap"]["train_input"]["historical_overlap"], 0)
        self.assertEqual(self.audit["overlap"]["all"]["distinct"], 8*385)
        with self.assertRaisesRegex(ValueError, "missing|repeated|wrong"):
            data.validate_groups(dict(train=[0, 1, 2, 3], calibration=[4, 5], evaluation=[6, 7]))
        with self.assertRaisesRegex(ValueError, "missing|repeated|wrong"):
            data.validate_groups(dict(train=[0, 1, 2, 3], calibration=[4], evaluation=[5, 6, 6]))

    def test_full_history_digest_and_pairing_semantics(self):
        self.assertEqual(data.TRAIN_HISTORY, 6)
        paths = list(data.family(*data.ANCHORS[0]))
        digest = data.hashes(paths[:4])
        self.assertIn("eval_history", digest)
        for left, right in zip(paths[::2], paths[1::2], strict=True):
            vl = (left[4][0]-left[3][0], left[4][1]-left[3][1])
            vr = (right[4][0]-right[3][0], right[4][1]-right[3][1])
            self.assertEqual(vl, (-vr[0], -vr[1]))
            self.assertEqual(vl[0]**2+vl[1]**2, vr[0]**2+vr[1]**2)
        pairs = data.pairs_for([0, 1, 2])
        for left, right in zip(pairs[::2], pairs[1::2], strict=True):
            vl = (left[4][0]-left[3][0], left[4][1]-left[3][1])
            vr = (right[4][0]-right[3][0], right[4][1]-right[3][1])
            self.assertLess(vl[0]*vr[0]+vl[1]*vr[1], 0)
            self.assertEqual({vl[0]**2+vl[1]**2, vr[0]**2+vr[1]**2}, {1, 4})
        self.assertEqual(self.audit["pairing"]["changed"], False)
        self.assertIn("same-speed", self.audit["pairing"]["training"])
        self.assertIn("fast/slow", self.audit["pairing"]["evaluation"])


class TrainingTests(unittest.TestCase):
    def test_noise_schedule_once_per_pair_and_independent_stream(self):
        a = train.noise_masks(1, 16)
        b = train.noise_masks(1, 16)
        self.assertEqual(len(a), 20)
        self.assertTrue(all(torch.equal(x, y) for x, y in zip(a, b, strict=True)))
        for i in range(0, len(a), 2):
            self.assertTrue(bool((a[i] ^ a[i+1]).all()))
            self.assertTrue(torch.equal(a[i][::2], a[i][1::2]))
            self.assertEqual(int(a[i].sum()), 8)
            self.assertEqual(int(a[i+1].sum()), 8)
        self.assertEqual(train.noise_schedule_hash(1, 16), train.noise_schedule_hash(1, 16))
        # Digests recorded from the former uint8 NumPy tobytes() path; byte-identical without NumPy.
        self.assertEqual(train.noise_schedule_hash(1, 16),
                         "3f8794da09bab44610f916a8e3111f5c8e505ec533c591e2f9c6728cd53fd020")
        self.assertEqual(train.noise_schedule_hash(1, 800),
                         "3022b9134beeb7b5a35a56130b7c4b16d38f25dd08e4ce81ff96306b00323353")
        torch.manual_seed(13)
        expected = torch.rand(4)
        torch.manual_seed(13)
        train.noise_masks(1, 16)
        self.assertTrue(torch.equal(expected, torch.rand(4)))

    def test_noise_on_shuffled_windows(self):
        ids = torch.tensor([7, 0, 4, 1, 3, 6, 5, 2])
        mask = torch.tensor([True, True, False, False, True, True, False, False])
        maps = train.noise_bank(1, train.HALF_EPOCHS, 4)
        source = torch.zeros(8, 11, 1, 64, 64)
        expected = source.clone()
        for i, window in enumerate(ids.tolist()):
            if mask[window]:
                expected[i, 5] = train._camera(source[i, 5], maps[window//2]*train.NOISE_SCALE)
        result, n, total, sq, pixels = train._noisy_batch(source, ids, mask, maps)
        self.assertTrue(torch.equal(result, expected))
        self.assertEqual((n, pixels), (4, 4*64*64))
        self.assertEqual(total, float(expected.double().sum()))
        self.assertAlmostEqual(sq, float(expected.double().square().sum()))
        self.assertEqual(source.count_nonzero().item(), 0)
        self.assertEqual(train._noisy_batch(source, ids, torch.zeros_like(mask), maps)[1:], (0, 0., 0., 0))

    def test_preflight_zero_updates(self):
        with patch.object(torch.optim.AdamW, "step", side_effect=AssertionError), \
                patch.object(train.f6.v1.VisualObjective, "update_target", side_effect=AssertionError):
            checks = train.preflight("cpu")
        self.assertTrue(checks["noisy_backward"] and checks["targets_unchanged"])
        self.assertEqual(checks["noisy_batch_windows"], 8)
        self.assertEqual(checks["noisy_batch_device"], "cpu")
        self.assertEqual(checks["optimizer_updates"], 0)
        self.assertTrue(checks["online_unchanged"] and checks["ema_unchanged"])
        self.assertTrue(checks["noise_once_per_window"] and checks["noise_pair_shared"])
        self.assertTrue(checks["noise_independent_stream"])
        self.assertEqual(checks["steps_per_arm"], 2000)
        self.assertEqual(checks["noise_windows_per_epoch"], 400)

    def test_tiny_paired_fit_has_equal_midpoint_and_noise_only_in_b(self):
        paths = list(data.family(*data.ANCHORS[0]))[:16]
        with TemporaryDirectory() as tmp, \
                patch.object(train, "HALF_EPOCHS", 2), \
                patch.object(train, "EPOCHS", 4):
            x = train.bank(paths)
            order = base.schedule(1, 16, 4)
            lock = dict(init=train.initialization_sha(engine.fresh(1)),
                        order=base.schedule_hash(order),
                        noise=train.noise_schedule_hash(1, 16))
            r_a = train.fit(x, 1, "A", order, "cpu", Path(tmp)/"a.pt", lock)
            r_b = train.fit(x, 1, "B", order, "cpu", Path(tmp)/"b.pt", lock,
                            paired_midpoint=r_a["midpoint"])
            self.assertEqual(r_a["midpoint"], r_b["midpoint"])
            self.assertEqual(r_a["steps"], r_b["steps"])
            self.assertEqual(r_a["phases"][1]["noise_windows"], 0)
            self.assertGreater(r_b["phases"][1]["noise_windows"], 0)
            self.assertNotEqual(r_a["weights"], r_b["weights"])
            self.assertTrue(torch.equal(
                torch.load(Path(tmp)/"a.pt", map_location="cpu", weights_only=True)["predict_delta.weight"],
                torch.load(Path(tmp)/"a.pt", map_location="cpu", weights_only=True)["predict_delta.weight"]))


class ScoreTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        engine.configure("cpu")
        cls.base = score.make_base(data.pairs_for([0, 1, 2])[:16], 716)
        cls.model = engine.fresh(1).eval().requires_grad_(False)
        cls.probe = score.calibrate(cls.model, list(data.family(*data.ANCHORS[0])))
        cls.main = score.evaluate_main(cls.model, cls.probe, cls.base)

    def test_main_baselines_and_rejections(self):
        self.assertIn("clear", self.main)
        self.assertIn("noisy", self.main)
        self.assertGreater(self.main["noise_stats"]["noisy"]["pixels"], 0)
        for condition in ("clear", "noisy"):
            self.assertEqual(set(self.main[condition]), {str(h) for h in range(1, 9)})
            self.assertEqual(set(self.main["baselines"][condition]),
                             {"analytic", "real", "pixel", "static"})
            block = self.main[condition]["1"]
            self.assertIn("rejections", block)
            self.assertIn("hit_rate", block)
            self.assertIn("double_rate", block)
        self.assertEqual(self.main["baselines"]["clear"]["real"]["1"]["stride_start"],
                         "truth_previous_target")
        self.assertEqual(self.main["baselines"]["clear"]["analytic"]["1"]["stride_start"],
                         "previous_prediction")

    def test_propagation_energy_and_no_hidden_cosine(self):
        prop = self.main["propagation"]
        for step in range(1, 8):
            block = prop[str(step)]
            self.assertNotIn("hidden_cosine", block)
            self.assertNotIn("hidden_inner_product", block)
            self.assertNotIn("hidden_cos", block)
            self.assertNotIn("hidden_inner", block)
            self.assertIsNotNone(block["hidden_rmse_vs_clear"])
            self.assertIsNone(block["hidden_rmse_vs_real"])
            for comp in ("raw", "learned", "all"):
                self.assertTrue(block[f"{comp}_formula_matches"])
                self.assertEqual(block[f"{comp}_valid_samples"], self.base["n"])
                self.assertIsNotNone(block[f"{comp}_delta_e"])
                self.assertIsNotNone(block[f"{comp}_formula_delta_e"])
                self.assertLessEqual(block[f"{comp}_formula_max_abs_error"], 1e-3)
                self.assertLessEqual(
                    block[f"{comp}_amplified_ratio"] + block[f"{comp}_attenuated_ratio"], 1.000001)
        last = prop["8"]
        self.assertFalse(last["next_increment_available"])
        for comp in ("raw", "learned", "all"):
            self.assertIsNone(last[f"{comp}_delta_e"])
            self.assertEqual(last[f"{comp}_valid_samples"], 0)

    def test_observed_histories_and_exploratory_inventory(self):
        for kind in ("positive", "zero_mean", "six_frame_independent", "fixed_background"):
            obs, stats = score.observed_history(self.base, kind, .06, 777)
            self.assertFalse(torch.equal(obs, self.base["clean"]))
            self.assertGreater(stats["pixels"], 0)
        out = score.evaluate_exploratory(self.model, self.probe, self.base)
        for name in ("positive_0.00", "positive_0.01", "positive_0.03", "positive_0.12",
                     "zero_mean_0.06", "six_frame_independent_0.06",
                     "fixed_background_0.06", "diagonal_clear", "diagonal_positive_0.06"):
            self.assertIn(name, out)
            self.assertIn("1", out[name]["metrics"])

        self.assertEqual(out["positive_0.00"]["metrics"]["1"]["state_deviation"], 0.)
        for name in ("positive_0.12", "fixed_background_0.06", "diagonal_positive_0.06"):
            self.assertGreater(out[name]["metrics"]["1"]["state_deviation"], 0.)

    def test_speed_coverage_is_local_to_each_group(self):
        truth = [xy.clone() for xy in self.base["targets"]]
        truth[0][self.base["slow"]] = float("nan")
        steps = score.summarize_steps(self.base, truth, [None]*8, [None]*8)
        for key in ("mae_m", "p95_m"):
            self.assertIsNone(steps["1"][key])
            self.assertIsNone(steps["1"]["by_speed"]["slow"][key])
            self.assertEqual(steps["1"]["by_speed"]["fast"][key], 0.)
            self.assertEqual(steps["2"]["by_speed"]["slow"][key], 0.)

    def test_perfect_diagonal_direction_and_speed(self):
        diag = score.make_base(data.diagonal_paths())
        steps = score.summarize_steps(diag, diag["targets"], [None]*8, [None]*8)
        for block in steps.values():
            self.assertEqual(block["direction"], 1.)
            self.assertAlmostEqual(block["stride"], 1.)
            self.assertEqual(set(block["by_speed"]), {"diagonal"})
            self.assertAlmostEqual(block["by_speed"]["diagonal"]["speed_m_s"], 2**.5)

    def test_pre_registered_gate_and_h8(self):
        def make_main(clear_boost=0., noisy_boost=0.):
            out = {"clear": {}, "noisy": {}}
            for condition in ("clear", "noisy"):
                for step in range(1, 9):
                    out[condition][str(step)] = dict(
                        hit_rate=0.8, double_rate=0.5, coverage=1.0,
                        by_speed=dict(slow=dict(hit_rate=0.8), fast=dict(hit_rate=0.8)))
            for step in (4, 6):
                out["noisy"][str(step)]["double_rate"] += noisy_boost
                for speed in ("slow", "fast"):
                    out["noisy"][str(step)]["by_speed"][speed]["hit_rate"] += noisy_boost
            for step in (1, 4, 6):
                out["clear"][str(step)]["double_rate"] += clear_boost
            return out

        def arms(clear_boost=0., noisy_boost=0.):
            a = make_main()
            b = make_main(clear_boost=clear_boost, noisy_boost=noisy_boost)
            return {"A": {"main": a}, "B": {"main": b}}

        row = score.compare_seed(1, arms(noisy_boost=0.05))
        self.assertTrue(row["supports"])
        self.assertIn("A_clear", row["h8"])
        self.assertFalse(score.compare_seed(2, arms(noisy_boost=0.01))["supports"])
        rows = [score.compare_seed(s, arms(noisy_boost=0.05 if s != 5 else 0.01))
                for s in range(1, 6)]
        self.assertTrue(score.verdict(rows)["passed"])
        self.assertEqual(score.verdict(rows)["supporting_seeds"], [1, 2, 3, 4])
        with self.assertRaisesRegex(ValueError, "five"):
            score.verdict(rows[:-1])


class RunnerTests(unittest.TestCase):
    def test_self_test_is_public_only(self):
        with (patch.object(data, "audit", return_value={"ok": True}),
              patch.object(cli, "preflight", return_value={
                  "environment": {"device": "cpu"}, "checks": {"optimizer_updates": 0}}),
              redirect_stdout(StringIO())):
            result = cli.self_test()
        self.assertEqual(result["optimizer_updates"], 0)
        self.assertFalse(result["formal_split_drawn"])
        self.assertEqual(result["archive_reads"], 0)

    def test_prepare_and_one_time_split_locks(self):
        groups = dict(train=[0, 1, 2, 3], calibration=[4], evaluation=[5, 6, 7])
        cfg = {"version": "test", "rules": {}}
        env = {"device": "cpu", "torch": str(torch.__version__)}
        with TemporaryDirectory() as tmp, \
                patch.object(cli, "preflight", return_value={"optimizer_updates": 0}), \
                patch.object(data, "draw_groups", return_value=groups), \
                patch.object(data, "audit", return_value={"ok": True}), \
                patch.object(data, "paths_for", return_value=[]), \
                patch.object(data, "hashes", return_value={"h": "x"}), \
                patch.object(train, "locks", return_value={"1": {}}), \
                patch.object(cli, "protocol", return_value=cfg):
            root = Path(tmp)/"archive"
            result = cli.prepare(root, env)
            plan = cli.read_plan(root, result["plan_pin"])
            self.assertEqual(plan["groups"], groups)
            self.assertIn("train", plan["split_locks"])
            lock = cli._claim(root, "train", result["plan_pin"])
            self.assertTrue(lock.is_file())
            with self.assertRaises(FileExistsError):
                cli._claim(root, "train", result["plan_pin"])
            plan_path = root/"plan.json"
            plan_path.chmod(0o600)
            plan_path.write_text("{}")
            with self.assertRaisesRegex(ValueError, "SHA mismatch"):
                cli.read_plan(root, result["plan_pin"])

    def test_frozen_lock_tamper(self):
        with TemporaryDirectory() as tmp:
            path = Path(tmp)/"frozen.json"
            digest = cli._write_lock(path, {"a": 1})
            self.assertEqual(cli._read_lock(path, digest), {"a": 1})
            path.chmod(0o600)
            path.write_text('{"a": 2}')
            with self.assertRaisesRegex(ValueError, "SHA mismatch"):
                cli._read_lock(path, digest)

    def test_protocol_lock_roundtrip_without_mocking_protocol(self):
        proto = cli.protocol()
        result = json.loads(json.dumps(proto, allow_nan=False))
        self.assertEqual(result, proto)
        groups = dict(train=[0, 1, 2, 3], calibration=[4], evaluation=[5, 6, 7])
        with TemporaryDirectory() as tmp:
            root = Path(tmp)/"archive"
            root.mkdir()
            env = {"device": "cpu", "torch": str(torch.__version__)}
            plan = dict(
                protocol=result, environment=env, checks={}, groups=groups, pairs={},
                audit={}, frame_sha256={split: {"h": "x"} for split in groups},
                split_locks={split: dict(families=ids, frame_sha256={"h": "x"})
                             for split, ids in groups.items()},
            )
            pin = cli._write_lock(root/"plan.json", plan)
            cli._write_pin(root/"plan.sha256", pin)
            loaded = cli.read_plan(root, pin)
            self.assertEqual(loaded["protocol"], proto)

    def test_cli_json_stdout_and_tiny_end_to_end_pipeline(self):
        groups = dict(train=[0, 1, 2, 3], calibration=[4], evaluation=[5, 6, 7])
        sample = list(data.family(*data.ANCHORS[0]))[:16]
        cfg = dict(version="test", base=cli.BASE, commit="test", seeds=[1],
                   epochs=4, half_epochs=2, batch=16, arms=["A", "B"],
                   steps_per_arm=4, half_steps=2, checks={}, rules={}, audit={},
                   budget={arm: train.budget(arm, 64) for arm in train.ARMS})
        probe = (torch.zeros(1, 12, 5, 5), torch.zeros(16, 12, 5, 5))
        with TemporaryDirectory() as tmp, ExitStack() as stack:
            stack.enter_context(patch.object(train, "HALF_EPOCHS", 2))
            stack.enter_context(patch.object(train, "EPOCHS", 4))
            lock = dict(init=train.initialization_sha(engine.fresh(1)),
                        order=base.schedule_hash(base.schedule(1, 16, 4)),
                        noise=train.noise_schedule_hash(1, 16))
            stack.enter_context(patch.object(train, "SEEDS", (1,)))
            stack.enter_context(patch.object(train, "runs", return_value=[(1, "A"), (1, "B")]))
            stack.enter_context(patch.object(cli.base, "SEEDS", (1,)))
            stack.enter_context(patch.object(data, "draw_groups", return_value=groups))
            stack.enter_context(patch.object(data, "audit", return_value={"ok": True}))
            stack.enter_context(patch.object(data, "paths_for", return_value=[]))
            stack.enter_context(patch.object(data, "hashes", return_value={"h": "x"}))
            checked = stack.enter_context(patch.object(data, "checked", return_value=sample))
            stack.enter_context(patch.object(data, "pairs_for", return_value=sample))
            stack.enter_context(patch.object(train, "locks", return_value={"1": lock}))
            stack.enter_context(patch.object(cli, "protocol", return_value=cfg))
            stack.enter_context(patch.object(cli, "preflight", return_value={
                "environment": engine.configure("cpu"), "checks": {"optimizer_updates": 0}}))
            stack.enter_context(patch.object(score, "calibrate", return_value=probe))
            stack.enter_context(patch.object(score, "make_base", return_value={}))
            stack.enter_context(patch.object(score, "evaluate_main", return_value={"clear": {}, "noisy": {}}))
            stack.enter_context(patch.object(score, "evaluate_exploratory", return_value={}))
            stack.enter_context(patch.object(score, "compare_seed", return_value={
                "seed": 1, "checks": {"x": True}, "supports": True, "h8": {}}))
            stack.enter_context(patch.object(score, "verdict", return_value={
                "passed": True, "supporting_seeds": [1]}))
            root = Path(tmp)/"archive"
            def run_cli(args):
                out, err = StringIO(), StringIO()
                with redirect_stdout(out), redirect_stderr(err):
                    cli.main(args)
                return json.loads(out.getvalue()), err.getvalue()

            prepared, _ = run_cli(["prepare", "--root", str(root), "--device", "cpu"])
            pin = prepared["plan_pin"]
            trained, train_err = run_cli([
                "train", "--root", str(root), "--pin", pin, "--device", "cpu",
                "--execute-training"])
            self.assertIn("complete", train_err)
            fpin = trained["frozen_pin"]
            frozen = json.loads((root/"frozen.json").read_text())
            self.assertEqual(frozen["optimizer_updates"], 8)
            calibrated, _ = run_cli([
                "calibrate", "--root", str(root), "--pin", pin,
                "--frozen-pin", fpin, "--execute-calibration"])
            cpin = calibrated["calibration_pin"]
            calibration = json.loads((root/"calibration.json").read_text())
            self.assertEqual(calibration["environment"]["device"], "cpu")
            self.assertTrue(calibration["environment"]["deterministic"])
            self.assertEqual(calibration["environment"]["threads"], 1)
            checked.reset_mock()
            probe_path = root/"probes"/"1-A.pt"
            original = probe_path.read_bytes()
            probe_path.write_bytes(b"changed")
            with self.assertRaisesRegex(ValueError, "changed probe"):
                cli.score_all(root, pin, fpin, cpin)
            self.assertFalse((root/"locks"/"evaluation.lock").exists())
            checked.assert_not_called()
            probe_path.write_bytes(original)
            scored, score_err = run_cli([
                "score", "--root", str(root), "--pin", pin,
                "--frozen-pin", fpin, "--calibration-pin", cpin,
                "--execute-evaluation"])
            self.assertEqual(scored["verdict"]["passed"], True)
            self.assertIn("scored seed", score_err)
            summary = json.loads((root/"score"/"summary.json").read_text())
            self.assertEqual(summary["training_optimizer_updates"], 8)
            self.assertEqual(summary["scoring_optimizer_updates"], 0)
            self.assertEqual(summary["training_environment"]["device"], "cpu")
            self.assertEqual(summary["calibration_environment"]["threads"], 1)
            self.assertEqual(summary["scoring_environment"]["device"], "cpu")
            self.assertTrue(summary["scoring_environment"]["deterministic"])
            self.assertEqual(summary["scoring_environment"]["threads"], 1)
            self.assertEqual(summary["scoring_environment"]["precision"], "fp32")
            for name in ("train.lock", "calibration.lock", "evaluation.lock"):
                self.assertTrue((root/"locks"/name).is_file())
            checklist = json.loads((root/"score"/"checklist.json").read_text())
            self.assertTrue(checklist["verdict"]["passed"])
            self.assertTrue((root/"score"/"manifest.json").is_file())


class RecoveryTests(unittest.TestCase):
    def test_successor_requires_intact_parent_and_preserves_all_splits(self):
        from experiments import motion_v716_recovery as retry
        with TemporaryDirectory() as tmp, ExitStack() as stack:
            root = Path(tmp)/"failed"
            (root/"train").mkdir(parents=True)
            cfg = dict(cli.protocol(), commit="f"*40)
            self.assertEqual(cfg["sources"][train.__name__], retry.FIXED_TRAIN)
            sources = dict(cfg["sources"])
            sources[train.__name__] = retry.OLD_TRAIN
            groups = dict(train=[0, 1, 2, 3], calibration=[4], evaluation=[5, 6, 7])
            env = dict(torch=str(torch.__version__), device="cuda")
            frames = {name: {"parent": name} for name in groups}
            plan = dict(protocol=dict(cfg, commit=retry.PARENT, sources=sources),
                        environment=env, pairs={"public": True}, groups=groups,
                        frame_sha256=frames, audit={"fake": True},
                        split_locks={k: dict(families=v, frame_sha256=frames[k])
                                     for k, v in groups.items()})
            pin = cli._write_lock(root/"plan.json", plan)
            cli._write_pin(root/"plan.sha256", pin)
            cli._claim(root, "train", pin)
            weights = root/"train"/"1-A.pt"
            weights.write_bytes(b"public fixture")
            train.f6.v1.save(root/"train"/"1-A.json", dict(
                seed=1, arm="A", steps=2000, weights=retry.digest(weights)))
            before = {p: p.read_bytes() for p in root.rglob("*") if p.is_file()}
            stack.enter_context(patch.object(retry, "_check_tree"))
            stack.enter_context(patch.object(cli, "protocol", return_value=cfg))
            stack.enter_context(patch.object(train, "locks", return_value=plan["pairs"]))
            stack.enter_context(patch.object(data, "draw_groups", side_effect=AssertionError))
            stack.enter_context(patch.object(data, "paths_for", side_effect=AssertionError))
            stack.enter_context(patch.object(train, "fit", side_effect=AssertionError))
            checks = dict(noisy_backward=True, noisy_batch_device="cuda:0",
                          targets_unchanged=True, noisy_batch_windows=8)
            stack.enter_context(patch.object(cli, "preflight", return_value=dict(
                environment=env, checks=checks, optimizer_updates=0)))
            with self.assertRaisesRegex(ValueError, "SHA mismatch"):
                retry.recover(root, "0"*64, cfg["commit"])
            with patch.dict(cfg, noise_scale=.12), self.assertRaisesRegex(ValueError, "drift"):
                retry.recover(root, pin, cfg["commit"])
            with patch.dict(checks, noisy_backward=False), self.assertRaisesRegex(ValueError, "preflight"):
                retry.recover(root, pin, cfg["commit"])
            extra = root/"locks"/"evaluation.lock"
            extra.touch()
            with self.assertRaisesRegex(ValueError, "inventory"):
                retry.recover(root, pin, cfg["commit"])
            extra.unlink()  # synthetic test fixture only
            result = retry.recover(root, pin, cfg["commit"])
            dest = root.with_name("failed.cuda-fix-1")
            new = cli.read_plan(dest, result["plan_pin"])
            for key in ("groups", "frame_sha256", "split_locks", "audit", "pairs"):
                self.assertEqual(new[key], plan[key])
            self.assertEqual(new["recovery"]["parent_plan_pin"], pin)
            self.assertFalse((dest/"train").exists())
            self.assertEqual(before, {p: p.read_bytes() for p in root.rglob("*") if p.is_file()})
            with self.assertRaisesRegex(ValueError, "already exists"):
                retry.recover(root, pin, cfg["commit"])
