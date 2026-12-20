# SPDX-FileCopyrightText: 2026 ljm-233
# SPDX-License-Identifier: AGPL-3.0-only
"""Public synthetic V7.1.6.2 numeric/behavior regression tests."""
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

try:
    import torch
except ModuleNotFoundError as exc:
    if exc.name != "torch":
        raise
    raise unittest.SkipTest("optional PyTorch not installed") from exc

from experiments import motion_v2_train as engine
from experiments import motion_v714 as prev
from experiments import motion_v7161_bench as base_bench
from experiments import motion_v7162_numeric as bench
from experiments import motion_v716_score as score
from experiments import motion_v716_data as data
from experiments.train_curriculum import initialization_sha


class NumericValidationTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        engine.configure("cpu")
        cls.tmp = TemporaryDirectory()
        cls.addClassCleanup(cls.tmp.cleanup)
        cls.fixture_root = Path(cls.tmp.name)/"fixture"
        cls.fixture_info = base_bench.build_fixture(
            cls.fixture_root, updates=1, device="cpu")
        cls.fixture = base_bench.load_fixture(
            cls.fixture_root, cls.fixture_info["fixture_pin"])
        cls.paths = bench.calibration_paths()[:8]
        cls.base = score.make_base(cls.paths, score.RULES["main_noise_seed"])
        cls.cpu_model = bench._model_copy_from_fixture(cls.fixture, "1-A.pt", "cpu")
        cls.probe = cls.fixture["probes"]["1-A.pt"]
        cls.energy = bench.readout.template_energy(cls.probe)

    def test_public_sets_are_new_disjoint_and_deterministic(self):
        audit = bench.audit_public_sets()
        expected = bench.expected_condition_names()
        self.assertEqual(audit["calibration"]["paths"], 200)
        self.assertEqual(audit["calibration"]["pairs"], 100)
        self.assertEqual(audit["validation"]["paths"], 600)
        self.assertEqual(audit["validation"]["pairs"], 300)
        self.assertEqual(audit["point_overlap"], 0)
        self.assertEqual(audit["frame_overlap"], 0)
        self.assertEqual(audit["conditions"]["calibration"], expected)
        self.assertEqual(audit["conditions"]["validation"], expected)
        self.assertEqual(audit["diagonal"]["point_overlap"], 0)
        self.assertEqual(audit["diagonal"]["frame_overlap"], 0)
        self.assertEqual(audit["diagonal"]["regular_point_overlap"], 0)
        self.assertEqual(audit["diagonal"]["regular_frame_overlap"], 0)
        self.assertEqual(audit["diagonal"]["legacy_point_overlap"], 0)
        self.assertEqual(audit["diagonal"]["legacy_frame_overlap"], 0)
        self.assertTrue(audit["diagonal"]["distinct"])
        self.assertEqual(audit["calibration"]["diagonal"]["paths"], 32)
        self.assertEqual(audit["validation"]["diagonal"]["paths"], 32)
        self.assertTrue(all(row["point_overlap"] == 0
                            and row["frame_overlap"] == 0
                            for row in audit["condition_overlaps"].values()))
        self.assertIn("exploratory/diagonal_clear", audit["condition_overlaps"])
        self.assertIn("exploratory/diagonal_positive_0.06",
                      audit["condition_overlaps"])
        self.assertEqual(bench.calibration_paths(), bench.calibration_paths())
        self.assertEqual(bench.validation_paths(), bench.validation_paths())
        self.assertNotEqual(bench._paths_hash(bench.calibration_diagonal_paths()),
                            bench._paths_hash(bench.validation_diagonal_paths()))
        base = score.make_base(self.paths, score.RULES["main_noise_seed"])
        cal_conditions = bench.diagnostic_conditions(
            base, bench.calibration_diagonal_paths())
        val_conditions = bench.diagnostic_conditions(
            base, bench.validation_diagonal_paths())
        self.assertEqual([name for name, _, _ in cal_conditions], expected)
        self.assertEqual([name for name, _, _ in val_conditions], expected)
        self.assertEqual(cal_conditions[-1][1]["paths"],
                         bench.calibration_diagonal_paths())
        self.assertEqual(val_conditions[-1][1]["paths"],
                         bench.validation_diagonal_paths())

    def test_behavior_exploratory_uses_requested_diagonal_family(self):
        paths = bench.validation_paths()[:8]
        base = score.make_base(paths, score.RULES["main_noise_seed"])
        diagonal = bench.validation_diagonal_paths()
        _, raw, _ = base_bench.evaluate_exploratory_recorded(
            base_bench.CpuTimingProxy(self.cpu_model), self.probe, base, diagonal)
        expected = score.make_base(diagonal, base["noise_seed"]+29)
        targets = torch.stack([t.detach().cpu().double()
                               for t in expected["targets"]], 0)
        self.assertEqual(raw["diagonal_clear"]["n"], 32)
        self.assertTrue(torch.equal(raw["diagonal_clear"]["targets"], targets))

    def test_decode_diag_matches_original_and_rollout_matches(self):
        z = self.cpu_model.encode_frame(self.base["clean"][:, 0])
        xy, flags, p1, p2, gap = bench.decode_diag(z, self.probe, self.energy)
        ref_xy, ref_flags = score._decode(z, self.probe, self.energy)
        self.assertTrue(bench._exact_tensor_equal(xy, ref_xy))
        for key in ref_flags:
            if key == "peak":
                continue
            self.assertTrue(torch.equal(flags[key], ref_flags[key]), key)
        self.assertTrue(torch.equal(p1, flags["peak"].double()))
        self.assertTrue(bool((p2 <= p1 + 1e-12).all()))
        self.assertTrue(bool((gap >= -1e-12).all()))
        diag = bench.rollout_horizon_diag(self.cpu_model, self.base["clean"])
        ref_f, ref_s = prev.rollout_full(self.cpu_model, self.base["clean"])
        for a, b in zip(diag["forecasts"], ref_f, strict=True):
            self.assertTrue(torch.equal(a, b))
        for a, b in zip(diag["states"], ref_s, strict=True):
            self.assertTrue(torch.equal(a, b))
        self.assertEqual(len(diag["encodes"]), 6)
        self.assertEqual(len(diag["initial_hidden"]), 5)
        self.assertEqual(len(diag["deltas"]), 8)

    def test_paired_diagnostics_cpu_clone_zero_and_rules(self):
        clone = bench._model_copy_from_fixture(self.fixture, "1-A.pt", "cpu")
        result = bench.compare_condition_pair(
            self.cpu_model, clone, self.probe, self.base, self.base["clean"],
            self.energy, horizon=8, batch=4)
        self.assertEqual(sum(result["behavior"].values()), 0)
        self.assertTrue(all(row["max_abs"] == 0. for row in
                            result["stats"]["metrics"].values()))
        cal = dict(paths=8, conditions=["main/clear"], seeds=[1], arms=["A"],
                   stats=result["stats"], behavior=result["behavior"], wall_s=0.)
        rules = bench.derive_numeric_rules(cal, "fixture-pin", "paths-hash")
        applied = bench.apply_numeric_rules(result["stats"], rules)
        self.assertTrue(applied["ok"], applied["violations"])
        self.assertEqual(applied["max_ratio"], 0.)
        broken = json.loads(json.dumps(result["stats"]))
        key = next(iter(broken["metrics"]))
        broken["metrics"][key]["max_abs"] = rules["keys"][key]["atol"]*2
        self.assertFalse(bench.apply_numeric_rules(broken, rules)["ok"])
        crossed = json.loads(json.dumps(result["stats"]))
        crossed["zero_crossings"]["peak1"] = 1
        self.assertFalse(bench.apply_numeric_rules(crossed, rules)["ok"])
        self.assertIn("peak1", applied["h1_h8_error_propagation"])
        self.assertEqual(len(applied["h1_h8_error_propagation"]["peak1"]["max_abs_h1_h8"]), 8)

    def test_numeric_tensors_fail_closed_and_coordinate_nan(self):
        self.assertEqual(bench._tensor_diffs(
            torch.tensor([1., float("nan")]), torch.tensor([1., 2.]))[3:],
            (1, 1, 1, 0))
        both = bench._tensor_diffs(
            torch.tensor([1., float("nan")]),
            torch.tensor([1., float("nan")]))
        self.assertEqual(both[3:], (1, 1, 0, 1))
        zero = bench._tensor_diffs(
            torch.tensor([float("nan")]), torch.tensor([float("nan")]))
        self.assertEqual(zero[3:], (0, 1, 0, 1))
        clone = bench._model_copy_from_fixture(self.fixture, "1-A.pt", "cpu")
        result = bench.compare_condition_pair(
            self.cpu_model, clone, self.probe, self.base, self.base["clean"],
            self.energy, horizon=8, batch=4)
        cal = dict(paths=8, conditions=["main/clear"], seeds=[1], arms=["A"],
                   stats=result["stats"], behavior=result["behavior"], wall_s=0.)
        rules = bench.derive_numeric_rules(cal, "fixture-pin", "paths-hash")
        key = next(iter(result["stats"]["metrics"]))
        for mutation, reason in (
                (dict(nonfinite=1, nonfinite_single=1, nonfinite_both=0),
                 "nonfinite_values"),
                (dict(nonfinite=2, nonfinite_single=0, nonfinite_both=2),
                 "nonfinite_values"),
                (dict(count=0), "zero_valid_elements"),
                (dict(zero_valid=1), "zero_valid_tensor"),
                (dict(max_abs=float("nan")), "nonfinite_metric")):
            bad = json.loads(json.dumps(result["stats"]))
            bad["metrics"][key].update(mutation)
            applied = bench.apply_numeric_rules(bad, rules)
            self.assertFalse(applied["ok"], mutation)
            self.assertTrue(any(v.get("reason") == reason
                                for v in applied["violations"]), mutation)
            if mutation.get("max_abs") is None:
                with self.assertRaisesRegex(ValueError,
                                            "invalid calibration statistics"):
                    bench.derive_numeric_rules(
                        {**cal, "stats": bad}, "fixture-pin", "paths-hash")
        missing = json.loads(json.dumps(result["stats"]))
        del missing["metrics"][key]
        self.assertFalse(bench.apply_numeric_rules(missing, rules)["ok"])
        missing_zero = json.loads(json.dumps(result["stats"]))
        del missing_zero["zero_crossings"]["peak1"]
        self.assertFalse(bench.apply_numeric_rules(missing_zero, rules)["ok"])
        missing_minimum = json.loads(json.dumps(result["stats"]))
        del missing_minimum["minima"][next(iter(missing_minimum["minima"]))]
        self.assertFalse(bench.apply_numeric_rules(missing_minimum, rules)["ok"])
        missing_rule = json.loads(json.dumps(rules))
        del missing_rule["keys"][key]
        self.assertFalse(bench.apply_numeric_rules(result["stats"],
                                                   missing_rule)["ok"])
        raw = base_bench.evaluate_main_recorded(
            base_bench.CpuTimingProxy(self.cpu_model), self.probe, self.base)[1]["clear"]
        def copy_raw():
            out = {k: (v.clone() if isinstance(v, torch.Tensor)
                       else (dict(v) if isinstance(v, dict) else v))
                   for k, v in raw.items()}
            out["xys"][0, 0] = float("nan")
            out["valid"][0, 0] = False
            out["hits"][0, 0] = False
            out["pairs"][0, 0] = False
            return out
        left, right = copy_raw(), copy_raw()
        counts, _ = bench._compare_raw_tensor_condition(left, right, "reject", True)
        self.assertEqual(sum(counts.values()), 0)
        right["xys"][0, 0, 0] = 1.
        counts, _ = bench._compare_raw_tensor_condition(left, right, "reject", True)
        self.assertGreater(counts["finite_diff"], 0)
        self.assertGreater(counts["coordinate_diff"], 0)

    def _full_checks_fixture(self):
        proto = bench.protocol()
        full_cal = bench.calibration_paths()
        full_val = bench.validation_paths()
        cal_hash = bench._paths_hash(full_cal)
        val_hash = bench._paths_hash(full_val)
        cal_diag = bench._paths_hash(bench.calibration_diagonal_paths())
        val_diag = bench._paths_hash(bench.validation_diagonal_paths())
        zero = {key: 0 for key in bench.BEHAVIOR_COUNT_KEYS}
        rules = dict(
            version=bench.VERSION, base=bench.BASE, commit=proto["commit"],
            sources=proto["sources"], protocol_digest=bench.protocol_digest(proto),
            calibration=dict(paths_hash=cal_hash, paths=200,
                             diagonal_paths=32, diagonal_sha256=cal_diag,
                             conditions=bench.expected_condition_names(),
                             seeds=list(bench.SEEDS), arms=["A", "B"]),
            keys={key: dict(atol=1e-5, rtol=1e-4,
                            calibration_max_abs=0., calibration_max_rel=0.,
                            count=1)
                  for key in bench.expected_numeric_keys()},
            zero_crossings={key: 0 for key in bench.ZERO_CROSSING_KEYS},
            calibration_behavior_diffs=dict(zero))
        diagnostics = dict(
            paths=600, diagonal_paths=32, diagonal_sha256=val_diag,
            conditions=bench.expected_condition_names(),
            seeds=list(bench.SEEDS), arms=["A", "B"], behavior=dict(zero))
        return (rules, diagnostics, full_val, val_hash, val_diag)

    def test_promotion_requires_full_protocol_and_zero_behavior(self):
        rules, diagnostics, paths, val_hash, val_diag = self._full_checks_fixture()
        good_behavior = dict(passed=True)
        good_numeric = dict(passed=True)
        checks = bench.promotion_checks(
            rules, diagnostics, good_behavior, good_numeric, True, paths,
            val_hash, val_diag, bench.SEEDS, ("A", "B"))
        self.assertTrue(all(checks.values()), checks)
        mutations = [
            lambda: rules["calibration"].update(paths=199),
            lambda: rules["calibration"].update(seeds=[1, 2, 3, 4]),
            lambda: rules["calibration"].update(arms=["A"]),
            lambda: rules["calibration"]["conditions"].pop(),
            lambda: rules["calibration"].update(diagonal_sha256="0"*64),
            lambda: rules["keys"].pop(next(iter(rules["keys"]))),
            lambda: rules.update(protocol_digest="0"*64),
            lambda: rules["calibration_behavior_diffs"].update(valid_diff=1),
            lambda: diagnostics.update(paths=599),
            lambda: diagnostics.update(diagonal_sha256="0"*64),
            lambda: diagnostics["conditions"].pop(),
            lambda: diagnostics.update(seeds=[1, 2, 3]),
            lambda: diagnostics.update(arms=["A"]),
            lambda: diagnostics["behavior"].update(valid_diff=1),
        ]
        for mutate in mutations:
            bad_rules = json.loads(json.dumps(rules))
            bad_diag = json.loads(json.dumps(diagnostics))
            original = (rules, diagnostics)
            rules, diagnostics = bad_rules, bad_diag
            mutate()
            bad = bench.promotion_checks(
                bad_rules, bad_diag, good_behavior, good_numeric, True,
                paths, val_hash, val_diag, bench.SEEDS, ("A", "B"))
            self.assertFalse(all(bad.values()))
            rules, diagnostics = original
        self.assertFalse(all(bench.promotion_checks(
            rules, diagnostics, dict(passed=False), good_numeric, True, paths,
            val_hash, val_diag, bench.SEEDS, ("A", "B")).values()))
        self.assertFalse(all(bench.promotion_checks(
            rules, diagnostics, good_behavior, dict(passed=False), True, paths,
            val_hash, val_diag, bench.SEEDS, ("A", "B")).values()))
        self.assertFalse(all(bench.promotion_checks(
            rules, diagnostics, good_behavior, good_numeric, False, paths,
            val_hash, val_diag, bench.SEEDS, ("A", "B")).values()))
        self.assertFalse(all(bench.promotion_checks(
            rules, diagnostics, good_behavior, good_numeric, True, paths[:4],
            bench._paths_hash(paths[:4]), val_diag, bench.SEEDS,
            ("A", "B")).values()))

    def test_behavior_comparator_requires_exact_coordinates(self):
        raw = base_bench.evaluate_main_recorded(
            base_bench.CpuTimingProxy(self.cpu_model), self.probe,
            self.base)[1]["clear"]
        exact = {k: (v.clone() if isinstance(v, torch.Tensor)
                     else (dict(v) if isinstance(v, dict) else v))
                 for k, v in raw.items()}
        counts, first = bench._compare_raw_tensor_condition(
            raw, exact, "exact", True)
        self.assertEqual(sum(counts.values()), 0)
        altered = {k: (v.clone() if isinstance(v, torch.Tensor)
                       else (dict(v) if isinstance(v, dict) else v))
                   for k, v in raw.items()}
        altered["xys"] = raw["xys"].clone()
        valid = torch.isfinite(altered["xys"]).all(-1)
        if bool(valid.any()):
            idx = valid.nonzero()[0].tolist()
            altered["xys"][tuple(idx)] += 1e-7
            counts, first = bench._compare_raw_tensor_condition(
                raw, altered, "altered", True)
            self.assertGreater(counts["coordinate_diff"], 0)
        # Numeric-only fields are excluded from behavior summary comparison.
        self.assertEqual(bench._behavior_summary_diff(
            {"feature_rmse": 1., "coverage": .95},
            {"feature_rmse": 9., "coverage": .95}), [])
        self.assertTrue(bench._behavior_summary_diff(
            {"coverage": .95}, {"coverage": .9499999}))

    def test_eligible_semantics_and_noise_rule_text(self):
        self.assertIn("50% of windows overall", base_bench.FIXTURE_NOISE_RULE)
        self.assertIn("not fixed per batch", base_bench.FIXTURE_NOISE_RULE)
        pairs = [dict(cpu_wall_s=10., gpu_wall_s=5.) for _ in range(3)]
        meta = base_bench.PROFILES["public"]
        common = dict(profile="public", profile_meta=meta, correctness_ok=True,
                      boundary_ok=True, adequacy=dict(all_passed=True),
                      pairs=pairs, resources=dict(vram_fraction=.5),
                      smoke_ok=True, warmups={"cpu": 1., "cuda": 1.})
        good = base_bench.promotion_decision(**common)
        self.assertTrue(good["eligible"] and good["suggested"])
        slow = base_bench.promotion_decision(
            **{**common, "pairs": [dict(cpu_wall_s=10., gpu_wall_s=9.)]*3})
        self.assertTrue(slow["eligible"])
        self.assertFalse(slow["suggested"])
        bad_adequacy = base_bench.promotion_decision(
            **{**common, "adequacy": dict(all_passed=False)})
        self.assertFalse(bad_adequacy["eligible"])
        self.assertFalse(bad_adequacy["suggested"])
        non_public = base_bench.promotion_decision(
            **{**common, "profile": "test",
               "profile_meta": base_bench.PROFILES["test"]})
        self.assertFalse(non_public["eligible"])

    def test_cuda_diagnostics_and_rule_lock_or_explicit_failure(self):
        if torch.version.cuda is None or not torch.cuda.is_available():
            with self.assertRaisesRegex(ValueError, "CUDA unavailable"):
                bench.run_diagnostics(self.fixture, self.paths, seeds=(1,),
                                      arms=("A",),
                                      condition_filter=["main/clear"])
            return
        result = bench.run_diagnostics(
            self.fixture, self.paths, seeds=(1,), arms=("A",),
            condition_filter=["main/clear", "exploratory/positive_0.01"])
        self.assertEqual(sum(result["behavior"].values()), 0)
        self.assertIn("peak1/h1", result["stats"]["metrics"])
        self.assertIn("layer:forecast/h8", result["stats"]["metrics"])
        self.assertIn("layer:learned_image", result["stats"]["metrics"])
        self.assertIn("layer:transition_initial", result["stats"]["metrics"])
        # Calibration locks rules; validation must not modify them or accept tampering.
        fixture_pin = self.fixture_info["fixture_pin"]
        cal = bench.calibrate_numeric(
            self.fixture_root, fixture_pin, Path(self.tmp.name)/"ncal",
            limit_paths=4, seeds=(1,), arms=("A",), require_official=False)
        rules_path = Path(self.tmp.name)/"ncal"/"numeric_rules.json"
        self.assertEqual(bench._digest(rules_path), cal["rules_pin"])
        before = rules_path.read_bytes()
        val = bench.validate_numeric(
            self.fixture_root, fixture_pin, rules_path, cal["rules_pin"],
            Path(self.tmp.name)/"nval", limit_paths=4, seeds=(1,),
            arms=("A",), require_official=False, do_behavior=False)
        self.assertEqual(rules_path.read_bytes(), before)
        numeric = val["summary"]["decisions"]["numeric_stability"]
        self.assertIsInstance(numeric["passed"], bool)
        if not numeric["passed"]:
            self.assertTrue(numeric["violations"])
        self.assertIn("max_ratio", numeric)
        self.assertNotEqual(val["summary"]["validation_sha256"],
                            cal["calibration_sha256"])
        self.assertIsNone(val["summary"]["decisions"]["behavior_equivalence"]["passed"])
        self.assertFalse(val["summary"]["eligible_for_performance"])
        self.assertFalse(cal["calibration_complete"])
        self.assertFalse(val["summary"]["protocol_complete"])
        self.assertTrue(val["summary"]["promotion_reasons"])
        self.assertEqual(cal["calibration_diagonal_sha256"],
                         bench._paths_hash(bench.calibration_diagonal_paths()))
        self.assertEqual(val["summary"]["validation"]["diagonal_sha256"],
                         bench._paths_hash(bench.validation_diagonal_paths()))
        self.assertTrue(all(value is True or value is False
                            for value in val["summary"]["protocol_checks"].values()))
        with TemporaryDirectory() as tmp:
            tampered = Path(tmp)/"rules.json"
            tampered.write_bytes(before + b"\n")
            with self.assertRaisesRegex(ValueError, "rules SHA mismatch"):
                bench.validate_numeric(
                    self.fixture_root, fixture_pin, tampered, cal["rules_pin"],
                    Path(tmp)/"out", limit_paths=4, seeds=(1,), arms=("A",),
                    require_official=False, do_behavior=False)


if __name__ == "__main__":
    unittest.main()
