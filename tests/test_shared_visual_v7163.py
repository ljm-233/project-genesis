# SPDX-FileCopyrightText: 2026 ljm-233
# SPDX-License-Identifier: AGPL-3.0-only
"""Public synthetic V7.1.6.3 performance-benchmark regression tests."""
from hashlib import sha256
import json
from pathlib import Path
import shutil
from tempfile import TemporaryDirectory
import unittest

try:
    import torch
except ModuleNotFoundError as exc:
    if exc.name != "torch":
        raise
    raise unittest.SkipTest("optional PyTorch not installed") from exc

from experiments import motion_v2_train as engine
from experiments import motion_v7161_bench as old_bench
from experiments import motion_v7162_numeric as numeric
from experiments import motion_v7163_bench as bench
from experiments import motion_v716_score as score
from experiments.motion_v2_data import SEEDS

OLD_HASHES = {
    "experiments/motion_v7161_bench.py": "025ed14f65eeff16286a016b63171894dfed077c10ef6a9891e2a9def918cfba",
    "experiments/motion_v7162_numeric.py": "e569d805a04005ee2752dcb76e2fc14a660ebd2c281a811acb6e48bc43a72465",
    "docs/motion-v7-1-6-1-findings.md": "111d3b7e948cb52171e84b42f4f0ffd17b975ba0d3b730af3cc4765bfb7b2971",
}


def _write_json(path: Path, obj: dict) -> str:
    path.write_text(json.dumps(obj, indent=2, allow_nan=False)+"\n")
    return sha256(path.read_bytes()).hexdigest()


def _clone_bundle(value):
    if isinstance(value, dict):
        return {k: _clone_bundle(v) for k, v in value.items()}
    if isinstance(value, list):
        return [_clone_bundle(v) for v in value]
    if isinstance(value, torch.Tensor):
        return value.clone()
    return value


class PerformanceBenchmarkTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        engine.configure("cpu")
        cls.tmp = TemporaryDirectory()
        cls.addClassCleanup(cls.tmp.cleanup)
        cls.root = Path(cls.tmp.name)
        cls.current_commit = old_bench._git_head()
        cls.fixture_root = cls.root/"fixture"
        cls.fixture_info = old_bench.build_fixture(
            cls.fixture_root, updates=1, device="cpu")
        cls.fixture_pin = cls.fixture_info["fixture_pin"]
        cls.score_root = cls.root/"cpu-test-run"
        cls.score_info = bench.score_fixture(
            cls.fixture_root, cls.fixture_pin, "cpu", "test", cls.score_root,
            expected_commit=cls.current_commit, require_official=False)
        cls.score_result = json.loads((cls.score_root/"result.json").read_text())
        cls.score_raw = bench._load_raw(str(cls.score_root/"raw.pt"))
        # Build a valid locked-rule and full-validation provenance fixture.
        fixture = bench.load_reused_fixture(
            cls.fixture_root, cls.fixture_pin, expected_commit=cls.current_commit,
            require_official=False)
        paths = numeric.calibration_paths()[:8]
        base = score.make_base(paths, score.RULES["main_noise_seed"])
        model = numeric._model_copy_from_fixture(fixture, "1-A.pt", "cpu")
        probe = fixture["probes"]["1-A.pt"]
        energy = numeric.readout.template_energy(probe)
        compare = numeric.compare_condition_pair(
            model, model, probe, base, base["clean"], energy, horizon=8, batch=4)
        cls.stats = compare["stats"]
        proto = bench.accepted_numeric_protocol()
        cls.proto = proto
        cal_diag = numeric._paths_hash(numeric.calibration_diagonal_paths())
        val_paths = numeric.validation_paths()
        val_hash = numeric._paths_hash(val_paths)
        val_diag = numeric._paths_hash(numeric.validation_diagonal_paths())
        zeros = {key: 0 for key in numeric.BEHAVIOR_COUNT_KEYS}
        cls.zeros = zeros
        rules = dict(
            version=numeric.VERSION, base=numeric.BASE, commit=bench.BASE,
            sources=proto["sources"], fixture_pin=cls.fixture_pin,
            protocol_digest=numeric.protocol_digest(proto),
            calibration=dict(
                paths_hash=numeric._paths_hash(numeric.calibration_paths()),
                paths=numeric.CALIBRATION_PATHS,
                diagonal_paths=numeric.DIAGONAL_PATHS,
                diagonal_sha256=cal_diag,
                conditions=numeric.expected_condition_names(),
                seeds=list(SEEDS), arms=["A", "B"]),
            safety_factor=numeric.SAFETY_FACTOR,
            floor_atol=numeric.FLOOR_ATOL, floor_rtol=numeric.FLOOR_RTOL,
            keys={key: dict(atol=1e-5, rtol=1e-4,
                            calibration_max_abs=cls.stats["metrics"][key]["max_abs"],
                            calibration_max_rel=cls.stats["metrics"][key]["max_rel"],
                            count=cls.stats["metrics"][key]["count"])
                  for key in numeric.expected_numeric_keys()},
            zero_crossings={key: 0 for key in numeric.ZERO_CROSSING_KEYS},
            calibration_minima=cls.stats["minima"],
            calibration_behavior_diffs=dict(zeros),
            formula="locked test fixture",
        )
        cls.rules = rules
        cls.assets_root = cls.root/"assets"
        cls.assets_root.mkdir()
        cls.rules_path = cls.assets_root/"numeric_rules.json"
        cls.rules_pin = _write_json(cls.rules_path, rules)
        cls.validation_root = cls.assets_root/"validation"
        cls.validation_root.mkdir()
        cls.metrics_path = cls.validation_root/"numeric_metrics.json"
        cls.metrics_pin = _write_json(cls.metrics_path, cls.stats)
        applied = numeric.apply_numeric_rules(cls.stats, rules)
        assert applied["ok"], applied["violations"]
        behavior = dict(
            passed=True, counts=dict(zeros), first_diff=None,
            summary_diffs=[], comparison_diffs=[], verdict_diff=[],
            diagnostic_behavior=dict(zeros), diagnostic_behavior_ok=True,
            diagonal_paths=numeric.DIAGONAL_PATHS, diagonal_sha256=val_diag)
        numeric_decision = dict(applied)
        numeric_decision.update(
            passed=True, validation_paths=numeric.VALIDATION_PATHS,
            validation_sha256=val_hash,
            validation_diagonal_paths=numeric.DIAGONAL_PATHS,
            validation_diagonal_sha256=val_diag,
            diagnostic_behavior=dict(zeros))
        diag = dict(paths=numeric.VALIDATION_PATHS,
                    diagonal_paths=numeric.DIAGONAL_PATHS,
                    diagonal_sha256=val_diag,
                    conditions=numeric.expected_condition_names(),
                    seeds=list(SEEDS), arms=["A", "B"], behavior=dict(zeros))
        checks = numeric.promotion_checks(
            rules, diag, behavior, numeric_decision, True, val_paths,
            val_hash, val_diag, SEEDS, ("A", "B"), proto)
        assert all(checks.values()), checks
        summary = dict(
            version=numeric.VERSION, commit=bench.BASE,
            fixture_pin=cls.fixture_pin, rules_pin=cls.rules_pin,
            validation_paths=numeric.VALIDATION_PATHS,
            validation_sha256=val_hash,
            calibration=dict(rules["calibration"]),
            calibration_behavior_ok=True,
            validation=dict(paths=numeric.VALIDATION_PATHS, sha256=val_hash,
                            diagonal_paths=numeric.DIAGONAL_PATHS,
                            diagonal_sha256=val_diag,
                            conditions=numeric.expected_condition_names(),
                            seeds=list(SEEDS), arms=["A", "B"]),
            protocol_digest=numeric.protocol_digest(proto),
            protocol_checks=checks, promotion_reasons=[],
            protocol_complete=True,
            decisions=dict(
                behavior_equivalence=behavior,
                numeric_stability=numeric_decision,
                performance_benefit=dict(
                    passed=None, status="not_evaluated",
                    reason="test", thresholds=proto["performance"])),
            eligible_for_performance=True,
            performance_status="not_evaluated_here",
            archive_reads=0, optimizer_updates=0, wall_s=0.,
            numeric_metrics_pin=cls.metrics_pin)
        cls.summary = summary
        cls.validation_pin = _write_json(
            cls.validation_root/"summary.json", summary)
        (cls.validation_root/"summary.sha256").write_text(
            cls.validation_pin+"\n")

    def test_old_protocol_and_failure_record_hashes_preserved(self):
        for rel, expected in OLD_HASHES.items():
            actual = sha256((Path(__file__).resolve().parents[1]/rel).read_bytes()).hexdigest()
            self.assertEqual(actual, expected, rel)
        self.assertEqual(old_bench.VERSION, "genesis-motion-v7.1.6.1")
        self.assertEqual((old_bench.ATOL, old_bench.RTOL), (1e-5, 1e-4))
        self.assertEqual(bench.PROMOTION, old_bench.PROMOTION)
        self.assertEqual(bench.PROMOTION["min_speedup"], 1.5)
        self.assertEqual(bench.PROMOTION["max_vram_fraction"], .70)
        self.assertEqual(bench.PROMOTION["required_rounds"], 3)

    def test_fixture_loader_checks_baseline_commit_and_digests(self):
        fixture = bench.load_reused_fixture(
            self.fixture_root, self.fixture_pin,
            expected_commit=self.current_commit, require_official=False)
        self.assertEqual(fixture["manifest"]["commit"], self.current_commit)
        with self.assertRaisesRegex(ValueError, "pin file mismatch"):
            bench.load_reused_fixture(
                self.fixture_root, "0"*64,
                expected_commit=self.current_commit, require_official=False)
        with self.assertRaisesRegex(ValueError, "fixture commit mismatch"):
            bench.load_reused_fixture(
                self.fixture_root, self.fixture_pin,
                expected_commit="0"*40, require_official=False)
        with self.assertRaisesRegex(ValueError, "accepted V7.1.6.2 baseline"):
            bench.load_reused_fixture(
                self.fixture_root, self.fixture_pin,
                expected_commit="0"*40, require_official=True)

    def test_reused_assets_verify_and_tampering_rejected(self):
        assets = bench.verify_reused_assets(
            self.fixture_root, self.fixture_pin,
            self.rules_path, self.rules_pin,
            self.validation_root, self.validation_pin,
            expected_commit=self.current_commit, require_official=False)
        self.assertEqual(assets["provenance"]["baseline"], bench.BASE)
        self.assertTrue(all(assets["rules_checks"].values()))
        self.assertTrue(all(assets["validation"]["checks"].values()))
        self.assertEqual(assets["validation"]["metrics_pin"], self.metrics_pin)
        with self.assertRaisesRegex(ValueError, "rules SHA mismatch"):
            bench.verify_locked_rules(
                self.rules_path, "0"*64, self.fixture_pin)
        with self.assertRaisesRegex(ValueError, "validation pin file mismatch"):
            bench.verify_validation_result(
                self.validation_root, "0"*64, self.fixture_pin,
                self.rules_path, self.rules_pin, self.rules, self.proto)
        bad_rules = json.loads(json.dumps(self.rules))
        bad_rules["calibration"]["paths"] = 199
        with TemporaryDirectory() as tmp:
            bad_path = Path(tmp)/"rules.json"
            bad_pin = _write_json(bad_path, bad_rules)
            with self.assertRaisesRegex(ValueError, "incomplete locked numeric"):
                bench.verify_locked_rules(bad_path, bad_pin, self.fixture_pin)
            copy = Path(tmp)/"validation"
            shutil.copytree(self.validation_root, copy)
            (copy/"numeric_metrics.json").write_text(
                (copy/"numeric_metrics.json").read_text()+"\n")
            with self.assertRaisesRegex(ValueError, "numeric metrics SHA"):
                bench.verify_validation_result(
                    copy, self.validation_pin, self.fixture_pin,
                    self.rules_path, self.rules_pin, self.rules, self.proto)
            copy2 = Path(tmp)/"validation2"
            shutil.copytree(self.validation_root, copy2)
            bad_summary = json.loads((copy2/"summary.json").read_text())
            bad_summary["eligible_for_performance"] = False
            bad_pin = _write_json(copy2/"summary.json", bad_summary)
            (copy2/"summary.sha256").write_text(bad_pin+"\n")
            with self.assertRaisesRegex(ValueError, "not a complete eligible"):
                bench.verify_validation_result(
                    copy2, bad_pin, self.fixture_pin,
                    self.rules_path, self.rules_pin, self.rules, self.proto)

    def test_scoring_and_strict_behavior_comparison(self):
        self.assertTrue(self.score_info["aggregation_ok"])
        self.assertEqual(self.score_result["version"], bench.VERSION)
        self.assertEqual(self.score_result["baseline"], bench.BASE)
        self.assertEqual(self.score_result["scoring_optimizer_updates"], 0)
        self.assertEqual(self.score_result["archive_reads"], 0)
        bundle = bench.behavior_bundle(self.score_result, self.score_raw)
        same = numeric.compare_behavior_runs(bundle, _clone_bundle(bundle))
        self.assertTrue(same["ok"], same)
        altered = _clone_bundle(bundle)
        xys = altered["raws"]["1-A"]["main"]["clear"]["xys"]
        valid = torch.isfinite(xys).all(-1)
        self.assertTrue(bool(valid.any()))
        idx = valid.nonzero()[0].tolist()
        xys[tuple(idx)] += 1e-7
        diff = numeric.compare_behavior_runs(bundle, altered)
        self.assertFalse(diff["ok"])
        self.assertGreater(diff["counts"]["coordinate_diff"], 0)

    def test_diagnostic_verification_fail_closed(self):
        diagonal = numeric._paths_hash(bench.data.diagonal_paths())
        diagnostic = dict(
            version=bench.VERSION, baseline=bench.BASE,
            fixture_pin=self.fixture_pin, profile="test",
            paths=len(old_bench.public_paths("test")),
            path_sha256=numeric._paths_hash(old_bench.public_paths("test")),
            diagonal_paths=numeric.DIAGONAL_PATHS,
            diagonal_sha256=diagonal,
            conditions=numeric.expected_condition_names(),
            seeds=list(bench.PROFILES["test"]["seeds"]),
            arms=list(bench.PROFILES["test"]["arms"]),
            behavior=dict(self.zeros), stats=self.stats)
        good = bench.verify_diagnostic_result(
            diagnostic, self.rules, "test", self.fixture_pin,
            expected_commit=self.current_commit, require_official=False)
        self.assertTrue(good["ok"], good)
        bad_behavior = json.loads(json.dumps(diagnostic))
        bad_behavior["behavior"]["valid_diff"] = 1
        bad = bench.verify_diagnostic_result(
            bad_behavior, self.rules, "test", self.fixture_pin)
        self.assertFalse(bad["ok"])
        self.assertFalse(bad["diagnostic_behavior_ok"])
        bad_numeric = json.loads(json.dumps(diagnostic))
        key = next(iter(bad_numeric["stats"]["metrics"]))
        bad_numeric["stats"]["metrics"][key]["nonfinite"] = 1
        bad = bench.verify_diagnostic_result(
            bad_numeric, self.rules, "test", self.fixture_pin)
        self.assertFalse(bad["ok"])
        self.assertFalse(bad["numeric_ok"])
        bad_diag = json.loads(json.dumps(diagnostic))
        bad_diag["diagonal_sha256"] = "0"*64
        with self.assertRaisesRegex(ValueError, "diagonal inventory"):
            bench.verify_diagnostic_result(
                bad_diag, self.rules, "test", self.fixture_pin)

    def test_timing_rows_exclude_diagnostic_overhead_and_promotion(self):
        rounds = [
            dict(pair=i, order="cpu->cuda",
                 cpu=dict(wall_s=10.+i, diagnostic_overhead=999.),
                 gpu=dict(wall_s=5.+i/2, diagnostic_overhead=999.))
            for i in range(1, 4)
        ]
        rows = bench._timing_rows(rounds)
        self.assertEqual([r["pair"] for r in rows], [1, 2, 3])
        self.assertTrue(all(r["speedup"] == r["cpu_wall_s"]/r["gpu_wall_s"]
                            for r in rows))
        self.assertTrue(all(set(r) == {"pair", "order", "cpu_wall_s",
                                       "gpu_wall_s", "speedup"} for r in rows))
        pairs = [dict(cpu_wall_s=10., gpu_wall_s=5.) for _ in range(3)]
        meta = old_bench.PROFILES["public"]
        common = dict(
            profile="public", profile_meta=meta, correctness_ok=True,
            boundary_ok=True, adequacy=dict(all_passed=True), pairs=pairs,
            resources=dict(vram_fraction=.5), smoke_ok=True,
            warmups={"cpu": 1., "cuda": 1.},
            verification_checks=dict(all_verification_ok=True))
        decision = bench.promotion_decision(**common)
        self.assertTrue(decision["eligible"] and decision["suggested"])
        self.assertTrue(decision["thresholds_preserved"])
        failed = bench.promotion_decision(
            **{**common, "verification_checks": dict(all_verification_ok=False)})
        self.assertFalse(failed["eligible"])
        self.assertFalse(failed["suggested"])
        test_profile = bench.promotion_decision(
            **{**common, "profile": "test",
               "profile_meta": old_bench.PROFILES["test"]})
        self.assertFalse(test_profile["eligible"])
        slow = bench.promotion_decision(
            **{**common, "pairs": [dict(cpu_wall_s=10., gpu_wall_s=9.)]*3})
        self.assertTrue(slow["eligible"])
        self.assertFalse(slow["suggested"])
        high_vram = bench.promotion_decision(
            **{**common, "resources": dict(vram_fraction=.71)})
        self.assertTrue(high_vram["eligible"])
        self.assertFalse(high_vram["suggested"])

    def test_failure_summary_and_gate_fail_closed(self):
        checks = bench._formal_verification_checks(
            None, [], [], {}, False, False)
        self.assertFalse(checks["all_verification_ok"])
        self.assertFalse(checks["smoke_strict_behavior_ok"])
        self.assertFalse(checks["formal_numeric_rules_ok"])
        with TemporaryDirectory() as tmp:
            root = Path(tmp)/"failed"
            root.mkdir()
            out = bench._write_failure_summary(
                root, "a"*64, self.fixture_pin, self.rules_pin,
                self.validation_pin, "smoke_verification_failed",
                "synthetic failure", dict(stage="test"))
            self.assertEqual(out["failure"]["valid"], False)
            self.assertEqual(out["failure"]["status"],
                             "smoke_verification_failed")
            self.assertTrue((root/"failure.json").is_file())
            self.assertEqual(sha256((root/"failure.json").read_bytes()).hexdigest(),
                             out["failure_pin"])

    def test_benchmark_requires_public_execution_flag(self):
        with TemporaryDirectory() as tmp:
            with self.assertRaisesRegex(ValueError, "execute-public"):
                bench.benchmark(
                    self.fixture_root, self.fixture_pin,
                    self.rules_path, self.rules_pin,
                    self.validation_root, self.validation_pin,
                    Path(tmp)/"out", profile="public", execute_public=False,
                    expected_commit=self.current_commit,
                    require_official=False)


if __name__ == "__main__":
    unittest.main()
