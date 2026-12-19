# SPDX-FileCopyrightText: 2026 ljm-233
# SPDX-License-Identifier: AGPL-3.0-only
"""Public synthetic V7.1.6.1 CUDA-rollout + CPU-scoring contracts. No archives."""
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
from experiments import motion_v61_score as readout
from experiments import motion_v714 as prev
from experiments import motion_v7161_bench as bench
from experiments import motion_v716_score as score
from experiments import motion_v716_data as data


class FixtureAndRecordingTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        engine.configure("cpu")
        cls.tmp = TemporaryDirectory()
        cls.addClassCleanup(cls.tmp.cleanup)
        cls.fixture_root = Path(cls.tmp.name)/"fixture"
        cls.fixture_info = bench.build_fixture(cls.fixture_root, updates=1, device="cpu")
        cls.fixture = bench.load_fixture(cls.fixture_root, cls.fixture_info["fixture_pin"])
        cls.run_root = Path(cls.tmp.name)/"test-cpu"
        cls.child = bench.score_fixture(
            cls.fixture_root, cls.fixture_info["fixture_pin"], "cpu", "test", cls.run_root)
        cls.result = json.loads((cls.run_root/"result.json").read_text())
        cls.raw = torch.load(cls.run_root/"raw.pt", map_location="cpu", weights_only=True)

    def test_fixture_is_public_inventory_and_pin(self):
        manifest = self.fixture["manifest"]
        self.assertEqual(manifest["kind"], "public_synthetic_fixture")
        self.assertTrue(manifest["public"])
        self.assertEqual(manifest["base"], bench.BASE)
        self.assertEqual(len(manifest["weights"]), 10)
        self.assertEqual(len(manifest["probes"]), 10)
        self.assertEqual(manifest["optimizer_updates"], 10)
        self.assertEqual(manifest["scoring_optimizer_updates"], 0)
        self.assertEqual(manifest["archive_reads"], 0)
        self.assertEqual(self.fixture_info["fixture_pin"],
                         bench._file_digest(self.fixture_root/"manifest.json"))
        with self.assertRaisesRegex(ValueError, "SHA|pin"):
            bench.load_fixture(self.fixture_root, "0"*64)
        with self.assertRaisesRegex(ValueError, "new fixture"):
            bench.build_fixture(self.fixture_root, updates=1, device="cpu")

    def test_cpu_child_aggregation_no_updates_and_19_checks(self):
        self.assertTrue(self.child["aggregation_ok"])
        self.assertTrue(all(v["ok"] for v in self.result["aggregation"].values()))
        self.assertEqual(self.result["scoring_optimizer_updates"], 0)
        self.assertEqual(self.result["archive_reads"], 0)
        checks = self.result["seeds"]["1"]["comparison"]["checks"]
        self.assertEqual(len(checks), len(score.CHECKLIST))
        self.assertEqual(len(checks), 19)
        self.assertEqual(self.result["checklist"]["verdict"]["passed"], None)
        self.assertEqual(set(self.raw), {"1-A", "1-B"})
        self.assertEqual(set(self.raw["1-A"]["main"]), {"clear", "noisy", "baselines"})
        self.assertIn("diagonal_clear", self.raw["1-A"]["exploratory"])

    def test_recorded_path_matches_original_scoring(self):
        model = engine.fresh(1).eval().requires_grad_(False)
        probe = score.calibrate(model, list(data.family(*data.ANCHORS[3])))
        base_case = score.make_base(data.pairs_for([0, 1, 2])[:8], 716)
        ref_main = score.evaluate_main(model, probe, base_case)
        recorded_main, raw_main, _ = bench.evaluate_main_recorded(
            bench.CpuTimingProxy(model), probe, base_case)
        diff = bench.compare_summary_values(ref_main, recorded_main)
        self.assertTrue(diff["ok"], diff["differences"])
        ref_exp = score.evaluate_exploratory(model, probe, base_case)
        recorded_exp, raw_exp, _ = bench.evaluate_exploratory_recorded(
            bench.CpuTimingProxy(model), probe, base_case)
        diff = bench.compare_summary_values(ref_exp, recorded_exp)
        self.assertTrue(diff["ok"], diff["differences"])
        agg = bench.aggregation_check_run(
            dict(main=recorded_main, exploratory=recorded_exp),
            dict(main=raw_main, exploratory=raw_exp))
        self.assertTrue(agg["ok"], agg["errors"])

    def test_boundary_matrix_and_gate_thresholds(self):
        result = bench.boundary_checks()
        self.assertTrue(result["all_passed"], result["checks"])
        self.assertTrue(result["checks"]["decode_boundaries"])
        self.assertTrue(result["checks"]["nonfinite_stops"])
        self.assertTrue(result["checks"]["hit_radius"])
        self.assertEqual(result["values"]["net"],
                         {"14": False, "15": True, "16": True})
        self.assertEqual(result["values"]["control_losses"],
                         {"5": True, "6": True, "7": False})
        self.assertEqual(result["values"]["coverages"],
                         {"569": False, "570": True, "571": True})
        self.assertFalse(result["values"]["coverage_drops"]["7"])
        self.assertTrue(result["checks"]["verdict_4_of_5"])
        self.assertTrue(result["checks"]["verdict_3_of_5"])

    def test_swapped_questions_with_equal_total_is_rejected(self):
        raw = self.raw["1-A"]["main"]["clear"]
        def copy_raw(value):
            return {k: (v.clone() if isinstance(v, torch.Tensor)
                        else (dict(v) if isinstance(v, dict) else v))
                    for k, v in value.items()}
        left = copy_raw(raw)
        right = copy_raw(raw)
        self.assertGreaterEqual(raw["n"], 2)
        left["hits"] = torch.zeros_like(raw["hits"])
        right["hits"] = torch.zeros_like(raw["hits"])
        left["hits"][0, 0], left["hits"][0, 1] = True, False
        right["hits"][0, 0], right["hits"][0, 1] = False, True
        self.assertEqual(int(left["hits"].sum()), int(right["hits"].sum()))
        diff = bench._raw_compare(left, right)
        self.assertGreater(diff["hit_diff"], 0)

    def test_tolerance_never_applies_to_discrete_rates(self):
        exact = bench.compare_summary_values(
            {"double_rate": .5, "mae_m": 1.0},
            {"double_rate": .50000001, "mae_m": 1.000001})
        self.assertFalse(exact["ok"])
        self.assertIn("/double_rate", exact["differences"][0])
        smooth = bench.compare_summary_values(
            {"mae_m": 1.0, "coverage": 1.0},
            {"mae_m": 1.000001, "coverage": 1.0})
        self.assertTrue(smooth["ok"])
        missing = bench.compare_summary_values(
            {"mae_m": None, "coverage": .95},
            {"mae_m": 1.0, "coverage": .95})
        self.assertFalse(missing["ok"])

    def test_new_budget_adequacy_and_promotion_gating(self):
        self.assertEqual(bench.FIXTURE_UPDATES, 2000)
        manifest = self.fixture["manifest"]
        self.assertEqual(manifest["train"]["model"],
                         {"latent_channels": 8, "hidden_channels": 8})
        self.assertEqual(manifest["train"]["anchors"], [4, 5, 6, 7])
        self.assertEqual(manifest["train"]["weights"]["weights"], [1.])

        def fake_result(hit_rate=.01, coverage=.99, doubles=1):
            seeds = {}
            for seed in bench.SEEDS:
                seeds[str(seed)] = {"arms": {}}
                for arm in ("A", "B"):
                    main = {}
                    for cond in ("clear", "noisy"):
                        main[cond] = {
                            str(h): dict(n=600, coverage=coverage,
                                         hit_rate=hit_rate, double_count=doubles)
                            for h in range(1, 9)
                        }
                    seeds[str(seed)]["arms"][arm] = {"main": main}
            return {"seeds": seeds}

        good = bench.natural_adequacy(fake_result())
        self.assertTrue(good["all_passed"], good["checks"])
        self.assertFalse(bench.natural_adequacy(fake_result(hit_rate=0))["all_passed"])
        self.assertFalse(bench.natural_adequacy(fake_result(doubles=0))["all_passed"])
        self.assertFalse(bench.natural_adequacy(fake_result(coverage=1))["all_passed"])
        pairs = [dict(cpu_wall_s=10., gpu_wall_s=5.) for _ in range(3)]
        common = dict(profile="public", profile_meta=bench.PROFILES["public"],
                      correctness_ok=True, boundary_ok=True, adequacy=good,
                      pairs=pairs, resources=dict(vram_fraction=.5),
                      smoke_ok=True, warmups={"cpu": 1., "cuda": 1.})
        decision = bench.promotion_decision(**common)
        self.assertTrue(decision["eligible"] and decision["suggested"])
        self.assertFalse(bench.promotion_decision(
            **{**common, "profile": "test",
               "profile_meta": bench.PROFILES["test"]})["eligible"])
        self.assertFalse(bench.promotion_decision(
            **{**common, "adequacy": {**good, "all_passed": False}})["suggested"])
        self.assertFalse(bench.promotion_decision(
            **{**common, "pairs": pairs[:2]})["eligible"])
        self.assertFalse(bench.promotion_decision(
            **{**common, "resources": {"vram_fraction": .9}})["suggested"])
        with TemporaryDirectory() as tmp:
            with self.assertRaisesRegex(ValueError, "official fixture budget"):
                bench.benchmark(self.fixture_root, self.fixture_info["fixture_pin"],
                                Path(tmp)/"bench", profile="public",
                                execute_public=True, smoke_first=False)

    def test_chunked_rollout_tail_split_pairs_and_shuffled_order(self):
        seq = torch.arange(13)
        f, s = bench.chunked_rollout(
            seq, 4, 1, lambda chunk: ([chunk.clone()], [chunk*2]))
        self.assertTrue(torch.equal(f[0], seq))
        self.assertTrue(torch.equal(s[0], seq*2))
        pair_seq = torch.arange(8)
        f, _ = bench.chunked_rollout(
            pair_seq, 3, 1, lambda chunk: ([chunk.clone()], [chunk.clone()]))
        self.assertTrue(torch.equal(f[0], pair_seq))
        self.assertTrue(torch.equal(f[0]//2, pair_seq//2))
        shuffled = torch.tensor([7, 2, 5, 0, 6, 1, 4, 3])
        f, _ = bench.chunked_rollout(
            shuffled, 3, 1, lambda chunk: ([chunk*10], [chunk.clone()]))
        self.assertTrue(torch.equal(f[0], shuffled*10))

    def test_round_pairing_uses_explicit_round_metadata(self):
        order = [(1, 0, "cpu"), (2, 0, "cuda"), (3, 0, "cpu"),
                 (1, 1, "cuda"), (3, 1, "cuda"), (2, 1, "cpu")]
        timed = [dict(pair=p, pos=pos, device=device, wall_s=1.)
                 for p, pos, device in order]
        rounds = bench._pair_timed_runs(timed)
        self.assertEqual([r["pair"] for r in rounds], [1, 2, 3])
        self.assertTrue(all(r["cpu"]["pair"] == r["pair"] == r["gpu"]["pair"]
                            for r in rounds))
        self.assertEqual([r["order"] for r in rounds],
                         ["cpu->cuda", "cuda->cpu", "cpu->cuda"])
        with self.assertRaisesRegex(ValueError, "incomplete|duplicate"):
            bench._pair_timed_runs(timed[:-1])

    def test_cuda_boundary_or_explicit_no_fallback(self):
        model = self.fixture["weights"]["1-A.pt"]
        if torch.version.cuda is None:
            with self.assertRaisesRegex(ValueError, "CUDA unavailable"):
                bench.CudaRolloutProxy(model)
            return
        try:
            engine.configure("cuda")
        except ValueError as exc:
            if "CUDA unavailable" not in str(exc):
                raise
            with self.assertRaisesRegex(ValueError, "CUDA unavailable"):
                bench.CudaRolloutProxy(model)
            return
        cpu_root = Path(self.tmp.name)/"cpu-compare"
        gpu_root = Path(self.tmp.name)/"gpu-compare"
        cpu = bench.score_fixture(self.fixture_root, self.fixture_info["fixture_pin"],
                                  "cpu", "test", cpu_root)
        gpu = bench.score_fixture(self.fixture_root, self.fixture_info["fixture_pin"],
                                  "cuda", "test", gpu_root)
        self.assertTrue(gpu["aggregation_ok"])
        cpu_run = dict(result=json.loads((cpu_root/"result.json").read_text()),
                       raw_path=str(cpu_root/"raw.pt"))
        gpu_run = dict(result=json.loads((gpu_root/"result.json").read_text()),
                       raw_path=str(gpu_root/"raw.pt"))
        comparison = bench._compare_runs(cpu_run, gpu_run)
        self.assertTrue(comparison["ok"], comparison["summary_differences"])
        self.assertEqual(comparison["raw"]["discrete_differences"], 0)
        result = gpu_run["result"]
        self.assertEqual(result["scoring_optimizer_updates"], 0)
        self.assertEqual(result["archive_reads"], 0)
        self.assertEqual(result["device"], "cuda")
        self.assertIsNotNone(result["peak_allocated_bytes"])
        self.assertIsNotNone(result["peak_reserved_bytes"])
        self.assertEqual(result["timings"]["1-A"]["main_timing"]["clear_timing"]
                         .keys() >= {"rollout_s", "decode_s"}, True)
        observed = score.make_base(data.pairs_for([0, 1, 2])[:8], 716)["clean"]
        ref_f, ref_s = prev.rollout_full(model, observed)
        proxy = bench.CudaRolloutProxy(model, batch=7)
        got_f, got_s = proxy.rollout_full(observed)
        self.assertEqual(proxy.stats["rollout_calls"], 2)  # 7 + tail 1
        self.assertGreater(proxy.stats["rollout_compute_s"], 0.)
        self.assertGreater(proxy.stats["transfer_in_s"], 0.)
        for a, b in zip(got_f, ref_f, strict=True):
            torch.testing.assert_close(a, b, atol=1e-4, rtol=1e-4)
        for a, b in zip(got_s, ref_s, strict=True):
            torch.testing.assert_close(a, b, atol=1e-4, rtol=1e-4)


if __name__ == "__main__":
    unittest.main()
