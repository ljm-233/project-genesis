# SPDX-FileCopyrightText: 2026 ljm-233
# SPDX-License-Identifier: AGPL-3.0-only
"""Public synthetic V7.1.6.4 fast-path correctness regression tests."""
import gc
from hashlib import sha256
import json
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

try:
    import torch
except ModuleNotFoundError as exc:
    if exc.name != "torch":
        raise
    raise unittest.SkipTest("optional PyTorch not installed") from exc

from experiments import motion_v2_train as engine
from experiments import motion_v61_score as readout
from experiments import motion_v7161_bench as old_bench
from experiments import motion_v7162_numeric as numeric
from experiments import motion_v7163_bench as bench3
from experiments import motion_v7164_fast as fast
from experiments import motion_v716_data as data
from experiments import motion_v716_score as score

OLD_HASHES = {
    "experiments/motion_v716_score.py":
        "e88e2d9401322a6175f9391c0c8b2a30ea4888c0229a2412d354cd97a782793a",
    "experiments/motion_v7161_bench.py":
        "025ed14f65eeff16286a016b63171894dfed077c10ef6a9891e2a9def918cfba",
    "experiments/motion_v7162_numeric.py":
        "e569d805a04005ee2752dcb76e2fc14a660ebd2c281a811acb6e48bc43a72465",
    "experiments/motion_v7163_bench.py":
        "6d1922526f498e7eb64df18755f7afc051d742394589bb1aff04f0d8f065bec5",
    "docs/motion-v7-1-6-1-findings.md":
        "111d3b7e948cb52171e84b42f4f0ffd17b975ba0d3b730af3cc4765bfb7b2971",
}


def _equal_with_nan(left, right):
    if isinstance(left, torch.Tensor):
        if not isinstance(right, torch.Tensor) or left.shape != right.shape \
                or left.dtype != right.dtype:
            return False
        same = (left == right) | (torch.isnan(left) & torch.isnan(right)) \
            if left.dtype.is_floating_point else left == right
        return bool(same.all())
    if isinstance(left, dict):
        return (isinstance(right, dict) and left.keys() == right.keys()
                and all(_equal_with_nan(left[k], right[k]) for k in left))
    if isinstance(left, list):
        return (isinstance(right, list) and len(left) == len(right)
                and all(_equal_with_nan(a, b) for a, b in zip(left, right)))
    return left == right


class FastPathTests(unittest.TestCase):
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
        cls.fixture = old_bench.load_fixture(cls.fixture_root, cls.fixture_pin)
        cls.old_root = cls.root/"old"
        cls.old_info = old_bench.score_fixture(
            cls.fixture_root, cls.fixture_pin, "cpu", "test", cls.old_root)
        cls.old_result = json.loads((cls.old_root/"result.json").read_text())
        cls.old_raw = torch.load(cls.old_root/"raw.pt", map_location="cpu",
                                 weights_only=True)
        cls.fast_cpu_root = cls.root/"fast-cpu"
        cls.fast_cpu_info = fast.score_fixture_fast(
            cls.fixture_root, cls.fixture_pin, "cpu", "test", cls.fast_cpu_root,
            expected_commit=cls.current_commit, require_official=False,
            cpu_threads=6, batch_size=4)
        cls.fast_cpu_result = json.loads(
            (cls.fast_cpu_root/"result.json").read_text())
        cls.fast_cpu_raw = torch.load(
            cls.fast_cpu_root/"raw.pt", map_location="cpu", weights_only=True)
        cls.has_cuda = bool(torch.cuda.is_available()
                            and torch.version.cuda is not None)
        if cls.has_cuda:
            cls.fast_cuda_root = cls.root/"fast-cuda"
            cls.fast_cuda_info = fast.score_fixture_fast(
                cls.fixture_root, cls.fixture_pin, "cuda", "test",
                cls.fast_cuda_root, expected_commit=cls.current_commit,
                require_official=False, cpu_threads=6, batch_size=4)
            cls.fast_cuda_result = json.loads(
                (cls.fast_cuda_root/"result.json").read_text())
            cls.fast_cuda_raw = torch.load(
                cls.fast_cuda_root/"raw.pt", map_location="cpu", weights_only=True)
            cls.fast_cuda_repeat_root = cls.root/"fast-cuda-repeat"
            fast.score_fixture_fast(
                cls.fixture_root, cls.fixture_pin, "cuda", "test",
                cls.fast_cuda_repeat_root, expected_commit=cls.current_commit,
                require_official=False, cpu_threads=6, batch_size=4)
            cls.fast_cuda_repeat_result = json.loads(
                (cls.fast_cuda_repeat_root/"result.json").read_text())
            cls.fast_cuda_repeat_raw = torch.load(
                cls.fast_cuda_repeat_root/"raw.pt", map_location="cpu",
                weights_only=True)

    def test_old_reference_files_and_protocol_preserved(self):
        for rel, expected in OLD_HASHES.items():
            actual = sha256(
                (Path(__file__).resolve().parents[1]/rel).read_bytes()).hexdigest()
            self.assertEqual(actual, expected, rel)
        env = engine.configure("cpu")
        self.assertEqual(env["threads"], 1)
        self.assertEqual(torch.get_num_threads(), 1)
        self.assertEqual((old_bench.ATOL, old_bench.RTOL), (1e-5, 1e-4))

    def test_cli_cpu_threads_default_and_override(self):
        def info(*args):
            output = subprocess.check_output(
                [sys.executable, "-B", "-m", "experiments.motion_v7164_fast",
                 "info", "--device", "cpu", *args],
                cwd=Path(__file__).resolve().parents[1], text=True)
            return json.loads(output)
        self.assertEqual(info()["cpu_threads"], 6)
        self.assertEqual(info("--cpu-threads", "3")["cpu_threads"], 3)
        self.assertEqual(info("--threads", "4")["cpu_threads"], 4)
        self.assertEqual(info()["precision"], "fp32")
        self.assertFalse(info()["tf32"])
        self.assertFalse(info()["amp"])

    def test_configure_fast_flags_and_threads(self):
        previous = torch.get_num_threads()
        try:
            env = fast.configure_fast("cpu", cpu_threads=5, batch_size=17)
            self.assertEqual(env["cpu_threads"], 5)
            self.assertEqual(torch.get_num_threads(), 5)
            self.assertEqual(env["batch_size"], 17)
            self.assertEqual(env["precision"], "fp32")
            self.assertFalse(env["tf32"])
            self.assertFalse(env["amp"])
            self.assertTrue(torch.are_deterministic_algorithms_enabled())
            with self.assertRaisesRegex(ValueError, "cpu_threads"):
                fast.configure_fast("cpu", cpu_threads=0)
        finally:
            torch.set_num_threads(previous)

    def _assert_matches_reference(self, result, raw, label):
        discrete = 0
        first = None
        for key in sorted(raw):
            cmp = old_bench.compare_raw_runs(
                self.old_raw[key], raw[key])
            discrete += cmp["discrete_differences"]
            first = first or cmp["first_divergence"]
        self.assertEqual(discrete, 0, f"{label}: {first}")
        diffs = []
        for seed in self.old_result["seeds"]:
            for arm in self.old_result["seeds"][seed]["arms"]:
                a = self.old_result["seeds"][seed]["arms"][arm]
                b = result["seeds"][seed]["arms"][arm]
                cmp = old_bench.compare_summary_values(
                    a, b, f"{label}/{seed}/{arm}")
                if not cmp["ok"]:
                    diffs.extend(cmp["differences"])
        self.assertEqual(diffs, [], diffs[:10])

    def test_fast_cpu_matches_reference_small_public(self):
        self.assertTrue(self.old_info["aggregation_ok"])
        self.assertTrue(self.fast_cpu_info["aggregation_ok"])
        self.assertEqual(self.fast_cpu_result["fast_path"], True)
        self.assertEqual(self.fast_cpu_result["environment"]["cpu_threads"], 6)
        self._assert_matches_reference(
            self.fast_cpu_result, self.fast_cpu_raw, "fast-cpu")

    def test_fast_cuda_matches_reference_and_is_deterministic(self):
        if not self.has_cuda:
            with self.assertRaisesRegex(ValueError, "CUDA unavailable"):
                fast.configure_fast("cuda")
            return
        self.assertTrue(self.fast_cuda_info["aggregation_ok"])
        self.assertEqual(self.fast_cuda_result["environment"]["precision"], "fp32")
        self.assertFalse(self.fast_cuda_result["environment"]["tf32"])
        self.assertFalse(self.fast_cuda_result["environment"]["amp"])
        self.assertTrue(self.fast_cuda_result["environment"]["cuda_deterministic"])
        self.assertIsNotNone(self.fast_cuda_result["peak_reserved_bytes"])
        self._assert_matches_reference(
            self.fast_cuda_result, self.fast_cuda_raw, "fast-cuda")
        self.assertTrue(_equal_with_nan(self.fast_cuda_raw,
                                        self.fast_cuda_repeat_raw))
        a = json.loads(json.dumps(self.fast_cuda_result))
        b = json.loads(json.dumps(self.fast_cuda_repeat_result))
        for doc in (a, b):
            doc.pop("timings", None)
            doc.pop("total_wall_s", None)
            doc.pop("host_peak_rss_kb", None)
            for seed in doc["seeds"].values():
                for arm in seed["arms"].values():
                    arm["main"].pop("cost", None)
                    arm["exploratory"].pop("wall_s", None)
        self.assertEqual(a, b)

    def test_fast_scorer_keeps_rollout_tensors_resident(self):
        model = self.fixture["weights"]["1-A.pt"]
        probe = self.fixture["probes"]["1-A.pt"]
        base_cpu = old_bench.public_base("test")
        device = "cuda" if self.has_cuda else "cpu"
        scorer = fast.FastScorer(model, probe, device=device,
                                 cpu_threads=4, batch_size=3)
        base = scorer.prepare_base(base_cpu)
        self.assertEqual(base.clean.device.type, device)
        self.assertGreater(scorer.stats["resident_tensor_bytes"], 0)
        observed, _ = score.observed_history(base_cpu, "clear")
        transfers_before = scorer.stats["transfer_in_calls"]
        result = scorer._rollout_result(base, observed)
        self.assertEqual(scorer.stats["transfer_in_calls"], transfers_before+1)
        self.assertEqual(result["forecasts"][0].device.type, device)
        self.assertEqual(result["states"][0].device.type, device)
        self.assertEqual(result["xys"][0].device.type, device)
        self.assertEqual(result["flags"][0]["peak"].device.type, device)
        self.assertEqual(scorer.stats["transfer_out_calls"], 1)
        self.assertEqual(scorer.stats["rollouts"], 1)
        self.assertGreater(scorer.stats["decode_calls"], 0)
        z = result["forecasts"][0]
        xy, flags, p1, p2, gap = fast.decode_diag_fast(
            z, scorer.probe, scorer.energy)
        self.assertEqual(xy.device.type, device)
        self.assertEqual(p1.device.type, device)
        self.assertEqual(set(flags) >= {"reject_score_nonfinite", "peak"}, True)
        del scorer
        if device == "cuda":
            torch.cuda.empty_cache()

    def test_fast_diagnostics_gpu_small_public(self):
        if not self.has_cuda:
            return
        paths = numeric.calibration_paths()[:8]
        result = fast.fast_run_diagnostics(
            self.fixture, paths, seeds=(1,), arms=("A",),
            condition_filter=["main/clear"],
            diagonal_paths=data.diagonal_paths(), device="cuda", batch_size=4)
        self.assertTrue(result["fast_path"])
        self.assertEqual(result["device"], "cuda")
        self.assertEqual(set(result["stats"]["metrics"]),
                         numeric.expected_numeric_keys())
        self.assertEqual(sum(result["behavior"].values()), 0)
        self.assertEqual(numeric._stats_metric_issues(result["stats"]), [])
        self.assertEqual(set(result["stats"]["zero_crossings"]),
                         set(numeric.ZERO_CROSSING_KEYS))
        self.assertEqual(torch.get_num_threads(), 6)

    def test_coordinate_mismatch_only_x_and_only_y(self):
        xy = torch.tensor([[1., 2.], [3., 4.], [5., 6.]], dtype=torch.float64)
        both = torch.tensor([True, True, True])
        x_changed = xy.clone()
        x_changed[0, 0] += 1e-7
        mask = fast.coordinate_mismatch_mask(xy, x_changed, both)
        self.assertEqual(mask.tolist(), [True, False, False])
        y_changed = xy.clone()
        y_changed[1, 1] += 1e-7
        mask = fast.coordinate_mismatch_mask(xy, y_changed, both)
        self.assertEqual(mask.tolist(), [False, True, False])
        xy_invalid = xy.clone()
        xy_invalid[2, 0] = float("nan")
        invalid_mask = fast.coordinate_mismatch_mask(
            xy_invalid, xy, torch.tensor([True, True, False]))
        self.assertEqual(invalid_mask.tolist(), [False, False, False])

    def test_pair_mismatch_across_odd_batches_and_reference_threads(self):
        hits_c = torch.tensor([True, True, True, False, True, True])
        hits_o = torch.tensor([True, True, True, True, False, False])
        # Pair (2,3) crosses a batch boundary when batch size is 3.
        self.assertEqual(int(fast.pair_mismatch_count(hits_c, hits_o)), 2)
        paths = numeric.calibration_paths()[:8]
        base_case = score.make_base(paths, score.RULES["main_noise_seed"])
        observed, _ = score.observed_history(base_case, "clear")
        cpu_model = numeric._model_copy_from_fixture(
            self.fixture, "1-A.pt", "cpu")
        fast_model = numeric._model_copy_from_fixture(
            self.fixture, "1-A.pt", "cpu")
        probe = self.fixture["probes"]["1-A.pt"]
        seen_threads = []
        orig_energy = readout.template_energy
        orig_rollout = numeric.rollout_horizon_diag
        orig_decode = numeric.decode_diag
        def energy_wrap(*args, **kwargs):
            seen_threads.append(("energy", torch.get_num_threads()))
            return orig_energy(*args, **kwargs)
        def rollout_wrap(*args, **kwargs):
            seen_threads.append(("rollout", torch.get_num_threads()))
            return orig_rollout(*args, **kwargs)
        def decode_wrap(*args, **kwargs):
            seen_threads.append(("decode", torch.get_num_threads()))
            return orig_decode(*args, **kwargs)
        previous = torch.get_num_threads()
        try:
            fast.configure_fast("cpu", cpu_threads=4, batch_size=3)
            with patch.object(readout, "template_energy", side_effect=energy_wrap), \
                 patch.object(numeric, "rollout_horizon_diag", side_effect=rollout_wrap), \
                 patch.object(numeric, "decode_diag", side_effect=decode_wrap):
                result = fast.fast_compare_condition_pair(
                    cpu_model, fast_model, probe, base_case, observed,
                    batch_size=3, reference_cpu_threads=1)
            self.assertEqual(torch.get_num_threads(), 4)
            self.assertTrue(seen_threads)
            self.assertTrue(all(threads == 1 for _, threads in seen_threads))
            labels = {label for label, _ in seen_threads}
            self.assertEqual(labels, {"energy", "rollout", "decode"})
            self.assertEqual(result["n"], 8)
            self.assertEqual(result["behavior"]["pair_diff"], 0)
            self.assertEqual(sum(result["behavior"].values()), 0)
            self.assertEqual(set(result["stats"]["metrics"]),
                             numeric.expected_numeric_keys())
        finally:
            torch.set_num_threads(previous)

    def test_fast_diag_accumulator_fail_closed_cpu(self):
        acc = fast.FastDiagAccumulator(torch.device("cpu"))
        x = torch.tensor([1., 2., 3.], dtype=torch.float32)
        acc.compare("layer:encode", x, x.clone())
        acc.peaks("peak1", 1, x, x.clone())
        stats = acc.to_dict()
        row = stats["metrics"]["layer:encode"]
        self.assertEqual(row["count"], 3)
        self.assertEqual(row["nonfinite"], 0)
        self.assertEqual(row["zero_valid"], 0)
        self.assertEqual(row["max_abs"], 0.)
        acc.compare("layer:encode", torch.tensor([1., float("nan")]),
                    torch.tensor([1., 2.]))
        acc.compare("layer:encode", torch.tensor([1., float("nan")]),
                    torch.tensor([1., float("nan")]))
        acc.compare("layer:encode", torch.tensor([float("nan")]),
                    torch.tensor([float("nan")]))
        stats = acc.to_dict()
        row = stats["metrics"]["layer:encode"]
        self.assertEqual(row["nonfinite"], 3)
        self.assertEqual(row["nonfinite_single"], 1)
        self.assertEqual(row["nonfinite_both"], 2)
        self.assertEqual(row["zero_valid"], 1)
        self.assertTrue(any(v["reason"] in {"nonfinite_values", "zero_valid_tensor"}
                            for v in numeric._stats_metric_issues(stats)))

    def test_prepare_base_cache_identity_bounded_and_real_encoding_lifecycle(self):
        model = self.fixture["weights"]["1-A.pt"]
        probe = self.fixture["probes"]["1-A.pt"]
        paths = numeric.calibration_paths()
        bases = [score.make_base(paths[start:start+count], 716)
                 for start, count in ((0, 2), (2, 2), (4, 4), (8, 2))]
        previous = torch.get_num_threads()
        try:
            scorer = fast.FastScorer(model, probe, device="cpu",
                                     cpu_threads=4, batch_size=2)
            first = scorer.prepare_base(bases[0])
            second = scorer.prepare_base(bases[1])
            self.assertIs(scorer._base_cache[id(bases[0])][0], bases[0])
            self.assertTrue(torch.equal(first.clean.cpu(), bases[0]["clean"]))
            self.assertTrue(torch.equal(second.clean.cpu(), bases[1]["clean"]))
            # Simulate an id collision with a stale cached entry; identity
            # verification must reject it.
            stale_key = id(bases[2])
            scorer._base_cache[stale_key] = (bases[0], first)
            third = scorer.prepare_base(bases[2])
            self.assertIsNot(third, first)
            self.assertTrue(torch.equal(third.clean.cpu(), bases[2]["clean"]))
            self.assertIs(scorer._base_cache[stale_key][0], bases[2])
            for base_case in bases[3:]:
                got = scorer.prepare_base(base_case)
                self.assertTrue(torch.equal(got.clean.cpu(), base_case["clean"]))
                self.assertLessEqual(len(scorer._base_cache),
                                     fast.FastScorer.BASE_CACHE_LIMIT)
            # Release old objects and switch to a freshly created dataset.
            evicted = bases[0]
            del evicted
            bases.clear()
            gc.collect()
            fresh = score.make_base(paths[12:16], 716)
            got = scorer.prepare_base(fresh)
            self.assertTrue(torch.equal(got.clean.cpu(), fresh["clean"]))
            self.assertEqual(len(scorer._base_cache),
                             fast.FastScorer.BASE_CACHE_LIMIT)
            # Only one real-encoding cache may remain alive at a time.
            base_a = scorer.prepare_base(bases or
                                         [score.make_base(paths[:2], 716)][0])
            base_b = scorer.prepare_base(score.make_base(paths[2:4], 716))
            enc_a = scorer._real_enc(base_a)
            self.assertIs(scorer._real_base, base_a)
            enc_b = scorer._real_enc(base_b)
            self.assertIsNot(enc_a, enc_b)
            self.assertIs(scorer._real_base, base_b)
            self.assertIs(scorer._real_encodings, enc_b)
            self.assertEqual(torch.get_num_threads(), 4)
        finally:
            torch.set_num_threads(previous)

    def test_fast_rollout_batch_size_equivalence_cpu(self):
        model = self.fixture["weights"]["1-A.pt"]
        probe = self.fixture["probes"]["1-A.pt"]
        base_cpu = old_bench.public_base("test")
        observed, _ = score.observed_history(base_cpu, "clear")
        outs = []
        for batch in (1, 2, 16):
            scorer = fast.FastScorer(model, probe, device="cpu",
                                     cpu_threads=6, batch_size=batch)
            base = scorer.prepare_base(base_cpu)
            res = scorer._rollout_result(base, observed)
            outs.append(res)
        for res in outs[1:]:
            self.assertTrue(_equal_with_nan(outs[0]["xys"][0], res["xys"][0]))
            for h in range(8):
                torch.testing.assert_close(
                    outs[0]["forecasts"][h], res["forecasts"][h],
                    atol=old_bench.ATOL, rtol=old_bench.RTOL)
                torch.testing.assert_close(
                    outs[0]["states"][h], res["states"][h],
                    atol=old_bench.ATOL, rtol=old_bench.RTOL)
        # Restore the legacy reference thread count for later tests.
        torch.set_num_threads(1)


if __name__ == "__main__":
    unittest.main()
