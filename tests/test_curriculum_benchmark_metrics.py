# SPDX-FileCopyrightText: 2026 ljm-233
# SPDX-License-Identifier: AGPL-3.0-only
"""Bounded, device-independent measurement contract tests."""
import unittest
from types import SimpleNamespace

try:
    import torch
except ModuleNotFoundError as exc:
    if exc.name != 'torch':
        raise
    raise unittest.SkipTest('optional PyTorch not installed') from exc

from experiments import curriculum_benchmark as bench


class BenchmarkMetrics(unittest.TestCase):
    def test_sample_quality_is_per_metric(self):
        samples = [{'gpu_pct': i, 'power_w': None} for i in range(6)]
        samples[2]['power_w'] = 17.5
        samples[3]['power_w'] = float('nan')
        out = bench._telemetry_summary(samples, 2)
        self.assertTrue(out['gpu_pct']['enough_samples_for_descriptive_stats'])
        self.assertFalse(out['power_w']['enough_samples_for_descriptive_stats'])
        self.assertEqual(out['power_w']['valid_samples'], 1)
        self.assertEqual(out['power_w']['total_samples'], 6)
        self.assertEqual(out['power_w']['sampled_max'], 17.5)
        self.assertEqual(out['gpu_pct']['samples_per_second'], 3)
        self.assertEqual(out['gpu_pct']['sampled_max'], 5)
        self.assertIsNone(out['temperature_c']['sampled_max'])

    def test_darwin_and_linux_rss_units(self):
        def sample(n):
            return SimpleNamespace(ru_maxrss=n, ru_stime=0, ru_utime=0)
        self.assertEqual(bench._peak_rss_mib(sample(2**20), 'darwin'), 1)
        self.assertEqual(bench._peak_rss_mib(sample(1024), 'linux'), 1)
        self.assertIsNone(bench._peak_rss_mib(sample(1024), 'unknown'))

    def test_unsampled_missing_and_out_of_range_numbers(self):
        out = bench._telemetry_summary([], 0)
        self.assertIsNone(out['gpu_pct']['samples_per_second'])
        for val in ('N/A', 'nan', 'inf', -1, None):
            self.assertIsNone(bench._optional_number(val))
        self.assertEqual(bench._optional_number('0'), 0)

    def test_cuda_modes_use_same_cpu_thread_budget(self):
        self.assertEqual(bench.MODES['gpu_resident'], bench.MODES['cpu_gpu'])
