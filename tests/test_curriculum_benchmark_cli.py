# SPDX-FileCopyrightText: 2026 ljm-233
# SPDX-License-Identifier: AGPL-3.0-only
"""Exercise the synthetic benchmark without touching the private curriculum."""

import importlib.util
import json
import math
import os
from pathlib import Path
import subprocess
import sys
import unittest


@unittest.skipUnless(importlib.util.find_spec("torch"), "optional PyTorch not installed")
class CurriculumBenchmarkCLI(unittest.TestCase):
    def command(self, *args):
        root = Path(__file__).resolve().parent.parent
        env = {**os.environ, "CUDA_VISIBLE_DEVICES": "", "OMP_NUM_THREADS": "1",
               "MKL_NUM_THREADS": "1", "PYTHONDONTWRITEBYTECODE": "1"}
        return subprocess.run(
            [sys.executable, "-B", *args], cwd=root, env=env, capture_output=True,
            text=True, timeout=45,
        )

    def test_public_cpu_benchmark_smoke_does_not_save_weights(self):
        result = self.command("-c", """
import json
from experiments.curriculum_benchmark import run
print(json.dumps(run("cpu1", warmup=1, steps=1), allow_nan=False))
""")
        self.assertEqual(result.returncode, 0, result.stderr)
        out = json.loads(result.stdout)
        self.assertEqual((out["device"], out["warmup"], out["steps"]), ("cpu", 1, 1))
        self.assertFalse(out["weights_saved"])
        self.assertTrue(math.isfinite(out["first_loss"]))
        self.assertGreater(out["samples_per_s"], 0)

    def test_requested_cuda_fails_fast_instead_of_using_cpu(self):
        result = self.command(
            "-m", "experiments.curriculum_benchmark", "gpu_resident", "--execute",
        )
        self.assertNotEqual(result.returncode, 0)
        self.assertRegex(result.stderr, r"CUDA (?:不可用|unavailable)")
        self.assertEqual(result.stdout, "")
