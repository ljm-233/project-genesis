# SPDX-FileCopyrightText: 2026 ljm-233
# SPDX-License-Identifier: AGPL-3.0-only

import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

from scripts import measure_training


SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "measure_training.py"


class MeasureTrainingTests(unittest.TestCase):
    def setUp(self):
        scratch = tempfile.TemporaryDirectory(prefix="genesis measure ")
        self.addCleanup(scratch.cleanup)
        self.output = Path(scratch.name) / "profile dir" / "profile.json"

    def run_wrapper(self, *command, phase="train", env=None):
        return subprocess.run(
            [sys.executable, str(SCRIPT), "--output", str(self.output), "--phase", phase,
             "--", *command],
            capture_output=True, text=True, env=env, timeout=15,
        )

    def read_profile(self):
        return json.loads(self.output.read_text(encoding="utf-8"))

    def test_entry_point_records_real_work_without_metadata(self):
        work = (
            "import time; data = bytearray(32 * 1024 * 1024); "
            "data[::4096] = b'x' * (len(data) // 4096); "
            "end = time.process_time() + 0.05\n"
            "while time.process_time() < end: pass\n"
            "print('child output')"
        )
        completed = self.run_wrapper(sys.executable, "-c", work, "secret-argv-sentinel",
                                     env={**os.environ, "HOSTNAME": "secret-host-sentinel",
                                          "TEST_PRIVATE_VALUE": "secret-env-sentinel"})
        self.assertEqual(completed.returncode, 0, completed.stderr)
        self.assertEqual(completed.stdout.splitlines(), ["child output"])
        text = self.output.read_text(encoding="utf-8")
        self.assertNotIn("secret-", text)
        self.assertNotIn("child output", text)
        self.assertNotIn(str(self.output.parent), text)

        result = self.read_profile()
        self.assertEqual(set(result), {
            "schema_version", "phase", "exit_code", "wall_seconds", "process_usage_source",
            "cpu_user_seconds", "cpu_system_seconds", "peak_rss_bytes", "system_memory", "gpu",
        })
        self.assertEqual(result["schema_version"], 1)
        self.assertEqual(result["phase"], "train")
        self.assertEqual(result["exit_code"], 0)
        self.assertGreaterEqual(result["wall_seconds"], 0.035)
        if result["process_usage_source"] == "wait4":
            self.assertGreater(result["cpu_user_seconds"] + result["cpu_system_seconds"], 0.03)
            if result["peak_rss_bytes"] is not None:
                self.assertGreaterEqual(result["peak_rss_bytes"], 32 * 1024 * 1024)
        else:
            self.assertIsNone(result["cpu_user_seconds"])
            self.assertIsNone(result["cpu_system_seconds"])
            self.assertIsNone(result["peak_rss_bytes"])
        self.assertEqual(result["gpu"], {"status": "not_measured", "peak_memory_bytes": None})
        for moment in ("before", "after"):
            memory = result["system_memory"][moment]
            self.assertEqual(set(memory), {"available_ram_bytes", "free_swap_bytes"})
            for value in memory.values():
                self.assertTrue(value is None or type(value) is int and value >= 0)

    def test_failure_status_overwrites_complete_profile(self):
        self.assertEqual(self.run_wrapper(sys.executable, "-c", "pass").returncode, 0)
        result = self.run_wrapper(sys.executable, "-c", "raise SystemExit(7)", phase="reload")
        self.assertEqual(result.returncode, 7, result.stderr)
        self.assertEqual(self.read_profile()["exit_code"], 7)
        self.assertEqual(self.read_profile()["phase"], "reload")
        self.assertEqual(list(self.output.parent.iterdir()), [self.output])

    @unittest.skipIf(os.name == "nt", "POSIX exit status convention")
    def test_signal_is_reported_as_shell_status(self):
        result = self.run_wrapper(sys.executable, "-c",
                                  "import os, signal; os.kill(os.getpid(), signal.SIGTERM)")
        self.assertEqual(result.returncode, 128 + signal.SIGTERM, result.stderr)
        self.assertEqual(self.read_profile()["exit_code"], 128 + signal.SIGTERM)

    def test_command_not_found_does_not_echo_path(self):
        missing = self.output.parent / "secret-missing-program"
        result = self.run_wrapper(str(missing))
        self.assertEqual(result.returncode, 127)
        self.assertNotIn(missing.name, result.stderr)
        self.assertEqual(self.read_profile()["exit_code"], 127)
        self.assertIsNone(self.read_profile()["cpu_user_seconds"])

    def test_invalid_phase_or_missing_command_does_not_create_profile(self):
        bad_phase = self.run_wrapper(sys.executable, "-c", "raise SystemExit(9)", phase="invalid")
        self.assertEqual(bad_phase.returncode, 2)
        self.assertEqual(self.run_wrapper().returncode, 2)
        self.assertFalse(self.output.exists())

    def test_unavailable_wait4_still_returns_child_exit_code(self):
        child = Mock()
        child.wait.return_value = 23
        with patch.object(os, "wait4", None, create=True):
            status, usage = measure_training._wait_for_child(child)
        child.wait.assert_called_once_with()
        self.assertEqual(status, 23)
        self.assertTrue(all(value is None
                            for value in measure_training._usage_fields(usage, "win32").values()))

    def test_rss_units_are_platform_specific(self):
        usage = SimpleNamespace(ru_utime=0.2, ru_stime=0.1, ru_maxrss=100)
        for platform, rss in (("linux", 102_400), ("darwin", 100), ("unknown", None)):
            with self.subTest(platform=platform):
                metrics = measure_training._usage_fields(usage, platform)
                self.assertEqual(metrics["peak_rss_bytes"], rss)
                self.assertEqual(metrics["cpu_user_seconds"], 0.2)
                self.assertEqual(metrics["cpu_system_seconds"], 0.1)

    def test_system_memory_does_not_substitute_free_ram_or_private_metrics(self):
        parsed = measure_training._parse_meminfo(
            "MemFree: 10 kB\nMemAvailable: 999 MB\nSwapFree: 0 kB\n"
        )
        self.assertEqual(parsed, {"available_ram_bytes": None, "free_swap_bytes": 0})
        parsed = measure_training._parse_meminfo("MemAvailable: 51 kB\nSwapFree: 20 kB\n")
        self.assertEqual(parsed, {"available_ram_bytes": 51 * 1024,
                                  "free_swap_bytes": 20 * 1024})
        with patch.object(sys, "platform", "win32"):
            self.assertEqual(measure_training._system_memory(),
                             {"available_ram_bytes": None, "free_swap_bytes": None})


if __name__ == "__main__":
    unittest.main()
