# SPDX-FileCopyrightText: 2026 ljm-233
# SPDX-License-Identifier: AGPL-3.0-only
import contextlib
import io
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from scripts.visual_ci import run_contracts


class VisualCI(unittest.TestCase):
    def check_run(self, body, minimum=1):
        class Example(unittest.TestCase):
            def test_example(self):
                body(self)

        with tempfile.TemporaryDirectory() as directory:
            summary = Path(directory) / "summary.md"
            summary.write_text("existing\n", encoding="utf-8")
            suites = [("First", "a", minimum), ("Next", "b", 1)]
            with patch.object(unittest.TestLoader, "discover", side_effect=[
                unittest.TestSuite([Example("test_example")]),
                unittest.TestSuite([unittest.FunctionTestCase(lambda: None)]),
            ]), contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
                passed = run_contracts(directory, suites, summary)
            report = summary.read_text(encoding="utf-8")
            self.assertTrue(report.startswith("existing\n"))
            self.assertIn("| Next | 1 |", report)
            self.assertIn("| FAIL |" if not passed else "| PASS |", report)
            return passed

    def test_pass(self):
        self.assertTrue(self.check_run(lambda case: None))

    def test_below_minimum(self):
        self.assertFalse(self.check_run(lambda case: None, minimum=2))

    def test_skip(self):
        self.assertFalse(self.check_run(lambda case: case.skipTest("missing dependency")))

    def test_failure(self):
        self.assertFalse(self.check_run(lambda case: case.fail("regression")))
