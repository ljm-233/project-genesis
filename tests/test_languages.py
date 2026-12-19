# SPDX-FileCopyrightText: 2026 ljm-233
# SPDX-License-Identifier: AGPL-3.0-only

"""Check bilingual navigation and keep presentation separate from experiment data."""
from importlib.util import find_spec
from pathlib import Path
import re
import subprocess
import sys
import tempfile
import unittest
from xml.etree import ElementTree

ROOT = Path(__file__).resolve().parents[1]


class LanguageTests(unittest.TestCase):
    def test_document_pairs_and_local_links(self):
        for name in (
            "README.md", "START.md", "docs/vision.md", "docs/experiments.md",
            "AGENTS.md", "CODE_OF_CONDUCT.md", "CONTRIBUTING.md", "COPYING.md", "REVIEW.md",
        ):
            zh = ROOT / name
            en = zh.with_suffix(".en.md")
            for page, translation in ((zh, en), (en, zh)):
                body = page.read_text(encoding="utf-8")
                self.assertIn(f"]({translation.name})", body)
                for dest in re.findall(r"\]\(([^)]+)\)", body):
                    if dest.startswith(("https://", "#")):
                        continue
                    target = page.parent / dest.split("#")[0]
                    self.assertTrue(target.is_file(), f"{page.name} -> {dest}")
                    if target.suffix == ".md" and target != translation:
                        self.assertEqual(target.name.endswith(".en.md"), page == en, dest)

    def run_script(self, script, report, args=()):
        with tempfile.TemporaryDirectory() as directory:
            cmd = [sys.executable, script, "--output", directory, *args]
            run = subprocess.run(cmd, cwd=ROOT, capture_output=True, check=True, encoding="utf-8")
            return run.stdout, (Path(directory) / report).read_bytes()

    def test_english_chart_preserves_metrics(self):
        script = "experiments/ball.py"
        zh, default_chart = self.run_script(script, "trajectory.svg")
        en, english_chart = self.run_script(script, "trajectory.svg", ["--lang", "en"])
        self.assertEqual(zh, en)
        self.assertEqual(default_chart, (ROOT / "results/trajectory.svg").read_bytes())
        self.assertEqual(english_chart, (ROOT / "results/trajectory.en.svg").read_bytes())
        self.assertIn("30-step rollout", ElementTree.fromstring(english_chart).findtext(
            "{http://www.w3.org/2000/svg}title"))

    @unittest.skipUnless(find_spec("numpy"), "NumPy required for weight replay")
    def test_replay_changes_only_the_console_language(self):
        args = ["--weights", "results/first_model/weights.npz"]
        zh, original = self.run_script("first_model.py", "evaluation.json", args)
        en, translated = self.run_script("first_model.py", "evaluation.json", [*args, "--lang", "en"])
        self.assertIn("神经网络", zh)
        self.assertIn("Motion table", en)
        self.assertEqual(original, translated)
