#!/usr/bin/env python3
"""Tests for scripts/check_site.py.

Run with either:
    python -m unittest scripts.test_check_site
    python scripts/test_check_site.py
"""

from __future__ import annotations

import contextlib
import io
import json
import os
import tempfile
import textwrap
import unittest
from pathlib import Path

try:
    from scripts import check_site
except ImportError:  # running as `python scripts/test_check_site.py`
    import check_site


class SiteCheckTestCase(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.root = Path(self._tmp.name)

    def tearDown(self) -> None:
        self._tmp.cleanup()

    # helpers -----------------------------------------------------------
    def write(self, rel_path: str, content: str) -> Path:
        path = self.root / rel_path
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(textwrap.dedent(content).lstrip(), encoding="utf-8")
        return path

    def run_cli(self, *args: str) -> tuple[int, str, str]:
        out = io.StringIO()
        err = io.StringIO()
        with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
            code = check_site.main(list(args))
        return code, out.getvalue(), err.getvalue()

    def run_json(self, *args: str) -> tuple[int, dict]:
        code, out, err = self.run_cli("--root", str(self.root), "--json", *args)
        self.assertEqual(err, "")
        return code, json.loads(out)

    def error_types(self, report: dict) -> list[str]:
        return [issue["type"] for issue in report["errors"]]

    def hint_types(self, report: dict) -> list[str]:
        return [issue["type"] for issue in report["hints"]]

    # tests -------------------------------------------------------------
    def test_clean_site_has_no_errors(self) -> None:
        self.write(
            "style.css",
            "body { color: black; }\n",
        )
        self.write("logo.svg", "<svg xmlns='http://www.w3.org/2000/svg'></svg>\n")
        self.write(
            "about/index.html",
            """
            <!DOCTYPE html>
            <html lang="zh-CN">
            <body>
              <h2 id="中文">About</h2>
              <a href="../">home</a>
              <a href="../#intro">home intro</a>
              <a href="/#intro">root-relative intro</a>
            </body>
            </html>
            """,
        )
        self.write(
            "index.html",
            """
            <!DOCTYPE html>
            <html lang="zh-CN">
            <head><link rel="stylesheet" href="style.css?v=1"></head>
            <body>
              <a href="#intro">intro</a>
              <a href="#%E4%B8%AD%E6%96%87">encoded id</a>
              <a href="#top">top</a>
              <a href="?lang=en#intro">query and fragment</a>
              <a href="about/">about dir</a>
              <a href="about/index.html#%E4%B8%AD%E6%96%87">about encoded</a>
              <a href="https://example.com/x">external</a>
              <a href="mailto:someone@example.com">mail</a>
              <a href="data:,">data</a>
              <a href="javascript:void(0)">js</a>
              <h2 id="intro">Intro</h2>
              <h2 id="中文">中文</h2>
              <img src="logo.svg" alt="logo">
              <img src="logo.svg" alt="">
            </body>
            </html>
            """,
        )
        code, report = self.run_json()
        self.assertEqual(code, 0)
        self.assertEqual(report["errors"], [])
        self.assertEqual(report["hints"], [])
        self.assertTrue(report["summary"]["ok"])
        self.assertEqual(report["summary"]["files_scanned"], 2)
        self.assertEqual(report["summary"]["files_skipped"], 0)
        self.assertEqual(
            report["files"]["scanned"], ["about/index.html", "index.html"]
        )
        stats = report["stats"]
        self.assertGreater(stats["local_references"], 0)
        self.assertGreater(stats["external_or_ignored_references"], 0)
        self.assertIn("index.html", stats["local_references_by_file"])

    def test_missing_local_files(self) -> None:
        (self.root / "emptydir").mkdir()
        self.write(
            "index.html",
            """
            <!DOCTYPE html>
            <html lang="en">
            <body>
              <a href="missing.html">missing page</a>
              <img src="missing.png" alt="">
              <a href="emptydir/">dir without index</a>
              <a href="../../outside.html">escape</a>
            </body>
            </html>
            """,
        )
        code, report = self.run_json()
        self.assertEqual(code, 1)
        types = self.error_types(report)
        self.assertEqual(types.count("missing_file"), 3)
        self.assertEqual(types.count("escapes_root"), 1)
        missing_targets = sorted(
            issue["target"]
            for issue in report["errors"]
            if issue["type"] == "missing_file"
        )
        self.assertEqual(
            missing_targets,
            ["emptydir/index.html", "missing.html", "missing.png"],
        )
        for issue in report["errors"]:
            self.assertIn("file", issue)
            self.assertGreaterEqual(issue["line"], 1)
            self.assertIn("message", issue)

    def test_broken_fragments_same_and_cross_file(self) -> None:
        self.write(
            "about/index.html",
            """
            <!DOCTYPE html>
            <html lang="zh-CN">
            <body><h2 id="中文">关于</h2></body>
            </html>
            """,
        )
        self.write(
            "index.html",
            """
            <!DOCTYPE html>
            <html lang="zh-CN">
            <body>
              <h2 id="exists">Exists</h2>
              <a href="#exists">ok same</a>
              <a href="#missing">bad same</a>
              <a href="about/index.html#中文">ok cross</a>
              <a href="about/#%E4%B8%AD%E6%96%87">ok encoded cross</a>
              <a href="about/#nope">bad cross</a>
            </body>
            </html>
            """,
        )
        code, report = self.run_json()
        self.assertEqual(code, 1)
        broken = [i for i in report["errors"] if i["type"] == "broken_fragment"]
        self.assertEqual(len(broken), 2)
        self.assertEqual(len(report["errors"]), 2)
        targets = sorted(issue["target"] for issue in broken)
        self.assertEqual(targets, ["about/index.html#nope", "index.html#missing"])
        self.assertTrue(any("#missing" in issue["message"] for issue in broken))

    def test_duplicate_ids(self) -> None:
        self.write(
            "index.html",
            """
            <!DOCTYPE html>
            <html lang="en">
            <body>
              <div id="dup">one</div>
              <span id="unique">ok</span>
              <p id="dup">two</p>
              <p id="dup">three</p>
            </body>
            </html>
            """,
        )
        code, report = self.run_json()
        self.assertEqual(code, 1)
        self.assertEqual(self.error_types(report), ["duplicate_id", "duplicate_id"])
        self.assertTrue(all(i["value"] == "dup" for i in report["errors"]))
        # First duplicate points back at line 4.
        self.assertIn("first defined at line 4", report["errors"][0]["message"])

    def test_url_encoded_paths_and_fragments(self) -> None:
        self.write(
            "my page.html",
            """
            <!DOCTYPE html>
            <html lang="zh-CN">
            <body><h2 id="中文">Encoded</h2></body>
            </html>
            """,
        )
        self.write(
            "index.html",
            """
            <!DOCTYPE html>
            <html lang="zh-CN">
            <body>
              <a href="my%20page.html#%E4%B8%AD%E6%96%87">ok path and fragment</a>
              <a href="my%20page.html?x=1#%E4%B8%AD%E6%96%87">ok query too</a>
              <a href="my%20page.html#%E4%B8%AD">bad truncated fragment</a>
            </body>
            </html>
            """,
        )
        code, report = self.run_json()
        self.assertEqual(code, 1)
        self.assertEqual(self.error_types(report), ["broken_fragment"])
        issue = report["errors"][0]
        self.assertEqual(issue["file"], "index.html")
        self.assertIn("my page.html", issue["target"])

    def test_default_skip_and_custom_skip(self) -> None:
        self.write(
            "docs/GENESIS_TEXTBOOK.html",
            """
            <!DOCTYPE html>
            <html lang="zh-CN">
            <body>
              <a href="missing-in-textbook.html">bad</a>
              <h2 id="sec">Section</h2>
            </body>
            </html>
            """,
        )
        self.write(
            "extra.html",
            """
            <!DOCTYPE html>
            <html lang="zh-CN">
            <body><a href="missing-in-extra.html">bad</a></body>
            </html>
            """,
        )
        self.write(
            "index.html",
            """
            <!DOCTYPE html>
            <html lang="zh-CN">
            <body><a href="docs/GENESIS_TEXTBOOK.html#sec">textbook</a></body>
            </html>
            """,
        )

        # Default: textbook is skipped as a source, extra.html is still checked.
        code, report = self.run_json()
        self.assertEqual(code, 1)
        self.assertEqual(report["files"]["skipped"], ["docs/GENESIS_TEXTBOOK.html"])
        self.assertEqual(
            report["files"]["scanned"], ["extra.html", "index.html"]
        )
        self.assertEqual(
            [(i["file"], i["target"]) for i in report["errors"]],
            [("extra.html", "missing-in-extra.html")],
        )

        # --no-default-skip checks the textbook as a source again.
        code, report = self.run_json("--no-default-skip")
        self.assertEqual(code, 1)
        self.assertIn(
            ("docs/GENESIS_TEXTBOOK.html", "docs/missing-in-textbook.html"),
            [(i["file"], i["target"]) for i in report["errors"]],
        )

        # Custom --skip skips extra.html; missing links there no longer fail.
        code, report = self.run_json("--skip", "extra.html")
        self.assertEqual(code, 0)
        self.assertEqual(report["errors"], [])
        self.assertIn("extra.html", report["files"]["skipped"])
        self.assertNotIn("extra.html", report["files"]["scanned"])

    def test_skipped_page_is_still_a_fragment_target(self) -> None:
        self.write(
            "docs/GENESIS_TEXTBOOK.html",
            """
            <!DOCTYPE html>
            <html lang="zh-CN">
            <body><h2 id="existing">Existing</h2></body>
            </html>
            """,
        )
        self.write(
            "index.html",
            """
            <!DOCTYPE html>
            <html lang="zh-CN">
            <body>
              <a href="docs/GENESIS_TEXTBOOK.html#existing">ok</a>
              <a href="docs/GENESIS_TEXTBOOK.html#missing">bad</a>
            </body>
            </html>
            """,
        )
        code, report = self.run_json()
        self.assertEqual(code, 1)
        self.assertEqual(self.error_types(report), ["broken_fragment"])
        self.assertEqual(report["errors"][0]["file"], "index.html")

    def test_accessibility_hints_and_strict_mode(self) -> None:
        self.write(
            "index.html",
            """
            <!DOCTYPE html>
            <html>
            <body>
              <img src="logo.svg">
              <img src="logo.svg" alt="">
            </body>
            </html>
            """,
        )
        self.write("logo.svg", "<svg xmlns='http://www.w3.org/2000/svg'></svg>\n")

        code, report = self.run_json()
        self.assertEqual(code, 0)
        self.assertEqual(report["errors"], [])
        self.assertEqual(self.hint_types(report), ["img_missing_alt", "html_missing_lang"])

        code, _report = self.run_json("--strict")
        self.assertEqual(code, 1)

        code, report = self.run_json("--no-accessibility")
        self.assertEqual(code, 0)
        self.assertEqual(report["hints"], [])
        self.assertFalse(report["accessibility_checked"])

    def test_text_output_is_readable(self) -> None:
        self.write(
            "index.html",
            """
            <!DOCTYPE html>
            <html lang="en">
            <body><a href="missing.html">bad</a></body>
            </html>
            """,
        )
        code, out, err = self.run_cli("--root", str(self.root), "--stats")
        self.assertEqual(code, 1)
        self.assertEqual(err, "")
        self.assertIn("Site root:", out)
        self.assertIn("Errors (1):", out)
        self.assertIn("index.html:", out)
        self.assertIn("missing_file", out)
        self.assertIn("Reference statistics:", out)
        self.assertIn("Result: FAILED", out)

    def test_locate_root_from_cwd_and_script(self) -> None:
        self.write(
            "index.html",
            """
            <!DOCTYPE html>
            <html lang="en"><body><h2 id="main">Main</h2></body></html>
            """,
        )
        (self.root / "nested" / "deeper").mkdir(parents=True)
        self.assertEqual(check_site.locate_root(self.root), self.root.resolve())
        self.assertEqual(
            check_site.locate_root(self.root / "nested" / "deeper"),
            self.root.resolve(),
        )

        old_cwd = os.getcwd()
        try:
            os.chdir(self.root / "nested" / "deeper")
            code, out, err = self.run_cli("--json")
        finally:
            os.chdir(old_cwd)
        self.assertEqual(code, 0)
        self.assertEqual(err, "")
        report = json.loads(out)
        self.assertEqual(report["root"], str(self.root.resolve()))
        self.assertEqual(report["files"]["scanned"], ["index.html"])


if __name__ == "__main__":
    unittest.main(verbosity=2)
