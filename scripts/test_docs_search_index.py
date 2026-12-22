#!/usr/bin/env python3
"""Keep the committed search index in sync with its HTML sources."""
from __future__ import annotations

import subprocess
import sys
import unittest
from pathlib import Path


class DocsSearchIndexTest(unittest.TestCase):
    def test_committed_index_is_current(self) -> None:
        root = Path(__file__).resolve().parents[1]
        result = subprocess.run(
            [sys.executable, "-B", str(root / "scripts/build_docs_search_index.py"), "--check"],
            cwd=root,
            capture_output=True,
            text=True,
            timeout=60,
        )
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)


if __name__ == "__main__":
    unittest.main()
