# SPDX-FileCopyrightText: 2026 ljm-233
# SPDX-License-Identifier: AGPL-3.0-only
"""CLI tests for the exact public Genesis CPU weight snapshot."""

import hashlib
import json
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import unittest


ROOT = Path(__file__).resolve().parents[1]
SCRIPT = ROOT / "scripts" / "package_hub_snapshot.py"
ARCHIVE = Path("results/first_model")
NAMES = ("README.md", "manifest.json", "metrics.json", "weights.npz")
COMMIT = "a61cf1cac76e2b1a2a8154a6dc4ee4c312b988bf"
WEIGHTS_DIGEST = "c34154719af9c34db5aa82b386dceec081f6ffc2b71feccfe0758ec085ebcc10"


class HubSnapshotTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.source = self.root / "source"
        self.output = self.root / "snapshot"
        directory = self.source / ARCHIVE
        directory.mkdir(parents=True)
        for file in ("weights.npz", "metrics.json"):
            shutil.copyfile(ROOT / ARCHIVE / file, directory / file)

    def command(self, *args):
        return subprocess.run([sys.executable, SCRIPT, *args], cwd=self.root,
                              text=True, encoding="utf-8", capture_output=True, timeout=10)

    def assert_passed(self, result):
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn(COMMIT, result.stdout)
        self.assertEqual(result.stderr, "")

    def assert_failed(self, result, expected):
        self.assertEqual(result.returncode, 2)
        self.assertIn(expected, result.stderr)
        self.assertEqual(result.stdout, "")

    def build(self, output=None):
        return self.command("build", "--source", self.source, "--output", output or self.output)

    def verify(self, output=None):
        return self.command("verify", "--snapshot", output or self.output)

    def test_build_is_deterministic_and_verifies_an_independent_flat_copy(self):
        self.assert_passed(self.build())
        self.assertEqual(tuple(sorted(path.name for path in self.output.iterdir())), NAMES)
        again = self.root / "fresh snapshot"
        self.assert_passed(self.build(again))
        downloaded = self.root / "clean download"
        downloaded.mkdir()
        for name in NAMES:
            payload = (self.output / name).read_bytes()
            self.assertEqual(payload, (again / name).read_bytes())
            (downloaded / name).write_bytes(payload)
        self.assert_passed(self.verify(downloaded))

        manifest = json.loads((downloaded / "manifest.json").read_bytes())
        self.assertEqual(manifest["schema"], "genesis-hub-snapshot-v1")
        self.assertEqual(manifest["source"]["git_commit"], COMMIT)
        self.assertEqual(set(manifest["files"]), set(NAMES) - {"manifest.json"})
        for name, record in manifest["files"].items():
            body = (downloaded / name).read_bytes()
            self.assertEqual(hashlib.sha256(body).hexdigest(), record["sha256"])
            self.assertEqual(len(body), record["size_bytes"])
            if "git_path" in record:
                self.assertEqual(body, (self.source / record["git_path"]).read_bytes())
                blob = f"blob {len(body)}\0".encode("ascii") + body
                self.assertEqual(hashlib.sha1(blob, usedforsecurity=False).hexdigest(), record["git_blob_oid"])
        self.assertEqual(manifest["files"]["weights.npz"]["sha256"], WEIGHTS_DIGEST)
        card = (downloaded / "README.md").read_text(encoding="utf-8")
        self.assertIn("AGPL-3.0-only", card)
        self.assertIn("independently confirmed", card)
        self.assertIn("full Hugging Face commit", card)
        self.assertIn("allow_pickle=False", card)
        self.assertFalse(card.startswith("---"))

    def test_build_rejects_modified_source_before_creating_output(self):
        source = self.source / ARCHIVE / "weights.npz"
        body = source.read_bytes()
        source.write_bytes(bytes([body[0] ^ 1]) + body[1:])
        self.assert_failed(self.build(), "Git blob mismatch")
        self.assertFalse(self.output.exists())

    def test_build_will_not_overwrite_old_or_empty_output(self):
        self.output.mkdir()
        self.assert_failed(self.build(), "already exists")
        self.assertEqual(list(self.output.iterdir()), [])
        marker = self.output / "keep.txt"
        marker.write_text("Keep me.", encoding="utf-8")
        self.assert_failed(self.build(), "already exists")
        self.assertEqual(marker.read_text(encoding="utf-8"), "Keep me.")

    def test_verify_rejects_changes_even_with_rewritten_manifest(self):
        self.assert_passed(self.build())
        model = self.output / "weights.npz"
        body = model.read_bytes()
        changed = body[:-1] + bytes([body[-1] ^ 1])
        model.write_bytes(changed)
        self.assert_failed(self.verify(), "Git blob mismatch")
        manifest_path = self.output / "manifest.json"
        manifest_path.write_bytes(manifest_path.read_bytes().replace(
            WEIGHTS_DIGEST.encode(), hashlib.sha256(changed).hexdigest().encode()))
        self.assert_failed(self.verify(), "Manifest mismatch")

    def test_verify_rejects_extra_entries_missing_files_and_changed_card(self):
        self.assert_passed(self.build())
        extra = self.output / "unexpected"
        extra.mkdir()
        self.assert_failed(self.verify(), "Unexpected snapshot entry")
        extra.rmdir()
        card = self.output / "README.md"
        old = card.read_bytes()
        card.write_bytes(b"!" + old[1:])
        self.assert_failed(self.verify(), "Model card mismatch")
        card.unlink()
        self.assert_failed(self.verify(), "missing required files")

    def test_oversized_manifest_is_rejected(self):
        self.assert_passed(self.build())
        manifest = self.output / "manifest.json"
        manifest.write_bytes(b" " * 200_000)
        self.assert_failed(self.verify(), "size mismatch")

    def symlink(self, link, target):
        try:
            link.symlink_to(target)
        except (OSError, NotImplementedError):
            self.skipTest("symlinks unsupported on this host")

    def test_verify_rejects_symlink_even_when_payload_would_match(self):
        self.assert_passed(self.build())
        archived = self.source / ARCHIVE / "weights.npz"
        model = self.output / "weights.npz"
        model.unlink()
        self.symlink(model, archived)
        self.assert_failed(self.verify(), "expected a regular file")

    def test_build_rejects_source_symlink_even_when_payload_would_match(self):
        metrics = self.source / ARCHIVE / "metrics.json"
        metrics.unlink()
        self.symlink(metrics, ROOT / ARCHIVE / "metrics.json")
        self.assert_failed(self.build(), "expected a regular file")
        self.assertFalse(self.output.exists())


if __name__ == "__main__":
    unittest.main()
