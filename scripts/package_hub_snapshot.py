# SPDX-FileCopyrightText: 2026 ljm-233
# SPDX-License-Identifier: AGPL-3.0-only
"""Build or verify a pinned offline Project Genesis weight snapshot."""

import argparse
import hashlib
import json
import os
from pathlib import Path
import stat
import sys


REPOSITORY = "https://github.com/ljm-233/project-genesis"
COMMIT = "a61cf1cac76e2b1a2a8154a6dc4ee4c312b988bf"
ARCHIVE_DIR = Path("results") / "first_model"
TRACKED = {
    "metrics.json": {
        "git_path": "results/first_model/metrics.json",
        "git_blob_oid": "b31d6aececa6be14ce595fc6d32e6669ccfe6fea",
        "size_bytes": 398,
        "sha256": "f73de8bb66d1d8925ca3c947981a019a381f9fb7e513b21dd4143c37b7f6180b",
    },
    "weights.npz": {
        "git_path": "results/first_model/weights.npz",
        "git_blob_oid": "1cbd3feaa7f8e060c98fe97179f60cdcf9cebc63",
        "size_bytes": 12496,
        "sha256": "c34154719af9c34db5aa82b386dceec081f6ffc2b71feccfe0758ec085ebcc10",
    },
}
MODEL_CARD = f"""# Project Genesis: First CPU model

This snapshot contains Project Genesis's coordinate-based ball displacement
classifier. It is a two-hidden-layer MLP trained on synthetic grid trajectories.
It predicts each axis of the ball's next displacement from coordinate history and
supplied actions; later steps feed predictions back into the model. It is not a
pixel-input JEPA, planner, or general-purpose world model.

Source: [{COMMIT}]({REPOSITORY}/tree/{COMMIT}).
The weights and metrics are byte-for-byte copies of the public Git-tracked
files at that commit. The archived run uses seed 42, 100 test trajectories and
69 training epochs. At step 30, the mean position error was 4.0760 grid cells
(3.5956 for the action-conditioned motion table). These are archived CPU
results, not a new training, GPU validation, or portability claim.

## Verification and use

Run the companion offline snapshot verifier before loading the weights. If
these files are later hosted on Hugging Face, pin the full Hugging Face commit
rather than a branch or tag. The Hugging Face revision and the GitHub source
commit are distinct. Materialize only README.md, manifest.json, metrics.json
and weights.npz as regular files in a clean directory, and verify the snapshot
there against the trusted verifier from the source project. A manifest bundled
alongside the weights is not a trust anchor by itself.

From the pinned source checkout, the CPU lesson can use the verified local
file with:

    python first_model.py --weights /path/to/verified-snapshot/weights.npz

The source loader uses NumPy with `allow_pickle=False`. The offline packager
and verifier treat the weights as opaque bytes and do not load arrays.

## Licensing

The Project Genesis source code at the linked GitHub commit is
AGPL-3.0-only. The license for redistributing the trained weights has not been
independently confirmed. This card does not grant a license for the weights
or authorize uploading them.

## 中文概述

这是基于球心坐标和动作的 CPU 位移分类器，不是从画面学习的 JEPA。
归档成绩来自随机种子 42、100 条测试轨迹、69 轮训练。代码许可和
权重许可分开；权重的再分发许可尚未独立核实。若以后托管到 Hugging
Face，固定 Hugging Face 的完整提交，并在加载权重前离线验包。
""".encode("utf-8")


class EvidenceError(ValueError):
    """Fixed diagnostic for incomplete or mismatched snapshot evidence."""


def require(condition, message):
    if not condition:
        raise EvidenceError(message)


def sha256(payload):
    return hashlib.sha256(payload).hexdigest()


def git_blob_oid(payload):
    # Match Git's SHA-1 blob object ID; SHA-256 independently pins the bytes.
    header = f"blob {len(payload)}\0".encode("ascii")
    return hashlib.sha1(header + payload, usedforsecurity=False).hexdigest()


def plain_directory(directory):
    metadata = directory.lstat()
    require(stat.S_ISDIR(metadata.st_mode) and not is_reparse_point(metadata),
            "Expected a real directory, not a symlink or reparse point.")


def is_reparse_point(metadata):
    flag = getattr(stat, "FILE_ATTRIBUTE_REPARSE_POINT", 0)
    return bool(getattr(metadata, "st_file_attributes", 0) & flag)


def read_regular(path, size):
    observed = path.lstat()
    require(stat.S_ISREG(observed.st_mode) and not is_reparse_point(observed),
            f"{path.name}: expected a regular file.")
    require(observed.st_size == size, f"{path.name}: size mismatch.")
    flags = os.O_RDONLY
    for mode in ("O_BINARY", "O_NOFOLLOW", "O_NONBLOCK"):
        flags |= getattr(os, mode, 0)
    with os.fdopen(os.open(path, flags), "rb") as source:
        opened = os.fstat(source.fileno())
        require(stat.S_ISREG(opened.st_mode) and os.path.samestat(observed, opened),
                f"{path.name}: file changed during verification.")
        payload = source.read(size + 1)
    require(len(payload) == size, f"{path.name}: size mismatch.")
    return payload


def checked_tracked(directory, name):
    pinned = TRACKED[name]
    payload = read_regular(directory / name, pinned["size_bytes"])
    require(git_blob_oid(payload) == pinned["git_blob_oid"], f"{name}: Git blob mismatch.")
    require(sha256(payload) == pinned["sha256"], f"{name}: SHA-256 mismatch.")
    return payload


def expected_manifest():
    data = {
        "schema": "genesis-hub-snapshot-v1",
        "source": {"repository": REPOSITORY, "git_commit": COMMIT, "git_object_format": "sha1"},
        "files": {
            **TRACKED,
            "README.md": {"size_bytes": len(MODEL_CARD), "sha256": sha256(MODEL_CARD)},
        },
    }
    return (json.dumps(data, ensure_ascii=True, sort_keys=True, indent=2) + "\n").encode("utf-8")


def verify(snapshot):
    plain_directory(snapshot)
    expected = {"README.md", "manifest.json", *TRACKED}
    seen = set()
    # Bound traversal to the top-level allowlist. Do not open unexpected entries.
    with os.scandir(snapshot) as entries:
        for entry in entries:
            require(entry.name in expected, "Unexpected snapshot entry.")
            seen.add(entry.name)
    require(seen == expected, "Snapshot is missing required files.")
    manifest = expected_manifest()
    require(read_regular(snapshot / "manifest.json", len(manifest)) == manifest, "Manifest mismatch.")
    require(read_regular(snapshot / "README.md", len(MODEL_CARD)) == MODEL_CARD,
            "Model card mismatch.")
    for name in TRACKED:
        checked_tracked(snapshot, name)


def build(source, output):
    plain_directory(source)
    plain_directory(source / ARCHIVE_DIR.parent)
    tracked = source / ARCHIVE_DIR
    plain_directory(tracked)
    payloads = {name: checked_tracked(tracked, name) for name in TRACKED}
    payloads.update({"README.md": MODEL_CARD, "manifest.json": expected_manifest()})

    # Require an absent output directory and never overwrite existing files.
    plain_directory(output.parent)
    output.mkdir()
    created = []
    try:
        for name, payload in sorted(payloads.items()):
            path = output / name
            with path.open("xb") as target:
                created.append(path)
                target.write(payload)
        verify(output)
    except (EvidenceError, OSError):
        for path in created:
            path.unlink(missing_ok=True)
        output.rmdir()
        raise


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    actions = parser.add_subparsers(dest="action", required=True)
    builder = actions.add_parser("build", help="copy and verify the pinned public Git files")
    builder.add_argument("--source", type=Path, required=True, help="local source directory")
    builder.add_argument("--output", type=Path, required=True, help="new directory, must not exist")
    checker = actions.add_parser("verify", help="verify a flat snapshot with no network access")
    checker.add_argument("--snapshot", type=Path, required=True)
    args = parser.parse_args(argv)
    try:
        if args.action == "build":
            build(args.source, args.output)
        else:
            verify(args.snapshot)
    except EvidenceError as error:
        print(error, file=sys.stderr)
        return 2
    except FileExistsError:
        print("Output directory already exists.", file=sys.stderr)
        return 2
    except OSError:
        print("Cannot read required local files or write the new snapshot.", file=sys.stderr)
        return 2
    print(f"Offline snapshot verified against {COMMIT}.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
