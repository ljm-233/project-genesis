# SPDX-FileCopyrightText: 2026 ljm-233
# SPDX-License-Identifier: AGPL-3.0-only
"""One-shot successor plan after the V7.1.6 CUDA mask failure. Never train here."""
import argparse
import json
from pathlib import Path
import subprocess

from experiments import motion_v716_run as run
from experiments.motion_v2_data import require

PARENT = "b55983774d1d380410f6e6eae13c3b81f180516e"
OLD_TRAIN = "5e094b93ea7a3cfbc479ce8552aa2d7c7b934e7275c2187706e6775b6ebde5ff"
FIXED_TRAIN = "10b25b251a838d83f401629d168ae3d60ef2943f09b76692b04148f7dcb4039f"
digest = run.train.f6.v1.digest


def _file(path):
    require(path.is_file() and not path.is_symlink(), "unexpected file " + path.name)
    return path


def _inventory(path, names):
    require(path.is_dir() and not path.is_symlink()
            and {p.name for p in path.iterdir()} == set(names),
            "unexpected archive inventory at " + path.name)


def _check_tree(commit):
    require(not subprocess.check_output(["git", "status", "--porcelain"], cwd=run.REPO),
            "dirty recovery worktree")
    changes = subprocess.check_output(
        ["git", "diff", "--name-only", PARENT, commit, "--", "experiments"],
        cwd=run.REPO, text=True).splitlines()
    require(set(changes) == {"experiments/motion_v716_train.py",
                             "experiments/motion_v716_recovery.py"},
            "unexpected experiment changes or missing fix")


def recover(root, pin, approved_commit):
    """Verify a failed 1-B run. Keep the original directory and all locks intact."""
    _inventory(root, ["plan.json", "plan.sha256", "locks", "train"])
    root = root.resolve()
    require(not root.is_relative_to(run.REPO), "archive must be outside repository")
    dest = root.with_name(root.name + ".cuda-fix-1")
    require(not dest.exists() and not dest.is_symlink(), "recovery already exists")
    _inventory(root/"locks", ["train.lock"])
    _inventory(root/"train", ["1-A.json", "1-A.pt"])
    old = run._read_lock(root/"plan.json", pin)
    require(_file(root/"plan.sha256").read_text().strip() == pin, "wrong saved plan pin")
    lock = _file(root/"locks"/"train.lock")
    require(json.loads(lock.read_text()) == dict(stage="train", split="train",
            plan_pin=pin, one_time=True), "wrong parent train lock")
    receipt = _file(root/"train"/"1-A.json")
    a = json.loads(receipt.read_text())
    require(a["seed"] == 1 and a["arm"] == "A" and a["steps"] == 2000
            and a["weights"] == digest(_file(root/"train"/"1-A.pt")),
            "invalid completed 1-A receipt")
    cfg = run.protocol()
    require(cfg["commit"] == approved_commit and approved_commit != PARENT,
            "wrong recovery commit")
    _check_tree(approved_commit)
    sources = cfg["sources"].copy()
    require(sources[run.train.__name__] == FIXED_TRAIN, "unreviewed trainer")
    sources[run.train.__name__] = OLD_TRAIN
    require(old["protocol"] == dict(cfg, commit=PARENT, sources=sources),
            "protocol or source drift beyond trainer fix")
    run.data.validate_groups(old["groups"])
    expected = {key: dict(families=ids, frame_sha256=old["frame_sha256"][key])
                for key, ids in old["groups"].items()}
    require(old["split_locks"] == expected, "parent split lock mismatch")
    checks = run.preflight("cuda")
    probe = checks["checks"]
    require(checks["environment"] == old["environment"]
            and probe["noisy_backward"] and probe["noisy_batch_device"].startswith("cuda")
            and probe["targets_unchanged"] and probe["noisy_batch_windows"] == 8
            and checks["optimizer_updates"] == 0, "CUDA preflight mismatch")
    require(old["pairs"] == run.train.locks(), "seed, order or noise schedule drift")
    # Preserve every split and the original public audit. No draw or split materialization.
    record = dict(parent_plan_pin=pin, parent_commit=PARENT, parent_lock_sha256=digest(lock),
                  parent_receipt_sha256=digest(receipt), excluded_a_weights=a["weights"],
                  reason="CPU mask with CUDA frames in 1-B", reused_checkpoints=0)
    plan = dict(old, protocol=cfg, checks=checks, recovery=record)
    dest.mkdir(mode=0o700)
    (dest/"locks").mkdir(mode=0o700)
    new_pin = run._write_lock(dest/"plan.json", plan)
    run._write_pin(dest/"plan.sha256", new_pin)
    require(run.read_plan(dest, new_pin) == plan, "successor roundtrip failed")
    return dict(plan_pin=new_pin, parent_plan_pin=pin, commit=approved_commit,
                formal_split_drawn=False, optimizer_updates=0, reused_checkpoints=0)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("--failed-root", type=Path, required=True)
    parser.add_argument("--parent-pin", required=True)
    parser.add_argument("--approved-commit", required=True)
    args = parser.parse_args()
    print(json.dumps(recover(args.failed_root, args.parent_pin, args.approved_commit)))
