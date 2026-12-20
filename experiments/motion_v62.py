# SPDX-FileCopyrightText: 2026 ljm-233
# SPDX-License-Identifier: AGPL-3.0-only
"""V6.2 public memory diagnostic. Default self-test reads no archive."""
import argparse
from hashlib import sha256
import json
from pathlib import Path

import torch

from experiments import motion_v62_state as state
from experiments.motion_v2_data import require
from experiments.motion_v41 import deserialize
from experiments.motion_v51 import checked
from experiments.motion_v62_state import v61

BASE = "50a130b8d196a51a4ccf2bf15a1ecfa6df78a9c0"
PROTOCOL = "4f257523546c236e6e45e01b5fa6de52b6fcf870ff44ec33fed2576ef1241e7f"
REPO = Path(__file__).resolve().parents[1]


def protocol():
    cfg = v61.protocol()
    commit = cfg.pop("commit")
    raw = json.dumps(cfg, sort_keys=True, separators=(",", ":")).encode()
    require(sha256(raw).hexdigest() == PROTOCOL, "changed V6.1 implementation")
    return cfg, commit


def read_artifacts(root, cfg, plan_pin, frozen_pin, manifest_pin, handoff_pin):
    """Read only pinned aggregates and the original weights and probes."""
    require(root.is_dir() and not root.is_symlink(), "expected original V6.1 archive")
    manifest = json.loads(checked(root/"score"/"manifest.json", manifest_pin))
    keys = v61.train.runs()
    require(len(plan_pin) == 64 and manifest["plan_pin"] == plan_pin
            and manifest["frozen_pin"] == frozen_pin
            and manifest["files"]["handoff.json"] == handoff_pin
            and set(manifest["files"]) == {"handoff.json", *(v61.v2.filename(*k) for k in keys)},
            "manifest binding")
    handoff = json.loads(checked(root/"score"/"handoff.json", handoff_pin))
    require(handoff["commit"] == BASE and all(handoff[k] == cfg[k] for k in ("primary", "rules", "readout"))
            and [(r["seed"], r["arm"]) for r in handoff["runs"]] == keys, "wrong V6.1 handoff")
    frozen = json.loads(checked(root/"frozen.json", frozen_pin))
    require(frozen["plan_pin"] == plan_pin, "wrong plan")
    v61.validate_runs(frozen["runs"], dict(protocol=cfg, pairs=v61.v2.pair_locks()))
    blobs = {}
    for key, row in zip(keys, frozen["runs"], strict=True):
        name = v61.v2.filename(*key)
        blobs[key] = {k: checked(root/folder/name, row[k])
                      for folder, k in (("train", "weights"), ("probes", "probe"))}
    return blobs


def self_test():
    protocol()
    fixture = state.fixture()
    model = v61.engine.fresh(1).eval().requires_grad_(False)
    probe = v61.v2.score.calibrate(model, list(v61.base.family(16, 16)))
    for arm in v61.data.LENGTH:
        result = state.diagnose(model, probe, fixture, arm)
        require(result["overall"]["pairs"] == 100 and
                all(group["pairs"] == 50 for group in result["by_speed"].values()), "pair count")
    return dict(public_windows=200, pairs=100, history_lengths=[2, 4, 6],
                shared_suffix=True, forward_match=True, reset_match=True, donor_match=True,
                archive_reads=0, optimizer_updates=0)


def run(root, out, **pins):
    require(not out.exists() and not out.is_symlink() and out.parent.is_dir()
            and all(not out.resolve().is_relative_to(p) for p in (root.resolve(), REPO)),
            "use a new file outside the archive and repository")
    cfg, commit = protocol()
    blobs = read_artifacts(root, cfg, **pins)
    fixture = state.fixture()
    runs = []
    for (seed, arm), pair in blobs.items():
        model, probe = deserialize(pair)
        runs.append(dict(seed=seed, arm=arm, **state.diagnose(model, probe, fixture, arm)))
    screen = state.screen(runs)
    report = dict(schema="genesis-motion-v6.2", commit=commit, base=BASE,
                  torch=str(torch.__version__), threads=torch.get_num_threads(),
                  verified_pairs=len(blobs), optimizer_updates=0, public_windows=len(fixture[0]),
                  rules=state.RULES, readout=cfg["readout"], runs=runs, exploratory_screen=screen)
    v61.v1.save(out, report)
    print("summary.json SHA256", v61.v1.digest(out))
    print(json.dumps(screen, indent=2))


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    stages = parser.add_subparsers(dest="stage")
    stages.add_parser("self-test")
    diag = stages.add_parser("diagnose", allow_abbrev=False)
    for key in ("root", "out"):
        diag.add_argument("--"+key, type=Path, required=True)
    for key in ("plan", "frozen", "manifest", "handoff"):
        diag.add_argument("--"+key+"-pin", required=True)
    diag.add_argument("--execute-diagnostic", required=True, action="store_true")
    args = vars(parser.parse_args(argv))
    v61.engine.configure("cpu")
    if args.pop("stage") == "diagnose":
        args.pop("execute_diagnostic")
        run(**args)
    else:
        print(json.dumps(self_test(), indent=2))


if __name__ == "__main__":
    main()
