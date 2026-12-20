# SPDX-FileCopyrightText: 2026 ljm-233
# SPDX-License-Identifier: AGPL-3.0-only
"""V5.1 public state diagnostics. Defaults to CPU self-test without archive access."""
import argparse
from hashlib import sha256
import json
from pathlib import Path

import torch

from experiments import motion_v51_state as state
from experiments.motion_v2_data import require
from experiments.motion_v41 import deserialize
from experiments.motion_v51_state import v5

BASE = "6bdbc978d5818479a13404adf443b945fb70f2b2"
PROTOCOL = "4a0e71261f43190ca90525fe712a303f2bfdefed665a9e3e1910ed8e93dbc063"
REPO = Path(__file__).resolve().parents[1]


def protocol():
    cfg = v5.protocol()
    commit = cfg.pop("commit")
    raw = json.dumps(cfg, sort_keys=True, separators=(",", ":")).encode()
    require(sha256(raw).hexdigest() == PROTOCOL, "V5 protocol or source changed")
    return cfg, commit


def checked(path, pin):
    require(path.is_file() and not path.is_symlink() and not path.parent.is_symlink(),
            "missing or linked artifact")
    raw = path.read_bytes()
    require(sha256(raw).hexdigest() == pin, "artifact SHA mismatch")
    return raw


def read_artifacts(root, cfg, plan_pin, frozen_pin, manifest_pin, handoff_pin):
    """No plan file, exam split, per-window predictions, or archive directory scan."""
    require(root.is_dir() and not root.is_symlink(), "expected real V5 directory")
    manifest = json.loads(checked(root/"score"/"manifest.json", manifest_pin))
    require(manifest["plan_pin"] == plan_pin and manifest["frozen_pin"] == frozen_pin
            and manifest["files"]["handoff.json"] == handoff_pin, "manifest binding")
    keys = v5.train.runs()
    require(set(manifest["files"]) == {"handoff.json", *(v5.v2.filename(*k) for k in keys)},
            "unexpected manifest entries")
    handoff = json.loads(checked(root/"score"/"handoff.json", handoff_pin))
    require(handoff["commit"] == BASE and handoff["primary"] == "E_vs_D" and
            handoff["state_weight"] == cfg["state_weight"] and handoff["rules"] == cfg["rules"],
            "different V5 handoff")
    frozen = json.loads(checked(root/"frozen.json", frozen_pin))
    require(frozen["plan_pin"] == plan_pin and len(plan_pin) == 64, "wrong plan")
    locks = v5.v2.pair_locks()
    v5.validate_runs(frozen["runs"], dict(protocol=cfg, pairs=locks))
    require([(r["seed"], r["arm"]) for r in handoff["runs"]] == keys, "wrong handoff order")
    artifacts = {}
    for key, row, result in zip(keys, frozen["runs"], handoff["runs"], strict=True):
        name = v5.v2.filename(*key)
        blobs = {k: checked(root/folder/name, row[k])
                 for folder, k in (("train", "weights"), ("probes", "probe"))}
        artifacts[key] = (blobs, result["public_states"])
    return artifacts, locks


def fresh(seed):
    return v5.engine.fresh(seed).eval().requires_grad_(False)


def self_test():
    protocol()
    paths = state.fixture()
    model = fresh(1)
    probe = v5.v2.score.calibrate(model, list(v5.base.family(8, 8)))
    result = state.diagnose(model, probe, paths, v5.score.public_states(model))
    require(result["same_start"][0] == result["same_endpoint"][0], "t=0 mismatch")
    for key in state.PAIRS:
        row = result["same_start"][0][key]
        require(row["n"] == row["aligned"] and abs(row["cosine"]-1) < 1e-8, "t=0 control")
    return dict(public_windows=len(paths), state_times=state.TIMES, reference_match=True,
                t0_control=True, endpoint_pairs={k: r["n"] for k, r in result["same_endpoint"][5].items()},
                archive_reads=0, optimizer_updates=0)


def run(root, out, **pins):
    require(not out.exists() and not out.is_symlink() and out.parent.is_dir()
            and all(not out.resolve().is_relative_to(p) for p in (root.resolve(), REPO)),
            "use a new file outside the project and V5 archive")
    cfg, commit = protocol()
    artifacts, locks = read_artifacts(root, cfg, **pins)
    paths = state.fixture()
    runs = []
    for seed in v5.base.SEEDS:
        model = fresh(seed)
        require(v5.train.initialization_sha(model) == locks[str(seed)]["init"],
                "initialization control mismatch")
        runs.append(dict(seed=seed, arm="init",
                         **state.diagnose(model, None, paths, v5.score.public_states(model))))
        for arm in "DE":
            pair, reference = artifacts[seed, arm]
            model, probe = deserialize(pair)
            runs.append(dict(seed=seed, arm=arm, **state.diagnose(model, probe, paths, reference)))
        print(f"seed {seed}: initial / D / E verified", flush=True)
    report = dict(schema="genesis-v5.1-public", base=BASE, commit=commit,
                  torch=str(torch.__version__), threads=torch.get_num_threads(),
                  public_windows=len(paths), verified_pairs=len(artifacts), reference_match=True,
                  state_times=state.TIMES, readout_steps=list(range(1, 6)),
                  gate_low=state.LOW, gate_high=state.HIGH, optimizer_updates=0, runs=runs)
    payload = json.dumps(report, allow_nan=False, indent=2)+"\n"
    with out.open("x", encoding="utf-8") as f:
        f.write(payload)
    print("summary SHA256", v5.v1.digest(out))


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    stages = parser.add_subparsers(dest="stage")
    stages.add_parser("self-test")
    p = stages.add_parser("diagnose", allow_abbrev=False)
    for name in ("root", "out"):
        p.add_argument("--"+name, type=Path, required=True)
    for name in ("plan", "frozen", "manifest", "handoff"):
        p.add_argument("--"+name+"-pin", required=True)
    p.add_argument("--execute-diagnostic", action="store_true", required=True)
    args = parser.parse_args(argv)
    v5.engine.configure("cpu")
    if args.stage == "diagnose":
        run(args.root, args.out, plan_pin=args.plan_pin, frozen_pin=args.frozen_pin,
            manifest_pin=args.manifest_pin, handoff_pin=args.handoff_pin)
    else:
        print(json.dumps(self_test(), allow_nan=False, indent=2))


if __name__ == "__main__":
    main()
