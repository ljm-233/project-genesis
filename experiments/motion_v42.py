# SPDX-FileCopyrightText: 2026 ljm-233
# SPDX-License-Identifier: AGPL-3.0-only
"""Frozen V4 state interventions. Default to a public, zero-update CPU self-test."""
import argparse
from hashlib import sha256
import json
from pathlib import Path

import torch

from experiments import motion_v41 as v41
from experiments import motion_v42_state as state
from experiments.motion_v2_data import require

V41 = "61a9bd35714d7f6ac82a95fff1060e91d277be24"
REPO = Path(__file__).resolve().parents[1]


def reference_rows(path, pin, root):
    require(path.is_file() and not path.is_symlink() and not path.resolve().is_relative_to(root.resolve()),
            "use the standalone V4.1 public aggregate outside V4")
    data = path.read_bytes()
    require(sha256(data).hexdigest() == pin, "V4.1 summary SHA mismatch")
    ref = json.loads(data)
    expected = dict(schema="genesis-v4.1-public", commit=V41, base=v41.V4, threads=1,
                    torch=str(torch.__version__), public_windows=200, verified_pairs=15,
                    calibration_frames=64, optimizer_updates=0, control_limit_m=v41.ro.MAX_CONTROL_ERROR_M,
                    step_tolerance_m=v41.metrics.STEP_TOL)
    require(all(ref.get(k) == v for k, v in expected.items()), "wrong V4.1 protocol or environment")
    rows = ref["runs"]
    require([(r["seed"], r["arm"]) for r in rows] == sorted(v41.v4.train.runs()),
            "missing or reordered reference")
    return {(r["seed"], r["arm"]): r for r in rows}


def self_test():
    v41.protocol()
    paths = v41.ro.public_set()
    model = v41.v4.engine.fresh(1).eval().requires_grad_(False)
    probe = v41.v4.v2.score.calibrate(model, list(v41.v4.base.family(8, 8)))
    smoke = paths[:16]
    ref = v41.metrics.diagnose(model, probe, smoke)
    result = state.diagnose(model, probe, smoke, ref)
    return dict(public_windows=len(paths), smoke_windows=len(smoke), cuts=state.CUTS,
                branches=state.BRANCHES, off_grid=result["off_grid"], pl_reference_match=True,
                exact_replays=["PL", "ES", "Reset"], optimizer_updates=0, archive_reads=0)


def run(root, plan_pin, frozen_pin, reference, reference_pin, out):
    require(not out.exists() and not out.is_symlink() and out.parent.is_dir()
            and all(not out.resolve().is_relative_to(p) for p in (root.resolve(), REPO)),
            "use a new summary file outside the repository and V4 archive")
    cfg, commit = v41.protocol()
    refs = reference_rows(reference, reference_pin, root)
    pairs = v41.read_artifacts(root, plan_pin, frozen_pin, cfg)
    paths = v41.ro.public_set()
    runs = []
    for (seed, arm), pair in sorted(pairs.items()):
        model, probe = v41.deserialize(pair)
        result = state.diagnose(model, probe, paths, refs[seed, arm])
        runs.append(dict(seed=seed, arm=arm, **result))
        print(f"{seed}/{arm} public state interventions verified", flush=True)
    report = dict(schema="genesis-v4.2-public", base=v41.V4, reference=V41, commit=commit,
                  torch=str(torch.__version__), threads=torch.get_num_threads(),
                  public_windows=len(paths), verified_pairs=len(pairs), cuts=state.CUTS,
                  branches=state.BRANCHES, exact_replays=["PL", "ES", "Reset"],
                  pl_reference_match=True, position_tolerance_m=.25,
                  step_tolerance_m=v41.metrics.STEP_TOL, control_limit_m=v41.ro.MAX_CONTROL_ERROR_M,
                  optimizer_updates=0, runs=runs)
    payload = json.dumps(report, allow_nan=False, indent=2)+"\n"
    with out.open("x", encoding="utf-8") as stream:
        stream.write(payload)
    print("summary SHA256", v41.v1.digest(out))


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    stages = parser.add_subparsers(dest="stage")
    stages.add_parser("self-test")
    p = stages.add_parser("diagnose", allow_abbrev=False)
    for name in ("root", "reference", "out"):
        p.add_argument("--"+name, type=Path, required=True)
    for name in ("plan-pin", "frozen-pin", "reference-pin"):
        p.add_argument("--"+name, required=True)
    p.add_argument("--execute-diagnostic", action="store_true", required=True)
    args = parser.parse_args(argv)
    v41.v4.engine.configure("cpu")
    if args.stage == "diagnose":
        run(args.root, args.plan_pin, args.frozen_pin, args.reference, args.reference_pin, args.out)
    else:
        print(json.dumps(self_test(), indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
