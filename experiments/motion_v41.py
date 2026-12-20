# SPDX-FileCopyrightText: 2026 ljm-233
# SPDX-License-Identifier: AGPL-3.0-only
"""Frozen V4 representation diagnostic. No arguments runs only a public CPU self-test."""
import argparse
from hashlib import sha256
from io import BytesIO
import json
from pathlib import Path

import torch

from experiments import motion_v4 as v4
from experiments import motion_v41_metrics as metrics
from experiments import motion_v41_readout as ro
from experiments import two_frame_motion as v1
from experiments.motion_v2_data import require

V4 = "d18dc2b64a41b90a40dc74ea49b23c7a0d9b1a22"
# Digest of V4 protocol including source hashes, excluding the new worktree commit.
PROTOCOL_SHA = "7c71434c7e889703ca185e568d82c1e1799b3b8cd23b97fe6920d5f0b80e0356"


def protocol():
    cfg = v4.protocol()
    commit = cfg.pop("commit")
    raw = json.dumps(cfg, sort_keys=True, separators=(",", ":")).encode()
    require(sha256(raw).hexdigest() == PROTOCOL_SHA, "V4 protocol or source changed")
    return cfg, commit


def read_artifacts(root, plan_pin, frozen_pin, cfg):
    """Allowlist only frozen.json and the model/probe pairs. No plan or exam access."""
    require(root.is_dir() and not root.is_symlink(), "expected a real V4 directory")
    frozen = v4.v2.read_lock(root/"frozen.json", frozen_pin)
    require(frozen["plan_pin"] == plan_pin and len(plan_pin) == 64, "wrong original plan pin")
    rows = frozen["runs"]
    require([(r["seed"], r["arm"]) for r in rows] == v4.train.runs(), "expected all V4 runs")
    # The original frozen pin authenticates this list. Recheck its internal pairing.
    pairs = {str(r["seed"]): dict(init=r["init"], order=r["order"]) for r in rows if r["arm"] == "A"}
    v4.validate_runs(rows, dict(protocol=cfg, pairs=pairs))
    blobs = {}
    for r in rows:
        key = r["seed"], r["arm"]
        blobs[key] = {}
        for folder, field in (("train", "weights"), ("probes", "probe")):
            path = root/folder/v4.v2.filename(*key)
            require(path.is_file() and not path.parent.is_symlink() and not path.is_symlink(),
                    f"missing or linked {field} {key}")
            raw = path.read_bytes()
            require(sha256(raw).hexdigest() == r[field], f"changed {field} {key}")
            blobs[key][field] = raw
    return blobs


def deserialize(pair):
    weights, probe = [torch.load(BytesIO(pair[k]), map_location="cpu", weights_only=True)
                      for k in ("weights", "probe")]
    model = v1.SpatialWorldModel()
    model.load_state_dict(weights, strict=True)
    require(all(p.isfinite().all() for p in model.parameters()), "nonfinite weights")
    require(isinstance(probe, tuple) and len(probe) == 2 and
            all(x.shape == shape and x.dtype == torch.float32 and x.isfinite().all()
                for x, shape in zip(probe, ((1, 12, 32, 32), (16, 12, 5, 5)), strict=True)),
            "invalid probe")
    return model.eval().requires_grad_(False), probe


def self_test():
    protocol()
    paths = ro.public_set()
    model = v4.engine.fresh(1).eval().requires_grad_(False)
    # Disposable V4-format reference templates, also outside all V4 candidate regions.
    probe = v4.v2.score.calibrate(model, list(v4.base.family(8, 8)))
    result = metrics.diagnose(model, probe, paths[:16])
    return dict(public_windows=len(paths), smoke_windows=16, calibration_frames=64,
                off_grid=result["off_grid"], optimizer_updates=0, archive_reads=0)


def focus(report):
    """Same short comparison for every seed; no best-seed selection."""
    slow, fast = [report["by_speed"][k] for k in ("0.5", "1.0")]
    h5, h3 = slow["horizons"][4], fast["horizons"][2]
    return dict(slow_h5_on_original_rejects=h5["on_original_rejects"],
                slow_h5_rejected_features=h5["rejected_features"],
                fast_h3_original_half=h3["original_half_n"],
                fast_h3_continuous_on_half=h3.get("continuous_on_original_half"),
                fast_h2_to_h3={k: edges[1] for k, edges in fast["edges"].items()})


def run(root, plan_pin, frozen_pin, out):
    repo = Path(__file__).resolve().parents[1]
    require(not out.exists() and not out.is_symlink() and out.parent.is_dir()
            and all(not out.resolve().is_relative_to(p) for p in (root.resolve(), repo)),
            "use a new summary file outside the repository and V4 archive")
    cfg, commit = protocol()
    pairs = read_artifacts(root, plan_pin, frozen_pin, cfg)
    paths = ro.public_set()
    runs, comparison = [], []
    for (seed, arm), pair in sorted(pairs.items()):
        model, probe = deserialize(pair)
        result = metrics.diagnose(model, probe, paths)
        runs.append(dict(seed=seed, arm=arm, **result))
        comparison.append(dict(seed=seed, arm=arm, **focus(result)))
        print(f"{seed}/{arm} public diagnostic complete", flush=True)
    report = dict(schema="genesis-v4.1-public", base=V4, commit=commit,
                  torch=str(torch.__version__), threads=torch.get_num_threads(),
                  public_windows=len(paths), calibration_frames=64, verified_pairs=len(pairs),
                  step_tolerance_m=metrics.STEP_TOL, control_limit_m=ro.MAX_CONTROL_ERROR_M,
                  optimizer_updates=0, comparison=comparison, runs=runs)
    payload = json.dumps(report, allow_nan=False, indent=2)+"\n"
    with out.open("x", encoding="utf-8") as stream:
        stream.write(payload)
    print("summary SHA256", v1.digest(out))


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    stages = parser.add_subparsers(dest="stage")
    stages.add_parser("self-test")
    p = stages.add_parser("diagnose", allow_abbrev=False)
    p.add_argument("--root", type=Path, required=True)
    p.add_argument("--plan-pin", required=True)
    p.add_argument("--frozen-pin", required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--execute-diagnostic", action="store_true", required=True)
    args = parser.parse_args(argv)
    v4.engine.configure("cpu")
    if args.stage == "diagnose":
        run(args.root, args.plan_pin, args.frozen_pin, args.out)
    else:
        print(json.dumps(self_test(), indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
