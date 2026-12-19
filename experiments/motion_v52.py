# SPDX-FileCopyrightText: 2026 ljm-233
# SPDX-License-Identifier: AGPL-3.0-only
"""V5.2 frozen blank interventions. Default runs a public CPU self-test only."""
import argparse
import json
from pathlib import Path

import torch

from experiments import motion_v51 as previous
from experiments import motion_v52_blank as blank
from experiments.motion_v2_data import require

V51 = "2b99822c44671a11fce18d7a23741e8b1f5b2573"
v5 = previous.v5


def read_reference(root, path, pin):
    require(not path.resolve().is_relative_to(root.resolve()), "use standalone V5.1 aggregate")
    ref = json.loads(previous.checked(path, pin))
    expected = dict(schema="genesis-v5.1-public", base=previous.BASE, commit=V51,
                    torch=str(torch.__version__), threads=1, public_windows=200,
                    verified_pairs=10, reference_match=True, optimizer_updates=0,
                    state_times=list(range(6)), readout_steps=list(range(1, 6)))
    require(all(ref.get(k) == v for k, v in expected.items()), "V5.1 protocol or environment mismatch")
    require([(r["seed"], r["arm"]) for r in ref["runs"]] ==
            [(s, a) for s in v5.base.SEEDS for a in ("init", "D", "E")], "V5.1 runs mismatch")
    return {(r["seed"], r["arm"]): r for r in ref["runs"] if r["arm"] != "init"}


def self_test():
    previous.protocol()
    paths = previous.state.fixture()
    model = previous.fresh(1)
    probe = v5.v2.score.calibrate(model, list(v5.base.family(8, 8)))
    # Short public smoke test with a separate, unchanged V5.1 readout.
    batch = paths[:16]
    pred, _ = previous.state.free(model, previous.state.frames(batch, 2), 5)
    xy = v5.v1.decode(pred.flatten(0, 1), probe).view(len(batch), 5, 2)
    truth = torch.tensor(batch, dtype=torch.double)[:, 2:]/2
    refs = {}
    for speed, start in (("0.5", 0), ("1.0", 4)):
        mask = (torch.arange(len(batch)) % 8)//4 == start//4
        refs[speed] = dict(n=int(mask.sum()), valid=xy[mask].isfinite().all(2).sum(0).tolist(),
                           within_025m=((xy[mask]-truth[mask]).norm(dim=2) <= blank.HIT).sum(0).tolist())
    result = blank.diagnose(model, probe, batch, refs)
    return dict(public_windows=len(paths), smoke_windows=len(batch), replay_match=True,
                affine_max_error=result["affine_max_error"], common_first_step=True,
                wrong_orders=len(blank.WRONG), archive_reads=0, optimizer_updates=0)


def screen(runs):
    """Prespecified E slow-ball diagnostic, separate from the sealed V5 verdict."""
    focus = {r["seed"]: r["by_speed"]["0.5"] for r in runs if r["arm"] == "E"}
    require(set(focus) == set(v5.base.SEEDS), "expected all five E seeds")
    result = {}
    for mode in blank.MODES:
        pairs = []
        for seed, rows in sorted(focus.items()):
            first, last = rows[0], rows[4]
            delta = last[mode]["delta"]
            base = last["original"]
            gain = delta["hits"]-base["hits"]
            held = first[mode]["delta"]["hits"] >= first["original"]["hits"]-1
            coverage = delta["valid"] >= base["valid"]
            beats_bias = delta["hits"] > last[mode]["bias_only"]["hits"]
            beats_wrong = delta["wrong_time"]["hit_gain_vs_mean"] > 0
            pairs.append(dict(seed=seed, gain=gain, held_h1=held, coverage_held=coverage,
                              beats_bias=beats_bias, beats_wrong_mean=beats_wrong,
                              supports=gain >= 5 and held and coverage and beats_bias and beats_wrong))
        n = sum(p["supports"] for p in pairs)
        result[mode] = dict(pairs=pairs, supporting_seeds=n, follow_up=n >= 4)
    return result


def run(root, out, reference, reference_pin, **pins):
    require(not out.exists() and not out.is_symlink() and out.parent.is_dir()
            and all(not out.resolve().is_relative_to(p) for p in (root.resolve(), previous.REPO)),
            "use a new file outside the project and V5 archive")
    cfg, commit = previous.protocol()
    refs = read_reference(root, reference, reference_pin)
    artifacts, _ = previous.read_artifacts(root, cfg, **pins)
    paths = previous.state.fixture()
    runs = []
    for (seed, arm), (pair, rms) in sorted(artifacts.items()):
        model, probe = previous.deserialize(pair)
        require(v5.score.public_states(model) == rms, "V5 public state replay mismatch")
        ref = refs[seed, arm]
        result = blank.diagnose(model, probe, paths, ref["by_speed"])
        require(result["scales"]["blank_state_rms"] == ref["blank"]["free"]["state_rms"][:5],
                "V5.1 blank state replay mismatch")
        runs.append(dict(seed=seed, arm=arm, **result))
        print(f"{seed}/{arm} verified", flush=True)
    report = dict(schema="genesis-v5.2-public", base=previous.BASE, reference=V51, commit=commit,
                  torch=str(torch.__version__), threads=torch.get_num_threads(),
                  public_windows=len(paths), verified_pairs=len(artifacts), reference_match=True,
                  matched_state_indices=blank.MATCH, wrong_orders=blank.WRONG,
                  hit_tolerance_m=blank.HIT, affine_atol=blank.AFFINE_ATOL,
                  optimizer_updates=0, exploratory_screen=screen(runs), runs=runs)
    payload = json.dumps(report, allow_nan=False, indent=2)+"\n"
    with out.open("x", encoding="utf-8") as stream:
        stream.write(payload)
    print("summary SHA256", v5.v1.digest(out))


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    stages = parser.add_subparsers(dest="stage")
    stages.add_parser("self-test")
    p = stages.add_parser("diagnose", allow_abbrev=False)
    for name in ("root", "out", "reference"):
        p.add_argument("--"+name, type=Path, required=True)
    for name in ("plan", "frozen", "manifest", "handoff", "reference"):
        p.add_argument("--"+name+"-pin", required=True)
    p.add_argument("--execute-diagnostic", action="store_true", required=True)
    args = parser.parse_args(argv)
    v5.engine.configure("cpu")
    if args.stage == "diagnose":
        run(args.root, args.out, args.reference, args.reference_pin, plan_pin=args.plan_pin,
            frozen_pin=args.frozen_pin, manifest_pin=args.manifest_pin, handoff_pin=args.handoff_pin)
    else:
        print(json.dumps(self_test(), indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
