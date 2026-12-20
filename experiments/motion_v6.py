# SPDX-FileCopyrightText: 2026 ljm-233
# SPDX-License-Identifier: AGPL-3.0-only
"""Genesis V6: public preflight by default. Official stages require separate opt-in."""
import argparse
import json
from pathlib import Path
from time import perf_counter

import torch

from experiments import motion_v2 as v2
from experiments import motion_v2_data as base
from experiments import motion_v2_train as engine
from experiments import motion_v5 as v5
from experiments import motion_v6_data as data
from experiments import motion_v6_score as score
from experiments import motion_v6_train as train
from experiments import two_frame_motion as v1
from experiments.motion_v2_data import require


def protocol():
    config = v5.protocol()
    config.pop("state_weight")
    for module in (data, score, train):
        config["sources"][module.__name__] = v1.digest(Path(module.__file__))
    config["sources"]["motion_v6"] = v1.digest(Path(__file__))
    n = base.SIZES["train"]*base.WINDOWS*base.EPOCHS
    config.update(version="genesis-motion-v6", half_steps=n//base.BATCH//2,
                  training_order=list(train.ORDER), weights=train.WEIGHTS, primary="F_vs_D",
                  rules=score.RULES, anchors_m=[list(p) for p in data.ANCHORS],
                  budget={arm: train.budget(arm, n) for arm in train.WEIGHTS})
    return config


def prepare(root, env):
    repo = Path(__file__).resolve().parents[1]
    require(not root.is_symlink() and not root.exists() and not root.resolve().is_relative_to(repo),
            "use a new private directory outside the project")
    checks = train.preflight(env["device"])
    audit = data.audit()
    config = protocol()
    root.mkdir(mode=0o700)
    groups = base.draw_groups()
    base.validate_groups(groups)
    hashes = {k: base.ordered_hash(data.paths_for(ids)) for k, ids in groups.items()}
    plan = dict(protocol=config, environment=env, groups=groups, pairs=v2.pair_locks(),
                checks=checks, audit=audit, frame_sha256=hashes)
    v2.write_lock(root/"plan.json", plan)


def read_plan(root, pin):
    require(not root.is_symlink(), "linked archive")
    plan = v2.read_lock(root/"plan.json", pin)
    require(plan["protocol"] == protocol(), "source, commit or protocol changed")
    require(plan["environment"]["torch"] == str(torch.__version__), "PyTorch changed")
    base.validate_groups(plan["groups"])
    return plan


def validate_runs(runs, plan):
    require([(r["seed"], r["arm"]) for r in runs] == train.runs(), "missing or reordered run")
    midpoints = {}
    for r in runs:
        seed, arm = r["seed"], r["arm"]
        expected = plan["pairs"][str(seed)]
        require(r["init"] == expected["init"] and r["order"] == expected["order"], "unpaired run")
        budget = plan["protocol"]["budget"][arm]
        require(all(r[k] == v for k, v in budget.items()), "wrong budget")
        require([p["weights"] for p in r["phases"]] == train.WEIGHTS[arm] and
                all(p["steps"] == budget["steps"]//2 for p in r["phases"]), "wrong phases")
        require(all(len(p["mean_by_horizon"]) == len(p["weights"]) and "state_weight" not in p
                    for p in r["phases"]), "unexpected supervision")
        require(midpoints.setdefault(seed, r["midpoint"]) == r["midpoint"],
                "D/F midpoint mismatch")


def train_all(root, pin, env):
    plan = read_plan(root, pin)
    require(plan["environment"] == env, "training environment changed")
    dest = root/"train"
    dest.mkdir()
    start = perf_counter()
    mids = {}
    x = train.clips(data.checked_paths(plan, "train"))
    runs = []
    for seed, arm in train.runs():
        path = dest/v2.filename(seed, arm)
        order = base.schedule(seed, len(x), base.EPOCHS)
        r = train.fit(x, seed, arm, order, env["device"], path, plan["pairs"][str(seed)],
                      mids.get(seed))
        mids[seed] = r["midpoint"]
        runs.append(r)
        v1.save(path.with_suffix(".json"), r)
        print(f"{seed} {arm} complete: {r['steps']} updates", flush=True)
    validate_runs(runs, plan)
    calibration = data.checked_paths(plan, "calibration")
    probes = root/"probes"
    probes.mkdir()
    for r in runs:
        name = v2.filename(r["seed"], r["arm"])
        require(v1.digest(dest/name) == r["weights"], "checkpoint changed before calibration")
        probe = v2.score.calibrate(v2.load_model(dest/name), calibration)
        with (probes/name).open("xb") as stream:
            torch.save(probe, stream)
        r["probe"] = v1.digest(probes/name)
    v2.write_lock(root/"frozen.json", dict(plan_pin=pin, runs=runs, wall_s=perf_counter()-start))


def evaluate_all(root, pin, frozen_pin):
    engine.configure("cpu")
    plan = read_plan(root, pin)
    frozen = v2.read_lock(root/"frozen.json", frozen_pin)
    require(frozen["plan_pin"] == pin, "different plan")
    validate_runs(frozen["runs"], plan)
    for r in frozen["runs"]:
        for folder, key in (("train", "weights"), ("probes", "probe")):
            path = root/folder/v2.filename(r["seed"], r["arm"])
            require(path.is_file() and not path.parent.is_symlink() and not path.is_symlink()
                    and v1.digest(path) == r[key], "changed "+key)
    dest = root/"score"
    dest.mkdir()
    paths = data.checked_paths(plan, "evaluation")
    by_seed, summaries, costs, predictions = {}, [], {}, {}
    for r in frozen["runs"]:
        seed, arm = r["seed"], r["arm"]
        name = v2.filename(seed, arm)
        model = v2.load_model(root/"train"/name)
        probe = torch.load(root/"probes"/name, map_location="cpu", weights_only=True)
        rows, outputs, diagnostics = v5.score.evaluate(model, probe, paths)

        with (dest/name).open("xb") as stream:
            torch.save(outputs, stream)
        by_seed.setdefault(seed, {})[arm] = rows
        predictions.setdefault(seed, {})[arm] = outputs["model"]
        cost = {k: r[k] for k in ("steps", "windows", "target_frames", "state_updates", "phases",
                                  "fit_wall_s", "arm_wall_s", "peak_allocated_bytes", "peak_reserved_bytes")}
        costs.setdefault(seed, {})[arm] = cost["fit_wall_s"]
        summaries.append(dict(seed=seed, arm=arm, cost=cost, horizons=rows, trajectories=diagnostics))
    comparison = score.comparison(by_seed)
    ratios = [dict(seed=s, F_over_D=c["F"]/c["D"]) for s, c in costs.items()]
    counts = [dict(seed=s, by_speed=score.paired_counts(paths, p["D"], p["F"]))
              for s, p in sorted(predictions.items())]
    handoff = dict(commit=plan["protocol"]["commit"], runs=summaries, wall_s=frozen["wall_s"],
                   primary="F_vs_D", comparison=comparison, fit_wall_ratios=ratios,
                   rules=score.RULES, paired_counts=counts)
    v1.save(dest/"handoff.json", handoff)
    print("handoff.json SHA256", v1.digest(dest/"handoff.json"))
    manifest = {p.name: v1.digest(p) for p in sorted(dest.iterdir())}
    v2.write_lock(dest/"manifest.json", dict(plan_pin=pin, frozen_pin=frozen_pin, files=manifest))
    print(json.dumps(comparison["verdict"], allow_nan=False, indent=2))


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    stages = parser.add_subparsers(dest="stage")
    for stage in ("preflight", "prepare", "train", "score"):
        p = stages.add_parser(stage, allow_abbrev=False)
        if stage != "score":
            p.add_argument("--device", choices=("cpu", "cuda"), required=stage != "preflight", default="cpu")
        if stage != "preflight":
            p.add_argument("--root", required=True, type=Path)
            p.add_argument("--execute-"+stage, required=True, action="store_true")
        if stage in ("train", "score"):
            p.add_argument("--pin", required=True)
        if stage == "score":
            p.add_argument("--frozen-pin", required=True)
    args = parser.parse_args(argv)
    if args.stage == "score":
        return evaluate_all(args.root, args.pin, args.frozen_pin)
    device = getattr(args, "device", "cpu")
    env = engine.configure(device)
    if args.stage == "prepare":
        prepare(args.root, env)
    elif args.stage == "train":
        train_all(args.root, args.pin, env)
    else:
        print(json.dumps(dict(environment=env, audit=data.audit(), checks=train.preflight(device)),
                         indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
