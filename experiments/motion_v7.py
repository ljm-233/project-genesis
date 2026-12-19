# SPDX-FileCopyrightText: 2026 ljm-233
# SPDX-License-Identifier: AGPL-3.0-only
"""Genesis V7.0: public preflight by default. Official stages require separate opt-in."""
import argparse
import json
from pathlib import Path
from time import perf_counter

import torch

from experiments import motion_v2 as v2
from experiments import motion_v2_data as base
from experiments import motion_v2_train as engine
from experiments import motion_v61 as prior
from experiments import motion_v62_state as pairs
from experiments import motion_v7_data as data
from experiments import motion_v7_score as score
from experiments import motion_v7_train as train
from experiments import two_frame_motion as v1
from experiments.motion_v2_data import require


def protocol():
    cfg = v2.protocol()
    for module in (prior.data, prior.train, prior.score, prior.train.v3, prior.train.v6,
                   prior.data.old, pairs, data, score, train):
        cfg["sources"][module.__name__] = v1.digest(Path(module.__file__))
    cfg["sources"]["motion_v7"] = v1.digest(Path(__file__))
    cfg.pop("horizons")
    cfg.update(version="genesis-motion-v7.0", training_order=[list(p) for p in train.runs()],
               gaps=list(data.GAPS), prefix=data.VISIBLE, gray=data.GRAY,
               training_gap=1, mask_offset=train.OFFSET, half_steps=1000,
               weights=train.WEIGHTS, rules=score.RULES, readout="visible_template_energy",
               anchors_m=[list(p) for p in data.ANCHORS],
               budget={arm: train.budget(arm) for arm in train.ARMS})
    return cfg


def preflight(device):
    checks = train.preflight(device)
    model = engine.fresh(1).eval().requires_grad_(False)
    sample = list(data.family(*data.FIXTURE))[:16]
    prefix = v1.images(q for p in sample for q in p[:5]).view(16, 5, 1, 64, 64)
    free = model(prefix, horizon=9)
    for k in data.GAPS:
        branches = score.masked_predictions(model, prefix, k)
        if not k:
            require(torch.equal(branches["masked"], free[:, 0]), "k=0 mismatch")
        if k == 1:
            require(torch.equal(branches["masked"], model(train.bank(sample)[16:, :6], horizon=1)[:, 0]),
                    "train/eval mask mismatch")
        require(all(z.isfinite().all() for z in branches.values()), "nonfinite control")
    checks.update(cpu_suffix_symmetry=True, same_mask=True, k0_matches_free=True)
    return checks


def prepare(root, env):
    repo = Path(__file__).resolve().parents[1]
    require(not root.is_symlink() and not root.exists() and not root.resolve().is_relative_to(repo),
            "use a new private directory outside the project")
    checks = preflight(env["device"])
    audit = data.audit()
    config = protocol()
    root.mkdir(mode=0o700)
    groups = base.draw_groups()
    base.validate_groups(groups)
    hashes = {k: data.hashes(data.paths_for(ids)) for k, ids in groups.items()}
    plan = dict(protocol=config, environment=env, groups=groups, pairs=train.locks(),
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
        lock = plan["pairs"][str(seed)]
        require(r["init"] == lock["init"] and r["order"] == lock["order"]
                and r["effective"] == lock["mixed" if arm == "mixed" else "order"], "unpaired run")
        require(all(r[k] == v for k, v in plan["protocol"]["budget"][arm].items()), "wrong budget")
        require([p["weights"] for p in r["phases"]] == train.WEIGHTS
                and all(p["steps"] == plan["protocol"]["half_steps"] and len(p["weights"]) == len(p["mean_by_horizon"])
                        for p in r["phases"]), "wrong supervision")
        require(set(r["midpoint"]) == {"online", "ema"} and r["midpoint"] ==
                midpoints.setdefault(seed, r["midpoint"]), "midpoint divergence")


def train_all(root, pin, env):
    plan = read_plan(root, pin)
    require(plan["environment"] == env, "training environment changed")
    dest = root/"train"
    dest.mkdir()
    start = perf_counter()
    x = train.bank(data.checked(plan, "train"))
    runs = []
    for seed, arm in train.runs():
        path = dest/v2.filename(seed, arm)
        order = base.schedule(seed, len(x)//2, base.EPOCHS)
        r = train.fit(x, seed, arm, order, env["device"], path, plan["pairs"][str(seed)])
        runs.append(r)
        v1.save(path.with_suffix(".json"), r)
        print(f"{seed} {arm} complete: {r['steps']} updates", flush=True)
    validate_runs(runs, plan)
    calibration = [p[3:10] for p in data.checked(plan, "calibration")]
    probes = root/"probes"
    probes.mkdir()
    for r in runs:
        name = v2.filename(r["seed"], r["arm"])
        require(v1.digest(dest/name) == r["weights"], "checkpoint changed before calibration")
        probe = v2.score.calibrate(v2.load_model(dest/name), calibration)
        require(all(t.isfinite().all() for t in probe), "invalid calibration")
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
    paths = data.checked(plan, "evaluation")
    summaries, paired, arms = [], [], {}
    for r in frozen["runs"]:
        seed, arm = r["seed"], r["arm"]
        name = v2.filename(seed, arm)
        model = v2.load_model(root/"train"/name)
        probe = torch.load(root/"probes"/name, map_location="cpu", weights_only=True)
        require(all(t.isfinite().all() for t in probe), "nonfinite probe")
        rows, outputs = score.evaluate(model, probe, paths)
        with (dest/name).open("xb") as stream:
            torch.save(outputs, stream)
        arms[arm] = outputs
        cost = {k: r[k] for k in ("steps", "windows", "masked_windows", "input_frames",
                                  "target_frames", "state_updates", "phases", "fit_wall_s",
                                  "peak_allocated_bytes", "peak_reserved_bytes")}
        summaries.append(dict(seed=seed, arm=arm, cost=cost, gaps=rows))
        if len(arms) == 2:
            paired.append(score.compare_seed(seed, arms, paths))
            arms = {}
        print(f"scored {seed} {arm}", flush=True)
    verdict = score.verdict(paired)
    handoff = dict(version=plan["protocol"]["version"], commit=plan["protocol"]["commit"],
                   torch=str(torch.__version__), threads=torch.get_num_threads(), runs=summaries,
                   train_wall_s=frozen["wall_s"], paired=paired, verdict=verdict, rules=score.RULES)
    v1.save(dest/"handoff.json", handoff)
    print("handoff.json SHA256", v1.digest(dest/"handoff.json"))
    expected = {"handoff.json"} | {v2.filename(s, a) for s, a in train.runs()}
    require({p.name for p in dest.iterdir()} == expected, "unexpected score files")
    manifest = {name: v1.digest(dest/name) for name in sorted(expected)}
    v2.write_lock(dest/"manifest.json", dict(plan_pin=pin, frozen_pin=frozen_pin, files=manifest))
    print(json.dumps(verdict, allow_nan=False, indent=2))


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
        print(json.dumps(dict(environment=env, audit=data.audit(), checks=preflight(device)),
                         indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
