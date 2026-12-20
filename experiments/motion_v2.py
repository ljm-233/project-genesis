# SPDX-FileCopyrightText: 2026 ljm-233
# SPDX-License-Identifier: AGPL-3.0-only
"""V2 experiment. With no arguments, check only public fixtures without optimizer updates."""
import argparse
import json
from pathlib import Path
import subprocess
from time import perf_counter

import torch

from experiments import motion_v2_data as data
from experiments import motion_v2_score as score
from experiments import motion_v2_train as train
from experiments import two_frame_motion as v1
from experiments.motion_v2_data import require
from experiments.train_curriculum import initialization_sha


def protocol():
    sources = v1.source_hashes()
    for module in (data, train, score):
        sources[module.__name__] = v1.digest(Path(module.__file__))
    sources["motion_v2"] = v1.digest(Path(__file__))
    sources["curriculum_model"] = v1.digest(Path(__file__).with_name("curriculum_model.py"))
    repo = Path(__file__).resolve().parents[1]
    commit = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=repo, text=True).strip()
    return dict(version="genesis-motion-v2", commit=commit, sources=sources,
                epochs=data.EPOCHS, batch=data.BATCH, seeds=list(data.SEEDS), horizons=data.HORIZONS,
                learning_rate=train.LR, weight_decay=train.DECAY, gradient_clip=train.CLIP,
                ema=train.EMA, shuffle_offset=1000, rules=score.RULES)


def pair_locks():
    n = data.SIZES["train"] * data.WINDOWS
    return {str(s): dict(init=initialization_sha(train.fresh(s)),
                         order=data.schedule_hash(data.schedule(s, n, data.EPOCHS))) for s in data.SEEDS}


def write_lock(path, contents):
    v1.save(path, contents)
    print(f"{path.name} SHA256 {v1.digest(path)}", flush=True)


def read_lock(path, pin):
    require(path.is_file() and not path.is_symlink() and v1.digest(path) == pin,
            f"{path.name} SHA mismatch")
    return json.loads(path.read_text())


def prepare(root, env):
    require(not root.exists(), "use a new private directory")
    require(not root.resolve().is_relative_to(Path(__file__).resolve().parents[1]),
            "keep the private split outside the project")
    groups = data.draw_groups()
    plan = dict(protocol=protocol(), environment=env, pairs=pair_locks(),
                groups=groups, audit=data.audit(), frame_sha256=data.partition(groups))
    root.mkdir(mode=0o700)
    write_lock(root/"plan.json", plan)


def read_plan(root, pin):
    plan = read_lock(root/"plan.json", pin)
    require(plan["protocol"] == protocol(), "source, commit or protocol changed")
    require(plan["environment"]["torch"] == str(torch.__version__), "PyTorch changed")
    data.validate_groups(plan["groups"])
    return plan


def filename(seed, arm):
    return f"{seed}-{arm}.pt"


def load_model(path):
    model = v1.SpatialWorldModel()
    model.load_state_dict(torch.load(path, map_location="cpu", weights_only=True))
    return model.eval().requires_grad_(False)


def train_all(root, pin, env):
    plan = read_plan(root, pin)
    require(plan["environment"] == env, "training environment differs from preparation")
    dest = root/"train"
    dest.mkdir()
    start = perf_counter()
    x = train.clips(data.checked_paths(plan, "train"))
    runs = []
    for seed, arm in data.run_order():
        schedule = data.schedule(seed, len(x), data.EPOCHS)
        r = train.fit(x, seed, arm, schedule, env["device"], dest/filename(seed, arm),
                      plan["pairs"][str(seed)])
        runs.append(r)
        v1.save(dest/f"{seed}-{arm}.json", r)
        print(f"{seed} {arm} complete: {r['steps']} updates", flush=True)
    # Only after the last training update do we access the independent calibration family.
    torch.set_num_threads(1)
    calibration = data.checked_paths(plan, "calibration")
    probes = root/"probes"
    probes.mkdir()
    for r in runs:
        name = filename(r["seed"], r["arm"])
        model = load_model(dest/name)
        probe = score.calibrate(model, calibration)
        with (probes/name).open("xb") as f:
            torch.save(probe, f)
        r["probe"] = v1.digest(probes/name)
    write_lock(root/"frozen.json", dict(plan_pin=pin, runs=runs, wall_s=perf_counter()-start))


def verify_frozen(root, pin, frozen_pin, plan):
    frozen = read_lock(root/"frozen.json", frozen_pin)
    runs = frozen["runs"]
    require(frozen["plan_pin"] == pin and
            [(r["seed"], r["arm"]) for r in runs] == data.run_order(), "incomplete or reordered runs")
    windows = data.SIZES["train"] * data.WINDOWS * data.EPOCHS
    for r in runs:
        seed, arm = r["seed"], r["arm"]
        h = data.HORIZONS[arm]
        expected = plan["pairs"][str(seed)]
        require(r["init"] == expected["init"] and r["order"] == expected["order"],
                "unpaired runs")
        require(r["steps"] == windows//data.BATCH and r["windows"] == windows and
                r["horizon"] == h and r["target_frames"] == windows*h and
                r["state_updates"] == windows*(1+h), "budget mismatch")
        for folder, key in (("train", "weights"), ("probes", "probe")):
            path = root/folder/filename(seed, arm)
            require(path.is_file() and not path.is_symlink() and v1.digest(path) == r[key],
                    f"changed {key} for {seed}/{arm}")
    return frozen


def cost_ratio(a, b):
    result = {k: b[k]/a[k] for k in ("fit_wall_s", "arm_wall_s")}
    for key in ("first_epoch", "steady"):
        result[key+"_wall"] = b[key]["wall_s"]/a[key]["wall_s"]
    if a["steady"]["cuda_event_s"] is not None:
        ga, gb = [sum(r[k]["cuda_event_s"] for k in ("first_epoch", "steady")) for r in (a, b)]
        result["cuda_event"] = gb/ga if ga else None
    return result


def evaluate_all(root, pin, frozen_pin):
    train.configure("cpu")
    plan = read_plan(root, pin)
    frozen = verify_frozen(root, pin, frozen_pin, plan)
    dest = root/"score"
    dest.mkdir()
    paths = data.checked_paths(plan, "evaluation")
    runs = {(r["seed"], r["arm"]): r for r in frozen["runs"]}
    pairs, summaries = [], []
    for seed in data.SEEDS:
        steps = {}
        for arm in data.HORIZONS:
            name = filename(seed, arm)
            model = load_model(root/"train"/name)
            probe = torch.load(root/"probes"/name, map_location="cpu", weights_only=True)
            steps[arm], predictions = score.evaluate(model, probe, paths)
            with (dest/name).open("xb") as f:
                torch.save(predictions, f)
            v1.save(dest/f"{seed}-{arm}.json", steps[arm])
            # Allowlist aggregate fields. No split identifiers, digests, paths or examples.
            cost = {key: runs[seed, arm][key] for key in (
                "steps", "windows", "target_frames", "state_updates", "first_epoch", "steady",
                "fit_wall_s", "arm_wall_s", "peak_allocated_bytes", "peak_reserved_bytes")}
            summaries.append(dict(seed=seed, arm=arm, cost=cost, horizons=steps[arm]))
        pair = score.pair_decision(steps["A"], steps["B"])
        pair.update(seed=seed, B_over_A=cost_ratio(runs[seed, "A"], runs[seed, "B"]))
        pairs.append(pair)
    decision = score.verdict(pairs)
    v1.save(dest/"report.json", dict(plan_pin=pin, frozen_pin=frozen_pin, pairs=pairs,
                                      verdict=decision))
    v1.save(dest/"handoff.json", dict(commit=plan["protocol"]["commit"], pairs=pairs,
                                       verdict=decision, runs=summaries, wall_s=frozen["wall_s"]))
    print(json.dumps(decision, indent=2, allow_nan=False))
    return decision


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    stages = parser.add_subparsers(dest="stage")
    for stage in ("preflight", "prepare", "train", "score"):
        options = stages.add_parser(stage)
        if stage != "score":
            options.add_argument("--device", choices=("cpu", "cuda"),
                                 required=stage != "preflight", default="cpu")
        if stage != "preflight":
            options.add_argument("--root", required=True, type=Path)
        if stage in ("train", "score"):
            options.add_argument("--pin", required=True)
        if stage == "train":
            options.add_argument("--execute-training", required=True, action="store_true")
        if stage == "score":
            options.add_argument("--frozen-pin", required=True)
            options.add_argument("--execute-scoring", required=True, action="store_true")
    args = parser.parse_args(argv)
    if args.stage == "score":
        evaluate_all(args.root, args.pin, args.frozen_pin)
        return
    device = getattr(args, "device", "cpu")
    env = train.configure(device)
    if args.stage == "prepare":
        prepare(args.root, env)
    elif args.stage == "train":
        train_all(args.root, args.pin, env)
    else:
        print(json.dumps(dict(environment=env, audit=data.audit(), checks=train.preflight(device)),
                         indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
