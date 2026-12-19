# SPDX-FileCopyrightText: 2026 ljm-233
# SPDX-License-Identifier: AGPL-3.0-only
"""V7.1.6 staged protocol. Public self-test is default; formal stages require explicit flags."""
import argparse
import json
from pathlib import Path
import subprocess
import sys
from time import perf_counter

import torch

from experiments import motion_v2_train as engine
from experiments import motion_v2_data as base
from experiments import motion_v716_data as data
from experiments import motion_v716_score as score
from experiments import motion_v716_train as train
from experiments.motion_v2_data import require
from experiments.motion_v716_data import NOISE_SCALE

REPO = Path(__file__).resolve().parents[1]
VERSION = "genesis-motion-v7.1.6"
BASE = "8e02f7a870c96643ceda1e2a3ccf53234da944a1"
STAGE_SPLITS = dict(train="train", calibrate="calibration", score="evaluation")


def protocol():
    cfg = dict(
        version=VERSION,
        base=BASE,
        commit=subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=REPO, text=True).strip(),
        sources={},
        epochs=train.EPOCHS,
        half_epochs=train.HALF_EPOCHS,
        batch=base.BATCH,
        seeds=list(base.SEEDS),
        arms=list(train.ARMS),
        horizon=data.HORIZON,
        history_frames=6,
        steps_per_arm=train.EPOCHS*(data.SIZES["train"]*200//base.BATCH),
        half_steps=train.HALF_EPOCHS*(data.SIZES["train"]*200//base.BATCH),
        budget={arm: train.budget(arm) for arm in train.ARMS},
        weights=train.WEIGHTS,
        learning_rate=engine.LR,
        weight_decay=engine.DECAY,
        gradient_clip=engine.CLIP,
        ema=engine.EMA,
        noise_scale=NOISE_SCALE,
        noise_rule="B gets one [0,0.06) positive last-frame noise per window in each adjacent pair of second-half epochs; independent per occurrence; pair shared",
        anchors_m=[list(a) for a in data.ANCHORS],
        rules=score.RULES,
        checklist=list(score.CHECKLIST),
        readout="template_energy",
    )
    for module in (data, train, score, engine, train.f6, train.f6.v1, train.f6.v6):
        cfg["sources"][module.__name__] = train.f6.v1.digest(Path(module.__file__))
    cfg["sources"]["motion_v716_run"] = train.f6.v1.digest(Path(__file__))
    return cfg


def preflight(device):
    env = engine.configure(device)
    checks = train.preflight(device)
    return dict(environment=env, checks=checks, archive_reads=0, optimizer_updates=0)


def self_test():
    env = preflight("cpu")
    audit = data.audit()
    sample = list(data.family(*data.ANCHORS[0]))[:16]
    x = train.bank(sample)
    require(x.shape == (16, 11, 1, 64, 64), "sample batch shape")
    base_case = score.make_base(data.pairs_for([0, 1, 2])[:16], 716)
    require(base_case["clean"].shape == (16, 6, 1, 64, 64), "sample eval shape")
    return dict(environment=env["environment"], checks=env["checks"], audit=audit,
                synthetic_shapes=dict(train=list(x.shape),
                                      eval=list(base_case["clean"].shape)),
                archive_reads=0, optimizer_updates=0, formal_split_drawn=False)


def _write_lock(path, obj):
    train.f6.v1.save(path, obj)
    path.chmod(0o400)
    return train.f6.v1.digest(path)


def _read_lock(path, pin):
    require(path.is_file() and not path.is_symlink() and train.f6.v1.digest(path) == pin,
            f"{path.name} SHA mismatch")
    return json.loads(path.read_text())


def _write_pin(path, digest):
    with path.open("x") as handle:
        handle.write(digest+"\n")
    path.chmod(0o400)


def _claim(root, stage, plan_pin):
    locks = root/"locks"
    locks.mkdir(exist_ok=True)
    path = locks/f"{STAGE_SPLITS[stage]}.lock"
    payload = dict(stage=stage, split=STAGE_SPLITS[stage], plan_pin=plan_pin,
                   one_time=True)
    with path.open("x") as handle:
        handle.write(json.dumps(payload, indent=2)+"\n")
    path.chmod(0o400)
    return path


def prepare(root, env):
    require(isinstance(root, Path) and not root.exists() and not root.is_symlink()
            and root.parent.is_dir() and not root.resolve().is_relative_to(REPO),
            "use a new private directory outside the repository")
    require(env["device"] in ("cpu", "cuda"), "bad device")
    checks = preflight(env["device"])
    groups = data.draw_groups()
    data.validate_groups(groups)
    cfg = protocol()
    root.mkdir(mode=0o700)
    (root/"locks").mkdir(mode=0o700)
    plan = dict(
        protocol=cfg, environment=env, checks=checks,
        groups=groups, pairs=train.locks(), audit=data.audit(),
        frame_sha256={split: data.hashes(data.paths_for(ids))
                      for split, ids in groups.items()},
        split_locks={split: dict(families=ids, frame_sha256=data.hashes(data.paths_for(ids)))
                     for split, ids in groups.items()},
    )
    pin = _write_lock(root/"plan.json", plan)
    _write_pin(root/"plan.sha256", pin)
    return dict(plan_pin=pin, groups=groups, lock=str(root/"plan.sha256"))


def read_plan(root, pin):
    require(root.is_dir() and not root.is_symlink(), "invalid archive root")
    plan = _read_lock(root/"plan.json", pin)
    require(plan["protocol"] == protocol(), "source, commit or protocol changed")
    require(plan["environment"]["torch"] == str(torch.__version__), "PyTorch changed")
    data.validate_groups(plan["groups"])
    for split, lock in plan.get("split_locks", {}).items():
        require(lock["families"] == plan["groups"][split]
                and lock["frame_sha256"] == plan["frame_sha256"][split],
                "split lock mismatch")
    return plan


def validate_runs(runs, plan):
    require([(r["seed"], r["arm"]) for r in runs] == train.runs(),
            "missing or reordered run")
    midpoints = {}
    for r in runs:
        seed, arm = r["seed"], r["arm"]
        lock = plan["pairs"][str(seed)]
        require(r["init"] == lock["init"] and r["order"] == lock["order"],
                "unpaired run")
        require(r["midpoint"] == midpoints.setdefault(seed, r["midpoint"]),
                "A/B midpoint mismatch")
        require([p["weights"] for p in r["phases"]] == train.WEIGHTS
                and all(p["steps"] == plan["protocol"]["half_steps"] for p in r["phases"]),
                "wrong stage budget")
        expected = plan["protocol"]["budget"][arm]
        require(r["steps"] == expected["steps"]
                and r["noisy_windows"] == expected["noisy_windows"]
                and r["noise_pair_maps"] == expected["noise_pair_maps"],
                "wrong arm budget")


def train_all(root, pin, env):
    plan = read_plan(root, pin)
    require(plan["environment"] == env, "training environment changed")
    _claim(root, "train", pin)
    paths = data.checked(plan, "train")
    x = train.bank(paths)
    dest = root/"train"
    dest.mkdir()
    start = perf_counter()
    runs = []
    midpoints = {}
    for seed, arm in train.runs():
        path = dest/f"{seed}-{arm}.pt"
        order = base.schedule(seed, len(x), train.EPOCHS)
        r = train.fit(x, seed, arm, order, env["device"], path,
                      plan["pairs"][str(seed)],
                      paired_midpoint=midpoints.get(seed))
        midpoints[seed] = r["midpoint"]
        runs.append(r)
        train.f6.v1.save(dest/f"{seed}-{arm}.json", r)
        print(f"{seed} {arm} complete: {r['steps']} updates", file=sys.stderr, flush=True)
    validate_runs(runs, plan)
    training_updates = sum(r["steps"] for r in runs)
    frozen = dict(plan_pin=pin, runs=runs, optimizer_updates=training_updates,
                  checkpoints={f"{r['seed']}-{r['arm']}.pt": r["weights"] for r in runs},
                  wall_s=perf_counter()-start)
    fpin = _write_lock(root/"frozen.json", frozen)
    _write_pin(root/"frozen.sha256", fpin)
    return dict(frozen_pin=fpin, runs=len(runs), wall_s=frozen["wall_s"])


def _model_from_file(path):
    model = train.f6.v1.SpatialWorldModel()
    state = torch.load(path, map_location="cpu", weights_only=True)
    model.load_state_dict(state)
    return model.eval().requires_grad_(False)


def calibrate_all(root, pin, frozen_pin):
    env = engine.configure("cpu")
    plan = read_plan(root, pin)
    frozen = _read_lock(root/"frozen.json", frozen_pin)
    require(frozen["plan_pin"] == pin, "frozen lock belongs to another plan")
    require(set(frozen["checkpoints"]) ==
            {f"{s}-{a}.pt" for s, a in train.runs()}, "checkpoint inventory")
    for name, digest in frozen["checkpoints"].items():
        path = root/"train"/name
        require(path.is_file() and not path.is_symlink()
                and train.f6.v1.digest(path) == digest, "changed checkpoint "+name)
    _claim(root, "calibrate", pin)
    paths = data.checked(plan, "calibration")
    dest = root/"probes"
    dest.mkdir()
    probes = {}
    start = perf_counter()
    for seed, arm in train.runs():
        name = f"{seed}-{arm}.pt"
        model = _model_from_file(root/"train"/name)
        probe = score.calibrate(model, paths)
        probe_path = dest/name
        with probe_path.open("xb") as stream:
            torch.save(probe, stream)
        probes[name] = train.f6.v1.digest(probe_path)
    calibration = dict(plan_pin=pin, frozen_pin=frozen_pin, probes=probes,
                       environment=env, calibration_optimizer_updates=0,
                       wall_s=perf_counter()-start)
    cpin = _write_lock(root/"calibration.json", calibration)
    _write_pin(root/"calibration.sha256", cpin)
    return dict(calibration_pin=cpin, probes=len(probes), wall_s=calibration["wall_s"])


def score_all(root, pin, frozen_pin, calibration_pin):
    env = engine.configure("cpu")
    plan = read_plan(root, pin)
    frozen = _read_lock(root/"frozen.json", frozen_pin)
    calibration = _read_lock(root/"calibration.json", calibration_pin)
    require(frozen["plan_pin"] == pin and calibration["plan_pin"] == pin
            and calibration["frozen_pin"] == frozen_pin, "lock chain broken")
    expected_names = {f"{s}-{a}.pt" for s, a in train.runs()}
    require(set(frozen["checkpoints"]) == expected_names
            and set(calibration["probes"]) == expected_names, "checkpoint/probe inventory")
    # Verify every frozen weight and readout before claiming the one-time evaluation lock
    # or reading any evaluation data.
    for name in sorted(expected_names):
        weights = root/"train"/name
        probe_path = root/"probes"/name
        require(weights.is_file() and not weights.is_symlink()
                and train.f6.v1.digest(weights) == frozen["checkpoints"][name],
                "changed weights "+name)
        require(probe_path.is_file() and not probe_path.is_symlink()
                and train.f6.v1.digest(probe_path) == calibration["probes"][name],
                "changed probe "+name)
    _claim(root, "score", pin)
    evaluation_ids = plan["groups"]["evaluation"]
    paths = data.checked(plan, "evaluation")
    pairs = data.pairs_for(evaluation_ids)
    require(set(map(tuple, pairs)) == set(map(tuple, paths)), "evaluation pair inventory")
    base_case = score.make_base(pairs, score.RULES["main_noise_seed"])
    runs = {}
    start = perf_counter()
    for seed in base.SEEDS:
        arms = {}
        for arm in train.ARMS:
            name = f"{seed}-{arm}.pt"
            weights = root/"train"/name
            probe_path = root/"probes"/name
            require(train.f6.v1.digest(weights) == frozen["checkpoints"][name],
                    "changed weights "+name)
            require(train.f6.v1.digest(probe_path) == calibration["probes"][name],
                    "changed probe "+name)
            model = _model_from_file(weights)
            probe = torch.load(probe_path, map_location="cpu", weights_only=True)
            require(all(torch.isfinite(t).all() for t in probe), "nonfinite probe "+name)
            arms[arm] = dict(
                main=score.evaluate_main(model, probe, base_case),
                exploratory=score.evaluate_exploratory(model, probe, base_case),
            )
        runs[seed] = dict(seed=seed, arms=arms)
        runs[seed]["comparison"] = score.compare_seed(seed, arms)
        print(f"scored seed {seed}", file=sys.stderr, flush=True)
    ordered = [runs[s] for s in sorted(runs)]
    result = score.verdict([r["comparison"] for r in ordered])
    checklist = dict(
        rules=score.RULES,
        items=list(score.CHECKLIST),
        per_seed={str(r["seed"]): r["comparison"]["checks"] for r in ordered},
        h8_by_seed={str(r["seed"]): r["comparison"]["h8"] for r in ordered},
        verdict=result,
    )
    dest = root/"score"
    dest.mkdir()
    summary = dict(
        version=VERSION, commit=plan["protocol"]["commit"], base=BASE,
        plan_pin=pin, frozen_pin=frozen_pin, calibration_pin=calibration_pin,
        rules=score.RULES, checks=plan["checks"], audit=plan["audit"],
        training_cost=dict(wall_s=frozen["wall_s"],
                           runs=[dict(seed=r["seed"], arm=r["arm"],
                                      steps=r["steps"], windows=r["windows"],
                                      noisy_windows=r["noisy_windows"],
                                      fit_wall_s=r["fit_wall_s"],
                                      peak_allocated_bytes=r["peak_allocated_bytes"],
                                      peak_reserved_bytes=r["peak_reserved_bytes"])
                                 for r in frozen["runs"]]),
        training_environment=plan["environment"],
        calibration_environment=calibration.get("environment"),
        scoring_environment=env,
        training_optimizer_updates=frozen["optimizer_updates"],
        scoring_optimizer_updates=0,
        runs=ordered, comparison_checklist=checklist, verdict=result,
        score_wall_s=perf_counter()-start,
    )
    summary_pin = _write_lock(dest/"summary.json", summary)
    checklist_pin = _write_lock(dest/"checklist.json", checklist)
    manifest = dict(plan_pin=pin, frozen_pin=frozen_pin, calibration_pin=calibration_pin,
                    files={"summary.json": summary_pin, "checklist.json": checklist_pin})
    manifest_pin = _write_lock(dest/"manifest.json", manifest)
    _write_pin(dest/"manifest.sha256", manifest_pin)
    return dict(summary_pin=summary_pin, checklist_pin=checklist_pin,
                manifest_pin=manifest_pin, verdict=result)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    stages = parser.add_subparsers(dest="stage")
    stages.add_parser("self-test")
    pre = stages.add_parser("preflight", allow_abbrev=False)
    pre.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    prep = stages.add_parser("prepare", allow_abbrev=False)
    prep.add_argument("--root", type=Path, required=True)
    prep.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    tr = stages.add_parser("train", allow_abbrev=False)
    tr.add_argument("--root", type=Path, required=True)
    tr.add_argument("--pin", required=True)
    tr.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    tr.add_argument("--execute-training", required=True, action="store_true")
    cal = stages.add_parser("calibrate", allow_abbrev=False)
    cal.add_argument("--root", type=Path, required=True)
    cal.add_argument("--pin", required=True)
    cal.add_argument("--frozen-pin", required=True)
    cal.add_argument("--execute-calibration", required=True, action="store_true")
    sc = stages.add_parser("score", allow_abbrev=False)
    sc.add_argument("--root", type=Path, required=True)
    sc.add_argument("--pin", required=True)
    sc.add_argument("--frozen-pin", required=True)
    sc.add_argument("--calibration-pin", required=True)
    sc.add_argument("--execute-evaluation", required=True, action="store_true")
    args = parser.parse_args(argv)
    if args.stage == "preflight":
        print(json.dumps(preflight(args.device), indent=2, allow_nan=False))
    elif args.stage == "prepare":
        env = engine.configure(args.device)
        print(json.dumps(prepare(args.root, env), indent=2, allow_nan=False))
    elif args.stage == "train":
        env = engine.configure(args.device)
        print(json.dumps(train_all(args.root, args.pin, env), indent=2, allow_nan=False))
    elif args.stage == "calibrate":
        print(json.dumps(calibrate_all(args.root, args.pin, args.frozen_pin),
                         indent=2, allow_nan=False))
    elif args.stage == "score":
        print(json.dumps(score_all(args.root, args.pin, args.frozen_pin,
                                   args.calibration_pin), indent=2, allow_nan=False))
    else:
        print(json.dumps(self_test(), indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
