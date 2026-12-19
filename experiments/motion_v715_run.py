# SPDX-FileCopyrightText: 2026 ljm-233
# SPDX-License-Identifier: AGPL-3.0-only
"""One handoff. Default is public self-test. Only run --execute-diagnostic reads the archive."""
import argparse
import json
from pathlib import Path
import subprocess
from time import perf_counter

import torch

from experiments import motion_v714 as prev
from experiments import motion_v715 as study
from experiments.motion_v710_run import archive, deserialize, require, v7, REPO, PINS, BASE


def self_test():
    env = v7.engine.configure("cpu")
    audit = study.audit()
    model = v7.engine.fresh(1).eval().requires_grad_(False)
    probe = (torch.zeros(1, 12, 32, 32), torch.zeros(16, 12, 5, 5))
    base = study.base(limit=8)
    real = study.encode_real_full(model, base)
    clean_f, clean_states = prev.rollout_full(model, base["clean"])
    exp1, exp2, reproduction = study.evaluate_combos(model, probe, base, clean_f, clean_states, real)
    require(all(reproduction.values()), "V7.1.4 endpoint reproduction failed")
    require(set(exp1) == set(study.COMBO_NAMES) and set(exp2) == set(study.COMBO_NAMES),
            "combo inventory")
    require(all("metrics" in v and "propagation" in v for v in exp2.values()), "exp2 inventory")
    exp3 = study.evaluate_references(model, probe, base, clean_f, clean_states, real)
    require(set(exp3) == set(study.EXP3_GROUPS), "exp3 inventory")
    effects = study.factorial_effects(exp1)
    require(set(effects) == {str(h) for h in range(1, study.RULES["horizon"]+1)}, "effect inventory")
    return dict(environment=env, audit=audit, endpoint_reproduction=reproduction,
                intervention_match=True, exp3_groups=list(exp3), horizon=study.RULES["horizon"],
                archive_reads=0, optimizer_updates=0)


def run(root, pins, out):
    require(not out.exists() and not out.is_symlink() and out.parent.is_dir()
            and all(not out.resolve().is_relative_to(p.resolve()) for p in (root, pins, REPO)),
            "use a new directory outside archives and repository")
    require(not subprocess.check_output(["git", "status", "--porcelain"], cwd=REPO), "dirty checkout")
    test = self_test()
    blobs = archive(root, pins)
    models = {seed: deserialize(blob) for seed, blob in blobs.items()}
    protocol = dict(version="genesis-motion-v7.1.5", commit=v7.protocol()["commit"], base=BASE,
                    pins=PINS, checks=test, rules=study.RULES,
                    comparisons=dict(combos=list(study.COMBO_NAMES),
                                     endpoints=study.ENDPOINTS,
                                     exp3=list(study.EXP3_GROUPS)))
    out.mkdir(mode=0o700)
    lock = out/"protocol.json"
    v7.v2.write_lock(lock, protocol)
    pin = v7.v1.digest(lock)
    base_case = study.base()
    rows = []
    started = perf_counter()
    for seed in sorted(models):
        seed_started = perf_counter()
        model, probe = models[seed]
        real = study.encode_real_full(model, base_case)
        clean_f, clean_states = prev.rollout_full(model, base_case["clean"])
        exp1, exp2, reproduction = study.evaluate_combos(
            model, probe, base_case, clean_f, clean_states, real)
        require(all(reproduction.values()), "V7.1.4 endpoint reproduction failed")
        exp3 = study.evaluate_references(model, probe, base_case, clean_f, clean_states, real)
        effects = study.factorial_effects(exp1)
        rows.append(dict(seed=seed, exp1=exp1, exp2=exp2, exp3=exp3,
                         factorial_effects=effects, reproduction=reproduction,
                         wall_s=perf_counter()-seed_started))
        print("completed Clear", seed, flush=True)
        del real, clean_f, clean_states
    require(v7.v1.digest(lock) == pin, "protocol changed")
    summary = dict(**protocol, protocol_pin=pin, verified_pairs=len(blobs), optimizer_updates=0,
                   fixture=dict(audit=study.audit(), n=base_case["n"]),
                   interpretation_caveat=study.RULES["caveat"],
                   runs=rows, wall_s=perf_counter()-started)
    v7.v2.write_lock(out/"summary.json", summary)
    for path in (lock, out/"summary.json"):
        digest = v7.v1.digest(path)
        with path.with_suffix(".sha256").open("x") as handle:
            handle.write(digest+"\n")
        path.with_suffix(".sha256").chmod(0o400)
        require(v7.v1.digest(path) == digest, "digest mismatch")
    print(json.dumps(dict(seeds=len(rows), horizon=study.RULES["horizon"])))


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    stages = parser.add_subparsers(dest="stage")
    stages.add_parser("self-test")
    diag = stages.add_parser("run", allow_abbrev=False)
    for name in ("root", "pins", "out"):
        diag.add_argument("--"+name, type=Path, required=True)
    diag.add_argument("--execute-diagnostic", required=True, action="store_true")
    args = parser.parse_args(argv)
    if args.stage == "run":
        run(args.root, args.pins, args.out)
    else:
        print(json.dumps(self_test(), indent=2))


if __name__ == "__main__":
    main()
