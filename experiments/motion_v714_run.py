# SPDX-FileCopyrightText: 2026 ljm-233
# SPDX-License-Identifier: AGPL-3.0-only
"""One handoff. Default is public self-test. Only run --execute-diagnostic reads the archive."""
import argparse
import json
from pathlib import Path
import subprocess
from time import perf_counter

import torch

from experiments import motion_v714 as study
from experiments import motion_v713 as prior
from experiments.motion_v710_run import archive, deserialize, require, v7, REPO, PINS, BASE


def self_test():
    env = v7.engine.configure("cpu")
    audit = study.audit()
    model = v7.engine.fresh(1).eval().requires_grad_(False)
    probe = (torch.zeros(1, 12, 32, 32), torch.zeros(16, 12, 5, 5))
    base = study.base(limit=8)
    clean_forecasts, clean_states = study.rollout_full(model, base["clean"])
    real = study.encode_learned(model, base)
    reproduction = study.check_reproduction(model, base, clean_forecasts)
    require(all(reproduction.values()), "V7.1.3 reproduction failed")
    clean = study.evaluate_forecasts(model, probe, base, clean_forecasts, clean_states,
                                     clean_states, real)
    noise = study.noisy_history(base["clean"], base["noise_unit"]*study.RULES["query_noise"], (6,))
    noisy = study.evaluate_history(model, probe, base, noise, clean_states, real)
    require(torch.equal(base["noisy_last"], noise[:, 5]), "noisy last frame mismatch")
    empty = study.evaluate_interventions(model, probe, base, clean_states, real)
    require(empty["z_clear_h_clear"] == clean, "clear intervention mismatch")
    require(empty["z_noisy_h_noisy"] == noisy, "noisy intervention mismatch")
    require(set(clean) == {str(h) for h in range(1, study.RULES["horizon"]+1)}, "horizon inventory")
    return dict(environment=env, audit=audit, reproduction=reproduction,
                intervention_match=True, archive_reads=0, optimizer_updates=0)


def run(root, pins, out):
    require(not out.exists() and not out.is_symlink() and out.parent.is_dir()
            and all(not out.resolve().is_relative_to(p.resolve()) for p in (root, pins, REPO)),
            "use a new directory outside archives and repository")
    require(not subprocess.check_output(["git", "status", "--porcelain"], cwd=REPO), "dirty checkout")
    test = self_test()
    blobs = archive(root, pins)
    models = {seed: deserialize(blob) for seed, blob in blobs.items()}
    protocol = dict(version="genesis-motion-v7.1.4", commit=v7.protocol()["commit"], base=BASE,
                    pins=PINS, checks=test, rules=study.RULES,
                    comparisons=dict(exp1=[n for n, _ in study.exp1_specs()],
                                     exp2=[n for n, _, _ in study.exp2_specs()],
                                     exp3=list(study.EXP3_GROUPS)))
    out.mkdir(mode=0o700)
    lock = out/"protocol.json"
    v7.v2.write_lock(lock, protocol)
    pin = v7.v1.digest(lock)
    base_case = study.base()
    rows = []
    noise_stats = dict(exp1={}, exp2={})
    started = perf_counter()
    first_seed = sorted(models)[0]
    for seed in sorted(models):
        seed_started = perf_counter()
        model, probe = models[seed]
        real = study.encode_learned(model, base_case)
        clean_forecasts, clean_states = study.rollout_full(model, base_case["clean"])
        reproduction = study.check_reproduction(model, base_case, clean_forecasts)
        require(all(reproduction.values()), "V7.1.3 reproduction failed")
        clean = study.evaluate_forecasts(model, probe, base_case, clean_forecasts, clean_states,
                                         clean_states, real)
        del clean_forecasts
        exp1 = {"clean": clean}
        if seed == first_seed:
            noise_stats["exp1"]["clean"] = study.perturbation_stats(base_case["clean"],
                                                                   base_case["clean"], ())
        noise_map = base_case["noise_unit"]*study.RULES["query_noise"]
        for name, positions in study.EXP1_POSITIONS:
            history = study.noisy_history(base_case["clean"], noise_map, positions)
            if seed == first_seed:
                noise_stats["exp1"][name] = study.perturbation_stats(base_case["clean"],
                                                                     history, positions)
            exp1[name] = study.evaluate_history(model, probe, base_case, history,
                                                clean_states, real)
            del history
        exp2 = {}
        for name, family, level in study.exp2_specs():
            if level == 0.:
                exp2[name] = clean
                if seed == first_seed:
                    noise_stats["exp2"][name] = study.perturbation_stats(
                        base_case["clean"], base_case["clean"], ())
            elif family == "positive" and abs(level-study.RULES["query_noise"]) < 1e-12:
                exp2[name] = exp1["frame6"]
                if seed == first_seed:
                    noise_stats["exp2"][name] = noise_stats["exp1"]["frame6"]
            else:
                noise = (base_case["noise_unit"] if family == "positive"
                         else (base_case["noise_unit"]-.5))*level
                history = study.noisy_history(base_case["clean"], noise, (6,))
                if seed == first_seed:
                    noise_stats["exp2"][name] = study.perturbation_stats(base_case["clean"],
                                                                         history, (6,))
                exp2[name] = study.evaluate_history(model, probe, base_case, history,
                                                    clean_states, real)
                del history
        exp3 = study.evaluate_interventions(model, probe, base_case, clean_states, real)
        require(exp3["z_clear_h_clear"] == clean, "clear intervention mismatch")
        require(exp3["z_noisy_h_noisy"] == exp1["frame6"], "noisy intervention mismatch")
        rows.append(dict(seed=seed, exp1=exp1, exp2=exp2, exp3=exp3,
                         reproduction=reproduction,
                         exp3_clear_match=True, exp3_noisy_match=True,
                         wall_s=perf_counter()-seed_started))
        print("completed Clear", seed, flush=True)
        del clean_states, real
    require(v7.v1.digest(lock) == pin, "protocol changed")
    summary = dict(**protocol, protocol_pin=pin, verified_pairs=len(blobs), optimizer_updates=0,
                   fixture=dict(audit=study.audit(), n=base_case["n"],
                                noise_seed=study.RULES["noise_seed"]),
                   noise_stats=noise_stats, runs=rows, wall_s=perf_counter()-started)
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
