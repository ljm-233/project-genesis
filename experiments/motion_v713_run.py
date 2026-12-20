# SPDX-FileCopyrightText: 2026 ljm-233
# SPDX-License-Identifier: AGPL-3.0-only
"""One handoff. Default is public self-test. Only run --execute-diagnostic reads the archive."""
import argparse
import json
from pathlib import Path
import subprocess
from time import perf_counter

import torch

from experiments import motion_v713 as study
from experiments.motion_v710_run import archive, deserialize, require, v7, REPO, PINS, BASE


def self_test():
    env = v7.engine.configure("cpu")
    audit = study.audit()
    model = v7.engine.fresh(1).eval().requires_grad_(False)
    f = study.fixture(2, False, limit=8)
    for key in ("S", "M2", "M4", "M6", "O", "W_wrong", "W_reverse"):
        first, second, state = study.rollout_sequence(model, f["groups"][key], 2)
        native = model(f["groups"][key], 4)
        require(torch.equal(first, native[:, 2]) and torch.equal(second, native[:, 3]),
                "native mismatch")
    m6 = study.rollout_sequence(model, f["groups"]["M6"], 2)
    s = study.rollout_sequence(model, f["groups"]["S"], 2)
    o = study.rollout_sequence(model, f["groups"]["O"], 2)
    require(all(torch.equal(a, b) for a, b in zip(m6, s, strict=True)), "M6/S state mismatch")
    require(all(torch.equal(a, b) for a, b in zip(m6, o, strict=True)), "M6/O state mismatch")
    fn = study.fixture(2, True, limit=8)
    m6n = study.rollout_sequence(model, fn["groups"]["M6"], 2)
    sn = study.rollout_sequence(model, fn["groups"]["S"], 2)
    require(all(torch.equal(a, b) for a, b in zip(m6n, sn, strict=True)), "noisy M6/S mismatch")
    probe = (torch.zeros(1, 12, 32, 32), torch.zeros(16, 12, 5, 5))
    row = study.evaluate_case(model, probe, f)
    require(set(row["groups"]) == set(study.GROUPS), "group inventory")
    return dict(environment=env, audit=audit, native_match=True, m6_s_o_state_match=True,
                noisy_m6_s_match=True, archive_reads=0, optimizer_updates=0)


def run(root, pins, out):
    require(not out.exists() and not out.is_symlink() and out.parent.is_dir()
            and all(not out.resolve().is_relative_to(p.resolve()) for p in (root, pins, REPO)),
            "use a new directory outside archives and repository")
    require(not subprocess.check_output(["git", "status", "--porcelain"], cwd=REPO), "dirty checkout")
    test = self_test()
    blobs = archive(root, pins)
    models = {seed: deserialize(blob) for seed, blob in blobs.items()}
    protocol = dict(version="genesis-motion-v7.1.3", commit=v7.protocol()["commit"], base=BASE,
                    pins=PINS, checks=test, rules=study.RULES,
                    comparisons=dict(groups=list(study.GROUPS), recall=list(study.RECALL_GROUPS)))
    out.mkdir(mode=0o700)
    lock = out/"protocol.json"
    v7.v2.write_lock(lock, protocol)
    pin = v7.v1.digest(lock)
    rows_by_seed = {seed: dict(seed=seed, gaps={}) for seed in sorted(blobs)}
    fixtures_meta = {str(gap): {} for gap in study.RULES["gaps"]}
    started = perf_counter()
    for gap in study.RULES["gaps"]:
        for cond, noisy in (("clean", False), ("noise", True)):
            case = study.fixture(gap, noisy)
            fixtures_meta[str(gap)][cond] = dict(storage=case["storage"], audit=case["audit"])
            for seed in sorted(blobs):
                model, probe = models[seed]
                result = study.evaluate_case(model, probe, case)
                rows_by_seed[seed]["gaps"].setdefault(str(gap), {})[cond] = result
            print(f"completed K={gap} {cond}", flush=True)
            del case
    rows = []
    primary = str(study.RULES["primary_gap"])
    for seed in sorted(rows_by_seed):
        row = rows_by_seed[seed]
        assessment = study.assess(row["gaps"][primary])
        row["assessment"] = assessment
        row["supports"] = all(v["supports"] for v in assessment.values())
        rows.append(row)
    screen = study.screen(rows)
    require(v7.v1.digest(lock) == pin, "protocol changed")
    summary = dict(**protocol, protocol_pin=pin, verified_pairs=len(blobs), optimizer_updates=0,
                   fixtures=fixtures_meta, runs=rows, exploratory_screen=screen,
                   wall_s=perf_counter()-started)
    v7.v2.write_lock(out/"summary.json", summary)
    for path in (lock, out/"summary.json"):
        digest = v7.v1.digest(path)
        with path.with_suffix(".sha256").open("x") as handle:
            handle.write(digest+"\n")
        path.with_suffix(".sha256").chmod(0o400)
        require(v7.v1.digest(path) == digest, "digest mismatch")
    print(json.dumps(screen))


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
