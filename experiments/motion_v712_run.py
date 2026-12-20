# SPDX-FileCopyrightText: 2026 ljm-233
# SPDX-License-Identifier: AGPL-3.0-only
"""One handoff. Default is public self-test. Only run --execute-diagnostic reads the archive."""
import argparse
import json
from pathlib import Path
import subprocess
from time import perf_counter

import torch

from experiments import motion_v712 as study
from experiments.motion_v710_run import archive, deserialize, require, v7, REPO, PINS, BASE


def self_test():
    env = v7.engine.configure("cpu")
    audit = study.audit()
    model = v7.engine.fresh(1).eval().requires_grad_(False)
    f1 = study.fixture1(False, limit=8)
    for key in study.EXP1_GROUPS:
        first, second = study.rollout(model, f1["groups"][key])
        native = model(f1["groups"][key], 2)
        torch.testing.assert_close(first.forecast, native[:, 0], atol=0, rtol=0)
        torch.testing.assert_close(second.forecast, native[:, 1], atol=0, rtol=0)
    require(torch.equal(f1["groups"]["C"], f1["groups"]["E"]), "C/E input mismatch")
    f2 = study.fixture2(False, limit=8)
    require(int(f2["recall_ok"]["sequence"].sum()) == 8, "sequence self-test recall")
    fa = study.fixture_ambiguous(False, limit=8)
    require(all(int(v.sum()) == 4 for v in fa["recall_ok"].values()), "ambiguous ceiling")
    return dict(environment=env, audit=audit, native_match=True, c_e_input_match=True,
                exp2_sequence_recall=8, ambiguous_ceiling=.5, archive_reads=0, optimizer_updates=0)


def _case_result(model, probe, case, keys, reference):
    return dict(groups=study.evaluate_groups(model, probe, case, keys, reference_key=reference),
                storage=case["storage"], audit=case["audit"])


def run(root, pins, out):
    require(not out.exists() and not out.is_symlink() and out.parent.is_dir()
            and all(not out.resolve().is_relative_to(p.resolve()) for p in (root, pins, REPO)),
            "use a new directory outside archives and repository")
    require(not subprocess.check_output(["git", "status", "--porcelain"], cwd=REPO), "dirty checkout")
    test = self_test()
    blobs = archive(root, pins)
    protocol = dict(version="genesis-motion-v7.1.2", commit=v7.protocol()["commit"], base=BASE,
                    pins=PINS, checks=test, rules=study.RULES,
                    comparisons=dict(exp1=list(study.EXP1_GROUPS), exp2=list(study.EXP2_MODES)))
    out.mkdir(mode=0o700)
    lock = out/"protocol.json"
    v7.v2.write_lock(lock, protocol)
    pin = v7.v1.digest(lock)
    fixtures1 = {name: study.fixture1(noisy) for name, noisy in (("clean", False), ("noise", True))}
    fixtures2 = {name: study.fixture2(noisy) for name, noisy in (("clean", False), ("noise", True))}
    ambiguous = {name: study.fixture_ambiguous(noisy)
                 for name, noisy in (("clean", False), ("noise", True))}
    rows = []
    for seed, blob in blobs.items():
        start = perf_counter()
        model, probe = deserialize(blob)
        exp1, exp2, amb = {}, {}, {}
        for name in ("clean", "noise"):
            exp1[name] = _case_result(model, probe, fixtures1[name], study.EXP1_GROUPS, "E")
            exp2[name] = dict(groups=study.evaluate2_case(model, probe, fixtures2[name]),
                              storage=fixtures2[name]["storage"], audit=fixtures2[name]["audit"])
            amb[name] = _case_result(model, probe, ambiguous[name], study.EXP2_MODES, None)
            study.assert_ambiguous(amb[name])
        assessment1 = study.assess1(exp1)
        assessment2 = study.assess2(exp2)
        rows.append(dict(
            seed=seed, exp1=exp1, exp2=exp2, ambiguous=amb,
            assessment1=assessment1, assessment2=assessment2,
            exp1_supports=all(v["supports"] for v in assessment1.values()),
            exp2_supports=all(v["supports"] for v in assessment2.values()),
            wall_s=perf_counter()-start,
        ))
        print("completed Clear", seed, flush=True)
    require(v7.v1.digest(lock) == pin, "protocol changed")
    summary = dict(**protocol, protocol_pin=pin, verified_pairs=len(blobs), optimizer_updates=0,
                   fixtures=dict(
                       exp1={k: v["audit"] for k, v in fixtures1.items()},
                       exp2={k: v["audit"] for k, v in fixtures2.items()},
                       ambiguous={k: v["audit"] for k, v in ambiguous.items()}),
                   runs=rows,
                   exp1_screen=study.screen(rows, "exp1_supports"),
                   exp2_screen=study.screen(rows, "exp2_supports"))
    v7.v2.write_lock(out/"summary.json", summary)
    for path in (lock, out/"summary.json"):
        digest = v7.v1.digest(path)
        with path.with_suffix(".sha256").open("x") as handle:
            handle.write(digest+"\n")
        path.with_suffix(".sha256").chmod(0o400)
        require(v7.v1.digest(path) == digest, "digest mismatch")
    print(json.dumps(dict(exp1=summary["exp1_screen"], exp2=summary["exp2_screen"])))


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
