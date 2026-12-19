# SPDX-FileCopyrightText: 2026 ljm-233
# SPDX-License-Identifier: AGPL-3.0-only
"""One handoff. Default is public self-test. Only run --execute-diagnostic reads the archive."""
import argparse
import json
from pathlib import Path
import subprocess
from time import perf_counter

import torch

from experiments import motion_v711 as study
from experiments.motion_v710_run import archive, deserialize, require, v7, REPO, PINS, BASE


def self_test():
    env = v7.engine.configure("cpu")
    audit = study.audit()
    model = v7.engine.fresh(1).eval().requires_grad_(False)
    f = study.fixture(False)
    x, q = f["history"][:8], f["query"][:8]
    replay = {k: v[:8] for k, v in f["replay"].items()}
    out = study.forward(model, x, q, replay)
    for name, seq in (("state", torch.cat((x, q[:, None]), 1)),
                      ("content", torch.stack((replay["content"], q), 1))):
        torch.testing.assert_close(out[name], model(seq, 2)[:, 1], atol=0, rtol=0)
    return dict(environment=env, audit=audit, native_match=True, archive_reads=0, optimizer_updates=0)


def run(root, pins, out):
    require(not out.exists() and not out.is_symlink() and out.parent.is_dir()
            and all(not out.resolve().is_relative_to(p.resolve()) for p in (root, pins, REPO)),
            "use a new directory outside archives and repository")
    require(not subprocess.check_output(["git", "status", "--porcelain"], cwd=REPO), "dirty checkout")
    test = self_test()
    blobs = archive(root, pins)
    protocol = dict(version="genesis-motion-v7.1.1", commit=v7.protocol()["commit"], base=BASE,
                    pins=PINS, checks=test, rules=study.RULES, comparisons=study.COMPARISONS)
    out.mkdir(mode=0o700)
    lock = out/"protocol.json"
    v7.v2.write_lock(lock, protocol)
    pin = v7.v1.digest(lock)
    fixtures = {"clean": study.fixture(False), "noise": study.fixture(True)}
    rows = []
    for seed, blob in blobs.items():
        start = perf_counter()
        cases = study.evaluate(*deserialize(blob), fixtures)
        assessment = study.assess(cases)
        rows.append(dict(seed=seed, cases=cases, assessment=assessment, wall_s=perf_counter()-start))
        print("completed Clear", seed, flush=True)
    require(v7.v1.digest(lock) == pin, "protocol changed")
    summary = dict(**protocol, protocol_pin=pin, verified_pairs=len(blobs), optimizer_updates=0,
                   fixtures={k: v["audit"] for k, v in fixtures.items()}, runs=rows,
                   exploratory_screen=study.screen(rows))
    v7.v2.write_lock(out/"summary.json", summary)
    for path in (lock, out/"summary.json"):
        digest = v7.v1.digest(path)
        with path.with_suffix(".sha256").open("x") as handle:
            handle.write(digest+"\n")
        path.with_suffix(".sha256").chmod(0o400)
        require(v7.v1.digest(path) == digest, "digest mismatch")
    print(json.dumps(summary["exploratory_screen"]))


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
