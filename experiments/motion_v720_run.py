# SPDX-FileCopyrightText: 2026 ljm-233
# SPDX-License-Identifier: AGPL-3.0-only
"""V7.2.0. Default is a public, archive-free CPU self-test."""
import argparse
import json
from pathlib import Path
import subprocess
import sys
from time import perf_counter

import torch

from experiments import motion_v720 as study
from experiments.motion_v710_run import BASE, PINS, REPO, archive, deserialize, require, v7
from experiments.motion_v7164_fast import configure_fast


@torch.inference_mode()
def self_test(device="cpu"):
    env = configure_fast(device, cpu_threads=6, batch_size=study.RULES["batch"])
    model = v7.engine.fresh(1).to(device).eval().requires_grad_(False)
    case = study.fixture.base(limit=8)
    probe = (torch.zeros(1, 12, 32, 32, device=device), torch.zeros(16, 12, 5, 5, device=device))
    for x in study.inputs(case).values():
        # Check the device correction against the original CPU lower median.
        expected = x.clone()
        offset = x[:, -1].flatten(1).median(1).values[:, None, None, None]
        expected[:, -1] = (x[:, -1] - offset).clamp(0, 1)
        x = x.to(device)
        require(torch.equal(study.correct_last(x).cpu(), expected), "lower median changed")
        z, h = study.rollout(model, x, False)
        original, states = study.fixture.rollout_horizon(model, x)
        require(torch.equal(z, torch.stack(original, 1)) and torch.equal(h, torch.stack(states, 1)),
                "V7.1.4 same-device reference changed")
        bounded, memory = study.rollout(model, x, True)
        require(torch.equal(z[:, 0], bounded[:, 0]) and torch.equal(h[:, 0], memory[:, 0]),
                "feedback touched first prediction")
        require(torch.equal(bounded, study.rollout(model, x, True)[0]), "nonrepeatable feedback")
    result = study.evaluate(model, probe, case)
    require(all(step["valid"] == 0 and step["double"] == 0 for scene in result.values()
                for arm in scene["scores"].values() for step in arm.values()), "zero probe rejection")
    return dict(environment=env, reference_match=True, lower_median_match=True,
                unchanged_first=True, repeatable=True,
                zero_probe_rejected=True, archive_reads=0, optimizer_updates=0)


def save(path, data):
    v7.v1.save(path, data)
    digest = v7.v1.digest(path)
    pin = path.with_suffix(".sha256")
    with pin.open("x") as out:
        out.write(digest+"  "+path.name+"\n")
    pin.chmod(0o400)
    require(digest == v7.v1.digest(path), "output digest changed")
    return digest


def run(args):
    start = perf_counter()
    out = args.out
    require(not out.exists() and not out.is_symlink() and out.parent.is_dir()
            and all(not out.resolve().is_relative_to(p.resolve()) for p in (args.root, args.pins, REPO)),
            "use a fresh directory outside the archive and repo")
    require(not subprocess.check_output(["git", "status", "--porcelain"], cwd=REPO), "dirty checkout")
    commit = v7.protocol()["commit"]
    require(commit == args.commit, "unexpected commit")
    checks = self_test(args.device)
    audit = study.fixture.audit()
    require(audit["pairs"] == study.RULES["pairs"] and study.fixture.RULES["noise_seed"] == 715
            and study.fixture.RULES["query_noise"] == .06, "fixture changed")
    blobs = archive(args.root, args.pins)
    require(sorted(blobs) == study.RULES["seeds"], "missing Clear pair")
    out.mkdir(mode=0o700)
    protocol = dict(version="genesis-motion-v7.2.0", commit=commit, archive_base=BASE,
                    pins=PINS, audit=audit, rules=study.RULES, checks=checks, arms=study.ARMS)
    lock = out/"protocol.json"
    pin = save(lock, protocol)
    case = study.fixture.base()
    require(case["n"] == 600, "expected 600 trajectories")
    rows = []
    if args.device == "cuda":
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
    for seed in sorted(blobs):
        before = perf_counter()
        model, probe = deserialize(blobs[seed])
        result = study.evaluate(model.to(args.device), tuple(p.to(args.device) for p in probe), case)
        rows.append(dict(seed=seed, conditions=result, checks=study.assess(result),
                         wall_s=perf_counter()-before))
        print("finished Clear", seed, file=sys.stderr, flush=True)
        del model, probe
    require(v7.v1.digest(lock) == pin, "protocol changed")
    screen = study.screen(rows)
    memory = None
    if args.device == "cuda":
        memory = dict(allocated=torch.cuda.max_memory_allocated(), reserved=torch.cuda.max_memory_reserved())
    summary = dict(protocol_pin=pin, commit=commit, optimizer_updates=0, clear_pairs_verified=len(blobs),
                   exploratory_screen=screen, runs=rows, cuda_peak_bytes=memory,
                   wall_before_summary_s=perf_counter()-start)
    digest = save(out/"summary.json", summary)
    return dict(protocol_sha256=pin, summary_sha256=digest, exploratory_screen=screen)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    stages = parser.add_subparsers(dest="stage")
    check = stages.add_parser("self-test", allow_abbrev=False)
    check.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    diag = stages.add_parser("run", allow_abbrev=False)
    for key in ("root", "pins", "out"):
        diag.add_argument("--"+key, type=Path, required=True)
    diag.add_argument("--commit", required=True)
    diag.add_argument("--device", required=True, choices=("cpu", "cuda"))
    diag.add_argument("--execute-diagnostic", required=True, action="store_true")
    args = parser.parse_args(argv)
    result = run(args) if args.stage == "run" else self_test(getattr(args, "device", "cpu"))
    print(json.dumps(result, allow_nan=False))


if __name__ == "__main__":
    main()
