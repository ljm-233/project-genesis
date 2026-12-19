# SPDX-FileCopyrightText: 2026 ljm-233
# SPDX-License-Identifier: AGPL-3.0-only
"""One handoff. Default is public self-test. Only run --execute-diagnostic reads the archive."""
import argparse
import json
from pathlib import Path
import subprocess
from time import perf_counter

import torch

from experiments import motion_v710 as study
from experiments.motion_v710 import require, v7
from experiments.motion_v41 import deserialize
from experiments.motion_v51 import checked

REPO = Path(__file__).resolve().parents[1]
BASE = "f083d50ff088eae3a121b52e647b42825a91890c"
PINS = dict(plan="5c2aa908fa009012d39ccd25daa3c58de087a63c00d6f48130efb8aeb3bceecb",
            frozen="a280c12162ef82bd5a1a1b4ab87cb6da32dcc9d3f440eda77ae45062556d9207",
            handoff="eda48cf13961b4d37a41af587655a0eaa34d32c7355ec3c30cdf30819898cf8c",
            manifest="803277c376f6d48b20028ab2ec5ae7a19d69b279114d915da7e5d624edc32d0b")


def archive(root, pins):
    for d in (root, pins):
        require(d.is_dir() and not d.is_symlink(), "invalid archive or pin directory")
    for key, digest in PINS.items():
        p = pins/(key+".sha256")
        require(p.is_file() and not p.is_symlink() and not p.stat().st_mode & 0o222
                and p.read_text().strip() == digest, "wrong independent pin "+key)
    # Bind the plan by digest only. Never load a split or per-item predictions.
    f = json.loads(checked(root/"frozen.json", PINS["frozen"]))
    m = json.loads(checked(root/"score/manifest.json", PINS["manifest"]))
    h = json.loads(checked(root/"score/handoff.json", PINS["handoff"]))
    require(h["commit"] == BASE and f["plan_pin"] == m["plan_pin"] == PINS["plan"]
            and m["frozen_pin"] == PINS["frozen"] and m["files"]["handoff.json"] == PINS["handoff"],
            "broken V7 bindings")
    require([(r["seed"], r["arm"]) for r in f["runs"]] == v7.train.runs(), "checkpoint inventory")
    blobs = {}
    for row in f["runs"]:
        if row["arm"] == "clear":
            seed = row["seed"]
            name = v7.v2.filename(seed, "clear")
            blobs[seed] = {key: checked(root/folder/name, row[key])
                           for folder, key in (("train", "weights"), ("probes", "probe"))}
    return blobs


def self_test():
    env = v7.engine.configure("cpu")
    model = v7.engine.fresh(1).eval().requires_grad_(False)
    pts, d = study.public([study.SMOKE])
    x = study.raster(pts[:8])
    c = pts[:8, 4]
    one = study.raster(c+d["left"][:8])
    two = study.raster(c+2*d["left"][:8])
    states = study.fork(model, x, one)
    after, _ = study.resolve(model, states, two)
    full = torch.cat((x, one[:, None], two[:, None]), 1)
    for k, start in (("observe", 0), ("restart", 4)):
        torch.testing.assert_close(states[k].forecast, model(full[:, start:-1], 1)[:, 0], atol=0, rtol=0)
        torch.testing.assert_close(after[k], model(full[:, start:], 1)[:, 0], atol=0, rtol=0)
    torch.testing.assert_close(states["skip"].forecast, model(x, 2)[:, 1], atol=0, rtol=0)
    return dict(environment=env, audit=study.audit(), native_match=True, archive_reads=0, optimizer_updates=0)


def run(root, pins, out):
    require(not out.exists() and not out.is_symlink() and out.parent.is_dir()
            and all(not out.resolve().is_relative_to(p.resolve()) for p in (root, pins, REPO)),
            "use a new directory outside archives and repository")
    require(not subprocess.check_output(["git", "status", "--porcelain"], cwd=REPO), "dirty checkout")
    test = self_test()
    blobs = archive(root, pins)
    protocol = dict(version="genesis-motion-v7.1.0", commit=v7.protocol()["commit"], base=BASE,
                    pins=PINS, checks=test, rules=study.RULES, noise=study.NOISE)
    out.mkdir(mode=0o700)
    lock = out/"protocol.json"
    v7.v2.write_lock(lock, protocol)
    pin = v7.v1.digest(lock)
    rows = []
    for seed, blob in blobs.items():
        start = perf_counter()
        cases = study.evaluate(*deserialize(blob))
        assessment = study.assess(cases)
        rows.append(dict(seed=seed, cases=cases, assessment=assessment, wall_s=perf_counter()-start))
        print("completed Clear", seed, flush=True)
    require(v7.v1.digest(lock) == pin, "protocol changed")
    summary = dict(**protocol, protocol_pin=pin, verified_pairs=len(blobs), optimizer_updates=0,
                   runs=rows, exploratory_screen=study.screen(rows))
    v7.v2.write_lock(out/"summary.json", summary)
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
