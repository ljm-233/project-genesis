# SPDX-FileCopyrightText: 2026 ljm-233
# SPDX-License-Identifier: AGPL-3.0-only
"""V6.2.1 frozen public diagnostic. Only an explicit diagnose invocation reads artifacts."""
import argparse
import json
from pathlib import Path

import torch

from experiments import motion_v62 as old
from experiments import motion_v621_cross as study
from experiments.motion_v2_data import require
from experiments.motion_v62_state import v61

BASE = "cebeb5a9f10c4b87cb532b5e4a325138a19bf2e5"
REFERENCE = "3531b49830f6fb8be6930307845a49590281350ffb8d3d5938da37ee764279b4"


def protocol():
    old.checked(Path(old.__file__), "920f4baf8ed7b8734d078441dc2da18bdc68582aa977887f0e3e63a2129ff7a8")
    old.checked(Path(old.state.__file__), "edb896f3a96bcd1fe4f9f9bf85e14498e67a3d2639ed2c8fa48df8cad6a33896")
    return old.protocol()


def fixture():
    # Discard the visible control before constructing any branch.
    masked, _, last, target = old.state.fixture()
    return masked, last, target


def reference(path):
    data = json.loads(old.checked(path, REFERENCE))
    require(data["schema"] == "genesis-motion-v6.2" and data["commit"] == BASE
            and data["base"] == old.BASE and data["rules"] == old.state.RULES
            and data["verified_pairs"] == 15 and data["optimizer_updates"] == 0
            and data["public_windows"] == 200, "wrong V6.2 reference")
    require([(r["seed"], r["arm"]) for r in data["runs"]] == v61.train.runs(), "reference order")
    return data["runs"]


def verify(row, ref):
    require((row["seed"], row["arm"]) == (ref["seed"], ref["arm"]), "replay key")
    checks = [(row["overall"], ref["overall"])]
    checks.extend((row["by_speed"][s], ref["by_speed"][s]) for s in ("0.5", "1.0"))
    for new, previous in checks:
        require(new["pairs"] == previous["pairs"] and new["windows"] == previous["windows"]
                and new["A"] == previous["keep"], f"V6.2 replay mismatch {row['seed']} {row['arm']}")


def self_test():
    protocol()
    sample = fixture()
    model = v61.engine.fresh(1).eval().requires_grad_(False)
    probe = v61.v2.score.calibrate(model, list(v61.base.family(16, 16)))
    for arm in v61.data.LENGTH:
        r = study.diagnose(model, probe, sample, arm)
        require(r["overall"]["pairs"] == 100 and
                all(g["pairs"] == 50 for g in r["by_speed"].values()), "wrong public sample")
    return dict(public_windows=200, pairs=100, visible_prefixes=[1, 3, 5],
                masked_forward_match=True, native_free_match=["F4", "F6"], f2_symmetry=True,
                archive_reads=0, optimizer_updates=0)


def run(root, prior_summary, out, **pins):
    require(not out.exists() and not out.is_symlink() and out.parent.is_dir()
            and all(not out.resolve().is_relative_to(p.resolve())
                    for p in (root, old.REPO, prior_summary.parent)), "use a new external output")
    cfg, commit = protocol()
    refs = reference(prior_summary)
    blobs = old.read_artifacts(root, cfg, **pins)
    sample = fixture()
    rows = []
    for ((seed, arm), blob), ref in zip(blobs.items(), refs, strict=True):
        model, probe = old.deserialize(blob)
        row = dict(seed=seed, arm=arm, **study.diagnose(model, probe, sample, arm))
        verify(row, ref)
        rows.append(row)
    screen = study.screen(rows)
    report = dict(schema="genesis-motion-v6.2.1", commit=commit, base=BASE, reference_sha256=REFERENCE,
                  checkpoint_base=old.BASE, torch=str(torch.__version__), threads=torch.get_num_threads(),
                  verified_pairs=len(rows), matched_replay_groups=3*len(rows), optimizer_updates=0,
                  public_windows=len(sample[0]), readout=cfg["readout"], rules=study.RULES,
                  runs=rows, exploratory_screen=screen)
    v61.v1.save(out, report)
    print("summary.json SHA256", v61.v1.digest(out))
    print(json.dumps(screen, indent=2))


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    stages = parser.add_subparsers(dest="stage")
    stages.add_parser("self-test")
    diag = stages.add_parser("diagnose", allow_abbrev=False)
    for key in ("root", "prior-summary", "out"):
        diag.add_argument("--"+key, type=Path, required=True)
    for key in ("plan", "frozen", "manifest", "handoff"):
        diag.add_argument("--"+key+"-pin", required=True)
    diag.add_argument("--execute-diagnostic", required=True, action="store_true")
    args = vars(parser.parse_args(argv))
    v61.engine.configure("cpu")
    if args.pop("stage") == "diagnose":
        args.pop("execute_diagnostic")
        run(**args)
    else:
        print(json.dumps(self_test(), indent=2))


if __name__ == "__main__":
    main()
