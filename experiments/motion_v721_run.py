# SPDX-FileCopyrightText: 2026 ljm-233
# SPDX-License-Identifier: AGPL-3.0-only
"""V7.2.1. Default is a public, archive-free CPU self-test."""
import argparse
import json
from pathlib import Path
import subprocess
import sys
from time import perf_counter

import torch

from experiments import motion_v2_data as v2_data
from experiments import motion_v2_score as v2_score
from experiments import motion_v720 as previous
from experiments import motion_v721 as study
from experiments.motion_v710_run import BASE, PINS, REPO, archive, deserialize, require, v7
from experiments.motion_v7164_fast import configure_fast


def _readout_equal(model, probe, energy, a, b):
    xa, fa = v7.prior.score.decode(a, probe, energy)
    xb, fb = v7.prior.score.decode(b, probe, energy)
    torch.testing.assert_close(xa, xb, atol=0, rtol=0, equal_nan=True)
    for key in fa:
        if key != "peak":
            require(torch.equal(fa[key], fb[key]), "readout rejection changed")


def _synthetic_summary_checks():
    # Small denominator/pair/rejection check without touching any archive.
    n = 6
    case = dict(
        slow=torch.tensor([True, False, True, False, True, False]),
        targets=[torch.zeros(n, 2, dtype=torch.float64) for _ in range(8)],
    )
    xy = torch.zeros(n, 8, 2, dtype=torch.float64)
    xy[1, 0, 0] = float("nan")
    valid = xy.isfinite().all(-1)
    hits = valid & (xy.norm(dim=-1) <= study.RULES["radius_m"])
    reject = {key: torch.zeros(n, 8, dtype=torch.bool) for key in study.REJECT_KEYS}
    reject["reject_nonpositive"][1, 0] = True
    arrays = dict(xy=xy, valid=valid, hits=hits, reject=reject)
    scores = study.summarize(case, arrays)
    row = scores["1"]
    require(row["n"] == 6 and row["pairs"] == 3, "pair denominator")
    require(row["valid"] == 5 and row["double"] == 2, "rejection denominator")
    require(row["mae_m"] is None and row["p95_m"] is None, "incomplete MAE/P95 must be null")
    require(row["reject_reasons"]["reject_nonpositive"] == 1, "rejection reason count")
    require(row["slow"]["n"] == 3 and row["fast"]["n"] == 3, "speed denominators")
    # Unpaired noise/order must fail before evaluation.
    bad = study.fixture.base(limit=4)
    bad["noisy_last"][1] = bad["noisy_last"][0] + 1.0
    try:
        study.prepare_inputs(bad)
    except ValueError:
        pass
    else:
        raise ValueError("mismatched pair was not rejected")
    # Tail batch and global pair preservation: two trajectories in a second batch.
    tail = study.fixture.base(limit=26)
    prep = study.prepare_inputs(tail)
    require(len(prep["stats"]) == 1+1+len(study.RULES["new_noise_seeds"])+1,
            "noise condition inventory")
    for name in ("clean", "noisy", "noise_72101", "constant_003"):
        sample = study.history(tail, name, prep, slice(24, 26))
        require(len(sample) == 2 and sample.shape[1:] == (6, 1, 64, 64), "tail batch")


def self_test(device="cpu"):
    env = configure_fast(device, cpu_threads=6, batch_size=study.RULES["batch"])
    model = v7.engine.fresh(42).eval().requires_grad_(False)
    probe = v2_score.calibrate(model, list(v2_data.family(32, 32)))
    model = model.to(device).eval().requires_grad_(False)
    probe = tuple(p.to(device) for p in probe)
    energy = v7.prior.score.template_energy(probe)
    case = study.fixture.base(limit=8)
    prep = study.prepare_inputs(case)
    for cond in ("clean", "noisy"):
        x = study.history(case, cond, prep).to(device)
        x_before = x.clone()
        z_a, h_a = study.rollout(model, x, "A")
        z_c, h_c = study.rollout(model, x, "C")
        z_old, h_old = previous.rollout(model, x, False)
        z_old_c, h_old_c = previous.rollout(model, x, True)
        require(torch.equal(z_a, z_old) and torch.equal(h_a, h_old),
                "A changed against V7.2.0 same-device rollout")
        require(torch.equal(z_c, z_old_c) and torch.equal(h_c, h_old_c),
                "C changed against V7.2.0 same-device rollout")
        zs = {arm: study.rollout(model, x, arm) for arm in study.MAIN_ARMS}
        for arm in ("U", "P", "C"):
            require(torch.equal(zs[arm][0][:, 0], z_a[:, 0])
                    and torch.equal(zs[arm][1][:, 0], h_a[:, 0]), "H1 changed")
        z_u, h_u = zs["U"]
        z_p, h_p = zs["P"]
        require(torch.equal(h_p[:, 1], h_a[:, 1])
                and torch.equal(z_p[:, 1, 4:], z_a[:, 1, 4:]), "H2 A=P invariant failed")
        require(torch.equal(h_c[:, 1], h_u[:, 1])
                and torch.equal(z_c[:, 1, 4:], z_u[:, 1, 4:]), "H2 U=C invariant failed")
        _readout_equal(model, probe, energy, z_a[:, 1], z_p[:, 1])
        _readout_equal(model, probe, energy, z_u[:, 1], z_c[:, 1])
        _readout_equal(model, probe, energy, z_a[:, 0], z_p[:, 0])
        _readout_equal(model, probe, energy, z_a[:, 1], z_p[:, 1])
        require(not torch.equal(z_p[:, 2, 4:], z_a[:, 2, 4:]),
                "P did not first reach learned channels at H3")
        z_q, h_q = study.fork_after_h3(model, z_a, h_a, -study.RULES["probe_alpha"])
        z_j, h_j = study.fork_after_h3(model, z_a, h_a, study.RULES["probe_alpha"])
        z_zero, h_zero = study.fork_after_h3(model, z_a, h_a, 0.0)
        require(torch.equal(z_zero, z_a) and torch.equal(h_zero, h_a),
                "zero probe strength changed A")
        for z, h in ((z_q, h_q), (z_j, h_j)):
            require(torch.equal(z[:, :3], z_a[:, :3])
                    and torch.equal(h[:, :3], h_a[:, :3]), "H3 prefix changed")
        require(torch.equal(x, x_before), "input tensor mutated")
        require(torch.equal(z_a, z_old), "autonomous prediction mutated")
        # Lower and upper clipping are distinct and do not touch learned channels.
        probe_z = torch.linspace(-2, 3, 2*16*2*2).view(2, 16, 2, 2)
        probe_z_before = probe_z.clone()
        low = study.transform(probe_z, "lower")
        up = study.transform(probe_z, "upper")
        require(torch.equal(probe_z, probe_z_before), "transform mutated input")
        require(torch.equal(low[:, 4:], probe_z[:, 4:])
                and torch.equal(up[:, 4:], probe_z[:, 4:]), "learned channels changed")
        require(torch.equal(low[:, :4], probe_z[:, :4].clamp_min(0))
                and torch.equal(up[:, :4], probe_z[:, :4].clamp_max(1)),
                "lower/upper transform mixed")
    result = study.evaluate(model, probe, case, prepared=prep)
    replaced = dict(case)
    replaced["future_frames"] = torch.zeros_like(case["future_frames"])
    result_replaced = study.evaluate(model, probe, replaced, prepared=prep)
    for key in ("scores", "main", "sign", "probes", "qj", "noise_recheck", "anchors"):
        require(result[key] == result_replaced[key],
                f"future replacement changed {key}")
    for cond in ("clean", "noisy"):
        for arm in study.MAIN_ARMS:
            require(result["aux"][cond][arm]["e"] == result_replaced["aux"][cond][arm]["e"]
                    and result["aux"][cond][arm]["hit_transitions"]
                    == result_replaced["aux"][cond][arm]["hit_transitions"],
                    "future replacement changed auxiliary prediction statistics")
    require(result["main"]["damage"]["sum_check"], "interaction formula")
    # Threshold and seed-count boundaries.
    require(study.main_assess_counts(100, 81, 95, 84)["votes"]["update"] is False,
            "14-pair boundary")
    require(study.main_assess_counts(100, 80, 95, 84)["votes"]["update"] is True,
            "15-pair boundary")
    require(study.main_assess_counts(100, 79, 95, 84)["votes"]["update"] is True,
            "16-pair boundary")
    require(study.main_assess_counts(100, 80, 95, 86)["votes"]["update"] is False,
            "a-c 14-pair boundary")
    require(study.main_assess_counts(100, 80, 95, 85)["votes"]["update"] is True,
            "a-c 15-pair boundary")
    require(study.main_assess_counts(100, 101, 95, 84)["votes"]["update"] is False,
            "negative a-u boundary")
    require(study.main_assess_counts(100, 100, 105, 84)["votes"]["base"] is False,
            "negative a-p boundary")
    require(study.main_assess_counts(100, 94, 80, 84)["votes"]["base"] is False,
            "base 14-pair boundary")
    require(study.main_assess_counts(100, 95, 80, 84)["votes"]["base"] is True,
            "base 15-pair boundary")
    require(study.main_assess_counts(100, 50, 50, 14)["strong_interaction"] is False,
            "14-pair interaction boundary")
    require(study.main_assess_counts(100, 50, 50, 15)["strong_interaction"] is True,
            "15-pair interaction boundary")
    require(study.main_assess_counts(100, 50, 50, 16)["strong_interaction"] is True,
            "16-pair interaction boundary")
    rows = [dict(seed=i, main=dict(direction="update" if i <= 3 else "unresolved",
                                   strong_interaction=False)) for i in range(1, 6)]
    require(study.main_screen(rows)["follow_up"]["update"] is False, "3/5 boundary")
    rows[3]["main"]["direction"] = "update"
    require(study.main_screen(rows)["follow_up"]["update"] is True, "4/5 boundary")
    strong_rows = [dict(seed=i, main=dict(direction="unresolved",
                                          strong_interaction=i <= 3)) for i in range(1, 6)]
    require(study.main_screen(strong_rows)["strong_interaction"]["joint_follow_up"] is False,
            "3/5 interaction boundary")
    strong_rows[3]["main"]["strong_interaction"] = True
    require(study.main_screen(strong_rows)["strong_interaction"]["joint_follow_up"] is True,
            "4/5 interaction boundary")
    probe_rows = [dict(seed=i, qj=dict(forward=i <= 3, reverse=False)) for i in range(1, 6)]
    require(study.qj_screen(probe_rows)["forward"]["follow_up"] is False, "3/5 probe boundary")
    probe_rows[3]["qj"]["forward"] = True
    require(study.qj_screen(probe_rows)["forward"]["follow_up"] is True, "4/5 probe boundary")
    require(study.qj_assess_counts(115, 100, 86)["forward"] is False, "J 14-pair boundary")
    require(study.qj_assess_counts(115, 100, 85)["forward"] is True, "J 15-pair boundary")
    require(study.qj_assess_counts(86, 100, 115)["reverse"] is False, "Q 14-pair reverse boundary")
    require(study.qj_assess_counts(85, 100, 115)["reverse"] is True, "Q 15-pair reverse boundary")
    reverse_rows = [dict(seed=i, qj=dict(forward=False, reverse=i <= 3)) for i in range(1, 6)]
    require(study.qj_screen(reverse_rows)["reverse"]["follow_up"] is False,
            "3/5 reverse probe boundary")
    reverse_rows[3]["qj"]["reverse"] = True
    require(study.qj_screen(reverse_rows)["reverse"]["follow_up"] is True,
            "4/5 reverse probe boundary")
    _synthetic_summary_checks()
    return dict(environment=env, reference_match=True, h1_match=True, h2_identity=True,
                p_first_h3=True, fork_prefix=True, non_mutating=True,
                future_independent=True, sign_separation=True,
                interaction_and_thresholds=True, mismatch_tail_rejections=True,
                archive_reads=0, optimizer_updates=0)


def save(path, data):
    v7.v1.save(path, data)
    digest = v7.v1.digest(path)
    pin = path.with_suffix(".sha256")
    with pin.open("x") as out:
        out.write(digest+"  "+path.name+"\n")
    pin.chmod(0o400)
    require(digest == v7.v1.digest(path), "output digest changed")
    return digest


def check_anchors(rows):
    require([r["seed"] for r in rows] == study.RULES["seeds"], "missing or repeated seed")
    for cond, steps in study.ANCHORS.items():
        for step, arms in steps.items():
            for arm, expected in arms.items():
                actual = [r["scores"][cond][arm][step]["double"] for r in rows]
                require(actual == expected,
                        f"historical anchor mismatch {cond} H{step} {arm}: {actual}")


def run(args):
    start = perf_counter()
    out = args.out
    require(args.device == "cuda", "formal run requires CUDA; no CPU fallback")
    require(bool(getattr(args, "execute_diagnostic", False)),
            "--execute-diagnostic is required for formal run")
    require(not out.exists() and not out.is_symlink() and out.parent.is_dir()
            and all(not out.resolve().is_relative_to(p.resolve())
                    for p in (args.root, args.pins, REPO)),
            "use a fresh directory outside the archive and repo")
    require(not subprocess.check_output(["git", "status", "--porcelain"], cwd=REPO),
            "dirty checkout")
    commit = v7.protocol()["commit"]
    require(commit == args.commit, "unexpected commit")
    branch = subprocess.check_output(["git", "rev-parse", "--abbrev-ref", "HEAD"],
                                     cwd=REPO, text=True).strip()
    t0 = perf_counter()
    checks = self_test(args.device)
    self_test_s = perf_counter()-t0
    t0 = perf_counter()
    audit = study.fixture.audit()
    require(audit["pairs"] == study.RULES["pairs"]
            and study.fixture.RULES["noise_seed"] == study.RULES["noise_seed"]
            and study.fixture.RULES["query_noise"] == study.RULES["last_positive"],
            "fixture changed")
    case = study.fixture.base()
    require(case["n"] == 600, "expected 600 trajectories")
    prepared = study.prepare_inputs(case)
    audit_s = perf_counter()-t0
    t0 = perf_counter()
    blobs = archive(args.root, args.pins)
    require(sorted(blobs) == study.RULES["seeds"], "missing Clear pair")
    archive_s = perf_counter()-t0
    out.mkdir(mode=0o700)
    code_sha = {
        "motion_v721": v7.v1.digest(Path(study.__file__)),
        "motion_v721_run": v7.v1.digest(Path(__file__)),
    }
    protocol = dict(
        version=study.VERSION, commit=commit, branch=branch, archive_base=BASE,
        pins=PINS, audit=audit, rules=study.RULES, checks=checks, anchors=study.ANCHORS,
        arms=study.ARM_FLAGS, noise_stats=prepared["stats"], code_sha=code_sha,
        budget=dict(paths_per_seed=study.RULES["budget_paths"],
                    seeds=len(study.RULES["seeds"]), trajectories=case["n"],
                    max_eight_step_windows=study.RULES["budget_windows"],
                    formula="2*(4+2)+2+4=18 paths/seed",
                    conditions=["clean", "noisy", *study.REPLICATION_CONDITIONS],
                    main_arms=list(study.MAIN_ARMS), sign_arms=list(study.SIGN_ARMS),
                    probe_arms=list(study.PROBE_ARMS)),
    )
    lock = out/"protocol.json"
    pin = save(lock, protocol)
    rows = []
    seed_wall_s = {}
    if args.device == "cuda":
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
    for seed in sorted(blobs):
        before = perf_counter()
        model, probe = deserialize(blobs[seed])
        result = study.evaluate(model.to(args.device),
                                tuple(p.to(args.device) for p in probe),
                                case, prepared=prepared)
        wall = perf_counter()-before
        seed_wall_s[str(seed)] = wall
        rows.append(dict(seed=seed, wall_s=wall, **result))
        print("finished Clear", seed, file=sys.stderr, flush=True)
        del model, probe
    check_anchors(rows)
    require(v7.v1.digest(lock) == pin, "protocol changed")
    main_screen = study.main_screen(rows)
    qj_screen = study.qj_screen(rows)
    memory = None
    if args.device == "cuda":
        memory = dict(allocated=torch.cuda.max_memory_allocated(),
                      reserved=torch.cuda.max_memory_reserved())
    stage_wall_s = dict(self_test_s=self_test_s, audit_s=audit_s,
                        archive_s=archive_s, seed_wall_s=seed_wall_s,
                        total_s=perf_counter()-start)
    summary = dict(
        protocol_pin=pin, commit=commit, branch=branch, optimizer_updates=0,
        clear_pairs_verified=len(blobs), noise_stats=prepared["stats"],
        main_screen=main_screen, qj_screen=qj_screen, runs=rows,
        cuda_peak_bytes=memory, stage_wall_s=stage_wall_s, exit_code=0,
    )
    digest = save(out/"summary.json", summary)
    return dict(protocol_sha256=pin, summary_sha256=digest,
                main_screen=main_screen, qj_screen=qj_screen,
                stage_wall_s=stage_wall_s, cuda_peak_bytes=memory, exit_code=0)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    stages = parser.add_subparsers(dest="stage")
    check = stages.add_parser("self-test", allow_abbrev=False)
    check.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    diag = stages.add_parser("run", allow_abbrev=False)
    for key in ("root", "pins", "out"):
        diag.add_argument("--"+key, type=Path, required=True)
    diag.add_argument("--commit", required=True)
    diag.add_argument("--device", required=True, choices=("cuda",))
    diag.add_argument("--execute-diagnostic", required=True, action="store_true")
    args = parser.parse_args(argv)
    result = run(args) if args.stage == "run" else self_test(getattr(args, "device", "cpu"))
    print(json.dumps(result, allow_nan=False))


if __name__ == "__main__":
    main()
