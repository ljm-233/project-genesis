# SPDX-FileCopyrightText: 2026 ljm-233
# SPDX-License-Identifier: AGPL-3.0-only
"""V7.3.2 staged runner: self-test -> preflight -> lock -> diagnose -> verify."""
import argparse
from copy import deepcopy
from hashlib import sha256
import json
from pathlib import Path
import subprocess
from time import perf_counter

import torch

from experiments import motion_v7164_fast as fast
from experiments import motion_v723_data as d723
from experiments import motion_v723_score as old_score
from experiments import motion_v723_train as train723
from experiments import motion_v724 as v724
from experiments import motion_v730 as v730
from experiments import motion_v731 as v731
from experiments import motion_v731_run as v731_run
from experiments import motion_v732 as core
from experiments import two_frame_motion as v1
from experiments.motion_v2_data import require

REPO = Path(__file__).resolve().parents[1]
VERSION = core.VERSION
BASE = core.BASE
TARGET_BRANCH = core.TARGET_BRANCH
A_NAMES = tuple(f"{seed}-A.pt" for seed in core.SEEDS)

# Reuse V7.3.1 archive/lock verification without modifying PR #61.
verify_v730_output = v731_run.verify_v730_output
verify_v723_a_files = v731_run.verify_v723_a_files


def _git(*args):
    return subprocess.check_output(["git", *args], cwd=REPO, text=True)


def _json_bytes(obj):
    return (json.dumps(obj, indent=2, allow_nan=False) + "\n").encode()


def protocol():
    head = _git("rev-parse", "HEAD").strip()
    status = _git("status", "--porcelain")
    audit = core.fixture_audit()
    base = core.make_base()
    cfg = dict(
        version=VERSION,
        revision=core.REVISION,
        revision_r1=core.REVISION_R1,
        revision_r2=core.REVISION_R2,
        base=BASE,
        target_branch=TARGET_BRANCH,
        commit=head,
        worktree_clean=not status.strip(),
        old_v730=dict(
            version=core.OLD_V730_VERSION,
            base=core.OLD_V730_BASE,
            commit=core.OLD_V730_COMMIT,
            protocol_sha256=core.OLD_V730_PROTOCOL_SHA256,
            summary_sha256=core.OLD_V730_SUMMARY_SHA256,
            manifest_sha256=core.OLD_V730_MANIFEST_SHA256,
            verification_sha256=core.OLD_V730_VERIFICATION_SHA256,
            decision_label=core.OLD_V730_DECISION,
            ru_support=core.RULES["v730_ru_support"],
            h8_sustained_seeds=core.RULES["v730_h8_sustained_seeds"],
        ),
        old_v731=dict(
            version=core.OLD_V731_VERSION,
            summary_sha256=core.OLD_V731_SUMMARY_SHA256,
            research_record_only=True,
            loaded=False,
        ),
        old_v723=dict(version=core.OLD_V723_VERSION, only_a_files=True),
        fixture=dict(
            audit=audit,
            pairs_S=[list(p) for p in base["pairs_S"]],
            pairs_O=[list(p) for p in base["pairs_O"]],
            source="V7.3.0 fixture_sequences/pairings/order/render/clear",
            domain="same_domain_exploration_not_independent_generalization",
        ),
        rules=core.RULES,
        r2_rules=core.R2_RULES,
        r2_review_table=core.R2_KEEP_000_TABLE,
        r2_review_table_sha256=core.R2_KEEP_000_TABLE_SHA256,
        seeds=list(core.SEEDS),
        arms=list(core.ARMS),
        voting_arms=list(core.VOTING_ARMS),
        interventions=list(core.INTERVENTIONS),
        history=core.HISTORY,
        horizon=core.HORIZON,
        rows=core.ROWS,
        pairs=core.PAIRS,
        batch=core.BATCH,
        tail_batch=core.TAIL_BATCH,
        readout="template_energy",
        buffer=core.BUFFER_META,
        switches=dict(
            precision="fp32", deterministic=True, tf32=False, amp=False,
            stage_order=["self-test", "preflight", "lock", "diagnose", "verify"],
            fork_count=1,
            fixed_time_only=True,
            no_truth_feed_to_forward=True,
            true_frames_usage=["offline_scoring", "readout", "mse_only"],
            no_decode_then_render=True,
            no_re_encode_z=True,
            no_truncation_normalization=True,
            window_isolated_by_example_and_seed=True,
            invalid_coordinates_do_not_stop_latent_rolling=True,
            half_scale=.5,
            restore_not_voting=True,
            training_permission=False,
            no_independent_generalization_claim=True,
        ),
        policy=dict(
            no_claude=True,
            cross_review="read_only_subagent_excluding_claude",
            tools=["local shell", "Python/PyTorch", "gh", "fish",
                   "read-only subagents excluding Claude"],
            purposes=["implementation", "public tests", "git/PR", "handoff"],
            repo="ljm-233/project-genesis",
        ),
        sources={},
        source_files={},
    )
    import experiments.motion_v732 as mod_core
    import experiments.motion_v732_run as mod_run
    modules = (mod_core, mod_run, v731_run, v731, v730, v724, d723,
               old_score, train723, fast, v1)
    for module in modules:
        cfg["sources"][module.__name__] = v1.digest(Path(module.__file__))
    closure = sorted(REPO.glob("experiments/*.py"))
    extra = REPO / "tests" / "test_shared_visual_v732.py"
    if extra.is_file():
        closure.append(extra)
    cfg["source_files"] = {
        path.relative_to(REPO).as_posix(): v1.digest(path)
        for path in closure
    }
    return json.loads(json.dumps(cfg, allow_nan=False))


def _write_lock(path, obj):
    v1.save(path, obj)
    path.chmod(0o400)
    return v1.digest(path)


def _read_lock(path, pin):
    require(path.is_file() and not path.is_symlink() and v1.digest(path) == pin,
            f"{path.name} SHA mismatch")
    return json.loads(path.read_text())


def _write_pin(path, digest):
    target = path.with_name(path.name.removesuffix(".sha256") + ".json")
    with path.open("x") as handle:
        handle.write(f"{digest}  {target.name}\n")
    path.chmod(0o400)


def _claim(root, stage, pin):
    locks = root / "locks"
    require(locks.is_dir() and not locks.is_symlink(), "missing locks directory")
    path = locks / f"{stage}.lock"
    payload = dict(stage=stage, plan_pin=pin, one_time=True)
    try:
        with path.open("x") as handle:
            handle.write(json.dumps(payload, indent=2) + "\n")
    except FileExistsError as exc:
        raise ValueError(f"{stage} stage already claimed") from exc
    path.chmod(0o400)
    return path


def verify_sources(cfg, require_clean=False):
    if require_clean:
        require(cfg.get("worktree_clean") is True,
                "formal stage requires a clean committed worktree")
        require(_git("rev-parse", "HEAD").strip() == cfg["commit"],
                "HEAD changed since protocol lock")
        require(not _git("status", "--porcelain").strip(),
                "worktree is not clean")
    for rel, digest in cfg.get("source_files", {}).items():
        path = REPO / rel
        require(path.is_file() and not path.is_symlink()
                and v1.digest(path) == digest, f"source changed: {rel}")
    for name, digest in cfg.get("sources", {}).items():
        module = __import__(name, fromlist=["__file__"])
        require(v1.digest(Path(module.__file__)) == digest,
                f"module changed: {name}")


def _load_model(root, name, expected_sha, device):
    return v731_run._load_model(root, name, expected_sha, device)


def _load_probe(root, name, expected_sha, device):
    return v731_run._load_probe(root, name, expected_sha, device)


def _sync(device):
    if device == "cuda":
        torch.cuda.synchronize()


def _env_matches(a, b):
    return isinstance(a, dict) and set(a) == set(b) and all(
        a.get(k) == b.get(k) for k in set(a) | set(b))


def _same_arrays(left, right, require_coord_equal=True):
    max_err = 0.0
    require(torch.equal(left["valid"], right["valid"]), "valid mismatch")
    require(torch.equal(left["hits"], right["hits"]), "hits mismatch")
    for key in old_score.REJECT_KEYS:
        require(torch.equal(left["reject"][key], right["reject"][key]),
                "reject mismatch")
    both = left["valid"] & right["valid"]
    if bool(both.any()):
        err = float((left["xy"][both] - right["xy"][both]).abs().max())
        require(torch.isfinite(torch.tensor(err)), "nonfinite coordinate")
        max_err = max(max_err, err)
    if require_coord_equal:
        require(max_err == 0.0, "coordinate mismatch")
    return max_err


def _readout_discrete(real):
    out = {key: real.get(key) for key in
           ("total", "valid", "hits", "all_valid", "all_hit", "ok")}
    out["steps"] = {}
    for step, block in real["steps"].items():
        out["steps"][step] = {
            scope: {key: info.get(key) for key in
                    ("n", "valid", "hits", "rejections")}
            for scope, info in block["single"].items()
        }
    return out


def _compare_eval_arrays(left, right, label, require_coord_equal=True):
    max_err = 0.0
    max_err = max(max_err, _same_arrays(
        left["arrays"]["prefix"], right["arrays"]["prefix"],
        require_coord_equal))
    for arm in core.ARMS:
        max_err = max(max_err, _same_arrays(
            left["arrays"]["arms"][arm], right["arrays"]["arms"][arm],
            require_coord_equal))
    max_err = max(max_err, _same_arrays(
        left["arrays"]["readout"], right["arrays"]["readout"],
        require_coord_equal))
    require(_readout_discrete(left["real_readout"])
            == _readout_discrete(right["real_readout"]),
            f"{label}.real_readout")
    return max_err


def _prediction_arrays_equal(left, right):
    try:
        _same_arrays(left["arrays"]["prefix"], right["arrays"]["prefix"], True)
        for arm in core.ARMS:
            _same_arrays(left["arrays"]["arms"][arm],
                         right["arrays"]["arms"][arm], True)
        return True
    except ValueError:
        return False


def _true_reference(v730_summary):
    per_seed = {}
    total_hits = 0
    total_valid = 0
    total_native_hits = 0
    total_native_valid = 0
    for seed in core.SEEDS:
        cond = v730_summary["per_seed"][str(seed)]["arms"]["A"]["conditions"]["clear"]
        b111 = cond["branch_metrics"]["111"]["8"]["single"]["slow"]
        b000 = cond["branch_metrics"]["000"]["8"]["single"]["slow"]
        per_seed[str(seed)] = dict(
            branch_111_slow_h8=dict(hits=int(b111["hits"]),
                                    valid=int(b111["valid"])),
            branch_000_slow_h8=dict(hits=int(b000["hits"]),
                                     valid=int(b000["valid"])),
        )
        total_hits += int(b111["hits"])
        total_valid += int(b111["valid"])
        total_native_hits += int(b000["hits"])
        total_native_valid += int(b000["valid"])
    return dict(
        source="V7.3.0 clear A branch 111 H8 slow summary",
        summary_field="per_seed.*.arms.A.conditions.clear.branch_metrics['111']['8']['single']['slow']",
        old_v730_commit=core.OLD_V730_COMMIT,
        old_v730_summary_sha256=core.OLD_V730_SUMMARY_SHA256,
        uses_extra_observations=True,
        extra_observations="true y1..y5 frames (11-frame history)",
        not_comparison_threshold=True,
        not_theoretical_upper_bound=True,
        per_seed=per_seed,
        branch_111_slow_h8=dict(hits=total_hits, valid=total_valid),
        branch_000_slow_h8=dict(hits=total_native_hits,
                                 valid=total_native_valid),
        note=("111 changes residual start, state input and prior history and "
              "uses extra observations; it is a reference only, not a gate "
              "or upper bound."),
    )


def lock(v730_root, v723_root, out_dir, device="cuda", public_test=False):
    require(isinstance(v730_root, Path) and isinstance(v723_root, Path)
            and isinstance(out_dir, Path), "paths required")
    require(device == "cuda" or (device == "cpu" and public_test),
            "formal lock requires CUDA FP32")
    require(not out_dir.exists() and not out_dir.is_symlink()
            and out_dir.parent.is_dir()
            and not out_dir.resolve().is_relative_to(REPO)
            and not out_dir.resolve().is_relative_to(v730_root.resolve())
            and not out_dir.resolve().is_relative_to(v723_root.resolve()),
            "use a new output directory outside the repository and both archives")
    env = fast.configure_fast(device, cpu_threads=6, batch_size=core.BATCH)
    v730_ctx = verify_v730_output(v730_root)
    core.verify_v730_r2_table(v730_ctx["summary"])
    old_v723 = verify_v723_a_files(v723_root, v730_ctx)
    cfg = protocol()
    verify_sources(cfg, require_clean=not public_test)
    cfg["environment"] = env
    cfg["old_v723"] = old_v723
    pin = sha256(_json_bytes(cfg)).hexdigest()
    out_dir.mkdir(mode=0o700)
    (out_dir / "locks").mkdir(mode=0o700)
    _claim(out_dir, "lock", pin)
    with (out_dir / "protocol.json").open("x") as stream:
        stream.write(_json_bytes(cfg).decode())
    (out_dir / "protocol.json").chmod(0o400)
    require(v1.digest(out_dir / "protocol.json") == pin, "protocol pin changed")
    _write_pin(out_dir / "protocol.sha256", pin)
    return dict(
        protocol_pin=pin,
        old_v730_protocol_sha256=v730_ctx["protocol_pin"],
        old_v730_summary_sha256=v730_ctx["summary_sha256"],
        old_v730_manifest_sha256=v730_ctx["manifest_sha256"],
        old_v730_verification_sha256=v730_ctx["verification_sha256"],
        old_v731_summary_sha256=core.OLD_V731_SUMMARY_SHA256,
        old_v723_summary_sha256=old_v723["summary_sha256"],
        old_v723_binding_pin=old_v723["binding_sha256"],
        checkpoint_sha256=old_v723["checkpoint_sha256"],
        probe_sha256=old_v723["probe_sha256"],
        revision=core.REVISION,
        r2_review_table_sha256=core.R2_KEEP_000_TABLE_SHA256,
        environment=env, optimizer_updates=0, training_permission=False)


def _verify_old_inputs(cfg, v730_root, v723_root):
    v730_ctx = verify_v730_output(v730_root)
    core.verify_v730_r2_table(v730_ctx["summary"])
    old_v723 = verify_v723_a_files(v723_root, v730_ctx)
    require(cfg.get("revision") == core.REVISION
            and cfg.get("revision_r1") == core.REVISION_R1
            and cfg.get("revision_r2") == core.REVISION_R2
            and cfg.get("r2_rules") == core.R2_RULES
            and cfg.get("r2_review_table") == core.R2_KEEP_000_TABLE
            and cfg.get("r2_review_table_sha256")
            == core.R2_KEEP_000_TABLE_SHA256,
            "r2 revision protocol fields changed")
    require(cfg["old_v730"] == dict(
        version=core.OLD_V730_VERSION,
        base=core.OLD_V730_BASE,
        commit=core.OLD_V730_COMMIT,
        protocol_sha256=core.OLD_V730_PROTOCOL_SHA256,
        summary_sha256=core.OLD_V730_SUMMARY_SHA256,
        manifest_sha256=core.OLD_V730_MANIFEST_SHA256,
        verification_sha256=core.OLD_V730_VERIFICATION_SHA256,
        decision_label=core.OLD_V730_DECISION,
        ru_support=core.RULES["v730_ru_support"],
        h8_sustained_seeds=core.RULES["v730_h8_sustained_seeds"],
    ), "V7.3.0 locked identity changed")
    require(cfg.get("old_v731") == dict(
        version=core.OLD_V731_VERSION,
        summary_sha256=core.OLD_V731_SUMMARY_SHA256,
        research_record_only=True, loaded=False), "V7.3.1 record changed")
    require(cfg.get("old_v723") == old_v723, "V7.2.3 A map changed")
    require(v730_ctx["protocol_pin"] == core.OLD_V730_PROTOCOL_SHA256
            and v730_ctx["summary_sha256"] == core.OLD_V730_SUMMARY_SHA256
            and v730_ctx["manifest_sha256"] == core.OLD_V730_MANIFEST_SHA256
            and v730_ctx["verification_sha256"] == core.OLD_V730_VERIFICATION_SHA256,
            "V7.3.0 locked hashes changed")
    return v730_ctx, old_v723


def diagnose(v730_root, v723_root, out_dir, pin, device="cuda", public_test=False):
    require(device == "cuda" or (device == "cpu" and public_test),
            "formal diagnosis requires CUDA FP32")
    require(isinstance(v730_root, Path) and isinstance(v723_root, Path)
            and isinstance(out_dir, Path), "paths required")
    require(out_dir.is_dir() and not out_dir.is_symlink(), "missing output directory")
    cfg = _read_lock(out_dir / "protocol.json", pin)
    require(cfg.get("version") == VERSION and cfg.get("base") == BASE,
            "unexpected protocol version")
    verify_sources(cfg, require_clean=not public_test)
    env = fast.configure_fast(device, cpu_threads=6, batch_size=core.BATCH)
    require(_env_matches(cfg.get("environment"), env),
            "diagnosis environment changed")
    v730_ctx, old_v723 = _verify_old_inputs(cfg, v730_root, v723_root)
    v730_summary = v730_ctx["summary"]
    start = perf_counter()
    fixture_start = perf_counter()
    base = core.make_base()
    images = core.fixture_images()
    audit = core.fixture_audit()
    require(cfg.get("fixture", {}).get("audit") == audit,
            "fixture audit changed")
    require(cfg.get("fixture", {}).get("pairs_S")
            == [list(p) for p in base["pairs_S"]]
            and cfg.get("fixture", {}).get("pairs_O")
            == [list(p) for p in base["pairs_O"]],
            "fixture pairing changed")
    baselines = core.verify_baselines(base, images)
    fixture_wall = perf_counter() - fixture_start
    true_reference = _true_reference(v730_summary)
    _claim(out_dir, "diagnose", pin)
    sync_count = 0

    def sync():
        nonlocal sync_count
        sync_count += 1
        _sync(device)

    per_seed = {}
    old_blocks = 0
    old_masks = 0
    old_validation_wall = 0.0
    new_eval_wall = 0.0
    new_encode_wall = 0.0
    old_per_seed = {}
    for seed in core.SEEDS:
        name = f"{seed}-A.pt"
        model_start = perf_counter()
        sync()
        model = _load_model(v723_root, name,
                            old_v723["checkpoint_sha256"][name], device)
        probe = _load_probe(v723_root, name,
                            old_v723["probe_sha256"][name], device)
        encode_start = perf_counter()
        encoded = core.encode_frames(model, images, device, core.BATCH)
        encode_wall = perf_counter() - encode_start
        new_encode_wall += encode_wall
        eval_start = perf_counter()
        res = core.evaluate_v732(model, probe, base, encoded,
                                 batch_size=core.BATCH)
        eval_wall = perf_counter() - eval_start
        new_eval_wall += eval_wall
        require(res["checks"].get("restore_equal_keep") is True
                and res["checks"].get("restore_max_abs") == 0.0,
                f"RESTORE identity failed seed={seed}")
        old_start = perf_counter()
        cond = v730_summary["per_seed"][str(seed)]["arms"]["A"]["conditions"]["clear"]
        seed_blocks = 0
        seed_masks = 0
        for step in ("1", "2", "3", "4", "5"):
            v731.compare_bridge_block(
                res["prefix"]["steps"][step],
                cond["native_000_h1_h5"][step],
                f"seed{seed}.KEEP_prefix.H{step}")
            seed_blocks += 1
        for step in ("6", "7", "8"):
            v731.compare_bridge_block(
                res["arms"]["KEEP"]["steps"][step],
                cond["branch_metrics"]["000"][step],
                f"seed{seed}.KEEP_suffix.H{step}")
            seed_blocks += 1
        for local_idx, archived_step in ((0, "6"), (2, "8")):
            masks = core.pair_masks_new(
                res["arrays"]["arms"]["KEEP"], local_idx, base["pairs_S"])
            v731.compare_bridge_masks(
                masks, cond["decision_masks"]["000"][archived_step],
                f"seed{seed}.KEEP.S.H{archived_step}")
            seed_masks += 1
        old_blocks += seed_blocks
        old_masks += seed_masks
        old_per_seed[str(seed)] = dict(
            blocks=seed_blocks, masks=seed_masks,
            restore_equal_keep=res["checks"]["restore_equal_keep"],
            restore_max_abs=res["checks"]["restore_max_abs"],
        )
        old_validation_wall += perf_counter() - old_start
        per_seed[str(seed)] = dict(
            seed=seed,
            prefix=res["prefix"],
            arms=res["arms"],
            comparisons=res["comparisons"],
            h5_to_h8=res["h5_to_h8"],
            state_diagnostics=res["state_diagnostics"],
            real_readout=res["real_readout"],
            checks=res["checks"],
            cost=dict(encode_wall_s=encode_wall, eval_wall_s=eval_wall,
                      model_wall_s=perf_counter() - model_start),
        )
        del model, probe, encoded, res
        sync()
    require(old_blocks == 40, "old KEEP block count")
    require(old_masks == 10, "old KEEP mask count")
    old_bridge = dict(
        rows=core.ROWS, seeds=len(core.SEEDS), blocks=old_blocks,
        blocks_match=old_blocks, masks=old_masks, masks_match=old_masks,
        all_match=True,
        source=("V7.3.0 clear A native_000_h1_h5 + branch_metrics['000'] "
                "H6-H8; decision_masks['000'] H6/H8 S"),
        per_seed=old_per_seed,
        cost=dict(validation_wall_s=old_validation_wall),
    )
    decision = core.decide(per_seed)
    decision_r2 = core.decide_r2(per_seed)
    reachability = core.threshold_reachability()
    peak_allocated = int(torch.cuda.max_memory_allocated()) if device == "cuda" else None
    peak_reserved = int(torch.cuda.max_memory_reserved()) if device == "cuda" else None
    total_wall = perf_counter() - start
    summary = dict(
        version=VERSION, revision=core.REVISION,
        revision_r1=core.REVISION_R1, revision_r2=core.REVISION_R2,
        commit=cfg["commit"], base=BASE, protocol_pin=pin,
        old_v730=cfg["old_v730"], old_v731=cfg["old_v731"],
        old_v723=old_v723, rules=cfg["rules"],
        r2_rules=cfg["r2_rules"],
        r2_review_table=cfg["r2_review_table"],
        r2_review_table_sha256=cfg["r2_review_table_sha256"],
        r2_reachability=reachability,
        seeds=list(core.SEEDS),
        arms=list(core.ARMS), voting_arms=list(core.VOTING_ARMS),
        interventions=list(core.INTERVENTIONS),
        history=core.HISTORY, horizon=core.HORIZON,
        rows=core.ROWS, pairs=core.PAIRS,
        switches=cfg["switches"], policy=cfg["policy"],
        buffer=cfg["buffer"],
        fixture=dict(cfg["fixture"]), baselines=baselines,
        environment=env, model_count=5, seed_count=5,
        arm_count=len(core.ARMS), voting_arm_count=len(core.VOTING_ARMS),
        prefix_trajectories=1280, suffix_trajectories=6400,
        suffix_step_records=19200, total_logical_records=7680,
        old_bridge_blocks=40, old_bridge_masks=10,
        optimizer_updates=0, scoring_optimizer_updates=0,
        restore_not_voting=True, fixed_time_only=True,
        no_independent_generalization_claim=True,
        training_permission=False,
        old_bridge=old_bridge, true_reference=true_reference,
        per_seed=per_seed, decision=decision, decision_r2=decision_r2,
        decisions={"r1": decision, "r2": decision_r2},
        cost=dict(
            wall_s=total_wall, fixture_wall_s=fixture_wall,
            old_validation_wall_s=old_validation_wall,
            new_encode_wall_s=new_encode_wall, new_eval_wall_s=new_eval_wall,
            cuda_sync_boundaries=sync_count,
            peak_allocated_bytes=peak_allocated,
            peak_reserved_bytes=peak_reserved,
            device=device, batch=core.BATCH, tail_batch=core.TAIL_BATCH,
        ),
    )
    json.dumps(summary, allow_nan=False)
    summary_pin = _write_lock(out_dir / "summary.json", summary)
    _write_pin(out_dir / "summary.sha256", summary_pin)
    manifest = dict(
        version=VERSION, revision=core.REVISION, protocol_pin=pin,
        r2_review_table_sha256=core.R2_KEEP_000_TABLE_SHA256,
        old_v730_protocol_sha256=core.OLD_V730_PROTOCOL_SHA256,
        old_v730_summary_sha256=core.OLD_V730_SUMMARY_SHA256,
        old_v730_manifest_sha256=core.OLD_V730_MANIFEST_SHA256,
        old_v730_verification_sha256=core.OLD_V730_VERIFICATION_SHA256,
        old_v731_summary_sha256=core.OLD_V731_SUMMARY_SHA256,
        old_v723_summary_sha256=old_v723["summary_sha256"],
        old_v723_binding_pin=old_v723["binding_sha256"],
        old_v723_analysis_sha256=old_v723["analysis_sha256"],
        files={"summary.json": summary_pin, "protocol.json": pin},
    )
    manifest_pin = _write_lock(out_dir / "manifest.json", manifest)
    _write_pin(out_dir / "manifest.sha256", manifest_pin)
    return dict(
        protocol_pin=pin, summary_pin=summary_pin, manifest_pin=manifest_pin,
        old_bridge=dict(blocks=old_blocks, blocks_match=old_blocks,
                        masks=old_masks, masks_match=old_masks, all_match=True),
        true_reference=true_reference, revision=core.REVISION,
        r2_review_table_sha256=core.R2_KEEP_000_TABLE_SHA256,
        r2_reachability=reachability,
        decision=dict(
            decision_label=decision["decision_label"],
            replay_supported=decision["replay_supported"],
            reverse_supported=decision["reverse_supported"],
            main_support_seeds=decision["main_support_seeds"],
            reverse_support_seeds=decision["reverse_support_seeds"],
            readout_unresolved=decision["readout_unresolved"],
            readout_unresolved_seeds=decision["readout_unresolved_seeds"],
            followup_seeds_raw=decision["followup_seeds_raw"],
            follow_up_reset=decision["follow_up_reset"],
            drop_comparison_status=decision["drop_comparison_status"],
            drop_support_seeds=decision["drop_support_seeds"],
            drop_comparable_seeds=decision["drop_comparable_seeds"],
            training_permission=False),
        decision_r2=dict(
            decision_label=decision_r2["decision_label"],
            replay_supported=decision_r2["replay_supported"],
            reverse_harm_supported=decision_r2["reverse_harm_supported"],
            reverse_harm_direction=decision_r2["reverse_harm_direction"],
            main_support_seeds=decision_r2["main_support_seeds"],
            reverse_harm_seeds=decision_r2["reverse_harm_seeds"],
            net_hit_change_h8_slow=decision_r2["net_hit_change_h8_slow"],
            readout_unresolved=decision_r2["readout_unresolved"],
            readout_unresolved_seeds=decision_r2["readout_unresolved_seeds"],
            followup_seeds_raw=decision_r2["followup_seeds_raw"],
            follow_up_reset=decision_r2["follow_up_reset"],
            drop_comparison_status=decision_r2["drop_comparison_status"],
            drop_support_seeds=decision_r2["drop_support_seeds"],
            drop_comparable_seeds=decision_r2["drop_comparable_seeds"],
            training_permission=False),
        cost=summary["cost"], optimizer_updates=0,
        scoring_optimizer_updates=0,
        prefix_trajectories=1280, suffix_trajectories=6400,
        suffix_step_records=19200,
    )


_COMP_ARMS = {
    "REPLAY_vs_KEEP": ("REPLAY", "KEEP"),
    "HALF_vs_KEEP": ("HALF", "KEEP"),
    "RESTORE_vs_KEEP": ("RESTORE", "KEEP"),
    "DROP_vs_KEEP": ("DROP", "KEEP"),
    "REPLAY_vs_DROP": ("REPLAY", "DROP"),
}


def _verify_single_scopes(single, label, expected_n):
    require(set(single) == {"overall", "slow", "fast"},
            f"{label}.scopes")
    for scope, n in (("overall", expected_n),
                     ("slow", expected_n // 2),
                     ("fast", expected_n // 2)):
        block = single[scope]
        require(block.get("n") == n, f"{label}.{scope}.n")
        for key in ("valid", "hits"):
            value = block.get(key)
            require(type(value) is int and 0 <= value <= n,
                    f"{label}.{scope}.{key}")
        require(block["hits"] <= block["valid"],
                f"{label}.{scope}.hits_gt_valid")
        rej = block.get("rejections")
        require(isinstance(rej, dict)
                and set(rej) == set(old_score.REJECT_KEYS)
                and all(type(v) is int and v >= 0
                        and v <= block["missing"] if "missing" in block
                        else type(v) is int and v >= 0 for v in rej.values()),
                f"{label}.{scope}.rejections")
    overall, slow, fast = (single[k] for k in ("overall", "slow", "fast"))
    for key in ("valid", "hits"):
        require(overall[key] == slow[key] + fast[key],
                f"{label}.{key}.sum")
    for key in old_score.REJECT_KEYS:
        require(overall["rejections"][key]
                == slow["rejections"][key] + fast["rejections"][key],
                f"{label}.rejections.{key}.sum")


def _verify_step_block(block, label, expected_n=core.ROWS):
    _verify_single_scopes(block["single"], label, expected_n)
    for pair in ("S", "O"):
        info = block[pair]
        require(info.get("n_pairs") == core.PAIRS,
                f"{label}.{pair}.n_pairs")
        for key in ("pair_valid", "double_count"):
            value = info.get(key)
            require(type(value) is int and 0 <= value <= core.PAIRS,
                    f"{label}.{pair}.{key}")
        require(info["double_count"] <= info["pair_valid"],
                f"{label}.{pair}.double_gt_valid")


def _verify_readout(real):
    require(isinstance(real, dict), "real_readout missing")
    total = valid = hits = 0
    all_valid = all_hit = True
    for step in map(str, range(1, core.HORIZON + 1)):
        block = real.get("steps", {}).get(step)
        require(isinstance(block, dict), f"readout step missing {step}")
        _verify_single_scopes(block["single"], f"readout.{step}", core.ROWS)
        overall = block["single"]["overall"]
        total += overall["n"]
        valid += overall["valid"]
        hits += overall["hits"]
        all_valid = all_valid and overall["valid"] == overall["n"]
        all_hit = all_hit and overall["hits"] == overall["n"]
    require(real.get("total") == total
            and real.get("valid") == valid
            and real.get("hits") == hits
            and real.get("all_valid") is all_valid
            and real.get("all_hit") is all_hit
            and real.get("ok") is (all_valid and all_hit),
            "readout totals invalid")


def _verify_margins(row, comp_name, step, pop, rec):
    cand, ref = _COMP_ARMS[comp_name]
    def counts(arm):
        block = row["arms"][arm]["steps"][step]
        if pop in ("slow", "fast"):
            single = block["single"][pop]
            return single["n"], single["valid"], single["hits"]
        info = block["S"]
        return info["n_pairs"], info["pair_valid"], info["double_count"]
    cn, cv, ch = counts(cand)
    rn, rv, rh = counts(ref)
    require(cn == rn == core.PAIRS, "cross arm denominator")
    require(rec["candidate_valid"] == cv and rec["candidate_hits"] == ch
            and rec["reference_valid"] == rv and rec["reference_hits"] == rh
            and rec["candidate_missing"] == cn - cv
            and rec["reference_missing"] == rn - rv,
            f"cross margin mismatch {comp_name}.{step}.{pop}")


def _verify_true_reference(ref):
    require(isinstance(ref, dict)
            and ref.get("uses_extra_observations") is True
            and ref.get("not_comparison_threshold") is True
            and ref.get("not_theoretical_upper_bound") is True
            and ref.get("old_v730_summary_sha256")
            == core.OLD_V730_SUMMARY_SHA256
            and "111" in str(ref.get("source", ""))
            and "111" in str(ref.get("summary_field", ""))
            and ref.get("summary_field", "")
            == ("per_seed.*.arms.A.conditions.clear.branch_metrics['111']"
                "['8']['single']['slow']"),
            "true reference boundary invalid")
    per_seed = ref.get("per_seed")
    require(isinstance(per_seed, dict)
            and set(per_seed) == {str(s) for s in core.SEEDS},
            "true reference per_seed missing")
    total_hits = total_valid = 0
    for seed in core.SEEDS:
        block = per_seed[str(seed)].get("branch_111_slow_h8")
        require(isinstance(block, dict)
                and type(block.get("hits")) is int
                and type(block.get("valid")) is int
                and 0 <= block["hits"] <= block["valid"]
                and block["valid"] <= core.ROWS // 2,
                f"true reference seed {seed} invalid")
        total_hits += block["hits"]
        total_valid += block["valid"]
    total = ref.get("branch_111_slow_h8")
    require(isinstance(total, dict)
            and total.get("hits") == total_hits
            and total.get("valid") == total_valid,
            "true reference totals invalid")


def verify(out_dir, pin, manifest_pin):
    require(isinstance(out_dir, Path) and out_dir.is_dir() and not out_dir.is_symlink(),
            "missing output directory")
    cfg = _read_lock(out_dir / "protocol.json", pin)
    manifest = _read_lock(out_dir / "manifest.json", manifest_pin)
    require(manifest.get("version") == VERSION
            and manifest.get("revision") == core.REVISION
            and manifest.get("r2_review_table_sha256")
            == core.R2_KEEP_000_TABLE_SHA256
            and manifest.get("protocol_pin") == pin
            and manifest.get("files", {}).get("protocol.json") == pin
            and manifest.get("old_v730_protocol_sha256") == core.OLD_V730_PROTOCOL_SHA256
            and manifest.get("old_v730_summary_sha256") == core.OLD_V730_SUMMARY_SHA256
            and manifest.get("old_v730_manifest_sha256") == core.OLD_V730_MANIFEST_SHA256
            and manifest.get("old_v730_verification_sha256")
            == core.OLD_V730_VERIFICATION_SHA256
            and manifest.get("old_v731_summary_sha256")
            == core.OLD_V731_SUMMARY_SHA256
            and manifest.get("old_v723_summary_sha256")
            == cfg["old_v723"]["summary_sha256"]
            and manifest.get("old_v723_binding_pin")
            == cfg["old_v723"]["binding_sha256"]
            and manifest.get("old_v723_analysis_sha256")
            == cfg["old_v723"]["analysis_sha256"],
            "manifest protocol chain mismatch")
    require(set(manifest.get("files", {})) == {"summary.json", "protocol.json"},
            "manifest file inventory changed")
    summary = _read_lock(out_dir / "summary.json",
                         manifest["files"]["summary.json"])
    require(cfg.get("revision") == core.REVISION
            and cfg.get("revision_r1") == core.REVISION_R1
            and cfg.get("revision_r2") == core.REVISION_R2
            and cfg.get("r2_rules") == core.R2_RULES
            and cfg.get("r2_review_table") == core.R2_KEEP_000_TABLE
            and cfg.get("r2_review_table_sha256")
            == core.R2_KEEP_000_TABLE_SHA256,
            "protocol r2 revision fields invalid")
    require(summary.get("version") == VERSION
            and summary.get("revision") == core.REVISION
            and summary.get("revision_r1") == core.REVISION_R1
            and summary.get("revision_r2") == core.REVISION_R2
            and summary.get("commit") == cfg.get("commit")
            and summary.get("base") == BASE
            and summary.get("protocol_pin") == pin
            and summary.get("old_v730") == cfg["old_v730"]
            and summary.get("old_v731") == cfg["old_v731"]
            and summary.get("old_v723") == cfg["old_v723"]
            and summary.get("rules") == cfg["rules"]
            and summary.get("r2_rules") == cfg["r2_rules"]
            and summary.get("r2_review_table") == cfg["r2_review_table"]
            and summary.get("r2_review_table_sha256")
            == cfg["r2_review_table_sha256"]
            and summary.get("r2_reachability") == core.threshold_reachability()
            and summary.get("switches") == cfg["switches"]
            and summary.get("policy") == cfg["policy"]
            and summary.get("buffer") == cfg["buffer"]
            and summary.get("buffer") == core.BUFFER_META
            and summary.get("fixture") == cfg["fixture"]
            and summary.get("environment") == cfg.get("environment"),
            "summary lock chain mismatch")
    require(summary.get("fixture", {}).get("audit") == core.fixture_audit(),
            "summary fixture audit invalid")
    require(summary.get("training_permission") is False
            and summary.get("fixed_time_only") is True
            and summary.get("no_independent_generalization_claim") is True
            and summary.get("restore_not_voting") is True,
            "summary policy flags invalid")
    require(summary.get("model_count") == 5
            and summary.get("seed_count") == 5
            and summary.get("arm_count") == len(core.ARMS)
            and summary.get("voting_arm_count") == len(core.VOTING_ARMS)
            and summary.get("rows") == core.ROWS
            and summary.get("pairs") == core.PAIRS
            and summary.get("history") == core.HISTORY
            and summary.get("horizon") == core.HORIZON
            and summary.get("prefix_trajectories") == 1280
            and summary.get("suffix_trajectories") == 6400
            and summary.get("suffix_step_records") == 19200
            and summary.get("total_logical_records") == 7680
            and summary.get("old_bridge_blocks") == 40
            and summary.get("old_bridge_masks") == 10
            and summary.get("optimizer_updates") == 0
            and summary.get("scoring_optimizer_updates") == 0,
            "summary budget/inventory mismatch")
    baselines = summary.get("baselines", {})
    require(baselines.get("pixel_analytic_max_abs") == 0.0
            and baselines.get("analytic", {}).get("hits") == 2048
            and baselines.get("pixel", {}).get("hits") == 2048
            and baselines.get("static", {}).get("hits") == 0,
            "summary baselines invalid")
    old_bridge = summary.get("old_bridge", {})
    require(old_bridge.get("blocks") == 40
            and old_bridge.get("blocks_match") == 40
            and old_bridge.get("masks") == 10
            and old_bridge.get("masks_match") == 10
            and old_bridge.get("all_match") is True
            and set(old_bridge.get("per_seed", {})) == {str(s) for s in core.SEEDS},
            "old KEEP bridge summary invalid")
    for seed in core.SEEDS:
        row = old_bridge["per_seed"][str(seed)]
        require(row.get("blocks") == 8 and row.get("masks") == 2
                and row.get("restore_equal_keep") is True
                and row.get("restore_max_abs") == 0.0,
                "old KEEP per-seed summary invalid")
    _verify_true_reference(summary.get("true_reference", {}))
    require(set(summary.get("per_seed", {})) == {str(s) for s in core.SEEDS},
            "summary seed table mismatch")
    for seed in core.SEEDS:
        row = summary["per_seed"][str(seed)]
        require(row.get("seed") == seed, "seed missing")
        for step in ("1", "2", "3", "4", "5"):
            _verify_step_block(row["prefix"]["steps"][step],
                               f"seed{seed}.prefix.{step}")
        for arm in core.ARMS:
            require(arm in row["arms"], f"arm missing {arm}")
            for step in ("6", "7", "8"):
                _verify_step_block(row["arms"][arm]["steps"][step],
                                   f"seed{seed}.{arm}.{step}")
            cont = row["arms"][arm].get("continuous", {})
            require(isinstance(cont, dict)
                    and type(cont.get("pair_S", {}).get("double_count")) is int
                    and 0 <= cont["pair_S"]["double_count"] <= core.PAIRS,
                    f"seed{seed}.{arm}.continuous.pair_S")
            for scope, bound in (("overall", core.ROWS),
                                 ("slow", core.ROWS // 2),
                                 ("fast", core.ROWS // 2)):
                if scope in cont.get("single", {}):
                    value = cont["single"][scope]
                    require(type(value) is int and 0 <= value <= bound,
                            f"seed{seed}.{arm}.continuous.single.{scope}")
        for comp_name in ("REPLAY_vs_KEEP", "HALF_vs_KEEP",
                          "RESTORE_vs_KEEP", "DROP_vs_KEEP",
                          "REPLAY_vs_DROP"):
            require(comp_name in row["comparisons"], "comparison missing")
            for step in ("6", "7", "8"):
                for pop in ("slow", "fast", "pair_S"):
                    comp = row["comparisons"][comp_name][step][pop]
                    table = comp["cross_table"]
                    rec = v731.compare_cross(table)
                    require(rec["total"] == core.PAIRS,
                            "cross denominator")
                    for key, value in rec.items():
                        require(comp[key] == value,
                                f"cross field mismatch {comp_name}.{step}.{pop}.{key}")
                    require(comp["reverse_cross_table"]
                            == v731.transpose_table(table),
                            "reverse cross table")
                    require(comp["reverse"] == v731.compare_cross(
                        comp["reverse_cross_table"]),
                        "reverse comparison mismatch")
                    _verify_margins(row, comp_name, step, pop, rec)
        for arm in core.ARMS:
            for scope in ("overall", "slow", "fast"):
                require(sum(row["h5_to_h8"][arm][scope][i][j]
                            for i in range(3) for j in range(3))
                        == (core.ROWS if scope == "overall" else core.ROWS // 2),
                        "transition denominator")
        _verify_readout(row["real_readout"])
        require(row.get("checks", {}).get("restore_equal_keep") is True
                and row.get("checks", {}).get("restore_max_abs") == 0.0
                and "state_diagnostics" in row,
                "summary per-seed extras missing")
    recomputed_r1 = core.decide(summary["per_seed"])
    recomputed_r2 = core.decide_r2(summary["per_seed"])
    recomputed = {"r1": recomputed_r1, "r2": recomputed_r2}
    require(summary.get("decisions") == recomputed,
            "dual-version decision recomputation mismatch")
    require(summary.get("decision") == recomputed_r1,
            "r1 decision recomputation mismatch")
    require(summary.get("decision_r2") == recomputed_r2,
            "r2 decision recomputation mismatch")
    json.dumps(summary, allow_nan=False)
    _claim(out_dir, "verify", pin)
    verification = dict(
        version=VERSION, revision=core.REVISION,
        r2_review_table_sha256=core.R2_KEEP_000_TABLE_SHA256,
        protocol_pin=pin, manifest_pin=manifest_pin,
        summary_pin=manifest["files"]["summary.json"],
        verified=True, recomputed_decision=summary["decision"],
        recomputed_decision_r2=summary["decision_r2"],
        recomputed_decisions=summary["decisions"],
        optimizer_updates=0, inference_repeated=False,
        old_archive_reads=0,
    )
    verification_pin = _write_lock(out_dir / "verification.json", verification)
    _write_pin(out_dir / "verification.sha256", verification_pin)
    return dict(
        verified=True, revision=core.REVISION,
        r2_review_table_sha256=core.R2_KEEP_000_TABLE_SHA256,
        verification_pin=verification_pin,
        protocol_pin=pin, manifest_pin=manifest_pin,
        summary_pin=manifest["files"]["summary.json"],
        decision=dict(
            decision_label=summary["decision"]["decision_label"],
            replay_supported=summary["decision"]["replay_supported"],
            reverse_supported=summary["decision"]["reverse_supported"],
            follow_up_reset=summary["decision"]["follow_up_reset"],
            drop_comparison_status=summary["decision"]["drop_comparison_status"],
            readout_unresolved=summary["decision"]["readout_unresolved"],
            training_permission=False),
        decision_r2=dict(
            decision_label=summary["decision_r2"]["decision_label"],
            replay_supported=summary["decision_r2"]["replay_supported"],
            reverse_harm_supported=summary["decision_r2"]["reverse_harm_supported"],
            reverse_harm_direction=summary["decision_r2"]["reverse_harm_direction"],
            main_support_seeds=summary["decision_r2"]["main_support_seeds"],
            reverse_harm_seeds=summary["decision_r2"]["reverse_harm_seeds"],
            net_hit_change_h8_slow=summary["decision_r2"]["net_hit_change_h8_slow"],
            follow_up_reset=summary["decision_r2"]["follow_up_reset"],
            drop_comparison_status=summary["decision_r2"]["drop_comparison_status"],
            readout_unresolved=summary["decision_r2"]["readout_unresolved"],
            training_permission=False),
        optimizer_updates=0, inference_repeated=False)


def _negative_checks(model, base, encoded):
    enc = encoded.to(next(model.parameters()).device)
    y_hist = enc[:, :core.HISTORY]
    prefix = core.prefix_rollout(model, y_hist)
    buffer = torch.stack([y_hist[:, 5]] +
                         [prefix["preds"][:, i] for i in range(5)], 1)
    z5 = buffer[:, -1]
    m_keep = core.arm_m5(model, "KEEP", prefix, buffer)
    keep = core.arm_suffix(model, z5, m_keep)
    half_m5 = core.arm_m5(model, "HALF", prefix, buffer)
    half_expected = core.consume_buffer(
        model, core.RULES["half_scale"] * prefix["m_minus1"], buffer)
    half_start_diff = float((half_m5 - half_expected).abs().max())
    m_wrong = core.consume_buffer(model, prefix["states"][:, 0], buffer)
    wrong = core.arm_suffix(model, z5, m_wrong)
    wrong_diff = float((wrong["preds"] - keep["preds"]).abs().max())
    double_m5 = core.consume_buffer(
        model, prefix["m_minus1"], buffer, extra_z5=True)
    double = core.arm_suffix(model, z5, double_m5)
    double_diff = float((double["preds"] - keep["preds"]).abs().max())
    calls = {"n": 0}
    original = model._update

    def counted(*args, **kwargs):
        calls["n"] += 1
        return original(*args, **kwargs)

    from unittest.mock import patch
    with patch.object(model, "_update", side_effect=counted):
        calls["n"] = 0
        core.arm_m5(model, "DROP", prefix, buffer)
        n_drop = calls["n"]
        calls["n"] = 0
        core.arm_m5(model, "REPLAY", prefix, buffer)
        n_replay = calls["n"]
    require(half_start_diff == 0.0, "HALF start mismatch")
    require(wrong_diff > 0.0, "m[-1] wrong-start negative did not differ")
    require(double_diff > 0.0, "double z5 negative did not differ")
    require(n_drop == 1 and n_replay == 6, "DROP/REPLAY update counts")
    return dict(
        half_start_diff=half_start_diff,
        half_start_matches=True,
        m_minus1_wrong_start_max_abs=wrong_diff,
        m_minus1_wrong_start_differs=True,
        double_z5_max_abs=double_diff,
        double_z5_differs=True,
        drop_update_calls=n_drop,
        replay_update_calls=n_replay,
    )


def _slice_arrays(arrays, sl):
    return dict(
        xy=arrays["xy"][sl], valid=arrays["valid"][sl],
        hits=arrays["hits"][sl],
        reject={k: v[sl] for k, v in arrays["reject"].items()},
    )


def _tail_check(model, probe, base, images, encoded, full_res):
    require(base["n"] > core.BATCH, "tail check needs a tail")
    tail_base = core.slice_base(base, range(core.BATCH, base["n"]))
    tail = core.evaluate_v732(
        model, probe, tail_base, encoded[core.BATCH:],
        batch_size=core.TAIL_BATCH)
    sl = slice(core.BATCH, None)
    _same_arrays(_slice_arrays(full_res["arrays"]["prefix"], sl),
                 tail["arrays"]["prefix"], True)
    for arm in core.ARMS:
        _same_arrays(_slice_arrays(full_res["arrays"]["arms"][arm], sl),
                     tail["arrays"]["arms"][arm], True)
    _same_arrays(_slice_arrays(full_res["arrays"]["readout"], sl),
                 tail["arrays"]["readout"], True)
    return dict(tail_rows=base["n"] - core.BATCH, tail_equal=True)


def preflight(device):
    require(device in ("cpu", "cuda"), "bad device")
    env = fast.configure_fast(device, cpu_threads=1, batch_size=core.BATCH)
    audit = core.fixture_audit()
    full_base = core.make_base()
    full_images = core.fixture_images()
    full_baseline = core.verify_baselines(full_base, full_images)
    reachability = core.threshold_reachability()
    synthetic = core.synthetic_checks()
    require(synthetic.get("reachability") == reachability,
            "self-test reachability mismatch")
    base = core.slice_base(full_base, range(40))
    images = full_images[:40]
    small_baseline = core.verify_baselines(base, images)
    seen = {}
    for path in d723.family(*d723.ANCHORS[4]):
        seen.setdefault(path[4], path)
    cal_paths = list(seen.values())
    require(len(cal_paths) == 25, "calibration inventory")
    model_cpu = train723.engine.fresh(7).eval().requires_grad_(False)
    probe_cpu = old_score.calibrate(model_cpu, cal_paths)
    model_cpu.eval().requires_grad_(False)
    encoded_cpu = core.encode_frames(model_cpu, images, "cpu", core.BATCH)
    cpu_first = core.evaluate_v732(
        model_cpu, probe_cpu, base, encoded_cpu, batch_size=core.BATCH)
    require(cpu_first["checks"].get("restore_equal_keep") is True
            and cpu_first["checks"].get("restore_max_abs") == 0.0,
            "CPU RESTORE identity failed")
    native = core.native_check(
        model_cpu, probe_cpu, base, images, encoded_cpu, "cpu")
    native_equal = bool(native["feature_max_abs"] <= 1e-6
                        and native["coord_max_abs"] <= 1e-6
                        and native["discrete_equal"])
    require(native_equal, "native forward equivalence failed")
    negatives = _negative_checks(model_cpu, base, encoded_cpu)
    enc_pert = encoded_cpu.clone()
    enc_pert[:, core.HISTORY:] = 0
    future_res = core.evaluate_v732(
        model_cpu, probe_cpu, base, enc_pert, batch_size=core.BATCH)
    future_invariant = _prediction_arrays_equal(cpu_first, future_res)
    require(future_invariant, "future true-frame perturbation changed predictions")
    encoded_cpu2 = core.encode_frames(model_cpu, images, "cpu", core.BATCH)
    cpu_second = core.evaluate_v732(
        model_cpu, probe_cpu, base, encoded_cpu2, batch_size=core.BATCH)
    cpu_repeat_err = _compare_eval_arrays(
        cpu_first, cpu_second, "cpu_repeat", require_coord_equal=True)
    tail = _tail_check(model_cpu, probe_cpu, base, images, encoded_cpu,
                       cpu_first)
    checks = dict(
        device=device, optimizer_updates=0, archive_reads=0,
        fixture_hashes=True,
        threshold_reachability=bool(reachability["r1"]["count"] == 1
                                    and reachability["r2"]["count"] == 5
                                    and reachability["slow_conservative_upper"]
                                    == [78, 53, 50, 24, 92]),
        baselines=full_baseline["pixel_analytic_max_abs"] == 0.0
        and full_baseline["static"]["hits"] == 0,
        small_baselines=small_baseline["pixel_analytic_max_abs"] == 0.0
        and small_baseline["static"]["hits"] == 0,
        restore_equal_keep=cpu_first["checks"]["restore_equal_keep"],
        restore_max_abs=cpu_first["checks"]["restore_max_abs"],
        half_start_matches=negatives["half_start_matches"],
        m_minus1_wrong_start_differs=negatives["m_minus1_wrong_start_differs"],
        double_z5_differs=negatives["double_z5_differs"],
        drop_single_update=negatives["drop_update_calls"] == 1,
        replay_six_updates=negatives["replay_update_calls"] == 6,
        native_forward_equal=native_equal,
        native_feature_max_abs=native["feature_max_abs"],
        native_coord_max_abs=native["coord_max_abs"],
        future_target_invariant=future_invariant,
        tail_batch_equal=tail["tail_equal"],
        cpu_repeat_equal=True,
        cpu_cuda_checked=False, cpu_cuda_equal=None,
        cpu_cuda_coord_max_abs_error=None,
        cuda_repeat_equal=False,
    )
    smoke = dict(cpu_repeat=cpu_repeat_err, negatives=negatives,
                 future_target_invariant=future_invariant, tail=tail)
    if device == "cuda":
        model_dev = deepcopy(model_cpu).to("cuda").eval().requires_grad_(False)
        probe_dev = tuple(t.to("cuda") for t in probe_cpu)
        encoded_dev = core.encode_frames(model_dev, images, "cuda", core.BATCH)
        dev_first = core.evaluate_v732(
            model_dev, probe_dev, base, encoded_dev, batch_size=core.BATCH)
        dev_second = core.evaluate_v732(
            model_dev, probe_dev, base, encoded_dev, batch_size=core.BATCH)
        smoke["cuda_repeat"] = _compare_eval_arrays(
            dev_first, dev_second, "cuda_repeat", require_coord_equal=True)
        cpu_cuda_err = _compare_eval_arrays(
            cpu_first, dev_first, "cpu_cuda", require_coord_equal=False)
        require(cpu_cuda_err <= 1e-6, "CPU/CUDA coordinate difference too large")
        require(dev_first["checks"].get("restore_equal_keep") is True,
                "CUDA RESTORE identity failed")
        checks.update(
            cpu_cuda_checked=True, cpu_cuda_equal=True,
            cpu_cuda_coord_max_abs_error=cpu_cuda_err,
            cuda_repeat_equal=True,
        )
    return dict(
        environment=env, checks=checks, baseline=full_baseline,
        small_baseline=small_baseline, fixture_audit=audit,
        native_forward=native, smoke_errors=smoke, synthetic=synthetic,
        negatives=negatives, tail=tail,
        reachability=reachability,
        real_readout=cpu_first["real_readout"],
        archive_reads=0, optimizer_updates=0,
    )


def self_test():
    pre = preflight("cpu")
    return dict(
        environment=pre["environment"], checks=pre["checks"],
        fixture_audit=pre["fixture_audit"], baseline=pre["baseline"],
        small_baseline=pre["small_baseline"], synthetic=pre["synthetic"],
        native_forward=pre["native_forward"], smoke_errors=pre["smoke_errors"],
        negatives=pre["negatives"], reachability=pre["reachability"],
        real_readout=pre["real_readout"],
        archive_reads=0, optimizer_updates=0, formal_split_drawn=False,
    )


def main(argv=None):
    parser = argparse.ArgumentParser(prog="motion_v732_run")
    sub = parser.add_subparsers(dest="stage", required=True)
    sub.add_parser("self-test")
    p = sub.add_parser("preflight")
    p.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    p = sub.add_parser("lock")
    p.add_argument("--v730-root", type=Path, required=True)
    p.add_argument("--v723-root", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--device", choices=("cpu", "cuda"), default="cuda")
    p = sub.add_parser("diagnose")
    p.add_argument("--v730-root", type=Path, required=True)
    p.add_argument("--v723-root", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--pin", required=True)
    p.add_argument("--device", choices=("cpu", "cuda"), default="cuda")
    p = sub.add_parser("verify")
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--pin", required=True)
    p.add_argument("--manifest-pin", required=True)
    args = parser.parse_args(argv)
    if args.stage == "self-test":
        result = self_test()
    elif args.stage == "preflight":
        result = preflight(args.device)
    elif args.stage == "lock":
        result = lock(args.v730_root, args.v723_root, args.out, args.device)
    elif args.stage == "diagnose":
        result = diagnose(args.v730_root, args.v723_root, args.out,
                          args.pin, args.device)
    else:
        result = verify(args.out, args.pin, args.manifest_pin)
    print(json.dumps(result, allow_nan=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
