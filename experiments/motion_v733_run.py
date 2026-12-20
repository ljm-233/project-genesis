# SPDX-FileCopyrightText: 2026 ljm-233
# SPDX-License-Identifier: AGPL-3.0-only
"""V7.3.3 staged runner.

self-test -> preflight -> lock -> calibrate-router -> decide -> evaluate -> verify
"""
import argparse
from contextlib import contextmanager
from copy import deepcopy
from hashlib import sha256
import json
from pathlib import Path
import subprocess
from time import perf_counter
from unittest.mock import patch

import torch

from experiments import motion_v7164_fast as fast
from experiments import motion_v723_data as d723
from experiments import motion_v723_score as old_score
from experiments import motion_v723_train as train723
from experiments import motion_v724 as v724
from experiments import motion_v730 as v730
from experiments import motion_v731 as v731
from experiments import motion_v731_run as v731_run
from experiments import motion_v732 as v732
from experiments import motion_v733 as core
from experiments import two_frame_motion as v1
from experiments.motion_v2_data import require

REPO = Path(__file__).resolve().parents[1]
VERSION = core.VERSION
BASE = core.BASE
TARGET_BRANCH = core.TARGET_BRANCH
A_NAMES = tuple(f"{seed}-A.pt" for seed in core.SEEDS)
STAGES = ("self-test", "preflight", "lock", "calibrate-router",
          "decide", "evaluate", "verify")

verify_v730_output = v731_run.verify_v730_output
verify_v723_a_files = v731_run.verify_v723_a_files


def _git(*args):
    return subprocess.check_output(["git", *args], cwd=REPO, text=True)


def _json_bytes(obj):
    return (json.dumps(obj, indent=2, allow_nan=False) + "\n").encode()


def _write_new_json(path, obj):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("x", encoding="utf-8") as stream:
        stream.write(_json_bytes(obj).decode())
    path.chmod(0o400)
    return v1.digest(path)


def _write_new_pin(path, digest):
    target = path.with_name(path.name.removesuffix(".sha256") + ".json")
    with path.open("x", encoding="utf-8") as stream:
        stream.write(f"{digest}  {target.name}\n")
    path.chmod(0o400)


def _read_lock(path, pin):
    require(path.is_file() and not path.is_symlink()
            and v1.digest(path) == pin, f"{path.name} SHA mismatch")
    return json.loads(path.read_text(encoding="utf-8"))


def _claim(root, stage, pin):
    locks = root / "locks"
    require(locks.is_dir() and not locks.is_symlink(), "missing locks directory")
    path = locks / f"{stage}.lock"
    try:
        with path.open("x", encoding="utf-8") as handle:
            handle.write(json.dumps(
                dict(stage=stage, plan_pin=pin, one_time=True), indent=2) + "\n")
    except FileExistsError as exc:
        raise ValueError(f"{stage} stage already claimed") from exc
    path.chmod(0o400)
    return path


@contextmanager
def count_calls(model):
    counts = {"encode_frame": 0, "_update": 0, "predict_delta": 0}
    active = []
    for name in tuple(counts):
        attr = getattr(model, name)
        target = attr if isinstance(attr, torch.nn.Module) else model
        attr_name = "forward" if isinstance(attr, torch.nn.Module) else name
        original = getattr(target, attr_name)
        def make(original, name):
            def wrapped(*args, **kwargs):
                counts[name] += 1
                return original(*args, **kwargs)
            return wrapped
        patcher = patch.object(target, attr_name,
                               new=make(original, name))
        patcher.start()
        active.append(patcher)
    try:
        yield counts
    finally:
        for patcher in reversed(active):
            patcher.stop()

def protocol():
    head = _git("rev-parse", "HEAD").strip()
    status = _git("status", "--porcelain")
    audits = {split: core.fixture_audit(split) for split in core.SPLITS}
    cfg = dict(
        version=VERSION,
        base=BASE,
        target_branch=TARGET_BRANCH,
        commit=head,
        worktree_clean=not status.strip(),
        stage_order=list(STAGES),
        old_v730=dict(
            version=core.OLD_V730_VERSION,
            base=core.OLD_V730_BASE,
            commit=core.OLD_V730_COMMIT,
            protocol_sha256=core.OLD_V730_PROTOCOL_SHA256,
            summary_sha256=core.OLD_V730_SUMMARY_SHA256,
            manifest_sha256=core.OLD_V730_MANIFEST_SHA256,
            verification_sha256=core.OLD_V730_VERIFICATION_SHA256,
            decision_label=core.OLD_V730_DECISION,
        ),
        old_v731=dict(
            version=core.OLD_V731_VERSION,
            summary_sha256=core.OLD_V731_SUMMARY_SHA256,
            research_record_only=True,
            loaded=False,
        ),
        old_v732=dict(
            version=core.OLD_V732_VERSION,
            commit=core.OLD_V732_COMMIT,
            summary_sha256=core.OLD_V732_SUMMARY_SHA256,
            verification_sha256=core.OLD_V732_VERIFICATION_SHA256,
            r1_decision_label="unresolved",
            r2_decision_label="unresolved_r2",
            F=list(core.OLD_V732_F),
            keep_replay_union=list(core.OLD_V732_KEEP_REPLAY_UNION),
            headroom_lower=list(core.OLD_V732_HEADROOM_LOWER),
        ),
        old_v723=dict(version=core.OLD_V723_VERSION, only_a_files=True),
        fixture=dict(
            audits=audits,
            splits=list(core.SPLITS),
            pair_S_formula="(2i,2i+1)",
            no_O_pairs=True,
            old_union_frames=core.EXPECTED_OLD_UNION_FRAMES,
            layer1_isolation="pair+all14 split; CAL/EVAL and old union disjoint",
            layer2_isolation=("direction/speed/phase translation classes "
                              "disjoint across splits; 64 classes/split"),
        ),
        rules=core.RULES,
        seeds=list(core.SEEDS),
        splits=list(core.SPLITS),
        router_arms=list(core.ROUTER_ARMS),
        strategies=list(core.STRATEGIES),
        features=list(core.FEATURE_NAMES),
        switches=dict(
            precision="fp32", deterministic=True, tf32=False, amp=False,
            cpu_threads=6, batch_size=core.BATCH,
            tail_batch=core.TAIL_BATCH,
            fixed_decision_point="H5_before_consuming_z5",
            no_optimizer_updates=True,
            no_truth_in_decision=True,
            no_suffix_in_decision=True,
            no_real_arm_selection_gate=True,
            calibration_only_CAL=True,
            validation_only_EVAL=True,
            training_permission=False,
            no_independent_generalization_claim=True,
        ),
        policy=dict(
            no_claude=True,
            cross_review="read_only_subagent_excluding_claude",
            tools=["local shell", "Python/PyTorch", "git/gh", "fish",
                   "read-only subagents excluding Claude"],
            purposes=["implementation", "public tests", "git/PR", "handoff"],
            repo="ljm-233/project-genesis",
        ),
        sources={},
        source_files={},
    )
    import experiments.motion_v733 as mod_core
    import experiments.motion_v733_run as mod_run
    modules = (mod_core, mod_run, v732, v731_run, v731, v730, v724,
               d723, old_score, train723, fast, v1)
    for module in modules:
        cfg["sources"][module.__name__] = v1.digest(Path(module.__file__))
    closure = sorted(REPO.glob("experiments/*.py"))
    extra = REPO / "tests" / "test_shared_visual_v733.py"
    if extra.is_file():
        closure.append(extra)
    cfg["source_files"] = {
        path.relative_to(REPO).as_posix(): v1.digest(path)
        for path in closure
    }
    return json.loads(json.dumps(cfg, allow_nan=False))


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


def verify_v732_history(summary_path, verification_path):
    require(isinstance(summary_path, Path)
            and isinstance(verification_path, Path), "V7.3.2 paths required")
    for path, expected in (
            (summary_path, core.OLD_V732_SUMMARY_SHA256),
            (verification_path, core.OLD_V732_VERIFICATION_SHA256)):
        require(path.is_file() and not path.is_symlink(),
                f"missing V7.3.2 {path.name}")
        require(v1.digest(path) == expected,
                f"V7.3.2 {path.name} SHA mismatch")
    summary = json.loads(summary_path.read_text(encoding="utf-8"))
    verification = json.loads(verification_path.read_text(encoding="utf-8"))
    require(summary.get("version") == core.OLD_V732_VERSION
            and summary.get("revision") == "r2"
            and summary.get("commit") == core.OLD_V732_COMMIT
            and summary.get("training_permission") is False
            and summary.get("optimizer_updates") == 0,
            "V7.3.2 summary identity/zero-update mismatch")
    decisions = summary.get("decisions")
    require(isinstance(decisions, dict)
            and decisions.get("r1", {}).get("decision_label") == "unresolved"
            and decisions.get("r2", {}).get("decision_label") == "unresolved_r2"
            and decisions.get("r1") == summary.get("decision")
            and decisions.get("r2") == summary.get("decision_r2"),
            "V7.3.2 dual-version conclusions changed")
    require(verification.get("version") == core.OLD_V732_VERSION
            and verification.get("revision") == "r2"
            and verification.get("verified") is True
            and verification.get("optimizer_updates") == 0
            and verification.get("inference_repeated") is False
            and verification.get("old_archive_reads") == 0
            and verification.get("summary_pin") == core.OLD_V732_SUMMARY_SHA256
            and verification.get("recomputed_decisions") == decisions
            and verification.get("recomputed_decision") == decisions["r1"]
            and verification.get("recomputed_decision_r2") == decisions["r2"],
            "V7.3.2 verification chain changed")
    per_seed = summary.get("per_seed")
    require(isinstance(per_seed, dict)
            and set(per_seed) == {str(s) for s in core.SEEDS},
            "V7.3.2 per-seed table missing")
    F_values, union_values, margins = [], [], []
    for seed in core.SEEDS:
        row = per_seed[str(seed)]
        hits = {
            arm: int(row["arms"][arm]["steps"]["8"]["single"]["overall"]["hits"])
            for arm in ("KEEP", "HALF", "REPLAY")
        }
        f_hits = max(hits.values())
        union = 0
        for scope in ("slow", "fast"):
            table = row["comparisons"]["REPLAY_vs_KEEP"]["8"][scope]["cross_table"]
            require(sum(map(sum, table)) == core.PAIRS,
                    "V7.3.2 comparison denominator")
            cand_hits = sum(table[0])
            ref_hits = sum(table[i][0] for i in range(3))
            both = table[0][0]
            union += cand_hits + ref_hits - both
        F_values.append(f_hits)
        union_values.append(union)
        margins.append(union - f_hits)
    require(F_values == core.OLD_V732_F,
            "V7.3.2 F changed")
    require(union_values == core.OLD_V732_KEEP_REPLAY_UNION,
            "V7.3.2 KEEP∪REPLAY union changed")
    require(margins == core.OLD_V732_HEADROOM_LOWER,
            "V7.3.2 headroom lower bounds changed")
    return dict(
        summary_sha256=core.OLD_V732_SUMMARY_SHA256,
        verification_sha256=core.OLD_V732_VERIFICATION_SHA256,
        commit=core.OLD_V732_COMMIT,
        r1_decision_label="unresolved",
        r2_decision_label="unresolved_r2",
        F=F_values, keep_replay_union=union_values,
        headroom_lower=margins,
    )


def lock(v730_root, v723_root, v732_summary, v732_verification, out_dir,
         device="cuda", public_test=False):
    require(isinstance(v730_root, Path) and isinstance(v723_root, Path)
            and isinstance(v732_summary, Path)
            and isinstance(v732_verification, Path)
            and isinstance(out_dir, Path), "paths required")
    require(device == "cuda" or (device == "cpu" and public_test),
            "formal lock requires CUDA FP32")
    require(not out_dir.exists() and not out_dir.is_symlink()
            and out_dir.parent.is_dir()
            and not out_dir.resolve().is_relative_to(REPO)
            and not out_dir.resolve().is_relative_to(v730_root.resolve())
            and not out_dir.resolve().is_relative_to(v723_root.resolve()),
            "use a new output directory outside repo and old roots")
    env = fast.configure_fast(device, cpu_threads=6, batch_size=core.BATCH)
    v730_ctx = verify_v730_output(v730_root)
    old_v723 = verify_v723_a_files(v723_root, v730_ctx)
    history = verify_v732_history(v732_summary, v732_verification)
    cfg = protocol()
    verify_sources(cfg, require_clean=not public_test)
    cfg["environment"] = env
    cfg["old_v723"] = old_v723
    cfg["old_v732_history"] = history
    pin = sha256(_json_bytes(cfg)).hexdigest()
    out_dir.mkdir(mode=0o700)
    (out_dir / "locks").mkdir(mode=0o700)
    _claim(out_dir, "lock", pin)
    written = _write_new_json(out_dir / "protocol.json", cfg)
    require(written == pin, "protocol pin changed")
    _write_new_pin(out_dir / "protocol.sha256", pin)
    return dict(
        protocol_pin=pin,
        old_v730_protocol_sha256=v730_ctx["protocol_pin"],
        old_v730_summary_sha256=v730_ctx["summary_sha256"],
        old_v732_history=history,
        old_v723_summary_sha256=old_v723["summary_sha256"],
        old_v723_binding_pin=old_v723["binding_sha256"],
        checkpoint_sha256=old_v723["checkpoint_sha256"],
        probe_sha256=old_v723["probe_sha256"],
        environment=env, optimizer_updates=0, training_permission=False)


def _verify_old_inputs(cfg, v730_root, v723_root, v732_summary,
                       v732_verification):
    v730_ctx = verify_v730_output(v730_root)
    old_v723 = verify_v723_a_files(v723_root, v730_ctx)
    history = verify_v732_history(v732_summary, v732_verification)
    require(cfg.get("old_v730") == dict(
        version=core.OLD_V730_VERSION,
        base=core.OLD_V730_BASE,
        commit=core.OLD_V730_COMMIT,
        protocol_sha256=core.OLD_V730_PROTOCOL_SHA256,
        summary_sha256=core.OLD_V730_SUMMARY_SHA256,
        manifest_sha256=core.OLD_V730_MANIFEST_SHA256,
        verification_sha256=core.OLD_V730_VERIFICATION_SHA256,
        decision_label=core.OLD_V730_DECISION,
    ), "V7.3.0 identity changed")
    require(cfg.get("old_v731") == dict(
        version=core.OLD_V731_VERSION,
        summary_sha256=core.OLD_V731_SUMMARY_SHA256,
        research_record_only=True, loaded=False), "V7.3.1 record changed")
    require(cfg.get("old_v732_history") == history,
            "V7.3.2 history anchors changed")
    require(cfg.get("old_v723") == old_v723, "V7.2.3 A map changed")
    return v730_ctx, old_v723, history


def _load_model(root, name, expected_sha, device):
    return v731_run._load_model(root, name, expected_sha, device)


def _load_probe(root, name, expected_sha, device):
    return v731_run._load_probe(root, name, expected_sha, device)


def _env_matches(a, b):
    return isinstance(a, dict) and set(a) == set(b) and all(
        a.get(k) == b.get(k) for k in set(a) | set(b))


def _stage_setup(out_dir, pin, device, public_test):
    require(device == "cuda" or (device == "cpu" and public_test),
            "formal stage requires CUDA FP32")
    require(out_dir.is_dir() and not out_dir.is_symlink(),
            "missing output directory")
    cfg = _read_lock(out_dir / "protocol.json", pin)
    require(cfg.get("version") == VERSION and cfg.get("base") == BASE,
            "unexpected protocol version")
    verify_sources(cfg, require_clean=not public_test)
    env = fast.configure_fast(device, cpu_threads=6, batch_size=core.BATCH)
    require(_env_matches(cfg.get("environment"), env),
            "environment changed")
    return cfg, env


def calibrate_router(v730_root, v723_root, v732_summary, v732_verification,
                     out_dir, pin, device="cuda", public_test=False):
    start = perf_counter()
    cfg, env = _stage_setup(out_dir, pin, device, public_test)
    _, old_v723, history = _verify_old_inputs(
        cfg, v730_root, v723_root, v732_summary, v732_verification)
    # Calibration touches CAL only; never render EVAL here.
    cal_audit = core.fixture_audit("CAL")
    require(cfg["fixture"]["audits"]["CAL"] == cal_audit,
            "CAL fixture audit changed")
    base_cal = core.make_base("CAL")
    hist_cal = core.fixture_history_images("CAL")
    baselines_cal = core.verify_baselines("CAL")
    _claim(out_dir, "calibrate-router", pin)
    local_dir = out_dir / "local"
    require(not local_dir.exists() and not local_dir.is_symlink(),
            "local directory already exists")
    local_dir.mkdir(mode=0o700)
    artifacts = {}
    seed_summaries = {}
    seed_costs = {}
    for seed in core.SEEDS:
        name = f"{seed}-A.pt"
        model_start = perf_counter()
        model = _load_model(v723_root, name,
                            old_v723["checkpoint_sha256"][name], device)
        probe = _load_probe(v723_root, name,
                            old_v723["probe_sha256"][name], device)
        call_start = perf_counter()
        with count_calls(model) as calls:
            artifact = core.calibrate_seed(
                seed, model, probe, base_cal, hist_cal, device, core.BATCH)
        call_wall = perf_counter() - call_start
        require(artifact["seed"] == str(seed), "calibration seed mismatch")
        artifacts[str(seed)] = artifact
        seed_summaries[str(seed)] = core.calibration_summary_seed(artifact)
        seed_costs[str(seed)] = dict(
            wall_s=call_wall, model_wall_s=perf_counter() - model_start,
            calls=dict(calls), rows=core.ROWS, arms=len(core.ROUTER_ARMS))
        del model, probe
        if device == "cuda":
            torch.cuda.synchronize()
    tables_local = dict(
        version=VERSION, protocol_pin=pin,
        seeds={str(s): artifacts[str(s)] for s in core.SEEDS},
    )
    tables_path = local_dir / "calibration_tables.json"
    tables_pin = _write_new_json(tables_path, tables_local)
    _write_new_pin(local_dir / "calibration_tables.sha256", tables_pin)
    cal_summary = dict(
        version=VERSION, protocol_pin=pin,
        calibration_tables_sha256=tables_pin,
        local_tables_file="local/calibration_tables.json",
        seeds=seed_summaries,
        cal_fixture_audit=cal_audit,
        cal_baselines=baselines_cal,
        old_v732_history=history,
        cost=dict(wall_s=perf_counter() - start, seeds=seed_costs,
                  batch=core.BATCH, tail_batch=core.TAIL_BATCH,
                  device=device),
        optimizer_updates=0,
    )
    cal_pin = _write_new_json(out_dir / "calibration.json", cal_summary)
    _write_new_pin(out_dir / "calibration.sha256", cal_pin)
    return dict(
        calibration_pin=cal_pin,
        calibration_tables_sha256=tables_pin,
        seeds=seed_summaries,
        cost=cal_summary["cost"], optimizer_updates=0)


def _load_local_tables(out_dir, cal_summary_pin, cal_summary):
    tables_pin = cal_summary["calibration_tables_sha256"]
    path = out_dir / "local" / "calibration_tables.json"
    require(path.is_file() and not path.is_symlink()
            and v1.digest(path) == tables_pin,
            "calibration tables local SHA mismatch")
    tables = json.loads(path.read_text(encoding="utf-8"))
    require(tables.get("protocol_pin") == cal_summary["protocol_pin"],
            "calibration tables protocol pin mismatch")
    require(set(tables.get("seeds", {})) == {str(s) for s in core.SEEDS},
            "calibration table seed inventory")
    for seed in core.SEEDS:
        artifact = tables["seeds"][str(seed)]
        core.validate_table(artifact)
        expected = cal_summary["seeds"][str(seed)]
        require(artifact["digest"] == expected["table_digest"]
                and artifact["table_digests"] == expected["table_digests"]
                and artifact["cal_h8_arm_hits"] == expected["cal_h8_arm_hits"]
                and artifact["cal_fixed_arm"] == expected["cal_fixed_arm"],
                f"calibration summary mismatch seed {seed}")
    return tables


def decide(v730_root, v723_root, v732_summary, v732_verification, out_dir,
           pin, calibration_pin, device="cuda", public_test=False):
    start = perf_counter()
    cfg, env = _stage_setup(out_dir, pin, device, public_test)
    _, old_v723, history = _verify_old_inputs(
        cfg, v730_root, v723_root, v732_summary, v732_verification)
    cal_summary = _read_lock(out_dir / "calibration.json", calibration_pin)
    require(cal_summary.get("version") == VERSION
            and cal_summary.get("protocol_pin") == pin
            and cal_summary.get("old_v732_history") == history,
            "calibration summary chain mismatch")
    tables = _load_local_tables(out_dir, calibration_pin, cal_summary)
    # Decision stage renders EVAL history only; never future/target/base.
    hist_eval = core.fixture_history_images("EVAL")
    _claim(out_dir, "decide", pin)
    actions_by_seed = {}
    summaries = {}
    seed_costs = {}
    for seed in core.SEEDS:
        name = f"{seed}-A.pt"
        model_start = perf_counter()
        model = _load_model(v723_root, name,
                            old_v723["checkpoint_sha256"][name], device)
        probe = _load_probe(v723_root, name,
                            old_v723["probe_sha256"][name], device)
        call_start = perf_counter()
        with count_calls(model) as calls:
            rows, _ = core.decide_seed_features(
                model, probe, hist_eval, tables["seeds"][str(seed)],
                device, core.BATCH)
        call_wall = perf_counter() - call_start
        # Attach the seed's CAL-fixed arm (metadata from locked table only).
        fixed_arm = tables["seeds"][str(seed)]["cal_fixed_arm"]
        for row in rows:
            row["cal_fixed_arm"] = fixed_arm
        actions_by_seed[str(seed)] = rows
        action_counts = {
            "AUTO": core._action_counts(rows, "AUTO"),
            "ablation_01": core._action_counts(rows, "ablation_01"),
            "ablation_23": core._action_counts(rows, "ablation_23"),
            "ablation_45": core._action_counts(rows, "ablation_45"),
        }
        summaries[str(seed)] = dict(
            seed=seed, row_count=core.ROWS,
            cal_fixed_arm=fixed_arm,
            table_digest=tables["seeds"][str(seed)]["digest"],
            action_counts=action_counts,
            rows_sha256=sha256(json.dumps(
                rows, sort_keys=True, separators=(",", ":"),
                allow_nan=False).encode()).hexdigest(),
        )
        seed_costs[str(seed)] = dict(
            wall_s=call_wall, model_wall_s=perf_counter() - model_start,
            calls=dict(calls), rows=core.ROWS)
        del model, probe
        if device == "cuda":
            torch.cuda.synchronize()
    local_actions = dict(
        version=VERSION, protocol_pin=pin, calibration_pin=calibration_pin,
        calibration_tables_sha256=cal_summary["calibration_tables_sha256"],
        seeds=actions_by_seed,
    )
    local_path = out_dir / "local" / "actions.local.json"
    local_pin = _write_new_json(local_path, local_actions)
    _write_new_pin(out_dir / "local" / "actions.local.sha256", local_pin)
    action_summary = dict(
        version=VERSION, protocol_pin=pin, calibration_pin=calibration_pin,
        calibration_tables_sha256=cal_summary["calibration_tables_sha256"],
        actions_local_sha256=local_pin,
        local_actions_file="local/actions.local.json",
        seeds=summaries, total_rows=core.ROWS * len(core.SEEDS),
        cost=dict(wall_s=perf_counter() - start, seeds=seed_costs,
                  device=device, batch=core.BATCH, tail_batch=core.TAIL_BATCH),
    )
    action_pin = _write_new_json(out_dir / "actions.json", action_summary)
    _write_new_pin(out_dir / "actions.sha256", action_pin)
    return dict(
        action_pin=action_pin,
        actions_local_sha256=local_pin,
        seeds=summaries, cost=action_summary["cost"],
        optimizer_updates=0, truth_loaded=False, suffix_calls=0)


def _load_local_actions(out_dir, action_summary):
    pin = action_summary["actions_local_sha256"]
    path = out_dir / "local" / "actions.local.json"
    require(path.is_file() and not path.is_symlink()
            and v1.digest(path) == pin, "local actions SHA mismatch")
    data = json.loads(path.read_text(encoding="utf-8"))
    require(data.get("protocol_pin") == action_summary["protocol_pin"]
            and data.get("calibration_pin") == action_summary["calibration_pin"]
            and set(data.get("seeds", {})) == {str(s) for s in core.SEEDS},
            "local actions chain mismatch")
    return data


def evaluate(v730_root, v723_root, v732_summary, v732_verification, out_dir,
             pin, calibration_pin, action_pin, device="cuda",
             public_test=False):
    start = perf_counter()
    cfg, env = _stage_setup(out_dir, pin, device, public_test)
    if device == "cuda":
        torch.cuda.reset_peak_memory_stats()
    _, old_v723, history = _verify_old_inputs(
        cfg, v730_root, v723_root, v732_summary, v732_verification)
    cal_summary = _read_lock(out_dir / "calibration.json", calibration_pin)
    action_summary = _read_lock(out_dir / "actions.json", action_pin)
    require(cal_summary.get("version") == VERSION
            and cal_summary.get("protocol_pin") == pin
            and action_summary.get("version") == VERSION
            and action_summary.get("protocol_pin") == pin
            and action_summary.get("calibration_pin") == calibration_pin
            and action_summary.get("calibration_tables_sha256")
            == cal_summary["calibration_tables_sha256"],
            "calibration/action chain mismatch")
    tables = _load_local_tables(out_dir, calibration_pin, cal_summary)
    actions_local = _load_local_actions(out_dir, action_summary)
    # Only history images are touched before all action-consistency passes.
    hist_eval = core.fixture_history_images("EVAL")
    _claim(out_dir, "evaluate", pin)
    action_checks = {}
    action_costs = {}
    for seed in core.SEEDS:
        name = f"{seed}-A.pt"
        artifact = tables["seeds"][str(seed)]
        expected_actions = actions_local["seeds"][str(seed)]
        require(len(expected_actions) == core.ROWS,
                f"action row count seed {seed}")
        model_start = perf_counter()
        model = _load_model(v723_root, name,
                            old_v723["checkpoint_sha256"][name], device)
        probe = _load_probe(v723_root, name,
                            old_v723["probe_sha256"][name], device)
        load_wall = perf_counter() - model_start
        check_start = perf_counter()
        with count_calls(model) as action_calls:
            action_check = core.action_check_seed(
                model, probe, hist_eval, artifact, expected_actions,
                device, core.BATCH)
        check_wall = perf_counter() - check_start
        action_checks[str(seed)] = action_check
        action_costs[str(seed)] = dict(
            wall_s=check_wall, model_load_wall_s=load_wall,
            model_wall_s=perf_counter() - model_start,
            calls=dict(action_calls),
            rows=core.ROWS,
        )
        del model, probe
        if device == "cuda":
            torch.cuda.synchronize()
    # Only after every action pass may future truth and targets be loaded.
    base_eval = core.make_base("EVAL")
    base_cal = core.make_base("CAL")
    fut_eval = core.fixture_future_images("EVAL")
    fut_cal = core.fixture_future_images("CAL")
    eval_baselines = core.verify_baselines("EVAL")
    cal_baselines = cal_summary.get("cal_baselines")
    require(isinstance(cal_baselines, dict),
            "calibration summary missing CAL baselines")
    baselines = {"CAL": cal_baselines, "EVAL": eval_baselines}
    per_seed = {}
    seed_costs = {}
    for seed in core.SEEDS:
        name = f"{seed}-A.pt"
        artifact = tables["seeds"][str(seed)]
        expected_actions = actions_local["seeds"][str(seed)]
        model_start = perf_counter()
        model = _load_model(v723_root, name,
                            old_v723["checkpoint_sha256"][name], device)
        probe = _load_probe(v723_root, name,
                            old_v723["probe_sha256"][name], device)
        scoring_load_wall = perf_counter() - model_start
        readout_start = perf_counter()
        with count_calls(model) as readout_calls:
            cal_readout = core.true_readout_seed(
                model, probe, base_cal, fut_cal, device, core.BATCH)
            eval_readout = core.true_readout_seed(
                model, probe, base_eval, fut_eval, device, core.BATCH)
        readout_wall = perf_counter() - readout_start
        readout = {"CAL": cal_readout["summary"],
                   "EVAL": eval_readout["summary"]}
        score_start = perf_counter()
        with count_calls(model) as score_calls:
            scored = core.evaluate_seed(
                model, probe, base_eval, hist_eval, artifact,
                expected_actions, device, core.BATCH)
        score_wall = perf_counter() - score_start
        require(scored["checks"]["action_replayed"] is True
                and scored["checks"]["restore_equal_keep"] is True
                and scored["checks"]["independent_suffix_equal"] is True,
                f"evaluation checks failed seed {seed}")
        summary_seed = core.summarize_eval_seed(
            seed, base_eval, scored, expected_actions, artifact,
            readout, scored["checks"],
            cost=dict(
                action_check_wall_s=action_costs[str(seed)]["wall_s"],
                action_check_model_wall_s=action_costs[str(seed)]["model_wall_s"],
                scoring_model_load_wall_s=scoring_load_wall,
                readout_wall_s=readout_wall,
                scoring_wall_s=score_wall,
                model_wall_s=perf_counter() - model_start))
        summary_seed["action_check"] = action_checks[str(seed)]
        summary_seed["cost"].update(
            action_check_calls=dict(action_costs[str(seed)]["calls"]),
            readout_calls=dict(readout_calls),
            scoring_calls=dict(score_calls),
            scoring_segment_cost=dict(scored.get("cost", {})),
        )
        per_seed[str(seed)] = summary_seed
        seed_costs[str(seed)] = dict(
            action_check=action_costs[str(seed)],
            scoring_model_wall_s=perf_counter() - model_start,
            scoring_model_load_wall_s=scoring_load_wall,
            readout_wall_s=readout_wall,
            scoring_wall_s=score_wall,
            readout_calls=dict(readout_calls),
            scoring_calls=dict(score_calls),
            repeated_encode_calls=score_calls["encode_frame"],
            action_check_encode_calls=action_costs[str(seed)]["calls"][
                "encode_frame"],
            restore_segment_cost=dict(scored.get("cost", {})),
        )
        del model, probe
        if device == "cuda":
            torch.cuda.synchronize()
    decision = core.decide_utility(per_seed)
    if device == "cuda":
        torch.cuda.synchronize()
    peak_allocated = int(torch.cuda.max_memory_allocated()) if device == "cuda" else None
    peak_reserved = int(torch.cuda.max_memory_reserved()) if device == "cuda" else None
    summary = dict(
        version=VERSION, commit=cfg["commit"], base=BASE,
        protocol_pin=pin, calibration_pin=calibration_pin,
        calibration_tables_sha256=cal_summary["calibration_tables_sha256"],
        action_pin=action_pin,
        actions_local_sha256=action_summary["actions_local_sha256"],
        old_v730=cfg["old_v730"], old_v731=cfg["old_v731"],
        old_v732_history=history, old_v723=old_v723,
        baselines=baselines,
        fixture=dict(cfg["fixture"]), rules=cfg["rules"],
        switches=cfg["switches"], policy=cfg["policy"],
        seeds=list(core.SEEDS), splits=list(core.SPLITS),
        router_arms=list(core.ROUTER_ARMS),
        strategies=list(core.STRATEGIES),
        environment=env,
        actions=action_summary["seeds"],
        per_seed=per_seed,
        decision=decision,
        checks=dict(action_check_all=True,
                    restore_equal_keep_all=True,
                    independent_suffix_equal_all=True),
        optimizer_updates=0, scoring_optimizer_updates=0,
        training_permission=False, fixed_time_only=True,
        no_independent_generalization_claim=True,
        cost=dict(
            wall_s=perf_counter() - start,
            action_check_phase_wall_s=sum(
                item["model_wall_s"] for item in action_costs.values()),
            seeds=seed_costs,
            device=device, batch=core.BATCH,
            tail_batch=core.TAIL_BATCH,
            peak_allocated_bytes=peak_allocated,
            peak_reserved_bytes=peak_reserved),
    )
    json.dumps(summary, allow_nan=False)
    summary_pin = _write_new_json(out_dir / "summary.json", summary)
    _write_new_pin(out_dir / "summary.sha256", summary_pin)
    manifest = dict(
        version=VERSION, protocol_pin=pin,
        calibration_pin=calibration_pin,
        calibration_tables_sha256=cal_summary["calibration_tables_sha256"],
        action_pin=action_pin,
        actions_local_sha256=action_summary["actions_local_sha256"],
        old_v730_protocol_sha256=core.OLD_V730_PROTOCOL_SHA256,
        old_v730_summary_sha256=core.OLD_V730_SUMMARY_SHA256,
        old_v730_manifest_sha256=core.OLD_V730_MANIFEST_SHA256,
        old_v730_verification_sha256=core.OLD_V730_VERIFICATION_SHA256,
        old_v731_summary_sha256=core.OLD_V731_SUMMARY_SHA256,
        old_v732_summary_sha256=core.OLD_V732_SUMMARY_SHA256,
        old_v732_verification_sha256=core.OLD_V732_VERIFICATION_SHA256,
        old_v723_summary_sha256=old_v723["summary_sha256"],
        old_v723_binding_pin=old_v723["binding_sha256"],
        old_v723_analysis_sha256=old_v723["analysis_sha256"],
        files={
            "protocol.json": pin,
            "calibration.json": calibration_pin,
            "actions.json": action_pin,
            "summary.json": summary_pin,
        },
    )
    manifest_pin = _write_new_json(out_dir / "manifest.json", manifest)
    _write_new_pin(out_dir / "manifest.sha256", manifest_pin)
    return dict(
        summary_pin=summary_pin, manifest_pin=manifest_pin,
        decision=dict(
            decision_label=decision["decision_label"],
            utility_supported=decision["utility_supported"],
            follow_up=decision["follow_up"],
            reduced_harm_and_net_utility=decision[
                "reduced_harm_and_net_utility"],
            fixed_better=decision["fixed_better"],
            insufficient_headroom=decision["insufficient_headroom"],
            main_support_seeds=decision["main_support_seeds"],
            followup_seeds=decision["followup_seeds"],
            claim_seeds=decision["claim_seeds"],
            fixed_better_seeds=decision["fixed_better_seeds"],
            h8_loss_ge7_seeds=decision["h8_loss_ge7_seeds"],
            readout_unresolved=decision["readout_unresolved"],
            readout_unresolved_seeds=decision["readout_unresolved_seeds"],
            training_permission=False),
        cost=summary["cost"], optimizer_updates=0,
        scoring_optimizer_updates=0)

# ---------------------------------------------------------------------------
# Aggregate verification


def _verify_single_block(block, n, label):
    require(block.get("n") == n, f"{label}.n")
    for key in ("valid", "hits"):
        value = block.get(key)
        require(type(value) is int and 0 <= value <= n, f"{label}.{key}")
    require(block["hits"] <= block["valid"], f"{label}.hits_gt_valid")
    require(block.get("missing") == n - block["valid"], f"{label}.missing")
    rej = block.get("rejections")
    require(isinstance(rej, dict)
            and set(rej) == set(old_score.REJECT_KEYS)
            and all(type(v) is int and 0 <= v <= block["missing"]
                    for v in rej.values()), f"{label}.rejections")


def _verify_strategy(entry, strategy, label):
    data = entry["strategies"][strategy]
    for step in ("6", "7", "8"):
        block = data["steps"][step]
        require(set(block["single"]) == {"overall", "slow", "fast"},
                f"{label}.{strategy}.{step}.scopes")
        for scope, n in (("overall", core.ROWS),
                         ("slow", core.ROWS // 2),
                         ("fast", core.ROWS // 2)):
            _verify_single_block(block["single"][scope], n,
                                 f"{label}.{strategy}.{step}.{scope}")
        single = block["single"]
        for key in ("valid", "hits"):
            require(single["overall"][key]
                    == single["slow"][key] + single["fast"][key],
                    f"{label}.{strategy}.{step}.{key}.sum")
        info = block["S"]
        require(info.get("n_pairs") == core.PAIRS, f"{label}.{strategy}.{step}.S")
        for key in ("pair_valid", "double_count"):
            value = info.get(key)
            require(type(value) is int and 0 <= value <= core.PAIRS,
                    f"{label}.{strategy}.{step}.S.{key}")
        require(info["double_count"] <= info["pair_valid"],
                f"{label}.{strategy}.{step}.S.double_gt_valid")
        require("O" not in block, "O pair must not exist")
    cont = data["continuous"]["pair_S"]["double_count"]
    require(type(cont) is int and 0 <= cont <= core.PAIRS,
            f"{label}.{strategy}.continuous")


def _verify_patterns(entry, label):
    patterns = entry["h8_patterns"]
    for scope, total in (("overall", core.ROWS),
                         ("slow", core.ROWS // 2), ("fast", core.ROWS // 2)):
        block = patterns.get(scope)
        require(isinstance(block, dict)
                and set(block) == {str(k) for k in range(8)}
                and all(type(v) is int and v >= 0 for v in block.values())
                and sum(block.values()) == total,
                f"{label}.patterns.{scope}")
    for k in range(8):
        require(patterns["overall"][str(k)]
                == patterns["slow"][str(k)] + patterns["fast"][str(k)],
                f"{label}.patterns.split.{k}")
    for scope in ("overall", "slow", "fast"):
        for bit, arm in (("1", "KEEP"), ("2", "HALF"), ("4", "REPLAY")):
            bitval = int(bit)
            margin = sum(patterns[scope][str(k)] for k in range(8)
                         if k & bitval)
            expected = entry["strategies"][arm]["steps"]["8"]["single"][scope]["hits"]
            require(margin == expected,
                    f"{label}.patterns.margin.{scope}.{arm}")


def _verify_comparisons(entry, label):
    comparisons = entry["comparisons"]
    masks = {"overall": core.ROWS, "slow": core.ROWS // 2,
             "fast": core.ROWS // 2, "pair_S": core.PAIRS}
    for fixed in core.ROUTER_ARMS:
        name = f"AUTO_vs_{fixed}"
        require(name in comparisons, f"{label}.comparison missing {name}")
        for step in ("6", "7", "8"):
            for pop, n in masks.items():
                comp = comparisons[name][step][pop]
                table = comp["cross_table"]
                rec = v731.compare_cross(table)
                require(rec["total"] == n,
                        f"{label}.{name}.{step}.{pop}.total")
                for key, value in rec.items():
                    require(comp[key] == value,
                            f"{label}.{name}.{step}.{pop}.{key}")
                require(comp["reverse_cross_table"]
                        == v731.transpose_table(table),
                        f"{label}.{name}.{step}.{pop}.reverse_table")
                require(comp["reverse"] == v731.compare_cross(
                    comp["reverse_cross_table"]),
                    f"{label}.{name}.{step}.{pop}.reverse")
                if pop == "pair_S":
                    cand_valid = rec["candidate_valid"]
                    ref_valid = rec["reference_valid"]
                else:
                    cand_valid = rec["candidate_valid"]
                    ref_valid = rec["reference_valid"]
                # margins against aggregate strategy blocks
                def counts(strategy):
                    if pop == "pair_S":
                        info = entry["strategies"][strategy]["steps"][step]["S"]
                        return (core.PAIRS, info["pair_valid"],
                                info["double_count"])
                    single = entry["strategies"][strategy]["steps"][step]["single"][pop]
                    return single["n"], single["valid"], single["hits"]
                cn, cv, ch = counts("AUTO")
                rn, rv, rh = counts(fixed)
                require(cn == rn == n
                        and cand_valid == cv and ref_valid == rv
                        and rec["candidate_hits"] == ch
                        and rec["reference_hits"] == rh
                        and rec["candidate_missing"] == cn - cv
                        and rec["reference_missing"] == rn - rv,
                        f"{label}.{name}.{step}.{pop}.margins")


def _verify_risk(entry, label):
    risk = entry.get("risk")
    require(isinstance(risk, dict), f"{label}.risk missing")
    for scope, total in (("overall", core.ROWS),
                         ("slow", core.ROWS // 2), ("fast", core.ROWS // 2)):
        block = risk[scope]
        for kind in ("keep_miss", "route_choice"):
            info = block[kind]
            require(type(info["sparse"]) is bool, f"{label}.risk.sparse")
            tp = info["positive"]
            tn = info["negative"]
            require(type(tp) is int and type(tn) is int
                    and 0 <= tp <= total and 0 <= tn <= total,
                    f"{label}.risk.counts")
            if tp + tn == 0 or tp == 0 or tn == 0:
                require(info["auroc"] is None, f"{label}.risk.auroc_null")
            else:
                require(isinstance(info["auroc"], (int, float))
                        and -1e-12 <= info["auroc"] <= 1 + 1e-12,
                        f"{label}.risk.auroc")
            require(info["sparse"] is (tp < 5 or tn < 5),
                    f"{label}.risk.sparse_flag")
        require(type(block["keep_miss"].get("reject_count")) is int
                and block["keep_miss"]["reject_count"] >= 0,
                f"{label}.risk.reject_count")


def _verify_baselines_block(block, label):
    require(isinstance(block, dict), f"{label}.baselines")
    for key in ("analytic", "pixel", "static"):
        info = block.get(key)
        require(isinstance(info, dict)
                and info.get("total") == core.RULES["readout_total_per_split"]
                and info.get("valid") == core.RULES["readout_total_per_split"]
                and type(info.get("hits")) is int
                and 0 <= info["hits"] <= info["valid"],
                f"{label}.baselines.{key}")
    require(block["analytic"]["hits"] == core.RULES["readout_total_per_split"]
            and block["pixel"]["hits"] == core.RULES["readout_total_per_split"]
            and block["static"]["hits"] == 0
            and block.get("pixel_analytic_max_abs") == 0.0,
            f"{label}.baselines.values")
    return True


def _verify_seed_entry(row, seed):
    label = f"seed{seed}"
    require(row.get("seed") == seed, f"{label}.seed")
    for strategy in core.STRATEGIES:
        _verify_strategy(row, strategy, label)
    _verify_patterns(row, label)
    _verify_comparisons(row, label)
    _verify_risk(row, label)
    patterns = row["h8_patterns"]
    fixed = {arm: row["strategies"][arm]["steps"]["8"]["single"]["overall"]
             for arm in core.ROUTER_ARMS}
    f_arm = core.ROUTER_ARMS[0]
    for arm in core.ROUTER_ARMS[1:]:
        if fixed[arm]["hits"] > fixed[f_arm]["hits"]:
            f_arm = arm
    f_hits = fixed[f_arm]["hits"]
    f_valid = fixed[f_arm]["valid"]
    oracle = sum(patterns["overall"][str(k)] for k in range(1, 8))
    g = oracle - f_hits
    head = row["headroom"]
    require(head.get("F_arm") == f_arm and head.get("F_hits") == f_hits
            and head.get("F_valid") == f_valid and head.get("O") == oracle
            and head.get("G") == g
            and head.get("headroom_ok") is (g >= core.RULES["headroom_min"]),
            f"{label}.headroom")
    auto8 = row["strategies"]["AUTO"]["steps"]["8"]["single"]["overall"]
    require(head.get("AUTO_hits") == auto8["hits"]
            and head.get("AUTO_valid") == auto8["valid"]
            and head.get("AUTO_minus_F") == auto8["hits"] - f_hits
            and head.get("oracle_minus_AUTO") == oracle - auto8["hits"]
            and head.get("AUTO_valid_minus_F") == auto8["valid"] - f_valid,
            f"{label}.headroom.auto")
    main_comp = row["main_comparison"]
    rec = v731.compare_cross(main_comp["cross_table"])
    require(rec["total"] == core.ROWS, f"{label}.main.total")
    for key, value in rec.items():
        require(main_comp[key] == value, f"{label}.main.{key}")
    require(main_comp["F_arm"] == f_arm
            and main_comp["raw_hit_gate"] is (rec["d"] >= core.RULES["main_gain"])
            and main_comp["coverage_sensitive"] is bool(
                rec["d"] >= core.RULES["main_gain"]
                and (rec["c"] < core.RULES["main_gain"]
                     or rec["lower"] < core.RULES["main_gain"])),
            f"{label}.main.flags")
    # main comparison margins
    require(rec["candidate_valid"] == auto8["valid"]
            and rec["candidate_hits"] == auto8["hits"]
            and rec["reference_valid"] == f_valid
            and rec["reference_hits"] == f_hits,
            f"{label}.main.margins")
    prot = row["protection"]
    for scope in ("slow", "fast"):
        ah = row["strategies"]["AUTO"]["steps"]["8"]["single"][scope]
        rh = row["strategies"]["REPLAY"]["steps"]["8"]["single"][scope]
        block = prot["h8"][scope]
        require(block["replay_hits"] == rh["hits"]
                and block["auto_hits"] == ah["hits"]
                and block["hits_drop"] == rh["hits"] - ah["hits"]
                and block["valid_drop"] == rh["valid"] - ah["valid"]
                and block["pass_hits"] is bool(
                    block["hits_drop"] <= core.RULES["protection_max_drop"]
                    and block["valid_drop"] <= core.RULES["protection_max_drop"]),
                f"{label}.protection.h8.{scope}")
    for step in ("6", "7", "8"):
        ap = row["strategies"]["AUTO"]["steps"][step]["S"]
        rp = row["strategies"]["REPLAY"]["steps"][step]["S"]
        block = prot["pair_steps"][step]
        require(block["replay_double"] == rp["double_count"]
                and block["auto_double"] == ap["double_count"]
                and block["double_drop"] == rp["double_count"] - ap["double_count"]
                and block["valid_drop"] == rp["pair_valid"] - ap["pair_valid"]
                and block["pass_all"] is bool(
                    block["double_drop"] <= core.RULES["protection_max_drop"]
                    and block["valid_drop"] <= core.RULES["protection_max_drop"]),
                f"{label}.protection.pair.{step}")
    require(prot.get("max_drop") == core.RULES["protection_max_drop"],
            f"{label}.protection.max_drop")
    ac = row["strategies"]["AUTO"]["continuous"]["pair_S"]["double_count"]
    rc = row["strategies"]["REPLAY"]["continuous"]["pair_S"]["double_count"]
    require(prot["continuous"]["auto"] == ac
            and prot["continuous"]["replay"] == rc
            and prot["continuous"]["drop"] == rc - ac
            and prot["continuous"]["pass_all"] is bool(
                rc - ac <= core.RULES["protection_max_drop"]),
            f"{label}.protection.continuous")
    expected_all = bool(
        all(prot["h8"][s]["pass_hits"] for s in ("slow", "fast"))
        and all(prot["pair_steps"][s]["pass_all"] for s in ("6", "7", "8"))
        and prot["continuous"]["pass_all"])
    require(prot["all"] is expected_all, f"{label}.protection.all")
    safety = row["safety"]
    slow = safety["slow"]
    fast = safety["fast"]
    replay_slow = row["strategies"]["REPLAY"]["steps"]["8"]["single"]["slow"]["hits"]
    auto_slow = row["strategies"]["AUTO"]["steps"]["8"]["single"]["slow"]["hits"]
    replay_fast = row["strategies"]["REPLAY"]["steps"]["8"]["single"]["fast"]["hits"]
    auto_fast = row["strategies"]["AUTO"]["steps"]["8"]["single"]["fast"]["hits"]
    require(slow["safety1"] is bool(
                slow["auto_rescued"] >= core.RULES["safety_repair_min"])
            and slow["safety2"] is bool(
                slow["replay_hit_auto_miss"] <= slow["auto_hit_replay_miss"])
            and 0 <= slow["auto_rescued"] <= slow["keep_hit_replay_miss"]
            and slow["auto_rescued_half_only"] <= slow["both_fail_half_only"]
            and slow["replay_hits"] == replay_slow
            and slow["auto_hits"] == auto_slow
            and slow["replay_loss"] == replay_slow - auto_slow
            and fast["replay_hits"] == replay_fast
            and fast["auto_hits"] == auto_fast
            and fast["replay_loss"] == replay_fast - auto_fast
            and safety["h8_loss_ge7"] is bool(
                slow["replay_loss"] >= core.RULES["h8_loss_flag"]
                or fast["replay_loss"] >= core.RULES["h8_loss_flag"])
            and safety["h8_loss_ge7_slow"] is bool(
                slow["replay_loss"] >= core.RULES["h8_loss_flag"])
            and safety["h8_loss_ge7_fast"] is bool(
                fast["replay_loss"] >= core.RULES["h8_loss_flag"]),
            f"{label}.safety")
    actions = row["action_counts"]
    for mode in ("AUTO", "ablation_01", "ablation_23", "ablation_45"):
        counts = actions[mode]
        require(set(counts) == set(core.ROUTER_ARMS)
                and all(type(v) is int and v >= 0 for v in counts.values())
                and sum(counts.values()) == core.ROWS,
                f"{label}.actions.{mode}")
    matched = row.get("matched_random")
    fixed_h8 = {
        arm: row["strategies"][arm]["steps"]["8"]["single"]["overall"]["hits"]
        for arm in core.ROUTER_ARMS
    }
    expected_matched = sum(
        actions["AUTO"][arm] * fixed_h8[arm] / core.ROWS
        for arm in core.ROUTER_ARMS)
    require(isinstance(matched, dict)
            and matched.get("offline_only") is True
            and matched.get("applies_to_single_rows_only") is True
            and matched.get("pair_expected") is False
            and matched.get("used_in_decision") is False
            and matched.get("action_counts") == actions["AUTO"]
            and matched.get("fixed_arm_h8_hits") == fixed_h8
            and abs(matched.get("expected_hits", -1) - expected_matched) <= 1e-9
            and set(matched.get("per_arm_expected", {})) == set(core.ROUTER_ARMS)
            and all(abs(matched["per_arm_expected"][arm]
                        - actions["AUTO"][arm] * fixed_h8[arm] / core.ROWS)
                    <= 1e-9 for arm in core.ROUTER_ARMS),
            f"{label}.matched_random")
    for mode in ("ablation_01", "ablation_23", "ablation_45"):
        ab = row["ablations"][mode]
        require(ab["action_counts"] == actions[mode],
                f"{label}.ablations.{mode}.counts")
        for scope, total in (("overall", core.ROWS),
                             ("slow", core.ROWS // 2),
                             ("fast", core.ROWS // 2)):
            require(type(ab["h8_hits"][scope]) is int
                    and type(ab["h8_valid"][scope]) is int
                    and 0 <= ab["h8_hits"][scope]
                    <= ab["h8_valid"][scope] <= total,
                    f"{label}.ablations.{mode}.{scope}")
        require(ab["h8_hits"]["overall"]
                == ab["h8_hits"]["slow"] + ab["h8_hits"]["fast"]
                and ab["h8_valid"]["overall"]
                == ab["h8_valid"]["slow"] + ab["h8_valid"]["fast"],
                f"{label}.ablations.{mode}.sum")
    fixed = row["ablations"]["cal_fixed"]
    fixed_arm = fixed["cal_fixed_arm"]
    require(fixed_arm in core.ROUTER_ARMS
            and fixed["action_counts"][fixed_arm] == core.ROWS
            and all(v == 0 for a, v in fixed["action_counts"].items()
                    if a != fixed_arm),
            f"{label}.ablations.cal_fixed")
    # loss-source and H5 strata are aggregate, bounded counts
    for scope in ("overall", "slow", "fast"):
        ls = row["loss_source"][scope]
        total = core.ROWS if scope == "overall" else core.ROWS // 2
        for key, value in ls.items():
            require(type(value) is int and 0 <= value <= total,
                    f"{label}.loss_source.{scope}.{key}")
        require(ls["auto_kept_keep_wins"] <= ls["keep_hit_replay_miss"]
                and ls["auto_preserved_replay_gains"]
                <= ls["replay_hit_keep_miss"]
                and ls["auto_rescued_half_only"] <= ls["both_fail_half_only"],
                f"{label}.loss_source.bounds.{scope}")
        strat = row["h5_stratification"]["scopes"][scope]
        require(row["h5_stratification"]["post_hoc_only"] is True
                and row["h5_stratification"]["used_in_decision"] is False
                and strat["h5_hit"]["n"] + strat["h5_miss"]["n"] == total,
                f"{label}.h5_strat")
        for group in ("h5_hit", "h5_miss"):
            n_group = strat[group]["n"]
            require(isinstance(strat[group].get("H8"), dict)
                    and set(strat[group]["H8"])
                    == set(core.STRATEGIES)
                    and all(type(v) is int and 0 <= v <= n_group
                            for v in strat[group]["H8"].values()),
                    f"{label}.h5_strat.{scope}.{group}")
    checks = row.get("checks")
    require(isinstance(checks, dict)
            and checks.get("action_replayed") is True
            and checks.get("restore_equal_keep") is True
            and checks.get("independent_suffix_equal") is True
            and checks.get("restore_max_abs") == 0.0
            and checks.get("independent_suffix_max_abs") == 0.0,
            f"{label}.checks")
    readout = row["readout"]
    for split in core.SPLITS:
        block = readout[split]
        require(block["total"] == core.RULES["readout_total_per_split"]
                and 0 <= block["valid"] <= block["total"]
                and 0 <= block["hits"] <= block["valid"]
                and block["all_valid"] is (block["valid"] == block["total"])
                and block["all_hit"] is (block["hits"] == block["total"])
                and block["ok"] is (block["all_valid"] and block["all_hit"]),
                f"{label}.readout.{split}")
    return True


def _verify_decision(decision, per_seed):
    recomputed = core.decide_utility(per_seed)
    require(decision == recomputed, "decision recomputation mismatch")
    return recomputed


def verify(out_dir, pin, manifest_pin):
    require(isinstance(out_dir, Path) and out_dir.is_dir()
            and not out_dir.is_symlink(), "missing output directory")
    cfg = _read_lock(out_dir / "protocol.json", pin)
    manifest = _read_lock(out_dir / "manifest.json", manifest_pin)
    require(manifest.get("version") == VERSION
            and manifest.get("protocol_pin") == pin
            and manifest.get("files", {}).get("protocol.json") == pin
            and manifest.get("old_v730_protocol_sha256") == core.OLD_V730_PROTOCOL_SHA256
            and manifest.get("old_v730_summary_sha256") == core.OLD_V730_SUMMARY_SHA256
            and manifest.get("old_v730_manifest_sha256") == core.OLD_V730_MANIFEST_SHA256
            and manifest.get("old_v730_verification_sha256") == core.OLD_V730_VERIFICATION_SHA256
            and manifest.get("old_v731_summary_sha256") == core.OLD_V731_SUMMARY_SHA256
            and manifest.get("old_v732_summary_sha256") == core.OLD_V732_SUMMARY_SHA256
            and manifest.get("old_v732_verification_sha256") == core.OLD_V732_VERIFICATION_SHA256,
            "manifest protocol/old anchor chain mismatch")
    require(set(manifest.get("files", {}))
            == {"protocol.json", "calibration.json", "actions.json",
                "summary.json"}, "manifest file inventory")
    cal = _read_lock(out_dir / "calibration.json",
                     manifest["files"]["calibration.json"])
    actions = _read_lock(out_dir / "actions.json",
                         manifest["files"]["actions.json"])
    summary = _read_lock(out_dir / "summary.json",
                         manifest["files"]["summary.json"])
    require(cal.get("version") == VERSION
            and cal.get("protocol_pin") == pin
            and cal.get("calibration_tables_sha256")
            == manifest["calibration_tables_sha256"]
            and actions.get("version") == VERSION
            and actions.get("protocol_pin") == pin
            and actions.get("calibration_pin")
            == manifest["calibration_pin"]
            and actions.get("calibration_tables_sha256")
            == cal["calibration_tables_sha256"]
            and actions.get("actions_local_sha256")
            == manifest["actions_local_sha256"],
            "calibration/action summary chain mismatch")
    require(summary.get("version") == VERSION
            and summary.get("commit") == cfg.get("commit")
            and summary.get("base") == BASE
            and summary.get("protocol_pin") == pin
            and summary.get("calibration_pin") == manifest["calibration_pin"]
            and summary.get("calibration_tables_sha256")
            == cal["calibration_tables_sha256"]
            and summary.get("action_pin") == manifest["action_pin"]
            and summary.get("actions_local_sha256")
            == actions["actions_local_sha256"]
            and summary.get("rules") == cfg["rules"]
            and summary.get("switches") == cfg["switches"]
            and summary.get("policy") == cfg["policy"]
            and summary.get("fixture") == cfg["fixture"]
            and summary.get("environment") == cfg.get("environment")
            and summary.get("baselines", {}).get("CAL") == cal.get("cal_baselines")
            and _verify_baselines_block(summary.get("baselines", {}).get("CAL"),
                                        "summary.CAL")
            and _verify_baselines_block(summary.get("baselines", {}).get("EVAL"),
                                        "summary.EVAL")
            and summary.get("old_v732_history") == cfg["old_v732_history"]
            and summary.get("old_v730") == cfg["old_v730"]
            and summary.get("old_v731") == cfg["old_v731"]
            and summary.get("old_v723") == cfg["old_v723"]
            and manifest.get("old_v723_summary_sha256")
            == cfg.get("old_v723", {}).get("summary_sha256")
            and manifest.get("old_v723_binding_pin")
            == cfg.get("old_v723", {}).get("binding_sha256")
            and manifest.get("old_v723_analysis_sha256")
            == cfg.get("old_v723", {}).get("analysis_sha256"),
            "summary lock chain mismatch")
    # Historical anchors and zero-update / two-version conclusions.
    hist = cfg.get("old_v732_history", {})
    require(hist.get("summary_sha256") == core.OLD_V732_SUMMARY_SHA256
            and hist.get("verification_sha256") == core.OLD_V732_VERIFICATION_SHA256
            and hist.get("commit") == core.OLD_V732_COMMIT
            and hist.get("r1_decision_label") == "unresolved"
            and hist.get("r2_decision_label") == "unresolved_r2"
            and hist.get("F") == core.OLD_V732_F
            and hist.get("keep_replay_union") == core.OLD_V732_KEEP_REPLAY_UNION
            and hist.get("headroom_lower") == core.OLD_V732_HEADROOM_LOWER
            and summary.get("optimizer_updates") == 0
            and summary.get("scoring_optimizer_updates") == 0
            and summary.get("training_permission") is False,
            "historical anchors or zero-update flags invalid")
    require(set(cal.get("seeds", {})) == {str(s) for s in core.SEEDS}
            and set(actions.get("seeds", {})) == {str(s) for s in core.SEEDS}
            and set(summary.get("per_seed", {})) == {str(s) for s in core.SEEDS},
            "seed inventory mismatch")
    for seed in core.SEEDS:
        cal_seed = cal["seeds"][str(seed)]
        act_seed = actions["seeds"][str(seed)]
        row = summary["per_seed"][str(seed)]
        cal_hits = cal_seed.get("cal_h8_arm_hits")
        require(cal_seed.get("seed") == seed
                and cal_seed.get("row_count") == core.ROWS
                and cal_seed.get("feature_type") == "float64"
                and cal_seed.get("feature_names") == list(core.FEATURE_NAMES)
                and cal_seed.get("arm_order") == list(core.ROUTER_ARMS)
                and isinstance(cal_seed.get("table_digest"), str)
                and len(cal_seed["table_digest"]) == 64
                and isinstance(cal_seed.get("table_digests"), str)
                and len(cal_seed["table_digests"]) == 64
                and isinstance(cal_hits, dict)
                and set(cal_hits) == set(core.ROUTER_ARMS)
                and all(type(cal_hits[a]) is int
                        and 0 <= cal_hits[a] <= core.ROWS
                        for a in core.ROUTER_ARMS)
                and cal_seed.get("cal_fixed_arm") in core.ROUTER_ARMS
                and act_seed.get("table_digest") == cal_seed.get("table_digest")
                and row["ablations"]["cal_fixed"]["cal_fixed_arm"]
                == cal_seed.get("cal_fixed_arm"),
                f"calibration/action seed metadata mismatch seed {seed}")
        best = core.ROUTER_ARMS[0]
        for arm in core.ROUTER_ARMS[1:]:
            if cal_hits[arm] > cal_hits[best]:
                best = arm
        require(best == cal_seed["cal_fixed_arm"],
                f"calibration fixed arm selection mismatch seed {seed}")
        require(act_seed.get("seed") == seed
                and act_seed.get("row_count") == core.ROWS
                and isinstance(act_seed.get("rows_sha256"), str)
                and len(act_seed["rows_sha256"]) == 64
                and act_seed.get("action_counts") == row["action_counts"],
                f"action summary counts mismatch seed {seed}")
        _verify_seed_entry(row, seed)
        # recompute fixed/derived flags against summary decision details
    top_checks = summary.get("checks")
    require(isinstance(top_checks, dict)
            and top_checks.get("action_check_all") is True
            and top_checks.get("restore_equal_keep_all") is True
            and top_checks.get("independent_suffix_equal_all") is True,
            "summary top-level checks")
    recomputed = _verify_decision(summary["decision"], summary["per_seed"])
    # Verify decision cross-links to per-seed aggregate facts.
    require(summary["decision"]["training_permission"] is False,
            "training permission must be false")
    json.dumps(summary, allow_nan=False)
    _claim(out_dir, "verify", pin)
    verification = dict(
        version=VERSION, protocol_pin=pin, manifest_pin=manifest_pin,
        summary_pin=manifest["files"]["summary.json"],
        calibration_pin=manifest["calibration_pin"],
        action_pin=manifest["action_pin"],
        calibration_tables_sha256=manifest["calibration_tables_sha256"],
        actions_local_sha256=manifest["actions_local_sha256"],
        verified=True, recomputed_decision=summary["decision"],
        optimizer_updates=0, inference_repeated=False,
        old_archive_reads=0,
    )
    verification_pin = _write_new_json(out_dir / "verification.json", verification)
    _write_new_pin(out_dir / "verification.sha256", verification_pin)
    return dict(
        verified=True, verification_pin=verification_pin,
        protocol_pin=pin, manifest_pin=manifest_pin,
        summary_pin=manifest["files"]["summary.json"],
        decision=dict(
            decision_label=summary["decision"]["decision_label"],
            utility_supported=summary["decision"]["utility_supported"],
            follow_up=summary["decision"]["follow_up"],
            reduced_harm_and_net_utility=summary["decision"][
                "reduced_harm_and_net_utility"],
            fixed_better=summary["decision"]["fixed_better"],
            insufficient_headroom=summary["decision"]["insufficient_headroom"],
            main_support_seeds=summary["decision"]["main_support_seeds"],
            followup_seeds=summary["decision"]["followup_seeds"],
            claim_seeds=summary["decision"]["claim_seeds"],
            readout_unresolved=summary["decision"]["readout_unresolved"],
            training_permission=False),
        optimizer_updates=0, inference_repeated=False)


# ---------------------------------------------------------------------------
# Public self-test / preflight


def _slice_base(base, indices):
    idx = torch.tensor(list(indices), dtype=torch.long)
    pos = {int(old): new for new, old in enumerate(indices)}
    pairs = [(pos[l], pos[r]) for l, r in base["pairs_S"]
             if l in pos and r in pos]
    return dict(
        split=base["split"], n=len(indices),
        center=base["center"][idx], velocity=base["velocity"][idx],
        speed=base["speed"][idx], slow=base["slow"][idx],
        targets=[t[idx] for t in base["targets"]],
        pairs_S=pairs,
    )


def _small_feature_check(model, probe, hist_images, device, batch_size=None):
    size = core.BATCH if batch_size is None else int(batch_size)
    enc = core.encode_history(model, hist_images, device, size)
    energy = core.readout.template_energy(probe)
    feats = []
    for start in range(0, enc.shape[0], size):
        end = min(start + size, enc.shape[0])
        prefix = v732.prefix_rollout(model, enc[start:end].to(device))
        feats.extend(core.signals(prefix, probe, energy).tolist())
    return feats


def preflight(device):
    require(device in ("cpu", "cuda"), "bad device")
    env = fast.configure_fast(device, cpu_threads=1, batch_size=core.BATCH)
    audits = {split: core.fixture_audit(split) for split in core.SPLITS}
    baselines = {split: core.verify_baselines(split) for split in core.SPLITS}
    synthetic = core.synthetic_checks()
    reach = synthetic["reachability"]
    seen = {}
    for path in d723.family(*d723.ANCHORS[4]):
        seen.setdefault(path[4], path)
    cal_paths = list(seen.values())
    model_cpu = train723.engine.fresh(7).eval().requires_grad_(False)
    probe_cpu = old_score.calibrate(model_cpu, cal_paths)
    model_cpu.eval().requires_grad_(False)
    hist_eval = core.fixture_history_images("EVAL")[:40]
    # Public CPU/CUDA small action/valid-coordinate check on fixed table.
    table_artifact = core.build_seed_tables(
        1,
        [[0.01 * i, 0.02 * (i % 7), 0.03 * (i % 5), 0.04 * (i % 3),
          0.05 * (i % 11), -0.06 * (i % 13)] for i in range(core.ROWS)],
        [[1 if (i + a) % 3 == 0 else 0 for a in range(3)]
         for i in range(core.ROWS)],
    )
    feats_cpu = _small_feature_check(model_cpu, probe_cpu, hist_eval, "cpu")
    feats_cpu_cross = _small_feature_check(
        model_cpu, probe_cpu, hist_eval, "cpu", batch_size=40)
    cross_batch_max = max(
        abs(a - b) for x, y in zip(feats_cpu, feats_cpu_cross)
        for a, b in zip(x, y))
    rows_cpu = [core.decide_row(table_artifact["tables"], f)
                for f in feats_cpu]
    actions_cpu = [r["AUTO"] for r in rows_cpu]
    # Valid-coordinate small CPU check for KEEP H8 on 40 rows.
    base_eval = core.make_base("EVAL")
    base_small = _slice_base(base_eval, range(40))
    enc_cpu = core.encode_history(model_cpu, hist_eval, "cpu", core.BATCH)
    energy_cpu = core.readout.template_energy(probe_cpu)
    with torch.inference_mode():
        prefix = v732.prefix_rollout(model_cpu, enc_cpu.to("cpu"))
        buffer = torch.stack([enc_cpu[:, 5]]
                             + [prefix["preds"][:, i] for i in range(5)], 1)
        keep_m5 = v732.arm_m5(model_cpu, "KEEP", prefix, buffer)
        keep_suffix = v732.arm_suffix(model_cpu, buffer[:, -1], keep_m5)
        keep_dec = v732._decode_batch(
            base_small, 0, 40, probe_cpu, energy_cpu,
            keep_suffix["preds"], offset=core.H6_INDEX)
    valid_cpu = keep_dec["valid"]
    hits_cpu = keep_dec["hits"]
    xy_cpu = keep_dec["xy"]
    checks = dict(
        device=device, optimizer_updates=0, archive_reads=0,
        fixture_audits_true=True,
        baselines={split: bool(baselines[split]["pixel_analytic_max_abs"] == 0.0
                                and baselines[split]["static"]["hits"] == 0)
                   for split in core.SPLITS},
        reachability_construction=True,
        reachability_label=reach["decision_label"],
        reachability_G=reach["per_seed_G"],
        synthetic_boundaries=True,
        router_checks=True,
        cpu_cuda_checked=False, cpu_cuda_equal=None,
        cpu_cuda_action_equal=None,
        cpu_cuda_valid_coord_max_abs=None,
        cuda_repeat_equal=False,
        cross_batch_max_abs=cross_batch_max,
    )
    smoke = dict(rows=40, actions_cpu=actions_cpu[:10])
    if device == "cuda":
        model_dev = deepcopy(model_cpu).to("cuda").eval().requires_grad_(False)
        probe_dev = tuple(t.to("cuda") for t in probe_cpu)
        hist_dev = hist_eval.to("cuda")
        feats_dev = _small_feature_check(model_dev, probe_dev, hist_eval, "cuda")
        rows_dev = [core.decide_row(table_artifact["tables"], f)
                    for f in feats_dev]
        actions_dev = [r["AUTO"] for r in rows_dev]
        require(actions_dev == actions_cpu, "CPU/CUDA action mismatch")
        # Repeat device pass exactness.
        feats_dev2 = _small_feature_check(model_dev, probe_dev, hist_eval, "cuda")
        require(feats_dev2 == feats_dev, "CUDA repeat feature mismatch")
        enc_dev = core.encode_history(model_dev, hist_eval, "cuda", core.BATCH)
        enc_dev_gpu = enc_dev.to("cuda")
        energy_dev = core.readout.template_energy(probe_dev)
        with torch.inference_mode():
            prefix_d = v732.prefix_rollout(model_dev, enc_dev_gpu)
            buffer_d = torch.stack([enc_dev_gpu[:, 5]]
                                   + [prefix_d["preds"][:, i] for i in range(5)], 1)
            keep_m5_d = v732.arm_m5(model_dev, "KEEP", prefix_d, buffer_d)
            keep_suf_d = v732.arm_suffix(model_dev, buffer_d[:, -1], keep_m5_d)
            keep_dev = v732._decode_batch(
                base_small, 0, 40, probe_dev, energy_dev,
                keep_suf_d["preds"], offset=core.H6_INDEX)
            keep_dev2 = v732._decode_batch(
                base_small, 0, 40, probe_dev, energy_dev,
                keep_suf_d["preds"], offset=core.H6_INDEX)
        require(torch.equal(keep_dev["valid"], keep_dev2["valid"])
                and torch.equal(keep_dev["hits"], keep_dev2["hits"])
                and torch.equal(keep_dev["xy"][keep_dev["valid"]],
                                keep_dev2["xy"][keep_dev2["valid"]]),
                "CUDA repeat decode mismatch")
        require(torch.equal(valid_cpu, keep_dev["valid"])
                and torch.equal(hits_cpu, keep_dev["hits"]),
                "CPU/CUDA discrete mismatch")
        both = valid_cpu & keep_dev["valid"]
        coord_err = (float((xy_cpu[both] - keep_dev["xy"][both]).abs().max())
                     if bool(both.any()) else 0.0)
        require(coord_err <= 1e-6, "CPU/CUDA valid coordinate mismatch")
        feats_dev_cross = _small_feature_check(
            model_dev, probe_dev, hist_eval, "cuda", batch_size=40)
        cross_dev = max(
            abs(a - b) for x, y in zip(feats_dev, feats_dev_cross)
            for a, b in zip(x, y))
        checks.update(
            cpu_cuda_checked=True, cpu_cuda_equal=True,
            cpu_cuda_action_equal=True,
            cpu_cuda_valid_coord_max_abs=coord_err,
            cuda_repeat_equal=True,
            cross_batch_max_abs=max(cross_batch_max, cross_dev),
        )
        smoke.update(cuda_actions=actions_dev[:10],
                     cpu_cuda_coord_max_abs_error=coord_err)
    return dict(
        environment=env, checks=checks, fixture_audits=audits,
        baselines=baselines, synthetic=synthetic, reachability=reach,
        smoke=smoke, archive_reads=0, optimizer_updates=0,
    )


def self_test():
    pre = preflight("cpu")
    return dict(
        environment=pre["environment"], checks=pre["checks"],
        fixture_audits=pre["fixture_audits"], baselines=pre["baselines"],
        synthetic=pre["synthetic"], reachability=pre["reachability"],
        smoke=pre["smoke"], archive_reads=0, optimizer_updates=0,
        formal_split_drawn=False,
    )


def main(argv=None):
    parser = argparse.ArgumentParser(prog="motion_v733_run")
    sub = parser.add_subparsers(dest="stage", required=True)
    sub.add_parser("self-test")
    p = sub.add_parser("preflight")
    p.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    p = sub.add_parser("lock")
    p.add_argument("--v730-root", type=Path, required=True)
    p.add_argument("--v723-root", type=Path, required=True)
    p.add_argument("--v732-summary", type=Path, required=True)
    p.add_argument("--v732-verification", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--device", choices=("cpu", "cuda"), default="cuda")
    for name in ("calibrate-router", "decide", "evaluate"):
        p = sub.add_parser(name)
        p.add_argument("--v730-root", type=Path, required=True)
        p.add_argument("--v723-root", type=Path, required=True)
        p.add_argument("--v732-summary", type=Path, required=True)
        p.add_argument("--v732-verification", type=Path, required=True)
        p.add_argument("--out", type=Path, required=True)
        p.add_argument("--pin", required=True)
        if name in ("decide", "evaluate"):
            p.add_argument("--calibration-pin", required=True)
        if name == "evaluate":
            p.add_argument("--action-pin", required=True)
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
        result = lock(args.v730_root, args.v723_root, args.v732_summary,
                      args.v732_verification, args.out, args.device)
    elif args.stage == "calibrate-router":
        result = calibrate_router(
            args.v730_root, args.v723_root, args.v732_summary,
            args.v732_verification, args.out, args.pin, args.device)
    elif args.stage == "decide":
        result = decide(
            args.v730_root, args.v723_root, args.v732_summary,
            args.v732_verification, args.out, args.pin,
            args.calibration_pin, args.device)
    elif args.stage == "evaluate":
        result = evaluate(
            args.v730_root, args.v723_root, args.v732_summary,
            args.v732_verification, args.out, args.pin,
            args.calibration_pin, args.action_pin, args.device)
    else:
        result = verify(args.out, args.pin, args.manifest_pin)
    print(json.dumps(result, allow_nan=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
