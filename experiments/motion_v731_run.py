# SPDX-FileCopyrightText: 2026 ljm-233
# SPDX-License-Identifier: AGPL-3.0-only
"""V7.3.1 staged runner: self-test -> preflight -> lock -> diagnose -> verify."""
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
from experiments import motion_v730 as v730
from experiments import motion_v731 as core
from experiments import two_frame_motion as v1
from experiments.motion_v2_data import require

REPO = Path(__file__).resolve().parents[1]
VERSION = core.VERSION
BASE = core.BASE
TARGET_BRANCH = core.TARGET_BRANCH
A_NAMES = tuple(f"{seed}-A.pt" for seed in core.SEEDS)


def _git(*args):
    return subprocess.check_output(["git", *args], cwd=REPO, text=True)


def _json_bytes(obj):
    return (json.dumps(obj, indent=2, allow_nan=False) + "\n").encode()


def protocol():
    head = _git("rev-parse", "HEAD").strip()
    status = _git("status", "--porcelain")
    audit = core.fixture_audit()
    core.validate_old_bridge_sequence(core.old_bridge_sequences())
    cfg = dict(
        version=VERSION,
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
        old_v723=dict(version=core.OLD_V723_VERSION),
        fixture=dict(
            audit=audit,
            pairs_S=[[2 * i, 2 * i + 1] for i in range(core.PAIRS)],
            old_bridge=dict(
                sequence_sha256=core.EXPECTED_V730_FULL_HASH,
                slices={k: dict(history_start=v["history"].start,
                                history_stop=v["history"].stop,
                                targets_start=v["targets"].start,
                                targets_stop=v["targets"].stop,
                                endpoint=v["endpoint"])
                        for k, v in core.OLD_BRIDGE_SLICES.items()},
            ),
        ),
        rules=core.RULES,
        seeds=list(core.SEEDS),
        arms=list(core.ARMS),
        groups=list(core.GROUPS),
        lengths=dict(core.LENGTHS),
        batch=core.BATCH,
        tail_batch=core.TAIL_BATCH,
        readout="template_energy",
        switches=dict(
            precision="fp32", deterministic=True, tf32=False, amp=False,
            stage_order=["self-test", "preflight", "lock", "diagnose", "verify"],
            old_bridge_order=["X", "Z", "Y"],
            groups=list(core.GROUPS),
        ),
        sources={},
        source_files={},
    )
    import experiments.motion_v731 as mod_core
    import experiments.motion_v731_run as mod_run
    modules = (mod_core, mod_run, v730, d723, old_score, train723, fast, v1)
    for module in modules:
        cfg["sources"][module.__name__] = v1.digest(Path(module.__file__))
    closure = sorted(REPO.glob("experiments/*.py"))
    extra = REPO / "tests" / "test_shared_visual_v731.py"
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


def _read_json(path):
    require(path.is_file() and not path.is_symlink(), f"missing {path.name}")
    return json.loads(path.read_text())


def verify_v730_output(root):
    require(isinstance(root, Path) and root.is_dir() and not root.is_symlink(),
            "invalid V7.3.0 output root")
    files = ("protocol.json", "summary.json", "manifest.json", "verification.json")
    paths = {name: root / name for name in files}
    expected = {
        "protocol.json": core.OLD_V730_PROTOCOL_SHA256,
        "summary.json": core.OLD_V730_SUMMARY_SHA256,
        "manifest.json": core.OLD_V730_MANIFEST_SHA256,
        "verification.json": core.OLD_V730_VERIFICATION_SHA256,
    }
    for name in files:
        require(paths[name].is_file() and not paths[name].is_symlink(),
                f"missing V7.3.0 {name}")
        require(v1.digest(paths[name]) == expected[name],
                f"V7.3.0 {name} SHA mismatch")
    protocol = _read_json(paths["protocol.json"])
    summary = _read_json(paths["summary.json"])
    manifest = _read_json(paths["manifest.json"])
    verification = _read_json(paths["verification.json"])
    ppin = expected["protocol.json"]
    spin = expected["summary.json"]
    mpin = expected["manifest.json"]
    vpin = expected["verification.json"]
    require(manifest.get("version") == core.OLD_V730_VERSION
            and manifest.get("protocol_pin") == ppin
            and manifest.get("files") == {"summary.json": spin, "protocol.json": ppin},
            "V7.3.0 manifest chain mismatch")
    require(protocol.get("version") == core.OLD_V730_VERSION
            and protocol.get("base") == core.OLD_V730_BASE
            and protocol.get("commit") == core.OLD_V730_COMMIT,
            "V7.3.0 protocol identity changed")
    require(summary.get("version") == core.OLD_V730_VERSION
            and summary.get("base") == core.OLD_V730_BASE
            and summary.get("commit") == core.OLD_V730_COMMIT
            and summary.get("protocol_pin") == ppin,
            "V7.3.0 summary identity changed")
    require(verification.get("version") == core.OLD_V730_VERSION
            and verification.get("protocol_pin") == ppin
            and verification.get("manifest_pin") == mpin
            and verification.get("summary_pin") == spin
            and verification.get("verified") is True
            and verification.get("optimizer_updates") == 0
            and verification.get("inference_repeated") is False
            and verification.get("old_archive_reads") == 0
            and verification.get("recomputed_decision") == summary.get("decision"),
            "V7.3.0 verification chain mismatch")
    decision = summary.get("decision")
    require(isinstance(decision, dict)
            and decision.get("primary_route") == core.OLD_V730_DECISION
            and decision.get("training_permission") is False
            and "RU_extra" in decision.get("primary_supported_labels", []),
            "V7.3.0 decision route changed")
    primary = decision.get("primary_result", {})
    support = primary.get("support", {}).get("RU_extra", {})
    sustained = primary.get("sustained_to_h8", {}).get("RU_extra", {})
    require(support.get("count") == core.RULES["v730_ru_support"]
            and support.get("supported") is True
            and sustained.get("sustained") is False
            and len(sustained.get("sustain_seeds", []))
            == core.RULES["v730_h8_sustained_seeds"],
            "V7.3.0 H6/H8 decision details changed")
    old = summary.get("old_v723")
    require(isinstance(old, dict), "V7.3.0 old_v723 map missing")
    require(isinstance(old.get("checkpoint_sha256"), dict)
            and isinstance(old.get("probe_sha256"), dict)
            and all(name in old["checkpoint_sha256"]
                    and name in old["probe_sha256"]
                    and isinstance(old["checkpoint_sha256"][name], str)
                    and len(old["checkpoint_sha256"][name]) == 64
                    and isinstance(old["probe_sha256"][name], str)
                    and len(old["probe_sha256"][name]) == 64
                    for name in A_NAMES),
            "V7.3.0 old_v723 A weight/probe maps missing")
    return dict(protocol=protocol, summary=summary, manifest=manifest,
                verification=verification, protocol_pin=ppin,
                summary_sha256=spin, manifest_sha256=mpin,
                verification_sha256=vpin)


def verify_v723_a_files(root, v730_ctx):
    require(isinstance(root, Path) and root.is_dir() and not root.is_symlink(),
            "invalid V7.2.3 archive root")
    old = v730_ctx["summary"]["old_v723"]
    for key in ("version", "summary_sha256", "binding_sha256", "plan_pin",
                "frozen_sha256", "calibration_sha256", "analysis_sha256"):
        require(key in old, f"V7.3.0 old_v723 missing {key}")
    require(old["version"] == core.OLD_V723_VERSION, "old V7.2.3 version changed")
    checkpoint = {}
    probe = {}
    for name in A_NAMES:
        for subdir, source, target in (
                ("train", old["checkpoint_sha256"], checkpoint),
                ("probes", old["probe_sha256"], probe)):
            path = root / subdir / name
            require(path.is_file() and not path.is_symlink(),
                    f"missing V7.2.3 {subdir}/{name}")
            require(v1.digest(path) == source[name],
                    f"V7.2.3 {subdir}/{name} SHA mismatch")
            target[name] = source[name]
    return dict(
        version=core.OLD_V723_VERSION,
        summary_sha256=old["summary_sha256"],
        binding_sha256=old["binding_sha256"],
        plan_pin=old["plan_pin"],
        frozen_sha256=old["frozen_sha256"],
        calibration_sha256=old["calibration_sha256"],
        analysis_sha256=old["analysis_sha256"],
        checkpoint_sha256=checkpoint,
        probe_sha256=probe,
    )


def _load_safe_state(path):
    state = torch.load(path, map_location="cpu", weights_only=True)
    require(isinstance(state, dict) and state, "checkpoint is not a state dict")
    require(all(torch.is_tensor(v) and (not v.is_floating_point()
                                       or bool(torch.isfinite(v).all()))
                for v in state.values()), "nonfinite checkpoint")
    return state


def _load_safe_probe(path):
    probe = torch.load(path, map_location="cpu", weights_only=True)
    require(isinstance(probe, (tuple, list)) and len(probe) == 2
            and all(torch.is_tensor(t) for t in probe), "probe shape changed")
    require(all(bool(torch.isfinite(t).all()) for t in probe), "nonfinite probe")
    return probe


def _load_model(root, name, expected_sha, device):
    path = root / "train" / name
    require(path.is_file() and not path.is_symlink()
            and v1.digest(path) == expected_sha, f"checkpoint changed {name}")
    state = _load_safe_state(path)
    model = train723.f6.v1.SpatialWorldModel()
    model.load_state_dict(state)
    model.eval().requires_grad_(False)
    require(all(bool(torch.isfinite(p).all()) for p in model.parameters()),
            "nonfinite model")
    return model.to(device)


def _load_probe(root, name, expected_sha, device):
    path = root / "probes" / name
    require(path.is_file() and not path.is_symlink()
            and v1.digest(path) == expected_sha, f"probe changed {name}")
    probe = _load_safe_probe(path)
    return tuple(t.to(device) for t in probe)


def _sync(device):
    if device == "cuda":
        torch.cuda.synchronize()


def _env_matches(a, b):
    return isinstance(a, dict) and set(a) == set(b) and all(
        a.get(k) == b.get(k) for k in set(a) | set(b))


def _compare_eval_arrays(left, right, label, require_coord_equal=True):
    max_err = 0.0
    for group in core.GROUPS:
        a = left["arrays"][group]
        b = right["arrays"][group]
        require(torch.equal(a["valid"], b["valid"]), f"{label}.{group}.valid")
        require(torch.equal(a["hits"], b["hits"]), f"{label}.{group}.hits")
        for k in old_score.REJECT_KEYS:
            require(torch.equal(a["reject"][k], b["reject"][k]),
                    f"{label}.{group}.reject.{k}")
        both = a["valid"] & b["valid"]
        if bool(both.any()):
            err = float((a["xy"][both] - b["xy"][both]).abs().max())
            max_err = max(max_err, err)
            require(torch.isfinite(torch.tensor(err)),
                    f"{label}.{group}.nonfinite coordinate error")
    require(left["real_readout"] == right["real_readout"],
            f"{label}.real_readout")
    if require_coord_equal:
        require(max_err == 0.0, f"{label}.coordinate mismatch")
    return max_err


def _compare_real_readout_only(left, right, label):
    require(left["real_readout"] == right["real_readout"], f"{label}.readout")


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
    return dict(protocol_pin=pin,
                old_v730_protocol_sha256=v730_ctx["protocol_pin"],
                old_v730_summary_sha256=v730_ctx["summary_sha256"],
                old_v723_summary_sha256=old_v723["summary_sha256"],
                old_v723_binding_pin=old_v723["binding_sha256"],
                checkpoint_sha256=old_v723["checkpoint_sha256"],
                probe_sha256=old_v723["probe_sha256"],
                environment=env, optimizer_updates=0)


def _verify_old_inputs(cfg, v730_root, v723_root):
    v730_ctx = verify_v730_output(v730_root)
    old_v723 = verify_v723_a_files(v723_root, v730_ctx)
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
    new_base = core.make_base()
    new_images = core.fixture_images()
    audit = core.fixture_audit()
    require(cfg.get("fixture", {}).get("audit") == audit,
            "fixture audit changed")
    baselines = core.verify_baselines(new_base, new_images)
    old_seq = core.old_bridge_sequences()
    core.validate_old_bridge_sequence(old_seq)
    old_images = core.old_bridge_images()
    old_bases = {which: core.old_bridge_base(which, old_seq)
                 for which in ("X", "Y", "Z")}
    fixture_wall = perf_counter() - fixture_start
    _claim(out_dir, "diagnose", pin)
    sync_count = 0
    def sync():
        nonlocal sync_count
        sync_count += 1
        _sync(device)

    old_start = perf_counter()
    old_cache = {}
    old_blocks = 0
    old_masks = 0
    old_pass1_start = perf_counter()
    for seed in core.SEEDS:
        name = f"{seed}-A.pt"
        model = _load_model(v723_root, name,
                            old_v723["checkpoint_sha256"][name], device)
        probe = _load_probe(v723_root, name,
                            old_v723["probe_sha256"][name], device)
        sync()
        encoded_old = core.encode_frames(model, old_images, device, core.BATCH)
        arrays_x = core.evaluate_bridge_group(
            model, probe, old_bases["X"], encoded_old, "X", core.BATCH)
        summary_x = core.summarize_bridge(
            old_bases["X"], arrays_x, old_bases["X"]["pairs_S"],
            old_bases["X"]["pairs_O"])
        arrays_z = core.evaluate_bridge_group(
            model, probe, old_bases["Z"], encoded_old, "Z", core.BATCH)
        summary_z = core.summarize_bridge(
            old_bases["Z"], arrays_z, old_bases["Z"]["pairs_S"],
            old_bases["Z"]["pairs_O"])
        cond = v730_summary["per_seed"][str(seed)]["arms"]["A"]["conditions"]["clear"]
        for step_idx in range(core.HORIZON):
            x_label, z_label = core.bridge_archived_labels(step_idx)
            step = str(step_idx + 1)
            core.compare_bridge_block(
                summary_x["steps"][step],
                cond["native_000_h1_h5"][x_label],
                f"seed{seed}.X.step{x_label}")
            old_blocks += 1
            core.compare_bridge_block(
                summary_z["steps"][step],
                cond["branch_metrics"]["111"][z_label],
                f"seed{seed}.Z.step{z_label}")
            old_blocks += 1
        for step_idx, archived_step in ((0, "6"), (2, "8")):
            masks = core.pair_masks_new(
                arrays_z, step_idx, old_bases["Z"]["pairs_S"])
            core.compare_bridge_masks(
                masks, cond["decision_masks"]["111"][archived_step],
                f"seed{seed}.Z.step{archived_step}")
            old_masks += 1
        old_cache[seed] = dict(
            x_arrays=arrays_x, z_arrays=arrays_z,
            x_summary=summary_x, z_summary=summary_z)
        del model, probe, encoded_old
        sync()
    require(old_blocks == 30, "old bridge X/Z block count")
    require(old_masks == 10, "old bridge Z mask count")
    old_pass1_wall = perf_counter() - old_pass1_start
    old_pass2_start = perf_counter()
    old_bridge_seeds = {}
    for seed in core.SEEDS:
        name = f"{seed}-A.pt"
        model = _load_model(v723_root, name,
                            old_v723["checkpoint_sha256"][name], device)
        probe = _load_probe(v723_root, name,
                            old_v723["probe_sha256"][name], device)
        sync()
        encoded_old = core.encode_frames(model, old_images, device, core.BATCH)
        arrays_y = core.evaluate_bridge_group(
            model, probe, old_bases["Y"], encoded_old, "Y", core.BATCH)
        summary_y = core.summarize_bridge(
            old_bases["Y"], arrays_y, old_bases["Y"]["pairs_S"],
            old_bases["Y"]["pairs_O"])
        cached = old_cache[seed]
        decomposition = core.bridge_decomposition(
            old_bases["X"], old_bases["Y"], old_bases["Z"],
            cached["x_arrays"], arrays_y, cached["z_arrays"])
        old_bridge_seeds[str(seed)] = dict(
            X=cached["x_summary"], Z=cached["z_summary"],
            Y=summary_y, decomposition=decomposition)
        del model, probe, encoded_old, arrays_y
        sync()
    old_pass2_wall = perf_counter() - old_pass2_start
    old_wall = perf_counter() - old_start
    old_bridge = dict(
        rows=core.ROWS, seeds=len(core.SEEDS),
        sequences=5 * core.ROWS * 3,
        blocks=old_blocks, blocks_match=old_blocks,
        masks=old_masks, masks_match=old_masks, all_match=True,
        decomposition_algebra_ok=True,
        per_seed=old_bridge_seeds,
        cost=dict(wall_s=old_wall, pass1_wall_s=old_pass1_wall,
                  pass2_wall_s=old_pass2_wall),
    )

    new_start = perf_counter()
    per_seed = {}
    new_eval_wall = 0.0
    new_encode_wall = 0.0
    for seed in core.SEEDS:
        name = f"{seed}-A.pt"
        model_start = perf_counter()
        sync()
        model = _load_model(v723_root, name,
                            old_v723["checkpoint_sha256"][name], device)
        probe = _load_probe(v723_root, name,
                            old_v723["probe_sha256"][name], device)
        encode_start = perf_counter()
        encoded = core.encode_frames(model, new_images, device, core.BATCH)
        encode_wall = perf_counter() - encode_start
        new_encode_wall += encode_wall
        eval_start = perf_counter()
        res = core.evaluate_new_domain(
            model, probe, new_base, encoded, batch_size=core.BATCH,
            need_state=True)
        eval_wall = perf_counter() - eval_start
        new_eval_wall += eval_wall
        require(all(res["checks"][k] is True for k in
                    ("reset_equal_l6", "reset_prefix_nonzero", "half_executed",
                     "half_prefix_nonzero", "half_decay_applied",
                     "first_step_identity_ok", "state_checks")),
                f"new-domain kernel check failed seed={seed}")
        per_seed[str(seed)] = dict(
            seed=seed,
            groups=res["groups"],
            comparisons={"L6_minus_L11": res["comparisons"]},
            descriptive=res["descriptive"],
            real_readout=res["real_readout"],
            state_diagnostics=res["state_diagnostics"],
            checks=res["checks"],
            cost=dict(encode_wall_s=encode_wall, eval_wall_s=eval_wall,
                      model_wall_s=perf_counter() - model_start),
        )
        del model, probe, encoded, res
        sync()
    new_wall = perf_counter() - new_start
    decision = core.decide(per_seed)
    peak_allocated = int(torch.cuda.max_memory_allocated()) if device == "cuda" else None
    peak_reserved = int(torch.cuda.max_memory_reserved()) if device == "cuda" else None
    total_wall = perf_counter() - start
    summary = dict(
        version=VERSION, commit=cfg["commit"], base=BASE,
        protocol_pin=pin,
        old_v730=cfg["old_v730"], old_v723=old_v723,
        rules=cfg["rules"], seeds=list(core.SEEDS), arms=list(core.ARMS),
        groups=list(core.GROUPS), lengths=dict(core.LENGTHS),
        switches=cfg["switches"],
        fixture=dict(cfg["fixture"]),
        baselines=baselines, environment=env,
        model_count=5, seed_count=5, rows=core.ROWS, pairs=core.PAIRS,
        group_count=len(core.GROUPS),
        old_trajectories=3840, new_trajectories=8960,
        total_trajectories=12800,
        old_bridge_blocks=30,
        optimizer_updates=0, scoring_optimizer_updates=0,
        old_bridge=old_bridge,
        per_seed=per_seed, decision=decision,
        cost=dict(
            wall_s=total_wall, fixture_wall_s=fixture_wall,
            old_bridge_wall_s=old_wall, new_domain_wall_s=new_wall,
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
        version=VERSION, protocol_pin=pin,
        old_v730_protocol_sha256=core.OLD_V730_PROTOCOL_SHA256,
        old_v730_summary_sha256=core.OLD_V730_SUMMARY_SHA256,
        old_v730_manifest_sha256=core.OLD_V730_MANIFEST_SHA256,
        old_v730_verification_sha256=core.OLD_V730_VERIFICATION_SHA256,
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
                        masks=old_masks, masks_match=old_masks,
                        all_match=True),
        decision=dict(
            decision_label=decision["decision_label"],
            shorter_supported=decision["shorter_supported"],
            longer_supported=decision["longer_supported"],
            shorter_support_seeds=decision["shorter_support_seeds"],
            longer_support_seeds=decision["longer_support_seeds"],
            readout_unresolved=decision["readout_unresolved"],
            follow_up_reset=decision["follow_up_reset"],
            training_permission=False),
        cost=summary["cost"], optimizer_updates=0,
        scoring_optimizer_updates=0,
        old_trajectories=3840, new_trajectories=8960,
        total_trajectories=12800,
    )


def verify(out_dir, pin, manifest_pin):
    require(isinstance(out_dir, Path) and out_dir.is_dir() and not out_dir.is_symlink(),
            "missing output directory")
    cfg = _read_lock(out_dir / "protocol.json", pin)
    manifest = _read_lock(out_dir / "manifest.json", manifest_pin)
    require(manifest.get("version") == VERSION
            and manifest.get("protocol_pin") == pin
            and manifest.get("files", {}).get("protocol.json") == pin
            and manifest.get("old_v730_protocol_sha256") == core.OLD_V730_PROTOCOL_SHA256
            and manifest.get("old_v730_summary_sha256") == core.OLD_V730_SUMMARY_SHA256
            and manifest.get("old_v730_manifest_sha256") == core.OLD_V730_MANIFEST_SHA256
            and manifest.get("old_v730_verification_sha256")
            == core.OLD_V730_VERIFICATION_SHA256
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
    require(summary.get("version") == VERSION
            and summary.get("commit") == cfg.get("commit")
            and summary.get("base") == BASE
            and summary.get("protocol_pin") == pin
            and summary.get("old_v730") == cfg["old_v730"]
            and summary.get("old_v723") == cfg["old_v723"]
            and summary.get("rules") == cfg["rules"]
            and summary.get("switches") == cfg["switches"]
            and summary.get("fixture") == cfg["fixture"]
            and summary.get("environment") == cfg.get("environment"),
            "summary lock chain mismatch")
    require(summary.get("fixture", {}).get("audit", {}).get("hashes")
            == core.EXPECTED_HASHES
            and summary.get("fixture", {}).get("old_bridge", {}).get("sequence_sha256")
            == core.EXPECTED_V730_FULL_HASH,
            "summary fixture hashes invalid")
    require(summary.get("model_count") == 5
            and summary.get("seed_count") == 5
            and summary.get("rows") == core.ROWS
            and summary.get("pairs") == core.PAIRS
            and summary.get("group_count") == len(core.GROUPS)
            and summary.get("old_trajectories") == 3840
            and summary.get("new_trajectories") == 8960
            and summary.get("total_trajectories") == 12800
            and summary.get("old_bridge_blocks") == 30
            and summary.get("optimizer_updates") == 0
            and summary.get("scoring_optimizer_updates") == 0,
            "summary budget/inventory mismatch")
    baselines = summary.get("baselines", {})
    require(baselines.get("pixel_analytic_max_abs") == 0.0
            and baselines.get("analytic", {}).get("hits") == 768
            and baselines.get("pixel", {}).get("hits") == 768
            and baselines.get("static", {}).get("hits") == 0,
            "summary baselines invalid")
    old_bridge = summary.get("old_bridge", {})
    require(old_bridge.get("blocks") == 30
            and old_bridge.get("blocks_match") == 30
            and old_bridge.get("masks") == 10
            and old_bridge.get("masks_match") == 10
            and old_bridge.get("all_match") is True
            and old_bridge.get("decomposition_algebra_ok") is True
            and set(old_bridge.get("per_seed", {})) == {str(s) for s in core.SEEDS},
            "old bridge summary invalid")
    for seed in core.SEEDS:
        old_row = old_bridge["per_seed"][str(seed)]
        require(all(k in old_row for k in ("X", "Y", "Z", "decomposition")),
                "old bridge seed groups missing")
        for step in ("1", "2", "3"):
            for scope in ("overall", "slow", "fast"):
                blk = old_row["decomposition"][step][scope]
                require(blk["algebra_ok"] is True
                        and blk["X_minus_Z"] == blk["X_minus_Y"] + blk["Y_minus_Z"],
                        "old bridge decomposition mismatch")
    require(set(summary.get("per_seed", {})) == {str(s) for s in core.SEEDS},
            "summary seed table mismatch")
    for seed in core.SEEDS:
        row = summary["per_seed"][str(seed)]
        for group in core.GROUPS:
            require(group in row["groups"], f"group missing {group}")
            for step in ("1", "2", "3"):
                block = row["groups"][group]["steps"][step]
                for scope, expected_n in (("overall", core.ROWS),
                                          ("slow", core.ROWS // 2),
                                          ("fast", core.ROWS // 2)):
                    require(block["single"][scope]["n"] == expected_n,
                            "single denominator")
                require(block["S"]["n_pairs"] == core.PAIRS, "pair denominator")
        for step in ("1", "2", "3"):
            for pop in ("slow", "fast", "pair_S"):
                comp = row["comparisons"]["L6_minus_L11"][step][pop]
                table = comp["cross_table"]
                rec = core.compare_cross(table)
                require(rec["total"] == core.PAIRS, "cross denominator")
                for key, value in rec.items():
                    require(comp[key] == value, f"cross field mismatch {key}")
                require(comp["reverse_cross_table"]
                        == core.transpose_table(table), "reverse cross table")
                require(comp["reverse"] == core.compare_cross(
                    comp["reverse_cross_table"]), "reverse comparison mismatch")
        real = row["real_readout"]
        for step in ("1", "2", "3"):
            block = real["steps"][step]["single"]["overall"]
            require(block["n"] == core.ROWS, "readout denominator")
        require("descriptive" in row and "state_diagnostics" in row
                and "checks" in row, "summary per-seed extras missing")
    recomputed = core.decide(summary["per_seed"])
    require(recomputed == summary["decision"], "decision recomputation mismatch")
    json.dumps(summary, allow_nan=False)
    _claim(out_dir, "verify", pin)
    verification = dict(
        version=VERSION, protocol_pin=pin, manifest_pin=manifest_pin,
        summary_pin=manifest["files"]["summary.json"],
        verified=True, recomputed_decision=summary["decision"],
        optimizer_updates=0, inference_repeated=False,
        old_archive_reads=0,
    )
    verification_pin = _write_lock(out_dir / "verification.json", verification)
    _write_pin(out_dir / "verification.sha256", verification_pin)
    return dict(
        verified=True, verification_pin=verification_pin,
        protocol_pin=pin, manifest_pin=manifest_pin,
        summary_pin=manifest["files"]["summary.json"],
        decision=dict(
            decision_label=summary["decision"]["decision_label"],
            shorter_supported=summary["decision"]["shorter_supported"],
            longer_supported=summary["decision"]["longer_supported"],
            follow_up_reset=summary["decision"]["follow_up_reset"],
            readout_unresolved=summary["decision"]["readout_unresolved"],
            training_permission=False),
        optimizer_updates=0, inference_repeated=False,
    )


def preflight(device):
    require(device in ("cpu", "cuda"), "bad device")
    env = fast.configure_fast(device, cpu_threads=1, batch_size=core.BATCH)
    audit = core.fixture_audit()
    full_base = core.make_base()
    full_images = core.fixture_images()
    full_baseline = core.verify_baselines(full_base, full_images)
    synthetic = core.synthetic_checks()
    seq = core.old_bridge_sequences()
    core.validate_old_bridge_sequence(seq)
    shifted = [tuple(s[1:]) + tuple(s[-1:]) for s in seq]
    guard_ok = False
    try:
        core.validate_old_bridge_sequence(shifted)
    except ValueError:
        guard_ok = True
    require(guard_ok, "old bridge slice guard did not fire")
    paths = list(core.fixture_paths())[:40]
    base = core.make_base(paths)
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
    cpu_first = core.evaluate_new_domain(
        model_cpu, probe_cpu, base, encoded_cpu, batch_size=core.BATCH,
        need_state=True)
    require(all(cpu_first["checks"][k] is True for k in
                ("reset_equal_l6", "reset_prefix_nonzero", "half_executed",
                 "half_prefix_nonzero", "half_decay_applied",
                 "first_step_identity_ok", "state_checks")),
            "CPU kernel checks failed")
    native = core.native_forward_check(
        model_cpu, probe_cpu, base, images, encoded_cpu, "cpu")
    enc_pert = encoded_cpu.clone()
    enc_pert[:, 11:14] = 0
    future_res = core.evaluate_new_domain(
        model_cpu, probe_cpu, base, enc_pert, batch_size=core.BATCH,
        need_state=False)
    def _same_arrays(g):
        a = cpu_first["arrays"][g]
        b = future_res["arrays"][g]
        both = a["valid"] & b["valid"]
        return (torch.equal(a["valid"], b["valid"])
                and torch.equal(a["hits"], b["hits"])
                and all(torch.equal(a["reject"][k], b["reject"][k])
                        for k in old_score.REJECT_KEYS)
                and (not bool(both.any()) or torch.equal(a["xy"][both], b["xy"][both])))
    future_invariant = all(_same_arrays(g) for g in core.GROUPS)
    pair_batch_ok = all(l // core.BATCH == r // core.BATCH
                        for l, r in full_base["pairs_S"])
    encoded_cpu2 = core.encode_frames(model_cpu, images, "cpu", core.BATCH)
    cpu_second = core.evaluate_new_domain(
        model_cpu, probe_cpu, base, encoded_cpu2, batch_size=core.BATCH,
        need_state=True)
    cpu_repeat_err = _compare_eval_arrays(cpu_first, cpu_second, "cpu_repeat",
                                          require_coord_equal=True)
    checks = dict(
        device=device, optimizer_updates=0, archive_reads=0,
        fixture_hashes=True, old_bridge_slice_guard=guard_ok,
        future_target_invariant=future_invariant,
        cross_batch_pairs=pair_batch_ok,
        baselines=full_baseline["pixel_analytic_max_abs"] == 0.0
        and full_baseline["static"]["hits"] == 0,
        small_baselines=small_baseline["pixel_analytic_max_abs"] == 0.0
        and small_baseline["static"]["hits"] == 0,
        reset_equal_l6=cpu_first["checks"]["reset_equal_l6"],
        half_executed=cpu_first["checks"]["half_executed"],
        half_decay_applied=cpu_first["checks"]["half_decay_applied"],
        first_step_identity_ok=cpu_first["checks"]["first_step_identity_ok"],
        native_forward_equal=True,
        native_feature_max_abs=native["feature_max_abs"],
        native_coord_max_abs=native["coord_max_abs"],
        cpu_repeat_equal=True,
        cpu_cuda_checked=False, cpu_cuda_equal=None,
        cpu_cuda_coord_max_abs_error=None,
        cuda_repeat_equal=False,
    )
    smoke = dict(cpu_repeat=cpu_repeat_err)
    if device == "cuda":
        model_dev = deepcopy(model_cpu).to("cuda").eval().requires_grad_(False)
        probe_dev = tuple(t.to("cuda") for t in probe_cpu)
        encoded_dev = core.encode_frames(model_dev, images, "cuda", core.BATCH)
        dev_first = core.evaluate_new_domain(
            model_dev, probe_dev, base, encoded_dev, batch_size=core.BATCH,
            need_state=True)
        dev_second = core.evaluate_new_domain(
            model_dev, probe_dev, base, encoded_dev, batch_size=core.BATCH,
            need_state=True)
        smoke["cuda_repeat"] = _compare_eval_arrays(
            dev_first, dev_second, "cuda_repeat", require_coord_equal=True)
        cpu_cuda_err = _compare_eval_arrays(
            cpu_first, dev_first, "cpu_cuda", require_coord_equal=False)
        require(cpu_cuda_err <= 1e-6, "CPU/CUDA coordinate difference too large")
        checks.update(
            cpu_cuda_checked=True, cpu_cuda_equal=True,
            cpu_cuda_coord_max_abs_error=cpu_cuda_err,
            cuda_repeat_equal=True,
        )
        require(dev_first["checks"] == cpu_first["checks"] or
                all(dev_first["checks"][k] is True for k in
                    ("reset_equal_l6", "reset_prefix_nonzero", "half_executed",
                     "half_prefix_nonzero", "half_decay_applied",
                     "first_step_identity_ok", "state_checks")),
                "CUDA kernel checks failed")
    return dict(
        environment=env, checks=checks, baseline=full_baseline,
        small_baseline=small_baseline, fixture_audit=audit,
        native_forward=native, smoke_errors=smoke, synthetic=synthetic,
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
        real_readout=pre["real_readout"],
        archive_reads=0, optimizer_updates=0, formal_split_drawn=False,
    )


def main(argv=None):
    parser = argparse.ArgumentParser(prog="motion_v731_run")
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
