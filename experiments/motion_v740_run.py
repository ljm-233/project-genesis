# SPDX-FileCopyrightText: 2026 ljm-233
# SPDX-License-Identifier: AGPL-3.0-only
"""V7.4.0 staged runner.

self-test -> preflight -> prepare -> train -> calibrate -> parity -> score -> verify
"""
import argparse
from copy import deepcopy
from hashlib import sha256
import io
import json
from pathlib import Path
import subprocess
from time import perf_counter

import torch

from experiments import motion_v2_data as base_data
from experiments import motion_v2_score as calibrator
from experiments import motion_v740_data as data
from experiments import motion_v740_score as score
from experiments import motion_v740_train as train
from experiments import two_frame_motion as v1
from experiments.motion_v2_data import require, schedule, schedule_hash
from experiments.train_curriculum import initialization_sha

REPO = Path(__file__).resolve().parents[1]
VERSION = data.VERSION
BASE = "8672d7c035212e5dfc7b39b2d276cfd3ef7ee6e7"
TARGET_BRANCH = "experiment/motion-v7-3-3"
STAGES = ("self-test", "preflight", "prepare", "train", "calibrate",
          "parity", "score", "verify")
MODEL_NAMES = tuple(f"{seed}-{arm}.pt" for seed in data.SEEDS
                    for arm in train.ARMS)
PROBE_NAMES = MODEL_NAMES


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
    require(locks.is_dir() and not locks.is_symlink(), "missing locks dir")
    path = locks / f"{stage}.lock"
    try:
        with path.open("x", encoding="utf-8") as stream:
            stream.write(json.dumps(dict(stage=stage, plan_pin=pin,
                                         one_time=True), indent=2) + "\n")
    except FileExistsError as exc:
        raise ValueError(f"{stage} already claimed") from exc
    path.chmod(0o400)
    return path


def _verify_claim(root, stage, pin):
    path = root / "locks" / f"{stage}.lock"
    require(path.is_file() and not path.is_symlink(),
            f"missing prior {stage} lock")
    try:
        lock = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        raise ValueError(f"malformed prior {stage} lock") from exc
    require(lock == dict(stage=stage, plan_pin=pin, one_time=True),
            f"prior {stage} lock mismatch")


def protocol():
    head = _git("rev-parse", "HEAD").strip()
    status = _git("status", "--porcelain")
    cfg = dict(
        version=VERSION, base=BASE, target_branch=TARGET_BRANCH,
        commit=head, worktree_clean=not status.strip(),
        stage_order=list(STAGES), rules=score.RULES,
        policy=dict(
            no_claude=True,
            cross_review="read_only_subagent_excluding_claude",
            tools=["local shell", "Python/PyTorch", "git/gh", "fish",
                   "read-only subagents excluding Claude"],
            purposes=["implementation", "public tests", "git/PR",
                      "handoff"],
            repo="ljm-233/project-genesis",
        ),
        sources={}, source_files={},
    )
    import experiments.motion_v740_data as d
    import experiments.motion_v740_train as tr
    import experiments.motion_v740_score as sc
    import experiments.motion_v740_run as rn
    for module in (d, tr, sc, rn, base_data, v1):
        cfg["sources"][module.__name__] = v1.digest(Path(module.__file__))
    closure = sorted(REPO.glob("experiments/*.py"))
    extra = REPO / "tests" / "test_shared_visual_v740.py"
    if extra.is_file():
        closure.append(extra)
    cfg["source_files"] = {
        p.relative_to(REPO).as_posix(): v1.digest(p) for p in closure}
    return json.loads(json.dumps(cfg, allow_nan=False))


def verify_sources(cfg, require_clean=False):
    if require_clean:
        require(cfg.get("worktree_clean") is True,
                "formal stage requires clean committed worktree")
        require(_git("rev-parse", "HEAD").strip() == cfg["commit"],
                "HEAD changed since prepare")
        require(not _git("status", "--porcelain").strip(),
                "worktree is not clean")
    for rel, digest in cfg.get("source_files", {}).items():
        path = REPO / rel
        require(path.is_file() and not path.is_symlink()
                and v1.digest(path) == digest, f"source changed {rel}")
    for name, digest in cfg.get("sources", {}).items():
        module = __import__(name, fromlist=["__file__"])
        require(v1.digest(Path(module.__file__)) == digest,
                f"module changed {name}")


def _env_matches(a, b):
    return isinstance(a, dict) and set(a) == set(b) and all(
        a.get(k) == b.get(k) for k in set(a) | set(b))


def build_plan(groups, environment):
    data.validate_groups(groups)
    audit = data.audit()
    splits = {}
    for name in data.SIZES:
        paths = data.paths_for(groups[name])
        pairs = data.pairs_for(len(paths))
        item = dict(
            groups=list(groups[name]), paths=len(paths),
            hashes=data.hashes(paths),
            pairs_S_sha256=data.pair_digest(pairs["S"]),
            pairs_O_sha256=data.pair_digest(pairs["O"]),
        )
        if name == "evaluation":
            _, _, noise_stats = data.observed_history(
                paths, pairs["S"], data.NOISE_SEED, data.NOISE_SCALE)
            item["noise"] = noise_stats
        splits[name] = item
    plan = protocol()
    parity_paths = data.parity()
    plan["parity_public"] = dict(
        paths=len(parity_paths),
        pairs=len(data.parity_pairs()),
        hashes=data.hashes(parity_paths),
        pairs_S_sha256=data.pair_digest(data.parity_pairs()),
    )
    plan["environment"] = environment
    plan["data_audit"] = audit
    plan["groups"] = {k: list(v) for k, v in groups.items()}
    plan["splits"] = splits
    plan["initialization"] = {
        str(seed): initialization_sha(train.fresh(seed))
        for seed in data.SEEDS}
    plan["order_hashes"] = {
        str(seed): schedule_hash(schedule(seed, train.WINDOWS, train.EPOCHS))
        for seed in data.SEEDS}
    plan["noise"] = dict(seed=data.NOISE_SEED, scale=data.NOISE_SCALE,
                         scheme="S_pair_order_scatter_back",
                         source="motion_v723_score._pair_noise + motion_v710.camera")
    return plan


def prepare(out_dir, groups=None, device="cuda", public_test=False):
    require(device == "cuda" or (device == "cpu" and public_test),
            "formal prepare requires CUDA")
    require(not out_dir.exists() and not out_dir.is_symlink()
            and out_dir.parent.is_dir()
            and not out_dir.resolve().is_relative_to(REPO),
            "use a new output directory outside repo")
    env = train.configure(device, cpu_threads=6)
    groups = data.draw_groups() if groups is None else groups
    plan = build_plan(groups, env)
    verify_sources(plan, require_clean=not public_test)
    pin = sha256(_json_bytes(plan)).hexdigest()
    out_dir.mkdir(mode=0o700)
    (out_dir / "locks").mkdir(mode=0o700)
    _claim(out_dir, "prepare", pin)
    written = _write_new_json(out_dir / "plan.json", plan)
    require(written == pin, "plan pin changed")
    _write_new_pin(out_dir / "plan.sha256", pin)
    return dict(plan_pin=pin, groups=plan["groups"], audit=plan["data_audit"],
                splits={k: dict(paths=v["paths"], hashes=v["hashes"],
                                pairs_S_sha256=v["pairs_S_sha256"],
                                pairs_O_sha256=v["pairs_O_sha256"])
                        for k, v in plan["splits"].items()},
                environment=env, optimizer_updates=0)


def _stage_setup(out_dir, pin, stage, device, public_test):
    require(device == "cuda" or (device == "cpu" and public_test),
            "formal stage requires CUDA")
    require(out_dir.is_dir() and not out_dir.is_symlink(),
            "missing output directory")
    plan = _read_lock(out_dir / "plan.json", pin)
    require(plan.get("version") == VERSION and plan.get("base") == BASE,
            "unexpected plan version")
    verify_sources(plan, require_clean=not public_test)
    env = train.configure(device, cpu_threads=6)
    require(_env_matches(plan.get("environment"), env), "environment changed")
    return plan, env


def _is_sha(value):
    return (isinstance(value, str) and len(value) == 64
            and all(ch in "0123456789abcdef" for ch in value))


def _read_asset_bytes(path, expected_sha, label):
    require(_is_sha(expected_sha), f"{label} expected SHA invalid")
    require(path.is_file() and not path.is_symlink(),
            f"{label} missing or symlink")
    with path.open("rb") as stream:
        raw = stream.read()
    require(sha256(raw).hexdigest() == expected_sha,
            f"{label} SHA mismatch")
    return raw


def _load_model_bytes(raw, seed, label):
    try:
        state = torch.load(io.BytesIO(raw), map_location="cpu",
                           weights_only=True)
    except Exception as exc:
        raise ValueError(f"{label} unreadable") from exc
    require(isinstance(state, dict) and state, f"{label} state invalid")
    require(all(torch.is_tensor(v) and bool(torch.isfinite(v).all())
                for v in state.values()), f"{label} nonfinite state")
    model = train.fresh(seed)
    try:
        model.load_state_dict(state)
    except Exception as exc:
        raise ValueError(f"{label} identity/shape mismatch") from exc
    model.eval().requires_grad_(False)
    require(all(torch.isfinite(p).all() for p in model.parameters()),
            f"{label} nonfinite model")
    return model


def _load_probe_bytes(raw, label):
    try:
        probe = torch.load(io.BytesIO(raw), map_location="cpu",
                           weights_only=True)
    except Exception as exc:
        raise ValueError(f"{label} unreadable") from exc
    require(isinstance(probe, (tuple, list)) and len(probe) == 2
            and all(torch.is_tensor(t) for t in probe),
            f"{label} shape")
    require(all(torch.isfinite(t).all() for t in probe),
            f"{label} nonfinite probe")
    return tuple(probe)


def _load_model_state(path, seed, expected_sha, device, label="model"):
    raw = _read_asset_bytes(path, expected_sha, label)
    model = _load_model_bytes(raw, seed, label)
    return model.to(device)


def _load_probe(path, expected_sha, device, label="probe"):
    raw = _read_asset_bytes(path, expected_sha, label)
    probe = _load_probe_bytes(raw, label)
    return tuple(t.to(device) for t in probe)


def _verify_scoring_inventory(items, expected_keys, label, fields):
    require(isinstance(items, list), f"{label} inventory missing")
    key_set = set(expected_keys)
    out = {}
    for item in items:
        require(isinstance(item, dict), f"{label} inventory item malformed")
        seed, arm = item.get("seed"), item.get("arm")
        require(type(seed) is int and arm in train.ARMS,
                f"{label} identity invalid")
        key = (seed, arm)
        require(key in key_set,
                f"{label} unexpected identity {seed}-{arm}")
        require(key not in out,
                f"{label} duplicate identity {seed}-{arm}")
        for field in fields:
            require(_is_sha(item.get(field)),
                    f"{label} invalid {field} {seed}-{arm}")
        out[key] = item
    missing = sorted(key_set - set(out))
    require(not missing, f"{label} missing identities {missing}")
    return out


def verify_all_scoring_assets_or_raise(out_dir, train_summary, cal_summary):
    """Single entry: verify 15 weights + 15 probes before score lock/eval data.

    Returns CPU handles loaded from the exact verified bytes; later stages must
    consume these handles and never re-read scoring assets from disk.
    """
    expected = tuple((seed, arm) for seed in data.SEEDS
                     for arm in train.ARMS)
    receipts = _verify_scoring_inventory(
        train_summary.get("receipts"), expected, "train receipt", ("weights",))
    entries = _verify_scoring_inventory(
        cal_summary.get("entries"), expected, "calibration entry",
        ("weights", "probe"))
    for seed, arm in expected:
        key = (seed, arm)
        require(entries[key]["weights"] == receipts[key]["weights"],
                f"scoring identity mismatch {seed}-{arm} weights digest")
    models, probes = {}, {}
    for seed, arm in expected:
        receipt = receipts[(seed, arm)]
        entry = entries[(seed, arm)]
        model_path = out_dir / "local" / "train" / f"{seed}-{arm}.pt"
        probe_path = out_dir / "local" / "probes" / f"{seed}-{arm}.pt"
        try:
            model = _load_model_state(
                model_path, seed, receipt["weights"], "cpu",
                label=f"scoring model {seed}-{arm}")
            probe = _load_probe(
                probe_path, entry["probe"], "cpu",
                label=f"scoring probe {seed}-{arm}")
        except Exception as exc:
            if isinstance(exc, ValueError) and str(exc).startswith("scoring "):
                raise
            raise ValueError(f"scoring asset {seed}-{arm}: {exc}") from exc
        require(all(torch.isfinite(p).all() for p in model.parameters()),
                f"scoring model {seed}-{arm} nonfinite")
        require(all(torch.isfinite(t).all() for t in probe),
                f"scoring probe {seed}-{arm} nonfinite")
        models[(seed, arm)] = model
        probes[(seed, arm)] = probe
    require(len(models) == len(expected) == len(probes),
            "scoring asset handle inventory")
    return dict(models=models, probes=probes)


def train_stage(out_dir, pin, device="cuda", public_test=False):
    start = perf_counter()
    plan, env = _stage_setup(out_dir, pin, "train", device, public_test)
    _verify_claim(out_dir, "prepare", pin)
    _claim(out_dir, "train", pin)
    paths = data.paths_for(plan["groups"]["train"])
    require(len(paths) == data.EXPECTED_PER_FAMILY * data.SIZES["train"],
            "training path inventory")
    train_hashes = data.hashes(paths)
    require(train_hashes == plan["splits"]["train"]["hashes"],
            "training split hash mismatch")
    pairs = data.pairs_for(len(paths))
    for kind in ("S", "O"):
        require(data.pair_digest(pairs[kind])
                == plan["splits"]["train"][f"pairs_{kind}_sha256"],
                "training pair digest mismatch")
    x = data.training_clips(paths)
    require(x.shape == (train.WINDOWS, data.TRAIN_FRAMES, 1, 64, 64),
            "training clips shape")
    local = out_dir / "local" / "train"
    require(not (out_dir / "local").exists(),
            "local directory already exists")
    local.mkdir(parents=True, mode=0o700)
    receipts = []
    midpoints = {}
    for seed in data.SEEDS:
        arm_order = train.ORDERS[seed]
        expected = dict(init=plan["initialization"][str(seed)],
                        order=plan["order_hashes"][str(seed)])
        seed_mid = {}
        for arm in arm_order:
            path = local / f"{seed}-{arm}.pt"
            receipt = train.fit(x, seed, arm, arm_order, device, path,
                                expected=expected, gradient_logging=True)
            receipts.append(receipt)
            seed_mid[arm] = receipt["midpoint"]
        require(len({json.dumps(v, sort_keys=True)
                     for v in seed_mid.values()}) == 1,
                f"seed {seed} midpoint mismatch across arms")
        midpoints[str(seed)] = seed_mid["A"]
        if device == "cuda":
            torch.cuda.synchronize()
    summary = dict(
        version=VERSION, base=BASE, commit=plan["commit"],
        plan_pin=pin, environment=env, receipts=receipts,
        midpoints=midpoints, total_updates=train.TOTAL_UPDATES * len(receipts),
        total_windows=sum(r["windows"] for r in receipts),
        total_target_frames=sum(r["target_frames"] for r in receipts),
        optimizer_steps=sum(r["steps"] for r in receipts),
        cost=dict(wall_s=perf_counter() - start,
                  device=device, batch=train.BATCH, cpu_threads=6),
        training_permission=False, fixed_time_only=True,
        no_independent_generalization_claim=True,
    )
    pin_out = _write_new_json(out_dir / "train.json", summary)
    _write_new_pin(out_dir / "train.sha256", pin_out)
    return dict(train_pin=pin_out,
                receipts=[dict(seed=r["seed"], arm=r["arm"],
                               weights=r["weights"], init=r["init"],
                               order=r["order"], steps=r["steps"],
                               target_frames=r["target_frames"],
                               midpoint=r["midpoint"],
                               gradient_logs=len(r["gradient_logs"]))
                          for r in receipts],
                midpoints=midpoints, total_updates=summary["total_updates"],
                cost=summary["cost"], training_permission=False)


def _receipt_map(summary):
    return {(r["seed"], r["arm"]): r for r in summary["receipts"]}


def calibrate_stage(out_dir, pin, train_pin, public_test=False):
    start = perf_counter()
    env_device = "cpu" if public_test else "cuda"
    plan, env = _stage_setup(out_dir, pin, "calibrate", env_device, public_test)
    train_summary = _read_lock(out_dir / "train.json", train_pin)
    require(train_summary.get("plan_pin") == pin
            and train_summary.get("version") == VERSION,
            "train summary chain mismatch")
    _verify_claim(out_dir, "prepare", pin)
    _verify_claim(out_dir, "train", pin)
    _claim(out_dir, "calibrate", pin)
    receipts = _receipt_map(train_summary)
    paths = data.paths_for(plan["groups"]["calibration"])
    require(len(paths) == data.EXPECTED_PER_FAMILY,
            "calibration path inventory")
    require(data.hashes(paths) == plan["splits"]["calibration"]["hashes"],
            "calibration hash mismatch")
    pairs = data.pairs_for(len(paths))
    for kind in ("S", "O"):
        require(data.pair_digest(pairs[kind])
                == plan["splits"]["calibration"][f"pairs_{kind}_sha256"],
                "calibration pair digest mismatch")
    views = data.calibration_views(paths)
    local = out_dir / "local" / "probes"
    local.mkdir(parents=True, mode=0o700)
    entries = []
    try:
        train.set_cpu_reference()
        for seed in data.SEEDS:
            for arm in train.ARMS:
                receipt = receipts[(seed, arm)]
                model_path = out_dir / "local" / "train" / f"{seed}-{arm}.pt"
                model = _load_model_state(
                    model_path, seed, receipt["weights"], "cpu")
                with torch.inference_mode():
                    probe = calibrator.calibrate(model, views)
                require(all(torch.isfinite(t).all() for t in probe),
                        "probe nonfinite")
                # Verify all 16 readout phases present in the template bank.
                require(probe[1].shape[0] == 16, "probe phase count")
                probe_path = local / f"{seed}-{arm}.pt"
                with probe_path.open("xb") as stream:
                    torch.save(tuple(t.cpu() for t in probe), stream)
                entries.append(dict(
                    seed=seed, arm=arm,
                    weights=receipt["weights"],
                    probe=v1.digest(probe_path),
                    calibration_points=25,
                    phases=16,
                    cpu_threads=1,
                ))
    finally:
        restored = train.restore_cpu_threads(6)
    require(restored == 6, "CPU reference thread restore failed")
    if not public_test:
        restored_env = train.configure("cuda", cpu_threads=6)
        require(_env_matches(plan.get("environment"), restored_env),
                "CUDA environment not restored after CPU calibration")
    summary = dict(
        version=VERSION, base=BASE, commit=plan["commit"],
        plan_pin=pin, train_pin=train_pin, entries=entries,
        calibration_points=25, phases=16,
        cpu_reference_threads=1, restored_threads=6,
        cost=dict(wall_s=perf_counter() - start),
        optimizer_updates=0, training_permission=False,
    )
    pin_out = _write_new_json(out_dir / "calibration.json", summary)
    _write_new_pin(out_dir / "calibration.sha256", pin_out)
    return dict(calibration_pin=pin_out, entries=entries,
                restored_threads=restored, cost=summary["cost"])


def parity_stage(out_dir, pin, train_pin, calibration_pin, device="cuda",
                 public_test=False):
    start = perf_counter()
    plan, env = _stage_setup(out_dir, pin, "parity", device, public_test)
    train_summary = _read_lock(out_dir / "train.json", train_pin)
    cal_summary = _read_lock(out_dir / "calibration.json", calibration_pin)
    require(train_summary.get("plan_pin") == pin
            and cal_summary.get("plan_pin") == pin
            and cal_summary.get("train_pin") == train_pin,
            "calibration chain mismatch")
    _verify_claim(out_dir, "prepare", pin)
    _verify_claim(out_dir, "train", pin)
    _verify_claim(out_dir, "calibrate", pin)
    receipts = _receipt_map(train_summary)
    probes = {(e["seed"], e["arm"]): e for e in cal_summary["entries"]}
    _claim(out_dir, "parity", pin)
    entries = []
    for seed in data.SEEDS:
        for arm in train.ARMS:
            receipt = receipts[(seed, arm)]
            entry = probes[(seed, arm)]
            model_path = out_dir / "local" / "train" / f"{seed}-{arm}.pt"
            model = _load_model_state(model_path, seed, receipt["weights"],
                                      "cpu")
            probe = _load_probe(
                out_dir / "local" / "probes" / f"{seed}-{arm}.pt",
                entry["probe"], "cpu")
            result = score.parity_model(
                model, probe, "cuda" if device == "cuda" else "cpu")
            require(result["passed"] is True, "parity failed")
            entries.append(dict(seed=seed, arm=arm, **result))
    require(torch.get_num_threads() == 6, "CPU threads not restored")
    summary = dict(
        version=VERSION, base=BASE, commit=plan["commit"],
        plan_pin=pin, train_pin=train_pin,
        calibration_pin=calibration_pin,
        entries=entries, model_count=len(entries),
        passed=all(e["passed"] for e in entries),
        conditions=list(score.CONDITIONS),
        batch_shapes=[24, 2],
        cpu_reference_threads=1, restored_threads=6,
        cost=dict(wall_s=perf_counter() - start),
        optimizer_updates=0, training_permission=False,
        note="public parity only; no full-domain equivalence claim",
    )
    pin_out = _write_new_json(out_dir / "parity.json", summary)
    _write_new_pin(out_dir / "parity.sha256", pin_out)
    return dict(parity_pin=pin_out, passed=summary["passed"],
                model_count=len(entries), cost=summary["cost"],
                optimizer_updates=0, restored_threads=6)


def score_stage(out_dir, pin, train_pin, calibration_pin, parity_pin,
                device="cuda", public_test=False):
    start = perf_counter()
    plan, env = _stage_setup(out_dir, pin, "score", device, public_test)
    train_summary = _read_lock(out_dir / "train.json", train_pin)
    cal_summary = _read_lock(out_dir / "calibration.json", calibration_pin)
    parity_summary = _read_lock(out_dir / "parity.json", parity_pin)
    require(train_summary.get("plan_pin") == pin
            and cal_summary.get("plan_pin") == pin
            and cal_summary.get("train_pin") == train_pin
            and parity_summary.get("plan_pin") == pin
            and parity_summary.get("train_pin") == train_pin
            and parity_summary.get("calibration_pin") == calibration_pin
            and parity_summary.get("passed") is True,
            "score chain or parity failure")
    _verify_claim(out_dir, "prepare", pin)
    _verify_claim(out_dir, "train", pin)
    _verify_claim(out_dir, "calibrate", pin)
    _verify_claim(out_dir, "parity", pin)
    assets = verify_all_scoring_assets_or_raise(
        out_dir, train_summary, cal_summary)
    _claim(out_dir, "score", pin)
    paths = data.paths_for(plan["groups"]["evaluation"])
    require(len(paths) == score.ROWS, "evaluation path inventory")
    require(data.hashes(paths) == plan["splits"]["evaluation"]["hashes"],
            "evaluation hash mismatch")
    pairs = data.pairs_for(len(paths))
    for kind in ("S", "O"):
        require(data.pair_digest(pairs[kind])
                == plan["splits"]["evaluation"][f"pairs_{kind}_sha256"],
                "evaluation pair digest mismatch")
    base = score.make_base(paths, pairs_s=pairs["S"],
                           seed=data.NOISE_SEED, scale=data.NOISE_SCALE)
    require(base["noise"] == plan["splits"]["evaluation"]["noise"],
            "evaluation noise summary mismatch")
    baselines = score.verify_baselines(base)
    per_seed = {}
    readout_bad = []
    if device == "cuda":
        score_start_event, score_end_event = (
            torch.cuda.Event(enable_timing=True) for _ in range(2))
        torch.cuda.synchronize()
        score_start_event.record()
        torch.cuda.reset_peak_memory_stats()
    t0 = perf_counter()
    for seed in data.SEEDS:
        arm_arrays = {}
        readouts = {}
        mechanisms = {}
        for arm in train.ARMS:
            model = assets["models"].pop((seed, arm)).to(device)
            probe = tuple(t.to(device) for t in
                          assets["probes"].pop((seed, arm)))
            arrays = score.score_arm_arrays(model, probe, base, device)
            readout_result = score.true_readout(model, probe, base, device)
            mech = {cond: score.mechanism_stats(
                model, probe, base, cond, device)
                for cond in score.CONDITIONS} if device == "cuda" or public_test else {}
            arm_arrays[arm] = arrays
            readouts[arm] = readout_result
            mechanisms[arm] = mech
            if not readout_result["ok"]:
                readout_bad.append(dict(seed=seed, arm=arm))
            del model
            if device == "cuda":
                torch.cuda.synchronize()
        per_seed[str(seed)] = score.build_seed_entry(
            seed, arm_arrays, base, readouts, mechanisms)
    decision = score.decide(per_seed, baselines_ok=baselines["ok"],
                            parity_ok=parity_summary["passed"])
    if device == "cuda":
        score_end_event.record()
        torch.cuda.synchronize()
        score_cuda_event_s = score_start_event.elapsed_time(score_end_event) / 1000.0
        peak_alloc = int(torch.cuda.max_memory_allocated())
        peak_res = int(torch.cuda.max_memory_reserved())
    else:
        score_cuda_event_s = None
        peak_alloc = peak_res = None
    summary = dict(
        version=VERSION, base=BASE, commit=plan["commit"],
        plan_pin=pin, train_pin=train_pin,
        calibration_pin=calibration_pin, parity_pin=parity_pin,
        environment=env, rules=score.RULES,
        baselines=baselines, parity=dict(
            passed=parity_summary["passed"],
            model_count=parity_summary["model_count"],
            conditions=parity_summary["conditions"],
            batch_shapes=parity_summary["batch_shapes"],
            note=parity_summary["note"]),
        per_seed=per_seed, decision=decision,
        readout_bad=readout_bad,
        checks=dict(parity_passed=True, baselines_ok=True, all_models=15),
        cost=dict(wall_s=perf_counter() - start,
                  scoring_wall_s=perf_counter() - t0,
                  cuda_event_s=score_cuda_event_s,
                  device=device, batch=score.BATCH, cpu_threads=6,
                  peak_allocated_bytes=peak_alloc,
                  peak_reserved_bytes=peak_res),
        optimizer_updates=0, training_permission=False,
        fixed_time_only=True, no_independent_generalization_claim=True,
    )
    json.dumps(summary, allow_nan=False)
    summary_pin = _write_new_json(out_dir / "summary.json", summary)
    _write_new_pin(out_dir / "summary.sha256", summary_pin)
    manifest = dict(
        version=VERSION, plan_pin=pin, train_pin=train_pin,
        calibration_pin=calibration_pin, parity_pin=parity_pin,
        summary_pin=summary_pin,
        files={
            "plan.json": pin,
            "train.json": train_pin,
            "calibration.json": calibration_pin,
            "parity.json": parity_pin,
            "summary.json": summary_pin,
        },
    )
    manifest_pin = _write_new_json(out_dir / "manifest.json", manifest)
    _write_new_pin(out_dir / "manifest.sha256", manifest_pin)
    return dict(summary_pin=summary_pin, manifest_pin=manifest_pin,
                decision={k: decision[k] for k in (
                    "decision_label", "primary_supported", "tradeoff",
                    "insufficient_headroom", "readout_unresolved",
                    "follow_up", "beyond_horizon_supported",
                    "full_backprop_extra_supported", "next_step",
                    "training_permission")},
                cost=summary["cost"], optimizer_updates=0)


def _seed_require(cond, seed, field, detail=""):
    require(cond, f"seed {seed} field {field}" + (f": {detail}" if detail else ""))


def _seed_int(value, seed, field, lo=None, hi=None):
    _seed_require(type(value) is int, seed, field, "integer required")
    if lo is not None:
        _seed_require(value >= lo, seed, field, f">= {lo}")
    if hi is not None:
        _seed_require(value <= hi, seed, field, f"<= {hi}")
    return value


def _verified_table_shape(table, seed, field):
    _seed_require(isinstance(table, (list, tuple)) and len(table) == 3
                  and all(isinstance(row, (list, tuple)) and len(row) == 3
                          for row in table), seed, field, "3x3 table required")
    for i in range(3):
        for j in range(3):
            _seed_int(table[i][j], seed, f"{field}[{i}][{j}]", lo=0)
    return table


def _verified_table3(table, seed, field, expected_total):
    _verified_table_shape(table, seed, field)
    total = sum(sum(row) for row in table)
    _seed_require(total == expected_total, seed, field,
                  f"total {total} != {expected_total}")
    return score.contrast_table_stats(table)


def _verified_pair_count(obj, seed, field, expected_n=score.PAIRS):
    _seed_require(isinstance(obj, dict)
                  and set(obj) == {"n_pairs", "pair_valid", "double_count"},
                  seed, field, "pair count fields")
    n = _seed_int(obj["n_pairs"], seed, f"{field}.n_pairs", lo=0)
    _seed_require(n == expected_n, seed, f"{field}.n_pairs",
                  f"{n} != {expected_n}")
    valid = _seed_int(obj["pair_valid"], seed, f"{field}.pair_valid", lo=0,
                      hi=n)
    _seed_int(obj["double_count"], seed, f"{field}.double_count", lo=0,
              hi=valid)
    return n, valid, obj["double_count"]


def _verified_single_scope(scope, seed, field):
    _seed_require(isinstance(scope, dict), seed, field, "dict required")
    for key in ("n", "valid", "missing", "hits", "rejections"):
        _seed_require(key in scope, seed, f"{field}.{key}", "missing")
    n = _seed_int(scope["n"], seed, f"{field}.n", lo=0)
    valid = _seed_int(scope["valid"], seed, f"{field}.valid", lo=0, hi=n)
    missing = _seed_int(scope["missing"], seed, f"{field}.missing", lo=0, hi=n)
    hits = _seed_int(scope["hits"], seed, f"{field}.hits", lo=0, hi=valid)
    _seed_require(missing == n - valid, seed, f"{field}.missing",
                  f"{missing} != {n - valid}")
    rejections = scope["rejections"]
    _seed_require(isinstance(rejections, dict)
                  and set(rejections) == set(score.REJECT_KEYS),
                  seed, f"{field}.rejections", "reject key inventory")
    for key in score.REJECT_KEYS:
        _seed_int(rejections[key], seed, f"{field}.rejections.{key}",
                  lo=0, hi=n)
    _seed_require(scope.get("coverage") == (valid / n if n else None),
                  seed, f"{field}.coverage", "does not match valid/n")
    _seed_require(scope.get("hit_rate") == (hits / n if n else None),
                  seed, f"{field}.hit_rate", "does not match hits/n")
    return n, valid, hits, missing, rejections


def _verify_condition_differences(entry, seed, arms):
    diffs = entry.get("condition_differences")
    _seed_require(isinstance(diffs, dict) and set(diffs) == set(arms),
                  seed, "condition_differences.arms", "arm inventory")
    for arm in arms:
        arm_diff = diffs[arm]
        _seed_require(isinstance(arm_diff, dict)
                      and set(arm_diff) == {"steps", "continuous"},
                      seed, f"condition_differences.{arm}", "fields")
        arm_cond = entry["arms"][arm]["conditions"]
        steps = arm_diff["steps"]
        _seed_require(isinstance(steps, dict)
                      and set(steps) == {str(i) for i in range(1, 11)},
                      seed, f"condition_differences.{arm}.steps", "inventory")
        for step in range(1, 11):
            ks = str(step)
            block = steps[ks]
            _seed_require(isinstance(block, dict)
                          and set(block) == {"single", "pairs"},
                          seed, f"condition_differences.{arm}.steps.{ks}",
                          "fields")
            _seed_require(isinstance(block["single"], dict)
                          and set(block["single"]) == {"overall", "slow", "fast"},
                          seed, f"condition_differences.{arm}.steps.{ks}.single",
                          "scope inventory")
            for scope in ("overall", "slow", "fast"):
                got = block["single"][scope]
                field = f"condition_differences.{arm}.steps.{ks}.single.{scope}"
                _seed_require(isinstance(got, dict)
                              and set(got) == {"hits_delta", "valid_delta"},
                              seed, field, "fields")
                c = arm_cond["clear"]["steps"][ks]["single"][scope]
                n = arm_cond["noisy"]["steps"][ks]["single"][scope]
                _seed_int(got["hits_delta"], seed, f"{field}.hits_delta")
                _seed_int(got["valid_delta"], seed, f"{field}.valid_delta")
                _seed_require(got["hits_delta"] == c["hits"] - n["hits"],
                              seed, f"{field}.hits_delta", "mismatch")
                _seed_require(got["valid_delta"] == c["valid"] - n["valid"],
                              seed, f"{field}.valid_delta", "mismatch")
            _seed_require(isinstance(block["pairs"], dict)
                          and set(block["pairs"]) == {"S", "O"},
                          seed, f"condition_differences.{arm}.steps.{ks}.pairs",
                          "kind inventory")
            for kind in ("S", "O"):
                got = block["pairs"][kind]
                field = f"condition_differences.{arm}.steps.{ks}.pairs.{kind}"
                _seed_require(isinstance(got, dict)
                              and set(got) == {"double_delta",
                                               "pair_valid_delta"},
                              seed, field, "fields")
                c = arm_cond["clear"]["steps"][ks]["pairs"][kind]
                n = arm_cond["noisy"]["steps"][ks]["pairs"][kind]
                _seed_int(got["double_delta"], seed, f"{field}.double_delta")
                _seed_int(got["pair_valid_delta"], seed,
                          f"{field}.pair_valid_delta")
                _seed_require(got["double_delta"]
                              == c["double_count"] - n["double_count"],
                              seed, f"{field}.double_delta", "mismatch")
                _seed_require(got["pair_valid_delta"]
                              == c["pair_valid"] - n["pair_valid"],
                              seed, f"{field}.pair_valid_delta", "mismatch")
        cont = arm_diff["continuous"]
        _seed_require(isinstance(cont, dict) and set(cont) == {"S", "O"},
                      seed, f"condition_differences.{arm}.continuous", "kinds")
        for kind in ("S", "O"):
            got_kind = cont[kind]
            field_kind = f"condition_differences.{arm}.continuous.{kind}"
            windows = arm_cond["clear"]["pairs"][kind]["continuous"]
            _seed_require(isinstance(got_kind, dict)
                          and set(got_kind) == set(windows),
                          seed, field_kind, "window inventory")
            for label in windows:
                got = got_kind[label]
                field = f"{field_kind}.{label}"
                _seed_require(isinstance(got, dict)
                              and set(got) == {"double_delta",
                                               "pair_valid_delta"},
                              seed, field, "fields")
                c = arm_cond["clear"]["pairs"][kind]["continuous"][label]
                n = arm_cond["noisy"]["pairs"][kind]["continuous"][label]
                _seed_int(got["double_delta"], seed, f"{field}.double_delta")
                _seed_int(got["pair_valid_delta"], seed,
                          f"{field}.pair_valid_delta")
                _seed_require(got["double_delta"]
                              == c["double_count"] - n["double_count"],
                              seed, f"{field}.double_delta", "mismatch")
                _seed_require(got["pair_valid_delta"]
                              == c["pair_valid"] - n["pair_valid"],
                              seed, f"{field}.pair_valid_delta", "mismatch")


def _verify_bc_transpose(contrasts, seed):
    conditions = set(score.CONDITIONS)
    step_keys = {str(i) for i in range(1, 11)}
    for name in ("B_vs_C", "C_vs_B"):
        _seed_require(isinstance(contrasts[name].get("T_tables"), dict)
                      and set(contrasts[name]["T_tables"]) == conditions,
                      seed, f"contrasts.{name}.T_tables",
                      "condition inventory")
        _seed_require(isinstance(contrasts[name].get("stepwise"), dict)
                      and set(contrasts[name]["stepwise"]) == conditions,
                      seed, f"contrasts.{name}.stepwise",
                      "condition inventory")
        for condition in score.CONDITIONS:
            _seed_require(
                isinstance(contrasts[name]["stepwise"][condition], dict)
                and set(contrasts[name]["stepwise"][condition]) == step_keys,
                seed, f"contrasts.{name}.stepwise.{condition}",
                "step inventory")
            for step in range(1, 11):
                ks = str(step)
                _seed_require(
                    isinstance(contrasts[name]["stepwise"][condition][ks], dict)
                    and set(contrasts[name]["stepwise"][condition][ks])
                    == {"single_overall", "pair_S"},
                    seed,
                    f"contrasts.{name}.stepwise.{condition}.{ks}",
                    "fields")
    for condition in score.CONDITIONS:
        bc = contrasts["B_vs_C"]["T_tables"][condition]
        cb = contrasts["C_vs_B"]["T_tables"][condition]
        _verified_table_shape(bc, seed,
                              f"contrasts.B_vs_C.T_tables.{condition}")
        _verified_table_shape(cb, seed,
                              f"contrasts.C_vs_B.T_tables.{condition}")
        for i in range(3):
            for j in range(3):
                _seed_require(
                    cb[i][j] == bc[j][i], seed,
                    f"contrasts.C_vs_B.T_tables.{condition}[{i}][{j}]",
                    f"not transpose of B_vs_C[{j}][{i}]")
    for condition in score.CONDITIONS:
        for step in range(1, 11):
            ks = str(step)
            for key in ("single_overall", "pair_S"):
                bc_t = (contrasts["B_vs_C"]["stepwise"][condition][ks][key])
                cb_t = (contrasts["C_vs_B"]["stepwise"][condition][ks][key])
                _verified_table_shape(
                    bc_t, seed,
                    f"contrasts.B_vs_C.stepwise.{condition}.{ks}.{key}")
                _verified_table_shape(
                    cb_t, seed,
                    f"contrasts.C_vs_B.stepwise.{condition}.{ks}.{key}")
                for i in range(3):
                    for j in range(3):
                        _seed_require(
                            cb_t[i][j] == bc_t[j][i], seed,
                            f"contrasts.C_vs_B.stepwise.{condition}.{ks}."
                            f"{key}[{i}][{j}]",
                            f"not transpose of B_vs_C[{j}][{i}]")


def _verify_per_seed(per_seed, seeds, arms):
    require(set(per_seed) == {str(s) for s in seeds}, "seed inventory")
    contrast_names = ("B_vs_A", "C_vs_A", "B_vs_C", "C_vs_B")
    change_labels = ("H8", "H9", "H10", "H6_H10", "H9_H10",
                     "H6_H8", "H1_H10")
    for seed in seeds:
        entry = per_seed[str(seed)]
        _seed_require(isinstance(entry, dict), seed, "entry")
        _seed_require(entry.get("seed") == seed, seed, "seed")
        _seed_require(isinstance(entry.get("arms"), dict)
                      and set(entry["arms"]) == set(arms),
                      seed, "arms.inventory")
        for arm in arms:
            block = entry["arms"][arm]
            _seed_require(isinstance(block, dict), seed, f"arms.{arm}")
            readout = block.get("readout")
            field = f"arms.{arm}.readout"
            _seed_require(isinstance(readout, dict), seed, field, "missing")
            total = _seed_int(readout.get("total"), seed, f"{field}.total")
            _seed_require(total == score.READOUT_TOTAL, seed, f"{field}.total",
                          f"{total} != {score.READOUT_TOTAL}")
            valid = _seed_int(readout.get("valid"), seed, f"{field}.valid",
                              lo=0, hi=total)
            hits = _seed_int(readout.get("hits"), seed, f"{field}.hits",
                             lo=0, hi=valid)
            _seed_require(type(readout.get("ok")) is bool, seed,
                          f"{field}.ok", "bool required")
            _seed_require(readout["ok"] == (valid == total and hits == total),
                          seed, f"{field}.ok", "does not match counts")
            if "rejections" in readout:
                rej = readout["rejections"]
                _seed_require(isinstance(rej, dict)
                              and set(rej) == set(score.REJECT_KEYS),
                              seed, f"{field}.rejections", "key inventory")
                for key in score.REJECT_KEYS:
                    _seed_int(rej[key], seed, f"{field}.rejections.{key}",
                              lo=0, hi=total)
            conditions = block.get("conditions")
            _seed_require(isinstance(conditions, dict)
                          and set(conditions) == set(score.CONDITIONS),
                          seed, f"arms.{arm}.conditions", "condition inventory")
            for condition in score.CONDITIONS:
                cpath = f"arms.{arm}.conditions.{condition}"
                cond = conditions[condition]
                _seed_require(isinstance(cond, dict)
                              and set(cond) == {"steps", "pairs"},
                              seed, cpath, "fields")
                steps = cond["steps"]
                _seed_require(isinstance(steps, dict)
                              and set(steps) == {str(i)
                                                 for i in range(1, 11)},
                              seed, f"{cpath}.steps", "inventory")
                for step in range(1, 11):
                    ks = str(step)
                    spath = f"{cpath}.steps.{ks}"
                    data_step = steps[ks]
                    _seed_require(isinstance(data_step, dict)
                                  and set(data_step) == {"single", "pairs"},
                                  seed, spath, "fields")
                    _seed_require(isinstance(data_step["single"], dict)
                                  and set(data_step["single"])
                                  == {"overall", "slow", "fast"},
                                  seed, f"{spath}.single", "scope inventory")
                    scopes = {}
                    for scope in ("overall", "slow", "fast"):
                        scopes[scope] = _verified_single_scope(
                            data_step["single"][scope], seed,
                            f"{spath}.single.{scope}")
                        if scope == "overall":
                            _seed_require(scopes[scope][0] == score.ROWS,
                                          seed, f"{spath}.single.overall.n",
                                          f"{scopes[scope][0]} != {score.ROWS}")
                        else:
                            _seed_require(scopes[scope][0] == score.ROWS // 2,
                                          seed, f"{spath}.single.{scope}.n",
                                          f"{scopes[scope][0]} != {score.ROWS // 2}")
                    o, sl, fa = (scopes[s] for s in ("overall", "slow", "fast"))
                    for idx, key in ((0, "n"), (1, "valid"), (2, "hits"),
                                     (3, "missing")):
                        _seed_require(o[idx] == sl[idx] + fa[idx], seed,
                                      f"{spath}.single.overall.{key}",
                                      "not slow+fast")
                    for key in score.REJECT_KEYS:
                        _seed_require(o[4][key] == sl[4][key] + fa[4][key],
                                      seed, f"{spath}.single.overall.rejections.{key}",
                                      "not slow+fast")
                    _seed_require(isinstance(data_step["pairs"], dict)
                                  and set(data_step["pairs"]) == {"S", "O"},
                                  seed, f"{spath}.pairs", "kind inventory")
                    for kind in ("S", "O"):
                        _verified_pair_count(
                            data_step["pairs"][kind], seed,
                            f"{spath}.pairs.{kind}")
                pairs_top = cond["pairs"]
                _seed_require(isinstance(pairs_top, dict)
                              and set(pairs_top) == {"S", "O"},
                              seed, f"{cpath}.pairs", "kind inventory")
                for kind in ("S", "O"):
                    kind_block = pairs_top[kind]
                    kpath = f"{cpath}.pairs.{kind}"
                    _seed_require(isinstance(kind_block, dict)
                                  and set(kind_block)
                                  == {"steps", "continuous"},
                                  seed, kpath, "fields")
                    psteps = kind_block["steps"]
                    _seed_require(isinstance(psteps, dict)
                                  and set(psteps) == {str(i)
                                                      for i in range(1, 11)},
                                  seed, f"{kpath}.steps", "inventory")
                    for step in range(1, 11):
                        ks = str(step)
                        stored = psteps[ks]
                        _seed_require(isinstance(stored, dict)
                                      and set(stored) == {"pair_valid",
                                                          "double_count"},
                                      seed, f"{kpath}.steps.{ks}",
                                      "pair summary fields")
                        pv = _seed_int(stored["pair_valid"], seed,
                                       f"{kpath}.steps.{ks}.pair_valid",
                                       lo=0, hi=score.PAIRS)
                        _seed_int(stored["double_count"], seed,
                                  f"{kpath}.steps.{ks}.double_count",
                                  lo=0, hi=pv)
                        step_pair = steps[ks]["pairs"][kind]
                        for key in ("pair_valid", "double_count"):
                            _seed_require(stored[key] == step_pair[key], seed,
                                          f"{kpath}.steps.{ks}.{key}",
                                          "does not match per-step pairs block")
                    continuous = kind_block["continuous"]
                    expected_windows = {"H6_H8", "H6_H10", "H9_H10",
                                        "H1_H10"}
                    _seed_require(isinstance(continuous, dict)
                                  and set(continuous) == expected_windows,
                                  seed, f"{kpath}.continuous",
                                  "window inventory")
                    for label in expected_windows:
                        _verified_pair_count(
                            continuous[label], seed,
                            f"{kpath}.continuous.{label}")
                    for smaller, bigger in (
                            ("H6_H10", "H6_H8"), ("H6_H10", "H9_H10"),
                            ("H1_H10", "H6_H10"), ("H1_H10", "H6_H8"),
                            ("H1_H10", "H9_H10")):
                        for key in ("pair_valid", "double_count"):
                            _seed_require(
                                continuous[smaller][key]
                                <= continuous[bigger][key], seed,
                                f"{kpath}.continuous.{smaller}.{key}",
                                f"exceeds {bigger}.{key}")
        contrasts = entry.get("contrasts")
        _seed_require(isinstance(contrasts, dict)
                      and set(contrasts) == set(contrast_names),
                      seed, "contrasts.inventory")
        for name in contrast_names:
            _seed_require(isinstance(contrasts[name], dict)
                          and set(contrasts[name]) == {
                              "T_tables", "T_stats", "stepwise",
                              "changes", "harm"},
                          seed, f"contrasts.{name}", "fields")
        _verify_bc_transpose(contrasts, seed)
        for name in contrast_names:
            cpath = f"contrasts.{name}"
            contrast = contrasts[name]
            _seed_require(isinstance(contrast, dict)
                          and set(contrast) == {"T_tables", "T_stats",
                                                "stepwise", "changes", "harm"},
                          seed, cpath, "fields")
            for key in ("T_tables", "T_stats", "stepwise", "changes"):
                _seed_require(
                    isinstance(contrast[key], dict)
                    and set(contrast[key]) == set(score.CONDITIONS),
                    seed, f"{cpath}.{key}", "condition inventory")
            cand_arm, ref_arm = name.split("_vs_")
            for condition in score.CONDITIONS:
                cond_path = f"{cpath}.T_tables.{condition}"
                table = (contrast["T_tables"].get(condition)
                         if isinstance(contrast["T_tables"], dict) else None)
                stats = _verified_table3(table, seed, cond_path, score.PAIRS)
                stored = contrast["T_stats"].get(condition)
                _seed_require(isinstance(stored, dict)
                              and set(stored) == set(stats),
                              seed, f"{cpath}.T_stats.{condition}",
                              "field inventory")
                for key, expected in stats.items():
                    _seed_int(stored[key], seed,
                              f"{cpath}.T_stats.{condition}.{key}")
                    _seed_require(stored[key] == expected, seed,
                                  f"{cpath}.T_stats.{condition}.{key}",
                                  f"{stored[key]} != {expected}")
                for role, arm, t_key, v_key in (
                        ("candidate", cand_arm, "candidate_T", "candidate_V"),
                        ("reference", ref_arm, "reference_T", "reference_V")):
                    cont = (entry["arms"][arm]["conditions"][condition]
                            ["pairs"]["S"]["continuous"]["H6_H8"])
                    _seed_require(stats[t_key] == cont["double_count"], seed,
                                  f"{cpath}.T_stats.{condition}.{t_key}",
                                  f"arm {arm} H6_H8 double_count mismatch")
                    _seed_require(stats[v_key] == cont["pair_valid"], seed,
                                  f"{cpath}.T_stats.{condition}.{v_key}",
                                  f"arm {arm} H6_H8 pair_valid mismatch")
                sw_cond = contrast["stepwise"].get(condition)
                _seed_require(isinstance(sw_cond, dict)
                              and set(sw_cond) == {str(i)
                                                   for i in range(1, 11)},
                              seed, f"{cpath}.stepwise.{condition}",
                              "step inventory")
                for step in range(1, 11):
                    ks = str(step)
                    sw_step = sw_cond[ks]
                    _seed_require(isinstance(sw_step, dict)
                                  and set(sw_step) == {"single_overall",
                                                       "pair_S"},
                                  seed,
                                  f"{cpath}.stepwise.{condition}.{ks}",
                                  "fields")
                    arm_c = entry["arms"][cand_arm]["conditions"][condition]
                    arm_r = entry["arms"][ref_arm]["conditions"][condition]
                    c_single = arm_c["steps"][ks]["single"]["overall"]
                    r_single = arm_r["steps"][ks]["single"]["overall"]
                    _seed_require(c_single["n"] == r_single["n"], seed,
                                  f"{cpath}.stepwise.{condition}.{ks}.single_overall",
                                  "candidate/reference n mismatch")
                    tfield = (f"{cpath}.stepwise.{condition}.{ks}"
                              ".single_overall")
                    tstats = _verified_table3(
                        sw_step["single_overall"], seed, tfield,
                        c_single["n"])
                    for label, stat_key, source in (
                            ("candidate hits", "candidate_T", c_single["hits"]),
                            ("candidate valid", "candidate_V", c_single["valid"]),
                            ("reference hits", "reference_T", r_single["hits"]),
                            ("reference valid", "reference_V", r_single["valid"])):
                        _seed_require(tstats[stat_key] == source, seed,
                                      f"{tfield}.{stat_key}",
                                      f"{label} {tstats[stat_key]} != {source}")
                    _seed_require(c_single["n"] - tstats["candidate_V"]
                                  == c_single["missing"], seed,
                                  f"{tfield}.candidate_missing",
                                  "does not match missing")
                    _seed_require(c_single["n"] - tstats["reference_V"]
                                  == r_single["missing"], seed,
                                  f"{tfield}.reference_missing",
                                  "does not match missing")
                    pfield = f"{cpath}.stepwise.{condition}.{ks}.pair_S"
                    c_pair = arm_c["steps"][ks]["pairs"]["S"]
                    r_pair = arm_r["steps"][ks]["pairs"]["S"]
                    _seed_require(c_pair["n_pairs"] == r_pair["n_pairs"],
                                  seed, pfield, "n_pairs mismatch")
                    pstats = _verified_table3(
                        sw_step["pair_S"], seed, pfield, c_pair["n_pairs"])
                    for label, stat_key, source in (
                            ("candidate double", "candidate_T",
                             c_pair["double_count"]),
                            ("candidate pair_valid", "candidate_V",
                             c_pair["pair_valid"]),
                            ("reference double", "reference_T",
                             r_pair["double_count"]),
                            ("reference pair_valid", "reference_V",
                             r_pair["pair_valid"])):
                        _seed_require(pstats[stat_key] == source, seed,
                                      f"{pfield}.{stat_key}",
                                      f"{label} {pstats[stat_key]} != {source}")
                changes = contrast["changes"].get(condition)
                _seed_require(isinstance(changes, dict)
                              and set(changes) == set(change_labels),
                              seed, f"{cpath}.changes.{condition}",
                              "label inventory")
                for label in change_labels:
                    ch_path = f"{cpath}.changes.{condition}.{label}"
                    block = changes[label]
                    _seed_require(isinstance(block, dict)
                                  and set(block) == {"candidate",
                                                     "reference",
                                                     "double_delta",
                                                     "pair_valid_delta"},
                                  seed, ch_path, "fields")
                    if label in ("H8", "H9", "H10"):
                        step = str(int(label[1:]))
                        c_src = (entry["arms"][cand_arm]["conditions"]
                                 [condition]["steps"][step]["pairs"]["S"])
                        r_src = (entry["arms"][ref_arm]["conditions"]
                                 [condition]["steps"][step]["pairs"]["S"])
                    else:
                        c_src = (entry["arms"][cand_arm]["conditions"]
                                 [condition]["pairs"]["S"]["continuous"][label])
                        r_src = (entry["arms"][ref_arm]["conditions"]
                                 [condition]["pairs"]["S"]["continuous"][label])
                    _verified_pair_count(block["candidate"], seed,
                                         f"{ch_path}.candidate")
                    _verified_pair_count(block["reference"], seed,
                                         f"{ch_path}.reference")
                    for role, src in (("candidate", c_src),
                                      ("reference", r_src)):
                        for key in ("n_pairs", "pair_valid", "double_count"):
                            _seed_require(block[role][key] == src[key], seed,
                                          f"{ch_path}.{role}.{key}",
                                          f"does not match arm counts")
                    expected_dd = (block["candidate"]["double_count"]
                                   - block["reference"]["double_count"])
                    expected_vd = (block["candidate"]["pair_valid"]
                                   - block["reference"]["pair_valid"])
                    _seed_int(block["double_delta"], seed,
                              f"{ch_path}.double_delta")
                    _seed_int(block["pair_valid_delta"], seed,
                              f"{ch_path}.pair_valid_delta")
                    _seed_require(block["double_delta"] == expected_dd, seed,
                                  f"{ch_path}.double_delta",
                                  f"{block['double_delta']} != {expected_dd}")
                    _seed_require(block["pair_valid_delta"] == expected_vd,
                                  seed, f"{ch_path}.pair_valid_delta",
                                  f"{block['pair_valid_delta']} != {expected_vd}")
        _verify_condition_differences(entry, seed, arms)
    return True

def verify(out_dir, plan_pin, manifest_pin):
    require(out_dir.is_dir() and not out_dir.is_symlink(),
            "missing output dir")
    for stage in ("prepare", "train", "calibrate", "parity", "score"):
        _verify_claim(out_dir, stage, plan_pin)
    plan = _read_lock(out_dir / "plan.json", plan_pin)
    manifest = _read_lock(out_dir / "manifest.json", manifest_pin)
    require(manifest.get("version") == VERSION
            and manifest.get("plan_pin") == plan_pin
            and set(manifest.get("files", {})) == {
                "plan.json", "train.json", "calibration.json",
                "parity.json", "summary.json"}
            and manifest.get("files", {}).get("plan.json") == plan_pin
            and manifest.get("train_pin")
            == manifest["files"].get("train.json")
            and manifest.get("calibration_pin")
            == manifest["files"].get("calibration.json")
            and manifest.get("parity_pin")
            == manifest["files"].get("parity.json")
            and manifest.get("summary_pin")
            == manifest["files"].get("summary.json"),
            "manifest chain mismatch")
    train_s = _read_lock(out_dir / "train.json",
                         manifest["files"]["train.json"])
    cal_s = _read_lock(out_dir / "calibration.json",
                       manifest["files"]["calibration.json"])
    parity_s = _read_lock(out_dir / "parity.json",
                          manifest["files"]["parity.json"])
    summary = _read_lock(out_dir / "summary.json",
                         manifest["files"]["summary.json"])
    require(train_s.get("plan_pin") == plan_pin
            and cal_s.get("plan_pin") == plan_pin
            and cal_s.get("train_pin") == manifest["files"]["train.json"]
            and parity_s.get("plan_pin") == plan_pin
            and parity_s.get("train_pin") == manifest["files"]["train.json"]
            and parity_s.get("calibration_pin")
            == manifest["files"]["calibration.json"]
            and parity_s.get("passed") is True
            and summary.get("plan_pin") == plan_pin
            and summary.get("train_pin") == manifest["files"]["train.json"]
            and summary.get("calibration_pin")
            == manifest["files"]["calibration.json"]
            and summary.get("parity_pin") == manifest["files"]["parity.json"]
            and summary.get("version") == VERSION
            and summary.get("base") == BASE
            and summary.get("commit") == plan.get("commit"),
            "stage pin chain mismatch")
    for name, digest in manifest["files"].items():
        sidecar = out_dir / name.replace(".json", ".sha256")
        require(sidecar.is_file() and not sidecar.is_symlink()
                and sidecar.read_text(encoding="utf-8")
                == f"{digest}  {name}\n",
                f"sidecar pin mismatch: {name}")
    require(summary.get("rules") == plan.get("rules")
            and summary.get("environment") == plan.get("environment")
            and summary.get("optimizer_updates") == 0
            and summary.get("training_permission") is False,
            "summary metadata mismatch")
    baselines = summary.get("baselines")
    require(isinstance(baselines, dict) and baselines.get("ok") is True
            and baselines.get("analytic_hits") == score.READOUT_TOTAL
            and baselines.get("pixel_cv_hits") == {
                c: score.READOUT_TOTAL for c in score.CONDITIONS}
            and baselines.get("static_hits") == {
                c: 0 for c in score.CONDITIONS},
            "baseline summary mismatch")
    require(summary.get("parity", {}).get("passed") is True,
            "parity summary mismatch")
    require(set(summary["per_seed"]) == {str(s) for s in data.SEEDS},
            "per-seed key set")
    for entry in summary["per_seed"].values():
        diffs = entry.get("condition_differences")
        require(isinstance(diffs, dict) and set(diffs) == set(train.ARMS)
                and all(isinstance(diffs[a], dict) for a in train.ARMS),
                "condition difference report missing")
    _verify_per_seed(summary["per_seed"], data.SEEDS, train.ARMS)
    recomputed = score.decide(
        summary["per_seed"], baselines_ok=summary["baselines"]["ok"],
        parity_ok=summary["parity"]["passed"])
    require(summary["decision"] == recomputed,
            "decision recomputation mismatch")
    _claim(out_dir, "verify", plan_pin)
    verification = dict(
        version=VERSION, plan_pin=plan_pin, manifest_pin=manifest_pin,
        summary_pin=manifest["files"]["summary.json"],
        verified=True, recomputed_decision=summary["decision"],
        optimizer_updates=0, inference_repeated=False,
        old_archive_reads=0,
    )
    ver_pin = _write_new_json(out_dir / "verification.json", verification)
    _write_new_pin(out_dir / "verification.sha256", ver_pin)
    return dict(verified=True, verification_pin=ver_pin,
                plan_pin=plan_pin, manifest_pin=manifest_pin,
                summary_pin=manifest["files"]["summary.json"],
                decision={k: summary["decision"][k] for k in (
                    "decision_label", "primary_supported", "tradeoff",
                    "insufficient_headroom", "readout_unresolved",
                    "follow_up", "beyond_horizon_supported",
                    "full_backprop_extra_supported", "next_step",
                    "training_permission")},
                optimizer_updates=0, inference_repeated=False)


def self_test():
    audit = data.audit()
    probe = train.gradient_probe("cpu")
    checks = score.synthetic_checks()
    par_base = score.make_base(data.parity(), pairs_s=data.parity_pairs())
    baselines = score.verify_baselines(par_base)
    return dict(
        audit=audit, gradient_probe=probe, synthetic=checks,
        parity_baselines_ok=baselines["ok"],
        optimizer_updates=0, formal_split_drawn=False,
        archive_reads=0,
    )


def preflight(device="cpu"):
    require(device in ("cpu", "cuda"), "bad device")
    audit = data.audit()
    tpre = train.preflight(device)
    checks = score.synthetic_checks()
    par_base = score.make_base(data.parity(), pairs_s=data.parity_pairs())
    baselines = score.verify_baselines(par_base)
    env = train.configure(device, cpu_threads=1 if device == "cpu" else 6)
    return dict(
        environment=env, audit=audit, gradient_preflight=tpre,
        synthetic=checks, parity_baselines_ok=baselines["ok"],
        optimizer_updates=0, formal_split_drawn=False,
        archive_reads=0,
    )


def main(argv=None):
    parser = argparse.ArgumentParser(prog="motion_v740_run")
    sub = parser.add_subparsers(dest="stage", required=True)
    sub.add_parser("self-test")
    p = sub.add_parser("preflight")
    p.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    p = sub.add_parser("prepare")
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--device", choices=("cpu", "cuda"), default="cuda")
    p = sub.add_parser("train")
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--pin", required=True)
    p.add_argument("--device", choices=("cpu", "cuda"), default="cuda")
    p = sub.add_parser("calibrate")
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--pin", required=True)
    p.add_argument("--train-pin", required=True)
    p = sub.add_parser("parity")
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--pin", required=True)
    p.add_argument("--train-pin", required=True)
    p.add_argument("--calibration-pin", required=True)
    p.add_argument("--device", choices=("cpu", "cuda"), default="cuda")
    p = sub.add_parser("score")
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--pin", required=True)
    p.add_argument("--train-pin", required=True)
    p.add_argument("--calibration-pin", required=True)
    p.add_argument("--parity-pin", required=True)
    p.add_argument("--device", choices=("cpu", "cuda"), default="cuda")
    p = sub.add_parser("verify")
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--plan-pin", required=True)
    p.add_argument("--manifest-pin", required=True)
    args = parser.parse_args(argv)
    if args.stage == "self-test":
        result = self_test()
    elif args.stage == "preflight":
        result = preflight(args.device)
    elif args.stage == "prepare":
        result = prepare(args.out, device=args.device)
    elif args.stage == "train":
        result = train_stage(args.out, args.pin, args.device)
    elif args.stage == "calibrate":
        result = calibrate_stage(args.out, args.pin, args.train_pin)
    elif args.stage == "parity":
        result = parity_stage(args.out, args.pin, args.train_pin,
                              args.calibration_pin, args.device)
    elif args.stage == "score":
        result = score_stage(args.out, args.pin, args.train_pin,
                             args.calibration_pin, args.parity_pin,
                             args.device)
    else:
        result = verify(args.out, args.plan_pin, args.manifest_pin)
    print(json.dumps(result, allow_nan=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
