# SPDX-FileCopyrightText: 2026 ljm-233
# SPDX-License-Identifier: AGPL-3.0-only
"""V7.4.1 staged frozen diagnostic runner.

self-test -> preflight -> lock -> calibrate -> diagnose -> verify
"""
import argparse
from contextlib import contextmanager
from copy import deepcopy
from hashlib import sha256
import json
import math
import subprocess
import sys
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter

import torch

from experiments import motion_v2_data as base_data
from experiments import motion_v740_data as d740
from experiments import motion_v740_run as r740
from experiments import motion_v740_score as s740
from experiments import motion_v740_train as tr740
from experiments import motion_v2_score as calibrator
from experiments import motion_v741 as core
from experiments import two_frame_motion as v1
from experiments.motion_v2_data import require

REPO = Path(__file__).resolve().parents[1]
VERSION = core.VERSION
BASE = core.BASE_V740
NAV_BASE = core.NAV_BASE
STAGES = ("self-test", "preflight", "lock", "calibrate",
          "diagnose", "verify")
V740_VERSION = "genesis-motion-v7.4.0"
V741_WEIGHTS = tuple((seed, arm) for seed in core.SEEDS
                     for arm in core.TRAINED_ARMS)
V741_MODELS = tuple((seed, arm) for seed in core.SEEDS
                    for arm in core.ARMS)
GROUPS = ("all", "learned_image", "transition", "predict_delta")


def _git(*args):
    return subprocess.check_output(["git", *args], cwd=REPO, text=True)


def _json_bytes(obj):
    return (json.dumps(obj, indent=2, allow_nan=False) + "\n").encode()


def _write_json(path, obj):
    path.parent.mkdir(parents=True, exist_ok=True)
    raw = _json_bytes(obj)
    with path.open("x", encoding="utf-8") as stream:
        stream.write(raw.decode())
    path.chmod(0o400)
    return sha256(raw).hexdigest()


def _write_pin(path, digest):
    target = path.with_name(path.name.removesuffix(".sha256") + ".json")
    with path.open("x", encoding="utf-8") as stream:
        stream.write(f"{digest}  {target.name}\n")
    path.chmod(0o400)


def _read_pin_json(path, digest):
    return r740._read_lock(path, digest)


@contextmanager
def _cpu_single_thread(restore=6):
    old = torch.get_num_threads()
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    try:
        yield
    finally:
        torch.set_num_threads(restore)
        torch.use_deterministic_algorithms(True)
        require(torch.get_num_threads() == restore,
                "CPU reference thread restore failed")


def _sources():
    modules = (core, base_data, d740, tr740, r740, v1)
    out = {module.__name__: v1.digest(Path(module.__file__))
           for module in modules}
    out["experiments.motion_v741_run"] = v1.digest(Path(__file__))
    return out


def _source_files():
    closure = sorted(REPO.glob("experiments/*.py"))
    extra = REPO / "tests" / "test_shared_visual_v741.py"
    if extra.is_file():
        closure.append(extra)
    return {path.relative_to(REPO).as_posix(): v1.digest(path)
            for path in closure}


def _protocol(environment, old_info=None, require_clean=False,
              public_test=False):
    status = _git("status", "--porcelain")
    head = _git("rev-parse", "HEAD").strip()
    cfg = dict(
        version=VERSION, base_v740=BASE, nav_base=NAV_BASE,
        commit=head, worktree_clean=not status.strip(),
        public_test=bool(public_test),
        stage_order=list(STAGES), rules=dict(
            main=core.MAIN_RULES,
            ridge_lambda_factor=core.RIDGE_LAMBDA_FACTOR,
            standard_deviation_floor=core.STANDARD_DEVIATION_FLOOR,
            feature_dim=core.FEATURE_DIM, classes=core.CLASSES,
            seeds=list(core.SEEDS), arms=list(core.ARMS),
            sources=list(core.SOURCES), times=list(core.TIMES),
            model_batch=core.MODEL_BATCH, radius_m=core.RADIUS_M,
            batch=16, optimizer_updates=0,
            training_authorized=False,
        ),
        environment=environment, geometry=core.geometry_audit(),
        baseline=dict(cal=core.baseline_checks(core.make_base(core.cal_paths())),
                      eval=core.baseline_checks(core.make_base(core.eval_paths()))),
        old_v740=old_info or {},
        sources=_sources(), source_files=_source_files(),
        policy=dict(
            no_claude=True,
            cross_review="read_only_subagent_excluding_claude",
            tools=["local shell", "Python/PyTorch", "git/gh", "fish",
                   "read-only subagents excluding Claude"],
            purposes=["implementation", "public tests", "git/PR",
                      "handoff"],
            repo="ljm-233/project-genesis",
        ),
    )
    if require_clean:
        require(cfg["worktree_clean"] and not status.strip(),
                "formal lock requires clean committed worktree")
    return json.loads(json.dumps(cfg, allow_nan=False))


def _verify_sources(cfg, public_test=False):
    r740.verify_sources(cfg, require_clean=not public_test)


def verify_v740_source_unchanged():
    """Check every V7.4.0 baseline source/test blob is still identical."""
    paths = _git("ls-tree", "-r", "--name-only", BASE,
                 "--", "experiments", "tests").splitlines()
    for rel in paths:
        current = REPO / rel
        require(current.is_file() and not current.is_symlink(),
                f"missing V7.4.0 baseline source {rel}")
        expected = sha256(subprocess_bytes(
            ["git", "-C", str(REPO), "show", f"{BASE}:{rel}"])).hexdigest()
        require(v1.digest(current) == expected,
                f"V7.4.0 baseline source changed {rel}")
    return dict(base_commit=BASE, baseline_source_files=len(paths),
                unchanged=True)


def subprocess_bytes(args):
    return subprocess.check_output(args)


def _old_from_protocol(old_root, protocol):
    info = protocol.get("old_v740", {})
    aggregate_pin = info.get("aggregate_pin")
    old_root = Path(old_root)
    require(old_root.is_dir() and not old_root.is_symlink(),
            "missing V7.4.0 root")
    raw = r740._read_asset_bytes(old_root / "summary.json",
                                 aggregate_pin, "V7.4.0 summary")
    summary = json.loads(raw.decode("utf-8"))
    require(summary.get("version") == V740_VERSION
            and summary.get("commit") == BASE
            and summary.get("plan_pin") == info.get("plan_pin")
            and summary.get("train_pin") == info.get("train_pin")
            and summary.get("calibration_pin") == info.get("calibration_pin"),
            "V7.4.0 aggregate metadata mismatch")
    require(summary.get("optimizer_updates") == 0
            and summary.get("training_permission") is False,
            "V7.4.0 summary permissions")
    decision = summary.get("decision", {})
    require(isinstance(decision, dict)
            and decision.get("decision_label") == "unresolved"
            and decision.get("follow_up") is False,
            "V7.4.0 aggregate decision mismatch")
    train_pin = info["train_pin"]
    cal_pin = info["calibration_pin"]
    train = r740._read_lock(old_root / "train.json", train_pin)
    cal = r740._read_lock(old_root / "calibration.json", cal_pin)
    require(train.get("version") == V740_VERSION
            and cal.get("version") == V740_VERSION
            and train.get("plan_pin") == summary.get("plan_pin")
            and cal.get("plan_pin") == summary.get("plan_pin")
            and cal.get("train_pin") == train_pin,
            "V7.4.0 train/calibration chain mismatch")
    return dict(summary=summary, train=train, cal=cal,
                train_pin=train_pin, calibration_pin=cal_pin,
                plan_pin=summary.get("plan_pin"),
                aggregate_pin=aggregate_pin)


def _load_old_assets(old_root, old):
    handles = r740.verify_all_scoring_assets_or_raise(
        Path(old_root), old["train"], old["cal"])
    require(set(handles["models"]) ==
            {(s, a) for s in core.SEEDS for a in core.TRAINED_ARMS}
            and set(handles["probes"]) == set(handles["models"]),
            "V7.4.0 asset inventory")
    require(len(handles["models"]) == 15 and len(handles["probes"]) == 15,
            "V7.4.0 asset count")
    return handles


def _receipt_map(train):
    require(isinstance(train.get("receipts"), list)
            and len(train["receipts"]) == 15,
            "V7.4.0 receipt count")
    out = {}
    for receipt in train["receipts"]:
        key = (receipt.get("seed"), receipt.get("arm"))
        require(key not in out and key[1] in core.TRAINED_ARMS,
                "V7.4.0 receipt identity")
        out[key] = receipt
    require(set(out) == set(V741_WEIGHTS), "V7.4.0 receipt coverage")
    return out


def _verify_i_inits(train):
    receipts = _receipt_map(train)
    out = {}
    for seed in core.SEEDS:
        inits = {receipts[(seed, arm)].get("init")
                 for arm in core.TRAINED_ARMS}
        require(len(inits) == 1 and next(iter(inits)) is not None,
                "V7.4.0 init mismatch")
        init = next(iter(inits))
        fresh = tr740.fresh(seed)
        require(tr740.initialization_sha(fresh) == init,
                "untrained I init mismatch")
        out[str(seed)] = init
    return out


def _check_out_new(out_dir):
    out_dir = Path(out_dir)
    require(not out_dir.exists() and not out_dir.is_symlink()
            and out_dir.parent.is_dir()
            and not out_dir.resolve().is_relative_to(REPO),
            "use a new output directory outside repo")
    return out_dir


def _stage_setup(out_dir, protocol_pin, stage, device, public_test=False):
    out_dir = Path(out_dir)
    require(out_dir.is_dir() and not out_dir.is_symlink(),
            "missing output dir")
    if public_test:
        require(device == "cpu", "public_test stages use CPU only")
    else:
        require(device == "cuda",
                "formal stages require CUDA; no CPU fallback")
    protocol = r740._read_lock(out_dir / "protocol.json", protocol_pin)
    require(protocol.get("version") == VERSION
            and protocol.get("base_v740") == BASE
            and protocol.get("public_test") == bool(public_test),
            "unexpected protocol version/mode")
    _verify_sources(protocol, public_test=public_test)
    if not public_test:
        require(protocol.get("recovery", {}).get("failed_protocol_pin")
                == FAILED_PROTOCOL, "missing recovery link")
    env = tr740.configure("cpu" if public_test else device, cpu_threads=6)
    require(r740._env_matches(protocol.get("environment"), env),
            "environment changed")
    return protocol, env


def _memory_peak(device):
    if device != "cuda" or not torch.cuda.is_available():
        return None, None
    return (int(torch.cuda.max_memory_allocated()),
            int(torch.cuda.max_memory_reserved()))


def _event_start(device):
    if device == "cpu":
        return None
    require(device == "cuda" and torch.cuda.is_available(), "CUDA timer unavailable")
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    event = torch.cuda.Event(enable_timing=True)
    event.record()
    return event


def _event_end(event, device):
    if device == "cpu":
        require(event is None, "unexpected CPU event")
        return None
    require(device == "cuda" and event is not None, "missing CUDA start event")
    end = torch.cuda.Event(enable_timing=True)
    end.record()
    end.synchronize()
    seconds = float(event.elapsed_time(end)) / 1000.0
    require(math.isfinite(seconds) and seconds >= 0, "invalid CUDA interval")
    return seconds


def _fit_all(features, labels):
    y = core.one_hot(labels)
    out = {}
    for t in core.TIMES:
        out[str(t)] = {}
        for source in core.SOURCES:
            out[str(t)][source] = core.fit_ridge(
                features[source][t], y, source)
    core.validate_probe_slots(out)
    return out


def _slot_metadata(probes):
    rows = []
    for t in core.TIMES:
        for source in core.SOURCES:
            probe = probes[str(t)][source]
            rows.append(dict(
                time=t, source=source, constant=probe["constant"],
                n_columns=len(probe["columns"]), n=probe["n"],
                probe_sha=core._probe_sha(probe),
            ))
    return rows


def _initial_model(seed, device, expected):
    model = tr740.fresh(seed).eval().requires_grad_(False).to(device)
    require(tr740.initialization_sha(model) == expected,
            "I model state mismatch")
    return model


def _calibrate_entries(old, out_dir, device, handles, i_inits, receipts):
    base = core.make_base(core.cal_paths())
    labels = base["labels"]
    local = Path(out_dir) / "local" / "probes_v741"
    if (Path(out_dir) / "local").exists():
        raise ValueError("local directory already exists")
    local.mkdir(parents=True, mode=0o700)
    entries = []
    for seed in core.SEEDS:
        for arm in core.ARMS:
            if arm == "I":
                init = i_inits[str(seed)]
                model = _initial_model(seed, device, init)
                weights = None
                kind = "untrained_init"
            else:
                receipt = receipts[(seed, arm)]
                model = handles["models"][(seed, arm)].to(device)
                init = receipt["init"]
                weights = receipt["weights"]
                kind = "trained"
            extracted = core.extract_model(
                model, base, device=device, batch_size=core.MODEL_BATCH,
                readout_probe=None, collect=False)
            with _cpu_single_thread(6):
                probes = _fit_all(extracted["features"], labels)
            path = local / f"{seed}-{arm}.pt"
            digest = core.save_probes(path, probes)
            entries.append(dict(
                seed=seed, arm=arm, kind=kind, init=init,
                weights=weights, probe_file_digest=digest,
                slot_count=30, slots=_slot_metadata(probes),
            ))
            del model, extracted, probes
    require(len(entries) == 20
            and sum(e["slot_count"] for e in entries) == 600,
            "calibration entry inventory")
    return entries


FAILED_COMMIT = "04df7c60d281a3b4876bad5709e4beb4913d6c98"
FAILED_PROTOCOL = "7b592fa982785c36dd76b3edf501fae594897eeec796bed42688cdc1c955beff"


def _recovery_snapshot(root, out_dir, current):
    """This specific post-fit, pre-receipt failure only. Never write to root."""
    root = Path(root)
    require(root.is_dir() and not root.is_symlink(), "missing failed run")
    root = root.resolve()
    require(Path(out_dir).resolve() == root.with_name(root.name + ".r1"),
            "use the single sibling <failed>.r1")
    prior = r740._read_lock(root / "protocol.json", FAILED_PROTOCOL)
    side = root / "protocol.sha256"
    require(side.is_file() and not side.is_symlink()
            and side.read_bytes() == (FAILED_PROTOCOL + "  protocol.json\n").encode(),
            "failed protocol sidecar")
    require(prior["commit"] == FAILED_COMMIT and prior["public_test"] is False
            and prior["worktree_clean"] is True and current["public_test"] is False
            and current["worktree_clean"] is True, "unexpected failed run")
    require(_git("rev-list", "--parents", "-n", "1", "HEAD").split()
            == [current["commit"], FAILED_COMMIT], "expected direct repair commit")
    # All scientific configuration, assets, geometry and environment stay fixed.
    for key in set(prior) | set(current):
        if key in ("commit", "sources", "source_files"):
            continue
        require(key in prior and key in current
                and _json_bytes(prior[key]) == _json_bytes(current[key]),
                f"recovery protocol drift: {key}")
    for key, exceptions in (
            ("sources", {"experiments.motion_v741_run"}),
            ("source_files", {"experiments/motion_v741_run.py",
                              "tests/test_shared_visual_v741.py"})):
        a, b = prior[key], current[key]
        require(set(a) == set(b) and all(a[k] == b[k] for k in a.keys() - exceptions),
                f"recovery source drift: {key}")
    for stage in ("lock", "calibrate"):
        r740._verify_claim(root, stage, FAILED_PROTOCOL)
    require({p.name for p in (root / "locks").iterdir()}
            == {"lock.lock", "calibrate.lock"}, "unexpected prior locks")
    for stem in ("calibration", "summary", "manifest", "verification"):
        for suffix in (".json", ".sha256"):
            path = root / (stem + suffix)
            require(not path.exists() and not path.is_symlink(),
                    f"unexpected prior receipt: {path.name}")
    folder = root / "local" / "probes_v741"
    require(not (root / "local").is_symlink() and folder.is_dir()
            and not folder.is_symlink()
            and {p.name for p in folder.iterdir()}
            == {f"{s}-{a}.pt" for s, a in V741_MODELS}, "failed probe inventory")
    files, slots = {}, {}
    for seed, arm in V741_MODELS:
        key = f"{seed}-{arm}"
        path = folder / (key + ".pt")
        require(path.is_file() and not path.is_symlink(), "unsafe prior probe")
        files[key] = v1.digest(path)
        probes = core.load_probes(path, files[key])
        rows = _slot_metadata(probes)
        require(len(rows) == 30 and all(row["n"] == 256 for row in rows),
                "failed probe row count")
        slots[key] = [row["probe_sha"] for row in rows]
    return dict(failed_commit=FAILED_COMMIT, failed_protocol_pin=FAILED_PROTOCOL,
                failed_stage="calibrate", reason="missing_cuda_end_event",
                failed_cuda_events_s=None, failed_peak_bytes=None,
                evidence="post_failure_snapshot_only", file_sha256=files,
                slot_sha256=slots, attempt=1)


def _check_recovery_slots(protocol, entries):
    if protocol["public_test"]:
        return
    recovery = protocol["recovery"]
    require(recovery["failed_protocol_pin"] == FAILED_PROTOCOL
            and recovery["failed_commit"] == FAILED_COMMIT
            and recovery["attempt"] == 1, "recovery lineage")
    expected = recovery["slot_sha256"]
    require(len(entries) == len(expected) == len(V741_MODELS)
            and {(e["seed"], e["arm"]) for e in entries} == set(V741_MODELS),
            "recovery model inventory")
    for e in entries:
        key = f'{e["seed"]}-{e["arm"]}'
        require(len(e["slots"]) == 30
                and [row["probe_sha"] for row in e["slots"]] == expected[key],
                f"recalibrated probe mismatch {key}")


def lock_stage(old_root, old_pin, out_dir, device="cuda",
               public_test=False, recover_from=None):
    start = perf_counter()
    out_dir = _check_out_new(out_dir)
    require((recover_from is None) == public_test,
            "formal R1 needs --recover-from; synthetic runs cannot recover")
    if not public_test:
        require(device == "cuda",
                "formal lock requires CUDA; no CPU fallback")
        require(old_pin == core.V740_AGGREGATE_SHA256,
                "V7.4.0 formal aggregate pin mismatch")
    else:
        require(device == "cpu", "public_test lock uses CPU only")
    old_root = Path(old_root)
    require(old_root.is_dir() and not old_root.is_symlink(),
            "missing V7.4.0 root")
    raw = r740._read_asset_bytes(old_root / "summary.json", old_pin,
                                 "V7.4.0 summary")
    summary = json.loads(raw.decode("utf-8"))
    require(summary.get("version") == V740_VERSION
            and summary.get("commit") == BASE
            and summary.get("optimizer_updates") == 0
            and summary.get("training_permission") is False,
            "V7.4.0 summary metadata")
    decision = summary.get("decision", {})
    require(isinstance(decision, dict)
            and decision.get("decision_label") == "unresolved"
            and decision.get("follow_up") is False,
            "V7.4.0 aggregate decision")
    train_pin = summary.get("train_pin")
    cal_pin = summary.get("calibration_pin")
    plan_pin = summary.get("plan_pin")
    require(isinstance(train_pin, str) and isinstance(cal_pin, str)
            and isinstance(plan_pin, str), "V7.4.0 pins missing")
    train = r740._read_lock(old_root / "train.json", train_pin)
    cal = r740._read_lock(old_root / "calibration.json", cal_pin)
    require(train.get("version") == V740_VERSION
            and cal.get("version") == V740_VERSION
            and train.get("plan_pin") == plan_pin
            and cal.get("plan_pin") == plan_pin
            and cal.get("train_pin") == train_pin,
            "V7.4.0 train/calibration chain")
    handles = r740.verify_all_scoring_assets_or_raise(
        old_root, train, cal)
    require(len(handles["models"]) == 15 and len(handles["probes"]) == 15,
            "V7.4.0 asset count")
    _verify_i_inits(train)
    _verify_history_records(_history_records(train))
    verify_v740_source_unchanged()
    env = tr740.configure("cpu" if public_test else device, cpu_threads=6)
    old_info = dict(
        aggregate_pin=old_pin, train_pin=train_pin,
        calibration_pin=cal_pin, plan_pin=plan_pin,
        base_commit=BASE, decision_label="unresolved",
        follow_up=False, weights={
            f"{s}-{a}": _receipt_map(train)[(s, a)]["weights"]
            for s, a in V741_WEIGHTS},
    )
    protocol = _protocol(env, old_info=old_info,
                         require_clean=not public_test,
                         public_test=public_test)
    if not public_test:
        protocol["recovery"] = _recovery_snapshot(recover_from, out_dir, protocol)
    pin = sha256(r740._json_bytes(protocol)).hexdigest()
    out_dir.mkdir(mode=0o700)
    (out_dir / "locks").mkdir(mode=0o700)
    r740._claim(out_dir, "lock", pin)
    written = r740._write_new_json(out_dir / "protocol.json", protocol)
    require(written == pin, "protocol pin changed")
    r740._write_new_pin(out_dir / "protocol.sha256", pin)
    return dict(
        protocol_pin=pin, old_v740=old_info,
        geometry=protocol["geometry"], baseline=protocol["baseline"],
        asset_count=30, slot_count=600,
        environment=env, cost=dict(wall_s=perf_counter() - start),
        optimizer_updates=0, training_authorized=False,
    )


def calibrate_stage(old_root, out_dir, protocol_pin, device="cuda",
                    public_test=False):
    start = perf_counter()
    protocol, env = _stage_setup(
        out_dir, protocol_pin, "calibrate", device, public_test)
    old = _old_from_protocol(old_root, protocol)
    # Asset verification and I init check happen before claiming calibrate.
    handles = _load_old_assets(old_root, old)
    i_inits = _verify_i_inits(old["train"])
    receipts = _receipt_map(old["train"])
    r740._verify_claim(out_dir, "lock", protocol_pin)
    r740._claim(out_dir, "calibrate", protocol_pin)
    stage_device = "cpu" if public_test else device
    event = _event_start(stage_device)
    entries = _calibrate_entries(
        old, out_dir, stage_device, handles, i_inits, receipts)
    events_s = _event_end(event, stage_device)
    peak_alloc, peak_reserved = _memory_peak(stage_device)
    _check_recovery_slots(protocol, entries)
    summary = dict(
        version=VERSION, protocol_pin=protocol_pin,
        old_v740=protocol["old_v740"], rules=protocol["rules"],
        entries=entries, model_count=len(entries), slot_count=600,
        environment=env,
        cost=dict(
            wall_s=perf_counter() - start, device=stage_device,
            cuda_events_s=events_s,
            peak_allocated_bytes=peak_alloc,
            peak_reserved_bytes=peak_reserved,
            sample_rows=len(entries) * 256,
            batch=16, cpu_threads=6, ridge_cpu_threads=1,
            optimizer_updates=0, training_authorized=False),
        optimizer_updates=0, training_authorized=False,
    )
    pin = _write_json(Path(out_dir) / "calibration.json", summary)
    _write_pin(Path(out_dir) / "calibration.sha256", pin)
    return dict(calibration_pin=pin, model_count=len(entries),
                slot_count=600, cost=summary["cost"],
                optimizer_updates=0, training_authorized=False)


def _eval_probes(probes, features, labels):
    out = {}
    row_hits = {}
    preds0 = {}
    for t in core.TIMES:
        out[str(t)] = {}
        row_hits[str(t)] = {}
        pF = probes[str(t)]["F"]
        pR = probes[str(t)]["R"]
        pZ = probes[str(t)]["Z"]
        pairs = {
            "F": (pF, features["F"][t]),
            "R": (pR, features["R"][t]),
            "X": (pR, features["F"][t]),
            "Z": (pZ, features["Z"][t]),
        }
        for name, (probe, x) in pairs.items():
            pred, metrics = core.evaluate_probe(probe, x, labels)
            out[str(t)][name] = metrics
            row_hits[str(t)][name] = pred == labels
            if t == 0:
                preds0[name] = pred
    return out, row_hits, preds0


def _validate_calibration_summary(cal, protocol_pin):
    require(cal.get("version") == VERSION
            and cal.get("protocol_pin") == protocol_pin,
            "calibration version")
    require(cal.get("model_count") == 20 and cal.get("slot_count") == 600,
            "calibration totals")
    entries = cal.get("entries")
    require(isinstance(entries, list) and len(entries) == 20,
            "calibration entries")
    by_key = {}
    for entry in entries:
        key = (entry.get("seed"), entry.get("arm"))
        require(key in V741_MODELS and key not in by_key,
                "calibration identity")
        require(entry.get("slot_count") == 30
                and isinstance(entry.get("slots"), list)
                and len(entry["slots"]) == 30,
                "calibration slot count")
        require(isinstance(entry.get("probe_file_digest"), str)
                and len(entry["probe_file_digest"]) == 64,
                "calibration probe digest")
        require(entry.get("kind") == ("untrained_init" if key[1] == "I"
                                      else "trained")
                and isinstance(entry.get("init"), str)
                and len(entry["init"]) == 64
                and (entry.get("weights") is None if key[1] == "I"
                     else isinstance(entry.get("weights"), str)
                     and len(entry["weights"]) == 64),
                "calibration entry metadata")
        for meta, (t, source) in zip(entry["slots"], [
                (t, source) for t in core.TIMES for source in core.SOURCES]):
            require(isinstance(meta, dict)
                    and set(meta) == {"time", "source", "constant",
                                      "n_columns", "n", "probe_sha"}
                    and meta["time"] == t and meta["source"] == source
                    and type(meta["constant"]) is bool
                    and type(meta["n_columns"]) is int
                    and type(meta["n"]) is int and meta["n"] == 256
                    and isinstance(meta["probe_sha"], str)
                    and len(meta["probe_sha"]) == 64,
                    "calibration slot metadata")
        by_key[key] = entry
    require(set(by_key) == set(V741_MODELS), "calibration coverage")
    return by_key


def _load_calibrated_probes(out_dir, cal_by_key):
    out = {}
    for key in V741_MODELS:
        entry = cal_by_key[key]
        path = (Path(out_dir) / "local" / "probes_v741" /
                f"{key[0]}-{key[1]}.pt")
        probes = core.load_probes(path, entry["probe_file_digest"])
        for meta, (t, source) in zip(entry["slots"], [
                (t, source) for t in core.TIMES for source in core.SOURCES]):
            probe = probes[str(t)][source]
            require(meta == dict(
                time=t, source=source, constant=probe["constant"],
                n_columns=len(probe["columns"]), n=probe["n"],
                probe_sha=core._probe_sha(probe)), "probe metadata mismatch")
        out[key] = probes
    return out


def _diagnose_seed(seed, handles, probes_by_key, base, device, i_inits,
                   receipts):
    labels = base["labels"]
    models = {}
    row_hits = {}
    b_W = None
    for arm in core.ARMS:
        if arm == "I":
            init = i_inits[str(seed)]
            model = _initial_model(seed, device, init)
            weights = None
            readout_probe = None
            kind = "untrained_init"
        else:
            receipt = receipts[(seed, arm)]
            model = handles["models"][(seed, arm)].to(device)
            init = receipt["init"]
            weights = receipt["weights"]
            readout_probe = handles["probes"][(seed, arm)]
            kind = "trained"
        extracted = core.extract_model(
            model, base, device=device, batch_size=core.MODEL_BATCH,
            readout_probe=readout_probe, collect=True)
        probes = probes_by_key[(seed, arm)]
        with _cpu_single_thread(6):
            metrics, hits, preds0 = _eval_probes(
                probes, extracted["features"], labels)
            contraction = core.contraction_summary(
                extracted["latents"], base["pairs_S"])
        row_hits[arm] = hits
        t0_equal = bool(
            torch.equal(preds0["F"], preds0["R"])
            and torch.equal(preds0["F"], preds0["X"]))
        require(t0_equal, "t=0 F/R/X output mismatch")
        # compare metrics as a second equality guard
        require(metrics["0"]["F"] == metrics["0"]["R"]
                and metrics["0"]["F"] == metrics["0"]["X"],
                "t=0 F/R/X metrics mismatch")
        state_sha = (init if arm == "I"
                     else tr740.initialization_sha(model))
        entry = dict(
            kind=kind, init=init, weights=weights, state_sha=state_sha,
            probes=metrics, t0_f_r_x_equal=t0_equal,
            time_match=core.time_match_summary(
                extracted["latents"]["preds"],
                extracted["latents"]["true_enc"],
                extracted["latents"]["last_z"]),
            contraction=contraction,
        )
        if arm != "I":
            entry["coordinate_summary"] = core.coordinate_summary(
                extracted["coord"], base)
            entry["true_readout"] = extracted["true_readout"]
        if arm == "B":
            probe_row_hits = {
                "F0": hits["0"]["F"], "R7": hits["7"]["R"],
                "F7": hits["7"]["F"], "X7": hits["7"]["X"],
                "Z7": hits["7"]["Z"],
                "_true_readout": extracted["true_readout"],
            }
            entry["main_counts"] = core.main_counts_from_B(
                extracted["coord"], probe_row_hits, base)
            b_W = core.state_codes(
                extracted["coord"]["valid"][:, 7],
                extracted["coord"]["hits"][:, 7]) != 0
        models[arm] = entry
        del extracted, probes
    # I contrast and B-W row-wise comparison
    i_hits = row_hits["I"]
    contrast = {"overall_deltas": {}, "B_W_cross": {}}
    endpoints = (("F0", "0", "F"), ("R7", "7", "R"),
                 ("F7", "7", "F"), ("X7", "7", "X"), ("Z7", "7", "Z"))
    for arm in core.TRAINED_ARMS:
        contrast["overall_deltas"][arm] = {
            label: int(row_hits[arm][t][src].sum()
                       - i_hits[t][src].sum())
            for label, t, src in endpoints}
    for label, t, src in (("F7", "7", "F"), ("X7", "7", "X")):
        new = int((b_W & row_hits["B"][t][src]
                   & ~i_hits[t][src]).sum())
        lost = int((b_W & ~row_hits["B"][t][src]
                    & i_hits[t][src]).sum())
        b_only = int((b_W & row_hits["B"][t][src]
                      & ~i_hits[t][src]).sum())
        contrast["B_W_cross"][label] = dict(
            n=int(b_W.sum()), B_hit=int(row_hits["B"][t][src][b_W].sum()),
            I_hit=int(i_hits[t][src][b_W].sum()),
            newly_correct=new, lost=lost, B_only=b_only)
    return models, contrast


def _history_records(train):
    return core.validate_history_logs(train)


def _gradient_entries(handles, receipts, base, device="cpu"):
    clips = d740.training_clips(base["paths"])
    out = []
    for seed, arm in V741_WEIGHTS:
        model = handles["models"][(seed, arm)]
        entry = core.gradient_local_measure(model, clips, device)
        before_file = receipts[(seed, arm)]["weights"]
        require(entry["before_sha"] == entry["after_sha"],
                "gradient changed weights")
        out.append(dict(
            seed=seed, arm=arm, weight_file_digest=before_file,
            before_sha=entry["before_sha"], after_sha=entry["after_sha"],
            weights_unchanged=entry["weights_unchanged"],
            grad_always_none=entry["grad_always_none"],
            full_cut_equal=entry["full_cut_equal"],
            batch_count=entry["batch_count"], batches=entry["batches"],
            aggregate=entry["aggregate"],
            surrogate=entry["surrogate"],
        ))
    return out


def _verify_metric(metrics, field):
    require(isinstance(metrics, dict)
            and set(metrics) == {"n", "hits", "speed_hits",
                                 "direction_hits", "tie_count",
                                 "margin_min", "margin_mean",
                                 "margin_max", "confusion"},
            f"{field} metrics fields")
    require(metrics["n"] == 256, f"{field} n")
    base = core.metrics_from_confusion(metrics["confusion"])
    for key in ("n", "hits", "speed_hits", "direction_hits"):
        require(metrics[key] == base[key], f"{field} {key}")
    require(type(metrics["tie_count"]) is int
            and 0 <= metrics["tie_count"] <= 256,
            f"{field} tie count")
    for key in ("margin_min", "margin_mean", "margin_max"):
        value = metrics[key]
        require(isinstance(value, (int, float))
                and torch.isfinite(torch.tensor(float(value))),
                f"{field} {key}")
    require(metrics["margin_min"] <= metrics["margin_mean"]
            <= metrics["margin_max"], f"{field} margin order")


def _verify_coordinate_summary(summary, field):
    require(isinstance(summary, dict)
            and set(summary) == {"frozen", "states"},
            f"{field} fields")
    states = summary["states"]
    require(isinstance(states, dict)
            and set(states) == {str(i) for i in range(1, 11)},
            f"{field} states inventory")
    for step in range(1, 11):
        block = states[str(step)]
        require(isinstance(block, dict)
                and set(block) == {"overall", "slow", "fast"},
                f"{field} state scopes")
        for scope in ("overall", "slow", "fast"):
            counts = block[scope]
            require(isinstance(counts, dict)
                    and set(counts) == {"hit", "valid_miss", "reject"}
                    and all(type(v) is int and v >= 0
                            for v in counts.values()),
                    f"{field} state counts")
            total = sum(counts.values())
            require(total == (256 if scope == "overall" else 128),
                    f"{field} state total")
            frozen = summary["frozen"]["steps"][str(step)]["single"][scope]
            require(frozen["hits"] == counts["hit"]
                    and frozen["valid"] == counts["hit"] + counts["valid_miss"]
                    and frozen["missing"] == counts["reject"],
                    f"{field} frozen state mismatch {scope}")
        require(all(v == block["slow"][k] + block["fast"][k]
                    for k, v in block["overall"].items()),
                f"{field} speed partition")
    require(isinstance(summary["frozen"].get("pairs"), dict),
            f"{field} frozen pairs")


def _verify_main_counts(entry, seed):
    required = {"true_readout", "F0", "R7", "F7", "X7", "Z7",
                "W_size", "W_states", "H7_states", "F7_W", "X7_W",
                "W_F7_X7", "by_state_speed", "step_states", "step_motion",
                "W_joint", "transfer_ok", "transfer_gap"}
    require(isinstance(entry, dict) and set(entry) == required,
            f"seed {seed} main fields")
    tr = entry["true_readout"]
    require(isinstance(tr, dict) and tr.get("total") == 2560
            and type(tr.get("valid")) is int
            and type(tr.get("hits")) is int
            and 0 <= tr["valid"] <= 2560
            and 0 <= tr["hits"] <= tr["valid"]
            and tr.get("all_valid") == (tr["valid"] == 2560)
            and tr.get("all_hit") == (tr["hits"] == 2560)
            and tr.get("ok") == (tr.get("all_valid") is True
                                 and tr.get("all_hit") is True)
            and isinstance(tr.get("rejections"), dict)
            and set(tr["rejections"]) == set(r740.score.REJECT_KEYS)
            and all(type(v) is int and v >= 0
                    for v in tr["rejections"].values()),
            f"seed {seed} true readout")
    for key in ("F0", "R7", "F7", "X7", "Z7", "W_size", "F7_W", "X7_W"):
        require(type(entry[key]) is int and 0 <= entry[key] <= 256,
                f"seed {seed} {key}")
    for key in ("W_states", "H7_states"):
        states = entry[key]
        require(isinstance(states, dict)
                and set(states) == {"hit", "valid_miss", "reject"}
                and all(type(v) is int and v >= 0 for v in states.values())
                and sum(states.values()) == 256,
                f"seed {seed} {key}")
    step_states = entry["step_states"]
    require(isinstance(step_states, dict)
            and set(step_states) == {"hit", "valid_miss", "reject"}
            and all(type(v) is int and v >= 0
                    for v in step_states.values())
            and sum(step_states.values()) == entry["W_size"],
            f"seed {seed} step_states")
    step_motion = entry["step_motion"]
    require(isinstance(step_motion, dict)
            and set(step_motion) == {
                "n", "both_valid", "correct", "wrong", "missing",
                "missing_not_static", "mae_m", "p95_m",
                "position_n", "position_valid", "position_mae_m",
                "position_p95_m", "stride_n", "pred_stride_mean",
                "true_stride_mean"}
            and step_motion["n"] == entry["W_size"]
            and step_motion["both_valid"] == step_states["hit"]
            + step_states["valid_miss"]
            and step_motion["correct"] == step_states["hit"]
            and step_motion["wrong"] == step_states["valid_miss"]
            and step_motion["missing"] == step_states["reject"]
            and step_motion["missing_not_static"] is True
            and step_motion["position_n"] == entry["W_size"]
            and type(step_motion["position_valid"]) is int
            and 0 <= step_motion["position_valid"] <= entry["W_size"]
            and step_motion["stride_n"] == step_motion["both_valid"],
            f"seed {seed} step_motion")
    if entry["W_size"] > 0 and step_motion["both_valid"] == entry["W_size"]:
        for key in ("mae_m", "p95_m", "pred_stride_mean",
                    "true_stride_mean"):
            require(isinstance(step_motion[key], (int, float))
                    and torch.isfinite(torch.tensor(step_motion[key]))
                    and step_motion[key] >= 0,
                    f"seed {seed} step_motion {key}")
    else:
        require(all(step_motion[k] is None for k in (
            "mae_m", "p95_m", "pred_stride_mean", "true_stride_mean")),
            f"seed {seed} step_motion missing")
    if (entry["W_size"] > 0
            and step_motion["position_valid"] == entry["W_size"]):
        for key in ("position_mae_m", "position_p95_m"):
            require(isinstance(step_motion[key], (int, float))
                    and torch.isfinite(torch.tensor(step_motion[key]))
                    and step_motion[key] >= 0,
                    f"seed {seed} step_motion {key}")
    else:
        require(step_motion["position_mae_m"] is None
                and step_motion["position_p95_m"] is None,
                f"seed {seed} step_motion position missing")
    wstates = entry["W_states"]
    require(entry["W_size"] == wstates["valid_miss"] + wstates["reject"],
            f"seed {seed} W size")
    table = entry["W_F7_X7"]
    require(isinstance(table, list) and len(table) == 2
            and all(isinstance(row, list) and len(row) == 2
                    and all(type(v) is int and v >= 0 for v in row)
                    for row in table), f"seed {seed} W_F7_X7 shape")
    require(sum(map(sum, table)) == entry["W_size"],
            f"seed {seed} W_F7_X7 total")
    require(entry["F7_W"] == table[1][0] + table[1][1]
            and entry["X7_W"] == table[0][1] + table[1][1],
            f"seed {seed} W margins")
    control_ok = bool(
        core._readout_ok(tr) and entry["F0"] >= core.MIN_F0_R7
        and entry["R7"] >= core.MIN_F0_R7
        and entry["Z7"] <= core.MAX_Z7)
    require(entry["transfer_ok"] == (
        control_ok and entry["W_size"] >= core.MIN_W
        and 4 * entry["X7_W"] >= 3 * entry["W_size"]),
        f"seed {seed} transfer_ok")
    require(entry["transfer_gap"] == (
        control_ok and entry["W_size"] >= core.MIN_W
        and 10 * (entry["F7_W"] - entry["X7_W"]) >= entry["W_size"]),
        f"seed {seed} transfer_gap")
    by_state = entry["by_state_speed"]
    expected_keys = {f"{state}_{speed}" for state in
                     ("hit", "valid_miss", "reject")
                     for speed in core.SPEED_NAMES}
    require(isinstance(by_state, dict) and set(by_state) == expected_keys,
            f"seed {seed} by_state_speed keys")
    for key, block in by_state.items():
        state, speed = key.rsplit("_", 1)
        require(isinstance(block, dict)
                and set(block) == {"n", "F7", "X7"}
                and all(type(v) is int and 0 <= v <= 256
                        for v in block.values())
                and block["F7"] <= block["n"] and block["X7"] <= block["n"],
                f"seed {seed} by_state speed bounds")
        require(block["n"] <= 128, f"seed {seed} speed size")
    for speed in core.SPEED_NAMES:
        require(sum(by_state[f"{state}_{speed}"]["n"]
                    for state in ("hit", "valid_miss", "reject")) == 128,
                f"seed {seed} {speed} partition")
        for probe in ("F7", "X7"):
            require(sum(by_state[f"{state}_{sp}"][probe]
                        for state in ("hit", "valid_miss", "reject")
                        for sp in core.SPEED_NAMES)
                    == entry[probe],
                    f"seed {seed} {probe} speed partition")
    require(entry["F7_W"] == sum(
        by_state[f"{state}_{speed}"]["F7"]
        for state in ("valid_miss", "reject")
        for speed in core.SPEED_NAMES), f"seed {seed} F7_W table")
    require(entry["X7_W"] == sum(
        by_state[f"{state}_{speed}"]["X7"]
        for state in ("valid_miss", "reject")
        for speed in core.SPEED_NAMES), f"seed {seed} X7_W table")
    joint = entry["W_joint"]
    require(isinstance(joint, list)
            and sum(row["count"] for row in joint) == entry["W_size"],
            f"seed {seed} W_joint total")
    joint_state = {"valid_miss": 0, "reject": 0}
    joint_step = {0: 0, 1: 0, 2: 0}
    joint_speed = {(state, speed): [0, 0] for state in
                   ("valid_miss", "reject")
                   for speed in core.SPEED_NAMES}
    for row in joint:
        require(isinstance(row, dict)
                and set(row) == {"h7_state", "h8_state", "step_state",
                                 "f7_hit", "speed", "count"}
                and row["h7_state"] in (0, 1, 2)
                and row["h8_state"] in (1, 2)
                and row["step_state"] in (0, 1, 2)
                and type(row["f7_hit"]) is bool
                and row["speed"] in core.SPEED_NAMES
                and type(row["count"]) is int and row["count"] > 0,
                f"seed {seed} W_joint row")
        state = {1: "valid_miss", 2: "reject"}[row["h8_state"]]
        joint_state[state] += row["count"]
        joint_step[row["step_state"]] += row["count"]
        bucket = joint_speed[(state, row["speed"])]
        bucket[0] += row["count"]
        if row["f7_hit"]:
            bucket[1] += row["count"]
    require(joint_state["valid_miss"] == wstates["valid_miss"]
            and joint_state["reject"] == wstates["reject"],
            f"seed {seed} W_joint state totals")
    require(joint_step[0] == step_states["hit"]
            and joint_step[1] == step_states["valid_miss"]
            and joint_step[2] == step_states["reject"],
            f"seed {seed} W_joint step totals")
    for state in ("valid_miss", "reject"):
        for speed in core.SPEED_NAMES:
            block = by_state[f"{state}_{speed}"]
            require(joint_speed[(state, speed)]
                    == [block["n"], block["F7"]],
                    f"seed {seed} W_joint speed/F7 link")
    return True

def _verify_probes_and_models(per_seed, cal_by_key):
    require(set(per_seed) == {str(s) for s in core.SEEDS},
            "summary seed inventory")
    for seed in core.SEEDS:
        seed_block = per_seed[str(seed)]
        require(seed_block.get("seed") == seed,
                f"seed {seed} field")
        models = seed_block.get("models")
        require(isinstance(models, dict)
                and set(models) == set(core.ARMS),
                f"seed {seed} arm inventory")
        for arm in core.ARMS:
            entry = models[arm]
            label = f"seed {seed} arm {arm}"
            require(entry.get("kind") ==
                    ("untrained_init" if arm == "I" else "trained"),
                    f"{label} kind")
            require(isinstance(entry.get("init"), str)
                    and len(entry["init"]) == 64, f"{label} init")
            require(isinstance(entry.get("state_sha"), str)
                    and len(entry["state_sha"]) == 64, f"{label} state_sha")
            if arm == "I":
                require(entry.get("weights") is None,
                        f"{label} weights must be null")
                require("coordinate_summary" not in entry
                        and "true_readout" not in entry
                        and "main_counts" not in entry,
                        f"{label} untrained readout boundary")
            else:
                require(isinstance(entry.get("weights"), str)
                        and len(entry["weights"]) == 64,
                        f"{label} weights")
                _verify_coordinate_summary(entry["coordinate_summary"], label)
                tr = entry["true_readout"]
                require(isinstance(tr, dict) and tr.get("total") == 2560,
                        f"{label} true readout")
                require(type(tr.get("valid")) is int
                        and type(tr.get("hits")) is int
                        and 0 <= tr["valid"] <= 2560
                        and 0 <= tr["hits"] <= tr["valid"],
                        f"{label} true readout bounds")
                require(tr.get("all_valid") == (tr["valid"] == 2560)
                        and tr.get("all_hit") == (tr["hits"] == 2560)
                        and tr.get("ok") == (tr.get("all_valid") is True
                                             and tr.get("all_hit") is True),
                        f"{label} true readout flags")
                require(isinstance(tr.get("rejections"), dict)
                        and set(tr["rejections"]) == set(
                            r740.score.REJECT_KEYS)
                        and all(type(v) is int and v >= 0
                                for v in tr["rejections"].values()),
                        f"{label} true readout rejections")
            require(entry.get("t0_f_r_x_equal") is True,
                    f"{label} t0 equality flag")
            probes = entry["probes"]
            require(isinstance(probes, dict)
                    and set(probes) == {str(t) for t in core.TIMES},
                    f"{label} probe times")
            for t in core.TIMES:
                require(isinstance(probes[str(t)], dict)
                        and set(probes[str(t)]) == {"F", "R", "X", "Z"},
                        f"{label} probe t={t}")
                for source in ("F", "R", "X", "Z"):
                    _verify_metric(probes[str(t)][source],
                                   f"{label} probe t={t} {source}")
            f0 = probes["0"]["F"]
            r0 = probes["0"]["R"]
            x0 = probes["0"]["X"]
            require(f0["confusion"] == r0["confusion"] == x0["confusion"],
                    f"{label} t=0 F/R/X confusion")
            z0 = probes["0"]["Z"]
            require(z0["hits"] == 32 and z0["speed_hits"] == 128
                    and z0["direction_hits"] == 64,
                    f"{label} Z0 invariants")
            _verify_time_match(entry["time_match"], f"{label} time_match")
            _verify_contraction(entry["contraction"], f"{label} contraction")
            cal_entry = cal_by_key[(seed, arm)]
            require(entry["init"] == cal_entry["init"]
                    and entry["weights"] == cal_entry["weights"]
                    and entry["kind"] == cal_entry["kind"],
                    f"{label} calibration link")
        contrast = seed_block.get("i_contrast")
        require(isinstance(contrast, dict)
                and set(contrast) == {"overall_deltas", "B_W_cross"},
                f"seed {seed} I contrast")
        for arm in core.TRAINED_ARMS:
            deltas = contrast["overall_deltas"][arm]
            expected = ["F0", "R7", "F7", "X7", "Z7"]
            require(set(deltas) == set(expected), f"seed {seed} contrast keys")
            for label, t, source in (
                    ("F0", "0", "F"), ("R7", "7", "R"),
                    ("F7", "7", "F"), ("X7", "7", "X"),
                    ("Z7", "7", "Z")):
                arm_hits = models[arm]["probes"][t][source]["hits"]
                i_hits = models["I"]["probes"][t][source]["hits"]
                require(deltas[label] == arm_hits - i_hits,
                        f"seed {seed} contrast {arm} {label}")
        b_counts = models["B"]["main_counts"]
        _verify_main_counts(b_counts, seed)
        require(models["B"]["true_readout"] == b_counts["true_readout"],
                f"seed {seed} B readout link")
        b_probes = models["B"]["probes"]
        for label, t, source in (
                ("F0", "0", "F"), ("R7", "7", "R"),
                ("F7", "7", "F"), ("X7", "7", "X"),
                ("Z7", "7", "Z")):
            require(b_counts[label] == b_probes[t][source]["hits"],
                    f"seed {seed} B count/probe link {label}")
        b_coord = models["B"]["coordinate_summary"]["states"]
        require(b_counts["W_states"] == b_coord["8"]["overall"]
                and b_counts["H7_states"] == b_coord["7"]["overall"],
                f"seed {seed} B count/coordinate link")
        for speed in core.SPEED_NAMES:
            for state, count in b_coord["8"][speed].items():
                require(count == b_counts["by_state_speed"][f"{state}_{speed}"]["n"],
                        f"seed {seed} speed/coordinate link")
        for label, t, source in (("F7", "7", "F"), ("X7", "7", "X")):
            cross = contrast["B_W_cross"][label]
            require(set(cross) == {"n", "B_hit", "I_hit",
                                   "newly_correct", "lost", "B_only"},
                    f"seed {seed} B_W_cross keys")
            i_total = models["I"]["probes"][t][source]["hits"]
            require(all(type(v) is int for v in cross.values())
                    and cross["n"] == b_counts["W_size"]
                    and cross["B_hit"] == b_counts[label + "_W"]
                    and 0 <= cross["I_hit"] <= cross["n"]
                    and 0 <= i_total - cross["I_hit"] <= 256 - cross["n"]
                    and 0 <= cross["newly_correct"] <= cross["B_hit"]
                    and 0 <= cross["lost"] <= cross["I_hit"]
                    and cross["newly_correct"] + cross["I_hit"] <= cross["n"]
                    and cross["B_hit"] - cross["I_hit"]
                    == cross["newly_correct"] - cross["lost"]
                    and cross["B_only"] == cross["newly_correct"],
                    f"seed {seed} B_W_cross arithmetic")
    return True


def _verify_time_match(tm, field):
    require(isinstance(tm, dict) and set(tm) == {"raw4", "learned12",
                                                 "controls"},
            f"{field} fields")
    for subset in ("raw4", "learned12"):
        b = tm[subset]
        required = {"n", "feature_dim", "confusion", "tie_count",
                    "tie_by_horizon", "offset_counts", "offset_mean",
                    "correct_mse_mean", "correct_mse_median",
                    "repeat_mse_mean", "repeat_mse_median",
                    "ratio_mean", "ratio_median", "zero_repeat_count",
                    "correct_tied_count"}
        require(isinstance(b, dict) and set(b) == required,
                f"{field} {subset} fields")
        conf = b["confusion"]
        require(isinstance(conf, list) and len(conf) == 10
                and all(isinstance(row, list) and len(row) == 10
                        and all(type(v) is int and v >= 0 for v in row)
                        for row in conf), f"{field} {subset} confusion")
        require(b["n"] == 256
                and b["feature_dim"] == (4096 if subset == "raw4"
                                         else 12288)
                and b["tie_count"] >= 0 and b["tie_count"] <= 2560
                and sum(b["tie_by_horizon"]) == b["tie_count"]
                and len(b["tie_by_horizon"]) == 10
                and all(type(v) is int and v >= 0
                        for v in b["tie_by_horizon"])
                and sum(map(sum, conf)) + b["tie_count"] == 2560,
                f"{field} {subset} totals")
        offset_total = sum(b["offset_counts"].values())
        require(offset_total == sum(map(sum, conf)),
                f"{field} {subset} offset total")
        if offset_total == 0:
            require(b["offset_mean"] is None,
                    f"{field} {subset} offset mean")
        else:
            weighted = sum(int(k) * v
                           for k, v in b["offset_counts"].items())
            require(b["offset_mean"] is not None
                    and abs(b["offset_mean"] - weighted / offset_total)
                    <= 1e-12 * max(1.0, abs(b["offset_mean"])),
                    f"{field} {subset} offset mean")
        require(b["zero_repeat_count"] >= 0
                and b["zero_repeat_count"] <= 2560
                and 0 <= b["correct_tied_count"] <= 2560,
                f"{field} {subset} counts")
        for key in ("correct_mse_mean", "correct_mse_median",
                    "repeat_mse_mean", "repeat_mse_median"):
            require(isinstance(b[key], (int, float))
                    and torch.isfinite(torch.tensor(float(b[key])))
                    and b[key] >= 0,
                    f"{field} {subset} {key}")
        if b["zero_repeat_count"] == 2560:
            require(b["ratio_mean"] is None
                    and b["ratio_median"] is None,
                    f"{field} {subset} zero ratio null")
        else:
            for key in ("ratio_mean", "ratio_median"):
                require(isinstance(b[key], (int, float))
                        and torch.isfinite(torch.tensor(float(b[key])))
                        and b[key] >= 0,
                        f"{field} {subset} {key}")
    for subset in ("raw4", "learned12"):
        c = tm["controls"][subset]
        require(isinstance(c, dict)
                and set(c) == {"true_to_true", "constant_zero",
                               "repeat_last", "truth_indistinguishable"},
                f"{field} controls fields")
        require(type(c["truth_indistinguishable"]) is bool,
                f"{field} truth flag")
        for name in ("true_to_true", "constant_zero", "repeat_last"):
            item = c[name]
            require(isinstance(item, dict) and set(item) == {
                "confusion", "tie_count", "nearest_correct_count"},
                f"{field} control {name} fields")
            conf = item["confusion"]
            require(isinstance(conf, list) and len(conf) == 10
                    and all(isinstance(row, list) and len(row) == 10
                            and all(type(v) is int and v >= 0 for v in row)
                            for row in conf)
                    and sum(map(sum, conf)) + item["tie_count"] == 2560
                    and 0 <= item["nearest_correct_count"] <= 2560,
                    f"{field} control {name} totals")


def _verify_contraction(con, field):
    require(isinstance(con, dict)
            and set(con) == {"F", "R", "prediction", "truth"},
            f"{field} sources")
    for source in ("F", "R", "prediction", "truth"):
        require(isinstance(con[source], dict)
                and set(con[source]) == {str(t) for t in range(10)},
                f"{field} {source} times")
        for t in range(10):
            block = con[source][str(t)]
            dims = ({"memory16": 16384} if source in ("F", "R") else
                    {"raw4": 4096, "learned12": 12288})
            require(isinstance(block, dict) and set(block) == set(dims),
                    f"{field} {source} t={t} subset")
            for subset, dim in dims.items():
                d = block[subset]
                required = {"n", "feature_dim", "trace", "effective_rank",
                            "constant", "min_eigen", "max_eigen",
                            "rounding_tolerance",
                            "negative_below_tolerance", "s_pair_count",
                            "s_pair_mean_sq_diff"}
                require(isinstance(d, dict) and set(d) == required,
                        f"{field} dispersion fields")
                require(d["n"] == 256 and d["feature_dim"] == dim,
                        f"{field} dispersion shape")
                require(type(d["constant"]) is bool
                        and isinstance(d["trace"], (int, float))
                        and d["trace"] >= 0
                        and torch.isfinite(torch.tensor(float(d["trace"]))),
                        f"{field} dispersion trace")
                require(d["rounding_tolerance"]
                        == 1e-12 * max(1.0, d["max_eigen"])
                        and d["min_eigen"] >= -d["rounding_tolerance"]
                        and d["negative_below_tolerance"] == 0,
                        f"{field} dispersion eigen tolerance")
                if d["constant"]:
                    require(d["effective_rank"] is None,
                            f"{field} constant effective rank")
                else:
                    require(isinstance(d["effective_rank"], (int, float))
                            and torch.isfinite(torch.tensor(
                                float(d["effective_rank"])))
                            and 0 < d["effective_rank"] <= 256,
                            f"{field} effective rank")
                require(d["s_pair_count"] == 128
                        and isinstance(d["s_pair_mean_sq_diff"], (int, float))
                        and torch.isfinite(torch.tensor(
                            float(d["s_pair_mean_sq_diff"])))
                        and d["s_pair_mean_sq_diff"] >= 0,
                        f"{field} S pair dispersion")


def _verify_history_records(records):
    require(isinstance(records, list) and len(records) == 30,
            "history record count")
    seen = set()
    for record in records:
        required = {"seed", "arm", "step", "prefix_norm", "tail_norm",
                    "ratio", "cosine", "null_ratio", "null_cos",
                    "prefix_loss", "tail_loss", "parts"}
        require(isinstance(record, dict) and set(record) == required,
                "history record fields")
        key = (record["seed"], record["arm"], record["step"])
        require(key not in seen
                and record["seed"] in core.SEEDS
                and record["arm"] in ("B", "C")
                and record["step"] in (1001, 1501, 2000),
                "history record identity")
        seen.add(key)
        parts = record["parts"]
        require(isinstance(parts, list) and len(parts) == 8
                and all(isinstance(v, (int, float))
                        and torch.isfinite(torch.tensor(float(v)))
                        for v in parts), "history parts")
        for key in ("prefix_norm", "tail_norm", "prefix_loss", "tail_loss"):
            value = record[key]
            require(isinstance(value, (int, float))
                    and torch.isfinite(torch.tensor(float(value))),
                    f"history {key}")
            if key.endswith("_norm"):
                require(value >= 0, f"history negative {key}")
        # Independent FP32 replay, including rounding after each operation.
        terms = torch.tensor(parts, dtype=torch.float32, device="cpu")
        pre = terms[0] * tr740.F_WEIGHTS[0]
        for j in range(1, 5):
            pre = pre + terms[j] * tr740.F_WEIGHTS[j]
        tail = ((terms[5] + terms[6]) + terms[7]) * tr740.TAIL_WEIGHT
        require(record["prefix_loss"] == float(pre)
                and record["tail_loss"] == float(tail),
                "history loss parts")
        require(type(record["null_ratio"]) is bool
                and type(record["null_cos"]) is bool
                and record["null_ratio"] == (record["ratio"] is None)
                and record["null_cos"] == (record["cosine"] is None),
                "history null flags")
        if record["prefix_norm"] == 0:
            require(record["ratio"] is None, "history zero ratio")
        else:
            require(record["ratio"] is not None
                    and abs(record["ratio"] - record["tail_norm"]
                            / record["prefix_norm"])
                    <= 1e-12 * max(1.0, abs(record["ratio"])),
                    "history ratio")
        if record["prefix_norm"] == 0 or record["tail_norm"] == 0:
            require(record["cosine"] is None, "history zero cosine")
        else:
            require(record["cosine"] is not None
                    and -1 - 1e-12 <= record["cosine"] <= 1 + 1e-12,
                    "history cosine")
    require(len(seen) == 30, "history coverage")


def _verify_gradient_summary(summary):
    gradient = summary["gradient"]
    require(isinstance(gradient, dict)
            and set(gradient) == {"local", "historical_count",
                                  "surrogate", "optimizer_updates"},
            "gradient summary fields")
    require(gradient["historical_count"] == 30
            and gradient["surrogate"] == "online_stopgrad_surrogate"
            and gradient["optimizer_updates"] == 0,
            "gradient summary metadata")
    local = gradient["local"]
    require(isinstance(local, list) and len(local) == 15,
            "gradient local count")
    keys = set()
    for entry in local:
        key = (entry["seed"], entry["arm"])
        require(key in V741_WEIGHTS and key not in keys,
                "gradient weight identity")
        keys.add(key)
        require(entry["weights_unchanged"] is True
                and entry["grad_always_none"] is True
                and entry["full_cut_equal"] is True
                and entry["before_sha"] == entry["after_sha"]
                and entry["batch_count"] == 16
                and len(entry["batches"]) == 16,
                "gradient weight invariants")
        model = summary["per_seed"][str(key[0])]["models"][key[1]]
        require(entry["weight_file_digest"] == model["weights"]
                and entry["before_sha"] == model["state_sha"],
                "gradient model digest link")
        core.validate_gradient_entry(entry)
        for group in GROUPS:
            for field in ("p_norm", "p_missing", "p_dot_p"):
                med = core._median([b["groups"][group][field]
                                    for b in entry["batches"]])
                stored = entry["aggregate"][group][field]
                if med is None:
                    require(stored is None, f"gradient median {field}")
                else:
                    require(stored is not None
                            and abs(stored - med)
                            <= 1e-12 * max(1.0, abs(med)),
                            f"gradient median {group}.{field}")
            for name in ("f", "c", "b"):
                for field in ("norm", "ratio", "dot", "cosine", "alpha"):
                    med = core._median(
                        [b["groups"][group][name][field]
                         for b in entry["batches"]])
                    stored = entry["aggregate"][group][name][field]
                    if med is None:
                        require(stored is None,
                                f"gradient median {group}.{name}.{field}")
                    else:
                        require(stored is not None
                                and abs(stored - med)
                                <= 1e-12 * max(1.0, abs(med)),
                                f"gradient median {group}.{name}.{field}")
                dots = [b["groups"][group][name]["dot"]
                        for b in entry["batches"]]
                require(entry["aggregate"][group][name]
                        ["negative_dot_batches"]
                        == sum(1 for v in dots if v is not None and v < 0)
                        and entry["aggregate"][group][name]["nonnull_batches"]
                        == sum(1 for v in dots if v is not None),
                        "gradient negative dot count")
        for batch in entry["batches"]:
            for gname in ("p", "f", "c", "b"):
                total_missing = batch["missing"][gname]
                if gname == "p":
                    summed = sum(batch["groups"][group]["p_missing"]
                                 for group in GROUPS[1:])
                else:
                    summed = sum(batch["groups"][group][gname]["missing"]
                                 for group in GROUPS[1:])
                require(total_missing == summed,
                        "gradient missing additivity")
    require(keys == set(V741_WEIGHTS), "gradient weight coverage")
    return True


def _verify_output_chain(out_dir, protocol_pin, calibration_pin,
                         manifest_pin):
    out = Path(out_dir)
    require(out.is_dir() and not out.is_symlink(), "missing output dir")
    protocol = r740._read_lock(out / "protocol.json", protocol_pin)
    calibration = r740._read_lock(out / "calibration.json",
                                  calibration_pin)
    manifest = r740._read_lock(out / "manifest.json", manifest_pin)
    require(manifest.get("version") == VERSION
            and manifest.get("protocol_pin") == protocol_pin
            and manifest.get("calibration_pin") == calibration_pin
            and set(manifest.get("files", {})) == {
                "protocol.json", "calibration.json", "summary.json"}
            and manifest["files"]["protocol.json"] == protocol_pin
            and manifest["files"]["calibration.json"] == calibration_pin,
            "manifest chain")
    for name, digest in manifest["files"].items():
        path = out / name
        require(path.is_file() and not path.is_symlink()
                and v1.digest(path) == digest, f"summary pin {name}")
        side = out / name.replace(".json", ".sha256")
        require(side.is_file() and not side.is_symlink()
                and side.read_text(encoding="utf-8")
                == f"{digest}  {name}\n", f"sidecar {name}")
    summary = r740._read_lock(out / "summary.json",
                              manifest["files"]["summary.json"])
    return protocol, calibration, manifest, summary


def verify_stage(out_dir, protocol_pin, calibration_pin, manifest_pin,
                 public_test=False):
    out = Path(out_dir)
    require(out.is_dir() and not out.is_symlink(), "missing output dir")
    for stage in ("lock", "calibrate", "diagnose"):
        r740._verify_claim(out, stage, protocol_pin)
    protocol, calibration, manifest, summary = _verify_output_chain(
        out, protocol_pin, calibration_pin, manifest_pin)
    require(protocol.get("version") == VERSION
            and protocol.get("base_v740") == BASE
            and protocol.get("public_test") == bool(public_test),
            "protocol metadata/mode")
    _verify_sources(protocol, public_test=public_test)
    cal_by_key = _validate_calibration_summary(
        calibration, protocol_pin)
    require(summary.get("version") == VERSION
            and summary.get("protocol_pin") == protocol_pin
            and summary.get("calibration_pin") == calibration_pin
            and summary.get("old_v740") == protocol.get("old_v740")
            and summary.get("rules") == protocol.get("rules")
            and summary.get("geometry") == protocol.get("geometry")
            and summary.get("baseline") == protocol.get("baseline")
            and summary.get("optimizer_updates") == 0
            and summary.get("training_authorized") is False,
            "summary metadata")
    # calibrated probe list vs old weight receipts
    old_info = protocol["old_v740"]
    for key in V741_WEIGHTS:
        require(cal_by_key[key].get("weights")
                == old_info["weights"][f"{key[0]}-{key[1]}"],
                "calibration old weight digest")
    for seed in core.SEEDS:
        entry = cal_by_key[(seed, "I")]
        require(entry.get("weights") is None
                and entry.get("kind") == "untrained_init",
                "I calibration entry")
    _load_calibrated_probes(out, cal_by_key)
    _check_recovery_slots(protocol, calibration["entries"])
    per_seed = summary["per_seed"]
    _verify_probes_and_models(per_seed, cal_by_key)
    _verify_history_records(summary["history"])
    _verify_gradient_summary(summary)
    main_counts = {str(seed): per_seed[str(seed)]["models"]["B"]
                   ["main_counts"] for seed in core.SEEDS}
    recomputed = core.decide_main(main_counts)
    require(summary["decision"] == recomputed,
            "main decision recomputation mismatch")
    resources = summary["resources"]
    require(isinstance(resources, dict)
            and resources.get("optimizer_updates") == 0
            and resources.get("training_authorized") is False
            and resources.get("sample_rows") == 20 * 256
            and resources.get("gradient_batches") == 15 * 16
            and resources.get("gradient_graphs") == 15 * 16 * 2
            and resources.get("forward_s") >= 0
            and resources.get("gradient_s") >= 0
            and resources.get("wall_s") >= 0
            and resources.get("device") in ("cpu", "cuda"),
            "resources metadata")
    r740._claim(out, "verify", protocol_pin)
    verification = dict(
        version=VERSION, protocol_pin=protocol_pin,
        calibration_pin=calibration_pin, manifest_pin=manifest_pin,
        summary_pin=manifest["files"]["summary.json"],
        verified=True, recomputed_decision=recomputed,
        optimizer_updates=0, inference_repeated=False,
        training_authorized=False,
    )
    pin = _write_json(out / "verification.json", verification)
    _write_pin(out / "verification.sha256", pin)
    return dict(
        verified=True, verification_pin=pin,
        protocol_pin=protocol_pin, calibration_pin=calibration_pin,
        manifest_pin=manifest_pin,
        summary_pin=manifest["files"]["summary.json"],
        decision={k: recomputed[k] for k in (
            "decision_label", "recoverable_on_failures_supported",
            "reduced_decodability_supported", "supported",
            "readout_unresolved", "diagnostic_follow_up",
            "training_authorized")},
        optimizer_updates=0, inference_repeated=False,
        training_authorized=False,
    )


def diagnose_stage(old_root, out_dir, protocol_pin, calibration_pin,
                   device="cuda", public_test=False):
    start = perf_counter()
    protocol, env = _stage_setup(
        out_dir, protocol_pin, "diagnose", device, public_test)
    old = _old_from_protocol(old_root, protocol)
    calibration = r740._read_lock(
        Path(out_dir) / "calibration.json", calibration_pin)
    require(calibration.get("version") == VERSION
            and calibration.get("protocol_pin") == protocol_pin,
            "calibration chain mismatch")
    cal_by_key = _validate_calibration_summary(
        calibration, protocol_pin)
    _check_recovery_slots(protocol, calibration["entries"])
    handles = _load_old_assets(old_root, old)
    i_inits = _verify_i_inits(old["train"])
    receipts = _receipt_map(old["train"])
    r740._verify_claim(out_dir, "lock", protocol_pin)
    r740._verify_claim(out_dir, "calibrate", protocol_pin)
    probes_by_key = _load_calibrated_probes(out_dir, cal_by_key)
    history = _history_records(old["train"])
    _verify_history_records(history)
    for key, meta in cal_by_key.items():
        seed, arm = key
        expected = None if arm == "I" else receipts[key]["weights"]
        require(meta["init"] == i_inits[str(seed)]
                and meta["weights"] == expected, "calibration source mismatch")
    r740._claim(out_dir, "diagnose", protocol_pin)
    base = core.make_base(core.eval_paths())
    stage_device = "cpu" if public_test else device
    event = _event_start(stage_device)
    forward_start = perf_counter()
    per_seed = {}
    for seed in core.SEEDS:
        models, contrast = _diagnose_seed(
            seed, handles, probes_by_key, base, stage_device, i_inits,
            receipts)
        per_seed[str(seed)] = dict(
            seed=seed, models=models, i_contrast=contrast)
    forward_s = perf_counter() - forward_start
    gradient_start = perf_counter()
    gradients = _gradient_entries(handles, receipts, base, stage_device)
    gradient_s = perf_counter() - gradient_start
    events_s = _event_end(event, stage_device)
    peak_alloc, peak_reserved = _memory_peak(stage_device)
    main_counts = {str(seed): per_seed[str(seed)]["models"]["B"]
                   ["main_counts"] for seed in core.SEEDS}
    decision = core.decide_main(main_counts)
    summary = dict(
        version=VERSION, protocol_pin=protocol_pin,
        calibration_pin=calibration_pin,
        old_v740=protocol["old_v740"], rules=protocol["rules"],
        geometry=protocol["geometry"], baseline=protocol["baseline"],
        per_seed=per_seed, decision=decision,
        history=history,
        gradient=dict(
            local=gradients, historical_count=len(history),
            surrogate="online_stopgrad_surrogate",
            optimizer_updates=0),
        resources=dict(
            wall_s=perf_counter() - start, device=stage_device,
            forward_s=forward_s, gradient_s=gradient_s,
            cuda_events_s=events_s,
            peak_allocated_bytes=peak_alloc,
            peak_reserved_bytes=peak_reserved,
            sample_rows=20 * 256, gradient_batches=15 * 16,
            gradient_graphs=15 * 16 * 2,
            batch=16, cpu_threads=6, ridge_cpu_threads=1,
            optimizer_updates=0, training_authorized=False),
        optimizer_updates=0, training_authorized=False,
    )
    _verify_probes_and_models(summary["per_seed"], cal_by_key)
    _verify_history_records(summary["history"])
    _verify_gradient_summary(summary)
    summary_pin = _write_json(Path(out_dir) / "summary.json", summary)
    _write_pin(Path(out_dir) / "summary.sha256", summary_pin)
    manifest = dict(
        version=VERSION, protocol_pin=protocol_pin,
        calibration_pin=calibration_pin,
        files=dict(**{
            "protocol.json": protocol_pin,
            "calibration.json": calibration_pin,
            "summary.json": summary_pin,
        }),
        decision_label=decision["decision_label"],
        supported=decision["supported"],
        optimizer_updates=0, training_authorized=False,
    )
    manifest_pin = _write_json(Path(out_dir) / "manifest.json", manifest)
    _write_pin(Path(out_dir) / "manifest.sha256", manifest_pin)
    return dict(
        summary_pin=summary_pin, manifest_pin=manifest_pin,
        decision={k: decision[k] for k in (
            "decision_label", "recoverable_on_failures_supported",
            "reduced_decodability_supported", "supported",
            "readout_unresolved", "diagnostic_follow_up",
            "training_authorized")},
        cost=summary["resources"],
        optimizer_updates=0, training_authorized=False,
    )


def _public_points():
    points = []
    for i in range(5):
        for j in range(5):
            points.append((8 + 4 * i + (i % 4), 60 - 4 * j - (j % 4)))
    require(len(set(points)) == 25
            and len({(x % 4, (128 - y) % 4) for x, y in points}) == 16,
            "public readout points")
    return points


def _public_probe(model):
    with torch.inference_mode():
        probe = calibrator.calibrate(
            model, [[p, p] for p in _public_points()])
    require(all(torch.isfinite(t).all() for t in probe), "public probe")
    return tuple(t.cpu() for t in probe)


def _device_arrays(coord):
    return dict(xy=coord["xy"], valid=coord["valid"],
                hits=coord["hits"], reject=coord["reject"])


def _pair_codes(arrays, pairs, indices):
    left = torch.tensor([p[0] for p in pairs], dtype=torch.long)
    right = torch.tensor([p[1] for p in pairs], dtype=torch.long)
    pair_valid = torch.ones(len(pairs), dtype=torch.bool)
    double = torch.ones(len(pairs), dtype=torch.bool)
    for idx in indices:
        v = arrays["valid"][:, idx]
        h = arrays["hits"][:, idx]
        pair_valid &= v[left] & v[right]
        double &= v[left] & v[right] & h[left] & h[right]
    codes = torch.full((len(pairs),), 2, dtype=torch.long)
    codes[pair_valid] = 1
    codes[double] = 0
    return codes


def _compare_arrays(a, b, base, label):
    require(torch.equal(a["valid"], b["valid"]),
            f"{label} valid mismatch")
    require(torch.equal(a["hits"], b["hits"]),
            f"{label} hit mismatch")
    for key in s740.REJECT_KEYS:
        require(torch.equal(a["reject"][key], b["reject"][key]),
                f"{label} reject mismatch {key}")
    both = a["valid"] & b["valid"]
    max_err = 0.0
    if bool(both.any()):
        max_err = float((a["xy"][both] - b["xy"][both]).abs().max())
        require(max_err <= 1e-6, f"{label} coordinate mismatch")
    for kind in ("S", "O"):
        pairs = base[f"pairs_{kind}"]
        for idx in range(core.HORIZON):
            require(torch.equal(
                _pair_codes(a, pairs, (idx,)),
                _pair_codes(b, pairs, (idx,))),
                f"{label} {kind} pair state mismatch")
    return max_err


def _probe_device_report(probes, cpu_feats, cuda_feats, labels):
    max_diff = 0.0
    near_ties = 0
    class_diffs = 0
    tie_jitter = 0
    non_tie_class_diffs = 0
    tie_transitions = 0
    for t in core.TIMES:
        for source in core.SOURCES:
            probe = probes[str(t)][source]
            cpu_res = core.apply_ridge(probe, cpu_feats[source][t])
            cuda_res = core.apply_ridge(probe, cuda_feats[source][t])
            diff = (cpu_res["scores"] - cuda_res["scores"]).abs()
            max_diff = max(max_diff, float(diff.max()))
            cpu_margin = cpu_res["margins"]
            cuda_margin = cuda_res["margins"]
            near = (cpu_margin <= 1e-6) | (cuda_margin <= 1e-6)
            near_ties += int(near.sum())
            changed = cpu_res["pred"] != cuda_res["pred"]
            class_diffs += int(changed.sum())
            jitter = changed & (cpu_res["tie_mask"] | cuda_res["tie_mask"]
                                | near)
            tie_jitter += int(jitter.sum())
            non_tie_class_diffs += int((changed & ~jitter).sum())
            tie_transitions += int(
                (cpu_res["tie_mask"] != cuda_res["tie_mask"]).sum())
    return dict(
        entries=30, max_score_abs_diff=max_diff,
        near_tie_count=near_ties, class_differences=class_diffs,
        tie_jitter_class_differences=tie_jitter,
        non_tie_class_differences=non_tie_class_diffs,
        tie_transition_count=tie_transitions,
        treated_as_model_change=non_tie_class_diffs > 0,
    )


def _public_preflight_cpu():
    audit = core.geometry_audit()
    cal_base = core.make_base(core.cal_paths())
    eval_base = core.make_base(core.eval_paths())
    baselines = dict(
        cal=core.baseline_checks(cal_base),
        eval=core.baseline_checks(eval_base),
    )
    model = tr740.fresh(1).eval().requires_grad_(False)
    init = tr740.initialization_sha(model)
    probe = _public_probe(model)
    mini_paths = core.eval_paths()[:16]
    mini_base = core.make_base(mini_paths, strict_n=False)
    ext = core.extract_model(
        model, mini_base, device="cpu", batch_size=16,
        readout_probe=probe, collect=False)
    repeat = core.extract_model(
        model, mini_base, device="cpu", batch_size=16,
        readout_probe=probe, collect=False)
    arrays = _device_arrays(ext["coord"])
    repeat_arrays = _device_arrays(repeat["coord"])
    _compare_arrays(arrays, repeat_arrays, mini_base,
                    "same-device repeat")
    for source in core.SOURCES:
        for t in core.TIMES:
            require(torch.equal(ext["features"][source][t],
                                repeat["features"][source][t]),
                    "repeat feature mismatch")
    # Ridge solver runs single-thread CPU float64, then restores threads.
    with _cpu_single_thread(6):
        probe_y = core.one_hot(mini_base["labels"])
        ridge = core.fit_ridge(ext["features"]["F"][7], probe_y, "F")
        _ = core.evaluate_probe(ridge, ext["features"]["F"][7],
                                mini_base["labels"])
        disp = core.dispersion(
            torch.arange(256 * 8, dtype=torch.float64).reshape(256, 8),
            [])
    require(torch.get_num_threads() == 6,
            "ridge CPU thread restore failed")
    clips = d740.training_clips(mini_base["paths"])
    grad_model = deepcopy(model).eval()
    for p in grad_model.parameters():
        p.requires_grad_(True)
    grad_before = tr740.initialization_sha(grad_model)
    cpu_grad = core.gradient_for_batch(grad_model, clips)
    require(cpu_grad["full_cut_equal"] is True
            and all(p.grad is None for p in grad_model.parameters())
            and tr740.initialization_sha(grad_model) == grad_before,
            "CPU gradient preflight failed")
    cpu_unchanged = tr740.initialization_sha(model) == init
    require(cpu_unchanged, "preflight changed model weights")
    return dict(
        geometry=audit, baselines=baselines,
        mini_rows=len(mini_paths), batch=16,
        public_probe_phases=16,
        arrays_valid=int(arrays["valid"].sum()),
        arrays_hits=int(arrays["hits"].sum()),
        same_device_repeat_exact=True,
        ridge_cpu_threads_restored=6,
        dispersion_effective_rank=float(disp["effective_rank"]),
        gradient=dict(
            batch=16, full_cut_equal=cpu_grad["full_cut_equal"],
            grad_always_none=True, weights_unchanged=True,
            p_norm_all=cpu_grad["groups"]["all"]["p_norm"],
        ),
        model_unchanged=bool(cpu_unchanged),
        optimizer_updates=0,
    ), model, probe, mini_base, ext, ridge, clips, init


def preflight(device="cpu"):
    require(device in ("cpu", "cuda"), "bad device")
    env = tr740.configure(
        "cpu" if device == "cpu" else "cuda", cpu_threads=6)
    if device == "cuda":
        require(torch.cuda.is_available(), "CUDA unavailable; no CPU fallback")
    cpu_report, model, probe, mini_base, cpu_ext, ridge, clips, init = (
        _public_preflight_cpu())
    result = dict(
        environment=env, device=device, cpu=cpu_report,
        cuda_checked=device == "cuda",
        optimizer_updates=0, training_authorized=False,
    )
    if device == "cuda":
        # CUDA extraction and same-device repeat, deterministic FP32 only.
        tr740.configure("cuda", cpu_threads=6)
        cuda_model = _initial_model(1, "cuda", init)
        cuda_init = tr740.initialization_sha(cuda_model)
        cuda_probe = tuple(t.cuda() for t in probe)
        calibration_start = _event_start("cuda")
        cuda_ext = core.extract_model(
            cuda_model, mini_base, device="cuda", batch_size=16,
            readout_probe=cuda_probe, collect=False)
        with _cpu_single_thread(6):
            mini_probes = _fit_all(cuda_ext["features"], mini_base["labels"])
        calibration_seconds = _event_end(calibration_start, "cuda")
        diagnosis_start = _event_start("cuda")
        cuda_repeat = core.extract_model(
            cuda_model, mini_base, device="cuda", batch_size=16,
            readout_probe=cuda_probe, collect=False)
        with _cpu_single_thread(6):
            _eval_probes(mini_probes, cuda_repeat["features"], mini_base["labels"])
        diagnosis_seconds = _event_end(diagnosis_start, "cuda")
        cuda_arrays = _device_arrays(cuda_ext["coord"])
        cuda_repeat_arrays = _device_arrays(cuda_repeat["coord"])
        _compare_arrays(cuda_arrays, cuda_repeat_arrays, mini_base,
                        "CUDA same-device repeat")
        for source in core.SOURCES:
            for t in core.TIMES:
                require(torch.equal(cuda_ext["features"][source][t],
                                    cuda_repeat["features"][source][t]),
                        "CUDA repeat feature mismatch")
        cpu_arrays = _device_arrays(cpu_ext["coord"])
        coord_err = _compare_arrays(
            cpu_arrays, cuda_arrays, mini_base, "CPU/CUDA")
        cpu_feats, cuda_feats = {}, {}
        for source in core.SOURCES:
            cpu_feats[source] = cpu_ext["features"][source]
            cuda_feats[source] = cuda_ext["features"][source]
        # Fit only on CPU float64 while single-threaded, then restore.
        with _cpu_single_thread(6):
            probes = {}
            y = core.one_hot(mini_base["labels"])
            for t in core.TIMES:
                probes[str(t)] = {}
                for source in core.SOURCES:
                    probes[str(t)][source] = core.fit_ridge(
                        cpu_feats[source][t], y, source)
            probe_report = _probe_device_report(
                probes, cpu_feats, cuda_feats, mini_base["labels"])
        require(torch.get_num_threads() == 6,
                "preflight ridge thread restore failed")
        cuda_unchanged = tr740.initialization_sha(cuda_model) == cuda_init
        require(cuda_unchanged, "CUDA preflight changed weights")
        cuda_grad_model = deepcopy(model).cuda().eval()
        for p in cuda_grad_model.parameters():
            p.requires_grad_(True)
        cuda_grad_before = tr740.initialization_sha(cuda_grad_model)
        cuda_grad = core.gradient_for_batch(
            cuda_grad_model, clips.cuda())
        require(cuda_grad["full_cut_equal"] is True
                and all(p.grad is None for p in cuda_grad_model.parameters())
                and tr740.initialization_sha(cuda_grad_model)
                == cuda_grad_before,
                "CUDA gradient preflight failed")
        cpu_after_cuda_unchanged = tr740.initialization_sha(model) == init
        require(cpu_after_cuda_unchanged, "CPU model changed")
        # Reconfigure deterministic CUDA after CPU helper restored threads.
        env = tr740.configure("cuda", cpu_threads=6)
        result.update(
            cuda=dict(
                mini_rows=len(mini_base["paths"]), batch=16,
                timer_smoke_s=dict(calibration=calibration_seconds,
                                   diagnosis=diagnosis_seconds),
                cpu_cuda_coord_max_abs=coord_err,
                valid_equal=True, hits_equal=True,
                rejections_equal=True, pair_states_equal=True,
                same_device_repeat_exact=True,
                probe_cross_device=probe_report,
                gradient=dict(
                    batch=16, full_cut_equal=cuda_grad["full_cut_equal"],
                    grad_always_none=True, weights_unchanged=True,
                    p_norm_all=cuda_grad["groups"]["all"]["p_norm"],
                ),
                model_unchanged=bool(cuda_unchanged),
            ),
            environment=env,
        )
        result["model_unchanged"] = bool(
            cpu_report["model_unchanged"] and cpu_after_cuda_unchanged
            and cuda_unchanged)
    else:
        env = tr740.configure("cpu", cpu_threads=6)
        result["environment"] = env
        result["model_unchanged"] = bool(cpu_report["model_unchanged"])
    result["optimizer_updates"] = 0
    result["training_authorized"] = False
    return result


def self_test():
    audit = core.geometry_audit()
    cal_base = core.make_base(core.cal_paths())
    eval_base = core.make_base(core.eval_paths())
    baselines = dict(cal=core.baseline_checks(cal_base),
                     eval=core.baseline_checks(eval_base))
    # Actual small synthetic checks, never hard-coded booleans.
    x = torch.linspace(-2, 2, 152, dtype=torch.float64)
    z = torch.zeros((4, 16, 32, 32), dtype=torch.float64)
    sketch_ok = core.sketch(z).shape == (4, 152)
    tie_probe = core.fit_ridge(
        torch.zeros((8, 152), dtype=torch.float64),
        core.one_hot(torch.arange(8, dtype=torch.long)), "F")
    tie_res = core.apply_ridge(tie_probe,
                               torch.zeros((2, 152), dtype=torch.float64))
    tie_ok = bool(tie_probe["constant"] and tie_res["tie_count"] == 2)
    zero_std_probe = core.fit_ridge(
        x.unsqueeze(0).expand(8, 152).clone(),
        core.one_hot(torch.arange(8) % 8), "F")
    zero_std_ok = bool(zero_std_probe["constant"])
    labels = torch.arange(16) % 8
    pred = labels.clone()
    metric = core.probe_metrics(
        dict(pred=pred, tie_count=0, margins=torch.ones(16)),
        labels)
    metric_ok = core.metrics_from_confusion(metric["confusion"])["hits"] == 16
    # time-match exact tie is separated and not counted as correct
    tpred = torch.zeros((1, core.HORIZON, 16, 32, 32),
                        dtype=torch.float64)
    ttruth = torch.zeros_like(tpred)
    last = torch.zeros((1, 16, 32, 32), dtype=torch.float64)
    tm = core.time_match_summary(tpred, ttruth, last)
    time_tie_ok = bool(tm["raw4"]["tie_count"] > 0
                       and tm["raw4"]["correct_tied_count"] > 0
                       and tm["controls"]["raw4"]["true_to_true"]
                       ["nearest_correct_count"] == 0)
    # dispersion constant rank
    disp = core.dispersion(torch.zeros((256, 8), dtype=torch.float64), [])
    dispersion_ok = bool(disp["constant"] and disp["effective_rank"] is None
                         and disp["trace"] == 0.0)
    # decision boundaries
    def base_counts(**over):
        c = dict(true_readout=dict(
            total=2560, valid=2560, hits=2560, all_valid=True,
            all_hit=True, ok=True,
            rejections={k: 0 for k in s740.REJECT_KEYS}),
            F0=256, R7=256, F7=256, X7=256, Z7=0,
            W_size=32, W_states=dict(hit=0, valid_miss=32, reject=0),
            H7_states=dict(hit=256, valid_miss=0, reject=0),
            F7_W=32, X7_W=32, W_F7_X7=[[0, 0], [0, 32]],
            by_state_speed={}, step_states=dict(hit=256, valid_miss=0,
                                                reject=0),
            W_joint=[], transfer_ok=True, transfer_gap=False)
        c.update(over)
        return c
    seed_ok = core.seed_decision(base_counts())["seed_label"] == \
        "recoverable_on_failures"
    w31 = core.seed_decision(base_counts(
        W_size=31, W_states=dict(hit=0, valid_miss=31, reject=0),
        F7_W=31, X7_W=31, W_F7_X7=[[0, 0], [0, 31]]))
    boundary_w = (w31["seed_label"] == "unresolved"
                  and w31["reason"] == ["small_W"])
    z65 = core.seed_decision(base_counts(Z7=65))
    boundary_z = z65["seed_label"] == "control_unresolved"
    diff25 = core.seed_decision(base_counts(
        F7=191, F0=216, R7=242, W_size=32, F7_W=16, X7_W=0,
        W_F7_X7=[[16, 0], [16, 0]]))
    # independent calculation: F7<192, F0-R7 differences 25 -> not reduced
    boundary_diff = diff25["seed_label"] == "unresolved"
    per = {str(s): base_counts() for s in core.SEEDS}
    decision = core.decide_main(per)
    seed_req_ok = decision["decision_label"] == "recoverable_on_failures"
    # 3/5 is insufficient, 4/5 sufficient
    per3 = {str(s): base_counts() for s in core.SEEDS}
    for s in (1, 2):
        per3[str(s)] = base_counts(
            W_size=31, W_states=dict(hit=0, valid_miss=31, reject=0),
            F7=255, X7=255, F7_W=31, X7_W=31,
            W_F7_X7=[[0, 0], [0, 31]])
    dec3 = core.decide_main(per3)
    seed_pool_ok = (decision["decision_label"] == "recoverable_on_failures"
                    and dec3["decision_label"] == "unresolved")
    # CUT/full gradient branch opposite check using core gradient helper
    grad_ok = True
    try:
        model = tr740.fresh(1).eval()
        batches = d740.training_clips(eval_base["paths"])
        one = batches[:16].clone()
        copied = deepcopy(model).eval()
        for p in copied.parameters():
            p.requires_grad_(True)
        out_full = tr740.loss_terms(
            copied, __import__("types").SimpleNamespace(
                target=copied, variance_weight=0), one, "B", "main")
        out_cut = tr740.loss_terms(
            copied, __import__("types").SimpleNamespace(
                target=copied, variance_weight=0), one, "C", "main")
        grad_ok = bool(torch.equal(out_full["prefix_loss"],
                                   out_cut["prefix_loss"])
                       and torch.equal(
                           torch.stack(out_full["trace"]["preds"], 1),
                           torch.stack(out_cut["trace"]["preds"], 1)))
    except Exception:
        grad_ok = False
    with TemporaryDirectory() as td:
        chain = Path(td) / "chain"
        (chain / "locks").mkdir(parents=True)
        pp = _write_json(chain / "protocol.json",
                         {"version": VERSION, "public_test": True})
        _write_pin(chain / "protocol.sha256", pp)
        r740._claim(chain, "lock", pp)
        r740._claim(chain, "calibrate", pp)
        r740._claim(chain, "diagnose", pp)
        cp = _write_json(chain / "calibration.json",
                         {"version": VERSION, "protocol_pin": pp})
        _write_pin(chain / "calibration.sha256", cp)
        sp = _write_json(chain / "summary.json",
                         {"version": VERSION, "protocol_pin": pp})
        _write_pin(chain / "summary.sha256", sp)
        mp = _write_json(chain / "manifest.json", {
            "version": VERSION, "protocol_pin": pp,
            "calibration_pin": cp,
            "files": {"protocol.json": pp, "calibration.json": cp,
                      "summary.json": sp},
        })
        _write_pin(chain / "manifest.sha256", mp)
        got_protocol, got_cal, got_manifest, got_summary = (
            _verify_output_chain(chain, pp, cp, mp))
        chain_read_ok = bool(
            got_protocol["version"] == VERSION
            and got_cal["protocol_pin"] == pp
            and got_manifest["files"]["summary.json"] == sp
            and got_summary["protocol_pin"] == pp)
        claims_ok = True
        for stage in ("lock", "calibrate", "diagnose"):
            try:
                r740._verify_claim(chain, stage, pp)
            except Exception:
                claims_ok = False
        duplicate_refused = False
        try:
            r740._claim(chain, "lock", pp)
        except ValueError:
            duplicate_refused = True
        forged_refused = False
        try:
            r740._verify_claim(chain, "lock", "0" * 64)
        except ValueError:
            forged_refused = True
        pin_tamper_refused = False
        try:
            r740._read_lock(chain / "summary.json", "0" * 64)
        except ValueError:
            pin_tamper_refused = True
        sidecar_ok = bool(
            (chain / "protocol.sha256").read_text() ==
            f"{pp}  protocol.json\n")
    lock_chain = dict(
        chain_read_ok=chain_read_ok, claims_ok=claims_ok,
        duplicate_refused=duplicate_refused,
        forged_refused=forged_refused,
        pin_tamper_refused=pin_tamper_refused,
        sidecar_ok=sidecar_ok,
    )
    synthetic_ok = bool(
        sketch_ok and tie_ok and zero_std_ok and metric_ok
        and time_tie_ok and dispersion_ok and seed_ok and boundary_w
        and boundary_z and boundary_diff and seed_pool_ok and grad_ok
        and all(lock_chain.values()))
    return dict(
        geometry=audit, baselines=baselines,
        synthetic=dict(
            sketch_ok=sketch_ok, exact_tie_ok=tie_ok,
            zero_std_ok=zero_std_ok, metric_ok=metric_ok,
            time_tie_ok=time_tie_ok, dispersion_constant_ok=dispersion_ok,
            seed_threshold_ok=seed_ok, boundary_w31_ok=boundary_w,
            boundary_z65_ok=boundary_z,
            boundary_diff25_ok=boundary_diff,
            seed_pooling_ok=seed_pool_ok, full_cut_prefix_ok=grad_ok,
        ),
        lock_chain=lock_chain,
        all_synthetic_ok=synthetic_ok,
        optimizer_updates=0, training_authorized=False,
        archive_reads=0,
    )


def main(argv=None):
    parser = argparse.ArgumentParser(prog="motion_v741_run")
    sub = parser.add_subparsers(dest="stage", required=True)
    sub.add_parser("self-test")
    p = sub.add_parser("preflight")
    p.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    p = sub.add_parser("lock")
    p.add_argument("--old-root", type=Path, required=True)
    p.add_argument("--old-pin", required=True)
    p.add_argument("--recover-from", type=Path)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--device", choices=("cpu", "cuda"), default="cuda")
    p.add_argument("--public-test", action="store_true")
    p = sub.add_parser("calibrate")
    p.add_argument("--old-root", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--pin", required=True)
    p.add_argument("--device", choices=("cpu", "cuda"), default="cuda")
    p.add_argument("--public-test", action="store_true")
    p = sub.add_parser("diagnose")
    p.add_argument("--old-root", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--pin", required=True)
    p.add_argument("--calibration-pin", required=True)
    p.add_argument("--device", choices=("cpu", "cuda"), default="cuda")
    p.add_argument("--public-test", action="store_true")
    p = sub.add_parser("verify")
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--pin", required=True)
    p.add_argument("--calibration-pin", required=True)
    p.add_argument("--manifest-pin", required=True)
    p.add_argument("--public-test", action="store_true")
    args = parser.parse_args(argv)
    print(f"motion_v741_run {args.stage} start", file=sys.stderr,
          flush=True)
    try:
        if args.stage == "self-test":
            result = self_test()
        elif args.stage == "preflight":
            result = preflight(args.device)
        elif args.stage == "lock":
            result = lock_stage(
                args.old_root, args.old_pin, args.out, args.device,
                public_test=args.public_test, recover_from=args.recover_from)
        elif args.stage == "calibrate":
            result = calibrate_stage(
                args.old_root, args.out, args.pin, args.device,
                public_test=args.public_test)
        elif args.stage == "diagnose":
            result = diagnose_stage(
                args.old_root, args.out, args.pin, args.calibration_pin,
                args.device, public_test=args.public_test)
        else:
            result = verify_stage(
                args.out, args.pin, args.calibration_pin,
                args.manifest_pin, public_test=args.public_test)
        print(json.dumps(result, ensure_ascii=False, allow_nan=False))
        print(f"motion_v741_run {args.stage} ok", file=sys.stderr,
              flush=True)
        return 0
    except Exception as exc:
        print(json.dumps(dict(
            error=str(exc), stage=args.stage,
            optimizer_updates=0, training_authorized=False,
        ), ensure_ascii=False, allow_nan=False))
        print(f"motion_v741_run {args.stage} failed: {exc}",
              file=sys.stderr, flush=True)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
