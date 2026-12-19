# SPDX-FileCopyrightText: 2026 ljm-233
# SPDX-License-Identifier: AGPL-3.0-only
"""V7.1.6.3 public performance benchmark on verified V7.1.6.2 assets.

The new entry reuses the accepted V7.1.6.1 public fixture, the locked
V7.1.6.2 numeric rules and its fresh-validation result.  The V7.1.6.1
performance protocol and failure record remain untouched.  Performance
rounds use the original scoring workload; strict behavior comparison and
locked-rule numeric diagnostics run in separate phases and all extra wall
time is reported separately, never inside the performance timing window.
"""
from __future__ import annotations

import argparse
from copy import deepcopy
from hashlib import sha256
import json
import math
import os
from pathlib import Path
import platform
import subprocess
import sys
from time import perf_counter
from typing import Any

import torch

from experiments import motion_v2_train as engine
from experiments import motion_v7161_bench as old_bench
from experiments import motion_v7162_numeric as numeric
from experiments import motion_v716_data as data
from experiments.motion_v2_data import SEEDS, require
from experiments.train_curriculum import initialization_sha

if os.environ.get("CUBLAS_WORKSPACE_CONFIG") is None and not torch.cuda.is_initialized():
    os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"

REPO = Path(__file__).resolve().parents[1]
VERSION = "genesis-motion-v7.1.6.3"
BASE = "a3eed3862b04c04bf2f583c5e3b63371049b30b8"
OLD_VERSION = old_bench.VERSION
NUMERIC_VERSION = numeric.VERSION
PROFILES = deepcopy(old_bench.PROFILES)
PROMOTION = deepcopy(old_bench.PROMOTION)
ADEQUACY = deepcopy(old_bench.ADEQUACY)
BOUNDARY = deepcopy(old_bench.BOUNDARY)
TIMING_SCOPE = (
    "parent wall from before timed child launch until that child exits and writes "
    "result.json/raw.pt; warmup and timing use only this child wall"
)
DIAGNOSTIC_SCOPE = (
    "strict behavior comparison runs in the parent after the timed child exits; "
    "numeric diagnostics run in a separate subprocess after the timed pair finishes; "
    "both are recorded as extra overhead and never added to performance wall/speedup"
)


def _json_default(value):
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, torch.Tensor):
        return value.tolist()
    raise TypeError(type(value).__name__)


def _save(path: Path, obj: Any) -> None:
    with path.open("x", encoding="utf-8") as stream:
        json.dump(obj, stream, indent=2, allow_nan=False, default=_json_default)
        stream.write("\n")


def _digest(path: Path) -> str:
    return sha256(path.read_bytes()).hexdigest()


def _git_head() -> str:
    return subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=REPO, text=True).strip()


def _source_hashes() -> dict:
    sources = dict(old_bench._source_hashes())
    sources["motion_v7163_bench"] = _digest(Path(__file__))
    sources["motion_v7162_numeric"] = _digest(Path(numeric.__file__))
    return sources


def protocol() -> dict:
    return dict(
        version=VERSION, base=BASE, commit=_git_head(), sources=_source_hashes(),
        reused=dict(
            fixture_version=OLD_VERSION, fixture_base=old_bench.BASE,
            numeric_version=NUMERIC_VERSION, numeric_base=numeric.BASE,
            numeric_accepted_commit=BASE,
            require_full_validation=True, no_recalibration=True,
            legacy_failure_record="docs/motion-v7-1-6-1-findings.md",
        ),
        evaluation=dict(
            profiles=deepcopy(PROFILES), pairs=300, questions=600, horizon=score_horizon(),
            paths="V7.1.6.1 public fixture evaluation paths",
            diagonal="V7.1.6.1 fixture legacy diagonal paths",
            noise_seed=numeric.score.RULES["main_noise_seed"],
            noise_scale=numeric.score.RULES["noise_scale"],
            old_tolerance_preserved=dict(atol=old_bench.ATOL, rtol=old_bench.RTOL),
        ),
        numeric=dict(
            version=numeric.VERSION, rules="locked V7.1.6.2 rules; never recalibrated",
            validation="full V7.1.6.2 fresh validation result; pinned before run",
            conditions=numeric.expected_condition_names(),
            metric_keys=sorted(numeric.expected_numeric_keys()),
            safety_factor=numeric.SAFETY_FACTOR,
            floor_atol=numeric.FLOOR_ATOL, floor_rtol=numeric.FLOOR_RTOL,
        ),
        performance=dict(
            thresholds=deepcopy(PROMOTION), warmup=True, smoke=True,
            sequence=["cpu->cuda", "cuda->cpu", "cpu->cuda"],
            timing_scope=TIMING_SCOPE, diagnostic_scope=DIAGNOSTIC_SCOPE,
        ),
        precision=dict(dtype="float32", cpu_threads=1, cuda_deterministic=True,
                       tf32=False, amp=False),
        diagnostic_batch=numeric.DIAG_BATCH,
        boundary=deepcopy(BOUNDARY),
        adequacy=deepcopy(ADEQUACY),
        no_formal_archive=True, no_reevaluate_old=True,
        no_recalibration=True, legacy_protocol_preserved=True,
    )


def score_horizon():
    return numeric.score.RULES["horizon"]


def _require_environment_snapshot(env_lock: Any) -> None:
    """Stop before any timed benchmark child when required environment info is missing."""
    require(isinstance(env_lock, dict), "environment snapshot missing; stopping before timed benchmark")
    for key in ("platform", "python", "machine", "torch", "cuda_version"):
        value = env_lock.get(key)
        require(isinstance(value, str) and value.strip(),
                f"environment {key} missing; stopping before timed benchmark")
    gpu = env_lock.get("gpu")
    require(isinstance(gpu, str) and gpu.strip(),
            "GPU environment information missing; stopping before timed benchmark")


def _require_runtime_environment(env: Any, device: str) -> None:
    require(isinstance(env, dict), "runtime environment missing")
    torch_value = env.get("torch")
    require(isinstance(torch_value, str) and torch_value.strip(),
            "runtime torch environment missing; stopping before scoring")
    if device == "cuda":
        gpu = env.get("gpu")
        require(isinstance(gpu, str) and gpu.strip(),
                "runtime GPU environment missing; stopping before scoring")


# ---------------------------------------------------------------------------
# Verified source assets
# ---------------------------------------------------------------------------

def _require_json_file(path: Path, label: str) -> None:
    require(isinstance(path, Path) and path.is_file() and not path.is_symlink(),
            f"{label} missing or symlink")


def load_reused_fixture(root: Path, pin: str, expected_commit: str = BASE,
                        require_official: bool = True) -> dict:
    """Verify and load the accepted V7.1.6.1 public fixture at its source commit."""
    require(isinstance(root, Path) and root.is_dir() and not root.is_symlink(),
            "invalid public fixture directory")
    if require_official:
        require(expected_commit == BASE, "fixture must be the accepted V7.1.6.2 baseline")
    old_bench._inventory(root, set(old_bench.FIXTURE_INVENTORY))
    pin_path = root/"manifest.sha256"
    manifest_path = root/"manifest.json"
    require(pin_path.is_file() and not pin_path.is_symlink()
            and pin_path.read_text().strip() == pin, "fixture pin file mismatch")
    require(_digest(manifest_path) == pin, "fixture manifest SHA mismatch")
    manifest = json.loads(manifest_path.read_text())
    require(manifest.get("kind") == "public_synthetic_fixture"
            and manifest.get("public") is True
            and manifest.get("base") == old_bench.BASE
            and manifest.get("version") == old_bench.VERSION,
            "not a public V7.1.6.1 fixture")
    current = old_bench.protocol()
    require(manifest.get("commit") == expected_commit,
            "fixture commit mismatch")
    require(manifest.get("protocol", {}).get("commit") == expected_commit,
            "fixture protocol commit mismatch")
    require(manifest.get("protocol", {}).get("version") == old_bench.VERSION,
            "fixture protocol version mismatch")
    require(manifest.get("protocol", {}).get("sources") == current["sources"],
            "fixture source digest mismatch")
    train_meta = manifest.get("train", {})
    require(train_meta.get("model") == current["fixture"]["model"],
            "fixture model mismatch")
    require(train_meta.get("weights") == current["fixture"]["weights"],
            "fixture weights mismatch")
    require(train_meta.get("anchors") == current["fixture"]["train_anchors"],
            "fixture train anchors mismatch")
    require(train_meta.get("updates") ==
            manifest.get("protocol", {}).get("fixture", {}).get("fixture_updates"),
            "fixture update budget mismatch")
    require(isinstance(train_meta.get("updates"), int)
            and 1 <= train_meta["updates"] <= old_bench.FIXTURE_UPDATES,
            "bad fixture update budget")
    if require_official:
        require(train_meta["updates"] == old_bench.FIXTURE_UPDATES,
                "official fixture budget required")
        require(manifest.get("optimizer_updates") ==
                old_bench.FIXTURE_UPDATES*len(SEEDS)*2,
                "official fixture optimizer budget required")
        require(manifest.get("scoring_optimizer_updates") == 0
                and manifest.get("archive_reads") == 0,
                "fixture scoring/no-archive lock failed")
    eval_meta = manifest.get("evaluation", {})
    require(eval_meta.get("path_hashes") ==
            data.hashes(data.pairs_for(list(old_bench.EVAL_IDS))),
            "fixture evaluation path hash mismatch")
    require(eval_meta.get("diagonal_hashes") == data.hashes(data.diagonal_paths()),
            "fixture legacy diagonal hash mismatch")
    expected = {f"{s}-{a}.pt" for s in SEEDS for a in ("A", "B")}
    old_bench._inventory(root/"weights", expected)
    old_bench._inventory(root/"probes", expected)
    weights, probes = {}, {}
    for name in sorted(expected):
        wp, pp = root/"weights"/name, root/"probes"/name
        require(_digest(wp) == manifest["weights"][name], "weight SHA mismatch "+name)
        require(_digest(pp) == manifest["probes"][name], "probe SHA mismatch "+name)
        state = torch.load(wp, map_location="cpu", weights_only=True)
        model = old_bench._model_from_config(train_meta["model"])
        model.load_state_dict(state, strict=True)
        require(initialization_sha(model) == manifest["states"][name],
                "state digest mismatch "+name)
        model.eval().requires_grad_(False)
        weights[name] = model
        probe = torch.load(pp, map_location="cpu", weights_only=True)
        require(isinstance(probe, (tuple, list)) and len(probe) == 2
                and all(isinstance(t, torch.Tensor) and torch.isfinite(t).all() for t in probe),
                "bad probe "+name)
        probes[name] = tuple(t.detach().cpu() for t in probe)
    return dict(root=root, pin=pin, manifest=manifest, weights=weights,
                probes=probes, evaluation=eval_meta)


def accepted_numeric_protocol() -> dict:
    proto = numeric.protocol()
    proto["commit"] = BASE
    return proto


def verify_locked_rules(rules_path: Path, rules_pin: str, fixture_pin: str,
                        proto: dict | None = None) -> dict:
    """Verify the locked V7.1.6.2 rules and every calibration/protocol lock."""
    proto = accepted_numeric_protocol() if proto is None else proto
    _require_json_file(rules_path, "rules file")
    require(_digest(rules_path) == rules_pin, "rules SHA mismatch")
    rules = json.loads(rules_path.read_text())
    require(rules.get("version") == NUMERIC_VERSION
            and rules.get("base") == numeric.BASE
            and rules.get("commit") == BASE
            and rules.get("sources") == proto["sources"],
            "rules provenance mismatch")
    require(rules.get("fixture_pin") == fixture_pin, "rules fixture mismatch")
    require(rules.get("protocol_digest") == numeric.protocol_digest(proto),
            "rules protocol digest mismatch")
    require(rules.get("safety_factor") == numeric.SAFETY_FACTOR
            and rules.get("floor_atol") == numeric.FLOOR_ATOL
            and rules.get("floor_rtol") == numeric.FLOOR_RTOL,
            "rules tolerance parameters changed")
    for key, rule in rules.get("keys", {}).items():
        require(isinstance(rule, dict)
                and rule.get("atol") >= numeric.FLOOR_ATOL
                and rule.get("rtol") >= numeric.FLOOR_RTOL,
                "rule tolerance below floor: "+str(key))
    checks = numeric.calibration_checks(rules, proto)
    require(all(checks.values()), "incomplete locked numeric rules: "+
            json.dumps(sorted(k for k, v in checks.items() if not v)))
    return dict(rules=rules, checks=checks, proto=proto)


def verify_validation_result(validation_root: Path, validation_pin: str,
                             fixture_pin: str, rules_path: Path, rules_pin: str,
                             rules: dict, proto: dict | None = None) -> dict:
    """Verify the fresh V7.1.6.2 validation summary and pinned numeric metrics."""
    proto = accepted_numeric_protocol() if proto is None else proto
    require(isinstance(validation_root, Path) and validation_root.is_dir()
            and not validation_root.is_symlink(), "invalid validation directory")
    summary_path = validation_root/"summary.json"
    summary_pin_path = validation_root/"summary.sha256"
    metrics_path = validation_root/"numeric_metrics.json"
    for path, label in ((summary_path, "validation summary"),
                        (summary_pin_path, "validation summary pin"),
                        (metrics_path, "validation numeric metrics")):
        _require_json_file(path, label)
    require(summary_pin_path.read_text().strip() == validation_pin,
            "validation pin file mismatch")
    require(_digest(summary_path) == validation_pin,
            "validation summary SHA mismatch")
    summary = json.loads(summary_path.read_text())
    require(summary.get("version") == NUMERIC_VERSION
            and summary.get("commit") == BASE
            and summary.get("fixture_pin") == fixture_pin
            and summary.get("rules_pin") == rules_pin,
            "validation provenance mismatch")
    require(summary.get("protocol_digest") == numeric.protocol_digest(proto),
            "validation protocol digest mismatch")
    require(summary.get("eligible_for_performance") is True
            and summary.get("protocol_complete") is True
            and summary.get("promotion_reasons") == [],
            "validation was not a complete eligible V7.1.6.2 validation")
    metrics_pin = summary.get("numeric_metrics_pin")
    require(isinstance(metrics_pin, str) and len(metrics_pin) == 64,
            "validation numeric_metrics_pin missing")
    require(_digest(metrics_path) == metrics_pin,
            "validation numeric metrics SHA mismatch")
    metrics = json.loads(metrics_path.read_text())
    applied = numeric.apply_numeric_rules(metrics, rules)
    require(applied["ok"], "locked rules reject validation numeric metrics: "+
            json.dumps(applied["violations"][:4]))
    behavior = summary.get("decisions", {}).get("behavior_equivalence")
    numeric_decision = summary.get("decisions", {}).get("numeric_stability")
    val_meta = summary.get("validation", {})
    require(isinstance(behavior, dict) and behavior.get("passed") is True
            and behavior.get("diagnostic_behavior_ok") is True
            and behavior.get("diagonal_paths") == numeric.DIAGONAL_PATHS
            and behavior.get("diagonal_sha256") == val_meta.get("diagonal_sha256")
            and numeric._behavior_counts_zero(behavior.get("counts"))
            and numeric._behavior_counts_zero(behavior.get("diagnostic_behavior")),
            "validation behavior equivalence did not pass strictly")
    require(isinstance(numeric_decision, dict)
            and numeric_decision.get("passed") is True
            and numeric_decision.get("ok") is True
            and numeric_decision.get("violations") == []
            and numeric_decision.get("validation_paths") == numeric.VALIDATION_PATHS
            and numeric_decision.get("validation_sha256") == summary.get("validation_sha256")
            and numeric_decision.get("validation_diagonal_sha256")
            == val_meta.get("diagonal_sha256"),
            "validation numeric stability did not pass")
    diag = dict(
        paths=val_meta.get("paths"),
        diagonal_paths=val_meta.get("diagonal_paths"),
        diagonal_sha256=val_meta.get("diagonal_sha256"),
        conditions=val_meta.get("conditions"),
        seeds=val_meta.get("seeds"),
        arms=val_meta.get("arms"),
        behavior=behavior.get("diagnostic_behavior"),
    )
    checks = numeric.promotion_checks(
        rules, diag, behavior, numeric_decision, True,
        numeric.validation_paths(), summary.get("validation_sha256"),
        val_meta.get("diagonal_sha256"), val_meta.get("seeds"),
        val_meta.get("arms"), proto)
    require(all(checks.values()), "validation promotion checks failed: "+
            json.dumps(sorted(k for k, v in checks.items() if not v)))
    require(checks == summary.get("protocol_checks"),
            "validation protocol_checks mismatch")
    return dict(summary=summary, metrics=metrics, metrics_pin=metrics_pin,
                applied=applied, checks=checks, proto=proto)


def verify_reused_assets(fixture_root: Path, fixture_pin: str,
                         rules_path: Path, rules_pin: str,
                         validation_root: Path, validation_pin: str,
                         expected_commit: str = BASE,
                         require_official: bool = True) -> dict:
    """Load and cross-verify fixture, locked rules and validation provenance."""
    fixture = load_reused_fixture(fixture_root, fixture_pin,
                                  expected_commit=expected_commit,
                                  require_official=require_official)
    verified_rules = verify_locked_rules(rules_path, rules_pin, fixture_pin)
    verified_validation = verify_validation_result(
        validation_root, validation_pin, fixture_pin, rules_path, rules_pin,
        verified_rules["rules"], verified_rules["proto"])
    return dict(
        fixture=fixture, rules=verified_rules["rules"],
        rules_checks=verified_rules["checks"],
        validation=verified_validation,
        provenance=dict(
            baseline=BASE, fixture_pin=fixture_pin,
            fixture_manifest_commit=fixture["manifest"]["commit"],
            fixture_manifest_sources=fixture["manifest"]["protocol"]["sources"],
            rules_pin=rules_pin, rules_commit=verified_rules["rules"]["commit"],
            validation_pin=validation_pin,
            validation_metrics_pin=verified_validation["metrics_pin"],
            validation_commit=verified_validation["summary"]["commit"],
            validation_checks=verified_validation["checks"],
            rules_checks=verified_rules["checks"],
            old_protocol_version=OLD_VERSION,
            numeric_protocol_version=NUMERIC_VERSION,
            old_tolerance_preserved=dict(atol=old_bench.ATOL, rtol=old_bench.RTOL),
        ),
    )


# ---------------------------------------------------------------------------
# Scoring child and diagnostic child
# ---------------------------------------------------------------------------

def score_fixture(fixture_root: Path, pin: str, device: str, profile: str,
                  out_dir: Path, expected_commit: str = BASE,
                  require_official: bool = True) -> dict:
    """Run the unchanged V7.1.6.1 scoring workload on a verified fixture."""
    require(device in ("cpu", "cuda"), "bad device")
    require(profile in PROFILES, "unknown profile")
    require(isinstance(out_dir, Path) and not out_dir.exists() and not out_dir.is_symlink(),
            "use a new child output directory")
    start = perf_counter()
    env = engine.configure(device)
    _require_runtime_environment(env, device)
    if device == "cuda":
        require(torch.cuda.is_available(), "CUDA unavailable; no CPU fallback")
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()
    t0 = perf_counter()
    fixture = load_reused_fixture(fixture_root, pin, expected_commit,
                                  require_official)
    loading_s = perf_counter()-t0
    if profile == "public":
        paths = old_bench.public_paths(profile)
        require(data.hashes(paths) == fixture["manifest"]["evaluation"]["path_hashes"],
                "public evaluation paths digest mismatch")
    t1 = perf_counter()
    base_case = old_bench.public_base(profile)
    inputs_s = perf_counter()-t1
    seeds = PROFILES[profile]["seeds"]
    arms = PROFILES[profile]["arms"]
    seeds_out, raw_all, aggregation = {}, {}, {}
    timings = {}
    for seed in seeds:
        arms_out = {}
        for arm in arms:
            name = f"{seed}-{arm}.pt"
            cpu_model = fixture["weights"][name]
            probe = fixture["probes"][name]
            model = old_bench.CpuTimingProxy(cpu_model) if device == "cpu" else \
                old_bench.CudaRolloutProxy(cpu_model, old_bench.TRANSFER_BATCH)
            if device == "cuda":
                torch.cuda.synchronize()
                e0 = torch.cuda.Event(enable_timing=True)
                e1 = torch.cuda.Event(enable_timing=True)
                e0.record()
            m0 = perf_counter()
            main, main_raw, main_timing = old_bench.evaluate_main_recorded(
                model, probe, base_case)
            main_wall = perf_counter()-m0
            if device == "cuda":
                e1.record(); torch.cuda.synchronize()
                main_cuda_event = e0.elapsed_time(e1)/1000
            else:
                main_cuda_event = None
            if device == "cuda":
                e0 = torch.cuda.Event(enable_timing=True)
                e1 = torch.cuda.Event(enable_timing=True)
                e0.record()
            e0t = perf_counter()
            exploratory, exp_raw, exp_timing = old_bench.evaluate_exploratory_recorded(
                model, probe, base_case)
            exp_wall = perf_counter()-e0t
            if device == "cuda":
                e1.record(); torch.cuda.synchronize()
                exp_cuda_event = e0.elapsed_time(e1)/1000
            else:
                exp_cuda_event = None
            arms_out[arm] = dict(main=main, exploratory=exploratory)
            raw_run = dict(seed=seed, arm=arm, main=main_raw, exploratory=exp_raw)
            raw_all[f"{seed}-{arm}"] = raw_run
            agg = old_bench.aggregation_check_run(arms_out[arm], raw_run)
            aggregation[f"{seed}-{arm}"] = agg
            timings[f"{seed}-{arm}"] = dict(
                loading_s=loading_s, inputs_s=inputs_s,
                main_wall_s=main_wall, exploratory_wall_s=exp_wall,
                main_timing=main_timing, exploratory_timing=exp_timing,
                model_stats=dict(model.stats), cuda_event_main_s=main_cuda_event,
                cuda_event_exploratory_s=exp_cuda_event,
                total_model_wall_s=main_wall+exp_wall)
            del model
        comparison = old_bench.score.compare_seed(seed, arms_out)
        seeds_out[str(seed)] = dict(seed=seed, arms=arms_out, comparison=comparison)
    rows = [seeds_out[str(s)]["comparison"] for s in seeds]
    verdict = (old_bench.score.verdict(rows) if tuple(seeds) == tuple(SEEDS)
               else dict(passed=None, reason="profile_not_five_seeds",
                         supporting_seeds=[r["seed"] for r in rows if r["supports"]]))
    checklist = dict(
        rules=old_bench.score.RULES, items=list(old_bench.score.CHECKLIST),
        per_seed={str(s): seeds_out[str(s)]["comparison"]["checks"] for s in seeds},
        h8_by_seed={str(s): seeds_out[str(s)]["comparison"]["h8"] for s in seeds},
        verdict=verdict,
    )
    if device == "cuda":
        torch.cuda.synchronize()
        peak_alloc = torch.cuda.max_memory_allocated()
        peak_res = torch.cuda.max_memory_reserved()
        total_mem = torch.cuda.get_device_properties(0).total_memory
    else:
        peak_alloc = peak_res = total_mem = None
    result = dict(
        version=VERSION, baseline=BASE, source_protocol_version=OLD_VERSION,
        commit=_git_head(), fixture_pin=pin, device=device, profile=profile,
        environment=env,
        platform=dict(python=platform.python_version(), system=platform.platform(),
                      machine=platform.machine(), cpu_count=os.cpu_count()),
        peak_allocated_bytes=peak_alloc, peak_reserved_bytes=peak_res,
        device_total_bytes=total_mem, host_peak_rss_kb=old_bench._host_peak_rss_kb(),
        seeds=seeds_out, checklist=checklist, aggregation=aggregation,
        timings=timings, scoring_optimizer_updates=0, archive_reads=0,
        total_wall_s=perf_counter()-start,
    )
    out_dir.mkdir(mode=0o700)
    _save(out_dir/"result.json", result)
    with (out_dir/"raw.pt").open("xb") as stream:
        torch.save(raw_all, stream)
    return dict(result_path=str(out_dir/"result.json"), raw_path=str(out_dir/"raw.pt"),
                device=device, profile=profile, total_wall_s=result["total_wall_s"],
                aggregation_ok=all(a["ok"] for a in aggregation.values()),
                raw_sha256=_digest(out_dir/"raw.pt"),
                result_sha256=_digest(out_dir/"result.json"))


def diagnose_fixture(fixture_root: Path, pin: str, profile: str, out_dir: Path,
                     expected_commit: str = BASE,
                     require_official: bool = True) -> dict:
    """Run locked-rule diagnostics in a separate diagnostic child process."""
    require(profile in PROFILES, "unknown profile")
    require(isinstance(out_dir, Path) and not out_dir.exists() and not out_dir.is_symlink(),
            "use a new diagnostic output directory")
    require(torch.cuda.is_available(), "CUDA unavailable; no CPU fallback")
    env = engine.configure("cuda")
    _require_runtime_environment(env, "cuda")
    fixture = load_reused_fixture(fixture_root, pin, expected_commit,
                                  require_official)
    paths = old_bench.public_paths(profile)
    diagonal = data.diagonal_paths()
    require(data.hashes(paths) == fixture["manifest"]["evaluation"]["path_hashes"]
            if profile == "public" else True, "profile path hash mismatch")
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()
    result = numeric.run_diagnostics(
        fixture, paths, seeds=PROFILES[profile]["seeds"],
        arms=PROFILES[profile]["arms"], diagonal_paths=diagonal)
    peak_alloc = peak_res = total_mem = None
    if torch.cuda.is_available():
        torch.cuda.synchronize()
        peak_alloc = torch.cuda.max_memory_allocated()
        peak_res = torch.cuda.max_memory_reserved()
        total_mem = torch.cuda.get_device_properties(0).total_memory
    result.update(
        version=VERSION, baseline=BASE, fixture_pin=pin, profile=profile,
        path_sha256=numeric._paths_hash(paths),
        diagonal_paths=len(diagonal),
        diagonal_sha256=numeric._paths_hash(diagonal),
        diagnostic_peak_allocated_bytes=peak_alloc,
        diagnostic_peak_reserved_bytes=peak_res,
        diagnostic_device_total_bytes=total_mem,
        archive_reads=0, optimizer_updates=0,
    )
    out_dir.mkdir(mode=0o700)
    _save(out_dir/"diagnostic.json", result)
    return dict(diagnostic_path=str(out_dir/"diagnostic.json"),
                diagnostic_sha256=_digest(out_dir/"diagnostic.json"),
                profile=profile, paths=len(paths),
                conditions=result["conditions"])


# ---------------------------------------------------------------------------
# Strict behavior and locked numeric verification
# ---------------------------------------------------------------------------

def _load_raw(path: str) -> dict:
    return torch.load(Path(path), map_location="cpu", weights_only=True)


def behavior_bundle(result: dict, raw: dict) -> dict:
    """Adapt the V7.1.6.1 recorded run to the V7.1.6.2 strict bundle shape."""
    results, raws, comparisons = {}, {}, {}
    for seed_key, seed_row in result["seeds"].items():
        for arm, arm_data in seed_row["arms"].items():
            run_key = f"{seed_key}-{arm}"
            results[run_key] = arm_data
            raw_run = raw[run_key]
            raws[run_key] = dict(main=raw_run["main"],
                                 exploratory=raw_run["exploratory"])
        comparisons[str(seed_key)] = seed_row["comparison"]
    verdict = result["checklist"]["verdict"]
    comparisons["verdict"] = verdict
    return dict(results=results, raws=raws, comparisons=comparisons, verdict=verdict)


def strict_behavior_compare(cpu_run: dict, gpu_run: dict) -> dict:
    """Run V7.1.6.2 strict zero-difference behavior comparison on timed runs."""
    cpu_bundle = behavior_bundle(cpu_run["result"], _load_raw(cpu_run["raw_path"]))
    gpu_bundle = behavior_bundle(gpu_run["result"], _load_raw(gpu_run["raw_path"]))
    return numeric.compare_behavior_runs(cpu_bundle, gpu_bundle)


def verify_diagnostic_result(diagnostic: dict, rules: dict, profile: str,
                             fixture_pin: str, *,
                             expected_commit: str = BASE,
                             require_official: bool = True) -> dict:
    """Check diagnostic behavior and apply the locked V7.1.6.2 numeric rules."""
    require(diagnostic.get("version") == VERSION
            and diagnostic.get("baseline") == BASE
            and diagnostic.get("fixture_pin") == fixture_pin
            and diagnostic.get("profile") == profile,
            "diagnostic provenance mismatch")
    paths = old_bench.public_paths(profile)
    require(diagnostic.get("paths") == len(paths)
            and diagnostic.get("path_sha256") == numeric._paths_hash(paths),
            "diagnostic path inventory mismatch")
    diagonal = data.diagonal_paths()
    require(diagnostic.get("diagonal_paths") == numeric.DIAGONAL_PATHS
            and diagnostic.get("diagonal_sha256") == numeric._paths_hash(diagonal),
            "diagnostic diagonal inventory mismatch")
    require(diagnostic.get("conditions") == numeric.expected_condition_names(),
            "diagnostic condition inventory mismatch")
    require(diagnostic.get("seeds") == list(PROFILES[profile]["seeds"])
            and diagnostic.get("arms") == list(PROFILES[profile]["arms"]),
            "diagnostic seed/arm inventory mismatch")
    behavior_ok = numeric._behavior_counts_zero(diagnostic.get("behavior"))
    applied = numeric.apply_numeric_rules(diagnostic["stats"], rules)
    return dict(ok=bool(behavior_ok and applied["ok"]),
                diagnostic_behavior_ok=behavior_ok,
                diagnostic_behavior=diagnostic.get("behavior"),
                numeric_ok=bool(applied["ok"]),
                violations=applied["violations"],
                max_ratio=applied["max_ratio"],
                metric_count=len(applied["per_key"]),
                applied=applied)


def _run_child(fixture_root: Path, pin: str, device: str, profile: str,
               out_dir: Path, log_dir: Path, label: str,
               expected_commit: str = BASE,
               require_official: bool = True) -> dict:
    log_dir.mkdir(parents=True, exist_ok=True)
    stdout = log_dir/f"{label}.out"
    stderr = log_dir/f"{label}.err"
    cmd = [sys.executable, "-B", "-m", "experiments.motion_v7163_bench", "_child",
           "--fixture", str(fixture_root), "--pin", pin, "--device", device,
           "--profile", profile, "--out", str(out_dir)]
    if expected_commit != BASE:
        cmd.extend(["--expected-commit", expected_commit])
    if not require_official:
        cmd.append("--allow-reduced")
    t0 = perf_counter()
    with stdout.open("wb") as out, stderr.open("wb") as err:
        proc = subprocess.run(cmd, cwd=REPO, stdout=out, stderr=err, check=False)
    wall = perf_counter()-t0
    if proc.returncode != 0:
        raise ValueError(f"child failed ({label}) rc={proc.returncode}: "
                         + stderr.read_text()[-2000:])
    summary = json.loads(stdout.read_text())
    result = json.loads((out_dir/"result.json").read_text())
    return dict(label=label, device=device, profile=profile, wall_s=wall,
                stdout_json=summary, result=result,
                result_path=str(out_dir/"result.json"),
                raw_path=str(out_dir/"raw.pt"))


def _run_diag_child(fixture_root: Path, pin: str, profile: str, out_dir: Path,
                    log_dir: Path, label: str,
                    expected_commit: str = BASE,
                    require_official: bool = True) -> dict:
    log_dir.mkdir(parents=True, exist_ok=True)
    stdout = log_dir/f"{label}.out"
    stderr = log_dir/f"{label}.err"
    cmd = [sys.executable, "-B", "-m", "experiments.motion_v7163_bench", "_diag",
           "--fixture", str(fixture_root), "--pin", pin,
           "--profile", profile, "--out", str(out_dir)]
    if expected_commit != BASE:
        cmd.extend(["--expected-commit", expected_commit])
    if not require_official:
        cmd.append("--allow-reduced")
    t0 = perf_counter()
    with stdout.open("wb") as out, stderr.open("wb") as err:
        proc = subprocess.run(cmd, cwd=REPO, stdout=out, stderr=err, check=False)
    wall = perf_counter()-t0
    if proc.returncode != 0:
        raise ValueError(f"diagnostic child failed ({label}) rc={proc.returncode}: "
                         + stderr.read_text()[-2000:])
    summary = json.loads(stdout.read_text())
    diagnostic = json.loads((out_dir/"diagnostic.json").read_text())
    return dict(label=label, wall_s=wall, stdout_json=summary,
                diagnostic=diagnostic,
                diagnostic_path=str(out_dir/"diagnostic.json"),
                diagnostic_sha256=_digest(out_dir/"diagnostic.json"))


def _verify_pair_round(cpu_run: dict, gpu_run: dict, rules: dict, profile: str,
                       fixture_pin: str, fixture_root: Path,
                       diagnostics_root: Path, logs_dir: Path, label: str,
                       expected_commit: str = BASE,
                       require_official: bool = True) -> dict:
    """Run strict behavior comparison then separate locked-rule diagnostics."""
    t0 = perf_counter()
    behavior = strict_behavior_compare(cpu_run, gpu_run)
    behavior_wall = perf_counter()-t0
    diag_dir = diagnostics_root/label
    diag_run = _run_diag_child(
        fixture_root, fixture_pin, profile, diag_dir, logs_dir,
        f"{label}-diag", expected_commit=expected_commit,
        require_official=require_official)
    t_rule = perf_counter()
    numeric_check = verify_diagnostic_result(
        diag_run["diagnostic"], rules, profile, fixture_pin,
        expected_commit=expected_commit, require_official=require_official)
    rule_wall = perf_counter()-t_rule
    overhead = dict(
        behavior_check_wall_s=behavior_wall,
        diagnostic_child_wall_s=diag_run["wall_s"],
        numeric_rule_check_wall_s=rule_wall,
        total_extra_wall_s=behavior_wall+diag_run["wall_s"]+rule_wall,
        note="all values are outside performance timing",
    )
    return dict(
        label=label, profile=profile,
        ok=bool(behavior["ok"] and numeric_check["ok"]),
        behavior=dict(ok=behavior["ok"], counts=behavior["counts"],
                      first_diff=behavior["first_diff"],
                      summary_diffs=behavior["summary_diffs"],
                      comparison_diffs=behavior["comparison_diffs"],
                      verdict_diff=behavior["verdict_diff"],
                      wall_s=behavior_wall),
        numeric=dict(ok=numeric_check["ok"],
                     diagnostic_behavior_ok=numeric_check["diagnostic_behavior_ok"],
                     numeric_ok=numeric_check["numeric_ok"],
                     violations=numeric_check["violations"],
                     max_ratio=numeric_check["max_ratio"],
                     metric_count=numeric_check["metric_count"],
                     wall_s=rule_wall),
        diagnostic_behavior=numeric_check.get("diagnostic_behavior"),
        diagnostic_pin=diag_run["diagnostic_sha256"],
        diagnostic_peak_allocated_bytes=diag_run["diagnostic"].get("diagnostic_peak_allocated_bytes"),
        diagnostic_peak_reserved_bytes=diag_run["diagnostic"].get("diagnostic_peak_reserved_bytes"),
        overhead=overhead,
    )


# ---------------------------------------------------------------------------
# Timing, promotion and summary
# ---------------------------------------------------------------------------

def _pair_timed_runs(timed: list[dict]) -> list[dict]:
    paired = {}
    for run in timed:
        pair = run.get("pair")
        device = run.get("device")
        require(pair in (1, 2, 3) and device in ("cpu", "cuda"),
                "bad benchmark round metadata")
        require(device not in paired.setdefault(pair, {}),
                "duplicate device in benchmark round")
        paired[pair][device] = run
    require(set(paired) == {1, 2, 3}
            and all(set(v) == {"cpu", "cuda"} for v in paired.values()),
            "incomplete benchmark round pairing")
    rounds = []
    for pair in (1, 2, 3):
        cpu, gpu = paired[pair]["cpu"], paired[pair]["cuda"]
        order = sorted([cpu, gpu], key=lambda r: r.get("pos", 0))
        rounds.append(dict(pair=pair, cpu=cpu, gpu=gpu,
                           order="->".join(r["device"] for r in order)))
    return rounds


def _median(values: list[float]) -> float:
    vals = sorted(values)
    n = len(vals)
    return vals[n//2] if n % 2 else (vals[n//2-1]+vals[n//2])/2


def _timing_rows(rounds: list[dict]) -> list[dict]:
    """Build performance pairs solely from the timed child wall_s fields."""
    rows = []
    for round_ in rounds:
        cpu, gpu = round_["cpu"], round_["gpu"]
        rows.append(dict(pair=round_["pair"], order=round_["order"],
                         cpu_wall_s=cpu["wall_s"], gpu_wall_s=gpu["wall_s"],
                         speedup=cpu["wall_s"]/gpu["wall_s"]))
    return rows


def promotion_decision(profile: str, profile_meta: dict, correctness_ok: bool,
                       boundary_ok: bool, adequacy: dict, pairs: list,
                       resources: dict, smoke_ok: bool, warmups: dict,
                       verification_checks: dict | None = None) -> dict:
    """Preserve V7.1.6.1 thresholds and require all V7.1.6.3 verification."""
    decision = old_bench.promotion_decision(
        profile, profile_meta, correctness_ok, boundary_ok, adequacy, pairs,
        resources, smoke_ok, warmups)
    checks = dict(verification_checks or {})
    decision = deepcopy(decision)
    decision["verification_checks"] = checks
    decision["thresholds_preserved"] = (PROMOTION == old_bench.PROMOTION
                                        and PROMOTION["min_speedup"] == 1.5
                                        and PROMOTION["max_vram_fraction"] == .70
                                        and PROMOTION["required_fast_pairs"] == 3
                                        and PROMOTION["required_paths"] == 600
                                        and PROMOTION["required_seeds"] == 5
                                        and PROMOTION["required_rounds"] == 3)
    if checks and not all(checks.values()):
        bad = sorted(k for k, v in checks.items() if not v)
        decision["eligible"] = False
        decision["suggested"] = False
        decision["reasons"] = list(decision.get("reasons", [])) + [
            "verification:"+key for key in bad]
        decision.setdefault("prerequisite_reasons", [])
        decision["prerequisite_reasons"] = list(decision["prerequisite_reasons"]) + [
            "verification:"+key for key in bad]
    return decision


def _formal_verification_checks(smoke_verification: dict | None,
                                round_verifications: list[dict],
                                repeat_behavior: list[dict],
                                provenance: dict,
                                environment_ok: bool,
                                aggregation_ok: bool) -> dict:
    smoke_v = smoke_verification or {}
    check_rounds = len(round_verifications) == 3
    formal_behavior_ok = (check_rounds
                          and all(v.get("behavior", {}).get("ok")
                                  for v in round_verifications))
    formal_numeric_ok = (check_rounds
                         and all(v.get("numeric", {}).get("ok")
                                 for v in round_verifications))
    repeat_ok = (len(repeat_behavior) == 2
                 and all(v.get("ok") for v in repeat_behavior))
    behavior_ok = bool(smoke_v.get("behavior", {}).get("ok")
                       and smoke_v.get("numeric", {}).get("ok")
                       and formal_behavior_ok and formal_numeric_ok
                       and repeat_ok)
    numeric_ok = bool(smoke_v.get("numeric", {}).get("ok")
                      and formal_numeric_ok)
    return dict(
        provenance_ok=bool(provenance),
        environment_ok=bool(environment_ok),
        aggregation_ok=bool(aggregation_ok),
        smoke_strict_behavior_ok=bool(smoke_v.get("behavior", {}).get("ok")),
        smoke_numeric_rules_ok=bool(smoke_v.get("numeric", {}).get("ok")),
        formal_strict_behavior_ok=bool(formal_behavior_ok),
        formal_numeric_rules_ok=bool(formal_numeric_ok),
        repeat_strict_behavior_ok=bool(repeat_ok),
        all_verification_ok=bool(behavior_ok and numeric_ok),
    )


def _write_failure_summary(root: Path, plan_pin: str, fixture_pin: str,
                           rules_pin: str, validation_pin: str,
                           failure_stage: str, failure_message: str,
                           partial: dict) -> dict:
    """Persist a locked failure record without touching old protocol records."""
    summary = dict(
        version=VERSION, baseline=BASE, commit=_git_head(),
        plan_pin=plan_pin, fixture_pin=fixture_pin, rules_pin=rules_pin,
        validation_pin=validation_pin, status=failure_stage,
        valid=False, failure_stage=failure_stage,
        failure_message=failure_message, partial=partial,
        optimizer_updates=0, archive_reads=0,
    )
    summary_pin = _write_locked(root/"failure.json", summary)
    _write_pin(root/"failure.sha256", summary_pin)
    return dict(failure_pin=summary_pin, failure=summary)


def _write_locked(path: Path, obj: Any) -> str:
    _save(path, obj)
    path.chmod(0o400)
    return _digest(path)


def _write_pin(path: Path, pin: str) -> None:
    with path.open("x", encoding="utf-8") as stream:
        stream.write(pin+"\n")
    path.chmod(0o400)


def benchmark(fixture_root: Path, fixture_pin: str, rules_path: Path,
              rules_pin: str, validation_root: Path, validation_pin: str,
              root: Path, profile: str = "public", execute_public: bool = False,
              smoke_first: bool = True, expected_commit: str = BASE,
              require_official: bool = True) -> dict:
    """Outer entry: verify reused assets, warm up, smoke-verify, then time 3 pairs."""
    require(execute_public, "public benchmark requires --execute-public")
    require(profile in PROFILES, "unknown profile")
    require(isinstance(root, Path) and not root.exists() and not root.is_symlink()
            and root.parent.is_dir() and not root.resolve().is_relative_to(REPO),
            "use a new benchmark directory outside the repository")
    t_assets = perf_counter()
    assets = verify_reused_assets(
        fixture_root, fixture_pin, rules_path, rules_pin,
        validation_root, validation_pin, expected_commit=expected_commit,
        require_official=require_official)
    assets_wall = perf_counter()-t_assets
    environment_lock = old_bench._environment_snapshot()
    _require_environment_snapshot(environment_lock)
    rules = assets["rules"]
    fixture = assets["fixture"]
    paths = old_bench.public_paths(profile)
    input_hashes = (fixture["manifest"]["evaluation"]["path_hashes"]
                    if profile == "public" else data.hashes(paths))
    plan = dict(
        protocol=protocol(), baseline=BASE, fixture_pin=fixture_pin,
        rules_pin=rules_pin, validation_pin=validation_pin,
        validation_metrics_pin=assets["validation"]["metrics_pin"],
        assets=assets["provenance"], profile=profile,
        profile_meta=deepcopy(PROFILES[profile]),
        public_inputs=dict(profile=profile, paths=len(paths),
                           hashes=input_hashes,
                           diagonal_hashes=fixture["manifest"]["evaluation"]["diagonal_hashes"],
                           noise_seed=old_bench.score.RULES["main_noise_seed"],
                           noise_scale=old_bench.score.RULES["noise_scale"],
                           pair_order="fast/slow opposite-direction pairs from pairs_for",
                           estimator_list=list(old_bench.score.CHECKLIST)),
        environment_lock=environment_lock,
        sequence=["cpu->cuda", "cuda->cpu", "cpu->cuda"],
        timing_scope=TIMING_SCOPE, diagnostic_scope=DIAGNOSTIC_SCOPE,
        precision=dict(dtype="float32", cpu_threads=1, cuda_deterministic=True),
        transfer_batch=old_bench.TRANSFER_BATCH,
        old_tolerance_preserved=dict(atol=old_bench.ATOL, rtol=old_bench.RTOL),
        numeric=dict(version=numeric.VERSION, rules_pin=rules_pin,
                     validation_pin=validation_pin,
                     validation_metrics_pin=assets["validation"]["metrics_pin"],
                     conditions=numeric.expected_condition_names(),
                     metric_keys=sorted(numeric.expected_numeric_keys())),
        promotion=deepcopy(PROMOTION), boundary=deepcopy(BOUNDARY),
        adequacy=deepcopy(ADEQUACY), no_formal_archive=True,
        no_reevaluate_old=True, no_recalibration=True,
        legacy_protocol_preserved=True,
    )
    root.mkdir(mode=0o700)
    plan_pin = _write_locked(root/"plan.json", plan)
    _write_pin(root/"plan.sha256", plan_pin)
    runs_dir = root/"runs"; logs_dir = root/"logs"
    diag_dir = root/"diagnostics"
    runs_dir.mkdir(mode=0o700); logs_dir.mkdir(mode=0o700)
    diag_dir.mkdir(mode=0o700)
    warmups, smoke = {}, {}
    if smoke_first:
        for device in ("cpu", "cuda"):
            out = runs_dir/f"warmup-{device}"
            warmups[device] = _run_child(
                fixture_root, fixture_pin, device, "test", out, logs_dir,
                f"warmup-{device}", expected_commit, require_official)["wall_s"]
        smoke["cpu"] = _run_child(
            fixture_root, fixture_pin, "cpu", "smoke",
            runs_dir/"smoke-cpu", logs_dir, "smoke-cpu",
            expected_commit, require_official)
        smoke["cuda"] = _run_child(
            fixture_root, fixture_pin, "cuda", "smoke",
            runs_dir/"smoke-cuda", logs_dir, "smoke-cuda",
            expected_commit, require_official)
        smoke["verification"] = _verify_pair_round(
            smoke["cpu"], smoke["cuda"], rules, "smoke", fixture_pin,
            fixture_root, diag_dir, logs_dir, "smoke",
            expected_commit, require_official)
        smoke["ok"] = bool(smoke["verification"]["ok"])
        smoke["timings"] = dict(cpu=smoke["cpu"]["wall_s"],
                                cuda=smoke["cuda"]["wall_s"])
        if not smoke["ok"]:
            failure = _write_failure_summary(
                root, plan_pin, fixture_pin, rules_pin, validation_pin,
                "smoke_verification_failed",
                "smoke strict behavior or locked numeric verification failed; formal rounds not started",
                dict(smoke_verification=smoke["verification"],
                     assets_wall_s=assets_wall,
                     diagnostics=dict(smoke=smoke["verification"])))
            raise ValueError("smoke verification failed; full run not started; "
                             f"failure_pin={failure['failure_pin']}")
    timed = []
    round_verifications = []
    pair_specs = [("cpu", "cuda"), ("cuda", "cpu"), ("cpu", "cuda")]
    for index, pair in enumerate(pair_specs, 1):
        pair_runs = {}
        for pos, device in enumerate(pair):
            out = runs_dir/f"pair{index}-{pos}-{device}"
            run = _run_child(
                fixture_root, fixture_pin, device, profile, out, logs_dir,
                f"pair{index}-{pos}-{device}", expected_commit, require_official)
            run["pair"] = index
            run["pos"] = pos
            timed.append(run)
            pair_runs[device] = run
        verification = _verify_pair_round(
            pair_runs["cpu"], pair_runs["cuda"], rules, profile, fixture_pin,
            fixture_root, diag_dir, logs_dir, f"pair{index}",
            expected_commit, require_official)
        round_verifications.append(verification)
    rounds = _pair_timed_runs(timed)
    require(len(rounds) == 3, "expected three CPU/GPU pairs")
    repeat_behavior = []
    for round_ in rounds[1:]:
        t0 = perf_counter()
        cpu_repeat = strict_behavior_compare(rounds[0]["cpu"], round_["cpu"])
        gpu_repeat = strict_behavior_compare(rounds[0]["gpu"], round_["gpu"])
        wall = perf_counter()-t0
        repeat_behavior.append(dict(
            pair=round_["pair"], cpu_repeat=cpu_repeat, gpu_repeat=gpu_repeat,
            ok=bool(cpu_repeat["ok"] and gpu_repeat["ok"]), wall_s=wall,
            note="extra verification timing outside performance timing"))
    correctness_runs = [r for round_ in rounds for r in (round_["cpu"], round_["gpu"])]
    aggregation_ok = all(
        all(a["ok"] for a in r["result"]["aggregation"].values())
        for r in correctness_runs)
    boundary = old_bench.boundary_checks()
    pairs = _timing_rows(rounds)
    cpu_vals = [p["cpu_wall_s"] for p in pairs]
    gpu_vals = [p["gpu_wall_s"] for p in pairs]
    speedups = [p["speedup"] for p in pairs]
    gpu_runs = [round_["gpu"] for round_ in rounds]
    cpu_runs = [round_["cpu"] for round_ in rounds]
    gpu_peak_res = max(r["result"]["peak_reserved_bytes"] or 0 for r in gpu_runs)
    device_total = gpu_runs[0]["result"]["device_total_bytes"] or 0
    vram_fraction = gpu_peak_res/device_total if device_total else None
    all_faster = all(g < c for c, g in zip(cpu_vals, gpu_vals, strict=True))
    resources = dict(
        cuda_peak_allocated_bytes=max(r["result"]["peak_allocated_bytes"] or 0
                                      for r in gpu_runs),
        cuda_peak_reserved_bytes=gpu_peak_res,
        device_total_bytes=device_total, vram_fraction=vram_fraction,
        host_peak_rss_kb_cpu=max(r["result"]["host_peak_rss_kb"] or 0 for r in cpu_runs),
        host_peak_rss_kb_gpu=max(r["result"]["host_peak_rss_kb"] or 0 for r in gpu_runs),
        environments={r["device"]: r["result"]["environment"] for r in correctness_runs},
        platforms={r["device"]: r["result"]["platform"] for r in correctness_runs},
        stage_times=dict(cpu=cpu_runs[0]["result"]["timings"],
                         gpu=gpu_runs[0]["result"]["timings"]),
        scope="timed scoring child only; diagnostic child memory is reported separately",
    )
    env_lock = plan["environment_lock"]
    lock_gpu = str(env_lock.get("gpu") or "").split(",")[0].strip()
    env_ok = bool(lock_gpu and env_lock.get("torch"))
    environment_errors = []
    for r in correctness_runs:
        actual = r["result"].get("environment")
        if not isinstance(actual, dict):
            env_ok = False
            environment_errors.append(f"{r['label']}: environment missing")
            continue
        if r["device"] == "cuda":
            actual_gpu = actual.get("gpu")
            if not isinstance(actual_gpu, str) or not actual_gpu.strip():
                env_ok = False
                environment_errors.append(f"{r['label']}: GPU information missing")
            elif actual_gpu.strip() != lock_gpu:
                env_ok = False
                environment_errors.append(
                    f"{r['label']}: GPU mismatch {actual_gpu!r} != {lock_gpu!r}")
        if str(actual.get("torch")) != str(env_lock.get("torch")):
            env_ok = False
            environment_errors.append(f"{r['label']}: torch mismatch")
    provenance_ok = bool(assets["provenance"])
    verification_checks = _formal_verification_checks(
        smoke.get("verification"), round_verifications, repeat_behavior,
        assets["provenance"], env_ok, aggregation_ok)
    correctness_ok = bool(verification_checks["all_verification_ok"]
                          and env_ok and aggregation_ok and provenance_ok
                          and not any(v.get("ok") is False for v in repeat_behavior))
    adequacy = old_bench.natural_adequacy(timed[0]["result"])
    adequacy["all_runs_passed"] = all(
        old_bench.natural_adequacy(r["result"])["all_passed"]
        for r in correctness_runs)
    adequacy["all_passed"] = bool(adequacy["all_passed"]
                                  and adequacy["all_runs_passed"])
    smoke_ok = bool(smoke.get("ok", False)) if smoke_first else False
    promotion = promotion_decision(
        profile, PROFILES[profile], correctness_ok, boundary["all_passed"],
        adequacy, pairs, resources, smoke_ok, warmups, verification_checks)
    checklist = dict(
        rules=old_bench.score.RULES, items=list(old_bench.score.CHECKLIST),
        per_seed={str(s): timed[0]["result"]["seeds"][str(s)]["comparison"]["checks"]
                  for s in PROFILES[profile]["seeds"]},
        h8_by_seed={str(s): timed[0]["result"]["seeds"][str(s)]["comparison"]["h8"]
                    for s in PROFILES[profile]["seeds"]},
        verdict=timed[0]["result"]["checklist"]["verdict"],
        same_as_cpu=all(timed[0]["result"]["checklist"] == r["result"]["checklist"]
                        for r in correctness_runs),
    )
    diagnostic_overhead = dict(
        smoke=smoke.get("verification", {}).get("overhead") if smoke else None,
        pairs=[v["overhead"] for v in round_verifications],
        repeat_behavior_wall_s=[v["wall_s"] for v in repeat_behavior],
        assets_verification_wall_s=assets_wall,
        total_extra_wall_s=(assets_wall
                            + (smoke.get("verification", {}).get("overhead", {}).get("total_extra_wall_s", 0.)
                               if smoke else 0.)
                            + sum(v["overhead"]["total_extra_wall_s"]
                                  for v in round_verifications)
                            + sum(v["wall_s"] for v in repeat_behavior)),
        environmental_wall_s=env_ok and 0.0,
        note="diagnostic subprocess, behavior checks, rule checks and boundary are outside performance timing",
    )
    summary = dict(
        version=VERSION, baseline=BASE, commit=_git_head(),
        fixture_pin=fixture_pin, rules_pin=rules_pin,
        validation_pin=validation_pin,
        validation_metrics_pin=assets["validation"]["metrics_pin"],
        plan_pin=plan_pin, profile=profile, assets=assets["provenance"],
        boundary=boundary, natural_adequacy=adequacy,
        smoke=dict(ran=bool(smoke_first), timings=smoke.get("timings", {}),
                   ok=smoke_ok,
                   verification=smoke.get("verification")),
        warmup_s=warmups,
        correctness=dict(
            ok=correctness_ok, environment_ok=env_ok,
            environment_errors=environment_errors,
            provenance_ok=provenance_ok,
            verification_checks=verification_checks,
            formal_verification=[dict(pair=v["label"], ok=v["ok"],
                                      behavior_ok=v["behavior"]["ok"],
                                      numeric_ok=v["numeric"]["ok"],
                                      behavior_wall_s=v["behavior"]["wall_s"],
                                      diagnostic_wall_s=v["overhead"]["diagnostic_child_wall_s"],
                                      numeric_rule_wall_s=v["numeric"]["wall_s"],
                                      diagnostic_pin=v["diagnostic_pin"])
                                 for v in round_verifications],
            repeat_behavior=[dict(pair=v["pair"], ok=v["ok"],
                                  wall_s=v["wall_s"]) for v in repeat_behavior],
            aggregation_ok=aggregation_ok,
            checked_raw_conditions=len(numeric.expected_condition_names()),
        ),
        diagnostic_overhead=diagnostic_overhead,
        checklist=checklist,
        timing=dict(pairs=pairs, first_cpu_s=cpu_vals[0],
                    first_gpu_s=gpu_vals[0], cpu_values_s=cpu_vals,
                    gpu_values_s=gpu_vals, median_cpu_s=_median(cpu_vals),
                    median_gpu_s=_median(gpu_vals),
                    median_speedup=_median(speedups),
                    all_pairs_gpu_faster=all_faster,
                    scope=TIMING_SCOPE),
        resources=resources, promotion=promotion,
        status="complete" if correctness_ok else "invalid_formal_round",
        valid=bool(correctness_ok),
        optimizer_updates=0, archive_reads=0,
    )
    summary_pin = _write_locked(root/"summary.json", summary)
    checklist_pin = _write_locked(root/"checklist.json", checklist)
    files = {}
    for path in sorted(root.rglob("*")):
        if path.is_file() and path.name not in ("manifest.json", "manifest.sha256"):
            files[str(path.relative_to(root))] = _digest(path)
    manifest = dict(plan_pin=plan_pin, fixture_pin=fixture_pin,
                    rules_pin=rules_pin, validation_pin=validation_pin,
                    validation_metrics_pin=assets["validation"]["metrics_pin"],
                    files=files, summary_pin=summary_pin,
                    checklist_pin=checklist_pin)
    manifest_pin = _write_locked(root/"manifest.json", manifest)
    _write_pin(root/"manifest.sha256", manifest_pin)
    return dict(summary_pin=summary_pin, checklist_pin=checklist_pin,
                manifest_pin=manifest_pin, summary=summary)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    sub = parser.add_subparsers(dest="stage", required=True)
    child = sub.add_parser("_child", allow_abbrev=False)
    child.add_argument("--fixture", type=Path, required=True)
    child.add_argument("--pin", required=True)
    child.add_argument("--device", choices=("cpu", "cuda"), required=True)
    child.add_argument("--profile", choices=tuple(PROFILES), required=True)
    child.add_argument("--out", type=Path, required=True)
    child.add_argument("--expected-commit", default=BASE)
    child.add_argument("--allow-reduced", action="store_true")
    diag = sub.add_parser("_diag", allow_abbrev=False)
    diag.add_argument("--fixture", type=Path, required=True)
    diag.add_argument("--pin", required=True)
    diag.add_argument("--profile", choices=tuple(PROFILES), required=True)
    diag.add_argument("--out", type=Path, required=True)
    diag.add_argument("--expected-commit", default=BASE)
    diag.add_argument("--allow-reduced", action="store_true")
    bench = sub.add_parser("run", allow_abbrev=False)
    bench.add_argument("--fixture", type=Path, required=True)
    bench.add_argument("--pin", required=True)
    bench.add_argument("--rules", type=Path, required=True)
    bench.add_argument("--rules-pin", required=True)
    bench.add_argument("--validation", type=Path, required=True)
    bench.add_argument("--validation-pin", required=True)
    bench.add_argument("--root", type=Path, required=True)
    bench.add_argument("--profile", choices=tuple(PROFILES), default="public")
    bench.add_argument("--execute-public", action="store_true")
    bench.add_argument("--skip-smoke-first", action="store_true")
    verify = sub.add_parser("verify-assets", allow_abbrev=False)
    verify.add_argument("--fixture", type=Path, required=True)
    verify.add_argument("--pin", required=True)
    verify.add_argument("--rules", type=Path, required=True)
    verify.add_argument("--rules-pin", required=True)
    verify.add_argument("--validation", type=Path, required=True)
    verify.add_argument("--validation-pin", required=True)
    args = parser.parse_args(argv)
    if args.stage == "_child":
        print(json.dumps(score_fixture(
            args.fixture, args.pin, args.device, args.profile, args.out,
            args.expected_commit, not args.allow_reduced),
            indent=2, allow_nan=False, default=_json_default))
    elif args.stage == "_diag":
        print(json.dumps(diagnose_fixture(
            args.fixture, args.pin, args.profile, args.out,
            args.expected_commit, not args.allow_reduced),
            indent=2, allow_nan=False, default=_json_default))
    elif args.stage == "verify-assets":
        result = verify_reused_assets(
            args.fixture, args.pin, args.rules, args.rules_pin,
            args.validation, args.validation_pin)
        print(json.dumps(result["provenance"], indent=2, allow_nan=False,
                         default=_json_default))
    else:
        result = benchmark(
            args.fixture, args.pin, args.rules, args.rules_pin,
            args.validation, args.validation_pin, args.root,
            args.profile, args.execute_public, not args.skip_smoke_first)
        print(json.dumps(result["summary"], indent=2, allow_nan=False,
                         default=_json_default))


if __name__ == "__main__":
    main()
