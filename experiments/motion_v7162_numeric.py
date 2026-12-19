# SPDX-FileCopyrightText: 2026 ljm-233
# SPDX-License-Identifier: AGPL-3.0-only
"""V7.1.6.2 public cross-device numeric stability and behavior equivalence.

Behavior equivalence is strict (zero differences, including valid coordinates);
numeric stability uses error rules fitted only on an independent public
calibration set and locked before a fresh public validation set is opened.
Performance promotion remains the unchanged V7.1.6.1 three-round protocol.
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
from torch.nn import functional as F

from experiments import motion_v2_train as engine
from experiments import motion_v7161_bench as base_bench
from experiments import motion_v716_score as score
from experiments import motion_v716_data as data
from experiments import motion_v61_score as readout
from experiments import motion_v714 as prev
from experiments import two_frame_motion as v1
from experiments.motion_v2_data import BATCH, SEEDS, require
from experiments.train_curriculum import initialization_sha

REPO = Path(__file__).resolve().parents[1]
VERSION = "genesis-motion-v7.1.6.2"
BASE = "524e63695761828ada93998fff1193df60fd9df9"
CALIBRATION_ANCHORS = ((28, 28),)
VALIDATION_ANCHORS = ((24, 44), (44, 24), (40, 40))
CALIBRATION_PATHS = 200
VALIDATION_PATHS = 600
DIAG_BATCH = 24
SAFETY_FACTOR = 4.0
FLOOR_ATOL = 1e-7
FLOOR_RTOL = 1e-5
ZERO_CROSSING_KEYS = ("peak1", "peak2", "decision_gap")
NUMERIC_IGNORE_KEYS = {
    "wall_s", "cost", "timings", "environment", "feature_rmse",
    "state_deviation", "propagation", "noise_stats",
}


def _digest(path: Path) -> str:
    return sha256(path.read_bytes()).hexdigest()


def _save(path: Path, obj: Any) -> None:
    with path.open("x", encoding="utf-8") as stream:
        json.dump(obj, stream, indent=2, allow_nan=False, default=_json_default)
        stream.write("\n")


def _json_default(value):
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, torch.Tensor):
        return value.tolist()
    raise TypeError(type(value).__name__)


def _git_head() -> str:
    return subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=REPO, text=True).strip()


def _source_hashes() -> dict:
    paths = {
        "motion_v7162_numeric": Path(__file__),
        "motion_v7161_bench": Path(base_bench.__file__),
        "motion_v716_score": Path(score.__file__),
        "motion_v716_data": Path(data.__file__),
        "motion_v61_score": Path(readout.__file__),
        "motion_v714": Path(prev.__file__),
        "two_frame_motion": Path(v1.__file__),
        "motion_v2_train": Path(engine.__file__),
    }
    return {name: _digest(path) for name, path in paths.items()}


def protocol() -> dict:
    return dict(
        version=VERSION, base=BASE, commit=_git_head(), sources=_source_hashes(),
        public_sets=dict(
            calibration=dict(anchors=[list(a) for a in CALIBRATION_ANCHORS],
                             paths=CALIBRATION_PATHS, pairs=CALIBRATION_PATHS//2),
            validation=dict(anchors=[list(a) for a in VALIDATION_ANCHORS],
                            paths=VALIDATION_PATHS, pairs=VALIDATION_PATHS//2),
            source="motion_v716_data public family renderer on new public anchors",
        ),
        conditions=["main/clear", "main/noisy"] + [
            f"exploratory/positive_{s:.2f}" for s in score.RULES["exploratory_levels"]
        ] + [
            f"exploratory/{k}_{score.RULES['noise_scale']:.2f}"
            for k in ("zero_mean", "six_frame_independent", "fixed_background")
        ] + ["exploratory/diagonal_clear", "exploratory/diagonal_positive_0.06"],
        numeric_rules=dict(safety_factor=SAFETY_FACTOR, floor_atol=FLOOR_ATOL,
                           floor_rtol=FLOOR_RTOL,
                           zero_crossing_keys=list(ZERO_CROSSING_KEYS),
                           formula="max_abs <= atol and max_rel <= rtol; zero crossings <= locked count"),
        behavior=dict(strict=True, coordinates_exact=True,
                      rule="valid flags, rejection reasons, hits, pairs, missing patterns, valid coordinates, denominators, checks and verdict must be identical"),
        performance=dict(status="separate_unchanged_v7161_three_round_public_protocol",
                         min_speedup=1.5, max_vram_fraction=.70, rounds=3),
        precision=dict(dtype="float32", cpu_threads=1, cuda_deterministic=True,
                       tf32=False, amp=False),
        diagnostic_batch=DIAG_BATCH,
        no_formal_archive=True, no_reevaluate_old=True,
    )


def pairs_for_anchors(anchors, label: str) -> list:
    out = []
    for ax, ay in anchors:
        paths = list(data.family(ax, ay))
        require(len(paths) == 200, f"{label} family size")
        by = {(p[4], (p[4][0]-p[3][0], p[4][1]-p[3][1])): p for p in paths}
        for p4 in sorted({p[4] for p in paths}):
            for left, right in data.PAIR_VELS:
                out.extend((by[(p4, left)], by[(p4, right)]))
    require(len(out) == 200*len(anchors), f"{label} pair inventory")
    require(len({tuple(p) for p in out}) == len(out), f"{label} duplicate path")
    return out


def calibration_paths() -> list:
    return pairs_for_anchors(CALIBRATION_ANCHORS, "calibration")


def validation_paths() -> list:
    return pairs_for_anchors(VALIDATION_ANCHORS, "validation")


def audit_public_sets() -> dict:
    cal, val = calibration_paths(), validation_paths()
    require(len(cal) == CALIBRATION_PATHS and len(val) == VALIDATION_PATHS,
            "public set size")
    def points(paths):
        return {q for p in paths for q in p}
    cp, vp = points(cal), points(val)
    require(cp.isdisjoint(vp), "calibration/validation point overlap")
    cf = {data.frame_hash(q) for q in cp}
    vf = {data.frame_hash(q) for q in vp}
    require(cf.isdisjoint(vf), "calibration/validation frame overlap")
    require(all(2 <= x <= 126 and 2 <= y <= 126 for x, y in cp | vp),
            "public set bounds")
    return dict(calibration=dict(anchors=[list(a) for a in CALIBRATION_ANCHORS],
                                 paths=len(cal), unique_points=len(cp),
                                 pairs=len(cal)//2),
                validation=dict(anchors=[list(a) for a in VALIDATION_ANCHORS],
                                paths=len(val), unique_points=len(vp),
                                pairs=len(val)//2),
                point_overlap=len(cp & vp), frame_overlap=len(cf & vf),
                public_source=protocol()["public_sets"]["source"])


@torch.inference_mode()
def decode_diag(z: torch.Tensor, probe, energy: torch.Tensor):
    """Exact copy of readout.decode plus peak1/peak2/decision gap."""
    bg, bank = probe
    score_map = (2*F.conv2d(z[:, 4:]-bg, bank, padding=2)-energy).flatten(1)
    peak, index = score_map.max(1)
    second = score_map.clone()
    second[torch.arange(len(score_map), device=score_map.device), index] = -float("inf")
    peak2 = second.max(1).values
    phase, cell = index // 1024, index % 1024
    xy = torch.stack((2*(cell % 32)+(phase % 4)/2,
                      64-2*(cell // 32)-(phase // 4)/2), 1)
    finite = torch.isfinite(score_map).all(1)
    masks = dict(learned_nonfinite=~torch.isfinite(z[:, 4:].flatten(1)).all(1),
                 score_nonfinite=~finite, nonpositive=peak <= 0,
                 tie=(score_map == peak[:, None]).sum(1) != 1,
                 outside=~((xy >= 1) & (xy <= 63)).all(1))
    valid = torch.ones_like(finite)
    result = {}
    for key, condition in masks.items():
        result["reject_"+key] = valid & condition
        valid = valid & ~condition
    result["latent_bad"] = ~torch.isfinite(z.flatten(1)).all(1)
    result["peak"] = peak.masked_fill(~finite, float("nan"))
    return (xy.masked_fill(~valid[:, None], float("nan")).double(), result,
            peak.double(), peak2.double(), (peak-peak2).double())


def _capture_layers(model, fn):
    captured = {"learned_image": [], "transition": []}
    handles = [
        model.learned_image.register_forward_hook(
            lambda mod, args, out: captured["learned_image"].append(out.detach())),
        model.transition.register_forward_hook(
            lambda mod, args, out: captured["transition"].append(out.detach())),
    ]
    try:
        result = fn()
    finally:
        for handle in handles:
            handle.remove()
    return result, captured


@torch.inference_mode()
def rollout_horizon_diag(model, sequence: torch.Tensor, horizon: int = 8):
    """Same arithmetic as motion_v714.rollout_horizon, exposing layer outputs."""
    z = model.encode_frame(sequence[:, -1])
    hidden = z.new_zeros(len(z), model.hidden_channels, model.FEATURE_SIDE,
                         model.FEATURE_SIDE)
    encodes = [z]
    initial_hidden = []
    for frame in sequence[:, :-1].unbind(1):
        encoded = model.encode_frame(frame)
        encodes.append(encoded)
        hidden = model._update(encoded, hidden, None)
        initial_hidden.append(hidden)
    forecasts, states, deltas = [], [], []
    for _ in range(horizon):
        updated = model._update(z, hidden, None)
        delta = model.predict_delta(updated)
        forecast = z + delta
        forecasts.append(forecast)
        states.append(updated)
        deltas.append(delta)
        z, hidden = forecast, updated
    return dict(forecasts=forecasts, states=states, encodes=encodes,
                initial_hidden=initial_hidden, deltas=deltas)


def _tensor_diffs(cpu: torch.Tensor, other: torch.Tensor) -> tuple[float, float, float, int, int]:
    a, b = cpu.double(), other.double()
    fin = torch.isfinite(a) & torch.isfinite(b)
    nonfinite = int((torch.isfinite(a) != torch.isfinite(b)).sum())
    if not bool(fin.any()):
        return 0., 0., 0., 0, nonfinite
    diff = (a[fin]-b[fin]).abs()
    maxima = float(diff.max())
    rel = diff/(a[fin].abs()+1e-3)
    max_rel = float(rel.max())
    rms = float(diff.square().mean().sqrt())
    return maxima, max_rel, rms, int(diff.numel()), nonfinite


class DiagAccumulator:
    def __init__(self):
        self.metrics = {}
        self.zero_crossings = {k: 0 for k in ZERO_CROSSING_KEYS}
        self.minima = {}

    def _row(self, key):
        return self.metrics.setdefault(
            key, dict(max_abs=0., max_rel=0., sum_sq=0., count=0,
                      nonfinite=0, max_rms=0.))

    def compare(self, key: str, cpu: torch.Tensor, other: torch.Tensor):
        require(cpu.shape == other.shape, "diagnostic shape mismatch "+key)
        maxima, max_rel, rms, count, nonfinite = _tensor_diffs(cpu, other)
        row = self._row(key)
        row["max_abs"] = max(row["max_abs"], maxima)
        row["max_rel"] = max(row["max_rel"], max_rel)
        row["max_rms"] = max(row["max_rms"], rms)
        row["count"] += count
        row["nonfinite"] += nonfinite

    def peaks(self, group: str, horizon: int, cpu: torch.Tensor,
              other: torch.Tensor):
        key = f"{group}/h{horizon}"
        self.compare(key, cpu, other)
        row = self._row(key)
        finite = torch.isfinite(cpu) & torch.isfinite(other)
        if bool(finite.any()):
            c = cpu[finite].double()
            o = other[finite].double()
            self.minima[f"{key}/min_abs"] = min(
                self.minima.get(f"{key}/min_abs", float("inf")),
                float(c.abs().min()), float(o.abs().min()))
            signed_c = (c > 0).to(torch.int8) - (c < 0).to(torch.int8)
            signed_o = (o > 0).to(torch.int8) - (o < 0).to(torch.int8)
            self.zero_crossings[group] += int((signed_c != signed_o).sum())

    def to_dict(self) -> dict:
        metrics = {}
        for key, row in sorted(self.metrics.items()):
            metrics[key] = dict(row)
        return dict(metrics=metrics, zero_crossings=dict(self.zero_crossings),
                    minima=dict(self.minima))


def diagnostic_conditions(base_case: dict):
    out = []
    obs, _ = score.observed_history(base_case, "clear")
    out.append(("main/clear", base_case, obs))
    obs, _ = score.observed_history(base_case, "positive", score.RULES["noise_scale"],
                                    base_case["noise_seed"])
    out.append(("main/noisy", base_case, obs))
    for scale in score.RULES["exploratory_levels"]:
        name = f"exploratory/positive_{scale:.2f}"
        obs, _ = score.observed_history(
            base_case, "positive" if scale else "clear", scale,
            base_case["noise_seed"]+int(round(scale*1000)))
        out.append((name, base_case, obs))
    for kind in ("zero_mean", "six_frame_independent", "fixed_background"):
        name = f"exploratory/{kind}_{score.RULES['noise_scale']:.2f}"
        obs, _ = score.observed_history(
            base_case, kind, score.RULES["noise_scale"], base_case["noise_seed"]+17)
        out.append((name, base_case, obs))
    diagonal = score.make_base(data.diagonal_paths(), base_case["noise_seed"]+29)
    for kind, scale in (("clear", 0.), ("positive", score.RULES["noise_scale"])):
        name = "exploratory/diagonal_"+("clear" if kind == "clear" else f"positive_{scale:.2f}")
        obs, _ = score.observed_history(diagonal, kind, scale, diagonal["noise_seed"])
        out.append((name, diagonal, obs))
    return out


def _exact_tensor_equal(a: torch.Tensor, b: torch.Tensor) -> bool:
    if a.shape != b.shape or a.dtype != b.dtype:
        return False
    if a.dtype.is_floating_point:
        return bool(((a == b) | (torch.isnan(a) & torch.isnan(b))).all())
    return bool(torch.equal(a, b))


def _model_copy_from_fixture(fixture: dict, name: str, device: str) -> torch.nn.Module:
    config = fixture["manifest"]["train"]["model"]
    model = v1.SpatialWorldModel(latent_channels=config["latent_channels"],
                                 hidden_channels=config["hidden_channels"])
    model.load_state_dict(fixture["weights"][name].state_dict(), strict=True)
    require(initialization_sha(model) == fixture["manifest"]["states"][name],
            "fixture state digest mismatch")
    model = model.to(device).eval().requires_grad_(False)
    return model


def _rollout_to_cpu(result: dict, layers: dict) -> tuple[dict, dict]:
    out = {k: [t.detach().cpu() for t in v] for k, v in result.items()}
    cap = {k: [t.detach().cpu() for t in v] for k, v in layers.items()}
    return out, cap


@torch.inference_mode()
def compare_condition_pair(cpu_model, other_model, probe, base_case, observed,
                           energy: torch.Tensor, horizon: int = 8,
                           batch: int = DIAG_BATCH) -> dict:
    """Compare one condition on CPU vs another model (CUDA in production)."""
    accum = DiagAccumulator()
    behavior = dict(valid_diff=0, flag_diff=0, hit_diff=0, pair_diff=0,
                    coordinate_diff=0, missing_pattern_diff=0, finite_diff=0)
    other_device = next(other_model.parameters()).device
    for start in range(0, len(observed), batch):
        chunk = observed[start:start+batch]
        cpu_res, cpu_layers = _capture_layers(
            cpu_model, lambda: rollout_horizon_diag(cpu_model, chunk, horizon))
        other_chunk = chunk.to(other_device)
        other_res, other_layers = _capture_layers(
            other_model, lambda: rollout_horizon_diag(other_model, other_chunk, horizon))
        if other_device.type == "cuda":
            torch.cuda.synchronize()
        other_cpu, other_cap = _rollout_to_cpu(other_res, other_layers)
        accum.compare("layer:encode", cpu_res["encodes"][0], other_cpu["encodes"][0])
        for a, b in zip(cpu_res["encodes"][1:], other_cpu["encodes"][1:], strict=True):
            accum.compare("layer:encode", a, b)
        for a, b in zip(cpu_layers["learned_image"], other_cap["learned_image"], strict=True):
            accum.compare("layer:learned_image", a, b)
        for a, b in zip(cpu_res["initial_hidden"], other_cpu["initial_hidden"], strict=True):
            accum.compare("layer:initial_hidden", a, b)
        for a, b in zip(cpu_layers["transition"][:5], other_cap["transition"][:5], strict=True):
            accum.compare("layer:transition_initial", a, b)
        for h in range(horizon):
            accum.compare(f"layer:forecast/h{h+1}", cpu_res["forecasts"][h],
                          other_cpu["forecasts"][h])
            accum.compare(f"layer:hidden/h{h+1}", cpu_res["states"][h],
                          other_cpu["states"][h])
            accum.compare(f"layer:predict_delta/h{h+1}", cpu_res["deltas"][h],
                          other_cpu["deltas"][h])
            accum.compare(f"layer:transition/h{h+1}",
                          cpu_layers["transition"][5+h],
                          other_cap["transition"][5+h])
            xy_c, fl_c, p1_c, p2_c, gap_c = decode_diag(
                cpu_res["forecasts"][h], probe, energy)
            xy_o, fl_o, p1_o, p2_o, gap_o = decode_diag(
                other_cpu["forecasts"][h], probe, energy)
            accum.peaks("peak1", h+1, p1_c, p1_o)
            accum.peaks("peak2", h+1, p2_c, p2_o)
            accum.peaks("decision_gap", h+1, gap_c, gap_o)
            valid_c = torch.isfinite(xy_c).all(-1)
            valid_o = torch.isfinite(xy_o).all(-1)
            behavior["valid_diff"] += int((valid_c != valid_o).sum())
            behavior["finite_diff"] += int(
                (torch.isfinite(xy_c) != torch.isfinite(xy_o)).sum())
            for key in sorted(set(fl_c) & set(fl_o)):
                if fl_c[key].dtype == torch.bool and fl_o[key].dtype == torch.bool:
                    behavior["flag_diff"] += int((fl_c[key] != fl_o[key]).sum())
            both_valid = valid_c & valid_o
            if bool(both_valid.any()):
                a = xy_c[both_valid]
                b = xy_o[both_valid]
                behavior["coordinate_diff"] += int((
                    ~((a == b) | (torch.isnan(a) & torch.isnan(b)))).any(-1).sum())
            targets = base_case["targets"][h][start:start+batch]
            hit_c = (xy_c.double()-targets).norm(dim=-1) <= score.RULES["radius_m"]
            hit_o = (xy_o.double()-targets).norm(dim=-1) <= score.RULES["radius_m"]
            behavior["hit_diff"] += int((hit_c != hit_o).sum())
            pairs_c = hit_c[::2] & hit_c[1::2]
            pairs_o = hit_o[::2] & hit_o[1::2]
            behavior["pair_diff"] += int((pairs_c != pairs_o).sum())
    return dict(stats=accum.to_dict(), behavior=behavior, n=len(observed))


def _merge_stats(target: DiagAccumulator, stats: dict) -> None:
    for key, row in stats["metrics"].items():
        t = target._row(key)
        t["max_abs"] = max(t["max_abs"], row["max_abs"])
        t["max_rel"] = max(t["max_rel"], row["max_rel"])
        t["max_rms"] = max(t["max_rms"], row["max_rms"])
        t["count"] += row["count"]
        t["nonfinite"] += row["nonfinite"]
    for key, value in stats["zero_crossings"].items():
        target.zero_crossings[key] += value
    for key, value in stats["minima"].items():
        target.minima[key] = min(target.minima.get(key, float("inf")), value)


@torch.inference_mode()
def run_diagnostics(fixture: dict, paths: list, seeds=SEEDS, arms=("A", "B"),
                    condition_filter=None, device: str = "cuda") -> dict:
    """Pair CPU/CUDA rollouts on every public condition and collect diagnostics."""
    require(device == "cuda", "diagnostics require CUDA; no CPU fallback")
    require(torch.cuda.is_available(), "CUDA unavailable; no CPU fallback")
    engine.configure("cuda")
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    base_case = score.make_base(paths, score.RULES["main_noise_seed"])
    conditions = diagnostic_conditions(base_case)
    if condition_filter is not None:
        conditions = [c for c in conditions if c[0] in set(condition_filter)]
    require(conditions, "no diagnostic conditions")
    aggregate = DiagAccumulator()
    behavior = dict(valid_diff=0, flag_diff=0, hit_diff=0, pair_diff=0,
                    coordinate_diff=0, missing_pattern_diff=0, finite_diff=0)
    started = perf_counter()
    for seed in seeds:
        for arm in arms:
            name = f"{seed}-{arm}.pt"
            cpu_model = _model_copy_from_fixture(fixture, name, "cpu")
            other_model = _model_copy_from_fixture(fixture, name, "cuda")
            probe = fixture["probes"][name]
            energy = readout.template_energy(probe)
            for cond_name, cond_base, observed in conditions:
                result = compare_condition_pair(
                    cpu_model, other_model, probe, cond_base, observed, energy)
                _merge_stats(aggregate, result["stats"])
                for key in behavior:
                    behavior[key] += result["behavior"][key]
            del other_model
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
    return dict(stats=aggregate.to_dict(), behavior=behavior,
                paths=len(paths), conditions=[c[0] for c in conditions],
                seeds=list(seeds), arms=list(arms),
                wall_s=perf_counter()-started)


def _paths_hash(paths: list) -> str:
    return data.ordered_hash(paths)


def derive_numeric_rules(cal_result: dict, fixture_pin: str, paths_hash: str) -> dict:
    proto = protocol()
    rules = dict(
        version=VERSION, base=BASE, commit=proto["commit"],
        sources=proto["sources"], fixture_pin=fixture_pin,
        calibration=dict(paths_hash=paths_hash,
                         paths=cal_result["paths"],
                         conditions=cal_result["conditions"],
                         seeds=cal_result["seeds"], arms=cal_result["arms"]),
        safety_factor=SAFETY_FACTOR, floor_atol=FLOOR_ATOL, floor_rtol=FLOOR_RTOL,
        keys={}, zero_crossings={}, calibration_minima=cal_result["stats"]["minima"],
        calibration_behavior_diffs=cal_result["behavior"],
        formula="max_abs <= safety*calibration_max_abs and max_rel <= safety*calibration_max_rel (with floors); zero crossings <= calibration count",
    )
    for key, row in cal_result["stats"]["metrics"].items():
        rules["keys"][key] = dict(
            atol=max(FLOOR_ATOL, SAFETY_FACTOR*row["max_abs"]),
            rtol=max(FLOOR_RTOL, SAFETY_FACTOR*row["max_rel"]),
            calibration_max_abs=row["max_abs"],
            calibration_max_rel=row["max_rel"],
            count=row["count"])
    rules["zero_crossings"] = {
        key: int(cal_result["stats"]["zero_crossings"].get(key, 0))
        for key in ZERO_CROSSING_KEYS}
    return rules


def apply_numeric_rules(stats: dict, rules: dict) -> dict:
    violations = []
    per_key = {}
    max_ratio = 0.
    for key, rule in sorted(rules["keys"].items()):
        row = stats["metrics"].get(key)
        if row is None:
            violations.append(dict(key=key, reason="missing_metric"))
            continue
        ratio = max(row["max_abs"]/rule["atol"] if rule["atol"] else float("inf"),
                    row["max_rel"]/rule["rtol"] if rule["rtol"] else float("inf"))
        max_ratio = max(max_ratio, ratio)
        ok = row["max_abs"] <= rule["atol"] and row["max_rel"] <= rule["rtol"]
        per_key[key] = dict(ok=ok, max_abs=row["max_abs"], max_rel=row["max_rel"],
                            max_rms=row["max_rms"], atol=rule["atol"],
                            rtol=rule["rtol"], ratio=ratio,
                            nonfinite=row["nonfinite"])
        if not ok:
            violations.append(dict(key=key, reason="tolerance",
                                   max_abs=row["max_abs"], atol=rule["atol"],
                                   max_rel=row["max_rel"], rtol=rule["rtol"]))
    for key in rules["keys"]:
        if key not in stats["metrics"]:
            if not any(v.get("key") == key for v in violations):
                violations.append(dict(key=key, reason="missing_metric"))
    for key in ZERO_CROSSING_KEYS:
        allowed = rules["zero_crossings"].get(key, 0)
        actual = int(stats["zero_crossings"].get(key, 0))
        if actual > allowed:
            violations.append(dict(key="zero_crossings/"+key, reason="zero_crossing",
                                   actual=actual, allowed=allowed))
    return dict(ok=not violations, violations=violations, per_key=per_key,
                max_ratio=max_ratio,
                zero_crossings=dict(stats["zero_crossings"]),
                minima=dict(stats["minima"]),
                h1_h8_error_propagation=error_propagation_summary(stats))


def error_propagation_summary(stats: dict) -> dict:
    """Summarize H1–H8 growth for every horizon-indexed diagnostic key."""
    out = {}
    for key, row in stats["metrics"].items():
        if "/h" not in key:
            continue
        prefix, _ = key.rsplit("/h", 1)
        out.setdefault(prefix, {})[key] = dict(max_abs=row["max_abs"],
                                               max_rel=row["max_rel"],
                                               max_rms=row["max_rms"])
    summary = {}
    for prefix, rows in sorted(out.items()):
        scales = [rows.get(f"{prefix}/h{h}", {}).get("max_abs", 0.) for h in range(1, 9)]
        summary[prefix] = dict(
            max_abs_h1_h8=scales,
            max_rms_h1_h8=[rows.get(f"{prefix}/h{h}", {}).get("max_rms", 0.)
                           for h in range(1, 9)],
            growth_h8_over_h1=(scales[-1]/scales[0] if scales[0] > 0 else None))
    return summary


BEHAVIOR_COUNT_KEYS = ("valid_diff", "flag_diff", "hit_diff", "pair_diff",
                       "coordinate_diff", "missing_pattern_diff", "finite_diff")


def _zero_counts() -> dict:
    return {key: 0 for key in BEHAVIOR_COUNT_KEYS}


def _compare_raw_tensor_condition(cpu: dict, other: dict, path: str,
                                  with_flags: bool) -> tuple[dict, str | None]:
    counts = _zero_counts()
    first = None
    require(cpu["n"] == other["n"], "behavior n mismatch "+path)
    if not _exact_tensor_equal(cpu["targets"], other["targets"]):
        counts["valid_diff"] += 1
        first = first or path+"/targets"
    valid_diff = int((cpu["valid"] != other["valid"]).sum())
    counts["valid_diff"] += valid_diff
    if valid_diff:
        first = first or path+"/valid"
    hit_diff = int((cpu["hits"] != other["hits"]).sum())
    counts["hit_diff"] += hit_diff
    if hit_diff:
        first = first or path+"/hits"
    pair_diff = int((cpu["pairs"] != other["pairs"]).sum())
    counts["pair_diff"] += pair_diff
    if pair_diff:
        first = first or path+"/pairs"
    if cpu["xys"].shape != other["xys"].shape or cpu["xys"].dtype != other["xys"].dtype:
        counts["coordinate_diff"] += 1
        first = first or path+"/xys/shape"
    else:
        same = (cpu["xys"] == other["xys"]) | (
            torch.isnan(cpu["xys"]) & torch.isnan(other["xys"]))
        # Count rows whose coordinates are not bit-exact (including NaN pattern).
        row_bad = (~same).any(-1) if same.ndim == 3 else ~same
        coord_count = int(row_bad.sum())
        counts["coordinate_diff"] += coord_count
        if coord_count:
            first = first or path+"/xys"
        finite_diff = int((torch.isfinite(cpu["xys"]) !=
                           torch.isfinite(other["xys"])).sum())
        counts["finite_diff"] += finite_diff
    if with_flags:
        require(set(cpu["flags"]) == set(other["flags"]), "flag inventory "+path)
        for key in sorted(cpu["flags"]):
            diff = int((cpu["flags"][key] != other["flags"][key]).sum())
            counts["flag_diff"] += diff
            both_invalid = ~cpu["valid"] & ~other["valid"]
            counts["missing_pattern_diff"] += int(
                ((cpu["flags"][key] != other["flags"][key]) & both_invalid).sum())
            if diff:
                first = first or path+"/flags/"+key
    return counts, first


def _behavior_summary_diff(cpu: Any, other: Any, path: str = "",
                           key: str = "") -> list[str]:
    if key in NUMERIC_IGNORE_KEYS:
        return []
    if isinstance(cpu, dict) and isinstance(other, dict):
        if set(cpu) != set(other):
            return [path+"/keys"]
        out = []
        for k in sorted(cpu):
            out.extend(_behavior_summary_diff(cpu[k], other[k],
                                               path+"/"+str(k), str(k)))
        return out
    if isinstance(cpu, list) and isinstance(other, list):
        if len(cpu) != len(other):
            return [path+"/length"]
        out = []
        for i, (a, b) in enumerate(zip(cpu, other, strict=True)):
            out.extend(_behavior_summary_diff(a, b, f"{path}/{i}", key))
        return out
    if isinstance(cpu, float) and isinstance(other, float):
        if math.isnan(cpu) and math.isnan(other):
            return []
        return [] if cpu == other else [path]
    return [] if cpu == other else [path]


def compare_behavior_runs(cpu: dict, other: dict) -> dict:
    counts = _zero_counts()
    first = None
    raw_keys = sorted(set(cpu["raws"]) | set(other["raws"]))
    for key in raw_keys:
        if key not in cpu["raws"] or key not in other["raws"]:
            counts["valid_diff"] += 1
            first = first or key
            continue
        c_main, o_main = cpu["raws"][key]["main"], other["raws"][key]["main"]
        for cond in ("clear", "noisy"):
            c, f = _compare_raw_tensor_condition(
                c_main[cond], o_main[cond], f"{key}/main/{cond}", True)
            for k in counts:
                counts[k] += c[k]
            first = first or f
        for cond in ("clear", "noisy"):
            for bname in ("analytic", "real", "pixel", "static"):
                c, f = _compare_raw_tensor_condition(
                    c_main["baselines"][cond][bname],
                    o_main["baselines"][cond][bname],
                    f"{key}/baselines/{cond}/{bname}", False)
                for k in counts:
                    counts[k] += c[k]
                first = first or f
        c_exp, o_exp = cpu["raws"][key]["exploratory"], other["raws"][key]["exploratory"]
        require(set(c_exp) == set(o_exp), "exploratory raw inventory")
        for cond in sorted(c_exp):
            c, f = _compare_raw_tensor_condition(
                c_exp[cond], o_exp[cond], f"{key}/exploratory/{cond}", True)
            for k in counts:
                counts[k] += c[k]
            first = first or f
    summary_diffs = []
    if set(cpu["results"]) != set(other["results"]):
        summary_diffs.append("results/keys")
    for key in sorted(set(cpu["results"]) & set(other["results"])):
        d = _behavior_summary_diff(cpu["results"][key], other["results"][key],
                                   key)
        if d:
            summary_diffs.extend(d[:20])
    comp_diffs = []
    if set(cpu["comparisons"]) != set(other["comparisons"]):
        comp_diffs.append("comparison/keys")
    for key in sorted(set(cpu["comparisons"]) & set(other["comparisons"])):
        d = _behavior_summary_diff(cpu["comparisons"][key],
                                   other["comparisons"][key],
                                   "comparison/"+key)
        if d:
            comp_diffs.extend(d[:20])
    verdict_diff = []
    if cpu.get("verdict") != other.get("verdict"):
        verdict_diff.append("verdict")
    return dict(ok=not any(counts.values()) and not summary_diffs
                and not comp_diffs and not verdict_diff,
                counts=counts, first_diff=first,
                summary_diffs=summary_diffs, comparison_diffs=comp_diffs,
                verdict_diff=verdict_diff)


@torch.inference_mode()
def evaluate_behavior_paths(fixture: dict, paths: list, seeds=SEEDS,
                            arms=("A", "B")) -> dict:
    """Run unchanged V7.1.6.1 recorded scoring on CPU and CUDA for exact behavior."""
    require(torch.cuda.is_available(), "CUDA unavailable; no CPU fallback")
    engine.configure("cuda")
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    base_case = score.make_base(paths, score.RULES["main_noise_seed"])
    results, raws = {"cpu": {}, "cuda": {}}, {"cpu": {}, "cuda": {}}
    for seed in seeds:
        for arm in arms:
            name = f"{seed}-{arm}.pt"
            run_key = f"{seed}-{arm}"
            probe = fixture["probes"][name]
            for device in ("cpu", "cuda"):
                model = _model_copy_from_fixture(fixture, name, "cpu")
                proxy = (base_bench.CpuTimingProxy(model) if device == "cpu"
                         else base_bench.CudaRolloutProxy(model))
                main, main_raw, _ = base_bench.evaluate_main_recorded(
                    proxy, probe, base_case)
                exp, exp_raw, _ = base_bench.evaluate_exploratory_recorded(
                    proxy, probe, base_case)
                results[device][run_key] = dict(main=main, exploratory=exp)
                raws[device][run_key] = dict(main=main_raw, exploratory=exp_raw)
                del proxy
    comparisons = {device: {} for device in ("cpu", "cuda")}
    for device in ("cpu", "cuda"):
        rows = []
        for seed in seeds:
            arms_result = {arm: results[device][f"{seed}-{arm}"] for arm in arms}
            comp = score.compare_seed(seed, arms_result)
            comparisons[device][str(seed)] = comp
            rows.append(comp)
        if tuple(seeds) == tuple(SEEDS):
            comparisons[device]["verdict"] = score.verdict(rows)
        else:
            comparisons[device]["verdict"] = None
    cpu_bundle = dict(results=results["cpu"], raws=raws["cpu"],
                      comparisons=comparisons["cpu"],
                      verdict=comparisons["cpu"]["verdict"])
    gpu_bundle = dict(results=results["cuda"], raws=raws["cuda"],
                      comparisons=comparisons["cuda"],
                      verdict=comparisons["cuda"]["verdict"])
    comparison = compare_behavior_runs(cpu_bundle, gpu_bundle)
    return dict(ok=comparison["ok"], comparison=comparison)


def _require_new_root(root: Path) -> None:
    require(isinstance(root, Path) and not root.exists() and not root.is_symlink()
            and root.parent.is_dir() and not root.resolve().is_relative_to(REPO),
            "use a new output directory outside the repository")


def _require_official_fixture(fixture: dict) -> None:
    current = base_bench.protocol()
    require(fixture["manifest"]["train"]["updates"] ==
            current["fixture"]["fixture_updates"],
            "official fixture budget required")
    require(fixture["manifest"]["train"]["model"] ==
            current["fixture"]["model"], "official fixture model required")


def _write_locked(path: Path, obj: Any) -> str:
    _save(path, obj)
    path.chmod(0o400)
    return _digest(path)


def _write_pin(path: Path, pin: str) -> None:
    with path.open("x", encoding="utf-8") as stream:
        stream.write(pin+"\n")
    path.chmod(0o400)


def calibrate_numeric(fixture_root: Path, fixture_pin: str, root: Path,
                      limit_paths: int | None = None, seeds=SEEDS,
                      arms=("A", "B"), require_official: bool = True) -> dict:
    """Fit and lock numeric rules using only the independent public calibration set."""
    _require_new_root(root)
    fixture = base_bench.load_fixture(fixture_root, fixture_pin)
    if require_official:
        _require_official_fixture(fixture)
    paths = calibration_paths()
    if limit_paths is not None:
        require(limit_paths % 2 == 0 and 0 < limit_paths <= len(paths),
                "bad calibration limit")
        paths = paths[:limit_paths]
    cal_hash = _paths_hash(paths)
    diagnostics = run_diagnostics(fixture, paths, seeds=seeds, arms=arms)
    rules = derive_numeric_rules(diagnostics, fixture_pin, cal_hash)
    root.mkdir(mode=0o700)
    rules_path = root/"numeric_rules.json"
    rules_pin = _write_locked(rules_path, rules)
    _write_pin(root/"numeric_rules.sha256", rules_pin)
    return dict(
        version=VERSION, commit=protocol()["commit"], fixture_pin=fixture_pin,
        calibration_paths=len(paths), calibration_sha256=cal_hash,
        rules_pin=rules_pin, rule_keys=len(rules["keys"]),
        zero_crossings=rules["zero_crossings"],
        calibration_behavior=diagnostics["behavior"],
        calibration_minima=rules["calibration_minima"],
        wall_s=diagnostics["wall_s"], archive_reads=0, optimizer_updates=0,
        validation_paths_read=False,
    )


def validate_numeric(fixture_root: Path, fixture_pin: str, rules_path: Path,
                     rules_pin: str, root: Path, limit_paths: int | None = None,
                     seeds=SEEDS, arms=("A", "B"), require_official: bool = True,
                     do_behavior: bool = True) -> dict:
    """Apply locked numeric rules to a fresh public validation set; never tune rules."""
    _require_new_root(root)
    require(isinstance(rules_path, Path) and rules_path.is_file()
            and not rules_path.is_symlink(), "rules file missing")
    require(_digest(rules_path) == rules_pin, "rules SHA mismatch")
    rules = json.loads(rules_path.read_text())
    proto = protocol()
    require(rules.get("version") == VERSION and rules.get("base") == BASE
            and rules.get("commit") == proto["commit"]
            and rules.get("sources") == proto["sources"], "rules lock mismatch")
    require(rules.get("fixture_pin") == fixture_pin, "rules fixture mismatch")
    fixture = base_bench.load_fixture(fixture_root, fixture_pin)
    if require_official:
        _require_official_fixture(fixture)
    paths = validation_paths()
    if limit_paths is not None:
        require(limit_paths % 2 == 0 and 0 < limit_paths <= len(paths),
                "bad validation limit")
        paths = paths[:limit_paths]
    val_hash = _paths_hash(paths)
    diagnostics = run_diagnostics(fixture, paths, seeds=seeds, arms=arms)
    numeric = apply_numeric_rules(diagnostics["stats"], rules)
    numeric["passed"] = bool(numeric["ok"])
    numeric["validation_paths"] = len(paths)
    numeric["validation_sha256"] = val_hash
    numeric["behavior_in_diagnostics"] = diagnostics["behavior"]
    behavior = dict(passed=None, status="not_evaluated")
    if do_behavior:
        behavior_result = evaluate_behavior_paths(fixture, paths, seeds=seeds, arms=arms)
        comparison = behavior_result["comparison"]
        behavior = dict(passed=bool(behavior_result["ok"]),
                        counts=comparison["counts"],
                        first_diff=comparison["first_diff"],
                        summary_diffs=comparison["summary_diffs"],
                        comparison_diffs=comparison["comparison_diffs"],
                        verdict_diff=comparison["verdict_diff"])
    decisions = dict(
        behavior_equivalence=behavior,
        numeric_stability=numeric,
        performance_benefit=dict(
            passed=None, status="not_evaluated",
            reason="unchanged V7.1.6.1 public 600-question five-seed three-round protocol; thresholds preserved",
            thresholds=proto["performance"]),
    )
    eligible_for_performance = bool(
        behavior.get("passed") is True and numeric["passed"])
    summary = dict(
        version=VERSION, commit=proto["commit"], fixture_pin=fixture_pin,
        rules_pin=rules_pin, validation_paths=len(paths),
        validation_sha256=val_hash, decisions=decisions,
        eligible_for_performance=eligible_for_performance,
        performance_status="not_evaluated_here",
        archive_reads=0, optimizer_updates=0,
        wall_s=diagnostics["wall_s"],
    )
    root.mkdir(mode=0o700)
    metrics_path = root/"numeric_metrics.json"
    _save(metrics_path, diagnostics["stats"])
    metrics_path.chmod(0o400)
    metrics_pin = _digest(metrics_path)
    summary["numeric_metrics_pin"] = metrics_pin
    summary_pin = _write_locked(root/"summary.json", summary)
    _write_pin(root/"summary.sha256", summary_pin)
    return dict(summary_pin=summary_pin, numeric_metrics_pin=metrics_pin,
                summary=summary)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    sub = parser.add_subparsers(dest="stage", required=True)
    sub.add_parser("audit", allow_abbrev=False)
    cal = sub.add_parser("calibrate", allow_abbrev=False)
    cal.add_argument("--fixture", type=Path, required=True)
    cal.add_argument("--pin", required=True)
    cal.add_argument("--root", type=Path, required=True)
    cal.add_argument("--execute-calibration", required=True, action="store_true")
    val = sub.add_parser("validate", allow_abbrev=False)
    val.add_argument("--fixture", type=Path, required=True)
    val.add_argument("--pin", required=True)
    val.add_argument("--rules", type=Path, required=True)
    val.add_argument("--rules-pin", required=True)
    val.add_argument("--root", type=Path, required=True)
    val.add_argument("--execute-validation", required=True, action="store_true")
    args = parser.parse_args(argv)
    if args.stage == "audit":
        print(json.dumps(audit_public_sets(), indent=2, allow_nan=False))
    elif args.stage == "calibrate":
        require(args.execute_calibration, "calibration requires --execute-calibration")
        print(json.dumps(calibrate_numeric(args.fixture, args.pin, args.root),
                         indent=2, allow_nan=False, default=_json_default))
    else:
        require(args.execute_validation, "validation requires --execute-validation")
        result = validate_numeric(args.fixture, args.pin, args.rules,
                                  args.rules_pin, args.root)
        print(json.dumps(result["summary"], indent=2, allow_nan=False,
                         default=_json_default))


if __name__ == "__main__":
    main()
