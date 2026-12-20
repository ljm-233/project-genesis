# SPDX-FileCopyrightText: 2026 ljm-233
# SPDX-License-Identifier: AGPL-3.0-only
"""V7.1.6.4 high-performance scoring path with GPU-resident tensor operations.

The old single-thread CPU reference in motion_v716_score/motion_v7161_bench/
motion_v7162_numeric is preserved unchanged.  This module adds an opt-in fast
path: CPU runs default to six compute threads (CLI configurable), and CUDA
keeps models, probes, inputs, rollouts, decoding, metric computation and
numeric-diagnostic reductions on the GPU in deterministic FP32.  TF32, AMP and
tolerance loosening are disabled.
"""
from __future__ import annotations

import argparse
from collections import OrderedDict
from contextlib import contextmanager
from copy import deepcopy
import json
import math
import os
from pathlib import Path
import subprocess
import sys
from time import perf_counter
from typing import Any

import torch
from torch.nn import functional as F

from experiments import motion_v710 as old
from experiments import motion_v714 as prev
from experiments import motion_v7161_bench as old_bench
from experiments import motion_v7162_numeric as numeric
from experiments import motion_v716_data as data
from experiments import motion_v716_score as score
from experiments import motion_v61_score as readout
from experiments import two_frame_motion as v1
from experiments.motion_v2_data import SEEDS, require
from experiments.motion_v7163_bench import BASE as FIXTURE_BASE, load_reused_fixture
from experiments.train_curriculum import configure_deterministic_cuda, initialization_sha

if os.environ.get("CUBLAS_WORKSPACE_CONFIG") is None and not torch.cuda.is_initialized():
    os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"

REPO = Path(__file__).resolve().parents[1]
VERSION = "genesis-motion-v7.1.6.4"
BASE = "c0faa569cadcc3fe57fb838ce5b8237a20ef5596"
DEFAULT_CPU_THREADS = 6
DEFAULT_BATCH_SIZE = 128
REFERENCE_CPU_THREADS = 1
HORIZON = score.RULES["horizon"]
RADIUS = score.RULES["radius_m"]


# ---------------------------------------------------------------------------
# Deterministic runtime and scalar packing
# ---------------------------------------------------------------------------

def configure_fast(device: str = "cpu", cpu_threads: int = DEFAULT_CPU_THREADS,
                   batch_size: int = DEFAULT_BATCH_SIZE) -> dict:
    """Configure deterministic FP32 fast execution; CPU defaults to 6 threads."""
    require(device in ("cpu", "cuda"), "bad fast device")
    require(type(cpu_threads) is int and cpu_threads >= 1, "cpu_threads must be >= 1")
    require(type(batch_size) is int and batch_size >= 1, "batch_size must be >= 1")
    workspace = None
    if device == "cuda":
        workspace = configure_deterministic_cuda()
        require(torch.cuda.is_available(), "CUDA unavailable; no CPU fallback")
        torch.set_float32_matmul_precision("highest")
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False
        gpu = torch.cuda.get_device_name()
        cuda_version = torch.version.cuda
    else:
        gpu = None
        cuda_version = torch.version.cuda
    torch.set_num_threads(cpu_threads)
    torch.use_deterministic_algorithms(True)
    require(torch.are_deterministic_algorithms_enabled(), "deterministic algorithms off")
    if device == "cuda":
        require(not torch.backends.cuda.matmul.allow_tf32
                and not torch.backends.cudnn.allow_tf32,
                "TF32 must stay disabled")
    info = dict(
        device=device, torch=str(torch.__version__), precision="fp32",
        deterministic=True, tf32=False, amp=False,
        cuda_deterministic=(device == "cuda"),
        cpu_threads=int(torch.get_num_threads()),
        requested_cpu_threads=cpu_threads, batch_size=batch_size,
        cublas=workspace, cuda_version=cuda_version, gpu=gpu,
    )
    return info


@contextmanager
def _reference_threads(n: int = REFERENCE_CPU_THREADS):
    previous = torch.get_num_threads()
    torch.set_num_threads(n)
    try:
        yield
    finally:
        torch.set_num_threads(previous)


class _Scalar:
    __slots__ = ("tensor", "kind")

    def __init__(self, tensor: torch.Tensor, kind: str):
        require(isinstance(tensor, torch.Tensor) and tensor.numel() == 1,
                "scalar tensor required")
        self.tensor = tensor.detach().reshape(())
        self.kind = kind


def _float_s(tensor):
    return _Scalar(tensor, "float")


def _opt_float_s(tensor):
    return _Scalar(tensor, "optional_float")


def _int_s(tensor):
    return _Scalar(tensor, "int")


def _bool_s(tensor):
    return _Scalar(tensor, "bool")


def _opt_bool_s(tensor):
    return _Scalar(tensor, "optional_bool")


def _resolve_gpu_tree(obj, stats: dict | None = None):
    """Move every packed scalar to CPU in one transfer and build Python values."""
    scalars = []

    def collect(value):
        if isinstance(value, _Scalar):
            scalars.append(value)
        elif isinstance(value, dict):
            for item in value.values():
                collect(item)
        elif isinstance(value, list):
            for item in value:
                collect(item)

    collect(obj)
    mapping = {}
    if scalars:
        if stats is not None:
            stats["transfer_out_calls"] = stats.get("transfer_out_calls", 0)+1
            stats["sync_calls"] = stats.get("sync_calls", 0)+1
        stacked = torch.stack([
            s.tensor.to(torch.float64) for s in scalars
        ]).detach().cpu().tolist()
        mapping = {id(s): value for s, value in zip(scalars, stacked, strict=True)}

    def rebuild(value):
        if isinstance(value, _Scalar):
            number = mapping[id(value)]
            if value.kind == "int":
                return int(number)
            if value.kind == "bool":
                return bool(number)
            if value.kind == "optional_float":
                return None if math.isnan(number) else float(number)
            if value.kind == "optional_bool":
                return None if math.isnan(number) else bool(number)
            return float(number)
        if isinstance(value, dict):
            return {key: rebuild(item) for key, item in value.items()}
        if isinstance(value, list):
            return [rebuild(item) for item in value]
        return value

    return rebuild(obj)


def _nan_like(tensor: torch.Tensor, device) -> torch.Tensor:
    return torch.full((), float("nan"), dtype=torch.float64, device=device)


def _masked_mean(values: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    values = values.to(torch.float64)
    mask = mask.bool()
    count = mask.sum().to(torch.float64)
    total = torch.where(mask, values, torch.zeros_like(values)).sum()
    mean = total / count.clamp_min(1.0)
    return torch.where(count > 0, mean, torch.full_like(mean, float("nan")))


def _masked_quantile(values: torch.Tensor, mask: torch.Tensor,
                     q: float = .95) -> torch.Tensor:
    values = values.to(torch.float64)
    mask = mask.bool()
    n = values.numel()
    count = mask.sum()
    safe = torch.where(mask, values, torch.full_like(values, float("inf")))
    ordered, _ = torch.sort(safe, dim=-1)
    pos = (count.clamp_min(1).to(torch.float64)-1.0)*q
    lo = torch.floor(pos).to(torch.long).clamp(0, n-1)
    hi = torch.ceil(pos).to(torch.long).clamp(0, n-1)
    v_lo, v_hi = ordered[lo], ordered[hi]
    frac = pos-lo.to(torch.float64)
    result = v_lo+(v_hi-v_lo)*frac
    return torch.where(count > 0, result,
                       torch.full_like(result, float("nan")))


# ---------------------------------------------------------------------------
# GPU-native tensor operations
# ---------------------------------------------------------------------------

def template_energy_fast(probe):
    bg, bank = probe
    energy = F.conv2d(torch.ones_like(bg), bank.square(), padding=2)
    energy[:, :, 2:-2, 2:-2] = bank.square().sum((1, 2, 3))[None, :, None, None]
    return energy


def decode_fast(z: torch.Tensor, probe, energy: torch.Tensor,
                diagnostics: bool = False):
    """Template match/decode on the tensor's device; exact rejection order."""
    bg, bank = probe
    score_map = (2*F.conv2d(z[:, 4:]-bg, bank, padding=2)-energy).flatten(1)
    peak, index = score_map.max(1)
    phase, cell = index // 1024, index % 1024
    xy = torch.stack((2*(cell % 32)+(phase % 4)/2,
                      64-2*(cell // 32)-(phase // 4)/2), 1)
    finite = torch.isfinite(score_map).all(1)
    masks = dict(
        learned_nonfinite=~torch.isfinite(z[:, 4:].flatten(1)).all(1),
        score_nonfinite=~finite, nonpositive=peak <= 0,
        tie=(score_map == peak[:, None]).sum(1) != 1,
        outside=~((xy >= 1) & (xy <= 63)).all(1),
    )
    valid = torch.ones_like(finite)
    result = {}
    for key, condition in masks.items():
        result["reject_"+key] = valid & condition
        valid = valid & ~condition
    result["latent_bad"] = ~torch.isfinite(z.flatten(1)).all(1)
    result["peak"] = peak.masked_fill(~finite, float("nan"))
    xy_out = xy.masked_fill(~valid[:, None], float("nan")).to(torch.float64)
    if not diagnostics:
        return xy_out, result
    second = score_map.clone()
    second[torch.arange(len(score_map), device=score_map.device), index] = -float("inf")
    peak2 = second.max(1).values
    return (xy_out, result, peak.to(torch.float64), peak2.to(torch.float64),
            (peak-peak2).to(torch.float64))


def decode_diag_fast(z: torch.Tensor, probe, energy: torch.Tensor):
    return decode_fast(z, probe, energy, diagnostics=True)


def _gpu_rms(diff: torch.Tensor) -> torch.Tensor:
    return diff.to(torch.float64).square().flatten(1).mean(1).sqrt()


def fast_rollout_horizon(model: torch.nn.Module, sequence: torch.Tensor,
                         horizon: int = HORIZON):
    """Autonomous rollout using model._encode directly (no per-call host sync)."""
    require(sequence.ndim == 5 and sequence.shape[2:] == (1, 64, 64),
            "bad sequence")
    z = model._encode(sequence[:, -1])
    hidden = z.new_zeros(len(z), model.hidden_channels, model.FEATURE_SIDE,
                         model.FEATURE_SIDE)
    for frame in sequence[:, :-1].unbind(1):
        hidden = model._update(model._encode(frame), hidden, None)
    forecasts, states = [], []
    for _ in range(horizon):
        updated = model._update(z, hidden, None)
        delta = model.predict_delta(updated)
        forecast = z+delta
        forecasts.append(forecast)
        states.append(updated)
        z, hidden = forecast, updated
    return forecasts, states


def _batched_encode(model, frames: torch.Tensor, batch_size: int) -> torch.Tensor:
    if len(frames) <= batch_size:
        return model._encode(frames)
    outs = []
    for start in range(0, len(frames), batch_size):
        outs.append(model._encode(frames[start:start+batch_size]))
    return torch.cat(outs, 0)


def _batched_rollout(model, sequence: torch.Tensor, batch_size: int,
                     horizon: int = HORIZON):
    if len(sequence) <= batch_size:
        return fast_rollout_horizon(model, sequence, horizon)
    forecasts = [[] for _ in range(horizon)]
    states = [[] for _ in range(horizon)]
    for start in range(0, len(sequence), batch_size):
        f, s = fast_rollout_horizon(model, sequence[start:start+batch_size], horizon)
        for h in range(horizon):
            forecasts[h].append(f[h])
            states[h].append(s[h])
    return ([torch.cat(parts, 0) for parts in forecasts],
            [torch.cat(parts, 0) for parts in states])


def _pixel_position_gpu(x: torch.Tensor) -> torch.Tensor:
    axis = torch.arange(64, device=x.device)
    def midpoint(mask):
        return (axis.masked_fill(~mask, 64).amin(-1)
                + axis.masked_fill(~mask, -1).amax(-1) + 1)/2
    return torch.stack((midpoint(x[:, 0].amax(1) > 0),
                        64-midpoint(x[:, 0].amax(2) > 0)), 1)


class FastBase:
    """Base-case tensors uploaded once and kept resident on the execution device."""

    def __init__(self, base_case: dict, device: torch.device, stats: dict):
        self.device = device
        self.n = base_case["n"]
        self.paths = base_case["paths"]
        self.noise_seed = base_case["noise_seed"]
        self.clean = self._upload(base_case["clean"], stats)
        self.future_frames = self._upload(base_case["future_frames"], stats)
        self.center = self._upload(base_case["center"], stats).to(torch.float64)
        self.velocity = self._upload(base_case["velocity"], stats).to(torch.float64)
        self.speed = self._upload(base_case["speed"], stats).to(torch.float64)
        self.slow = self.speed == .5
        self.targets = [self._upload(t, stats).to(torch.float64)
                        for t in base_case["targets"]]
        self.targets_stack = torch.stack(self.targets, 0)
        self.targets_cpu = torch.stack(
            [t.detach().cpu().to(torch.float64) for t in base_case["targets"]], 0)
        self.all_mask = torch.ones(self.n, dtype=torch.bool, device=device)
        velocity_cpu = base_case["velocity"]
        speed_cpu = base_case["speed"]
        if bool((velocity_cpu != 0).all()):
            require(bool((speed_cpu == speed_cpu[0]).all()),
                    "expected one diagonal speed")
            self.groups = {"diagonal": (self.all_mask,
                                        float(speed_cpu[0].item()))}
        else:
            require(bool(((speed_cpu == .5) | (speed_cpu == 1.)).all()),
                    "unexpected axial speed")
            self.groups = {
                "slow": (self.slow, .5),
                "fast": (~self.slow, 1.0),
            }

    def _upload(self, tensor: torch.Tensor, stats: dict) -> torch.Tensor:
        stats["transfer_in_calls"] += 1
        out = tensor.to(self.device)
        stats["resident_tensor_bytes"] = (
            stats.get("resident_tensor_bytes", 0)
            + out.numel()*out.element_size())
        return out


class FastScorer:
    """Opt-in high-performance scorer; never mutates the CPU reference module."""

    BASE_CACHE_LIMIT = 2

    def __init__(self, model: torch.nn.Module, probe, device: str = "cpu",
                 cpu_threads: int = DEFAULT_CPU_THREADS,
                 batch_size: int = DEFAULT_BATCH_SIZE,
                 configure: bool = True):
        require(device in ("cpu", "cuda"), "bad fast device")
        self.device_type = device
        self.device = torch.device(device)
        if configure:
            self.env = configure_fast(device, cpu_threads, batch_size)
        else:
            self.env = dict(device=device, cpu_threads=int(torch.get_num_threads()),
                            batch_size=batch_size)
        self.cpu_threads = cpu_threads
        self.batch_size = batch_size
        self.model = deepcopy(model).to(self.device).eval().requires_grad_(False)
        self.probe = tuple(t.detach().to(self.device).contiguous() for t in probe)
        self.energy = template_energy_fast(self.probe)
        self.stats = dict(
            device=device, cpu_threads=int(torch.get_num_threads()),
            batch_size=batch_size, rollouts=0, encode_calls=0,
            decode_calls=0, transfer_in_calls=0, transfer_out_calls=0,
            sync_calls=0, resident_tensor_bytes=0,
        )
        self._base_cache = OrderedDict()
        self._real_encodings = None
        self._real_base = None

    def _upload_tree(self, value):
        if isinstance(value, torch.Tensor):
            self.stats["transfer_in_calls"] += 1
            return value.to(self.device)
        if isinstance(value, dict):
            return {k: self._upload_tree(v) for k, v in value.items()}
        if isinstance(value, list):
            return [self._upload_tree(v) for v in value]
        return value

    def prepare_base(self, base_case: dict) -> FastBase:
        key = id(base_case)
        entry = self._base_cache.get(key)
        if entry is not None and entry[0] is base_case:
            self._base_cache.move_to_end(key)
            return entry[1]
        stale = self._base_cache.pop(key, None)
        if stale is not None and stale[1] is self._real_base:
            self._real_base = None
            self._real_encodings = None
        fast_base = FastBase(base_case, self.device, self.stats)
        # Hold the original object so its id cannot be reused while cached,
        # and always verify identity on lookup.
        self._base_cache[key] = (base_case, fast_base)
        while len(self._base_cache) > self.BASE_CACHE_LIMIT:
            _, evicted = self._base_cache.popitem(last=False)
            if evicted[1] is self._real_base:
                self._real_base = None
                self._real_encodings = None
        return fast_base

    def _real_enc(self, base: FastBase):
        if self._real_encodings is not None and self._real_base is base:
            return self._real_encodings
        # Keep at most one real-frame encoding cache; release the previous
        # device tensors before allocating replacements.
        self._real_encodings = None
        self._real_base = None
        frames = base.future_frames.permute(1, 0, 2, 3, 4).reshape(
            HORIZON*base.n, 1, 64, 64)
        enc = _batched_encode(self.model, frames, self.batch_size)
        self.stats["encode_calls"] += 1
        enc = enc.reshape(HORIZON, base.n, enc.shape[1], enc.shape[2], enc.shape[3])
        self._real_encodings = [enc[h] for h in range(HORIZON)]
        self._real_base = base
        return self._real_encodings

    def _condition_metrics(self, base: FastBase, xys, flags,
                           feature_dev, state_dev, start_from_truth=False):
        prev_xy = base.center
        summary = {}
        for h in range(HORIZON):
            xy = xys[h]
            step_start = (base.center if h == 0 else base.targets[h-1]) \
                if start_from_truth else prev_xy
            hit = (xy-base.targets[h]).norm(dim=-1) <= RADIUS
            pairs = hit[::2] & hit[1::2]
            pairs_n = len(pairs)
            block = _block_metrics_gpu(
                base, h, xy, step_start, feature_dev[h], state_dev[h],
                base.all_mask)
            block.update(
                double_rate=_opt_float_s(
                    torch.where(torch.tensor(pairs_n > 0, device=self.device),
                                pairs.sum().to(torch.float64)/max(1, pairs_n),
                                _nan_like(xy, self.device))),
                double_count=_int_s(pairs.sum()),
                n_pairs=pairs_n,
                stride_start=("truth_previous_target" if start_from_truth
                              else "previous_prediction"),
                by_speed={})
            for name, (mask, speed) in base.groups.items():
                group = _block_metrics_gpu(
                    base, h, xy, step_start, feature_dev[h], state_dev[h], mask)
                group["speed_m_s"] = speed
                block["by_speed"][name] = group
            rejections = {}
            group_masks = [("overall", base.all_mask)]
            group_masks.extend(
                (name, mask) for name, (mask, _) in base.groups.items())
            for group_name, mask in group_masks:
                counts = {}
                for key, value in flags[h].items():
                    if isinstance(value, torch.Tensor) and value.dtype == torch.bool:
                        counts[key] = _int_s((value & mask).sum())
                rejections[group_name] = counts
            block["rejections"] = rejections
            summary[str(h+1)] = block
            prev_xy = xy
        return summary

    def _rollout_result(self, base: FastBase, observed_cpu: torch.Tensor,
                        reference_states=None, start_from_truth=False):
        observed = self._upload_tree(observed_cpu)
        forecasts, states = _batched_rollout(
            self.model, observed, self.batch_size)
        self.stats["rollouts"] += 1
        real_enc = self._real_enc(base)
        xys, flags, feature, state_dev = [], [], [], []
        for h in range(HORIZON):
            xy, fl = decode_fast(forecasts[h], self.probe, self.energy)
            self.stats["decode_calls"] += 1
            xys.append(xy)
            flags.append(fl)
            feature.append(_gpu_rms(forecasts[h][:, 4:]-real_enc[h][:, 4:]))
            if reference_states is None:
                state_dev.append(torch.zeros(base.n, dtype=torch.float64,
                                             device=self.device))
            else:
                state_dev.append(_gpu_rms(states[h]-reference_states[h]))
        summary_gpu = self._condition_metrics(
            base, xys, flags, feature, state_dev, start_from_truth)
        summary = _resolve_gpu_tree(summary_gpu, self.stats)
        return dict(summary=summary, forecasts=forecasts, states=states,
                    xys=xys, flags=flags, feature=feature, state_dev=state_dev)

    def condition(self, base: FastBase, observed_cpu: torch.Tensor,
                  reference_states=None, compute_propagation=False,
                  clear_pair=None):
        start = perf_counter()
        result = self._rollout_result(
            base, observed_cpu, reference_states=reference_states)
        wall = perf_counter()-start
        out = dict(metrics=result["summary"], wall_s=wall, windows=base.n)
        if compute_propagation:
            require(clear_pair is not None, "missing clear pair")
            cf, cs = clear_pair
            out["propagation"] = propagation_fast(
                self.model, base, cf, cs, result["forecasts"], result["states"],
                self._real_enc(base), self.batch_size, self.stats)
        raw = self._raw_condition(base, result)
        return out, result, raw

    def _raw_points(self, base: FastBase, xys):
        stacked = torch.stack(xys, 0)
        targets = base.targets_stack
        valid = torch.isfinite(stacked).all(-1)
        hits = (stacked-targets).norm(dim=-1) <= RADIUS
        pairs = hits[:, ::2] & hits[:, 1::2]
        shapes = (valid.shape, hits.shape, pairs.shape)
        flat = torch.cat((valid.flatten(), hits.flatten(), pairs.flatten()), 0)
        self.stats["transfer_out_calls"] += 1
        self.stats["sync_calls"] += 1
        xys_cpu = stacked.detach().cpu()
        self.stats["transfer_out_calls"] += 1
        self.stats["sync_calls"] += 1
        flat_cpu = flat.detach().cpu()
        a = valid.numel()
        b = hits.numel()
        valid_cpu = flat_cpu[:a].reshape(shapes[0])
        hits_cpu = flat_cpu[a:a+b].reshape(shapes[1])
        pairs_cpu = flat_cpu[a+b:].reshape(shapes[2])
        return dict(n=base.n, xys=xys_cpu,
                    targets=base.targets_cpu.clone(), valid=valid_cpu,
                    hits=hits_cpu, pairs=pairs_cpu)

    def _raw_condition(self, base: FastBase, result: dict):
        raw = self._raw_points(base, result["xys"])
        flag_keys = [key for key in sorted(result["flags"][0])
                     if key != "peak"
                     and isinstance(result["flags"][0][key], torch.Tensor)
                     and result["flags"][0][key].dtype == torch.bool]
        if flag_keys:
            all_flags = torch.stack([
                torch.stack([fl[key] for fl in result["flags"]], 0)
                for key in flag_keys
            ], 0)
            self.stats["transfer_out_calls"] += 1
            self.stats["sync_calls"] += 1
            all_flags = all_flags.detach().cpu().bool()
            raw["flags"] = {key: all_flags[i] for i, key in enumerate(flag_keys)}
        else:
            raw["flags"] = {}
        peaks = torch.stack([fl["peak"].to(torch.float64)
                             for fl in result["flags"]], 0)
        self.stats["transfer_out_calls"] += 1
        self.stats["sync_calls"] += 1
        raw["peaks"] = peaks.detach().cpu()
        group_names = list(base.groups)
        group_masks = [base.groups[name][0] for name in group_names]
        group_shapes = [mask.shape for mask in group_masks]
        combined = torch.cat([mask.flatten() for mask in group_masks], 0)
        self.stats["transfer_out_calls"] += 1
        self.stats["sync_calls"] += 1
        combined = combined.detach().cpu()
        raw_groups = {}
        offset = 0
        for name, shape in zip(group_names, group_shapes, strict=True):
            size = math.prod(shape)
            raw_groups[name] = combined[offset:offset+size].reshape(shape)
            offset += size
        raw["groups"] = raw_groups
        return raw

    def _baselines(self, base: FastBase, observed_cpu: torch.Tensor):
        real_enc = self._real_enc(base)
        real_xy = [decode_fast(real_enc[h], self.probe, self.energy)[0]
                   for h in range(HORIZON)]
        observed = self._upload_tree(observed_cpu)
        pixel_prev = _pixel_position_gpu((observed[:, 4] > .5).float()).to(torch.float64)
        pixel_cur = _pixel_position_gpu((observed[:, 5] > .5).float()).to(torch.float64)
        pixel = [pixel_cur+(h+1)*(pixel_cur-pixel_prev) for h in range(HORIZON)]
        analytic = [base.center+h*base.velocity for h in range(1, HORIZON+1)]
        static = [base.center.clone() for _ in range(HORIZON)]
        none8 = [None]*HORIZON
        cases = dict(analytic=(analytic, False), real=(real_xy, True),
                     pixel=(pixel, False), static=(static, False))
        out, raw = {}, {}
        for name, (xys, start_truth) in cases.items():
            summary = _resolve_gpu_tree(self._condition_metrics_simple(
                base, xys, none8, none8, start_truth), self.stats)
            out[name] = summary
            raw[name] = self._raw_points(base, xys)
        return out, raw

    def _condition_metrics_simple(self, base: FastBase, xys, feature_dev,
                                  state_dev, start_from_truth=False):
        prev_xy = base.center
        summary = {}
        for h in range(HORIZON):
            xy = xys[h]
            step_start = (base.center if h == 0 else base.targets[h-1]) \
                if start_from_truth else prev_xy
            hit = (xy-base.targets[h]).norm(dim=-1) <= RADIUS
            pairs = hit[::2] & hit[1::2]
            pairs_n = len(pairs)
            block = _block_metrics_gpu(
                base, h, xy, step_start, feature_dev[h], state_dev[h],
                base.all_mask)
            block.update(
                double_rate=_opt_float_s(
                    torch.where(torch.tensor(pairs_n > 0, device=self.device),
                                pairs.sum().to(torch.float64)/max(1, pairs_n),
                                _nan_like(xy, self.device))),
                double_count=_int_s(pairs.sum()),
                n_pairs=pairs_n,
                stride_start=("truth_previous_target" if start_from_truth
                              else "previous_prediction"),
                by_speed={})
            for name, (mask, speed) in base.groups.items():
                group = _block_metrics_gpu(
                    base, h, xy, step_start, feature_dev[h], state_dev[h], mask)
                group["speed_m_s"] = speed
                block["by_speed"][name] = group
            summary[str(h+1)] = block
            prev_xy = xy
        return summary

    def evaluate_main(self, base_case: dict):
        start = perf_counter()
        base = self.prepare_base(base_case)
        t0 = perf_counter()
        clear_obs, clear_stats = score.observed_history(base_case, "clear")
        noisy_obs, noisy_stats = score.observed_history(
            base_case, "positive", score.RULES["noise_scale"],
            base_case["noise_seed"])
        build_obs_s = perf_counter()-t0
        clear, clear_res, clear_raw = self.condition(base, clear_obs)
        noisy, noisy_res, noisy_raw = self.condition(
            base, noisy_obs, reference_states=clear_res["states"],
            compute_propagation=True,
            clear_pair=(clear_res["forecasts"], clear_res["states"]))
        t1 = perf_counter()
        base_clear, base_clear_raw = self._baselines(base, clear_obs)
        base_noisy, base_noisy_raw = self._baselines(base, noisy_obs)
        baselines_s = perf_counter()-t1
        main = dict(
            clear=clear["metrics"], noisy=noisy["metrics"],
            propagation=noisy["propagation"],
            baselines=dict(clear=base_clear, noisy=base_noisy),
            noise_stats=dict(clear=clear_stats, noisy=noisy_stats),
            cost=dict(main_wall_s=perf_counter()-start,
                      rollout_wall_s=clear["wall_s"]+noisy["wall_s"],
                      windows=base.n, pairs=base.n//2),
        )
        raw = dict(clear=clear_raw, noisy=noisy_raw,
                   baselines=dict(clear=base_clear_raw,
                                  noisy=base_noisy_raw))
        timing = dict(
            build_observed_s=build_obs_s, baselines_s=baselines_s,
            clear_wall_s=clear["wall_s"], noisy_wall_s=noisy["wall_s"],
            clear_timing=dict(fast_path=True),
            noisy_timing=dict(fast_path=True),
            total_s=perf_counter()-start,
            fast_device=self.device_type,
            fast_stats=dict(self.stats),
        )
        return main, raw, timing

    def evaluate_exploratory(self, base_case: dict, diagonal_paths=None):
        out, raw, timing = {}, {}, {}
        start = perf_counter()
        base = self.prepare_base(base_case)
        reference = None
        for scale in score.RULES["exploratory_levels"]:
            name = f"positive_{scale:.2f}"
            obs, stats = score.observed_history(
                base_case, "positive" if scale else "clear", scale,
                base_case["noise_seed"]+int(round(scale*1000)))
            summary, result, condition_raw = self.condition(
                base, obs, reference_states=reference)
            if scale == 0:
                reference = result["states"]
            out[name] = dict(metrics=summary["metrics"], noise_stats=stats)
            raw[name] = condition_raw
            timing[name] = summary["wall_s"]
        for kind in ("zero_mean", "six_frame_independent", "fixed_background"):
            name = f"{kind}_{score.RULES['noise_scale']:.2f}"
            obs, stats = score.observed_history(
                base_case, kind, score.RULES["noise_scale"],
                base_case["noise_seed"]+17)
            summary, _, condition_raw = self.condition(
                base, obs, reference_states=reference)
            out[name] = dict(metrics=summary["metrics"], noise_stats=stats)
            raw[name] = condition_raw
            timing[name] = summary["wall_s"]
        diagonal_paths = data.diagonal_paths() if diagonal_paths is None else diagonal_paths
        diagonal_base = score.make_base(diagonal_paths, base_case["noise_seed"]+29)
        diagonal = self.prepare_base(diagonal_base)
        reference = None
        for kind, scale in (("clear", 0.), ("positive", score.RULES["noise_scale"])):
            name = "diagonal_"+("clear" if kind == "clear" else f"positive_{scale:.2f}")
            obs, stats = score.observed_history(
                diagonal_base, kind, scale, diagonal_base["noise_seed"])
            summary, result, condition_raw = self.condition(
                diagonal, obs, reference_states=reference)
            if kind == "clear":
                reference = result["states"]
            out[name] = dict(metrics=summary["metrics"], noise_stats=stats)
            raw[name] = condition_raw
            timing[name] = summary["wall_s"]
        wall = perf_counter()-start
        out["wall_s"] = wall
        timing["wall_s"] = wall
        timing["fast_device"] = self.device_type
        timing["fast_stats"] = dict(self.stats)
        return out, raw, timing


def _block_metrics_gpu(base: FastBase, h, xy, prev_xy, feature_dev,
                       state_dev, mask):
    valid = torch.isfinite(xy).all(1)
    valid_prev = torch.isfinite(prev_xy).all(1)
    target = base.targets[h]
    hit = (xy-target).norm(dim=-1) <= RADIUS
    error = (xy-target).norm(dim=-1)
    unit = base.velocity/base.speed[:, None]
    step = xy-prev_xy
    forward = (step*unit).sum(1)
    side = (step[:, 0]*unit[:, 1]-step[:, 1]*unit[:, 0]).abs()
    valid_trans = valid & valid_prev
    direction_ok = valid_trans & (forward > side)
    stride = forward/base.speed
    rows = mask.sum()
    rows_d = rows.to(torch.float64)
    rows_safe = rows_d.clamp_min(1.)
    nan = _nan_like(xy, base.device)
    sel = mask & valid
    coverage = torch.where(rows_d > 0, sel.sum().to(torch.float64)/rows_safe, nan)
    hit_rate = torch.where(rows_d > 0, (hit & mask).sum().to(torch.float64)/rows_safe, nan)
    full_cov = (rows_d > 0) & (sel.sum() == rows)
    err_mean = _masked_mean(error, sel)
    err_p95 = _masked_quantile(error, sel, .95)
    mae = torch.where(full_cov, err_mean, nan)
    p95 = torch.where(full_cov, err_p95, nan)
    valid_adj = (valid_trans & mask).sum()
    direction = torch.where(
        valid_adj > 0, (direction_ok & mask).sum().to(torch.float64) /
        valid_adj.clamp_min(1).to(torch.float64), nan)
    stride_sel = mask & valid_trans & torch.isfinite(stride)
    stride_den = stride_sel.sum()
    stride_mean = _masked_mean(stride, stride_sel)
    feature = None
    if feature_dev is not None:
        feature = _masked_mean(feature_dev, mask & torch.isfinite(feature_dev))
    state = None
    if state_dev is not None:
        state = _masked_mean(state_dev, mask & torch.isfinite(state_dev))
    return dict(
        n=_int_s(rows), coverage=_opt_float_s(coverage),
        hit_rate=_opt_float_s(hit_rate), mae_m=_opt_float_s(mae),
        p95_m=_opt_float_s(p95), valid_only_mae_m=_opt_float_s(err_mean),
        valid_only_p95_m=_opt_float_s(err_p95),
        valid_adjacent_endpoints=_int_s(valid_adj),
        direction_denominator=_int_s(valid_adj),
        stride_denominator=_int_s(stride_den),
        direction=_opt_float_s(direction), stride=_opt_float_s(stride_mean),
        feature_rmse=(None if feature is None else _opt_float_s(feature)),
        state_deviation=(None if state is None else _opt_float_s(state)),
    )


def propagation_fast(model, base: FastBase, clear_f, clear_s, noisy_f,
                     noisy_s, real_enc, batch_size: int, stats: dict | None = None):
    """GPU-native propagation statistics (same definitions as score.propagation)."""
    clear_incs = [model.predict_delta(clear_s[h]) for h in range(HORIZON)]
    noisy_incs = [model.predict_delta(noisy_s[h]) for h in range(HORIZON)]
    real = [real_enc[h] for h in range(HORIZON)]
    keys = ("raw_rmse_vs_clear", "learned_rmse_vs_clear",
            "hidden_rmse_vs_clear", "pred_delta_rmse_vs_clear",
            "raw_rmse_vs_real", "learned_rmse_vs_real",
            "pred_delta_rmse_vs_real", "visual_cos", "visual_inner")
    metrics = {key: [] for key in keys}
    for comp in ("raw", "learned", "all"):
        metrics[f"{comp}_actual_delta_e"] = []
        metrics[f"{comp}_formula_delta_e"] = []
    for h in range(HORIZON):
        f, cf, s, cs = noisy_f[h], clear_f[h], noisy_s[h], clear_s[h]
        p = f-cf
        metrics["raw_rmse_vs_clear"].append(_gpu_rms(p[:, :4]))
        metrics["learned_rmse_vs_clear"].append(_gpu_rms(p[:, 4:]))
        metrics["hidden_rmse_vs_clear"].append(_gpu_rms(s-cs))
        metrics["pred_delta_rmse_vs_clear"].append(_gpu_rms(noisy_incs[h]-clear_incs[h]))
        metrics["raw_rmse_vs_real"].append(_gpu_rms(f[:, :4]-real[h][:, :4]))
        metrics["learned_rmse_vs_real"].append(_gpu_rms(f[:, 4:]-real[h][:, 4:]))
        if h:
            real_delta = real[h]-real[h-1]
        else:
            real_delta = real[h]-model._encode(base.clean[:, 5])
        metrics["pred_delta_rmse_vs_real"].append(
            _gpu_rms(noisy_incs[h]-real_delta))
        nan = torch.full((base.n,), float("nan"), dtype=torch.float64,
                         device=base.device)
        if h < HORIZON-1:
            q = noisy_incs[h+1]-clear_incs[h+1]
            p_next = noisy_f[h+1]-clear_f[h+1]
            pv = p.to(torch.float64).flatten(1)
            qv = q.to(torch.float64).flatten(1)
            dot = (pv*qv).sum(1)
            norms = pv.norm(dim=1)*qv.norm(dim=1)
            ok = (pv.norm(dim=1) > 0) & (qv.norm(dim=1) > 0)
            cos = torch.where(ok, dot/norms, nan)
            inner = torch.where(ok, dot, nan)
            metrics["visual_cos"].append(cos)
            metrics["visual_inner"].append(inner)
            for comp, channels in (("raw", slice(0, 4)),
                                   ("learned", slice(4, None)),
                                   ("all", slice(None))):
                pc = p[:, channels].to(torch.float64).flatten(1)
                nc = p_next[:, channels].to(torch.float64).flatten(1)
                qc = q[:, channels].to(torch.float64).flatten(1)
                actual = nc.square().sum(1)-pc.square().sum(1)
                formula = 2*(pc*qc).sum(1)+qc.square().sum(1)
                metrics[f"{comp}_actual_delta_e"].append(actual)
                metrics[f"{comp}_formula_delta_e"].append(formula)
        else:
            metrics["visual_cos"].append(nan)
            metrics["visual_inner"].append(nan)
            for comp in ("raw", "learned", "all"):
                metrics[f"{comp}_actual_delta_e"].append(nan)
                metrics[f"{comp}_formula_delta_e"].append(nan)
    metrics = {key: torch.stack(vals, 1) for key, vals in metrics.items()}
    out = {}
    for h in range(HORIZON):
        available = h < HORIZON-1
        one = {k: v[:, h:h+1] for k, v in metrics.items()}
        def block_for(mask):
            return _prop_block_gpu(one, mask, available, base.device)
        block = block_for(base.all_mask)
        block["by_speed"] = {
            name: dict(_prop_block_gpu(one, mask, available, base.device),
                       speed_m_s=speed)
            for name, (mask, speed) in base.groups.items()
        }
        out[str(h+1)] = block
    return _resolve_gpu_tree(out, stats)


def _prop_block_gpu(metrics: dict, mask: torch.Tensor, available: bool, device):
    out = {}
    for key in ("raw_rmse_vs_clear", "learned_rmse_vs_clear",
                "hidden_rmse_vs_clear"):
        out[key] = _opt_float_s(_masked_mean(metrics[key][:, 0], mask))
    out["hidden_rmse_vs_real"] = None
    for key in ("pred_delta_rmse_vs_clear", "raw_rmse_vs_real",
                "learned_rmse_vs_real", "pred_delta_rmse_vs_real"):
        out[key] = _opt_float_s(_masked_mean(metrics[key][:, 0], mask))
    rows = mask.sum()
    if available:
        cos = metrics["visual_cos"][:, 0]
        inner = metrics["visual_inner"][:, 0]
        ok = mask & torch.isfinite(cos) & torch.isfinite(inner)
        valid = ok.sum()
        out["visual_cosine"] = _opt_float_s(
            torch.where(valid > 0, torch.where(ok, cos, 0).sum() /
                        valid.clamp_min(1).to(torch.float64),
                        _nan_like(cos, device)))
        out["visual_inner_product"] = _opt_float_s(
            torch.where(valid > 0, torch.where(ok, inner, 0).sum() /
                        valid.clamp_min(1).to(torch.float64),
                        _nan_like(cos, device)))
        out["visual_valid_rows"] = _int_s(valid)
        out["visual_zero_norm_rows"] = _int_s(rows-valid)
    else:
        out.update(visual_cosine=None, visual_inner_product=None,
                   visual_valid_rows=None, visual_zero_norm_rows=None)
    for comp in ("raw", "learned", "all"):
        actual = metrics[f"{comp}_actual_delta_e"][:, 0]
        formula = metrics[f"{comp}_formula_delta_e"][:, 0]
        finite = mask & torch.isfinite(actual) & torch.isfinite(formula)
        valid = finite.sum()
        if available:
            a = torch.where(finite, actual, torch.zeros_like(actual))
            f = torch.where(finite, formula, torch.zeros_like(formula))
            err = (a-f).abs()
            scale = torch.maximum(a.abs(), f.abs())
            tol = score.RULES["energy_atol"]+score.RULES["energy_rtol"]*scale
            ok_tol = (~finite) | (err <= tol)
            count = valid.clamp_min(1).to(torch.float64)
            out[f"{comp}_delta_e"] = _opt_float_s(
                torch.where(valid > 0, a.sum()/count, _nan_like(a, device)))
            out[f"{comp}_formula_delta_e"] = _opt_float_s(
                torch.where(valid > 0, f.sum()/count, _nan_like(a, device)))
            out[f"{comp}_formula_max_abs_error"] = _opt_float_s(
                torch.where(valid > 0, torch.where(finite, err, 0).max(),
                            _nan_like(a, device)))
            out[f"{comp}_formula_matches"] = _opt_bool_s(
                torch.where(valid > 0, ((valid > 0) & ok_tol.all()).to(torch.float64),
                            _nan_like(a, device)))
            out[f"{comp}_amplified_ratio"] = _opt_float_s(
                torch.where(valid > 0, (finite & (actual > 0)).sum().to(torch.float64)/count,
                            _nan_like(a, device)))
            out[f"{comp}_attenuated_ratio"] = _opt_float_s(
                torch.where(valid > 0, (finite & (actual < 0)).sum().to(torch.float64)/count,
                            _nan_like(a, device)))
            out[f"{comp}_unchanged_ratio"] = _opt_float_s(
                torch.where(valid > 0, (finite & (actual == 0)).sum().to(torch.float64)/count,
                            _nan_like(a, device)))
            out[f"{comp}_valid_samples"] = _int_s(valid)
        else:
            out.update({f"{comp}_delta_e": None, f"{comp}_formula_delta_e": None,
                        f"{comp}_formula_max_abs_error": None,
                        f"{comp}_formula_matches": None,
                        f"{comp}_amplified_ratio": None,
                        f"{comp}_attenuated_ratio": None,
                        f"{comp}_unchanged_ratio": None,
                        f"{comp}_valid_samples": 0})
    out["next_increment_available"] = available
    return out


# ---------------------------------------------------------------------------
# Fast numeric diagnostics (GPU-side diff/minima/behavior accumulation)
# ---------------------------------------------------------------------------

class FastDiagAccumulator:
    def __init__(self, device):
        self.device = device
        self.metrics = {}
        self.zero = {k: torch.zeros((), dtype=torch.int64, device=device)
                     for k in numeric.ZERO_CROSSING_KEYS}
        self.minima = {}

    def _row(self, key):
        return self.metrics.setdefault(key, dict(
            max_abs=torch.zeros((), dtype=torch.float64, device=self.device),
            max_rel=torch.zeros((), dtype=torch.float64, device=self.device),
            sum_sq=torch.zeros((), dtype=torch.float64, device=self.device),
            count=torch.zeros((), dtype=torch.int64, device=self.device),
            nonfinite=torch.zeros((), dtype=torch.int64, device=self.device),
            nonfinite_single=torch.zeros((), dtype=torch.int64, device=self.device),
            nonfinite_both=torch.zeros((), dtype=torch.int64, device=self.device),
            zero_valid=torch.zeros((), dtype=torch.int64, device=self.device),
            max_rms=torch.zeros((), dtype=torch.float64, device=self.device),
        ))

    def compare(self, key, cpu: torch.Tensor, other: torch.Tensor):
        require(cpu.shape == other.shape, "diagnostic shape mismatch "+key)
        a, b = cpu.to(torch.float64), other.to(torch.float64)
        finite_a, finite_b = torch.isfinite(a), torch.isfinite(b)
        fin = finite_a & finite_b
        single = (finite_a != finite_b).sum()
        both = (~finite_a & ~finite_b).sum()
        nonfinite = single+both
        count = fin.sum()
        diff = (a-b).abs()
        zeros = torch.zeros_like(diff)
        maxima = torch.where(fin, diff, zeros).max()
        rel = torch.where(fin, diff/(a.abs()+1e-3), zeros)
        max_rel = rel.max()
        sq = torch.where(fin, diff.square(), zeros)
        rms = torch.sqrt(sq.sum()/count.clamp_min(1).to(torch.float64))
        rms = torch.where(count > 0, rms, torch.zeros_like(rms))
        row = self._row(key)
        row["max_abs"] = torch.maximum(row["max_abs"], maxima)
        row["max_rel"] = torch.maximum(row["max_rel"], max_rel)
        row["max_rms"] = torch.maximum(row["max_rms"], rms)
        row["count"] += count
        row["nonfinite"] += nonfinite
        row["nonfinite_single"] += single
        row["nonfinite_both"] += both
        row["zero_valid"] += (count == 0).to(torch.int64)

    def peaks(self, group, horizon, cpu, other):
        key = f"{group}/h{horizon}"
        self.compare(key, cpu, other)
        finite = torch.isfinite(cpu) & torch.isfinite(other)
        c = cpu.to(torch.float64)
        o = other.to(torch.float64)
        inf = torch.full_like(c, float("inf"))
        c_abs = torch.where(finite, c.abs(), inf)
        o_abs = torch.where(finite, o.abs(), inf)
        value = torch.minimum(c_abs, o_abs).min()
        mk = f"{key}/min_abs"
        previous = self.minima.get(
            mk, torch.full((), float("inf"), dtype=torch.float64,
                           device=self.device))
        self.minima[mk] = torch.minimum(previous, value)
        zc = torch.where(finite, c, torch.zeros_like(c))
        zo = torch.where(finite, o, torch.zeros_like(o))
        signed_c = (zc > 0).to(torch.int8)-(zc < 0).to(torch.int8)
        signed_o = (zo > 0).to(torch.int8)-(zo < 0).to(torch.int8)
        self.zero[group] += ((signed_c != signed_o) & finite).sum()

    def to_dict(self):
        order = ("max_abs", "max_rel", "sum_sq", "count", "nonfinite",
                 "nonfinite_single", "nonfinite_both", "zero_valid", "max_rms")
        specs, values = [], []
        for key in sorted(self.metrics):
            for field in order:
                specs.append(("metric", key, field))
                values.append(self.metrics[key][field])
        for key in numeric.ZERO_CROSSING_KEYS:
            specs.append(("zero", key, None))
            values.append(self.zero[key])
        for key in sorted(self.minima):
            specs.append(("min", key, None))
            values.append(self.minima[key])
        converted = torch.stack([
            v.to(torch.float64) for v in values
        ]).detach().cpu().tolist() if values else []
        metrics = {}
        zero = {}
        minima = {}
        for spec, value in zip(specs, converted, strict=True):
            kind, key, field = spec
            if kind == "metric":
                if field in ("count", "nonfinite", "nonfinite_single",
                             "nonfinite_both", "zero_valid"):
                    value = int(value)
                metrics.setdefault(key, {})[field] = value
            elif kind == "zero":
                zero[key] = int(value)
            else:
                minima[key] = float(value)
        return dict(metrics=metrics, zero_crossings=zero, minima=minima)


def coordinate_mismatch_mask(xy_c: torch.Tensor, xy_o: torch.Tensor,
                             both_valid: torch.Tensor) -> torch.Tensor:
    """True when any coordinate differs on a row valid on both sides."""
    same = (xy_c == xy_o) | (torch.isnan(xy_c) & torch.isnan(xy_o))
    return (~same.all(-1)) & both_valid


def pair_mismatch_count(hit_c: torch.Tensor, hit_o: torch.Tensor) -> torch.Tensor:
    """Original adjacent pairing, valid even when diagnostic batches split pairs."""
    require(hit_c.shape == hit_o.shape and hit_c.ndim == 1,
            "paired hit vectors required")
    require(hit_c.numel() % 2 == 0, "paired hit vectors need even total rows")
    pairs_c = hit_c[::2] & hit_c[1::2]
    pairs_o = hit_o[::2] & hit_o[1::2]
    return (pairs_c != pairs_o).sum()


def fast_rollout_horizon_diag(model, sequence, horizon: int = HORIZON):
    z = model._encode(sequence[:, -1])
    hidden = z.new_zeros(len(z), model.hidden_channels, model.FEATURE_SIDE,
                         model.FEATURE_SIDE)
    encodes = [z]
    initial_hidden = []
    for frame in sequence[:, :-1].unbind(1):
        encoded = model._encode(frame)
        encodes.append(encoded)
        hidden = model._update(encoded, hidden, None)
        initial_hidden.append(hidden)
    forecasts, states, deltas = [], [], []
    for _ in range(horizon):
        updated = model._update(z, hidden, None)
        delta = model.predict_delta(updated)
        forecast = z+delta
        forecasts.append(forecast)
        states.append(updated)
        deltas.append(delta)
        z, hidden = forecast, updated
    return dict(forecasts=forecasts, states=states, encodes=encodes,
                initial_hidden=initial_hidden, deltas=deltas)


def fast_compare_condition_pair(cpu_model, fast_model, probe_cpu,
                                base_case: dict, observed_cpu: torch.Tensor,
                                energy_cpu=None, horizon: int = HORIZON,
                                batch_size: int = 24,
                                reference_cpu_threads: int | None = REFERENCE_CPU_THREADS,
                                probe_dev=None, energy_dev=None):
    """Compare CPU reference vs fast device path with GPU-side statistics."""
    require(type(batch_size) is int and batch_size > 0, "bad diagnostic batch")
    device = next(fast_model.parameters()).device
    ref_threads = REFERENCE_CPU_THREADS if reference_cpu_threads is None \
        else reference_cpu_threads
    if probe_dev is None:
        probe_dev = tuple(t.detach().to(device) for t in probe_cpu)
    if energy_dev is None:
        energy_dev = template_energy_fast(probe_dev)
    # Always recompute the reference template energy under the reference
    # thread setting; callers cannot accidentally supply a fast-thread result.
    with _reference_threads(ref_threads):
        energy_cpu = readout.template_energy(probe_cpu)
    targets_dev = [t.to(device).to(torch.float64) for t in base_case["targets"]]
    accum = FastDiagAccumulator(device)
    behavior = {key: torch.zeros((), dtype=torch.int64, device=device)
                for key in numeric.BEHAVIOR_COUNT_KEYS}
    hits_c_by_h = [[] for _ in range(horizon)]
    hits_o_by_h = [[] for _ in range(horizon)]
    for start in range(0, len(observed_cpu), batch_size):
        chunk_cpu = observed_cpu[start:start+batch_size]
        with _reference_threads(ref_threads):
            cpu_res, cpu_layers = numeric._capture_layers(
                cpu_model, lambda: numeric.rollout_horizon_diag(cpu_model, chunk_cpu, horizon))
            cpu_decodes = [
                numeric.decode_diag(cpu_res["forecasts"][h], probe_cpu, energy_cpu)
                for h in range(horizon)
            ]
        chunk_dev = chunk_cpu.to(device)
        fast_res, fast_layers = numeric._capture_layers(
            fast_model, lambda: fast_rollout_horizon_diag(fast_model, chunk_dev, horizon))
        accum.compare("layer:encode", cpu_res["encodes"][0].to(device),
                      fast_res["encodes"][0])
        for a, b in zip(cpu_res["encodes"][1:], fast_res["encodes"][1:], strict=True):
            accum.compare("layer:encode", a.to(device), b)
        for a, b in zip(cpu_layers["learned_image"], fast_layers["learned_image"],
                        strict=True):
            accum.compare("layer:learned_image", a.to(device), b)
        for a, b in zip(cpu_res["initial_hidden"], fast_res["initial_hidden"],
                        strict=True):
            accum.compare("layer:initial_hidden", a.to(device), b)
        for a, b in zip(cpu_layers["transition"][:5],
                        fast_layers["transition"][:5], strict=True):
            accum.compare("layer:transition_initial", a.to(device), b)
        for h in range(horizon):
            accum.compare(f"layer:forecast/h{h+1}",
                          cpu_res["forecasts"][h].to(device), fast_res["forecasts"][h])
            accum.compare(f"layer:hidden/h{h+1}",
                          cpu_res["states"][h].to(device), fast_res["states"][h])
            accum.compare(f"layer:predict_delta/h{h+1}",
                          cpu_res["deltas"][h].to(device), fast_res["deltas"][h])
            accum.compare(f"layer:transition/h{h+1}",
                          cpu_layers["transition"][5+h].to(device),
                          fast_layers["transition"][5+h])
            xy_c, fl_c, p1_c, p2_c, gap_c = cpu_decodes[h]
            xy_o, fl_o, p1_o, p2_o, gap_o = decode_diag_fast(
                fast_res["forecasts"][h], probe_dev, energy_dev)
            accum.peaks("peak1", h+1, p1_c.to(device), p1_o)
            accum.peaks("peak2", h+1, p2_c.to(device), p2_o)
            accum.peaks("decision_gap", h+1, gap_c.to(device), gap_o)
            xy_c = xy_c.to(device)
            valid_c = torch.isfinite(xy_c).all(-1)
            valid_o = torch.isfinite(xy_o).all(-1)
            behavior["valid_diff"] += (valid_c != valid_o).sum()
            behavior["finite_diff"] += (
                torch.isfinite(xy_c) != torch.isfinite(xy_o)).sum()
            flag_keys_c = {k for k, v in fl_c.items()
                           if k != "peak" and isinstance(v, torch.Tensor)
                           and v.dtype == torch.bool}
            flag_keys_o = {k for k, v in fl_o.items()
                           if k != "peak" and isinstance(v, torch.Tensor)
                           and v.dtype == torch.bool}
            if flag_keys_c != flag_keys_o:
                behavior["flag_diff"] += abs(len(flag_keys_c)-len(flag_keys_o)) or 1
            for key in sorted(flag_keys_c & flag_keys_o):
                vc = fl_c[key].to(device)
                vo = fl_o[key]
                diff = (vc != vo).sum()
                behavior["flag_diff"] += diff
                both_invalid = ~valid_c & ~valid_o
                behavior["missing_pattern_diff"] += ((vc != vo) & both_invalid).sum()
            both_valid = valid_c & valid_o
            behavior["coordinate_diff"] += coordinate_mismatch_mask(
                xy_c, xy_o, both_valid).sum()
            targets = targets_dev[h][start:start+batch_size]
            hit_c = (xy_c-targets).norm(dim=-1) <= RADIUS
            hit_o = (xy_o-targets).norm(dim=-1) <= RADIUS
            behavior["hit_diff"] += (hit_c != hit_o).sum()
            hits_c_by_h[h].append(hit_c)
            hits_o_by_h[h].append(hit_o)
    for h in range(horizon):
        behavior["pair_diff"] += pair_mismatch_count(
            torch.cat(hits_c_by_h[h], 0), torch.cat(hits_o_by_h[h], 0))
    stats = accum.to_dict()
    keys = list(behavior)
    values = torch.stack([behavior[key] for key in keys]).detach().cpu().tolist()
    behavior_out = {key: int(value) for key, value in zip(keys, values, strict=True)}
    return dict(stats=stats, behavior=behavior_out, n=len(observed_cpu))


def fast_run_diagnostics(fixture: dict, paths: list, seeds=SEEDS,
                         arms=("A", "B"), condition_filter=None,
                         diagonal_paths=None, device: str = "cuda",
                         batch_size: int = 24,
                         cpu_threads: int = DEFAULT_CPU_THREADS) -> dict:
    require(device in ("cpu", "cuda"), "bad diagnostic device")
    if device == "cuda":
        configure_fast("cuda", cpu_threads, batch_size)
    else:
        configure_fast("cpu", cpu_threads, batch_size)
    if diagonal_paths is None:
        diagonal_paths = numeric.calibration_diagonal_paths()
    require(len(diagonal_paths) == numeric.DIAGONAL_PATHS,
            "diagonal condition inventory")
    base_case = score.make_base(paths, score.RULES["main_noise_seed"])
    conditions = numeric.diagnostic_conditions(base_case, diagonal_paths)
    if condition_filter is not None:
        conditions = [c for c in conditions if c[0] in set(condition_filter)]
    require(conditions, "no diagnostic conditions")
    aggregate = numeric.DiagAccumulator()
    behavior = {key: 0 for key in numeric.BEHAVIOR_COUNT_KEYS}
    started = perf_counter()
    for seed in seeds:
        for arm in arms:
            name = f"{seed}-{arm}.pt"
            cpu_model = numeric._model_copy_from_fixture(fixture, name, "cpu")
            fast_model = numeric._model_copy_from_fixture(fixture, name, device)
            probe = fixture["probes"][name]
            probe_dev = tuple(t.detach().to(device).contiguous() for t in probe)
            energy_dev = template_energy_fast(probe_dev)
            with _reference_threads(REFERENCE_CPU_THREADS):
                energy_cpu = readout.template_energy(probe)
            for cond_name, cond_base, observed in conditions:
                result = fast_compare_condition_pair(
                    cpu_model, fast_model, probe, cond_base, observed,
                    energy_cpu=energy_cpu, batch_size=batch_size,
                    reference_cpu_threads=REFERENCE_CPU_THREADS,
                    probe_dev=probe_dev, energy_dev=energy_dev)
                numeric._merge_stats(aggregate, result["stats"])
                for key in behavior:
                    behavior[key] += result["behavior"][key]
            del fast_model
    return dict(
        stats=aggregate.to_dict(), behavior=behavior, paths=len(paths),
        conditions=[c[0] for c in conditions], seeds=list(seeds),
        arms=list(arms), diagonal_paths=len(diagonal_paths),
        diagonal_sha256=numeric._paths_hash(diagonal_paths),
        fast_path=True, device=device, batch_size=batch_size,
        wall_s=perf_counter()-started,
        archive_reads=0, optimizer_updates=0,
    )


# ---------------------------------------------------------------------------
# Fixture scoring wrapper and CLI
# ---------------------------------------------------------------------------

def score_fixture_fast(fixture_root: Path, pin: str, device: str, profile: str,
                       out_dir: Path, expected_commit: str, require_official: bool,
                       cpu_threads: int = DEFAULT_CPU_THREADS,
                       batch_size: int = DEFAULT_BATCH_SIZE) -> dict:
    require(device in ("cpu", "cuda"), "bad device")
    require(profile in old_bench.PROFILES, "unknown profile")
    require(isinstance(out_dir, Path) and not out_dir.exists() and not out_dir.is_symlink(),
            "use a new child output directory")
    start = perf_counter()
    fixture = load_reused_fixture(fixture_root, pin, expected_commit,
                                  require_official)
    env = configure_fast(device, cpu_threads, batch_size)
    if device == "cuda":
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()
    profile_meta = old_bench.PROFILES[profile]
    paths = old_bench.public_paths(profile)
    if profile == "public":
        require(data.hashes(paths) == fixture["manifest"]["evaluation"]["path_hashes"],
                "public evaluation paths digest mismatch")
    base_case = old_bench.public_base(profile)
    seeds_out, raw_all, aggregation, timings = {}, {}, {}, {}
    for seed in profile_meta["seeds"]:
        arms_out = {}
        for arm in profile_meta["arms"]:
            name = f"{seed}-{arm}.pt"
            cpu_model = fixture["weights"][name]
            probe = fixture["probes"][name]
            scorer = FastScorer(cpu_model, probe, device=device,
                                cpu_threads=cpu_threads, batch_size=batch_size,
                                configure=False)
            main, main_raw, main_timing = scorer.evaluate_main(base_case)
            exp, exp_raw, exp_timing = scorer.evaluate_exploratory(base_case)
            arms_out[arm] = dict(main=main, exploratory=exp)
            raw_run = dict(seed=seed, arm=arm, main=main_raw, exploratory=exp_raw)
            raw_all[f"{seed}-{arm}"] = raw_run
            aggregation[f"{seed}-{arm}"] = old_bench.aggregation_check_run(
                arms_out[arm], raw_run)
            timings[f"{seed}-{arm}"] = dict(
                main_wall_s=main_timing["total_s"],
                exploratory_wall_s=exp_timing["wall_s"],
                main_timing=main_timing, exploratory_timing=exp_timing,
                model_stats=dict(scorer.stats),
                total_model_wall_s=main_timing["total_s"]+exp_timing["wall_s"])
            del scorer
        comparison = score.compare_seed(seed, arms_out)
        seeds_out[str(seed)] = dict(seed=seed, arms=arms_out,
                                    comparison=comparison)
    rows = [seeds_out[str(seed)]["comparison"] for seed in profile_meta["seeds"]]
    verdict = (score.verdict(rows)
               if tuple(profile_meta["seeds"]) == tuple(SEEDS) else
               dict(passed=None, reason="profile_not_five_seeds",
                    supporting_seeds=[r["seed"] for r in rows if r["supports"]]))
    checklist = dict(
        rules=score.RULES, items=list(score.CHECKLIST),
        per_seed={str(s): seeds_out[str(s)]["comparison"]["checks"]
                  for s in profile_meta["seeds"]},
        h8_by_seed={str(s): seeds_out[str(s)]["comparison"]["h8"]
                    for s in profile_meta["seeds"]},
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
        version=VERSION, baseline=BASE, commit=old_bench._git_head(),
        fixture_pin=pin, device=device, profile=profile, environment=env,
        platform=dict(python=sys.version.split()[0], machine=os.uname().machine),
        peak_allocated_bytes=peak_alloc, peak_reserved_bytes=peak_res,
        device_total_bytes=total_mem, host_peak_rss_kb=old_bench._host_peak_rss_kb(),
        seeds=seeds_out, checklist=checklist, aggregation=aggregation,
        timings=timings, scoring_optimizer_updates=0, archive_reads=0,
        fast_path=True, total_wall_s=perf_counter()-start,
    )
    out_dir.mkdir(mode=0o700)
    old_bench._save(out_dir/"result.json", result)
    with (out_dir/"raw.pt").open("xb") as stream:
        torch.save(raw_all, stream)
    return dict(result_path=str(out_dir/"result.json"),
                raw_path=str(out_dir/"raw.pt"), device=device,
                profile=profile, total_wall_s=result["total_wall_s"],
                aggregation_ok=all(a["ok"] for a in aggregation.values()),
                raw_sha256=old_bench._file_digest(out_dir/"raw.pt"),
                result_sha256=old_bench._file_digest(out_dir/"result.json"))


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    sub = parser.add_subparsers(dest="command", required=True)
    for name in ("info", "score-fixture"):
        cmd = sub.add_parser(name, allow_abbrev=False)
        cmd.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
        cmd.add_argument("--cpu-threads", "--threads", dest="cpu_threads",
                         type=int, default=DEFAULT_CPU_THREADS)
        cmd.add_argument("--batch-size", type=int, default=DEFAULT_BATCH_SIZE)
        if name == "score-fixture":
            cmd.add_argument("--fixture", type=Path, required=True)
            cmd.add_argument("--pin", required=True)
            cmd.add_argument("--profile", choices=tuple(old_bench.PROFILES),
                             default="test")
            cmd.add_argument("--out", type=Path, required=True)
            cmd.add_argument("--expected-commit", default=FIXTURE_BASE)
            cmd.add_argument("--allow-reduced", action="store_true")
    args = parser.parse_args(argv)
    if args.command == "info":
        print(json.dumps(configure_fast(args.device, args.cpu_threads,
                                        args.batch_size),
                         indent=2, allow_nan=False))
    else:
        print(json.dumps(score_fixture_fast(
            args.fixture, args.pin, args.device, args.profile, args.out,
            args.expected_commit, not args.allow_reduced, args.cpu_threads,
            args.batch_size), indent=2, allow_nan=False,
            default=old_bench._json_default))


if __name__ == "__main__":
    main()
