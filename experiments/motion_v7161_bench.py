# SPDX-FileCopyrightText: 2026 ljm-233
# SPDX-License-Identifier: AGPL-3.0-only
"""V7.1.6.1 public synthetic CUDA-rollout + CPU-scoring equivalence and performance.

This module never opens a formal archive, checkpoint or sealed prediction.  It
builds a deterministic public fixture from the public trajectory generator,
verifies its raw-byte digest, and evaluates the frozen public fixture on CPU or
CUDA.  The CPU decoder, rejection rules, aggregation, baselines and gates from
``motion_v716_score`` remain the single reference implementation.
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
from experiments import motion_v61_score as readout
from experiments import motion_v61_train as f6
from experiments import motion_v710 as old
from experiments import motion_v714 as prev
from experiments import motion_v716_data as data
from experiments import motion_v716_score as score
from experiments import motion_v716_train as train
from experiments import two_frame_motion as v1
from experiments.motion_v2_data import BATCH, SEEDS, require, schedule
from experiments.train_curriculum import initialization_sha

if os.environ.get("CUBLAS_WORKSPACE_CONFIG") is None and not torch.cuda.is_initialized():
    os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"

REPO = Path(__file__).resolve().parents[1]
VERSION = "genesis-motion-v7.1.6.1"
BASE = "a7b48bcb55640857a1f32ad91935c8427513c7b7"
EVAL_IDS = (0, 1, 2)
FIXTURE_TRAIN_IDS = (4, 5, 6, 7)
TRAIN_ANCHOR = data.ANCHORS[4]
CALIBRATION_ANCHOR = data.ANCHORS[3]
FIXTURE_MODEL = dict(latent_channels=8, hidden_channels=8)
FIXTURE_WEIGHTS = {"name": "F1-one-step", "weights": [1.]}
FIXTURE_WINDOWS = 800
FIXTURE_UPDATES = 2000
FIXTURE_NOISE_START = 3*FIXTURE_UPDATES//4
FIXTURE_NOISE_RULE = (
    "A clear all updates; B gets deterministic positive last-frame noise to "
    "50% of windows overall (pair-shared selection; not fixed per batch) "
    "during the last quarter of updates; same initialization, schedule, "
    "optimizer and probes"
)
TRANSFER_BATCH = 24
ATOL, RTOL = 1e-5, 1e-4
ADEQUACY = dict(min_hits=1, min_misses=1, min_double_pairs=1, min_rejections=1,
                per_main_condition=True)
PROFILES = {
    "public": dict(paths=600, seeds=tuple(SEEDS), arms=("A", "B")),
    "smoke": dict(paths=32, seeds=tuple(SEEDS), arms=("A", "B")),
    "test": dict(paths=8, seeds=(1,), arms=("A", "B")),
}
PROMOTION = dict(min_speedup=1.5, max_vram_fraction=.70, required_fast_pairs=3,
                 required_profile="public", required_paths=600,
                 required_seeds=5, required_rounds=3)
BOUNDARY = dict(radius_m=.25, pairs=300, questions=600, net_gains=(14, 15, 16),
                control_losses=(5, 6, 7), coverages=(569, 570, 571),
                coverage_drops=(5, 6, 7))
FIXTURE_INVENTORY = ("manifest.json", "manifest.sha256", "weights", "probes")
EXACT_SUMMARY_KEYS = {
    "n", "double_count", "n_pairs", "valid_adjacent_endpoints",
    "direction_denominator", "stride_denominator", "coverage", "hit_rate",
    "double_rate", "direction", "rejections", "supports", "passed",
    "supporting_seeds", "min_seeds", "h8_separate_report", "seed",
    "stride_start", "next_increment_available", "noise_stats", "by_speed",
}
IGNORE_SUMMARY_KEYS = {"wall_s", "cost", "timings", "environment"}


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


def _file_digest(path: Path) -> str:
    return sha256(path.read_bytes()).hexdigest()


def _git_head() -> str:
    return subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=REPO, text=True).strip()


def _source_hashes() -> dict:
    names = (
        "motion_v7161_bench", "motion_v716_score", "motion_v716_data",
        "motion_v716_train", "motion_v714", "motion_v61_score",
        "two_frame_motion", "motion_v2_train", "motion_v61_train",
        "motion_v710", "shared_visual_world_model", "train_curriculum",
    )
    paths = {
        "motion_v7161_bench": Path(__file__),
        "motion_v716_score": Path(score.__file__),
        "motion_v716_data": Path(data.__file__),
        "motion_v716_train": Path(train.__file__),
        "motion_v714": Path(prev.__file__),
        "motion_v61_score": Path(readout.__file__),
        "two_frame_motion": Path(v1.__file__),
        "motion_v2_train": Path(engine.__file__),
        "motion_v61_train": Path(f6.__file__),
        "motion_v710": Path(old.__file__),
        "shared_visual_world_model": Path(v1.SpatialWorldModel.__module__ and
                                          sys.modules[v1.SpatialWorldModel.__module__].__file__),
        "train_curriculum": Path(sys.modules[initialization_sha.__module__].__file__),
    }
    require(set(paths) == set(names), "source inventory mismatch")
    return {name: _file_digest(path) for name, path in paths.items()}


def protocol() -> dict:
    return dict(
        version=VERSION,
        base=BASE,
        commit=_git_head(),
        sources=_source_hashes(),
        fixture=dict(
            train_anchors=list(FIXTURE_TRAIN_IDS), calibration_anchor=list(CALIBRATION_ANCHOR),
            evaluation_ids=list(EVAL_IDS), train_windows=FIXTURE_WINDOWS,
            fixture_updates=FIXTURE_UPDATES, model=dict(FIXTURE_MODEL),
            weights=FIXTURE_WEIGHTS, noise_rule=FIXTURE_NOISE_RULE,
            noise_start_update=FIXTURE_NOISE_START, adequacy=ADEQUACY,
            public_only=True,
            public_source="motion_v716_data public anchors/families; no formal split or archive",
        ),
        evaluation=dict(
            anchors=list(data.ANCHORS), pairs=300, questions=600, horizon=8,
            profiles={name: dict(paths=p["paths"], seeds=list(p["seeds"]), arms=list(p["arms"]))
                      for name, p in PROFILES.items()},
            noise_seed=score.RULES["main_noise_seed"],
            noise_scale=score.RULES["noise_scale"],
            main_noise_kind=score.RULES["main_noise_kind"],
            exploratory_levels=list(score.RULES["exploratory_levels"]),
            baselines=["analytic", "real", "pixel", "static"],
            rules=score.RULES,
            checklist=list(score.CHECKLIST),
        ),
        precision=dict(dtype="float32", cpu_threads=1, cuda_deterministic=True,
                       tf32=False, amp=False),
        transfer_batch=TRANSFER_BATCH,
        tolerance=dict(atol=ATOL, rtol=RTOL),
        acceptance=dict(correctness="all raw/discrete/summary/gate checks exact or within locked tolerance",
                        promotion=PROMOTION),
        boundary=BOUNDARY,
    )


def _fresh_fixture_model(seed: int) -> torch.nn.Module:
    torch.manual_seed(seed)
    return v1.SpatialWorldModel(latent_channels=FIXTURE_MODEL["latent_channels"],
                                hidden_channels=FIXTURE_MODEL["hidden_channels"])


def _model_from_config(config: dict) -> torch.nn.Module:
    require(set(config) == {"latent_channels", "hidden_channels"},
            "bad model config")
    return v1.SpatialWorldModel(latent_channels=config["latent_channels"],
                                hidden_channels=config["hidden_channels"])


def _fixture_order(seed: int, windows: int, updates: int) -> list[torch.Tensor]:
    if not updates:
        return []
    batches_per_epoch = windows // BATCH
    require(batches_per_epoch > 0 and windows % BATCH == 0, "fixture batch layout")
    epochs = (updates + batches_per_epoch - 1) // batches_per_epoch
    return schedule(seed, windows, epochs)


def _tiny_train(seed: int, arm: str, x: torch.Tensor, order: list[torch.Tensor],
                mask: torch.Tensor, maps: torch.Tensor, device: str,
                updates: int) -> torch.nn.Module:
    model = _fresh_fixture_model(seed).to(device)
    obj = f6.v1.VisualObjective(model, ema_decay=engine.EMA).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=engine.LR, weight_decay=engine.DECAY)
    noise_start = int(updates*3//4)
    done = 0
    for epoch in order:
        for ids in epoch.split(BATCH):
            if done >= updates:
                break
            batch = x[ids].to(device)
            if arm == "B" and done >= noise_start:
                batch, *_ = train._noisy_batch(batch, ids, mask, maps)
            opt.zero_grad(set_to_none=True)
            loss, _, _ = f6.loss_terms(model, obj, batch, train.K,
                                       FIXTURE_WEIGHTS["weights"])
            require(torch.isfinite(loss), "nonfinite fixture loss")
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), engine.CLIP,
                                           error_if_nonfinite=True)
            opt.step()
            obj.update_target(model)
            done += 1
        if done >= updates:
            break
    require(done == updates, "wrong fixture update count")
    return model.cpu().eval().requires_grad_(False)


def build_fixture(root: Path, updates: int | None = None, device: str = "cpu") -> dict:
    """Create a one-shot public synthetic fixture and return its manifest pin.

    The official budget is locked by ``protocol``.  Tests may explicitly build a
    smaller public fixture; ``benchmark`` refuses a non-official budget.
    """
    updates = FIXTURE_UPDATES if updates is None else updates
    require(isinstance(root, Path) and not root.exists() and not root.is_symlink()
            and root.parent.is_dir() and not root.resolve().is_relative_to(REPO),
            "use a new fixture directory outside the repository")
    require(type(updates) is int and 1 <= updates <= FIXTURE_UPDATES,
            "bad fixture update budget")
    require(device in ("cpu", "cuda"), "bad fixture training device")
    env = engine.configure(device)
    if device == "cuda":
        require(torch.cuda.is_available(), "CUDA unavailable; no CPU fallback")
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
    train_paths = data.paths_for(list(FIXTURE_TRAIN_IDS))
    require(len(train_paths) == FIXTURE_WINDOWS, "fixture training path inventory")
    x = train.bank(train_paths)
    calib_paths = list(data.family(*CALIBRATION_ANCHOR))
    require(len({p[4] for p in calib_paths}) == 25, "fixture calibration inventory")
    eval_paths = data.pairs_for(list(EVAL_IDS))
    eval_hashes = data.hashes(eval_paths)
    diagonal_hashes = data.hashes(data.diagonal_paths())
    root.mkdir(mode=0o700)
    (root/"weights").mkdir(mode=0o700)
    (root/"probes").mkdir(mode=0o700)
    weights, probes, states = {}, {}, {}
    for seed in SEEDS:
        order = _fixture_order(seed, len(x), updates)
        mask = train.noise_masks(seed, len(x))[0]
        maps = train.noise_bank(seed, train.HALF_EPOCHS, len(x)//2)
        pair = {}
        for arm in ("A", "B"):
            model = _tiny_train(seed, arm, x, order, mask, maps, device, updates)
            name = f"{seed}-{arm}.pt"
            path = root/"weights"/name
            with path.open("xb") as stream:
                torch.save(model.state_dict(), stream)
            probe = score.calibrate(model, calib_paths)
            require(all(torch.isfinite(t).all() for t in probe), "nonfinite fixture probe")
            probe_path = root/"probes"/name
            with probe_path.open("xb") as stream:
                torch.save(probe, stream)
            weights[name] = _file_digest(path)
            probes[name] = _file_digest(probe_path)
            states[name] = initialization_sha(model)
            pair[arm] = states[name]
    proto = deepcopy(protocol())
    proto["fixture"]["fixture_updates"] = updates
    proto["fixture"]["training_device"] = device
    manifest = dict(
        version=VERSION, kind="public_synthetic_fixture", public=True,
        base=BASE, commit=_git_head(), protocol=proto,
        train=dict(anchors=list(FIXTURE_TRAIN_IDS), windows=len(train_paths),
                   updates=updates, weights=FIXTURE_WEIGHTS,
                   model=dict(FIXTURE_MODEL), noise_rule=FIXTURE_NOISE_RULE,
                   noise_start_update=int(updates*3//4), device=device,
                   environment=env, paths_sha256=data.ordered_hash(train_paths)),
        calibration=dict(anchor=list(CALIBRATION_ANCHOR), paths=len(calib_paths),
                         distinct_t0=25),
        evaluation=dict(ids=list(EVAL_IDS), paths=len(eval_paths),
                        path_hashes=eval_hashes, diagonal_hashes=diagonal_hashes),
        seeds=list(SEEDS), arms=["A", "B"], weights=weights, probes=probes,
        states=states, optimizer_updates=updates*len(SEEDS)*2,
        scoring_optimizer_updates=0, archive_reads=0,
    )
    manifest_path = root/"manifest.json"
    _save(manifest_path, manifest)
    pin = _file_digest(manifest_path)
    pin_path = root/"manifest.sha256"
    with pin_path.open("x", encoding="utf-8") as stream:
        stream.write(pin+"\n")
    pin_path.chmod(0o400)
    return dict(fixture_pin=pin, root=str(root), weights=len(weights),
                probes=len(probes), optimizer_updates=manifest["optimizer_updates"],
                archive_reads=0, optimizer_updates_scoring=0,
                evaluation_sha256=eval_hashes)


def _inventory(path: Path, names: set[str]) -> None:
    require(path.is_dir() and not path.is_symlink(),
            "not a directory: "+path.name)
    require({p.name for p in path.iterdir()} == names,
            "unexpected fixture inventory at "+path.name)


def load_fixture(root: Path, pin: str) -> dict:
    """Verify and load only the public fixture bound to ``pin``."""
    require(isinstance(root, Path) and root.is_dir() and not root.is_symlink(),
            "invalid public fixture directory")
    _inventory(root, set(FIXTURE_INVENTORY))
    pin_path = root/"manifest.sha256"
    manifest_path = root/"manifest.json"
    require(pin_path.is_file() and not pin_path.is_symlink()
            and pin_path.read_text().strip() == pin, "fixture pin file mismatch")
    require(_file_digest(manifest_path) == pin, "fixture manifest SHA mismatch")
    manifest = json.loads(manifest_path.read_text())
    require(manifest.get("kind") == "public_synthetic_fixture"
            and manifest.get("public") is True and manifest.get("base") == BASE
            and manifest.get("version") == VERSION, "not a public V7.1.6.1 fixture")
    current = protocol()
    require(manifest.get("commit") == current["commit"], "fixture commit mismatch")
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
            and 1 <= train_meta["updates"] <= FIXTURE_UPDATES,
            "bad fixture update budget")
    expected = {f"{s}-{a}.pt" for s in SEEDS for a in ("A", "B")}
    _inventory(root/"weights", expected)
    _inventory(root/"probes", expected)
    weights, probes = {}, {}
    for name in sorted(expected):
        wp, pp = root/"weights"/name, root/"probes"/name
        require(_file_digest(wp) == manifest["weights"][name], "weight SHA mismatch "+name)
        require(_file_digest(pp) == manifest["probes"][name], "probe SHA mismatch "+name)
        state = torch.load(wp, map_location="cpu", weights_only=True)
        model = _model_from_config(train_meta["model"])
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
                probes=probes, evaluation=manifest["evaluation"])


def public_paths(profile: str) -> list:
    require(profile in PROFILES, "unknown evaluation profile")
    count = PROFILES[profile]["paths"]
    paths = data.pairs_for(list(EVAL_IDS))
    return paths[:count] if count < len(paths) else paths


def public_base(profile: str) -> dict:
    paths = public_paths(profile)
    base_case = score.make_base(paths, score.RULES["main_noise_seed"])
    require(base_case["n"] == len(paths), "base inventory")
    return base_case


def chunked_rollout(sequence, batch: int, horizon: int, compute) -> tuple[list, list]:
    """Run ``compute`` per batch and concatenate in original order (tail included)."""
    require(isinstance(batch, int) and batch > 0, "bad rollout batch")
    require(len(sequence) > 0, "empty rollout sequence")
    forecasts = [[] for _ in range(horizon)]
    states = [[] for _ in range(horizon)]
    for start in range(0, len(sequence), batch):
        f, s = compute(sequence[start:start+batch])
        require(len(f) == len(s) == horizon, "wrong chunk rollout horizon")
        for h in range(horizon):
            forecasts[h].append(f[h])
            states[h].append(s[h])
    return ([torch.cat(part, 0) for part in forecasts],
            [torch.cat(part, 0) for part in states])


class CudaRolloutProxy:
    """CUDA batch rollout; returns CPU tensors to the unchanged CPU scorer."""

    def __init__(self, cpu_model: torch.nn.Module, batch: int = TRANSFER_BATCH):
        require(torch.cuda.is_available(), "CUDA unavailable; no CPU fallback")
        self.batch = int(batch)
        require(self.batch > 0, "bad transfer batch")
        self.model = cpu_model.to("cuda").eval().requires_grad_(False)
        self.hidden_channels = self.model.hidden_channels
        self.latent_channels = self.model.latent_channels
        self.FEATURE_SIDE = self.model.FEATURE_SIDE
        self.stats = dict(calls=0, transfer_in_s=0., transfer_out_s=0.,
                          encode_s=0., update_s=0., predict_delta_s=0.,
                          rollout_compute_s=0., rollout_calls=0.,
                          cuda_sync_s=0.)

    @torch.inference_mode()
    def rollout_full(self, sequence: torch.Tensor, horizon: int | None = None) -> tuple[list, list]:
        """Keep one batch's features/states on device through all eight steps."""
        self._check_cpu_tensor(sequence)
        horizon = score.RULES["horizon"] if horizon is None else horizon
        require(horizon > 0, "bad rollout horizon")

        def compute(chunk):
            t0 = perf_counter()
            gpu = chunk.to("cuda")
            self.stats["transfer_in_s"] += perf_counter()-t0
            t1 = perf_counter()
            f, s = prev.rollout_horizon(self.model, gpu, horizon)
            t2 = perf_counter()
            self.stats["rollout_compute_s"] += t2-t1
            torch.cuda.synchronize()
            self.stats["cuda_sync_s"] += perf_counter()-t2
            t3 = perf_counter()
            out_f = [x.cpu() for x in f]
            out_s = [x.cpu() for x in s]
            self.stats["transfer_out_s"] += perf_counter()-t3
            self.stats["rollout_calls"] += 1
            self.stats["calls"] += 1
            return out_f, out_s

        return chunked_rollout(sequence, self.batch, horizon, compute)

    def _chunks(self, tensor: torch.Tensor):
        n = len(tensor)
        for start in range(0, n, self.batch):
            yield tensor[start:start+self.batch]

    @staticmethod
    def _check_cpu_tensor(value: torch.Tensor) -> None:
        require(isinstance(value, torch.Tensor) and value.device.type == "cpu"
                and value.dtype == torch.float32 and torch.isfinite(value).all(),
                "proxy expects finite CPU float32 input")

    def _encode(self, frames: torch.Tensor) -> torch.Tensor:
        self._check_cpu_tensor(frames)
        gpu_outs = []
        for chunk in self._chunks(frames):
            t0 = perf_counter()
            gpu = chunk.to("cuda")
            self.stats["transfer_in_s"] += perf_counter()-t0
            t1 = perf_counter()
            with torch.inference_mode():
                y = self.model.encode_frame(gpu)
            self.stats["encode_s"] += perf_counter()-t1
            gpu_outs.append(y)
            self.stats["calls"] += 1
        t2 = perf_counter()
        torch.cuda.synchronize()
        self.stats["cuda_sync_s"] += perf_counter()-t2
        t3 = perf_counter()
        outs = [y.cpu() for y in gpu_outs]
        self.stats["transfer_out_s"] += perf_counter()-t3
        return torch.cat(outs, 0)

    def encode_frame(self, frames: torch.Tensor) -> torch.Tensor:
        return self._encode(frames)

    def _update(self, latent: torch.Tensor, memory: torch.Tensor,
                action: torch.Tensor | None = None) -> torch.Tensor:
        self._check_cpu_tensor(latent)
        self._check_cpu_tensor(memory)
        require(action is None, "V7.1.6 scoring has no planned actions")
        gpu_outs = []
        for lc, mc in zip(self._chunks(latent), self._chunks(memory), strict=True):
            t0 = perf_counter()
            lg, mg = lc.to("cuda"), mc.to("cuda")
            self.stats["transfer_in_s"] += perf_counter()-t0
            t1 = perf_counter()
            with torch.inference_mode():
                y = self.model._update(lg, mg, None)
            self.stats["update_s"] += perf_counter()-t1
            gpu_outs.append(y)
            self.stats["calls"] += 1
        t2 = perf_counter()
        torch.cuda.synchronize()
        self.stats["cuda_sync_s"] += perf_counter()-t2
        t3 = perf_counter()
        outs = [y.cpu() for y in gpu_outs]
        self.stats["transfer_out_s"] += perf_counter()-t3
        return torch.cat(outs, 0)

    def predict_delta(self, memory: torch.Tensor) -> torch.Tensor:
        self._check_cpu_tensor(memory)
        gpu_outs = []
        for chunk in self._chunks(memory):
            t0 = perf_counter()
            gpu = chunk.to("cuda")
            self.stats["transfer_in_s"] += perf_counter()-t0
            t1 = perf_counter()
            with torch.inference_mode():
                y = self.model.predict_delta(gpu)
            self.stats["predict_delta_s"] += perf_counter()-t1
            gpu_outs.append(y)
            self.stats["calls"] += 1
        t2 = perf_counter()
        torch.cuda.synchronize()
        self.stats["cuda_sync_s"] += perf_counter()-t2
        t3 = perf_counter()
        outs = [y.cpu() for y in gpu_outs]
        self.stats["transfer_out_s"] += perf_counter()-t3
        return torch.cat(outs, 0)


class CpuTimingProxy:
    """CPU reference model with non-invasive stage timers (same arithmetic)."""

    def __init__(self, model: torch.nn.Module):
        self.model = model.eval().requires_grad_(False)
        self.hidden_channels = self.model.hidden_channels
        self.latent_channels = self.model.latent_channels
        self.FEATURE_SIDE = self.model.FEATURE_SIDE
        self.stats = dict(calls=0, transfer_in_s=0., transfer_out_s=0.,
                          encode_s=0., update_s=0., predict_delta_s=0.,
                          cuda_sync_s=0.)

    def encode_frame(self, frames):
        t0 = perf_counter()
        with torch.inference_mode():
            y = self.model.encode_frame(frames)
        self.stats["encode_s"] += perf_counter()-t0
        self.stats["calls"] += 1
        return y

    def _update(self, latent, memory, action=None):
        require(action is None, "V7.1.6 scoring has no planned actions")
        t0 = perf_counter()
        with torch.inference_mode():
            y = self.model._update(latent, memory, None)
        self.stats["update_s"] += perf_counter()-t0
        self.stats["calls"] += 1
        return y

    def predict_delta(self, memory):
        t0 = perf_counter()
        with torch.inference_mode():
            y = self.model.predict_delta(memory)
        self.stats["predict_delta_s"] += perf_counter()-t0
        self.stats["calls"] += 1
        return y


def _raw_points(base_case: dict, xys) -> dict:
    xys = torch.stack([x.detach().cpu().double() for x in xys], 0)
    targets = torch.stack([t.detach().cpu().double() for t in base_case["targets"]], 0)
    valid = torch.isfinite(xys).all(-1)
    hits = torch.stack([old.hit(xys[h], targets[h]) for h in range(score.RULES["horizon"])], 0)
    pairs = hits[:, ::2] & hits[:, 1::2]
    return dict(n=base_case["n"], xys=xys, targets=targets, valid=valid,
                hits=hits, pairs=pairs)


def _raw_condition(base_case: dict, result: dict) -> dict:
    raw = _raw_points(base_case, result["xys"])
    flags = {}
    for key in sorted(result["flags"][0]):
        if key == "peak":
            continue
        value = result["flags"][0][key]
        if isinstance(value, torch.Tensor) and value.dtype == torch.bool:
            flags[key] = torch.stack(
                [f[key].detach().cpu().bool() for f in result["flags"]], 0)
    raw["flags"] = flags
    raw["peaks"] = torch.stack(
        [f["peak"].detach().cpu().double() for f in result["flags"]], 0)
    raw["groups"] = {name: mask.detach().cpu().bool()
                     for name, (mask, _) in score._speed_groups(base_case).items()}
    return raw


@torch.inference_mode()
def rollout_and_record(model, probe, base_case, observed, reference_states=None,
                       start_from_truth=False):
    """Exact copy of motion_v716_score.rollout_and_summary plus raw flags/timing."""
    t0 = perf_counter()
    if hasattr(model, "rollout_full"):
        forecasts, states = model.rollout_full(observed)
    else:
        forecasts, states = prev.rollout_full(model, observed)
    rollout_s = perf_counter()-t0
    t1 = perf_counter()
    energy = readout.template_energy(probe)
    real = [model.encode_frame(base_case["future_frames"][:, h])[:, 4:]
            for h in range(score.RULES["horizon"])]
    real_s = perf_counter()-t1
    xys, flags, feature, state_dev = [], [], [], []
    t2 = perf_counter()
    for h in range(score.RULES["horizon"]):
        xy, fl = score._decode(forecasts[h], probe, energy)
        xys.append(xy)
        flags.append(fl)
        feature.append(score._rms(forecasts[h][:, 4:]-real[h]))
        if reference_states is None:
            state_dev.append(torch.zeros(base_case["n"], dtype=torch.double))
        else:
            state_dev.append(score._rms(states[h]-reference_states[h]))
    decode_s = perf_counter()-t2
    t3 = perf_counter()
    summary = score.summarize_steps(base_case, xys, feature, state_dev, start_from_truth)
    all_mask = torch.ones(base_case["n"], dtype=torch.bool)
    groups = score._speed_groups(base_case)
    for h in range(score.RULES["horizon"]):
        block = summary[str(h+1)]
        block["rejections"] = dict(
            overall=score._rejections(flags[h], all_mask),
            **{name: score._rejections(flags[h], mask)
               for name, (mask, _) in groups.items()},
        )
    summary_s = perf_counter()-t3
    return dict(summary=summary, forecasts=forecasts, states=states, xys=xys,
                flags=flags, timing=dict(rollout_s=rollout_s, real_encode_s=real_s,
                                         decode_s=decode_s, summary_s=summary_s))


@torch.inference_mode()
def baselines_record(model, probe, base_case, observed):
    """Exact copy of motion_v716_score.baselines plus raw coordinates."""
    energy = readout.template_energy(probe)
    real_xy = []
    for h in range(score.RULES["horizon"]):
        z = model.encode_frame(base_case["future_frames"][:, h])
        xy, _ = score._decode(z, probe, energy)
        real_xy.append(xy)
    pixel_prev = v1.pixel_position((observed[:, 4] > .5).float()).double()
    pixel_cur = v1.pixel_position((observed[:, 5] > .5).float()).double()
    pixel = [pixel_cur+(h+1)*(pixel_cur-pixel_prev) for h in range(score.RULES["horizon"])]
    analytic = [base_case["center"]+h*base_case["velocity"]
                for h in range(1, score.RULES["horizon"]+1)]
    static = [base_case["center"].clone() for _ in range(score.RULES["horizon"])]
    none8 = [None]*score.RULES["horizon"]
    out = dict(
        analytic=score.summarize_steps(base_case, analytic, none8, none8),
        real=score.summarize_steps(base_case, real_xy, none8, none8, start_from_truth=True),
        pixel=score.summarize_steps(base_case, pixel, none8, none8),
        static=score.summarize_steps(base_case, static, none8, none8),
    )
    return out, dict(analytic=_raw_points(base_case, analytic),
                     real=_raw_points(base_case, real_xy),
                     pixel=_raw_points(base_case, pixel),
                     static=_raw_points(base_case, static))


@torch.inference_mode()
def _condition_record(model, probe, base_case, observed, reference_states=None,
                      compute_propagation=False, clear_pair=None):
    start = perf_counter()
    result = rollout_and_record(model, probe, base_case, observed,
                                reference_states=reference_states)
    wall = perf_counter()-start
    out = dict(metrics=result["summary"], wall_s=wall, windows=base_case["n"])
    prop = None
    if compute_propagation:
        require(clear_pair is not None, "missing clear pair")
        t0 = perf_counter()
        cf, cs = clear_pair
        prop = score.propagation(model, base_case, cf, cs,
                                 result["forecasts"], result["states"])
        out["propagation"] = prop
    raw = _raw_condition(base_case, result)
    return out, result, raw, prop


@torch.inference_mode()
def evaluate_main_recorded(model, probe, base_case):
    start = perf_counter()
    t0 = perf_counter()
    clear_obs, clear_stats = score.observed_history(base_case, "clear")
    noisy_obs, noisy_stats = score.observed_history(
        base_case, "positive", score.RULES["noise_scale"], base_case["noise_seed"])
    build_obs_s = perf_counter()-t0
    clear, clear_res, clear_raw, _ = _condition_record(model, probe, base_case, clear_obs)
    noisy, noisy_res, noisy_raw, _ = _condition_record(
        model, probe, base_case, noisy_obs,
        reference_states=clear_res["states"], compute_propagation=True,
        clear_pair=(clear_res["forecasts"], clear_res["states"]))
    t1 = perf_counter()
    base_clear, base_clear_raw = baselines_record(model, probe, base_case, clear_obs)
    base_noisy, base_noisy_raw = baselines_record(model, probe, base_case, noisy_obs)
    baselines_s = perf_counter()-t1
    main = dict(
        clear=clear["metrics"], noisy=noisy["metrics"],
        propagation=noisy["propagation"],
        baselines=dict(clear=base_clear, noisy=base_noisy),
        noise_stats=dict(clear=clear_stats, noisy=noisy_stats),
        cost=dict(main_wall_s=perf_counter()-start,
                  rollout_wall_s=clear["wall_s"]+noisy["wall_s"],
                  windows=base_case["n"], pairs=base_case["n"]//2),
    )
    raw = dict(
        clear=clear_raw, noisy=noisy_raw,
        baselines=dict(clear=base_clear_raw, noisy=base_noisy_raw),
    )
    timing = dict(build_observed_s=build_obs_s, baselines_s=baselines_s,
                  clear_wall_s=clear["wall_s"], noisy_wall_s=noisy["wall_s"],
                  clear_timing=clear_res["timing"], noisy_timing=noisy_res["timing"],
                  total_s=perf_counter()-start)
    return main, raw, timing


@torch.inference_mode()
def evaluate_exploratory_recorded(model, probe, base_case, diagonal_paths=None):
    out, raw = {}, {}
    timing = {}
    start = perf_counter()
    reference = None
    require(score.RULES["exploratory_levels"][0] == 0, "clean reference must run first")
    for scale in score.RULES["exploratory_levels"]:
        name = f"positive_{scale:.2f}"
        obs, stats = score.observed_history(
            base_case, "positive" if scale else "clear", scale,
            base_case["noise_seed"]+int(round(scale*1000)))
        summary, result, condition_raw, _ = _condition_record(
            model, probe, base_case, obs, reference)
        if scale == 0:
            reference = result["states"]
        del result
        out[name] = dict(metrics=summary["metrics"], noise_stats=stats)
        raw[name] = condition_raw
        timing[name] = summary["wall_s"]
    for kind in ("zero_mean", "six_frame_independent", "fixed_background"):
        name = f"{kind}_{score.RULES['noise_scale']:.2f}"
        obs, stats = score.observed_history(
            base_case, kind, score.RULES["noise_scale"],
            base_case["noise_seed"]+17)
        summary, _, condition_raw, _ = _condition_record(
            model, probe, base_case, obs, reference)
        out[name] = dict(metrics=summary["metrics"], noise_stats=stats)
        raw[name] = condition_raw
        timing[name] = summary["wall_s"]
    if diagonal_paths is None:
        diagonal_paths = data.diagonal_paths()
    diagonal = score.make_base(diagonal_paths, base_case["noise_seed"]+29)
    reference = None
    for kind, scale in (("clear", 0.), ("positive", score.RULES["noise_scale"])):
        name = "diagonal_"+("clear" if kind == "clear" else f"positive_{scale:.2f}")
        obs, stats = score.observed_history(
            diagonal, kind, scale, diagonal["noise_seed"])
        summary, result, condition_raw, _ = _condition_record(
            model, probe, diagonal, obs, reference)
        if kind == "clear":
            reference = result["states"]
        out[name] = dict(metrics=summary["metrics"], noise_stats=stats)
        raw[name] = condition_raw
        timing[name] = summary["wall_s"]
    wall = perf_counter()-start
    out["wall_s"] = wall
    timing["wall_s"] = wall
    return out, raw, timing


def _raw_compare(cpu: dict, gpu: dict, path: str = "") -> dict:
    require(cpu["n"] == gpu["n"], "raw question count mismatch "+path)
    require(torch.equal(cpu["targets"], gpu["targets"]), "raw targets mismatch "+path)
    valid_diff = int((cpu["valid"] != gpu["valid"]).sum())
    hit_diff = int((cpu["hits"] != gpu["hits"]).sum())
    pair_diff = int((cpu["pairs"] != gpu["pairs"]).sum())
    flag_diff = 0
    missing_pattern = 0
    for key in sorted(set(cpu["flags"]) | set(gpu["flags"])):
        require(key in cpu["flags"] and key in gpu["flags"], "rejection inventory "+path)
        diff = int((cpu["flags"][key] != gpu["flags"][key]).sum())
        flag_diff += diff
        if key.startswith("reject_"):
            both_invalid = ~cpu["valid"] & ~gpu["valid"]
            missing_pattern += int(((cpu["flags"][key] != gpu["flags"][key]) & both_invalid).sum())
    both_valid = cpu["valid"] & gpu["valid"]
    coordinate_mismatch = 0
    max_abs = 0.
    max_rel = 0.
    finite_mismatch = 0
    if bool(both_valid.any()):
        a, b = cpu["xys"][both_valid], gpu["xys"][both_valid]
        fin = torch.isfinite(a) & torch.isfinite(b)
        finite_mismatch = int((torch.isfinite(a) != torch.isfinite(b)).sum())
        if bool(fin.any()):
            diff = (a[fin]-b[fin]).abs()
            max_abs = float(diff.max())
            denom = torch.maximum(a[fin].abs(), b[fin].abs())
            rel = torch.where(denom > 0, diff/denom, torch.zeros_like(diff))
            max_rel = float(rel.max())
            coordinate_mismatch = int((diff > ATOL+RTOL*a[fin].abs()).sum())
    peak_max_abs = 0.
    peak_mismatch = 0
    if "peaks" in cpu and "peaks" in gpu:
        fin = torch.isfinite(cpu["peaks"]) & torch.isfinite(gpu["peaks"])
        finite_mismatch += int((torch.isfinite(cpu["peaks"]) != torch.isfinite(gpu["peaks"])).sum())
        if bool(fin.any()):
            d = (cpu["peaks"][fin]-gpu["peaks"][fin]).abs()
            peak_max_abs = float(d.max())
            peak_mismatch = int((d > ATOL+RTOL*cpu["peaks"][fin].abs()).sum())
    # Decision margin is diagnostic only; never used for hits or gates.
    valid_peaks = cpu["peaks"][cpu["valid"] & torch.isfinite(cpu["peaks"])] \
        if "peaks" in cpu else torch.empty(0)
    min_peak_to_zero = float(valid_peaks.abs().min()) if len(valid_peaks) else None
    dist = (cpu["xys"]-cpu["targets"]).norm(dim=-1)
    dvalid = dist[cpu["valid"] & torch.isfinite(dist)]
    min_radius_margin = (float((dvalid-score.RULES["radius_m"]).abs().min())
                         if len(dvalid) else None)
    return dict(path=path, valid_diff=valid_diff, hit_diff=hit_diff, pair_diff=pair_diff,
                rejection_diff=flag_diff, missing_pattern_diff=missing_pattern,
                coordinate_mismatch=coordinate_mismatch, finite_mismatch=finite_mismatch,
                peak_mismatch=peak_mismatch, max_abs_diff=max_abs,
                max_rel_diff=max_rel, peak_max_abs_diff=peak_max_abs,
                min_abs_valid_peak=min_peak_to_zero,
                min_hit_radius_margin_m=min_radius_margin)


def _raw_points_compare(cpu: dict, gpu: dict, path: str) -> dict:
    require(cpu["n"] == gpu["n"], "baseline question count "+path)
    require(torch.equal(cpu["targets"], gpu["targets"]), "baseline targets "+path)
    valid_diff = int((cpu["valid"] != gpu["valid"]).sum())
    hit_diff = int((cpu["hits"] != gpu["hits"]).sum())
    pair_diff = int((cpu["pairs"] != gpu["pairs"]).sum())
    both = cpu["valid"] & gpu["valid"]
    coordinate_mismatch = 0
    max_abs = 0.
    max_rel = 0.
    finite_mismatch = 0
    if bool(both.any()):
        a, b = cpu["xys"][both], gpu["xys"][both]
        fin = torch.isfinite(a) & torch.isfinite(b)
        finite_mismatch = int((torch.isfinite(a) != torch.isfinite(b)).sum())
        if bool(fin.any()):
            diff = (a[fin]-b[fin]).abs()
            max_abs = float(diff.max())
            denom = torch.maximum(a[fin].abs(), b[fin].abs())
            rel = torch.where(denom > 0, diff/denom, torch.zeros_like(diff))
            max_rel = float(rel.max())
            coordinate_mismatch = int((diff > ATOL+RTOL*a[fin].abs()).sum())
    return dict(path=path, valid_diff=valid_diff, hit_diff=hit_diff, pair_diff=pair_diff,
                coordinate_mismatch=coordinate_mismatch, finite_mismatch=finite_mismatch,
                max_abs_diff=max_abs, max_rel_diff=max_rel)


def compare_raw_runs(cpu_run: dict, gpu_run: dict) -> dict:
    """Compare every unaggregated question, baseline and exploratory condition."""
    require(cpu_run["seed"] == gpu_run["seed"] and cpu_run["arm"] == gpu_run["arm"],
            "raw run identity mismatch")
    rows = []
    for cond in ("clear", "noisy"):
        rows.append(_raw_compare(cpu_run["main"][cond], gpu_run["main"][cond],
                                 f"main/{cond}"))
    for cond in ("clear", "noisy"):
        for name in ("analytic", "real", "pixel", "static"):
            rows.append(_raw_points_compare(
                cpu_run["main"]["baselines"][cond][name],
                gpu_run["main"]["baselines"][cond][name],
                f"baselines/{cond}/{name}"))
    require(set(cpu_run["exploratory"]) == set(gpu_run["exploratory"]),
            "exploratory raw inventory")
    for name in sorted(cpu_run["exploratory"]):
        rows.append(_raw_compare(cpu_run["exploratory"][name],
                                 gpu_run["exploratory"][name],
                                 f"exploratory/{name}"))
    discrete_keys = ("valid_diff", "hit_diff", "pair_diff", "rejection_diff",
                     "missing_pattern_diff", "coordinate_mismatch", "finite_mismatch",
                     "peak_mismatch")
    discrete = sum(sum(r.get(k, 0) for k in discrete_keys) for r in rows)
    first = next((r["path"] for r in rows
                  if any(r.get(k, 0) for k in discrete_keys)), None)
    return dict(ok=discrete == 0, discrete_differences=discrete,
                first_divergence=first, per_condition=rows,
                max_abs_diff=max((r["max_abs_diff"] for r in rows), default=0.),
                max_rel_diff=max((r["max_rel_diff"] for r in rows), default=0.),
                finite_mismatch=sum(r.get("finite_mismatch", 0) for r in rows))


def _is_number(value) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool)


def compare_summary_values(cpu: Any, gpu: Any, path: str = "", key: str = "") -> dict:
    """Recursively compare aggregate summaries; timing fields are excluded."""
    diffs, max_abs, max_rel, nonfinite = [], 0., 0., 0

    def walk(a, b, where, name):
        nonlocal max_abs, max_rel, nonfinite
        if name in IGNORE_SUMMARY_KEYS:
            return
        if isinstance(a, dict) and isinstance(b, dict):
            if set(a) != set(b):
                diffs.append(where+":keys")
                return
            for k in sorted(a):
                walk(a[k], b[k], where+"/"+str(k), str(k))
            return
        if isinstance(a, list) and isinstance(b, list):
            if len(a) != len(b):
                diffs.append(where+":length")
                return
            for i, (x, y) in enumerate(zip(a, b, strict=True)):
                walk(x, y, f"{where}/{i}", name)
            return
        if a is None or b is None:
            if a is not b:
                diffs.append(where)
            return
        if isinstance(a, bool) or isinstance(b, bool) or not _is_number(a) or not _is_number(b):
            if a != b:
                diffs.append(where)
            return
        if isinstance(a, int) and isinstance(b, int):
            if a != b:
                diffs.append(where)
            return
        # Discrete rates/counters must match exactly; floating diagnostics use tolerance.
        if name in EXACT_SUMMARY_KEYS:
            if a != b:
                diffs.append(where)
            return
        if not (math.isfinite(a) and math.isfinite(b)):
            if math.isnan(a) != math.isnan(b) or math.isinf(a) != math.isinf(b):
                nonfinite += 1
                diffs.append(where)
            return
        d = abs(a-b)
        max_abs = max(max_abs, d)
        r = d/max(abs(a), abs(b)) if max(abs(a), abs(b)) else 0.
        max_rel = max(max_rel, r)
        if d > ATOL+RTOL*abs(a):
            diffs.append(where)

    walk(cpu, gpu, path, key)
    return dict(ok=not diffs, differences=diffs, max_abs_diff=max_abs,
                max_rel_diff=max_rel, nonfinite_mismatches=nonfinite)


def _close(a, b) -> bool:
    return abs(a-b) <= ATOL+RTOL*abs(a)


def _check_metrics_from_raw(raw: dict, metrics: dict, path: str) -> list[str]:
    """Recompute core aggregates directly from unaggregated question records."""
    errors = []
    n = raw["n"]
    for h in range(score.RULES["horizon"]):
        block = metrics[str(h+1)]
        valid, hits, pairs = raw["valid"][h], raw["hits"][h], raw["pairs"][h]
        rows = int(n)
        exp = dict(
            n=rows,
            coverage=float(valid.sum())/rows,
            hit_rate=float(hits.sum())/rows,
            double_rate=float(pairs.sum())/len(pairs),
            double_count=int(pairs.sum()), n_pairs=len(pairs),
        )
        for key, value in exp.items():
            if block.get(key) != value:
                errors.append(f"{path}/{key}")
        # rejections: every rejection reason must equal raw flag counts
        group_items = [("overall", torch.ones(n, dtype=torch.bool)),
                       *raw.get("groups", {}).items()]
        for group_name, group_mask in group_items:
            expected = {}
            for key, value in raw["flags"].items():
                expected[key] = int((value[h] & group_mask).sum())
            actual = block.get("rejections", {}).get(group_name)
            if actual != expected:
                errors.append(f"{path}/rejections/{group_name}")
        for group_name, group_mask in raw.get("groups", {}).items():
            group_summary = block.get("by_speed", {}).get(group_name)
            if group_summary is None:
                errors.append(f"{path}/by_speed/{group_name}/missing")
                continue
            if group_summary["n"] != int(group_mask.sum()):
                errors.append(f"{path}/by_speed/{group_name}/n")
            if group_summary["coverage"] != float((valid & group_mask).sum())/int(group_mask.sum()):
                errors.append(f"{path}/by_speed/{group_name}/coverage")
            if group_summary["hit_rate"] != float((hits & group_mask).sum())/int(group_mask.sum()):
                errors.append(f"{path}/by_speed/{group_name}/hit_rate")
        full = bool(valid.all())
        err = (raw["xys"][h]-raw["targets"][h]).norm(dim=1)
        if full:
            if block["mae_m"] is None or not _close(block["mae_m"], float(err.mean())):
                errors.append(f"{path}/mae_m")
            if block["p95_m"] is None or not _close(block["p95_m"], float(err.quantile(.95))):
                errors.append(f"{path}/p95_m")
        elif block["mae_m"] is not None or block["p95_m"] is not None:
            errors.append(f"{path}/formal_null")
    return errors


def aggregation_check_run(result: dict, raw: dict) -> dict:
    errors = []
    for condition in ("clear", "noisy"):
        errors += _check_metrics_from_raw(
            raw["main"][condition], result["main"][condition], f"main/{condition}")
        for name in ("analytic", "real", "pixel", "static"):
            r = raw["main"]["baselines"][condition][name]
            m = result["main"]["baselines"][condition][name]
            for h in range(score.RULES["horizon"]):
                block = m[str(h+1)]
                if block["n"] != r["n"] or block["coverage"] != float(r["valid"][h].sum())/r["n"]:
                    errors.append(f"baselines/{condition}/{name}/{h+1}/coverage")
                if block["hit_rate"] != float(r["hits"][h].sum())/r["n"]:
                    errors.append(f"baselines/{condition}/{name}/{h+1}/hit_rate")
                if block["double_rate"] != float(r["pairs"][h].sum())/len(r["pairs"][h]):
                    errors.append(f"baselines/{condition}/{name}/{h+1}/double")
                full = bool(r["valid"][h].all())
                err = (r["xys"][h]-r["targets"][h]).norm(dim=1)
                if full:
                    if block["mae_m"] is None or not _close(block["mae_m"], float(err.mean())):
                        errors.append(f"baselines/{condition}/{name}/{h+1}/mae")
                elif block["mae_m"] is not None:
                    errors.append(f"baselines/{condition}/{name}/{h+1}/null")
    for name in sorted(raw["exploratory"]):
        errors += _check_metrics_from_raw(
            raw["exploratory"][name], result["exploratory"][name]["metrics"],
            f"exploratory/{name}")
    return dict(ok=not errors, errors=errors)


def _score_summary(noisy_double=None, clear_double=None, speed_hit=None,
                   coverage=None, noisy_hit=None):
    noisy_double = .5 if noisy_double is None else noisy_double
    clear_double = .5 if clear_double is None else clear_double
    speed_hit = .8 if speed_hit is None else speed_hit
    coverage = 1. if coverage is None else coverage
    out = {"clear": {}, "noisy": {}}
    for condition in ("clear", "noisy"):
        for step in range(1, 9):
            out[condition][str(step)] = dict(
                hit_rate=speed_hit, double_rate=(
                    clear_double if condition == "clear" else noisy_double),
                coverage=coverage,
                by_speed=dict(slow=dict(hit_rate=speed_hit),
                              fast=dict(hit_rate=speed_hit)))
    return out


def _arms_summary(a_summary, b_summary):
    return {"A": {"main": a_summary}, "B": {"main": b_summary}}


def boundary_checks() -> dict:
    """Public synthetic boundary injections; never uses formal data or gates changes."""
    checks = {}
    z = torch.zeros(1, 16, 32, 32)
    bg = torch.zeros(1, 12, 32, 32)
    bank = torch.zeros(16, 12, 5, 5)
    base_energy = torch.ones(1, 16, 32, 32)
    def decode_energy(energy):
        return readout.decode(z, (bg, bank), energy)
    # Negative, zero, near-zero, tie, out-of-range and non-finite score maps.
    cases = {}
    e = base_energy.clone(); e[0, 0, 8, 8] = .5
    cases["negative"] = (e, dict(reject_nonpositive=True, reject_tie=False))
    e = base_energy.clone(); e[0, 0, 8, 8] = 0.
    cases["zero"] = (e, dict(reject_nonpositive=True))
    e = base_energy.clone(); e[0, 0, 8, 8] = -1e-6
    cases["near_zero"] = (e, dict(reject_nonpositive=False, reject_tie=False))
    e = -base_energy.clone()
    cases["tie"] = (e, dict(reject_tie=True, reject_nonpositive=False))
    e = base_energy.clone(); e[0, 0, 0, 0] = -2.
    cases["outside"] = (e, dict(reject_outside=True, reject_nonpositive=False))
    decode_ok = True
    for name, (energy, expected) in cases.items():
        _, flags = decode_energy(energy)
        for key, value in expected.items():
            decode_ok &= bool(flags[key].all()) == value
            decode_ok &= bool(flags[key].any()) == value
        if name in ("negative", "zero"):
            decode_ok &= bool(flags["reject_nonpositive"].all())
        if name == "near_zero":
            decode_ok &= not bool(flags["reject_nonpositive"].any())
    checks["decode_boundaries"] = bool(decode_ok)
    e = base_energy.clone(); e[0, 0, 8, 8] = float("nan")
    try:
        score._decode(z, (bg, bank), e)
    except ValueError as exc:
        checks["nonfinite_stops"] = "nonfinite score" in str(exc)
    else:
        checks["nonfinite_stops"] = False
    checks["hit_radius"] = (
        bool(old.hit(torch.tensor([[.25, 0.]]), torch.tensor([[0., 0.]])).item())
        and bool(old.hit(torch.tensor([[.249999, 0.]]), torch.tensor([[0., 0.]])).item())
        and not bool(old.hit(torch.tensor([[.250001, 0.]]), torch.tensor([[0., 0.]])).item())
    )
    # Gate thresholds at 300 pairs / 600 questions; exact counts avoid float fuzz.
    def gate_checks(noisy_gain=15, clear_loss=6, speed_loss=6, coverage_count=571,
                    coverage_loss=6):
        a = _score_summary()
        b = _score_summary(noisy_double=.5+noisy_gain/300,
                           clear_double=.5-clear_loss/300,
                           speed_hit=.8-speed_loss/300,
                           coverage=coverage_count/600)
        # Set A coverage to B+loss/600, capped at 1, without altering B's minimum.
        a = _score_summary(coverage=min(1., (coverage_count+coverage_loss)/600))
        row = score.compare_seed(1, _arms_summary(a, b))
        return row["checks"]
    net = {str(v): gate_checks(noisy_gain=v)["noisy_h6_double_gain"]
           for v in BOUNDARY["net_gains"]}
    losses = {str(v): gate_checks(clear_loss=v)["clear_h6_double_drop"]
              for v in BOUNDARY["control_losses"]}
    speed = {str(v): gate_checks(speed_loss=v)["hit_drop_clear_slow_h6"]
             for v in BOUNDARY["control_losses"]}
    coverage = {str(v): gate_checks(coverage_count=v)
                ["coverage_clear_h6"] for v in BOUNDARY["coverages"]}
    covdrop = {str(v): gate_checks(coverage_loss=v)["coverage_clear_h6"]
               for v in BOUNDARY["coverage_drops"]}
    checks["net_gain_14_15_16"] = (
        not net["14"] and net["15"] and net["16"])
    checks["control_loss_5_6_7"] = (
        losses["5"] and losses["6"] and not losses["7"])
    checks["speed_loss_5_6_7"] = (
        speed["5"] and speed["6"] and not speed["7"])
    checks["coverage_569_570_571"] = (
        not coverage["569"] and coverage["570"] and coverage["571"])
    checks["coverage_drop_5_6_7"] = (
        covdrop["5"] and covdrop["6"] and not covdrop["7"])
    rows = [dict(seed=s, supports=s <= 4) for s in range(1, 6)]
    checks["verdict_4_of_5"] = score.verdict(rows)["passed"]
    rows = [dict(seed=s, supports=s <= 3) for s in range(1, 6)]
    checks["verdict_3_of_5"] = not score.verdict(rows)["passed"]
    return dict(checks=checks, all_passed=all(checks.values()),
                values=dict(net=net, control_losses=losses, speed_losses=speed,
                            coverages=coverage, coverage_drops=covdrop))


def _host_peak_rss_kb() -> int | None:
    try:
        for line in Path("/proc/self/status").read_text().splitlines():
            if line.startswith("VmHWM:"):
                return int(line.split()[1])
    except OSError:
        pass
    return None


def score_fixture(fixture_root: Path, pin: str, device: str, profile: str,
                  out_dir: Path) -> dict:
    """Child-process public scoring on one device; writes result.json and raw.pt."""
    require(device in ("cpu", "cuda"), "bad device")
    require(profile in PROFILES, "unknown profile")
    require(isinstance(out_dir, Path) and not out_dir.exists() and not out_dir.is_symlink(),
            "use a new child output directory")
    start = perf_counter()
    env = engine.configure(device)
    if device == "cuda":
        require(torch.cuda.is_available(), "CUDA unavailable; no CPU fallback")
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()
    t0 = perf_counter()
    fixture = load_fixture(fixture_root, pin)
    loading_s = perf_counter()-t0
    if profile == "public":
        paths = public_paths(profile)
        require(data.hashes(paths) == fixture["manifest"]["evaluation"]["path_hashes"],
                "public evaluation paths digest mismatch")
    t1 = perf_counter()
    base_case = public_base(profile)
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
            model = CpuTimingProxy(cpu_model) if device == "cpu" else \
                CudaRolloutProxy(cpu_model, TRANSFER_BATCH)
            if device == "cuda":
                torch.cuda.synchronize()
                e0 = torch.cuda.Event(enable_timing=True)
                e1 = torch.cuda.Event(enable_timing=True)
                e0.record()
            m0 = perf_counter()
            main, main_raw, main_timing = evaluate_main_recorded(model, probe, base_case)
            main_wall = perf_counter()-m0
            if device == "cuda":
                e1.record(); torch.cuda.synchronize()
                main_cuda_event = e0.elapsed_time(e1)/1000
            else:
                main_cuda_event = None
            if device == "cuda":
                e0 = torch.cuda.Event(enable_timing=True); e1 = torch.cuda.Event(enable_timing=True)
                e0.record()
            e0t = perf_counter()
            exploratory, exp_raw, exp_timing = evaluate_exploratory_recorded(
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
            agg = aggregation_check_run(arms_out[arm], raw_run)
            aggregation[f"{seed}-{arm}"] = agg
            timings[f"{seed}-{arm}"] = dict(
                loading_s=loading_s, inputs_s=inputs_s,
                main_wall_s=main_wall, exploratory_wall_s=exp_wall,
                main_timing=main_timing, exploratory_timing=exp_timing,
                model_stats=dict(model.stats), cuda_event_main_s=main_cuda_event,
                cuda_event_exploratory_s=exp_cuda_event,
                total_model_wall_s=main_wall+exp_wall)
            del model
        comparison = score.compare_seed(seed, arms_out)
        seeds_out[str(seed)] = dict(seed=seed, arms=arms_out, comparison=comparison)
    rows = [seeds_out[str(s)]["comparison"] for s in seeds]
    verdict = (score.verdict(rows) if tuple(seeds) == tuple(SEEDS)
               else dict(passed=None, reason="profile_not_five_seeds",
                         supporting_seeds=[r["seed"] for r in rows if r["supports"]]))
    checklist = dict(
        rules=score.RULES, items=list(score.CHECKLIST),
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
        version=VERSION, commit=protocol()["commit"], fixture_pin=pin,
        device=device, profile=profile, environment=env,
        platform=dict(python=platform.python_version(), system=platform.platform(),
                      machine=platform.machine(), cpu_count=os.cpu_count()),
        peak_allocated_bytes=peak_alloc, peak_reserved_bytes=peak_res,
        device_total_bytes=total_mem, host_peak_rss_kb=_host_peak_rss_kb(),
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
                raw_sha256=_file_digest(out_dir/"raw.pt"),
                result_sha256=_file_digest(out_dir/"result.json"))


def _run_child(fixture_root: Path, pin: str, device: str, profile: str,
               out_dir: Path, log_dir: Path, label: str) -> dict:
    log_dir.mkdir(parents=True, exist_ok=True)
    stdout = log_dir/f"{label}.out"
    stderr = log_dir/f"{label}.err"
    cmd = [sys.executable, "-B", "-m", "experiments.motion_v7161_bench", "_child",
           "--fixture", str(fixture_root), "--pin", pin, "--device", device,
           "--profile", profile, "--out", str(out_dir)]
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


def _load_raw(path: str) -> dict:
    return torch.load(Path(path), map_location="cpu", weights_only=True)


def _compare_runs(cpu: dict, gpu: dict, compare_raw: bool = True) -> dict:
    summary_diffs = []
    for seed_key in sorted(cpu["result"]["seeds"]):
        ca = cpu["result"]["seeds"][seed_key]["arms"]
        ga = gpu["result"]["seeds"][seed_key]["arms"]
        for arm in sorted(ca):
            d = compare_summary_values(ca[arm], ga[arm],
                                       f"seed{seed_key}/{arm}")
            if not d["ok"]:
                summary_diffs.append(dict(arm=arm, seed=seed_key, **d))
        dc = compare_summary_values(
            cpu["result"]["seeds"][seed_key]["comparison"],
            gpu["result"]["seeds"][seed_key]["comparison"],
            f"seed{seed_key}/comparison")
        if not dc["ok"]:
            summary_diffs.append(dict(arm="comparison", seed=seed_key, **dc))
    dcl = compare_summary_values(cpu["result"]["checklist"],
                                 gpu["result"]["checklist"], "checklist")
    if not dcl["ok"]:
        summary_diffs.append(dict(arm="checklist", seed=None, **dcl))
    raw_diffs = []
    raw_summary = dict(ok=True, discrete_differences=0, first_divergence=None,
                       per_condition=[], max_abs_diff=0., max_rel_diff=0.)
    if compare_raw:
        cpu_raw = _load_raw(cpu["raw_path"])
        gpu_raw = _load_raw(gpu["raw_path"])
        require(set(cpu_raw) == set(gpu_raw), "raw run keys mismatch")
        total_discrete = 0
        per_condition = []
        first = None
        max_abs = max_rel = 0.
        for key in sorted(cpu_raw):
            c = compare_raw_runs(cpu_raw[key], gpu_raw[key])
            total_discrete += c["discrete_differences"]
            max_abs = max(max_abs, c["max_abs_diff"])
            max_rel = max(max_rel, c["max_rel_diff"])
            if first is None and c["first_divergence"]:
                first = key+"/"+c["first_divergence"]
            per_condition.extend(dict(run=key, **row) for row in c["per_condition"])
            raw_diffs.append(dict(run=key, ok=c["ok"],
                                  discrete=c["discrete_differences"],
                                  first=c["first_divergence"]))
        raw_summary = dict(ok=total_discrete == 0,
                           discrete_differences=total_discrete,
                           first_divergence=first, per_condition=per_condition,
                           max_abs_diff=max_abs, max_rel_diff=max_rel)
    return dict(ok=not summary_diffs and raw_summary["ok"],
                summary_ok=not summary_diffs, summary_differences=summary_diffs,
                raw=raw_summary, raw_runs=raw_diffs)


def _environment_snapshot() -> dict:
    """Portable environment lock recorded before the first scoring process."""
    info = dict(platform=platform.platform(), python=platform.python_version(),
                machine=platform.machine(), cpu_count=os.cpu_count(),
                torch=str(torch.__version__), cuda_version=torch.version.cuda)
    try:
        raw = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=name,driver_version,memory.total",
             "--format=csv,noheader"], text=True, timeout=5).strip().splitlines()
        info["gpu"] = raw[0] if raw else None
    except (OSError, subprocess.SubprocessError):
        info["gpu"] = None
    return info


def _median(values: list[float]) -> float:
    require(values, "empty timing list")
    s = sorted(values)
    return s[len(s)//2] if len(s) % 2 else (s[len(s)//2-1]+s[len(s)//2])/2


def natural_adequacy(result: dict) -> dict:
    """Check that natural public samples exercise hit, miss, double and reject."""
    conditions = ("clear", "noisy")
    counts = {c: dict(total=0, valid=0, hits=0, misses=0,
                      double_pairs=0, rejections=0) for c in conditions}
    for seed_row in result.get("seeds", {}).values():
        for arm_name in ("A", "B"):
            arm = seed_row.get("arms", {}).get(arm_name)
            if arm is None:
                continue
            for cond in conditions:
                metrics = arm["main"][cond]
                for h in range(1, score.RULES["horizon"]+1):
                    block = metrics[str(h)]
                    n = int(block["n"])
                    valid = max(0, min(n, int(round(block["coverage"]*n))))
                    hits = max(0, min(valid, int(round(block["hit_rate"]*n))))
                    row = counts[cond]
                    row["total"] += n
                    row["valid"] += valid
                    row["hits"] += hits
                    row["misses"] += valid-hits
                    row["double_pairs"] += int(block["double_count"])
                    row["rejections"] += n-valid
    checks = {}
    for key, threshold in (("hits", ADEQUACY["min_hits"]),
                           ("misses", ADEQUACY["min_misses"]),
                           ("double_pairs", ADEQUACY["min_double_pairs"]),
                           ("rejections", ADEQUACY["min_rejections"])):
        checks[key] = sum(counts[c][key] for c in conditions) >= threshold
        if ADEQUACY["per_main_condition"]:
            checks[key+"_clear"] = counts["clear"][key] >= threshold
            checks[key+"_noisy"] = counts["noisy"][key] >= threshold
    return dict(checks=checks, all_passed=all(checks.values()),
                counts=counts, thresholds=dict(ADEQUACY))


def promotion_decision(profile: str, profile_meta: dict, correctness_ok: bool,
                       boundary_ok: bool, adequacy: dict, pairs: list,
                       resources: dict, smoke_ok: bool, warmups: dict) -> dict:
    """Only a complete official public three-round run may receive promotion."""
    official = (
        profile == "public"
        and profile_meta.get("paths") == PROMOTION["required_paths"]
        and tuple(profile_meta.get("seeds", ())) == tuple(SEEDS)
        and tuple(profile_meta.get("arms", ())) == ("A", "B")
        and isinstance(pairs, list) and len(pairs) == PROMOTION["required_rounds"]
        and all("cpu_wall_s" in p and "gpu_wall_s" in p and p["gpu_wall_s"] > 0
                for p in pairs)
        and bool(smoke_ok) and set(warmups) == {"cpu", "cuda"}
    )
    if not official:
        prerequisite_reasons = ["incomplete_or_non_public_profile"]
        return dict(eligible=False, suggested=False,
                    reasons=prerequisite_reasons,
                    prerequisite_reasons=prerequisite_reasons,
                    performance_reasons=[], rules=PROMOTION)
    prerequisite_reasons = []
    if not correctness_ok:
        prerequisite_reasons.append("correctness_or_environment")
    if not boundary_ok:
        prerequisite_reasons.append("boundary")
    if not (isinstance(adequacy, dict) and adequacy.get("all_passed")):
        prerequisite_reasons.append("natural_adequacy")
    eligible = not prerequisite_reasons
    performance_reasons = []
    speedups = [p["cpu_wall_s"]/p["gpu_wall_s"] for p in pairs]
    all_faster = all(p["gpu_wall_s"] < p["cpu_wall_s"] for p in pairs)
    med = _median(speedups)
    vram = resources.get("vram_fraction")
    if not all_faster:
        performance_reasons.append("not_all_pairs_gpu_faster")
    if med < PROMOTION["min_speedup"]:
        performance_reasons.append("median_speedup_below_threshold")
    if vram is None or vram > PROMOTION["max_vram_fraction"]:
        performance_reasons.append("vram_above_threshold")
    suggested = eligible and not performance_reasons
    return dict(eligible=eligible, suggested=suggested,
                reasons=prerequisite_reasons+performance_reasons,
                prerequisite_reasons=prerequisite_reasons,
                performance_reasons=performance_reasons,
                rules=PROMOTION, median_speedup=med,
                all_pairs_gpu_faster=all_faster, vram_fraction=vram,
                natural_adequacy_ok=bool(adequacy.get("all_passed"))
                if isinstance(adequacy, dict) else False)


def _pair_timed_runs(timed: list[dict]) -> list[dict]:
    """Pair the three alternating rounds by their explicit round id, not list order."""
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


def _condition_diff_counts(comparison: dict) -> dict:
    counts = {}
    first = {}
    for row in comparison["raw"].get("per_condition", []):
        path = row["path"]
        for key in ("valid_diff", "hit_diff", "pair_diff", "rejection_diff",
                    "missing_pattern_diff", "coordinate_mismatch",
                    "finite_mismatch", "peak_mismatch"):
            val = row.get(key, 0)
            if val:
                counts[path] = counts.get(path, 0) + val
                first.setdefault(path, key)
    return counts


def _write_locked(path: Path, obj: Any) -> str:
    _save(path, obj)
    path.chmod(0o400)
    return _file_digest(path)


def _write_pin(path: Path, digest: str) -> None:
    with path.open("x", encoding="utf-8") as stream:
        stream.write(digest+"\n")
    path.chmod(0o400)


def benchmark(fixture_root: Path, fixture_pin: str, root: Path, profile: str = "public",
              execute_public: bool = False, smoke_first: bool = True) -> dict:
    """Outer entry: lock plan, warm up, smoke-check, run three alternating pairs."""
    require(execute_public, "public benchmark requires --execute-public")
    require(profile in PROFILES, "unknown profile")
    require(isinstance(root, Path) and not root.exists() and not root.is_symlink()
            and root.parent.is_dir() and not root.resolve().is_relative_to(REPO),
            "use a new benchmark directory outside the repository")
    fixture = load_fixture(fixture_root, fixture_pin)  # verify before writing plan
    current = protocol()
    require(fixture["manifest"]["train"]["updates"] ==
            current["fixture"]["fixture_updates"], "official fixture budget required")
    require(fixture["manifest"]["train"]["model"] ==
            current["fixture"]["model"], "official fixture model required")
    paths = public_paths(profile)
    input_hashes = (fixture["manifest"]["evaluation"]["path_hashes"]
                    if profile == "public" else data.hashes(paths))
    plan = dict(protocol=protocol(), fixture_pin=fixture_pin, profile=profile,
                fixture_manifest=fixture["manifest"],
                public_inputs=dict(profile=profile, paths=len(paths),
                                   hashes=input_hashes,
                                   diagonal_hashes=fixture["manifest"]["evaluation"]["diagonal_hashes"],
                                   noise_seed=score.RULES["main_noise_seed"],
                                   noise_scale=score.RULES["noise_scale"],
                                   pair_order="fast/slow opposite-direction pairs from pairs_for",
                                   estimator_list=list(score.CHECKLIST)),
                environment_lock=_environment_snapshot(),
                sequence=["cpu->cuda", "cuda->cpu", "cpu->cuda"],
                timing_scope="parent wall from before child launch through exit and result write",
                precision=dict(dtype="float32", cpu_threads=1, cuda_deterministic=True),
                transfer_batch=TRANSFER_BATCH, tolerance=dict(atol=ATOL, rtol=RTOL),
                boundary=BOUNDARY, promotion=PROMOTION,
                no_formal_archive=True, no_reevaluate_v716=True)
    root.mkdir(mode=0o700)
    plan_pin = _write_locked(root/"plan.json", plan)
    _write_pin(root/"plan.sha256", plan_pin)
    runs_dir = root/"runs"; logs = root/"logs"; runs_dir.mkdir(mode=0o700)
    logs.mkdir(mode=0o700)
    warmups, smoke, timed = {}, {}, []
    if smoke_first:
        for device in ("cpu", "cuda"):
            out = runs_dir/f"warmup-{device}"
            warmups[device] = _run_child(fixture_root, fixture_pin, device, "test",
                                         out, logs, f"warmup-{device}")["wall_s"]
        smoke["cpu"] = _run_child(fixture_root, fixture_pin, "cpu", "smoke",
                                  runs_dir/"smoke-cpu", logs, "smoke-cpu")
        smoke["cuda"] = _run_child(fixture_root, fixture_pin, "cuda", "smoke",
                                   runs_dir/"smoke-cuda", logs, "smoke-cuda")
        smoke["comparison"] = _compare_runs(smoke["cpu"], smoke["cuda"])
        if not smoke["comparison"]["ok"]:
            raise ValueError("smoke equivalence failed; full run not started")
    pair_specs = [("cpu", "cuda"), ("cuda", "cpu"), ("cpu", "cuda")]
    for index, pair in enumerate(pair_specs, 1):
        for pos, device in enumerate(pair):
            out = runs_dir/f"pair{index}-{pos}-{device}"
            run = _run_child(fixture_root, fixture_pin, device, profile,
                             out, logs, f"pair{index}-{pos}-{device}")
            run["pair"] = index; run["pos"] = pos
            timed.append(run)
    rounds = _pair_timed_runs(timed)
    cpu_runs = [r["cpu"] for r in rounds]
    gpu_runs = [r["gpu"] for r in rounds]
    require(len(cpu_runs) == len(gpu_runs) == 3, "expected three CPU/GPU pairs")
    comparisons = []
    for round_ in rounds:
        comparisons.append(dict(kind="cross", pair=round_["pair"],
                                **_compare_runs(round_["cpu"], round_["gpu"])))
    for round_ in rounds[1:]:
        comparisons.append(dict(kind="cpu_repeat", pair=round_["pair"],
                                **_compare_runs(rounds[0]["cpu"], round_["cpu"])))
        comparisons.append(dict(kind="gpu_repeat", pair=round_["pair"],
                                **_compare_runs(rounds[0]["gpu"], round_["gpu"])))
    correctness_ok = (all(c["ok"] for c in comparisons)
                      and all(all(a["ok"] for a in r["result"]["aggregation"].values())
                              for r in timed))
    boundary = boundary_checks()
    pairs = []
    for round_ in rounds:
        cpu, gpu = round_["cpu"], round_["gpu"]
        pairs.append(dict(pair=round_["pair"], order=round_["order"],
                          cpu_wall_s=cpu["wall_s"], gpu_wall_s=gpu["wall_s"],
                          speedup=cpu["wall_s"]/gpu["wall_s"]))
    cpu_vals = [p["cpu_wall_s"] for p in pairs]
    gpu_vals = [p["gpu_wall_s"] for p in pairs]
    speedups = [p["speedup"] for p in pairs]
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
        environments={r["device"]: r["result"]["environment"] for r in timed[:2]},
        platforms={r["device"]: r["result"]["platform"] for r in timed[:2]},
        stage_times=dict(cpu=cpu_runs[0]["result"]["timings"],
                         gpu=gpu_runs[0]["result"]["timings"]),
    )
    condition_counts = {}
    checked_conditions = 0
    for c in comparisons:
        if c["kind"] == "cross":
            counts = _condition_diff_counts(c)
            if counts:
                condition_counts[f"pair{c['pair']}"] = counts
            checked_conditions = max(checked_conditions, len(c["raw"]["per_condition"]))
    env_lock = plan["environment_lock"]
    env_ok = True
    for r in timed:
        actual = r["result"]["environment"]
        if r["device"] == "cuda":
            env_ok &= str(actual.get("gpu")) == str(env_lock.get("gpu", "").split(",")[0])
        env_ok &= str(actual.get("torch")) == str(env_lock.get("torch"))
    correctness_ok = correctness_ok and env_ok
    adequacy = natural_adequacy(timed[0]["result"])
    adequacy["all_runs_passed"] = all(
        natural_adequacy(r["result"])["all_passed"] for r in timed)
    adequacy["all_passed"] = bool(adequacy["all_passed"] and adequacy["all_runs_passed"])
    smoke_ok = bool(smoke.get("comparison", {}).get("ok", False))
    promotion = promotion_decision(
        profile, PROFILES[profile], correctness_ok, boundary["all_passed"],
        adequacy, pairs, resources, smoke_ok, warmups)
    checklist = dict(
        rules=score.RULES, items=list(score.CHECKLIST),
        per_seed={str(s): timed[0]["result"]["seeds"][str(s)]["comparison"]["checks"]
                  for s in PROFILES[profile]["seeds"]},
        h8_by_seed={str(s): timed[0]["result"]["seeds"][str(s)]["comparison"]["h8"]
                    for s in PROFILES[profile]["seeds"]},
        verdict=timed[0]["result"]["checklist"]["verdict"],
        same_as_cpu=all(timed[0]["result"]["checklist"] == r["result"]["checklist"]
                        for r in timed),
    )
    summary = dict(
        version=VERSION, commit=protocol()["commit"], fixture_pin=fixture_pin,
        plan_pin=plan_pin, profile=profile, boundary=boundary,
        natural_adequacy=adequacy,
        smoke=dict(ran=bool(smoke),
                   timings={k: smoke[k]["wall_s"] for k in ("cpu", "cuda")
                            if k in smoke},
                   ok=smoke_ok),
        warmup_s=warmups,
        correctness=dict(ok=correctness_ok,
                         environment_ok=env_ok,
                         comparisons=[dict(kind=c["kind"], pair=c.get("pair"),
                                           ok=c["ok"], summary_ok=c["summary_ok"],
                                           raw_discrete=c["raw"]["discrete_differences"],
                                           first_divergence=c["raw"]["first_divergence"])
                                      for c in comparisons],
                         condition_diff_counts=condition_counts,
                         checked_raw_conditions=checked_conditions,
                         aggregation_ok=all(all(a["ok"] for a in r["result"]["aggregation"].values())
                                            for r in timed)),
        checklist=checklist, timing=dict(pairs=pairs, first_cpu_s=cpu_vals[0],
                                         first_gpu_s=gpu_vals[0],
                                         cpu_values_s=cpu_vals, gpu_values_s=gpu_vals,
                                         median_cpu_s=_median(cpu_vals),
                                         median_gpu_s=_median(gpu_vals),
                                         median_speedup=_median(speedups),
                                         all_pairs_gpu_faster=all_faster),
        resources=resources, promotion=promotion,
        optimizer_updates=0, archive_reads=0,
    )
    summary_pin = _write_locked(root/"summary.json", summary)
    checklist_pin = _write_locked(root/"checklist.json", checklist)
    files = {}
    for path in sorted(root.rglob("*")):
        if path.is_file() and path.name not in ("manifest.json", "manifest.sha256"):
            files[str(path.relative_to(root))] = _file_digest(path)
    manifest = dict(plan_pin=plan_pin, fixture_pin=fixture_pin,
                    files=files, summary_pin=summary_pin, checklist_pin=checklist_pin)
    manifest_pin = _write_locked(root/"manifest.json", manifest)
    _write_pin(root/"manifest.sha256", manifest_pin)
    return dict(summary_pin=summary_pin, checklist_pin=checklist_pin,
                manifest_pin=manifest_pin, summary=summary)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    sub = parser.add_subparsers(dest="stage", required=True)
    fix = sub.add_parser("fixture", allow_abbrev=False)
    fix.add_argument("--root", type=Path, required=True)
    fix.add_argument("--updates", type=int, default=FIXTURE_UPDATES)
    fix.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    child = sub.add_parser("_child", allow_abbrev=False)
    child.add_argument("--fixture", type=Path, required=True)
    child.add_argument("--pin", required=True)
    child.add_argument("--device", choices=("cpu", "cuda"), required=True)
    child.add_argument("--profile", choices=tuple(PROFILES), required=True)
    child.add_argument("--out", type=Path, required=True)
    bench = sub.add_parser("run", allow_abbrev=False)
    bench.add_argument("--fixture", type=Path, required=True)
    bench.add_argument("--pin", required=True)
    bench.add_argument("--root", type=Path, required=True)
    bench.add_argument("--profile", choices=tuple(PROFILES), default="public")
    bench.add_argument("--execute-public", action="store_true")
    bench.add_argument("--skip-smoke-first", action="store_true")
    bounds = sub.add_parser("boundary-check", allow_abbrev=False)
    args = parser.parse_args(argv)
    if args.stage == "fixture":
        print(json.dumps(build_fixture(args.root, args.updates, args.device), indent=2,
                         allow_nan=False, default=_json_default))
    elif args.stage == "_child":
        print(json.dumps(score_fixture(args.fixture, args.pin, args.device,
                                       args.profile, args.out), indent=2,
                         allow_nan=False, default=_json_default))
    elif args.stage == "boundary-check":
        print(json.dumps(boundary_checks(), indent=2, allow_nan=False))
    else:
        result = benchmark(args.fixture, args.pin, args.root, args.profile,
                           args.execute_public, not args.skip_smoke_first)
        print(json.dumps(result["summary"], indent=2, allow_nan=False,
                         default=_json_default))


if __name__ == "__main__":
    main()
