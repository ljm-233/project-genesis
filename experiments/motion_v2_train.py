# SPDX-FileCopyrightText: 2026 ljm-233
# SPDX-License-Identifier: AGPL-3.0-only
"""Paired training on four-frame clips and optimizer-free device checks."""
import subprocess
from time import perf_counter

import torch

from experiments import two_frame_motion as v1
from experiments.motion_v2_data import BATCH, HORIZONS, family, require, schedule_hash
from experiments.train_curriculum import configure_deterministic_cuda, initialization_sha

LR, DECAY, CLIP, EMA = .001, .01, 5., .99


def configure(device):
    workspace = None
    if device == "cuda":
        try:
            workspace = configure_deterministic_cuda()
        except ValueError:
            # Report an unavailable device clearly even if a previous caller has
            # already initialized CUDA without a valid workspace setting.
            if not torch.cuda.is_available():
                raise ValueError("CUDA unavailable; no CPU fallback") from None
            raise
        require(torch.cuda.is_available(), "CUDA unavailable; no CPU fallback")
        torch.set_float32_matmul_precision("highest")
        torch.backends.cudnn.allow_tf32 = False
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    info = dict(device=device, torch=str(torch.__version__), precision="fp32",
                deterministic=True, cublas=workspace, threads=1)
    if device == "cuda":
        try:
            driver = subprocess.check_output(
                ["nvidia-smi", "--query-gpu=driver_version", "--format=csv,noheader"],
                text=True, timeout=5).splitlines()[0]
        except (OSError, IndexError, subprocess.SubprocessError):
            driver = None
        info.update(gpu=torch.cuda.get_device_name(), cuda=torch.version.cuda,
                    cudnn=torch.backends.cudnn.version(), driver=driver)
    return info


def fresh(seed):
    torch.manual_seed(seed)
    return v1.SpatialWorldModel()


def clips(paths):
    return v1.images(p for path in paths for p in path[:4]).view(-1, 4, 1, 64, 64)


def training_loss(model, objective, batch, arm):
    # The online forward sees only t=-1 and t=0. VisualObjective rolls without detach
    # and averages MSE across all supplied targets, with a stop-gradient EMA encoder.
    h = HORIZONS[arm]
    return objective(model, batch[:, :2], batch[:, 2:2+h], actions=None)["loss"]


def gradient_check(batch, arm):
    model = fresh(1).to(batch.device)
    obj = v1.VisualObjective(model, ema_decay=EMA).to(batch.device)
    increments = []
    model.predict_delta.register_forward_hook(lambda mod, args, z: increments.append(z))
    loss = training_loss(model, obj, batch, arm)
    require(len(increments) == HORIZONS[arm], "wrong number of transitions")
    first = model.encode_frame(batch[:, 1]) + increments[0]
    if arm == "B":
        second = first + increments[1]
        with torch.no_grad():
            target = obj.target.encode_frame(batch[:, 2:].flatten(0, 1)).unflatten(0, (len(batch), 2))
        per_step = (torch.stack((first, second), 1)-target).square().mean((0, 2, 3, 4))
        torch.testing.assert_close(loss, per_step.mean())
        actual = torch.autograd.grad(loss, increments[0], retain_graph=True)[0]
        direct = torch.autograd.grad(per_step[0]/2, increments[0], retain_graph=True)[0]
        require((actual-direct).abs().sum().item() > 1e-8, "step 2 detached from step 1")
    loss.backward()
    require(torch.isfinite(loss) and all(p.grad is not None and torch.isfinite(p.grad).all()
                                         for p in model.parameters()), "nonfinite loss/gradient")
    require(all(p.grad is None for p in obj.target.parameters()), "EMA gradient leakage")
    return first.detach(), loss.detach(), [p.grad for p in model.parameters()]


def preflight(device):
    batch = clips(list(family(32, 32))[:BATCH]).to(device)  # excluded central anchor
    a, b = [gradient_check(batch, arm) for arm in HORIZONS]
    torch.testing.assert_close(a[0], b[0], rtol=0, atol=0)
    for ref, arm in zip((a, b), HORIZONS, strict=True):
        torch.testing.assert_close(ref, gradient_check(batch, arm), rtol=0, atol=0)
    return dict(matched_prefix=True, gradients_repeat=True, optimizer_updates=0)


def measure_phase(model, objective, optimizer, x, epochs, arm, device):
    if device == "cuda":
        start, end = (torch.cuda.Event(enable_timing=True) for _ in range(2))
        torch.cuda.synchronize()
        start.record()
    t0 = perf_counter()
    steps = 0
    for epoch in epochs:
        for ids in epoch.split(BATCH):
            batch = x[ids].to(device)
            optimizer.zero_grad(set_to_none=True)
            loss = training_loss(model, objective, batch, arm)
            require(torch.isfinite(loss), "nonfinite training loss")
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), CLIP, error_if_nonfinite=True)
            optimizer.step()
            objective.update_target(model)
            steps += 1
    if device == "cuda":
        end.record()
        torch.cuda.synchronize()
    wall = perf_counter()-t0
    windows = len(x)*len(epochs)
    return dict(steps=steps, wall_s=wall, cuda_event_s=start.elapsed_time(end)/1000 if device == "cuda" else None,
                windows_per_s=windows/wall, target_frames_per_s=windows*HORIZONS[arm]/wall,
                last_loss=loss.item())


def fit(x, seed, arm, order, device, path, expected):
    """One fresh model. First epoch counts toward the budget; no additional warmup."""
    if device == "cuda":
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()
    t0 = perf_counter()
    model = fresh(seed)
    init = initialization_sha(model)
    sequence = schedule_hash(order)
    require(init == expected["init"] and sequence == expected["order"], "pairing mismatch")
    model.to(device)
    objective = v1.VisualObjective(model, ema_decay=EMA).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=DECAY)
    first, steady = [measure_phase(model, objective, optimizer, x, epochs, arm, device)
                     for epochs in (order[:1], order[1:])]
    require(all(torch.isfinite(p).all() for p in model.parameters()), "nonfinite model")
    with path.open("xb") as f:
        torch.save(model.cpu().state_dict(), f)
    wall = perf_counter() - t0
    n = len(order)*len(x)
    h = HORIZONS[arm]
    return dict(arm=arm, seed=seed, horizon=h, steps=first["steps"]+steady["steps"],
                init=init, order=sequence, weights=v1.digest(path), windows=n,
                target_frames=n*h, state_updates=n*(1+h), first_epoch=first, steady=steady,
                fit_wall_s=first["wall_s"]+steady["wall_s"], arm_wall_s=wall,
                peak_allocated_bytes=torch.cuda.max_memory_allocated() if device == "cuda" else None,
                peak_reserved_bytes=torch.cuda.max_memory_reserved() if device == "cuda" else None)
