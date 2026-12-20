# SPDX-FileCopyrightText: 2026 ljm-233
# SPDX-License-Identifier: AGPL-3.0-only
"""Paired from-scratch V3 runs. No state resets at the halfway point."""
from time import perf_counter

import torch
from torch.nn import functional as F

from experiments import motion_v2_train as base
from experiments import motion_v3_data as data
from experiments import two_frame_motion as v1
from experiments.motion_v2_data import BATCH, family, require, schedule_hash
from experiments.train_curriculum import initialization_sha

# Per-horizon weights for the first and second halves, NOT weights on nested means.
WEIGHTS = {"A": [[1.], [1.]], "B": [[.5, .5], [.5, .5]], "C": [[1.], [.8, .2]]}
ORDER = ("ABC", "BCA", "CAB", "ACB", "CBA")


def runs():
    return [(seed, arm) for seed, order in enumerate(ORDER, 1) for arm in order]


def budget(arm, windows):
    first, last = WEIGHTS[arm]
    targets = (len(first)+len(last)) * (windows//2)
    return dict(steps=windows//BATCH, windows=windows, target_frames=targets,
                state_updates=windows+targets)


def combine(parts, weights):
    require(len(parts) == len(weights), "horizon mismatch")
    return sum(w*item for item, w in zip(parts, weights, strict=True))


def loss_terms(model, obj, batch, weights):
    """V2 VisualObjective with default zero variance weight, exposing individual MSEs."""
    require(obj.variance_weight == 0, "unexpected auxiliary loss")
    h = len(weights)
    pred = model(batch[:, :2], horizon=h, actions=None)
    with torch.no_grad():
        truth = obj.target.encode_frame(batch[:, 2:2+h].flatten(0, 1)).unflatten(0, (len(batch), h))
    require(pred.shape == truth.shape, "target shape mismatch")
    errors = (pred-truth).square()
    parts = errors.detach().mean((0, 2, 3, 4))
    if weights == [1.] or weights == [.5, .5]:
        # Preserve V2's exact reduction order for both reference arms.
        total = F.mse_loss(pred, truth)
    else:
        total = combine(errors.mean((0, 2, 3, 4)), weights)
    return total, parts


def gradient_probe(batch, weights):
    model = base.fresh(1).to(batch.device)
    obj = v1.VisualObjective(model, ema_decay=base.EMA).to(batch.device)
    deltas = []
    hook = model.predict_delta.register_forward_hook(lambda mod, args, z: deltas.append(z))
    loss, parts = loss_terms(model, obj, batch, weights)
    hook.remove()
    require(len(deltas) == len(weights), "horizon mismatch")
    torch.testing.assert_close(loss, combine(parts, weights))
    if len(weights) == 2:
        first = model.encode_frame(batch[:, 1])+deltas[0]
        with torch.no_grad():
            target = obj.target.encode_frame(batch[:, 2:4].flatten(0, 1))[::2]
        direct = weights[0]*F.mse_loss(first, target)
        g = torch.autograd.grad(loss, deltas[0], retain_graph=True)[0]
        d = torch.autograd.grad(direct, deltas[0], retain_graph=True)[0]
        require((g-d).abs().sum().item() > 1e-8, "missing step-two gradient")
    loss.backward()
    require(torch.isfinite(loss) and all(p.grad is not None and torch.isfinite(p.grad).all()
                                         for p in model.parameters()), "nonfinite gradients")
    require(all(p.grad is None for p in obj.target.parameters()), "target leakage")
    return deltas[0].detach(), parts, [p.grad for p in model.parameters()]


def preflight(device):
    batch = base.clips(list(family(*data.FIXTURE))[:BATCH]).to(device)
    require(WEIGHTS["C"][0] == WEIGHTS["A"][0] == [1.] and
            WEIGHTS["C"][1] == [.8, .2], "schedule changed")
    refs = []
    for weights in ([1.], [.5, .5], [.8, .2]):
        ref = gradient_probe(batch, weights)
        torch.testing.assert_close(ref, gradient_probe(batch, weights), rtol=0, atol=0)
        if refs:
            torch.testing.assert_close(ref[0], refs[0][0], rtol=0, atol=0)
        refs.append(ref)
    torch.testing.assert_close(refs[1][1], refs[2][1], rtol=0, atol=0)
    require(abs(combine([1., 3.], WEIGHTS["C"][1])-1.4) < 1e-9, "wrong C loss")
    return dict(matched_prefix=True, gradients_repeat=True, second_backprop=True,
                weighted_example=1.4, optimizer_updates=0)


def phase(model, obj, opt, x, order, weights, device):
    if device == "cuda":
        start, end = (torch.cuda.Event(enable_timing=True) for _ in range(2))
        torch.cuda.synchronize()
        start.record()
    t0 = perf_counter()
    totals = torch.zeros(len(weights), device=device, dtype=torch.float64)
    steps = 0
    for epoch in order:
        for ids in epoch.split(BATCH):
            opt.zero_grad(set_to_none=True)
            loss, parts = loss_terms(model, obj, x[ids].to(device), weights)
            require(torch.isfinite(loss), "nonfinite loss")
            totals.add_(parts)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), base.CLIP, error_if_nonfinite=True)
            opt.step()
            obj.update_target(model)
            steps += 1
    if device == "cuda":
        end.record()
        torch.cuda.synchronize()
    wall = perf_counter()-t0
    return dict(weights=weights, steps=steps, mean_by_horizon=(totals/steps).tolist(),
                last_loss=loss.item(), wall_s=wall, windows_per_s=steps*BATCH/wall,
                target_frames_per_s=steps*BATCH*len(weights)/wall,
                cuda_event_s=start.elapsed_time(end)/1000 if device == "cuda" else None)


def fit(x, seed, arm, order, device, path, expected):
    require(len(order) % 2 == 0 and len(x) % BATCH == 0, "unequal halves or short batch")
    if device == "cuda":
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()
    t0 = perf_counter()
    model = base.fresh(seed)
    init, sequence = initialization_sha(model), schedule_hash(order)
    require(init == expected["init"] and sequence == expected["order"], "pairing mismatch")
    model.to(device)
    obj = v1.VisualObjective(model, ema_decay=base.EMA).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=base.LR, weight_decay=base.DECAY)
    mid = len(order)//2
    first = phase(model, obj, opt, x, order[:mid], WEIGHTS[arm][0], device)
    midpoint = dict(online=initialization_sha(model), ema=initialization_sha(obj.target))
    second = phase(model, obj, opt, x, order[mid:], WEIGHTS[arm][1], device)
    counts = budget(arm, len(order)*len(x))
    require(first["steps"] == second["steps"] == counts["steps"]//2, "wrong updates")
    require(all(torch.isfinite(p).all() for p in model.parameters()), "nonfinite model")
    with path.open("xb") as stream:
        torch.save(model.cpu().state_dict(), stream)
    return dict(seed=seed, arm=arm, init=init, order=sequence, midpoint=midpoint,
                weights=v1.digest(path), phases=[first, second], arm_wall_s=perf_counter()-t0,
                fit_wall_s=first["wall_s"]+second["wall_s"],
                peak_allocated_bytes=torch.cuda.max_memory_allocated() if device == "cuda" else None,
                peak_reserved_bytes=torch.cuda.max_memory_reserved() if device == "cuda" else None,
                **counts)
