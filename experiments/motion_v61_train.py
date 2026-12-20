# SPDX-FileCopyrightText: 2026 ljm-233
# SPDX-License-Identifier: AGPL-3.0-only
"""V6.1: vary the observation suffix, keep the V6 F loss and optimizer."""
from time import perf_counter

import torch
from torch.nn import functional as F

from experiments import motion_v2_train as base
from experiments import motion_v3_train as v3
from experiments import motion_v4_train as v4
from experiments import motion_v6_train as v6
from experiments import motion_v61_data as data
from experiments import two_frame_motion as v1
from experiments.motion_v2_data import BATCH, SEEDS, require, schedule_hash
from experiments.train_curriculum import initialization_sha

ORDER = ("246", "462", "624", "264", "642")
WEIGHTS = {arm: v6.WEIGHTS["F"] for arm in data.LENGTH}


def runs():
    return [(seed, "F"+k) for seed, order in zip(SEEDS, ORDER, strict=True) for k in order]


def budget(arm, windows):
    k = data.LENGTH[arm]
    targets = sum(map(len, WEIGHTS[arm])) * (windows//2)
    return dict(steps=windows//BATCH, windows=windows, history=k, input_frames=k*windows,
                target_frames=targets, state_updates=(k-1)*windows+targets)


def clips(paths):
    require(all(len(p) == 11 for p in paths), "need eleven frames")
    return v1.images(p for path in paths for p in path).view(len(paths), 11, 1, 64, 64)


def loss_terms(model, obj, batch, k, weights):
    h = len(weights)
    require(obj.variance_weight == 0 and k in data.LENGTH.values() and batch.size(1) == 11
            and h in (1, 5), "wrong supervision")
    pred = model(batch[:, 6-k:6], horizon=h, actions=None)
    with torch.no_grad():
        target = obj.target.encode_frame(batch[:, 6:6+h].flatten(0, 1)).unflatten(0, (len(batch), h))
    require(pred.shape == target.shape, "target shape mismatch")
    parts = (pred-target).square().mean((0, 2, 3, 4))
    # Keep the same reduction order as V6 F during the warm-up.
    loss = F.mse_loss(pred, target) if h == 1 else v3.combine(parts, weights)
    return loss, parts.detach(), pred


def probe(batch, arm):
    k = data.LENGTH[arm]
    model = base.fresh(1).to(batch.device)
    obj = v1.VisualObjective(model, ema_decay=base.EMA).to(batch.device)
    warm, long = WEIGHTS[arm]
    observed, deltas = [], []
    # Look at the actual recurrent inputs, before the hidden state and action planes.
    hook = model.transition.register_forward_pre_hook(
        lambda mod, args: observed.append(args[0][:, :model.latent_channels].detach()))
    delta_hook = model.predict_delta.register_forward_hook(lambda mod, args, z: deltas.append(z))
    try:
        loss, parts, pred = loss_terms(model, obj, batch, k, long)
    finally:
        hook.remove()
        delta_hook.remove()
    require(len(observed) == k+4 and len(deltas) == 5, "wrong rollout length")
    with torch.no_grad():
        obs = model.encode_frame(batch[:, 6-k:6].flatten(0, 1)).unflatten(0, (len(batch), k))
        torch.testing.assert_close(torch.stack(observed, 1), torch.cat((obs, pred[:, :-1]), 1),
                                   rtol=0, atol=0)
        first = loss_terms(model, obj, batch, k, warm)[2]
        torch.testing.assert_close(first, pred[:, :1], rtol=0, atol=0)
        changed = batch.clone()
        changed[:, 6:] = 0
        _, other, after = loss_terms(model, obj, changed, k, long)
        torch.testing.assert_close(pred, after, atol=0, rtol=0)
        require((parts != other).all(), "ineffective future perturbation")
        torch.testing.assert_close(model(batch.flip(0)[:, 6-k:6], horizon=5).flip(0),
                                   pred, rtol=0, atol=0)
        truth = obj.target.encode_frame(batch[:, 6:].flatten(0, 1)).unflatten(0, (len(batch), 5))
    per_step = torch.stack([F.mse_loss(pred[:, j], truth[:, j]) for j in range(5)])
    torch.testing.assert_close(parts, per_step)
    torch.testing.assert_close(loss, v3.combine(per_step, long))
    upstream = torch.autograd.grad(per_step[-1], deltas[:-1], retain_graph=True)
    require(all(g.isfinite().all() and g.abs().sum() > 1e-8 for g in upstream), "H5 detached")
    loss.backward()
    grads = [p.grad for p in model.parameters()]
    require(all(g is not None and g.isfinite().all() for g in grads), "bad gradient")
    require(all(p.grad is None for p in obj.target.parameters()), "EMA gradient")
    return pred.detach(), parts, grads


def preflight(device):
    batch = clips(list(data.family(*data.FIXTURE))[:BATCH]).to(device)
    for arm, weights in WEIGHTS.items():
        require(weights == [[1.], [.8, .05, .05, .05, .05]], "wrong F weights")
        result = probe(batch, arm)
        torch.testing.assert_close(result, probe(batch, arm), atol=0, rtol=0)
        if arm == "F2":
            ref = v4.probe(batch[:, 4:].contiguous(), weights[1])
            torch.testing.assert_close(result, ref, atol=0, rtol=0)
    return dict(optimizer_updates=0, history_lengths=list(data.LENGTH.values()), f2_matches_v6=True,
                gradients_repeat=True, fifth_to_all_four=True, future_target_only=True,
                chronological_feedback=True, batch_permutation=True, matched_prefix=True)


def phase(model, obj, opt, x, order, k, weights, device):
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
            loss, parts, predictions = loss_terms(model, obj, x[ids].to(device), k, weights)
            del predictions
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
                input_frames_per_s=steps*BATCH*k/wall,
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
    first = phase(model, obj, opt, x, order[:mid], data.LENGTH[arm], WEIGHTS[arm][0], device)
    midpoint = dict(online=initialization_sha(model), ema=initialization_sha(obj.target))
    second = phase(model, obj, opt, x, order[mid:], data.LENGTH[arm], WEIGHTS[arm][1], device)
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
