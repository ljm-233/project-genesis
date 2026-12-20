# SPDX-FileCopyrightText: 2026 ljm-233
# SPDX-License-Identifier: AGPL-3.0-only
"""V4-D vs auxiliary online state alignment. No teacher input to the model forward."""
import math
from statistics import median
from time import perf_counter

import torch
from torch.nn import functional as F

from experiments import motion_v2_train as base
from experiments import motion_v3_train as v3
from experiments import motion_v4_train as v4
from experiments import motion_v4_data as geometry
from experiments import two_frame_motion as v1
from experiments.motion_v2_data import BATCH, SEEDS, family, require, schedule_hash
from experiments.train_curriculum import initialization_sha

ORDER = ("DE", "ED", "DE", "ED", "DE")
WEIGHTS = {arm: v4.WEIGHTS["D"] for arm in "DE"}
LAMBDA = .25


def runs():
    return [(s, arm) for s, order in zip(SEEDS, ORDER, strict=True) for arm in order]


def budget(arm, windows):
    # E replays four real observations per second-half window, including both inputs.
    return dict(**v4.budget("D", windows), reference_updates=2*windows if arm == "E" else 0,
                state_targets=windows if arm == "E" else 0)


@torch.no_grad()
def replay(model, frames):
    n, length = frames.shape[:2]
    real = model.encode_frame(frames.flatten(0, 1)).unflatten(0, (n, length))
    memory = real.new_zeros(n, model.hidden_channels, model.FEATURE_SIDE, model.FEATURE_SIDE)
    states = []
    for t, z in enumerate(real.unbind(1), -1):
        memory = model._update(z, memory, None)
        if t >= 0:
            states.append(memory)
    return states


def capture(model, forward):
    # predict_delta takes the post-update memory before making each prediction.
    states = []
    handle = model.predict_delta.register_forward_pre_hook(lambda mod, args: states.append(args[0]))
    try:
        result = forward()
    finally:
        handle.remove()
    return result, states


def components(model, obj, batch):
    (visual, parts), student = capture(
        model, lambda: v3.loss_terms(model, obj, batch, WEIGHTS["E"][1]))
    teacher = replay(model, batch[:, :4])
    require(len(student) == len(teacher) == 3, "expected states at 0,1,2")
    mse = torch.stack([F.mse_loss(student[t], teacher[t]) for t in (1, 2)])
    return visual, parts, mse, student, teacher


def objective(visual, mse, weight):
    return visual + weight*mse.mean()


def phase_e(model, obj, opt, x, order, device):
    totals = torch.zeros(5, device=device, dtype=torch.float64)
    if device == "cuda":
        start, end = (torch.cuda.Event(enable_timing=True) for _ in range(2))
        torch.cuda.synchronize()
        start.record()
    t0 = perf_counter()
    steps = 0
    for epoch in order:
        for ids in epoch.split(BATCH):
            opt.zero_grad(set_to_none=True)
            vis, parts, mse, _, _ = components(model, obj, x[ids].to(device))
            loss = objective(vis, mse, LAMBDA)
            require(torch.isfinite(loss), "nonfinite loss")
            totals.add_(torch.cat((parts, mse.detach())))
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), base.CLIP, error_if_nonfinite=True)
            opt.step()
            obj.update_target(model)
            steps += 1
    if device == "cuda":
        end.record()
        torch.cuda.synchronize()
    wall = perf_counter()-t0
    means = (totals/steps).tolist()
    return dict(weights=WEIGHTS["E"][1], steps=steps, mean_by_horizon=means[:3],
                mean_state_mse=means[3:], state_weight=LAMBDA, last_loss=loss.item(),
                wall_s=wall, windows_per_s=steps*BATCH/wall, target_frames_per_s=steps*BATCH*3/wall,
                cuda_event_s=start.elapsed_time(end)/1000 if device == "cuda" else None)


def probe(batch, seed):
    model = base.fresh(seed).to(batch.device)
    obj = v1.VisualObjective(model, ema_decay=base.EMA).to(batch.device)
    d, dparts = v3.loss_terms(model, obj, batch, WEIGHTS["D"][1])
    dg = torch.autograd.grad(d, tuple(model.parameters()))
    vis, parts, mse, student, teacher = components(model, obj, batch)
    require(not any(z.requires_grad for z in teacher), "reference gradient")
    torch.testing.assert_close(dparts, parts, rtol=0, atol=0)
    zero = objective(vis, mse, 0.)
    torch.testing.assert_close(d, zero, rtol=0, atol=0)
    zg = torch.autograd.grad(zero, tuple(model.parameters()), retain_graph=True)
    torch.testing.assert_close(dg, zg, rtol=0, atol=0)

    def grad(loss, parameters):
        g = torch.autograd.grad(loss, tuple(parameters), retain_graph=True)
        flat = torch.cat([p.flatten() for p in g])
        require(flat.isfinite().all() and flat.norm() > 0, "missing or nonfinite gradient")
        return flat

    for i in (1, 2):
        grad(mse[i-1], [student[i]])
    grad(mse[1], [student[1]])
    gv, gs = [grad(loss, model.transition.parameters()) for loss in (vis, mse.mean())]
    total = objective(vis, mse, LAMBDA)
    total.backward()
    require(all(p.grad is None for p in obj.target.parameters()), "EMA gradient")
    require(all(p.grad is not None and p.grad.isfinite().all() for p in model.parameters()),
            "nonfinite gradient")
    with torch.no_grad():
        altered = batch.clone()
        altered[:, 3:] = 0
        _, _, _, other, target = components(model, obj, altered)
        torch.testing.assert_close(other, student, rtol=0, atol=0)
        torch.testing.assert_close(target[1], teacher[1], rtol=0, atol=0)
        require(not torch.equal(target[2], teacher[2]), "ineffective perturbation")
    info = dict(seed=seed, visual=vis.item(), state=mse.mean().item(),
                visual_grad=gv.norm().item(), state_grad=gs.norm().item(),
                ratio=(gs.norm()/gv.norm()).item(),
                cosine=F.cosine_similarity(gv, gs, dim=0).item())
    return info, [p.grad for p in model.parameters()]


def suggested_weight(rows):
    ratio = median(r["ratio"] for r in rows)
    return min(1., 2.**math.floor(math.log2(.10/ratio)))


def preflight(device):
    batch = v4.clips(list(family(*geometry.FIXTURE))[:BATCH]).to(device)
    rows = []
    for seed in SEEDS:
        info, gradients = probe(batch, seed)
        other, repeat = probe(batch, seed)
        require(info == other, "probe not repeatable")
        torch.testing.assert_close(gradients, repeat, rtol=0, atol=0)
        rows.append(info)
    require(suggested_weight(rows) == LAMBDA, "gradient scale changed; stop before prepare")
    return dict(optimizer_updates=0, zero_equals_d=True, reference_detached=True,
                causal=True, gradients_repeat=True, state_weight=LAMBDA, probes=rows)


def fit(x, seed, arm, order, device, path, expected, paired_midpoint):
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
    first = v3.phase(model, obj, opt, x, order[:mid], WEIGHTS[arm][0], device)
    midpoint = dict(online=initialization_sha(model), ema=initialization_sha(obj.target))
    require(paired_midpoint is None or paired_midpoint == midpoint, "D/E midpoint mismatch")
    if arm == "E":
        second = phase_e(model, obj, opt, x, order[mid:], device)
    else:
        second = v3.phase(model, obj, opt, x, order[mid:], WEIGHTS[arm][1], device)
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
