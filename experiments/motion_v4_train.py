# SPDX-FileCopyrightText: 2026 ljm-233
# SPDX-License-Identifier: AGPL-3.0-only
"""Five-frame clips, three paired arms and an optimizer-free gradient audit."""
from time import perf_counter

import torch
from torch.nn import functional as F

from experiments import motion_v2_train as base
from experiments import motion_v3_train as v3
from experiments import motion_v4_data as data
from experiments import two_frame_motion as v1
from experiments.motion_v2_data import BATCH, family, require, schedule_hash
from experiments.train_curriculum import initialization_sha

WEIGHTS = {"A": [[1.], [1.]], "C": [[1.], [.8, .2]], "D": [[1.], [.8, .1, .1]]}
ORDER = ("ACD", "CDA", "DAC", "ADC", "DCA")


def runs():
    return [(seed, arm) for seed, order in enumerate(ORDER, 1) for arm in order]


def budget(arm, windows):
    first, last = WEIGHTS[arm]
    targets = (len(first)+len(last)) * (windows//2)
    return dict(steps=windows//BATCH, windows=windows, target_frames=targets,
                state_updates=windows+targets)


def clips(paths):
    return v1.images(p for path in paths for p in path[:5]).view(len(paths), 5, 1, 64, 64)


def probe(batch, weights):
    """Check the actual V3 loss graph used by phase(), including the final-to-earlier paths."""
    model = base.fresh(1).to(batch.device)
    obj = v1.VisualObjective(model, ema_decay=base.EMA).to(batch.device)
    predictions, deltas = [], []
    model.register_forward_hook(lambda mod, args, z: predictions.append(z))
    model.predict_delta.register_forward_hook(lambda mod, args, z: deltas.append(z))
    loss, parts = v3.loss_terms(model, obj, batch, weights)
    pred, = predictions
    h = len(weights)
    require(len(deltas) == h and pred.size(1) == h, "wrong horizon")
    with torch.no_grad():
        targets = obj.target.encode_frame(batch[:, 2:2+h].flatten(0, 1)).unflatten(0, (len(batch), h))
    per_step = torch.stack([F.mse_loss(pred[:, i], targets[:, i]) for i in range(h)])
    torch.testing.assert_close(parts, per_step)
    expected = (per_step * pred.new_tensor(weights)).sum()
    torch.testing.assert_close(loss, expected)
    actual_grad = torch.autograd.grad(loss, pred, retain_graph=True)[0]
    expected_grad = torch.autograd.grad(expected, pred, retain_graph=True)[0]
    torch.testing.assert_close(actual_grad, expected_grad, atol=1e-11, rtol=1e-5)
    if h > 1:
        upstream = torch.autograd.grad(per_step[-1], deltas[:-1], retain_graph=True)
        require(all(g.isfinite().all() and g.abs().sum() > 1e-8 for g in upstream),
                "last prediction detached from earlier increments")
    loss.backward()
    require(loss.isfinite() and all(p.grad is not None and p.grad.isfinite().all()
                                   for p in model.parameters()), "nonfinite gradients")
    require(all(p.grad is None for p in obj.target.parameters()), "EMA leakage")
    return pred.detach(), parts, [p.grad for p in model.parameters()]


def preflight(device):
    batch = clips(list(family(*data.FIXTURE))[:BATCH]).to(device)
    require(all(w[0] == [1.] for w in WEIGHTS.values()) and
            WEIGHTS["D"][1] == [.8, .1, .1], "wrong schedule")
    previous = None
    for _, weights in WEIGHTS.values():
        result = probe(batch, weights)
        torch.testing.assert_close(result, probe(batch, weights), atol=0, rtol=0)
        if previous is not None:
            torch.testing.assert_close(result[0][:, :-1], previous, atol=0, rtol=0)
        previous = result[0]
    example = v3.combine([1., 3., 5.], WEIGHTS["D"][1])
    require(abs(example-1.6) < 1e-9, "incorrect horizon weighting")
    return dict(matched_prefix=True, gradients_repeat=True, third_to_both=True,
                weighted_example=example, optimizer_updates=0)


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
    first = v3.phase(model, obj, opt, x, order[:mid], WEIGHTS[arm][0], device)
    midpoint = dict(online=initialization_sha(model), ema=initialization_sha(obj.target))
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
