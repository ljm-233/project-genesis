# SPDX-FileCopyrightText: 2026 ljm-233
# SPDX-License-Identifier: AGPL-3.0-only
"""Three vs five supervised steps, sharing the original V4-D training loop."""
from time import perf_counter

import torch

from experiments import motion_v2_train as base
from experiments import motion_v3_train as v3
from experiments import motion_v4_data as data
from experiments import motion_v4_train as v4
from experiments import two_frame_motion as v1
from experiments.motion_v2_data import BATCH, family, require, schedule_hash
from experiments.train_curriculum import initialization_sha

WEIGHTS = {"D": v4.WEIGHTS["D"], "F": [[1.], [.8, .05, .05, .05, .05]]}
ORDER = ("DF", "FD", "DF", "FD", "DF")


def runs():
    return [(seed, arm) for seed, order in enumerate(ORDER, 1) for arm in order]


def budget(arm, windows):
    first, last = WEIGHTS[arm]
    targets = (len(first)+len(last)) * (windows//2)
    return dict(steps=windows//BATCH, windows=windows, target_frames=targets,
                state_updates=windows+targets)


def clips(paths):
    require(all(len(p) == 7 for p in paths), "need two inputs and five targets")
    return v1.images(p for path in paths for p in path).view(len(paths), 7, 1, 64, 64)


def preflight(device):
    batch = clips(list(family(*data.FIXTURE))[:BATCH]).to(device)
    require(WEIGHTS == {"D": [[1.], [.8, .1, .1]], "F": [[1.], [.8, .05, .05, .05, .05]]},
            "wrong schedule")
    previous = None
    for weights in ([1.], WEIGHTS["D"][1], WEIGHTS["F"][1]):
        # V4 probe differentiates the final loss w.r.t. every prior prediction increment.
        result = v4.probe(batch, weights)
        torch.testing.assert_close(result, v4.probe(batch, weights), atol=0, rtol=0)
        if previous is not None:
            torch.testing.assert_close(result[0][:, :previous.size(1)], previous, atol=0, rtol=0)
        previous = result[0]
    changed = batch.clone()
    changed[:, 2:] = 0
    pred, parts, _ = v4.probe(changed, WEIGHTS["F"][1])
    torch.testing.assert_close(pred, result[0], atol=0, rtol=0)
    require((parts != result[1]).all(), "ineffective future perturbation")
    example = v3.combine([1., 3., 5., 7., 9.], WEIGHTS["F"][1])
    require(abs(example-2.) < 1e-9, "wrong F loss")
    return dict(matched_prefix=True, gradients_repeat=True, fifth_to_all_four=True,
                future_target_only=True, weighted_example=example, optimizer_updates=0)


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
    require(paired_midpoint is None or midpoint == paired_midpoint, "D/F midpoint mismatch")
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
