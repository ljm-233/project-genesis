# SPDX-FileCopyrightText: 2026 ljm-233
# SPDX-License-Identifier: AGPL-3.0-only
"""V7.0 pairs: unchanged F6 loss, one controlled change to the sixth observation."""
from time import perf_counter

import torch

from experiments import motion_v61_train as f6
from experiments import motion_v7_data as data
from experiments.motion_v2_data import BATCH, EPOCHS, SEEDS, require, schedule, schedule_hash
from experiments.train_curriculum import initialization_sha

ARMS = ("clear", "mixed")
WEIGHTS = f6.WEIGHTS["F6"]
OFFSET = 7000


def runs():
    return [(s, arm) for s in SEEDS for arm in (ARMS if s % 2 else ARMS[::-1])]


def bank(paths):
    clear = f6.clips([p[:11] for p in paths])
    masked = clear.clone()
    masked[:, data.VISIBLE].fill_(data.GRAY/255.)
    return torch.cat((clear, masked))


def indices(order, seed, arm):
    """One masked presentation per window per pair of late epochs. Keep partners together."""
    n = len(order[0])
    require(arm in ARMS and len(order) % 4 == 0 and n % 4 == 0, "bad mask schedule")
    mid = len(order)//2
    rng = torch.Generator().manual_seed(OFFSET+seed)
    result = list(order[:mid])
    for j in range(mid, len(order), 2):
        side = (torch.randperm(n//2, generator=rng) < n//4).repeat_interleave(2)
        for epoch, chosen in zip(order[j:j+2], (side, ~side), strict=True):
            result.append(epoch+n*chosen[epoch].long() if arm == "mixed" else epoch)
    return result


def locks():
    return {str(s): dict(init=initialization_sha(f6.base.fresh(s)),
                         order=schedule_hash(schedule(s, 800, EPOCHS)),
                         mixed=schedule_hash(indices(schedule(s, 800, EPOCHS), s, "mixed")))
            for s in SEEDS}


def budget(arm, windows=32000):
    return dict(**f6.budget("F6", windows), masked_windows=windows//4 if arm == "mixed" else 0)


def fit(x, seed, arm, order, device, path, expected):
    n = len(x)//2
    selected = indices(order, seed, arm)
    require(n == len(order[0]) and n % BATCH == 0 and
            all(torch.equal(a % n, b) for a, b in zip(selected, order, strict=True)), "order changed")
    counts = budget(arm, n*len(order))
    require(sum(int((e >= n).sum()) for e in selected) == counts["masked_windows"], "mask count")
    if device == "cuda":
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()
    start = perf_counter()
    model = f6.base.fresh(seed)
    init, sequence, effective = initialization_sha(model), schedule_hash(order), schedule_hash(selected)
    require(init == expected["init"] and sequence == expected["order"] and
            effective == expected["mixed" if arm == "mixed" else "order"], "pair lock")
    model.to(device)
    obj = f6.v1.VisualObjective(model, ema_decay=f6.base.EMA).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=f6.base.LR, weight_decay=f6.base.DECAY)
    mid = len(order)//2
    first = f6.phase(model, obj, opt, x, selected[:mid], 6, WEIGHTS[0], device)
    midpoint = dict(online=initialization_sha(model), ema=initialization_sha(obj.target))
    second = f6.phase(model, obj, opt, x, selected[mid:], 6, WEIGHTS[1], device)
    require(first["steps"] == second["steps"] == counts["steps"]//2, "wrong updates")
    require(all(p.isfinite().all() for p in model.parameters()), "nonfinite online weights")
    with path.open("xb") as stream:
        torch.save(model.cpu().state_dict(), stream)
    return dict(seed=seed, arm=arm, init=init, order=sequence, effective=effective,
                midpoint=midpoint, weights=f6.v1.digest(path), phases=[first, second],
                fit_wall_s=first["wall_s"]+second["wall_s"], arm_wall_s=perf_counter()-start,
                peak_allocated_bytes=torch.cuda.max_memory_allocated() if device == "cuda" else None,
                peak_reserved_bytes=torch.cuda.max_memory_reserved() if device == "cuda" else None,
                **counts)


def preflight(device):
    x = bank(list(data.family(*data.FIXTURE))[:BATCH]).to(device)
    clear, masked = x.chunk(2)
    require(torch.equal(clear[:, :5], masked[:, :5]) and torch.equal(clear[:, 6:], masked[:, 6:])
            and (masked[:, 5] == data.GRAY/255.).all(), "mask placement")
    for batch in (clear, masked):
        torch.testing.assert_close(f6.probe(batch, "F6"), f6.probe(batch, "F6"), atol=0, rtol=0)
    for s in SEEDS:
        base = schedule(s, 800, EPOCHS)
        seq = indices(base, s, "mixed")
        require(all(torch.equal(a % 800, b) for a, b in zip(seq, base, strict=True)),
                "batch pairing")
        require(all((e < 800).all() for e in seq[:20]) and
                all(int((e >= 800).sum()) == 400 for e in seq[20:]) and
                (torch.bincount(torch.cat(seq), minlength=1600)[800:] == 10).all(), "mask imbalance")
    return dict(optimizer_updates=0, one_mask_only=True, paired_batches=True,
                repeated_gradients=True, future_target_only=True, fifth_to_all_four=True,
                masked_per_window=10)
