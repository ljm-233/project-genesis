# SPDX-FileCopyrightText: 2026 ljm-233
# SPDX-License-Identifier: AGPL-3.0-only
"""V7.1.6 paired robust-training: clean A vs one-of-two-epochs noisy B."""
from hashlib import sha256
from time import perf_counter

import torch

from experiments import motion_v61_train as f6
from experiments import motion_v2_train as engine
from experiments import motion_v716_data as data
from experiments.motion_v2_data import BATCH, SEEDS, require, schedule, schedule_hash
from experiments.motion_v716_data import NOISE_SCALE
from experiments.train_curriculum import initialization_sha

ARMS = ("A", "B")
WEIGHTS = f6.WEIGHTS["F6"]
K = 6
EPOCHS = 40
HALF_EPOCHS = 20
NOISE_SELECT_OFFSET = 71610
NOISE_VALUE_OFFSET = 71620


def runs():
    return [(s, arm) for s in SEEDS for arm in ARMS]


def _camera(x, jitter):
    return ((x+jitter).clamp(0, 1)*255).round()/255


def noise_masks(seed, n=None):
    """One noisy presentation per window in every adjacent second-half epoch pair.

    The choice is per pair of windows, so the two members of a pair share a mask
    and a noise map; the adjacent epoch receives the complement.
    """
    n = data.SIZES["train"]*200 if n is None else n
    require(n % 4 == 0 and n > 0, "need an even number of paired windows")
    n_pairs = n//2
    ids = torch.arange(n)
    out = []
    for pair_i in range((EPOCHS-HALF_EPOCHS)//2):
        gen = torch.Generator().manual_seed(NOISE_SELECT_OFFSET+seed*100+pair_i)
        perm = torch.randperm(n_pairs, generator=gen)
        first = torch.zeros(n_pairs, dtype=torch.bool)
        first[perm[:n_pairs//2]] = True
        out.append(first[ids//2].clone())
        out.append((~first)[ids//2].clone())
    require(len(out) == EPOCHS-HALF_EPOCHS, "wrong second half")
    return out


def noise_schedule_hash(seed, n=None):
    # Byte-identical to the former uint8 NumPy tobytes() digest, without importing NumPy.
    masks = noise_masks(seed, n)
    raw = bytes(torch.stack(masks).to(torch.uint8).flatten().tolist())
    return sha256(raw).hexdigest()


def noise_bank(seed, epoch_index, n_pairs):
    gen = torch.Generator().manual_seed(NOISE_VALUE_OFFSET+seed*1000+epoch_index)
    return torch.rand((n_pairs, 1, 64, 64), generator=gen)


def locks():
    n = data.SIZES["train"]*200
    return {str(s): dict(
        init=initialization_sha(engine.fresh(s)),
        order=schedule_hash(schedule(s, n, EPOCHS)),
        noise=noise_schedule_hash(s, n),
    ) for s in SEEDS}


def budget(arm, windows=None):
    windows = data.SIZES["train"]*200*EPOCHS if windows is None else windows
    out = dict(f6.budget("F6", windows))
    noisy = windows//4 if arm == "B" else 0
    out.update(noise_scale=NOISE_SCALE, noisy_windows=noisy,
               noise_pair_maps=noisy//2)
    return out


def bank(paths):
    return f6.clips([p[:11] for p in paths])


def _noisy_batch(batch, ids, epoch_noise, bank_noise):
    """Gather by original window ID on CPU, then mask frames on their device."""
    selected = epoch_noise[ids]
    count = int(selected.sum())
    if not count:
        return batch, 0, 0., 0., 0
    mask = selected.to(batch.device)
    jitter = bank_noise[ids//2].to(batch.device)*NOISE_SCALE
    last = batch[:, 5]
    changed = torch.where(mask[:, None, None, None], _camera(last, jitter), last)
    diff = (changed[mask]-last[mask]).double()
    out = batch.clone()
    out[:, 5] = changed
    return out, count, float(diff.sum()), float(diff.square().sum()), diff.numel()


def phase(model, obj, opt, x, order, weights, device, arm="A",
          epoch_offset=0, seed=None):
    require(arm in ARMS and len(weights) in (1, 5), "wrong arm or stage")
    masks = None
    if arm == "B" and epoch_offset >= HALF_EPOCHS:
        require(seed is not None and len(order) == EPOCHS-HALF_EPOCHS, "noise epoch map")
        masks = noise_masks(seed, len(x))
    if device == "cuda":
        start, end = (torch.cuda.Event(enable_timing=True) for _ in range(2))
        torch.cuda.synchronize()
        start.record()
    t0 = perf_counter()
    totals = torch.zeros(len(weights), device=device, dtype=torch.float64)
    steps = 0
    noise_windows = 0
    noise_sum = 0.
    noise_sq = 0.
    noise_pixels = 0
    n_pairs = len(x)//2
    for local_i, epoch in enumerate(order):
        epoch_noise = None
        if masks is not None:
            epoch_noise = masks[local_i]
            actual_epoch = epoch_offset+local_i
            bank_noise = noise_bank(seed, actual_epoch, n_pairs)
        for ids in epoch.split(BATCH):
            batch = x[ids].to(device)
            if epoch_noise is not None:
                batch, count, total, squared, pixels = _noisy_batch(
                    batch, ids, epoch_noise, bank_noise)
                noise_windows += count
                noise_sum += total
                noise_sq += squared
                noise_pixels += pixels
            opt.zero_grad(set_to_none=True)
            loss, parts, predictions = f6.loss_terms(model, obj, batch, K, weights)
            del predictions
            require(torch.isfinite(loss), "nonfinite loss")
            totals.add_(parts)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), engine.CLIP,
                                           error_if_nonfinite=True)
            opt.step()
            obj.update_target(model)
            steps += 1
    if device == "cuda":
        end.record()
        torch.cuda.synchronize()
    wall = perf_counter()-t0
    require(steps == len(order)*len(x)//BATCH, "wrong update count")
    if masks is not None:
        require(noise_windows == len(order)*len(x)//2, "wrong noisy window count")
    return dict(weights=weights, steps=steps, mean_by_horizon=(totals/steps).tolist(),
                last_loss=loss.item(), wall_s=wall, windows_per_s=steps*BATCH/wall,
                target_frames_per_s=steps*BATCH*len(weights)/wall,
                cuda_event_s=start.elapsed_time(end)/1000 if device == "cuda" else None,
                noise_windows=noise_windows,
                noise_mean=noise_sum/noise_pixels if noise_pixels else 0.,
                noise_rms=(noise_sq/noise_pixels)**.5 if noise_pixels else 0.,
                noise_pixels=noise_pixels)


def fit(x, seed, arm, order, device, path, expected, paired_midpoint=None):
    require(arm in ARMS and len(order) % 2 == 0 and len(x) % BATCH == 0,
            "bad paired training setup")
    require(schedule_hash(order) == expected["order"], "schedule mismatch")
    if device == "cuda":
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()
    t0 = perf_counter()
    model = engine.fresh(seed)
    init = initialization_sha(model)
    require(init == expected["init"], "pair init mismatch")
    if "noise" in expected:
        require(noise_schedule_hash(seed, len(x)) == expected["noise"],
                "noise schedule mismatch")
    model.to(device)
    obj = f6.v1.VisualObjective(model, ema_decay=engine.EMA).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=engine.LR, weight_decay=engine.DECAY)
    mid = len(order)//2
    require(mid == HALF_EPOCHS, "expected half at 1000 updates")
    first = phase(model, obj, opt, x, order[:mid], WEIGHTS[0], device,
                  arm="A", epoch_offset=0, seed=seed)
    midpoint = dict(online=initialization_sha(model), ema=initialization_sha(obj.target))
    require(paired_midpoint is None or midpoint == paired_midpoint, "A/B midpoint mismatch")
    second = phase(model, obj, opt, x, order[mid:], WEIGHTS[1], device,
                   arm=arm, epoch_offset=mid, seed=seed)
    counts = budget(arm, len(order)*len(x))
    require(first["steps"] == second["steps"] == counts["steps"]//2, "wrong updates")
    require(all(torch.isfinite(p).all() for p in model.parameters()), "nonfinite model")
    with path.open("xb") as stream:
        torch.save(model.cpu().state_dict(), stream)
    return dict(seed=seed, arm=arm, init=init, order=schedule_hash(order),
                midpoint=midpoint, weights=f6.v1.digest(path), phases=[first, second],
                arm_wall_s=perf_counter()-t0, fit_wall_s=first["wall_s"]+second["wall_s"],
                peak_allocated_bytes=torch.cuda.max_memory_allocated() if device == "cuda" else None,
                peak_reserved_bytes=torch.cuda.max_memory_reserved() if device == "cuda" else None,
                **counts)


def preflight(device):
    """Public synthetic zero-update check; also runs on CUDA when requested."""
    paths = list(data.family(*data.ANCHORS[0]))[:BATCH]
    ids = schedule(1, BATCH, EPOCHS)[HALF_EPOCHS]
    batch = bank(paths)[ids].to(device)
    original = batch.clone()
    mask = noise_masks(1, BATCH)[0]
    maps = noise_bank(1, HALF_EPOCHS, BATCH//2)
    noisy, count, total, squared, pixels = _noisy_batch(batch, ids, mask, maps)
    changed = (noisy[:, 5] != original[:, 5]).flatten(1).any(1)
    require(count == BATCH//2 and torch.equal(changed.cpu(), mask[ids])
            and pixels == count*64*64 and total > 0 and squared > 0,
            "B augmentation missed the scheduled windows")
    require(torch.equal(batch, original) and torch.equal(noisy[:, :5], original[:, :5])
            and torch.equal(noisy[:, 6:], original[:, 6:]), "augmentation leaked")
    model = engine.fresh(1).to(device)
    obj = f6.v1.VisualObjective(model, ema_decay=engine.EMA).to(device)
    before_online = initialization_sha(model)
    before_ema = initialization_sha(obj.target)
    for sample in (batch, noisy):
        model.zero_grad(set_to_none=True)
        loss, _, pred = f6.loss_terms(model, obj, sample, K, WEIGHTS[1])
        require(torch.isfinite(loss) and torch.isfinite(pred).all(), "nonfinite preflight")
        loss.backward()
        require(all(p.grad is not None and torch.isfinite(p.grad).all()
                    for p in model.parameters() if p.requires_grad), "bad preflight gradient")
    require(initialization_sha(model) == before_online, "online weights changed")
    require(initialization_sha(obj.target) == before_ema, "EMA weights changed")
    n = data.SIZES["train"]*200
    for seed in SEEDS:
        masks = noise_masks(seed, n)
        require(len(masks) == EPOCHS-HALF_EPOCHS, "wrong noise schedule")
        for i in range(0, len(masks), 2):
            a, b = masks[i], masks[i+1]
            require(bool((a ^ b).all()), "a window was not noisy exactly once")
            require(torch.equal(a[::2], a[1::2]) and torch.equal(b[::2], b[1::2]),
                    "pair masks differ")
            require(int(a.sum()) == n//2 and int(b.sum()) == n//2, "unbalanced noise")
    # Noise generation must not consume the global PyTorch RNG stream.
    torch.manual_seed(91)
    expected = torch.rand(4)
    torch.manual_seed(91)
    noise_masks(1, BATCH)
    noise_bank(1, HALF_EPOCHS, BATCH//2)
    require(torch.equal(expected, torch.rand(4)), "noise consumed global RNG")
    if device == "cuda":
        torch.cuda.synchronize()
    return dict(optimizer_updates=0, device=device, precision="fp32",
                online_unchanged=True, ema_unchanged=True,
                noisy_backward=True, noisy_batch_device=str(noisy.device),
                noisy_batch_windows=count, targets_unchanged=True,
                noise_once_per_window=True, noise_pair_shared=True,
                noise_independent_stream=True, noise_windows_per_epoch=n//2,
                weights=WEIGHTS, k=K, batch=BATCH, epochs=EPOCHS,
                steps_per_arm=2000, half_steps=1000)
