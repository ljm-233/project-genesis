# SPDX-FileCopyrightText: 2026 ljm-233
# SPDX-License-Identifier: AGPL-3.0-only
"""V7.2.3 four-arm visual representation alignment training."""
from hashlib import sha256
from time import perf_counter

import torch
from torch.nn import functional as F

from experiments import motion_v2_data as base
from experiments import motion_v2_train as engine
from experiments import motion_v61_train as f6
from experiments import motion_v716_train as base716
from experiments import motion_v723_data as data
from experiments.motion_v2_data import BATCH, require, schedule_hash
from experiments.motion_v716_data import NOISE_SCALE
from experiments.train_curriculum import initialization_sha

ARMS = ("A", "B", "C", "D")
WEIGHTS = f6.WEIGHTS["F6"]
K = 6
EPOCHS = 40
HALF_EPOCHS = 20
LAMBDA = .10
DIAG_STEPS = (1001, 1251, 1501, 1751, 2000)
SEEDS = base.SEEDS
ARM_ORDERS = ("ABCD", "BCDA", "CDAB", "DABC", "ABCD")


def runs():
    return [(seed, arm) for seed, order in zip(SEEDS, ARM_ORDERS, strict=True)
            for arm in order]


def noise_masks(seed, n=None):
    """V7.1.6 schedule: complementary adjacent second-half epoch pairs."""
    n = data.SIZES["train"]*200 if n is None else n
    require(n % 4 == 0 and n > 0, "need even paired windows")
    if EPOCHS == base716.EPOCHS and HALF_EPOCHS == base716.HALF_EPOCHS:
        # Reuse the V7.1.6 implementation directly in production; the local
        # loop remains only for public tests that patch the tiny schedule.
        return base716.noise_masks(seed, n)
    n_pairs = n//2
    ids = torch.arange(n)
    out = []
    for pair_i in range((EPOCHS-HALF_EPOCHS)//2):
        gen = torch.Generator().manual_seed(base716.NOISE_SELECT_OFFSET+seed*100+pair_i)
        perm = torch.randperm(n_pairs, generator=gen)
        first = torch.zeros(n_pairs, dtype=torch.bool)
        first[perm[:n_pairs//2]] = True
        out.append(first[ids//2].clone())
        out.append((~first)[ids//2].clone())
    require(len(out) == EPOCHS-HALF_EPOCHS, "wrong second half")
    return out


def noise_schedule_hash(seed, n=None):
    masks = noise_masks(seed, n)
    raw = bytes(torch.stack(masks).to(torch.uint8).flatten().tolist())
    return sha256(raw).hexdigest()


def noise_bank(seed, epoch_index, n_pairs):
    return base716.noise_bank(seed, epoch_index, n_pairs)


def bank(paths):
    return f6.clips([p[:11] for p in paths])


def locks():
    n = data.SIZES["train"]*200
    return {str(s): dict(
        init=initialization_sha(engine.fresh(s)),
        order=schedule_hash(base.schedule(s, n, EPOCHS)),
        noise=noise_schedule_hash(s, n),
    ) for s in SEEDS}


def budget(arm, windows=None):
    windows = data.SIZES["train"]*200*EPOCHS if windows is None else windows
    out = dict(f6.budget("F6", windows))
    noisy = windows//4 if arm in ("B", "C", "D") else 0
    aux_images = windows//2 if arm in ("C", "D") else 0
    out.update(
        noise_scale=NOISE_SCALE,
        noisy_windows=noisy,
        noise_pair_maps=noisy//2,
        aux_online_images=aux_images,
        aux_teacher_images=aux_images,
        aux_weighted_images=noisy if arm in ("C", "D") else 0,
    )
    return out


def _tensor_bytes_digest(digest, tensor):
    flat = tensor.detach().cpu().contiguous().reshape(-1)
    raw = flat.view(torch.uint8).reshape(-1)
    step = 1 << 20
    for start in range(0, raw.numel(), step):
        digest.update(bytes(raw[start:start+step].tolist()))


def optimizer_state_sha(optimizer):
    digest = sha256()
    state = optimizer.state_dict()
    for param_id in sorted(state["state"], key=lambda x: str(x)):
        item = state["state"][param_id]
        digest.update(str(param_id).encode())
        for name in sorted(item):
            value = item[name]
            if isinstance(value, torch.Tensor):
                digest.update(name.encode())
                _tensor_bytes_digest(digest, value)
            else:
                digest.update(name.encode()+repr(value).encode())
    for group in state["param_groups"]:
        digest.update(repr(sorted(group.items())).encode())
    return digest.hexdigest()


def _gradient_diagnostics(model, main_loss, weighted_aux, step_number, arm, mask):
    names = ("weight", "bias")
    params = [model.learned_image.weight, model.learned_image.bias]
    main_grads = torch.autograd.grad(main_loss, params, retain_graph=True,
                                     create_graph=False, allow_unused=False)
    has_aux = weighted_aux is not None
    aux_grads = (torch.autograd.grad(weighted_aux, params, retain_graph=True,
                                     create_graph=False, allow_unused=False)
                 if has_aux else None)
    out = dict(step=step_number, arm=arm,
               noisy_rows=int(mask.sum().item()) if mask is not None else 0,
               aux_defined=has_aux, main_loss=float(main_loss.detach()),
               aux_weighted=float(weighted_aux.detach()) if has_aux else None)
    for index, name in enumerate(names):
        main_norm = main_grads[index].detach().double().square().sum().sqrt().item()
        if has_aux:
            aux_grad = aux_grads[index].detach().double()
            aux_norm = aux_grad.square().sum().sqrt().item()
            dot = (main_grads[index].detach().double()*aux_grad).sum().item()
            out[name] = dict(
                main_norm=main_norm, aux_norm=aux_norm,
                aux_to_main_ratio=aux_norm/main_norm if main_norm > 0 else None,
                main_to_aux_ratio=main_norm/aux_norm if aux_norm > 0 else None,
                cosine=dot/(main_norm*aux_norm) if main_norm > 0 and aux_norm > 0 else None,
            )
        else:
            out[name] = dict(
                main_norm=main_norm, aux_norm=None,
                aux_to_main_ratio=None, main_to_aux_ratio=None, cosine=None,
            )
    return out


def phase(model, obj, opt, x, order, weights, device, arm="A",
          epoch_offset=0, seed=None):
    require(arm in ARMS and len(weights) in (1, 5), "wrong arm or stage")
    require(len(x) % BATCH == 0, "batch denominator")
    second_half = epoch_offset >= HALF_EPOCHS
    masks = None
    if second_half and arm in ("B", "C", "D"):
        require(seed is not None and len(order) == EPOCHS-HALF_EPOCHS,
                "noise epoch map")
        masks = noise_masks(seed, len(x))
    if device == "cuda":
        start, end = (torch.cuda.Event(enable_timing=True) for _ in range(2))
        torch.cuda.synchronize()
        start.record()
    t0 = perf_counter()
    totals = torch.zeros(len(weights), device=device, dtype=torch.float64)
    steps = 0
    main_loss_steps = []
    aux_unweighted_sum = 0.
    aux_weighted_sum = 0.
    aux_online_images = 0
    aux_teacher_images = 0
    aux_weighted_images = 0
    noise_windows = 0
    noise_sum = 0.
    noise_sq = 0.
    noise_pixels = 0
    diagnostics = []
    input_digest = sha256()
    input_digest_rows = 0
    n_pairs = len(x)//2
    updates_per_epoch = len(x)//BATCH
    step_base = epoch_offset*updates_per_epoch
    for local_i, epoch in enumerate(order):
        actual_epoch = epoch_offset+local_i
        epoch_noise = masks[local_i] if masks is not None else None
        bank_noise = (noise_bank(seed, actual_epoch, n_pairs)
                      if second_half and arm in ("B", "C", "D") else None)
        epoch_noisy_frames = []
        for ids in epoch.split(BATCH):
            clean_batch = x[ids].to(device)
            batch = clean_batch
            mask = None
            if epoch_noise is not None:
                batch, count, total, squared, pixels = base716._noisy_batch(
                    clean_batch, ids, epoch_noise, bank_noise)
                mask = epoch_noise[ids].to(device)
                require(count == int(mask.sum()), "noisy count mismatch")
                noise_windows += count
                noise_sum += total
                noise_sq += squared
                noise_pixels += pixels
                if count:
                    epoch_noisy_frames.append(batch[:, 5][mask].detach())
            opt.zero_grad(set_to_none=True)
            future, parts, predictions = f6.loss_terms(model, obj, batch, K, weights)
            del predictions
            require(bool(torch.isfinite(future).all()), "nonfinite main loss")
            require(bool(torch.isfinite(parts).all()), "nonfinite main parts")
            align = None
            weighted_aux = None
            if second_half and arm in ("C", "D") and LAMBDA != 0:
                student = model.encode_frame(batch[:, 5])[:, 4:]
                with torch.no_grad():
                    view = clean_batch[:, 5] if arm == "C" else batch[:, 5]
                    teacher = obj.target.encode_frame(view)[:, 4:]
                per_window = (student-teacher).square().mean(dim=(1, 2, 3))
                require(mask is not None, "missing noise mask for auxiliary loss")
                align = (per_window*mask.to(per_window.dtype)).mean()
                weighted_aux = LAMBDA*align
                require(bool(torch.isfinite(align).all())
                        and bool(torch.isfinite(weighted_aux).all()),
                        "nonfinite auxiliary loss")
                aux_online_images += len(batch)
                aux_teacher_images += len(batch)
                aux_weighted_images += int(mask.sum().item())
                loss = future+weighted_aux
            else:
                loss = future
            step_number = step_base+steps+1
            if step_number in DIAG_STEPS:
                diagnostics.append(_gradient_diagnostics(
                    model, future, weighted_aux, step_number, arm, mask))
            require(bool(torch.isfinite(loss).all()), "nonfinite total loss")
            totals.add_(parts.detach())
            main_loss_steps.append(float(future.detach()))
            if align is not None:
                aux_unweighted_sum += float(align.detach())
                aux_weighted_sum += float(weighted_aux.detach())
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), engine.CLIP,
                                           error_if_nonfinite=True)
            opt.step()
            obj.update_target(model)
            steps += 1
        if epoch_noisy_frames:
            epoch_frames = torch.cat(epoch_noisy_frames, 0)
            _tensor_bytes_digest(input_digest, epoch_frames)
            input_digest_rows += len(epoch_frames)
    if device == "cuda":
        end.record()
        torch.cuda.synchronize()
    wall = perf_counter()-t0
    require(steps == len(order)*updates_per_epoch, "wrong update count")
    if masks is not None:
        require(noise_windows == len(order)*len(x)//2, "wrong noisy window count")
    return dict(
        weights=weights, steps=steps, mean_by_horizon=(totals/steps).tolist(),
        main_loss_steps=main_loss_steps,
        aux_unweighted_mean=(aux_unweighted_sum/steps if steps else None),
        aux_weighted_mean=(aux_weighted_sum/steps if steps else None),
        aux_online_images=aux_online_images, aux_teacher_images=aux_teacher_images,
        aux_weighted_images=aux_weighted_images,
        gradient_diagnostics=diagnostics,
        last_loss=float(loss.detach()), wall_s=wall,
        windows_per_s=steps*BATCH/wall,
        target_frames_per_s=steps*BATCH*len(weights)/wall,
        cuda_event_s=start.elapsed_time(end)/1000 if device == "cuda" else None,
        noise_windows=noise_windows,
        noise_mean=noise_sum/noise_pixels if noise_pixels else 0.,
        noise_rms=(noise_sq/noise_pixels)**.5 if noise_pixels else 0.,
        noise_pixels=noise_pixels,
        noisy_student_input_sha256=(input_digest.hexdigest()
                                    if input_digest_rows else None),
        noisy_student_input_rows=input_digest_rows,
    )


def fit(x, seed, arm, order, device, path, expected, paired_midpoint=None):
    require(arm in ARMS and len(order) % 2 == 0 and len(x) % BATCH == 0,
            "bad training setup")
    require(schedule_hash(order) == expected["order"], "schedule mismatch")
    if device == "cuda":
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()
    t0 = perf_counter()
    model = engine.fresh(seed)
    init = initialization_sha(model)
    require(init == expected["init"], "init mismatch")
    require(noise_schedule_hash(seed, len(x)) == expected["noise"],
            "noise schedule mismatch")
    model.to(device)
    obj = f6.v1.VisualObjective(model, ema_decay=engine.EMA).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=engine.LR, weight_decay=engine.DECAY)
    mid = len(order)//2
    require(mid == HALF_EPOCHS, "expected half at 1000 updates")
    first = phase(model, obj, opt, x, order[:mid], WEIGHTS[0], device,
                  arm=arm, epoch_offset=0, seed=seed)
    midpoint = dict(online=initialization_sha(model), ema=initialization_sha(obj.target),
                    optimizer=optimizer_state_sha(opt))
    require(paired_midpoint is None or midpoint == paired_midpoint,
            "arm midpoint mismatch")
    second = phase(model, obj, opt, x, order[mid:], WEIGHTS[1], device,
                   arm=arm, epoch_offset=mid, seed=seed)
    counts = budget(arm, len(order)*len(x))
    require(first["steps"] == second["steps"] == counts["steps"]//2,
            "wrong updates")
    require(all(torch.isfinite(p).all() for p in model.parameters()),
            "nonfinite model")
    with path.open("xb") as stream:
        torch.save(model.cpu().state_dict(), stream)
    return dict(
        seed=seed, arm=arm, init=init, order=schedule_hash(order),
        midpoint=midpoint, weights=f6.v1.digest(path),
        phases=[first, second], arm_wall_s=perf_counter()-t0,
        fit_wall_s=first["wall_s"]+second["wall_s"],
        peak_allocated_bytes=(torch.cuda.max_memory_allocated()
                              if device == "cuda" else None),
        peak_reserved_bytes=(torch.cuda.max_memory_reserved()
                             if device == "cuda" else None),
        noisy_student_input_sha256=second["noisy_student_input_sha256"],
        noise=noise_schedule_hash(seed, len(x)),
        **counts,
    )


def preflight(device):
    """Public synthetic zero-update check including B/C/D noise auxiliary branches."""
    paths = list(data.family(*data.ANCHORS[0]))[:BATCH]
    x = bank(paths)
    ids = torch.arange(BATCH)
    mask = noise_masks(1, BATCH)[0]
    maps = noise_bank(1, HALF_EPOCHS, BATCH//2)
    clean = x.to(device)
    noisy, count, total, squared, pixels = base716._noisy_batch(
        clean, ids, mask, maps)
    require(count == BATCH//2 and pixels == count*64*64 and total > 0 and squared > 0,
            "noise augmentation missed")
    require(torch.equal(clean[:, :6], x.to(device)[:, :6])
            and torch.equal(clean[:, 6:], x.to(device)[:, 6:]),
            "clean bank mutated")
    require(torch.equal(noisy[:, :5], clean[:, :5])
            and torch.equal(noisy[:, 6:], clean[:, 6:]), "augmentation leaked")
    require(not torch.equal(clean[:, 5], noisy[:, 5]),
            "last frame noise did not change pixels")
    model = engine.fresh(1).to(device)
    obj = f6.v1.VisualObjective(model, ema_decay=engine.EMA).to(device)
    before_online = initialization_sha(model)
    before_ema = initialization_sha(obj.target)
    with torch.no_grad():
        reencoded = model.encode_frame(noisy[:, 5])[:, 4:]
        forward_l = model.encode_frame(noisy[:, :6].flatten(0, 1)).reshape(
            BATCH, 6, 16, 32, 32)[:, -1, 4:]
        reencode_max_abs_diff = float((reencoded-forward_l).abs().max())
    require(torch.isfinite(torch.tensor(reencode_max_abs_diff))
            and reencode_max_abs_diff <= 1e-4, "re-encoding drift")
    results = {}
    repeat_max_abs_diff = 0.
    for arm in ("A", "B", "C", "D"):
        batch = noisy if arm in ("B", "C", "D") else clean
        def arm_loss():
            future, parts, pred = f6.loss_terms(model, obj, batch, K, WEIGHTS[1])
            align = None
            if arm in ("C", "D"):
                student = model.encode_frame(batch[:, 5])[:, 4:]
                with torch.no_grad():
                    view = clean[:, 5] if arm == "C" else batch[:, 5]
                    teacher = obj.target.encode_frame(view)[:, 4:]
                per_window = (student-teacher).square().mean(dim=(1, 2, 3))
                aux_mask = mask.to(device)
                align = (per_window*aux_mask.to(per_window.dtype)).mean()
                if arm == "D":
                    require(float(per_window.detach().abs().max()) == 0.,
                            "D not zero at initialization")
            loss = future + LAMBDA*align if align is not None else future
            require(torch.isfinite(loss) and torch.isfinite(pred).all(),
                    "nonfinite preflight")
            return loss, future, align
        model.zero_grad(set_to_none=True)
        loss, future, align = arm_loss()
        loss.backward()
        first_grads = {name: p.grad.detach().clone() for name, p in model.named_parameters()
                       if p.requires_grad}
        require(all(torch.isfinite(g).all() for g in first_grads.values()),
                "bad preflight gradient")
        model.zero_grad(set_to_none=True)
        loss2, future2, align2 = arm_loss()
        require(torch.equal(loss.detach(), loss2.detach()), "repeat loss changed")
        loss2.backward()
        second_grads = {name: p.grad.detach() for name, p in model.named_parameters()
                        if p.requires_grad}
        for name, grad in first_grads.items():
            require(torch.equal(grad, second_grads[name]), "repeat gradient changed")
            repeat_max_abs_diff = max(
                repeat_max_abs_diff, float((grad-second_grads[name]).abs().max()))
        results[arm] = dict(main=float(future.detach()),
                            aux=float(align.detach()) if align is not None else None)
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
            require(int(a.sum()) == n//2 and int(b.sum()) == n//2,
                    "unbalanced noise")
    torch.manual_seed(91)
    expected = torch.rand(4)
    torch.manual_seed(91)
    noise_masks(1, BATCH)
    noise_bank(1, HALF_EPOCHS, BATCH//2)
    require(torch.equal(expected, torch.rand(4)), "noise consumed global RNG")
    if device == "cuda":
        torch.cuda.synchronize()
    return dict(
        optimizer_updates=0, device=device, precision="fp32",
        online_unchanged=True, ema_unchanged=True,
        noisy_backward=True, noisy_batch_device=str(noisy.device),
        noisy_batch_windows=count, targets_unchanged=True,
        noise_once_per_window=True, noise_pair_shared=True,
        noise_independent_stream=True, noise_windows_per_epoch=n//2,
        c_aux_nonzero=results["C"]["aux"] is not None and results["C"]["aux"] > 0,
        d_aux_zero_at_init=results["D"]["aux"] == 0.,
        a_clean_input=bool(torch.equal(clean, x.to(device))),
        arms=list(ARMS), weights=WEIGHTS, k=K, batch=BATCH, epochs=EPOCHS,
        steps_per_arm=2000, half_steps=1000,
        reencode_max_abs_diff=reencode_max_abs_diff,
        repeated_gradient_max_abs_diff=repeat_max_abs_diff,
    )
