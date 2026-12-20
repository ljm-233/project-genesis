# SPDX-FileCopyrightText: 2026 ljm-233
# SPDX-License-Identifier: AGPL-3.0-only
"""V7.2.2 negative-value arrangement, brightness visibility and motion diagnostics."""
import hashlib

import torch
from torch.nn import functional as F

from experiments import motion_v4_score as v4_score
from experiments import motion_v710 as old
from experiments import motion_v714 as fixture
from experiments import motion_v721 as prev
from experiments.motion_v710 import require, v7

VERSION = "genesis-motion-v7.2.2"
PERM_SEEDS = (72201, 72202, 72203)
MAIN_BRANCHES = ("S", "W", "T", "X")
BRIGHTNESS_GROUPS = ("Full", "BG", "FG", "Rand")
MOTION_CATEGORIES = v4_score.CATEGORIES
COMPARISONS = ("A_minus_S", "W_minus_S", "T_minus_S", "A_minus_X")
REJECT_KEYS = prev.REJECT_KEYS

RULES = dict(
    history=6,
    horizon=8,
    batch=24,
    radius_m=.25,
    pairs=300,
    seeds=[1, 2, 3, 4, 5],
    noise_seed=715,
    last_positive=.06,
    new_noise_seeds=[72101, 72102, 72103],
    constant_jitter=.03,
    perm_seeds=list(PERM_SEEDS),
    main_gap=15,
    coverage_rule="raw_minus_all_second_rejected_pairs",
    perm_min_votes=2,
    min_seeds=4,
    norm_atol=1e-6,
    norm_rtol=1e-5,
    budget_paths=21,
    budget_full_paths=8,
    budget_h3_forks=13,
    budget_windows=63000,
    budget_future_steps=387000,
    main_step=6,
)

ANCHORS = {
    "groups": {
        "A": {"clear": True, "6": [134, 196, 100, 243, 143], "8": [8, 90, 17, 165, 56]},
        "N": {"clear": True, "6": [97, 108, 51, 116, 108], "8": [0, 10, 11, 0, 11]},
        "Full": {"clear": False, "6": [0, 5, 6, 0, 52], "8": [0, 0, 0, 0, 5]},
        "Rand": {"clear": False, "6": [2, 12, 8, 0, 63], "8": [0, 0, 0, 0, 6]},
    },
    "fast_hits_h6": {
        "A": [228, 245, 245, 254, 206],
        "N": [149, 129, 202, 131, 209],
    },
}


def tensor_sha256(tensor):
    """Hash raw CPU tensor bytes without requiring NumPy."""
    require(isinstance(tensor, torch.Tensor) and tensor.device.type == "cpu",
            "CPU tensor required for digest")
    raw = tensor.contiguous().view(torch.uint8).reshape(-1)
    digest = hashlib.sha256()
    step = 1 << 20
    for start in range(0, raw.numel(), step):
        digest.update(bytes(raw[start:start+step].tolist()))
    return digest.hexdigest()


def digest_keys(keys):
    """Recompute key digests from CPU int32 tables."""
    require(sorted(keys) == list(PERM_SEEDS), "key seed inventory")
    digests = {}
    for seed in PERM_SEEDS:
        table = keys[seed]
        require(isinstance(table, torch.Tensor) and table.dtype == torch.int32
                and table.device.type == "cpu" and table.ndim == 3
                and table.shape[1:] == (4, 1024), "bad key table")
        digests[seed] = tensor_sha256(table)
    return digests


def generate_keys(n_pairs):
    """Fixed spatial keys: pair 0..n-1, channel 0..3, randperm(1024)."""
    require(isinstance(n_pairs, int) and n_pairs > 0, "positive pair count required")
    keys = {}
    for seed in PERM_SEEDS:
        generator = torch.Generator().manual_seed(seed)
        table = torch.empty((n_pairs, 4, 1024), dtype=torch.int32)
        for pair in range(n_pairs):
            for channel in range(4):
                table[pair, channel] = torch.randperm(1024, generator=generator).to(torch.int32)
        keys[seed] = table
    return keys, digest_keys(keys)


def batch_keys(table, start, size, device):
    """Index the CPU key table on its own device, then transfer the batch."""
    pairs = torch.arange(start, start + size, device=table.device, dtype=torch.long) // 2
    return table.index_select(0, pairs).to(device)


def _permute_magnitudes(m, keys):
    """Permute only the positive-support entries of m per row using integer keys."""
    neg = m > 0
    nonneg = ~neg
    index = torch.arange(1024, device=m.device, dtype=torch.long).view(1, 1, 1024).expand_as(m)
    target_order = torch.argsort(index + 1024*nonneg.long(), dim=-1)
    source_order = torch.argsort(keys.to(device=m.device, dtype=torch.long)
                                 + 1024*nonneg.long(), dim=-1)
    gathered = torch.gather(m, -1, source_order)
    inv_target = torch.argsort(target_order, dim=-1)
    return torch.gather(gathered, -1, inv_target)


def build_fork_variants(r, keys):
    """Construct S/W/T/X FP32 raw-channel forks and verify FP64 algebra."""
    require(r.ndim == 4 and r.shape[1:] == (4, 32, 32), "expected (B,4,32,32) raw")
    require(keys.shape[:2] == (len(r), 4) and keys.shape[-1] == 1024, "key shape")
    batch = len(r)
    r64 = r.double().reshape(batch, 4, 1024)
    m = torch.clamp(-r64, min=0)
    mpi = _permute_magnitudes(m, keys)
    neg = m > 0
    norm_m = torch.linalg.vector_norm(m, dim=-1)
    delta_perm = m - mpi
    norm_diff = torch.linalg.vector_norm(delta_perm, dim=-1)
    d = 0.5*norm_diff
    alpha = torch.where(norm_m > 0, d/norm_m, torch.zeros_like(d))
    require(bool((alpha <= 0.5**.5+1e-12).all()), "alpha bound failed")
    variants64 = {
        "S": r64 + delta_perm/2,
        "W": r64 + alpha[..., None]*m,
        "T": r64 - alpha[..., None]*m,
        "X": torch.where(neg, -mpi, r64),
    }
    for name, value in variants64.items():
        require(torch.equal(value < 0, neg), f"{name} negative support changed")
        require(torch.equal(value[~neg], r64[~neg]), f"{name} changed nonnegative cells")
    require(bool(torch.isfinite(mpi).all()) and bool((mpi >= 0).all()), "Mpi invalid")
    torch.testing.assert_close(torch.clamp(-variants64["S"], min=0).sum(-1), m.sum(-1),
                               atol=1e-8, rtol=1e-8)
    require(torch.equal(torch.sort(mpi, dim=-1).values, torch.sort(m, dim=-1).values),
            "X histogram changed")
    torch.testing.assert_close(torch.clamp(-variants64["W"], min=0),
                               (1-alpha[..., None])*m, atol=1e-8, rtol=1e-8)
    torch.testing.assert_close(torch.clamp(-variants64["T"], min=0),
                               (1+alpha[..., None])*m, atol=1e-8, rtol=1e-8)
    require(torch.equal(torch.clamp(-variants64["X"], min=0), mpi), "X where mismatch")
    zero_dose = (norm_m == 0) | (norm_diff == 0)
    for value in variants64.values():
        require(torch.equal(value[zero_dose], r64[zero_dose]), "zero dose changed")
    target_norm = {"S": d, "W": d, "T": d, "X": 2*d}
    variants, branch_max_abs, branch_max_rel = {}, {}, {}
    for name, value in variants64.items():
        value32 = value.reshape(batch, 4, 32, 32).to(torch.float32)
        require(bool(torch.isfinite(value32).all()), "nonfinite fork raw")
        actual = value32.double().reshape(batch, 4, 1024)-r64
        actual_norm = torch.linalg.vector_norm(actual, dim=-1)
        target = target_norm[name]
        torch.testing.assert_close(actual_norm, target, atol=RULES["norm_atol"],
                                   rtol=RULES["norm_rtol"])
        abs_err = (actual_norm-target).abs()
        branch_max_abs[name] = float(abs_err.max()) if batch else 0.0
        rel_mask = target > 1e-8
        if bool(rel_mask.any()):
            branch_max_rel[name] = float((abs_err[rel_mask]/target[rel_mask]).max())
        else:
            branch_max_rel[name] = None
        variants[name] = value32
    moved = neg & (mpi != m)
    stats = dict(
        units=batch*4,
        zero_dose_units=int(zero_dose.sum()),
        negative_units=int(norm_m.gt(0).sum()),
        negative_cells=int(neg.sum()),
        moved_cells=int(moved.sum()),
        branch_max_abs_error=branch_max_abs,
        branch_max_rel_error=branch_max_rel,
    )
    alphas = dict(all=alpha.reshape(-1).detach().cpu(),
                  negative=alpha[norm_m > 0].detach().cpu())
    return variants, stats, alphas


def brightness_inputs(case):
    x = case["clean"][:, 5].clone()
    y = old.camera(x, RULES["constant_jitter"])
    bg_last = torch.where(x == 0, y, x)
    fg_last = torch.where(x > 0, y, x)
    full_last = y
    rand_last = case["noisy_last"].clone()
    require(bool(torch.isfinite(x).all()) and bool(((x == 0) | (x > 0)).all()),
            "brightness partition requires binary observed x")
    require(torch.equal(torch.where(x == 0, bg_last, fg_last), full_last),
            "BG/FG do not recombine to Full")
    last = dict(Full=full_last, BG=bg_last, FG=fg_last, Rand=rand_last)

    def pixel_stats(name, value, mask):
        diff = value.double()-x.double()
        x_steps = torch.round(x.double()*255).to(torch.int64)
        value_steps = torch.round(value.double()*255).to(torch.int64)
        increments = value_steps-x_steps
        changed = increments != 0
        in_mask = changed & mask
        mask_pixels = int(mask.sum())
        changed_pixels = int(in_mask.sum())
        vals = diff[in_mask]
        steps = increments[in_mask]
        levels = []
        if len(steps):
            unique, counts = torch.unique(steps, sorted=True, return_counts=True)
            levels = [dict(value=float(v)/255.0, steps=int(v), count=int(c))
                      for v, c in zip(unique.tolist(), counts.tolist(), strict=True)]
        masked_vals = diff[mask]
        return dict(
            mask_pixels=mask_pixels,
            changed_pixels=changed_pixels,
            changed_fraction_of_mask=changed_pixels/mask_pixels if mask_pixels else None,
            changed_fraction_of_image=changed_pixels/diff.numel(),
            mean_diff=float(diff.mean()),
            rms_diff=float(diff.square().mean().sqrt()),
            mask_mean_diff=float(masked_vals.mean()) if mask_pixels else None,
            mask_rms_diff=float(masked_vals.square().mean().sqrt()) if mask_pixels else None,
            changed_mean_diff=float(vals.mean()) if len(vals) else None,
            changed_rms_diff=float(vals.square().mean().sqrt()) if len(vals) else None,
            changed_squared_sum=float(vals.square().sum()) if len(vals) else 0.0,
            changed_mean_increment=float(steps.double().mean().item()/255.0)
            if len(steps) else None,
            changed_rms_increment=float(steps.double().square().mean().sqrt().item()/255.0)
            if len(steps) else None,
            increment_min=float(steps.min().item()/255.0) if len(steps) else None,
            increment_max=float(steps.max().item()/255.0) if len(steps) else None,
            increment_min_steps=int(steps.min()) if len(steps) else None,
            increment_max_steps=int(steps.max()) if len(steps) else None,
            increment_levels=levels,
        )

    stats = {
        "Full": pixel_stats("Full", full_last, torch.ones_like(x, dtype=torch.bool)),
        "BG": pixel_stats("BG", bg_last, x == 0),
        "FG": pixel_stats("FG", fg_last, x > 0),
        "Rand": pixel_stats("Rand", rand_last, torch.ones_like(x, dtype=torch.bool)),
    }
    return dict(last=last, stats=stats)


def brightness_history(case, brightness, name, sl=slice(None)):
    x = case["clean"][sl].clone()
    x[:, -1] = brightness["last"][name][sl]
    return x


def prepare_inputs(case):
    base = prev.prepare_inputs(case)
    keys, digests = generate_keys(len(case["clean"])//2)
    brightness = brightness_inputs(case)
    return dict(base=base, keys=keys, key_digests=digests, brightness=brightness)


def rollout_continuous(model, x, update_plus, base_plus):
    require(x.ndim == 5 and x.shape[1:] == (6, 1, 64, 64), "expected six frames")
    h = x.new_zeros(len(x), model.hidden_channels, 32, 32)
    for frame in x[:, :-1].unbind(1):
        h = model._update(model._encode(frame), h, None)
    z = model._encode(x[:, -1])
    update_input = z
    base_input = z
    forecasts, memories = [], []
    for step in range(RULES["horizon"]):
        h = model._update(update_input, h, None)
        z = base_input + model.predict_delta(h)
        forecasts.append(z)
        memories.append(h)
        if step < RULES["horizon"]-1:
            update_input = prev.transform(z, "lower") if update_plus else z
            base_input = prev.transform(z, "lower") if base_plus else z
    return torch.stack(forecasts, 1), torch.stack(memories, 1)


def fork_star(model, z_a, h_a, r_star):
    require(z_a.shape[1:] == (8, 16, 32, 32) and h_a.shape[1:] == (8, 16, 32, 32),
            "expected eight-step A")
    require(r_star.shape == (len(z_a), 4, 32, 32), "raw fork shape")
    z3, h3 = z_a[:, 2], h_a[:, 2]
    z_star = torch.cat((r_star, z3[:, 4:].clone()), 1)
    require(torch.equal(z_star[:, 4:], z3[:, 4:]), "fork changed L3")
    h4 = model._update(z_star, h3, None)
    z4 = z_star + model.predict_delta(h4)
    forecasts, memories = [z4], [h4]
    for _ in range(4):
        h4 = model._update(z4, h4, None)
        z4 = z4 + model.predict_delta(h4)
        forecasts.append(z4)
        memories.append(h4)
    z_all = torch.cat((z_a[:, :3], torch.stack(forecasts, 1)), 1)
    h_all = torch.cat((h_a[:, :3], torch.stack(memories, 1)), 1)
    return z_all, h_all


def _motion_vectors(case, arrays):
    xy, valid = arrays["xy"], arrays["valid"]
    n = len(xy)
    center = case["center"].double().cpu()
    velocity = case["velocity"].double().cpu()
    speed = case["speed"].double().cpu()
    unit = velocity/speed[:, None]
    normal = torch.stack((-unit[:, 1], unit[:, 0]), 1)
    rows = {}
    for step in range(8):
        cur = xy[:, step]
        cur_valid = valid[:, step]
        if step == 0:
            before = center
            before_valid = torch.ones(n, dtype=torch.bool)
        else:
            before = xy[:, step-1]
            before_valid = valid[:, step-1]
        delta = cur-before
        forward = (delta*unit).sum(-1)
        codes = v4_score.categories(delta.unsqueeze(1), unit).squeeze(1)
        linked = cur_valid & before_valid
        truth = case["targets"][step].double().cpu()
        error = cur-truth
        longitudinal = (error*unit).sum(-1)
        lateral = (error*normal).sum(-1).abs()
        rows[str(step+1)] = dict(
            codes=codes, forward=forward, stride=forward/speed,
            linked=linked, endpoint_valid=cur_valid,
            longitudinal=longitudinal, lateral=lateral,
        )
    return rows


def motion_summary(case, arrays):
    slow = case["slow"].bool().cpu()
    rows = _motion_vectors(case, arrays)
    out = {}
    for step, row in rows.items():
        out[step] = {}
        for name, select in (("slow", slow), ("fast", ~slow)):
            mask = select
            categories = {cat: int(((row["codes"] == idx) & mask).sum())
                          for idx, cat in enumerate(MOTION_CATEGORIES)}
            linked = row["linked"] & mask
            valid = row["endpoint_valid"] & mask
            fwd = row["forward"][linked]
            stride = row["stride"][linked]
            long_err = row["longitudinal"][valid]
            lat_err = row["lateral"][valid]
            out[step][name] = dict(
                n=int(mask.sum()),
                categories=categories,
                endpoint_valid=int(valid.sum()),
                both_endpoints_valid=int(linked.sum()),
                forward_mean_m=float(fwd.mean()) if len(fwd) else None,
                stride_mean=float(stride.mean()) if len(stride) else None,
                longitudinal_error_mean_m=float(long_err.mean()) if len(long_err) else None,
                lateral_abs_error_mean_m=float(lat_err.mean()) if len(lat_err) else None,
            )
            require(sum(categories.values()) == int(mask.sum()), "motion denominator")
    return out


def _brightness_motion_diff(case, arrays):
    slow = case["slow"].bool().cpu()
    ref = _motion_vectors(case, arrays["clear", "A"])
    out = {}
    for group in BRIGHTNESS_GROUPS:
        rows = _motion_vectors(case, arrays["brightness", group])
        out[group] = {}
        for step in map(str, range(1, 9)):
            out[group][step] = {}
            for name, select in (("slow", slow), ("fast", ~slow)):
                common = ref[step]["linked"] & rows[step]["linked"] & select
                n = int(common.sum())
                diff = (rows[step]["forward"][common]-ref[step]["forward"][common]) if n else None
                out[group][step][name] = dict(
                    n=n, forward_diff_mean_m=float(diff.mean()) if n else None)
    return out


def _brightness_contrasts(scores):
    clean = scores["clear"]["A"]
    bright = scores["brightness"]
    out = {}
    metrics = ("double", "hits", "slow_hits", "fast_hits", "valid")

    def values(row):
        return dict(double=row["double"], hits=row["hits"],
                    slow_hits=row["slow"]["hits"], fast_hits=row["fast"]["hits"],
                    valid=row["valid"])

    for step in map(str, range(1, 9)):
        base = values(clean[step])
        rows = {}
        for group in BRIGHTNESS_GROUPS:
            vals = values(bright[group][step])
            rows[group] = {key: vals[key]-base[key] for key in metrics}
        rows["interaction_Full_BG_FG_A"] = {
            key: values(bright["Full"][step])[key]-values(bright["BG"][step])[key]
            -values(bright["FG"][step])[key]+base[key]
            for key in metrics
        }
        out[step] = rows
    return out


def _signed_summary(signed_arrays, slow):
    out = {}
    for step in range(8):
        label = str(step+1)
        out[label] = {}
        for name, select in (("overall", torch.ones(len(slow), dtype=torch.bool)),
                             ("slow", slow), ("fast", ~slow)):
            row = {}
            for key in ("R", "L", "h"):
                stats = prev._stats(signed_arrays[key][:, step], select)
                row[key] = dict(n=stats["n"], rms_mean=stats["mean"], rms_p95=stats["p95"])
            out[label][name] = row
    return out


def _section3(scores, arrays, signed_arrays, negative_arrays, slow):
    clear = scores["clear"]
    contrasts = {}
    histograms = {}
    for step in map(str, range(1, 9)):
        idx = int(step)-1
        vals = {}
        for arm in ("A", "N", "N3", "U_minus", "P_minus"):
            row = clear[arm][step]
            vals[arm] = dict(double=row["double"], fast_hits=row["fast"]["hits"],
                             slow_hits=row["slow"]["hits"], valid=row["valid"])
        contrasts[step] = {
            "A_minus_N": {k: vals["A"][k]-vals["N"][k] for k in vals["A"]},
            "A_minus_N3": {k: vals["A"][k]-vals["N3"][k] for k in vals["A"]},
            "Uminus_minus_A": {k: vals["U_minus"][k]-vals["A"][k] for k in vals["A"]},
            "Pminus_minus_A": {k: vals["P_minus"][k]-vals["A"][k] for k in vals["A"]},
            "interaction": {k: vals["N"][k]-vals["U_minus"][k]
                            -vals["P_minus"][k]+vals["A"][k] for k in vals["A"]},
        }
        flags = torch.stack([
            arrays["clear", "A"]["hits"][:, idx],
            arrays["clear", "U_minus"]["hits"][:, idx],
            arrays["clear", "P_minus"]["hits"][:, idx],
            arrays["clear", "N"]["hits"][:, idx],
        ], 1)
        pair_flags = flags[::2] & flags[1::2]
        codes = (pair_flags.to(torch.long) * torch.tensor([8, 4, 2, 1])).sum(1)
        counts = [int((codes == k).sum()) for k in range(16)]
        both_damaged = counts[8]+counts[9]
        joint_recovery = counts[9]
        interaction_hist = sum(
            int(count)*((mask >> 3 & 1)-((mask >> 2) & 1)-((mask >> 1) & 1)+(mask & 1))
            for mask, count in enumerate(counts))
        require(interaction_hist == contrasts[step]["interaction"]["double"],
                "histogram interaction mismatch")
        histograms[step] = dict(counts=counts, both_single_damaged=both_damaged,
                                joint_recovery=joint_recovery,
                                interaction_from_histogram=interaction_hist)
    regions = _negative_regions(negative_arrays, slow)
    return dict(contrasts=contrasts, histograms=histograms,
                signed_interaction_rms=_signed_summary(signed_arrays, slow),
                negative_regions=regions)


def _negative_region_batch(z_a, case, sl):
    batch = len(z_a)
    device = z_a.device
    raw = z_a[:, :, :4]
    gray = F.pixel_shuffle(raw.reshape(batch*8, 4, 32, 32), 2).reshape(batch, 8, 64, 64)
    require(bool(torch.isfinite(gray).all()), "nonfinite pixel_shuffle R")
    cur = case["future_frames"][sl].to(device=device, dtype=torch.float32)
    prev_frame = torch.cat((case["clean"][sl][:, 5:6].to(device=device, dtype=torch.float32),
                            cur[:, :-1]), 1)
    require(cur.shape == (batch, 8, 1, 64, 64), "future frame shape")

    def dilate(mask):
        flat = mask.reshape(-1, 1, 64, 64).float()
        return (F.max_pool2d(flat, kernel_size=5, stride=1, padding=2) > 0).reshape_as(mask)

    cur_d = dilate(cur > 0).squeeze(2)
    prev_d = dilate(prev_frame > 0).squeeze(2)
    masks = (cur_d, prev_d & ~cur_d, ~(cur_d | prev_d))
    require(bool((sum(m.to(torch.long) for m in masks) == 1).all()), "region partition")
    neg = gray < 0
    square = torch.where(neg, gray.double().square(), torch.zeros_like(gray, dtype=torch.float64))
    total = square.sum((-1, -2))
    areas, counts, energies = [], [], []
    for mask in masks:
        area = mask.sum((-1, -2)).to(torch.int64)
        count = (mask & neg).sum((-1, -2)).to(torch.int64)
        energy = torch.where(mask, square, torch.zeros_like(square)).sum((-1, -2))
        areas.append(area.cpu())
        counts.append(count.cpu())
        energies.append(energy.cpu())
    require(bool((sum(areas) == 64*64).all()), "region area conservation")
    require(torch.equal(sum(counts), neg.sum((-1, -2)).to(torch.int64).cpu()),
            "region pixel conservation")
    torch.testing.assert_close(sum(energies), total.cpu(), atol=1e-7, rtol=1e-7)
    return torch.stack(areas, -1), torch.stack(counts, -1), torch.stack(energies, -1), total.cpu()


def _negative_regions(negative_arrays, slow):
    areas = torch.cat(negative_arrays["areas"], 0)
    counts = torch.cat(negative_arrays["counts"], 0)
    energies = torch.cat(negative_arrays["energies"], 0)
    totals = torch.cat(negative_arrays["total"], 0)
    names = ("current", "previous_exclusive", "other")
    out = {}
    for step in range(8):
        label = str(step+1)
        out[label] = {}
        for speed_name, select in (("overall", torch.ones(len(slow), dtype=torch.bool)),
                                   ("slow", slow), ("fast", ~slow)):
            row = {}
            total_energy = float(totals[select, step].sum())
            for index, region in enumerate(names):
                area = float(areas[select, step, index].sum())
                count = int(counts[select, step, index].sum())
                energy = float(energies[select, step, index].sum())
                row[region] = dict(
                    n=int(select.sum()),
                    area_sum=int(area),
                    area_mean=area/int(select.sum()) if int(select.sum()) else None,
                    negative_pixels_sum=count,
                    negative_pixels_mean=(count/int(select.sum())
                                          if int(select.sum()) else None),
                    negative_energy_sum=energy,
                    negative_energy_mean=(energy/int(select.sum())
                                          if int(select.sum()) else None),
                    energy_fraction=(energy/total_energy
                                     if area > 0 and total_energy > 0 else None),
                    negative_rms=(energy/area)**0.5 if area > 0 else None,
                )
            out[label][speed_name] = row
    return out


def main_seed(scores, arrays):
    gap = RULES["main_gap"]
    step_index = RULES["main_step"]-1
    perms = {}
    supporting_perms = 0
    raw_perms = 0
    coverage_sensitive = []
    for perm in PERM_SEEDS:
        names = {
            "A_minus_S": ("A", f"S_{perm}"),
            "W_minus_S": (f"W_{perm}", f"S_{perm}"),
            "T_minus_S": (f"T_{perm}", f"S_{perm}"),
            "A_minus_X": ("A", f"X_{perm}"),
        }
        comparisons = {}
        raw_diffs = []
        conservative = []
        for key, (first, second) in names.items():
            a_hits = arrays["clear", first]["hits"][:, step_index]
            a_valid = arrays["clear", first]["valid"][:, step_index]
            b_hits = arrays["clear", second]["hits"][:, step_index]
            b_valid = arrays["clear", second]["valid"][:, step_index]
            first_double = a_hits[::2] & a_hits[1::2]
            second_double = b_hits[::2] & b_hits[1::2]
            raw_diff = int(first_double.sum()-second_double.sum())
            second_pair_valid = b_valid[::2] & b_valid[1::2]
            # Bound against every unanswered pair, even when first also missed.
            rejected_pairs = int((~second_pair_valid).sum())
            conservative_diff = raw_diff - rejected_pairs
            comparisons[key] = dict(
                first=first,
                second=second,
                orientation="first_to_second",
                double_first=int(first_double.sum()),
                double_second=int(second_double.sum()),
                raw=raw_diff,
                second_rejected_pairs=rejected_pairs,
                conservative=conservative_diff,
                gained=int((~a_hits & b_hits).sum()),
                lost=int((a_hits & ~b_hits).sum()),
                valid_to_reject=int((a_valid & ~b_valid).sum()),
                reject_to_valid=int((~a_valid & b_valid).sum()),
            )
            raw_diffs.append(raw_diff)
            conservative.append(conservative_diff)
        raw_pass = min(raw_diffs) >= gap
        conservative_pass = min(conservative) >= gap
        location_vote = bool(raw_pass and conservative_pass)
        sensitive = bool(raw_pass and not conservative_pass)
        if location_vote:
            supporting_perms += 1
        if raw_pass:
            raw_perms += 1
        if sensitive:
            coverage_sensitive.append(perm)
        perms[str(perm)] = dict(
            comparisons=comparisons, raw_pass=bool(raw_pass),
            conservative_pass=bool(conservative_pass),
            location_vote=location_vote, coverage_sensitive=sensitive,
        )
    return dict(
        permutations=perms,
        location_votes=supporting_perms,
        raw_votes=raw_perms,
        seed_vote=supporting_perms >= RULES["perm_min_votes"],
        coverage_sensitive_permutations=coverage_sensitive,
    )


def main_screen(rows):
    require([r["seed"] for r in rows] == RULES["seeds"], "missing or repeated seed")
    supporting = [r["seed"] for r in rows if r["main"]["seed_vote"]]
    raw_supporting = [r["seed"] for r in rows if r["main"]["raw_votes"] >= RULES["perm_min_votes"]]
    pattern = {key: dict(raw_ge15=0, conservative_ge15=0) for key in COMPARISONS}
    for row in rows:
        for perm in row["main"]["permutations"].values():
            for key in COMPARISONS:
                item = perm["comparisons"][key]
                if item["raw"] >= RULES["main_gap"]:
                    pattern[key]["raw_ge15"] += 1
                if item["conservative"] >= RULES["main_gap"]:
                    pattern[key]["conservative_ge15"] += 1
    return dict(
        supporting_seeds=supporting, raw_supporting_seeds=raw_supporting,
        spatial_follow_up=len(supporting) >= RULES["min_seeds"],
        min_seeds=RULES["min_seeds"], perm_min_votes=RULES["perm_min_votes"],
        pattern_counts=pattern,
    )


def _merge_fork_stats(bucket, stats, alphas):
    bucket["units"] += stats["units"]
    bucket["zero_dose_units"] += stats["zero_dose_units"]
    bucket["negative_units"] += stats["negative_units"]
    bucket["negative_cells"] += stats["negative_cells"]
    bucket["moved_cells"] += stats["moved_cells"]
    for key, value in stats["branch_max_abs_error"].items():
        bucket["branch_max_abs_error"][key] = max(bucket["branch_max_abs_error"][key], value)
    for key, value in stats["branch_max_rel_error"].items():
        if value is not None:
            current = bucket["branch_max_rel_error"][key]
            bucket["branch_max_rel_error"][key] = value if current is None else max(current, value)
    bucket["alpha_all_values"].append(alphas["all"])
    bucket["alpha_negative_values"].append(alphas["negative"])


def _alpha_stats(values):
    alpha = torch.cat(values) if values else torch.tensor([])
    if len(alpha):
        return dict(n=int(len(alpha)), min=float(alpha.min()), mean=float(alpha.mean()),
                    p95=float(torch.quantile(alpha, .95)), max=float(alpha.max()))
    return dict(n=0, min=None, mean=None, p95=None, max=None)


def _finalize_fork_stats(bucket):
    alpha_stats = _alpha_stats(bucket["alpha_all_values"])
    alpha_negative_stats = _alpha_stats(bucket["alpha_negative_values"])
    negative_cells = bucket["negative_cells"]
    units = bucket["units"]
    return dict(
        units=units,
        zero_dose_units=bucket["zero_dose_units"],
        zero_dose_fraction=bucket["zero_dose_units"]/units if units else None,
        negative_units=bucket["negative_units"],
        negative_cells=negative_cells,
        moved_cells=bucket["moved_cells"],
        moved_fraction_negative=(bucket["moved_cells"]/negative_cells if negative_cells else None),
        moved_fraction_all=(bucket["moved_cells"]/(units*1024) if units else None),
        norm_max_abs_error=max(bucket["branch_max_abs_error"].values(), default=0.0),
        norm_max_rel_error=max((v for v in bucket["branch_max_rel_error"].values()
                                if v is not None), default=None),
        branch_max_abs_error=bucket["branch_max_abs_error"],
        branch_max_rel_error=bucket["branch_max_rel_error"],
        alpha=alpha_stats,
        alpha_negative=alpha_negative_stats,
        invariants_ok=True,
    )


@torch.inference_mode()
def evaluate(model, probe, case, prepared=None):
    require(not model.training and not any(p.requires_grad for p in model.parameters()),
            "freeze model")
    device = next(model.parameters()).device
    energy = v7.prior.score.template_energy(probe)
    prep = prepare_inputs(case) if prepared is None else prepared
    n = len(case["clean"])
    require(n % 2 == 0, "paired trajectories required")
    require(all(len(prep["keys"][perm]) == n//2 for perm in PERM_SEEDS),
            "key pair count mismatch")
    key_digests = digest_keys(prep["keys"])
    require(key_digests == prep["key_digests"], "prepared key digests changed")
    slow = case["slow"].bool().cpu()
    clear_groups = (["A", "N", "U_minus", "P_minus", "N3"]
                    + [f"{branch}_{perm}" for perm in PERM_SEEDS for branch in MAIN_BRANCHES])
    buckets = {("clear", group): prev._bucket() for group in clear_groups}
    buckets.update({("brightness", group): prev._bucket() for group in BRIGHTNESS_GROUPS})
    signed = {"R": [], "L": [], "h": []}
    negative = {"areas": [], "counts": [], "energies": [], "total": []}
    fork_stats = {str(perm): dict(
        units=0, zero_dose_units=0, negative_units=0, negative_cells=0, moved_cells=0,
        branch_max_abs_error={branch: 0.0 for branch in MAIN_BRANCHES},
        branch_max_rel_error={branch: None for branch in MAIN_BRANCHES},
        alpha_all_values=[], alpha_negative_values=[]) for perm in PERM_SEEDS}
    for start in range(0, n, RULES["batch"]):
        sl = slice(start, min(start+RULES["batch"], n))
        batch = len(case["clean"][sl])
        x_clear = case["clean"][sl].to(device)
        z_a, h_a = prev.rollout(model, x_clear, "A")
        z_n, h_n = prev.rollout(model, x_clear, "N")
        z_u, h_u = rollout_continuous(model, x_clear, True, False)
        z_p, h_p = rollout_continuous(model, x_clear, False, True)
        for name, z, h in (("A", z_a, h_a), ("N", z_n, h_n),
                           ("U_minus", z_u, h_u), ("P_minus", z_p, h_p)):
            prev._process_prediction(model, probe, energy, z, h, case, sl,
                                     buckets["clear", name])
        r_plus = z_a[:, 2, :4].clamp_min(0)
        z_n3, h_n3 = fork_star(model, z_a, h_a, r_plus)
        prev._process_prediction(model, probe, energy, z_n3, h_n3, case, sl,
                                 buckets["clear", "N3"])
        del z_n3, h_n3
        r3 = z_a[:, 2, :4]
        for perm in PERM_SEEDS:
            keys = batch_keys(prep["keys"][perm], start, batch, device)
            variants, stats, alphas = build_fork_variants(r3, keys)
            _merge_fork_stats(fork_stats[str(perm)], stats, alphas)
            for branch in MAIN_BRANCHES:
                z, h = fork_star(model, z_a, h_a, variants[branch])
                prev._process_prediction(model, probe, energy, z, h, case, sl,
                                         buckets["clear", f"{branch}_{perm}"])
                del z, h
            del variants
        del r_plus, r3
        signed["R"].append(prev.rms_last(z_n[:, :, :4]-z_u[:, :, :4]
                                         - z_p[:, :, :4]+z_a[:, :, :4]).cpu())
        signed["L"].append(prev.rms_last(z_n[:, :, 4:]-z_u[:, :, 4:]
                                         - z_p[:, :, 4:]+z_a[:, :, 4:]).cpu())
        signed["h"].append(prev.rms_last(h_n-h_u-h_p+h_a).cpu())
        area, count, energy_b, total_b = _negative_region_batch(z_a, case, sl)
        negative["areas"].append(area)
        negative["counts"].append(count)
        negative["energies"].append(energy_b)
        negative["total"].append(total_b)
        for group in BRIGHTNESS_GROUPS:
            x_b = brightness_history(case, prep["brightness"], group, sl).to(device)
            z_b, h_b = prev.rollout(model, x_b, "A")
            prev._process_prediction(model, probe, energy, z_b, h_b, case, sl,
                                     buckets["brightness", group])
            del z_b, h_b
        del z_n, h_n, z_u, h_u, z_p, h_p, z_a, h_a
    arrays = {key: prev._concat(bucket) for key, bucket in buckets.items()}
    scores = {"clear": {}, "brightness": {}}
    for key, array in arrays.items():
        kind, group = key
        scores[kind][group] = prev.summarize(case, array)
        both_valid = array["valid"][::2] & array["valid"][1::2]
        for step, count in enumerate(both_valid.sum(0).tolist(), 1):
            row = scores[kind][group][str(step)]
            row.update(pair_valid=count, pair_coverage=count/row["pairs"])
    signed_arrays = {key: torch.cat(value, 0) for key, value in signed.items()}
    negative_arrays = {key: value for key, value in negative.items()}
    result = dict(
        scores=scores,
        motion={
            "clear": {group: motion_summary(case, arrays["clear", group])
                      for group in clear_groups},
            "brightness": {group: motion_summary(case, arrays["brightness", group])
                           for group in BRIGHTNESS_GROUPS},
        },
        main=main_seed(scores, arrays),
        fork_stats={key: _finalize_fork_stats(value) for key, value in fork_stats.items()},
        section3=_section3(scores, arrays, signed_arrays, negative_arrays, slow),
        brightness=dict(
            pixel_stats=prep["brightness"]["stats"],
            contrasts=_brightness_contrasts(scores),
            motion_forward_diff=_brightness_motion_diff(case, arrays),
        ),
        key_digests=key_digests,
        a_prediction_sha256=tensor_sha256(arrays["clear", "A"]["xy"]),
        noise_stats=prep["base"]["stats"],
        compute=dict(
            full_paths=4+len(BRIGHTNESS_GROUPS),
            h3_forks=1+len(PERM_SEEDS)*len(MAIN_BRANCHES),
            paths=4+len(BRIGHTNESS_GROUPS)+1+len(PERM_SEEDS)*len(MAIN_BRANCHES),
            trajectories=n,
            windows=n*(4+len(BRIGHTNESS_GROUPS)+1+len(PERM_SEEDS)*len(MAIN_BRANCHES)),
            future_steps=n*((4+len(BRIGHTNESS_GROUPS))*RULES["horizon"]
                            +(1+len(PERM_SEEDS)*len(MAIN_BRANCHES))*(RULES["horizon"]-3)),
        ),
    )
    return result
