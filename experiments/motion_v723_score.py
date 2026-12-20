# SPDX-FileCopyrightText: 2026 ljm-233
# SPDX-License-Identifier: AGPL-3.0-only
"""V7.2.3 frozen evaluation, baselines, gates and representation diagnostics."""
from time import perf_counter

import torch
from torch.nn import functional as F

from experiments import motion_v2_score as calibrator
from experiments import motion_v4_score as v4_score
from experiments import motion_v61_score as readout
from experiments import motion_v710 as old
from experiments import motion_v721 as v721
from experiments import motion_v723_data as data
from experiments import two_frame_motion as v1
from experiments.motion_v2_data import SEEDS, require

REJECT_KEYS = ("reject_learned_nonfinite", "reject_score_nonfinite",
               "reject_nonpositive", "reject_tie", "reject_outside")
CATEGORIES = v4_score.CATEGORIES
MAIN_CONDITIONS = ("clear", "noisy")
EXPLORATORY_CONDITIONS = ("constant_0.03", "noise_72302")

RULES = dict(
    radius_m=.25,
    horizon=8,
    pairs=300,
    main_noise_seed=72301,
    exploratory_noise_seed=72302,
    exploratory_constant=.03,
    noise_scale=.06,
    batch=24,
    parity_batch=24,
    parity_tail_batch=2,
    min_double_gain=15,
    max_double_drop=6,
    max_hit_drop=6,
    min_valid=570,
    max_valid_drop=6,
    min_seeds=4,
    attribution_min_gain=15,
    attribution_max_drop=6,
    gate_steps_double_noisy=(4, 6),
    gate_steps_double_clear=(1, 4, 6),
    gate_steps_hit=(4, 6),
    gate_steps_coverage=(1, 4, 6),
    parity_center_m=[32, 32],
    parity_main_pairs=12,
    parity_tail_pairs=1,
)

CHECKLIST = (
    *[
        dict(id=f"noisy_h{step}_double_gain", condition="noisy", step=step,
             metric="double", subset="overall", kind="gain", threshold=RULES["min_double_gain"])
        for step in RULES["gate_steps_double_noisy"]
    ],
    *[
        dict(id=f"clear_h{step}_double_drop", condition="clear", step=step,
             metric="double", subset="overall", kind="drop", threshold=RULES["max_double_drop"])
        for step in RULES["gate_steps_double_clear"]
    ],
    *[
        dict(id=f"hit_drop_{condition}_{speed}_h{step}", condition=condition, step=step,
             metric="hit", subset=speed, kind="drop", threshold=RULES["max_hit_drop"])
        for condition in MAIN_CONDITIONS for speed in ("slow", "fast")
        for step in RULES["gate_steps_hit"]
    ],
    *[
        dict(id=f"coverage_{condition}_h{step}", condition=condition, step=step,
             metric="valid", subset="overall", kind="coverage",
             min_value=RULES["min_valid"], threshold=RULES["max_valid_drop"])
        for condition in MAIN_CONDITIONS for step in RULES["gate_steps_coverage"]
    ],
)
require(len(CHECKLIST) == 19, "checklist inventory")


def _pair_noise(n, seed, frames=1):
    gen = torch.Generator().manual_seed(seed)
    return torch.rand((n//2, frames, 1, 64, 64), generator=gen).repeat_interleave(2, 0)


def _diff_stats(a, b):
    d = a.double()-b.double()
    return dict(mean=float(d.mean()), rms=float(d.square().mean().sqrt()),
                pixels=int(d.numel()))


def _history_tensor(paths):
    points = [q for p in paths for q in data.history_points(p)]
    return v1.images(points).view(len(paths), 6, 1, 64, 64)


def make_base(paths, noise_seed=None):
    noise_seed = RULES["main_noise_seed"] if noise_seed is None else noise_seed
    n = len(paths)
    require(n > 0 and n % 2 == 0 and all(len(p) >= 14 for p in paths), "bad eval paths")
    clean = _history_tensor(paths)
    pts = torch.tensor([p[4] for p in paths], dtype=torch.double)/2
    velocity = torch.tensor([(p[4][0]-p[3][0], p[4][1]-p[3][1]) for p in paths],
                            dtype=torch.double)/2
    speed = velocity.norm(dim=1)
    require(bool(((speed == .5) | (speed == 1.)).all()), "unexpected speed")
    future = []
    for h in range(1, RULES["horizon"]+1):
        future.append(v1.images(p[4+h] for p in paths))
    future = torch.stack(future, 1)
    return dict(paths=paths, n=n, clean=clean, center=pts, velocity=velocity,
                speed=speed, slow=speed == .5,
                targets=[pts+h*velocity for h in range(1, RULES["horizon"]+1)],
                future_frames=future, noise_seed=noise_seed)


def observed_history(base_case, kind, scale=.06, seed=None):
    clean = base_case["clean"]
    n = base_case["n"]
    out = clean.clone()
    if kind == "clear":
        return out, dict(mean=0., rms=0., pixels=0)
    if kind == "positive":
        unit = _pair_noise(n, base_case["noise_seed"] if seed is None else seed)
        out[:, 5] = old.camera(clean[:, 5], unit[:, 0]*scale)
    elif kind == "constant":
        out[:, 5] = old.camera(clean[:, 5], scale)
    else:
        raise ValueError("unknown noise kind: "+kind)
    return out, _diff_stats(out, clean)


def calibrate(model, paths):
    """Fit one frozen template readout from 25 distinct p[4] calibration images."""
    views = [p[3:10] for p in paths]
    probe = calibrator.calibrate(model, views)
    require(all(torch.isfinite(t).all() for t in probe), "nonfinite probe")
    return probe


def _decode_step(z, probe, energy):
    require(bool(torch.isfinite(z).all()), "nonfinite forecast")
    xy, flags = readout.decode(z, probe, energy)
    require(not bool(flags["reject_score_nonfinite"].any()), "nonfinite score")
    valid = torch.isfinite(xy).all(-1)
    reject_any = torch.stack([flags[k] for k in REJECT_KEYS], 0).any(0)
    require(torch.equal(valid, ~reject_any), "rejection flags do not match coordinates")
    return xy.detach().double().cpu(), {
        key: flags[key].detach().cpu().bool() for key in REJECT_KEYS}


def _concat_xy(chunks_by_step):
    xy = torch.stack([
        torch.cat([item[0] for item in step_chunks], 0)
        for step_chunks in chunks_by_step
    ], 1)
    reject = {
        key: torch.stack([
            torch.cat([item[1][key] for item in step_chunks], 0)
            for step_chunks in chunks_by_step
        ], 1)
        for key in REJECT_KEYS
    }
    valid = xy.isfinite().all(-1)
    require(torch.equal(valid, ~torch.stack([reject[k] for k in REJECT_KEYS], -1).any(-1)),
            "rejection flags do not match coordinates")
    return dict(xy=xy, valid=valid, reject=reject)


def _add_hits(base_case, arrays):
    target = torch.stack([t.double() for t in base_case["targets"]], 1)
    hits = arrays["valid"] & ((arrays["xy"]-target).norm(dim=-1) <= RULES["radius_m"])
    arrays["hits"] = hits
    return arrays


@torch.inference_mode()
def condition_arrays(model, probe, base_case, observed, device,
                     batch_size=RULES["batch"]):
    require(not model.training and not any(p.requires_grad for p in model.parameters()),
            "freeze model")
    require(all(torch.isfinite(p).all() for p in model.parameters()), "nonfinite model")
    require(all(torch.isfinite(t).all() for t in probe), "nonfinite probe")
    energy = readout.template_energy(probe)
    n = base_case["n"]
    chunks = [[] for _ in range(RULES["horizon"])]
    for start in range(0, n, batch_size):
        sl = slice(start, min(start+batch_size, n))
        x = observed[sl].to(device)
        require(x.shape[1:] == (6, 1, 64, 64) and bool(torch.isfinite(x).all())
                and float(x.min()) >= 0 and float(x.max()) <= 1, "bad observed history")
        z, h = v721.rollout(model, x, "A")
        require(z.shape[1:] == (8, 16, 32, 32) and h.shape[1:] == (8, 16, 32, 32),
                "unexpected rollout shape")
        require(bool(torch.isfinite(z).all()) and bool(torch.isfinite(h).all()),
                "nonfinite rollout state")
        for step in range(RULES["horizon"]):
            chunks[step].append(_decode_step(z[:, step], probe, energy))
    arrays = _add_hits(base_case, _concat_xy(chunks))
    return arrays


@torch.inference_mode()
def future_readout_arrays(model, probe, base_case, device, batch_size=RULES["batch"]):
    require(not model.training and not any(p.requires_grad for p in model.parameters()),
            "freeze model")
    energy = readout.template_energy(probe)
    n = base_case["n"]
    chunks = [[] for _ in range(RULES["horizon"])]
    future = base_case["future_frames"]
    for start in range(0, n, batch_size):
        sl = slice(start, min(start+batch_size, n))
        b = len(future[sl])
        frames = future[sl].reshape(b*RULES["horizon"], 1, 64, 64).to(device)
        z = model.encode_frame(frames).reshape(b, RULES["horizon"], 16, 32, 32)
        require(bool(torch.isfinite(z).all()), "nonfinite future encoding")
        for step in range(RULES["horizon"]):
            chunks[step].append(_decode_step(z[:, step], probe, energy))
    return _add_hits(base_case, _concat_xy(chunks))


def _coords_arrays(base_case, xy):
    xy = xy.detach().double().cpu()
    n = len(xy)
    reject = {key: torch.zeros(n, RULES["horizon"], dtype=torch.bool)
              for key in REJECT_KEYS}
    arrays = dict(xy=xy, valid=xy.isfinite().all(-1), reject=reject)
    return _add_hits(base_case, arrays)


def _group_metrics(base_case, arrays, step, mask, start_from_truth=False):
    n = int(mask.sum())
    xy_all = arrays["xy"][:, step]
    xy = xy_all[mask]
    valid_all = arrays["valid"][:, step]
    valid = valid_all[mask]
    hits = arrays["hits"][:, step][mask]
    reject = {key: arrays["reject"][key][:, step][mask] for key in REJECT_KEYS}
    center = base_case["center"][mask]
    velocity = base_case["velocity"][mask]
    speed = base_case["speed"][mask]
    unit = velocity/speed[:, None]
    normal = torch.stack((-unit[:, 1], unit[:, 0]), 1)
    truth = base_case["targets"][step][mask]
    if step == 0:
        prev = center
        prev_valid = torch.ones(n, dtype=torch.bool)
    elif start_from_truth:
        prev = base_case["targets"][step-1][mask]
        prev_valid = torch.ones(n, dtype=torch.bool)
    else:
        prev = arrays["xy"][:, step-1][mask]
        prev_valid = arrays["valid"][:, step-1][mask]
    delta = xy-prev
    linked = valid & prev_valid
    forward = (delta*unit).sum(-1)
    side_abs = (delta*normal).sum(-1).abs()
    codes = v4_score.categories(delta.unsqueeze(1), unit).squeeze(1)
    categories = {cat: int((codes == index).sum())
                  for index, cat in enumerate(CATEGORIES)}
    stride = forward/speed
    stride_vals = stride[linked & torch.isfinite(stride)]
    direction_den = int(linked.sum())
    direction_hits = int(((forward > side_abs) & linked).sum())
    err = xy-truth
    valid_err = valid
    long_vals = (err*unit).sum(-1)[valid_err]
    lat_vals = (err*normal).sum(-1).abs()[valid_err]
    full = n > 0 and bool(valid.all())
    err_norm = err.norm(dim=-1)
    return dict(
        n=n, valid=int(valid.sum()),
        coverage=float(valid.double().mean()) if n else None,
        hits=int(hits.sum()),
        hit_rate=float(hits.double().mean()) if n else None,
        mae_m=float(err_norm.mean()) if full else None,
        p95_m=float(torch.quantile(err_norm, .95)) if full else None,
        direction=(direction_hits/direction_den if direction_den else None),
        direction_denominator=direction_den,
        stride=(float(stride_vals.mean()) if len(stride_vals) else None),
        stride_denominator=int(len(stride_vals)),
        forward_mean_m=(float(forward[linked].mean()) if direction_den else None),
        longitudinal_error_mean_m=(float(long_vals.mean()) if len(long_vals) else None),
        lateral_abs_error_mean_m=(float(lat_vals.mean()) if len(lat_vals) else None),
        endpoint_valid=int(valid.sum()),
        both_endpoints_valid=direction_den,
        motion_categories=categories,
        rejections={key: int(value.sum()) for key, value in reject.items()},
    )


def summarize_condition(base_case, arrays, start_from_truth=False):
    n = base_case["n"]
    all_mask = torch.ones(n, dtype=torch.bool)
    slow = base_case["slow"]
    out = {}
    for step in range(RULES["horizon"]):
        block = _group_metrics(base_case, arrays, step, all_mask, start_from_truth)
        pair_hits = arrays["hits"][::2, step] & arrays["hits"][1::2, step]
        pair_valid = arrays["valid"][::2, step] & arrays["valid"][1::2, step]
        block.update(
            double_count=int(pair_hits.sum()),
            double_rate=float(pair_hits.double().mean()) if len(pair_hits) else None,
            n_pairs=len(pair_hits),
            pair_valid=int(pair_valid.sum()),
            pair_coverage=float(pair_valid.double().mean()) if len(pair_valid) else None,
            stride_start=("truth_previous_target" if start_from_truth
                          else "previous_prediction"),
            by_speed={},
        )
        for name, mask in (("slow", slow), ("fast", ~slow)):
            group = _group_metrics(base_case, arrays, step, mask, start_from_truth)
            group["speed_m_s"] = .5 if name == "slow" else 1.
            block["by_speed"][name] = group
        out[str(step+1)] = block
    return out


def _baseline_coords(base_case, observed):
    center = base_case["center"]
    velocity = base_case["velocity"]
    n = base_case["n"]
    analytic = torch.stack([center+h*velocity for h in range(1, RULES["horizon"]+1)], 1)
    static = center[:, None, :].expand(-1, RULES["horizon"], -1).clone()
    prev = v1.pixel_position((observed[:, 4] > .5).float()).double()
    cur = v1.pixel_position((observed[:, 5] > .5).float()).double()
    delta = cur-prev
    pixel = torch.stack([cur+(h+1)*delta for h in range(RULES["horizon"])], 1)
    return dict(analytic=analytic, pixel=pixel, static=static)


def _baseline_summary(base_case, observed):
    coords = _baseline_coords(base_case, observed)
    out = {}
    for name, xy in coords.items():
        arrays = _coords_arrays(base_case, xy)
        out[name] = summarize_condition(base_case, arrays)
        hits = int(arrays["hits"].sum())
        total = base_case["n"]*RULES["horizon"]
        if name in ("analytic", "pixel"):
            require(bool(arrays["valid"].all()) and hits == total,
                    f"{name} baseline is not perfect")
        else:
            require(bool(arrays["valid"].all()) and hits == 0,
                    "static baseline is not zero-hit")
    return out


def _real_readout(model, probe, base_case, device, batch_size):
    arrays = future_readout_arrays(model, probe, base_case, device, batch_size)
    summary = summarize_condition(base_case, arrays, start_from_truth=True)
    total = base_case["n"]*RULES["horizon"]
    return dict(
        arrays=arrays, summary=summary,
        total_questions=total,
        valid=int(arrays["valid"].sum()), hits=int(arrays["hits"].sum()),
        all_valid=bool(arrays["valid"].all()), all_hit=bool(arrays["hits"].all()),
        ok=bool(arrays["valid"].all() and arrays["hits"].all()),
    )


def _rms_tensor(diff):
    return diff.double().square().flatten(1).mean(1).sqrt()


def _summary_stats(values):
    vals = values[torch.isfinite(values)]
    n_null = int((~torch.isfinite(values)).sum().item())
    if len(vals) == 0:
        return dict(n=int(len(values)), n_valid=0, median=None, p95=None, null_count=n_null)
    return dict(n=int(len(values)), n_valid=int(len(vals)),
                median=float(torch.quantile(vals, .5)),
                p95=float(torch.quantile(vals, .95)), null_count=n_null)


def _region_masks(frames):
    """5x5 dilation on the true clear last frame, then 2x2 max pooling to 32x32."""
    require(frames.shape[1:] == (1, 64, 64), "frame shape")
    dilated = F.max_pool2d(frames, kernel_size=5, stride=1, padding=2) > 0
    cells = F.max_pool2d(dilated.float(), kernel_size=2, stride=2) > 0
    return cells.squeeze(1)


def ratio_or_null(noise_rms, signal_rms):
    """Elementwise noise/signal ratio; NaN when signal RMS <= 1e-8."""
    return torch.where(signal_rms > 1e-8, noise_rms/signal_rms,
                       torch.full_like(signal_rms, float("nan")))


def _region_rms(feature, mask, black=None):
    # feature B,12,32,32; mask B,32,32; returns per-sample RMS with NaN for empty mask.
    count = mask.sum((-1, -2)).to(torch.float64)*feature.shape[1]
    sq = feature.double().square().sum(-3)
    masked = (sq*mask).sum((-1, -2))/count.clamp_min(1)
    return torch.where(count > 0, masked.sqrt(), torch.full_like(masked, float("nan")))


@torch.inference_mode()
def mechanism_metrics(model, probe, base_case, observed_noisy, clear_summary,
                      noisy_summary, real_readout, device, batch_size=RULES["batch"]):
    require(not model.training and not any(p.requires_grad for p in model.parameters()),
            "freeze model")
    clear = base_case["clean"]
    n = base_case["n"]
    speed = base_case["speed"]
    black_hist = torch.zeros((1, 6, 1, 64, 64), dtype=torch.float32, device=device)
    black_forecast, _ = v721.rollout(model, black_hist, "A")
    black_pred = black_forecast[0, :, 4:]
    black_h0 = model.encode_frame(torch.zeros((1, 1, 64, 64), device=device))[0, 4:]
    ball_mask = _region_masks(clear[:, 5])
    step_values = {str(step): {key: [] for key in
                               ("noise_rms", "signal_rms", "ratio", "clear_rms")}
                   for step in range(9)}
    region_values = {name: {key: [] for key in
                            ("clear_rms", "noise_rms", "signal_rms", "ratio")}
                     for name in ("ball", "background")}
    for start in range(0, n, batch_size):
        sl = slice(start, min(start+batch_size, n))
        b = len(clear[sl])
        x_c = clear[sl].to(device)
        x_n = observed_noisy[sl].to(device)
        z_c, _ = v721.rollout(model, x_c, "A")
        z_n, _ = v721.rollout(model, x_n, "A")
        require(bool(torch.isfinite(z_c).all()) and bool(torch.isfinite(z_n).all()),
                "nonfinite mechanism forecast")
        h0_c = model.encode_frame(x_c[:, 5])[:, 4:]
        h0_n = model.encode_frame(x_n[:, 5])[:, 4:]
        for step in range(9):
            if step == 0:
                c_feat, n_feat, b_feat = h0_c, h0_n, black_h0.unsqueeze(0).expand(b, -1, -1, -1)
            else:
                c_feat = z_c[:, step-1, 4:]
                n_feat = z_n[:, step-1, 4:]
                b_feat = black_pred[step-1].unsqueeze(0).expand(b, -1, -1, -1)
            noise_rms = _rms_tensor(n_feat-c_feat)
            signal_rms = _rms_tensor(c_feat-b_feat)
            clear_rms = _rms_tensor(c_feat)
            ratio = ratio_or_null(noise_rms, signal_rms)
            target = step_values[str(step)]
            target["noise_rms"].append(noise_rms.cpu())
            target["signal_rms"].append(signal_rms.cpu())
            target["clear_rms"].append(clear_rms.cpu())
            target["ratio"].append(ratio.cpu())
            if step == 0:
                m_ball = ball_mask[sl].to(device)
                m_bg = ~m_ball
                for name, mask in (("ball", m_ball), ("background", m_bg)):
                    clear_r = _region_rms(c_feat, mask)
                    noise_r = _region_rms(n_feat-c_feat, mask)
                    signal_r = _region_rms(c_feat-b_feat, mask)
                    ratio_r = ratio_or_null(noise_r, signal_r)
                    region_values[name]["clear_rms"].append(clear_r.cpu())
                    region_values[name]["noise_rms"].append(noise_r.cpu())
                    region_values[name]["signal_rms"].append(signal_r.cpu())
                    region_values[name]["ratio"].append(ratio_r.cpu())
    step_summary = {}
    slope = speed == .5
    for step in range(9):
        vals = {key: torch.cat(items, 0) for key, items in step_values[str(step)].items()}
        row = {}
        for name, mask in (("overall", torch.ones(n, dtype=torch.bool)),
                           ("slow", slope), ("fast", ~slope)):
            row[name] = {
                "noise_diff_rms": _summary_stats(vals["noise_rms"][mask]),
                "signal_rms": _summary_stats(vals["signal_rms"][mask]),
                "clear_rms": _summary_stats(vals["clear_rms"][mask]),
                "ratio": _summary_stats(vals["ratio"][mask]),
            }
        step_summary[str(step)] = row
    region_summary = {}
    for name, values in region_values.items():
        vals = {key: torch.cat(items, 0) for key, items in values.items()}
        region_summary[name] = {}
        for scope, mask in (("overall", torch.ones(n, dtype=torch.bool)),
                            ("slow", slope), ("fast", ~slope)):
            region_summary[name][scope] = {
                "clear_rms": _summary_stats(vals["clear_rms"][mask]),
                "noise_diff_rms": _summary_stats(vals["noise_rms"][mask]),
                "signal_rms": _summary_stats(vals["signal_rms"][mask]),
                "ratio": _summary_stats(vals["ratio"][mask]),
            }
        region_summary[name]["feature_cells_mean"] = float(
            ((ball_mask if name == "ball" else ~ball_mask).sum((-1, -2)).double().mean()).item())
    energy = readout.template_energy(probe).detach().double().cpu()
    template_energy = dict(
        shape=list(energy.shape), mean=float(energy.mean()), min=float(energy.min()),
        max=float(energy.max()), rms=float(energy.square().mean().sqrt()),
        per_template_mean=[float(v) for v in energy.mean(dim=(0, 2, 3)).tolist()],
    )
    half_meter = {}
    for condition, summary in (("clear", clear_summary), ("noisy", noisy_summary)):
        block = summary["6"]["by_speed"]["fast"]
        half_meter[condition] = (
            block["motion_categories"]["F05"]/block["n"] if block["n"] else None)
    return dict(
        steps=step_summary,
        h0_regions=region_summary,
        template_energy=template_energy,
        real_readout=dict(
            ok=real_readout["ok"], all_valid=real_readout["all_valid"],
            all_hit=real_readout["all_hit"], valid=real_readout["valid"],
            hits=real_readout["hits"], total=real_readout["total_questions"]),
        h6_fast_half_meter_rate=half_meter,
    )


@torch.inference_mode()
def evaluate_model(model, probe, base_case, device, batch_size=RULES["batch"],
                   include_exploratory=True, include_mechanism=True,
                   return_arrays=False):
    require(not model.training and not any(p.requires_grad for p in model.parameters()),
            "freeze model")
    start = perf_counter()
    clear_obs, clear_stats = observed_history(base_case, "clear")
    noisy_obs, noisy_stats = observed_history(
        base_case, "positive", RULES["noise_scale"], base_case["noise_seed"])
    conditions = dict(clear=clear_obs, noisy=noisy_obs)
    noise_stats = dict(clear=clear_stats, noisy=noisy_stats)
    if include_exploratory:
        cond_obs, stats = observed_history(
            base_case, "constant", RULES["exploratory_constant"])
        conditions["constant_0.03"] = cond_obs
        noise_stats["constant_0.03"] = stats
        cond_obs, stats = observed_history(
            base_case, "positive", RULES["noise_scale"], RULES["exploratory_noise_seed"])
        conditions["noise_72302"] = cond_obs
        noise_stats["noise_72302"] = stats
    arrays, summaries, baselines = {}, {}, {}
    real = _real_readout(model, probe, base_case, device, batch_size)
    for name, observed in conditions.items():
        arrays[name] = condition_arrays(model, probe, base_case, observed, device, batch_size)
        summaries[name] = summarize_condition(base_case, arrays[name])
        baselines[name] = _baseline_summary(base_case, observed)
        baselines[name]["real"] = real["summary"]
    main = {name: summaries[name] for name in MAIN_CONDITIONS}
    exploratory = {name: summaries[name] for name in conditions if name not in MAIN_CONDITIONS}
    result = dict(
        main=main, exploratory=exploratory,
        baselines=baselines,
        real_readout=dict(
            ok=real["ok"], all_valid=real["all_valid"], all_hit=real["all_hit"],
            valid=real["valid"], hits=real["hits"],
            total=real["total_questions"],
            rejections={key: int(real["arrays"]["reject"][key].sum())
                        for key in REJECT_KEYS},
        ),
        noise_stats=noise_stats,
        cost=dict(wall_s=perf_counter()-start, windows=base_case["n"],
                  conditions=list(conditions)),
    )
    if include_mechanism:
        result["mechanism"] = mechanism_metrics(
            model, probe, base_case, noisy_obs, summaries["clear"], summaries["noisy"],
            real, device, batch_size)
    if return_arrays:
        result["_arrays"] = arrays
    return result


def _hit_transition(candidate, reference, step, mask):
    c_hit = candidate["hits"][mask, step]
    r_hit = reference["hits"][mask, step]
    c_valid = candidate["valid"][mask, step]
    r_valid = reference["valid"][mask, step]
    gained = int((~r_hit & c_hit).sum())
    lost = int((r_hit & ~c_hit).sum())
    return dict(
        n=int(mask.sum()), candidate_hits=int(c_hit.sum()),
        reference_hits=int(r_hit.sum()), gained=gained, lost=lost,
        net=gained-lost,
        valid_to_reject=int((r_valid & ~c_valid).sum()),
        reject_to_valid=int((~r_valid & c_valid).sum()),
    )


def _pair_transition(candidate, reference, step):
    c_pair = candidate["hits"][::2, step] & candidate["hits"][1::2, step]
    r_pair = reference["hits"][::2, step] & reference["hits"][1::2, step]
    c_pair_valid = candidate["valid"][::2, step] & candidate["valid"][1::2, step]
    r_pair_valid = reference["valid"][::2, step] & reference["valid"][1::2, step]
    gained = int((~r_pair & c_pair).sum())
    lost = int((r_pair & ~c_pair).sum())
    return dict(
        n=int(c_pair.numel()), candidate_double=int(c_pair.sum()),
        reference_double=int(r_pair.sum()), gained=gained, lost=lost,
        net=gained-lost,
        valid_to_reject=int((r_pair_valid & ~c_pair_valid).sum()),
        reject_to_valid=int((~r_pair_valid & c_pair_valid).sum()),
    )


def relative_transitions(base_case, arms):
    """Same-question gained/lost counts relative to A/B/D for each condition and step."""
    require(set(arms) == {"A", "B", "C", "D"}, "need four arms")
    require(all("_arrays" in arms[arm] for arm in arms), "evaluation arrays missing")
    conditions = list(arms["A"]["_arrays"])
    require(all(list(arms[arm]["_arrays"]) == conditions for arm in arms),
            "condition inventory changed")
    pairs = (("B", "A"), ("C", "A"), ("D", "A"), ("C", "B"), ("C", "D"))
    n = base_case["n"]
    all_mask = torch.ones(n, dtype=torch.bool)
    slow = base_case["slow"]
    fast = ~slow
    out = {}
    for candidate, reference in pairs:
        key = f"{candidate}_vs_{reference}"
        out[key] = {}
        for condition in conditions:
            c_arr = arms[candidate]["_arrays"][condition]
            r_arr = arms[reference]["_arrays"][condition]
            rows = {}
            for step in range(RULES["horizon"]):
                rows[str(step+1)] = dict(
                    overall=_hit_transition(c_arr, r_arr, step, all_mask),
                    slow=_hit_transition(c_arr, r_arr, step, slow),
                    fast=_hit_transition(c_arr, r_arr, step, fast),
                    double=_pair_transition(c_arr, r_arr, step),
                )
            out[key][condition] = rows
    return out


def _protection_checks(candidate, reference):
    checks = {}
    for step in RULES["gate_steps_double_noisy"]:
        c = candidate["noisy"][str(step)]["double_count"]
        a = reference["noisy"][str(step)]["double_count"]
        checks[f"noisy_h{step}_double_gain"] = c-a >= RULES["min_double_gain"]
    for step in RULES["gate_steps_double_clear"]:
        c = candidate["clear"][str(step)]["double_count"]
        a = reference["clear"][str(step)]["double_count"]
        checks[f"clear_h{step}_double_drop"] = c >= a-RULES["max_double_drop"]
    for condition in MAIN_CONDITIONS:
        for speed in ("slow", "fast"):
            for step in RULES["gate_steps_hit"]:
                c = candidate[condition][str(step)]["by_speed"][speed]["hits"]
                a = reference[condition][str(step)]["by_speed"][speed]["hits"]
                checks[f"hit_drop_{condition}_{speed}_h{step}"] = (
                    c >= a-RULES["max_hit_drop"])
        for step in RULES["gate_steps_coverage"]:
            c = candidate[condition][str(step)]["valid"]
            a = reference[condition][str(step)]["valid"]
            checks[f"coverage_{condition}_h{step}"] = (
                c >= RULES["min_valid"] and c >= a-RULES["max_valid_drop"])
    return checks


def _extra_gate(candidate, reference):
    g_clear = (candidate["clear"]["6"]["double_count"]
               - reference["clear"]["6"]["double_count"])
    g_noisy = (candidate["noisy"]["6"]["double_count"]
               - reference["noisy"]["6"]["double_count"])
    double_ok = (min(g_clear, g_noisy) >= -RULES["attribution_max_drop"]
                 and max(g_clear, g_noisy) >= RULES["attribution_min_gain"])
    protections = {}
    for condition in MAIN_CONDITIONS:
        c_valid = candidate[condition]["6"]["valid"]
        y_valid = reference[condition]["6"]["valid"]
        protections[f"coverage_{condition}_h6"] = (
            c_valid >= RULES["min_valid"]
            and c_valid >= y_valid-RULES["max_valid_drop"])
        for speed in ("slow", "fast"):
            c_hit = candidate[condition]["6"]["by_speed"][speed]["hits"]
            y_hit = reference[condition]["6"]["by_speed"][speed]["hits"]
            protections[f"hit_{condition}_{speed}_h6"] = (
                c_hit >= y_hit-RULES["max_hit_drop"])
    return dict(g_clear=g_clear, g_noisy=g_noisy, double_ok=double_ok,
                protections=protections, passed=bool(double_ok and all(protections.values())))


def evaluate_parity_fixture(model, probe, paths, device, batch_size=RULES["batch"]):
    base_case = make_base(paths, RULES["main_noise_seed"])
    out = {}
    for condition in MAIN_CONDITIONS:
        if condition == "clear":
            observed, _ = observed_history(base_case, "clear")
        else:
            observed, _ = observed_history(
                base_case, "positive", RULES["noise_scale"], base_case["noise_seed"])
        arrays = condition_arrays(model, probe, base_case, observed, device, batch_size)
        out[condition] = arrays
    return out


def synthetic_boundary_checks():
    """300-pair synthetic integer boundary checks for 19+extra gates."""
    def summary(double, hit_slow=280, hit_fast=280, valid=590):
        steps = {}
        for step in range(1, RULES["horizon"]+1):
            steps[str(step)] = dict(
                double_count=double, valid=valid,
                by_speed=dict(
                    slow=dict(hits=hit_slow), fast=dict(hits=hit_fast)))
        return {"clear": steps, "noisy": steps}
    base = summary(100, valid=590)
    good = summary(115, hit_slow=274, hit_fast=274, valid=584)
    checks = _protection_checks(good, base)
    out = dict(
        checklist_count=len(CHECKLIST),
        all_19_good=all(checks.values()),
        noisy_gain_14=_protection_checks(summary(114, valid=590), base)["noisy_h4_double_gain"] is False,
        noisy_gain_15=_protection_checks(summary(115, valid=590), base)["noisy_h4_double_gain"] is True,
        clear_drop_6=_protection_checks(summary(100, valid=590), base)["clear_h4_double_drop"] is True,
        clear_drop_7=_protection_checks(summary(93, valid=590), base)["clear_h4_double_drop"] is False,
        hit_drop_6=_protection_checks(summary(100, hit_slow=274, valid=590), base)
        ["hit_drop_clear_slow_h4"] is True,
        hit_drop_7=_protection_checks(summary(100, hit_slow=273, valid=590), base)
        ["hit_drop_clear_slow_h4"] is False,
        coverage_min_570=_protection_checks(
            summary(100, valid=570), summary(100, valid=570))["coverage_clear_h1"] is True,
        coverage_min_569=_protection_checks(
            summary(100, valid=569), summary(100, valid=569))["coverage_clear_h1"] is False,
        coverage_drop_6=_protection_checks(summary(100, valid=584), base)
        ["coverage_clear_h1"] is True,
        coverage_drop_7=_protection_checks(summary(100, valid=583), base)
        ["coverage_clear_h1"] is False,
    )
    # Extra gate axes on synthetic H6 counts.
    def extra_base(double_clear_pairs=300, double_noisy_pairs=300,
                   hit_clear=300, hit_noisy=300, valid_clear=600, valid_noisy=600):
        out = {}
        for condition, double, hit, valid in (
                ("clear", double_clear_pairs, hit_clear, valid_clear),
                ("noisy", double_noisy_pairs, hit_noisy, valid_noisy)):
            steps = {}
            for step in range(1, 9):
                steps[str(step)] = dict(
                    double_count=(double if step == 6 else 0),
                    valid=valid,
                    by_speed=dict(slow=dict(hits=hit), fast=dict(hits=hit)))
            out[condition] = steps
        return out
    def with_counts(g_clear, g_noisy, valid=600, hit=300):
        ref = extra_base(300, 300, 300, 300, 600, 600)
        cand = extra_base(300+g_clear, 300+g_noisy, hit, hit, valid, valid)
        return ref, cand
    ref, cand = with_counts(15, 0)
    passed = _extra_gate(cand, ref)

    def eg(g_clear, g_noisy, valid=600, hit=300):
        ref, cand = with_counts(g_clear, g_noisy, valid, hit)
        return _extra_gate(cand, ref)

    out.update(
        extra_min_good=passed["passed"] is True,
        extra_min_fail=eg(-7, 15)["double_ok"] is False,
        extra_max_fail=eg(14, 14)["double_ok"] is False,
        extra_max_15=eg(15, 0)["double_ok"] is True,
        extra_protection_fail=eg(15, 0, valid=569)["passed"] is False,
        extra_coverage_drop_6=eg(15, 0, valid=594)["passed"] is True,
        extra_coverage_drop_7=eg(15, 0, valid=593)["passed"] is False,
        extra_hit_drop_6=eg(15, 0, hit=294)["passed"] is True,
        extra_hit_drop_7=eg(15, 0, hit=293)["passed"] is False,
    )
    return out


def compare_seed(seed, arms):
    require(set(arms) == set(("A", "B", "C", "D")), "need four arms")
    require(set(arms["A"]["main"]) == set(MAIN_CONDITIONS), "missing main conditions")
    main_checks = _protection_checks(arms["C"]["main"], arms["A"]["main"])
    tables = {
        "C_vs_A": main_checks,
        "B_vs_A": _protection_checks(arms["B"]["main"], arms["A"]["main"]),
        "D_vs_A": _protection_checks(arms["D"]["main"], arms["A"]["main"]),
    }
    readout = {arm: bool(arms[arm]["real_readout"]["ok"]) for arm in ("A", "B", "C", "D")}
    seed_readout_ok = all(readout.values())
    supports = bool(all(main_checks.values()) and seed_readout_ok)
    extra = {ref: _extra_gate(arms["C"]["main"], arms[ref]["main"]) for ref in ("B", "D")}
    clean_teacher_support = bool(
        supports and extra["B"]["passed"] and extra["D"]["passed"])
    h8 = {}
    for condition in MAIN_CONDITIONS:
        h8[condition] = {}
        for arm in ("A", "B", "C", "D"):
            block = arms[arm]["main"][condition]["8"]
            h8[condition][arm] = dict(
                double_count=block["double_count"], double_rate=block["double_rate"],
                valid=block["valid"], coverage=block["coverage"],
                pair_valid=block["pair_valid"], pair_coverage=block["pair_coverage"],
                hits=block["hits"], hit_rate=block["hit_rate"])
    return dict(
        seed=seed,
        main_checks=main_checks,
        protection_tables=tables,
        readout_ok=readout, seed_readout_ok=seed_readout_ok,
        supports=supports,
        extra_gates=extra,
        clean_teacher_support=clean_teacher_support,
        h8=h8,
    )


def verdict(rows):
    require([r["seed"] for r in rows] == list(SEEDS), "need five paired seeds")
    main_support = [r["seed"] for r in rows if r["supports"]]
    clean_support = [r["seed"] for r in rows if r["clean_teacher_support"]]
    task_pass = len(main_support) >= RULES["min_seeds"]
    clean_teacher_benefit = len(clean_support) >= RULES["min_seeds"]
    if not task_pass:
        outcome = "task_fail_retain_A_clear_control"
    elif not clean_teacher_benefit:
        outcome = "combination_recipe_only"
    else:
        outcome = "task_and_attribution_pass"
    return dict(
        supporting_main_seeds=main_support,
        supporting_clean_teacher_seeds=clean_support,
        task_pass=task_pass,
        clean_teacher_benefit=clean_teacher_benefit,
        outcome=outcome,
        min_seeds=RULES["min_seeds"],
        h8_separate_report=True,
    )


def shrinkage_report(arms):
    """Post-hoc shrinkage warning for candidate C against A/B/D (non-voting)."""
    require(set(arms) == set(("A", "B", "C", "D")), "need four arms")
    refs = {}
    for ref in ("A", "B", "D"):
        y = arms[ref]
        c = arms["C"]
        row = {}
        for step in ("0", "6"):
            cm = c["mechanism"]["steps"][step]["overall"]
            ym = y["mechanism"]["steps"][step]["overall"]
            c_noise = cm["noise_diff_rms"]["median"]
            y_noise = ym["noise_diff_rms"]["median"]
            c_signal = cm["signal_rms"]["median"]
            y_signal = ym["signal_rms"]["median"]
            bias_reduced = (c_noise is not None and y_noise is not None
                            and c_noise < y_noise)
            signal_shrunk = (c_signal is not None and y_signal is not None
                             and c_signal < y_signal)
            real_worse = (c["real_readout"]["hits"] < y["real_readout"]["hits"]
                          or not c["real_readout"]["ok"])
            local_worse = {
                condition: (c["main"][condition]["6"]["double_count"]
                            < y["main"][condition]["6"]["double_count"])
                for condition in MAIN_CONDITIONS
            }
            positioning_worse = any(local_worse.values())
            row[step] = dict(
                bias_reduced=bias_reduced, signal_shrunk=signal_shrunk,
                real_readout_worse=real_worse,
                localization_worse=local_worse,
                positioning_worse=positioning_worse,
                shrinkage_risk=bool(bias_reduced and
                                    (signal_shrunk or real_worse or positioning_worse)),
            )
        refs[ref] = row
    return dict(candidate="C", references=refs,
                shrinkage_risk=any(row["shrinkage_risk"]
                                   for per_ref in refs.values() for row in per_ref.values()))
