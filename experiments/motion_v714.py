# SPDX-FileCopyrightText: 2026 ljm-233
# SPDX-License-Identifier: AGPL-3.0-only
"""V7.1.4 noise propagation and memory stability diagnostics on frozen V7 Clear models."""
from time import perf_counter

import torch

from experiments import motion_v710 as old
from experiments import motion_v713 as prior
from experiments.motion_v710 import v7, require

RULES = dict(
    radius_m=.25,
    horizon=8,
    gaps=(2, 4, 6),
    early_frames=6,
    query_noise=.06,
    noise_levels=(0., .01, .03, .06, .12),
    noise_seed=715,
    batch=24,
)
EXP1_POSITIONS = (("frame1", (1,)), ("frame3", (3,)), ("frame5", (5,)),
                  ("frame6", (6,)), ("all6", (1, 2, 3, 4, 5, 6)))
EXP2_FAMILIES = ("positive", "zero_mean")
EXP3_GROUPS = ("z_clear_h_clear", "z_clear_h_noisy",
               "z_noisy_h_clear", "z_noisy_h_noisy")


def audit():
    base = prior.audit()
    base.update(horizon=RULES["horizon"], noise_seed=RULES["noise_seed"],
                noise_levels=list(RULES["noise_levels"]), exp1_positions=[p for _, p in EXP1_POSITIONS])
    return base


def _noise_unit(n, seed):
    gen = torch.Generator().manual_seed(seed)
    return torch.rand((n//2, 1, 64, 64), generator=gen).repeat_interleave(2, 0)


def base(limit=None):
    case = prior.fixture(2, False, limit)
    clean = case["groups"]["O"]
    n = len(clean)
    center = case["center"]
    target1, target2 = case["target1"], case["target2"]
    velocity = target2-target1
    speed = case["speed"]
    require(torch.equal(target1, center+3*velocity) and torch.equal(target2, center+4*velocity),
            "unexpected V7.1.3 geometry")
    targets = [center + h*velocity for h in range(1, RULES["horizon"]+1)]
    future = []
    for h in range(RULES["horizon"]):
        pts = tuple(tuple(int(round(v)) for v in row) for row in (targets[h]*2).tolist())
        future.append(v7.v1.images(pts).reshape(n, 1, 64, 64))
    future_frames = torch.stack(future, 1)
    noise_unit = _noise_unit(n, RULES["noise_seed"])
    noisy_last = old.camera(clean[:, 5], noise_unit*RULES["query_noise"])
    return dict(n=n, clean=clean, center=center, velocity=velocity, speed=speed,
                slow=case["slow"], targets=targets, future_frames=future_frames,
                noise_unit=noise_unit, noisy_last=noisy_last,
                storage=dict(epochs=None, frames_per_history=RULES["early_frames"]))


def noisy_history(clean, noise, positions):
    require(positions and all(1 <= p <= 6 for p in positions), "bad frame positions")
    history = clean.clone()
    for p in positions:
        j = p-1
        history[:, j] = old.camera(clean[:, j], noise)
    return history


def perturbation_stats(clean, history, positions):
    if not positions:
        return dict(mean=0., rms=0., pixels=0)
    diffs = torch.cat([history[:, p-1]-clean[:, p-1] for p in positions], 0).double()
    return dict(mean=float(diffs.mean()), rms=float(diffs.square().mean().sqrt()),
                pixels=int(diffs.numel()))


def exp1_specs():
    return [("clean", None)] + [(name, positions) for name, positions in EXP1_POSITIONS]


def exp2_specs():
    specs = []
    for family in EXP2_FAMILIES:
        for level in RULES["noise_levels"]:
            specs.append((f"{family}_{level:.2f}", family, level))
    return specs


def _rms(diff):
    return diff.double().square().flatten(1).mean(1).sqrt()


def rollout_horizon(model, sequence, horizon=None):
    horizon = RULES["horizon"] if horizon is None else horizon
    require(sequence.ndim == 5 and sequence.shape[2:] == (1, 64, 64), "bad sequence")
    z = model.encode_frame(sequence[:, -1])
    h = z.new_zeros(len(z), model.hidden_channels, model.FEATURE_SIDE, model.FEATURE_SIDE)
    for frame in sequence[:, :-1].unbind(1):
        h = model._update(model.encode_frame(frame), h, None)
    forecasts, states = [], []
    for _ in range(horizon):
        branch = old.advance(model, z, h)
        forecasts.append(branch.forecast)
        states.append(branch.memory)
        z, h = branch.forecast, branch.memory
    return forecasts, states


def rollout_after_update(model, z, h, horizon=None):
    horizon = RULES["horizon"] if horizon is None else horizon
    current = z + model.predict_delta(h)
    forecasts, states = [current], [h]
    for _ in range(horizon-1):
        branch = old.advance(model, current, h)
        forecasts.append(branch.forecast)
        states.append(branch.memory)
        current, h = branch.forecast, branch.memory
    return forecasts, states


def rollout_full(model, sequence, horizon=None):
    horizon = RULES["horizon"] if horizon is None else horizon
    forecasts, states = [[] for _ in range(horizon)], [[] for _ in range(horizon)]
    n = len(sequence)
    for i in range(0, n, RULES["batch"]):
        sl = slice(i, min(i+RULES["batch"], n))
        f, s = rollout_horizon(model, sequence[sl], horizon)
        for h in range(horizon):
            forecasts[h].append(f[h])
            states[h].append(s[h])
    return [torch.cat(x, 0) for x in forecasts], [torch.cat(x, 0) for x in states]


def encode_learned(model, base_case):
    frames = base_case["future_frames"]
    return [model.encode_frame(frames[:, h])[:, 4:].clone() for h in range(RULES["horizon"])]


def _rate(num, den):
    return float(num)/den if den else None


def _mean_finite(values, mask):
    vals = values[mask & torch.isfinite(values)]
    return float(vals.mean()) if len(vals) else None


def _block_metrics(base_case, h, xy, prev_xy, feature_dev, state_dev, mask):
    rows = int(mask.sum())
    valid = torch.isfinite(xy).all(1)
    valid_prev = torch.isfinite(prev_xy).all(1)
    target = base_case["targets"][h]
    hit = old.hit(xy, target)
    error = (xy-target).norm(dim=1)
    unit = base_case["velocity"]/base_case["speed"][:, None]
    step = xy-prev_xy
    forward = (step*unit).sum(1)
    side = (step*unit.flip(1)).sum(1).abs()
    valid_trans = valid & valid_prev
    direction_ok = valid_trans & (forward > side)
    stride = forward/base_case["speed"]
    err_vals = error[mask & valid]
    valid_adjacent = int((valid_trans & mask).sum())
    stride_vals = stride[mask & valid_trans & torch.isfinite(stride)]
    full_coverage = rows > 0 and bool((valid & mask).all())
    return dict(
        n=rows,
        coverage=_rate(int((valid & mask).sum()), rows),
        hit_rate=_rate(int((hit & mask).sum()), rows),
        mae_m=float(err_vals.mean()) if full_coverage else None,
        p95_m=float(err_vals.quantile(.95)) if full_coverage else None,
        valid_only_mae_m=float(err_vals.mean()) if len(err_vals) else None,
        valid_only_p95_m=float(err_vals.quantile(.95)) if len(err_vals) else None,
        valid_adjacent_endpoints=valid_adjacent,
        direction_denominator=valid_adjacent,
        stride_denominator=int(len(stride_vals)),
        direction=_rate(int((direction_ok & mask).sum()), valid_adjacent),
        stride=float(stride_vals.mean()) if len(stride_vals) else None,
        feature_rmse=(_mean_finite(feature_dev, mask) if feature_dev is not None else None),
        state_deviation=(_mean_finite(state_dev, mask) if state_dev is not None else None),
    )


def summarize_steps(base_case, xys, feature_dev, state_dev):
    n = base_case["n"]
    all_mask = torch.ones(n, dtype=torch.bool)
    slow, fast = base_case["slow"], ~base_case["slow"]
    steps = {}
    prev = base_case["center"]
    for h in range(RULES["horizon"]):
        xy = xys[h]
        hit = old.hit(xy, base_case["targets"][h])
        pairs = hit[::2] & hit[1::2]
        block = _block_metrics(base_case, h, xy, prev, feature_dev[h], state_dev[h], all_mask)
        block["double_rate"] = _rate(int(pairs.sum()), len(pairs))
        block["double_count"] = int(pairs.sum())
        block["n_pairs"] = len(pairs)
        block["by_speed"] = dict(
            slow=_block_metrics(base_case, h, xy, prev, feature_dev[h], state_dev[h], slow),
            fast=_block_metrics(base_case, h, xy, prev, feature_dev[h], state_dev[h], fast),
        )
        block["by_speed"]["slow"]["speed_m_s"] = .5
        block["by_speed"]["fast"]["speed_m_s"] = 1.
        steps[str(h+1)] = block
        prev = xy
    return steps


def evaluate_forecasts(model, probe, base_case, forecasts, states, reference_states, real_learned):
    energy = v7.prior.score.template_energy(probe)
    n = base_case["n"]
    xys = [old.decode(probe, energy, f) for f in forecasts]
    feature_dev = [_rms(forecasts[h][:, 4:]-real_learned[h]) for h in range(RULES["horizon"])]
    state_dev = [_rms(states[h]-reference_states[h]) for h in range(RULES["horizon"])]
    return summarize_steps(base_case, xys, feature_dev, state_dev)


def evaluate_history(model, probe, base_case, history, reference_states, real_learned):
    energy = v7.prior.score.template_energy(probe)
    n = len(history)
    xys = [[] for _ in range(RULES["horizon"])]
    features = [[] for _ in range(RULES["horizon"])]
    states_dev = [[] for _ in range(RULES["horizon"])]
    for i in range(0, n, RULES["batch"]):
        sl = slice(i, min(i+RULES["batch"], n))
        forecasts, states = rollout_horizon(model, history[sl])
        for h in range(RULES["horizon"]):
            xys[h].append(old.decode(probe, energy, forecasts[h]))
            features[h].append(_rms(forecasts[h][:, 4:]-real_learned[h][sl]))
            states_dev[h].append(_rms(states[h]-reference_states[h][sl]))
    return summarize_steps(base_case,
                           [torch.cat(x, 0) for x in xys],
                           [torch.cat(x, 0) for x in features],
                           [torch.cat(x, 0) for x in states_dev])


def evaluate_interventions(model, probe, base_case, reference_states, real_learned):
    energy = v7.prior.score.template_energy(probe)
    n = base_case["n"]
    xys = {k: [[] for _ in range(RULES["horizon"])] for k in EXP3_GROUPS}
    features = {k: [[] for _ in range(RULES["horizon"])] for k in EXP3_GROUPS}
    states_dev = {k: [[] for _ in range(RULES["horizon"])] for k in EXP3_GROUPS}
    for i in range(0, n, RULES["batch"]):
        sl = slice(i, min(i+RULES["batch"], n))
        clean = base_case["clean"][sl]
        noisy_last = base_case["noisy_last"][sl]
        h = clean.new_zeros(len(clean), model.hidden_channels, model.FEATURE_SIDE, model.FEATURE_SIDE)
        for j in range(5):
            h = model._update(model.encode_frame(clean[:, j]), h, None)
        z_clear = model.encode_frame(clean[:, 5])
        z_noisy = model.encode_frame(noisy_last)
        h_clear = model._update(z_clear, h, None)
        h_noisy = model._update(z_noisy, h, None)
        combos = {
            "z_clear_h_clear": (z_clear, h_clear),
            "z_clear_h_noisy": (z_clear, h_noisy),
            "z_noisy_h_clear": (z_noisy, h_clear),
            "z_noisy_h_noisy": (z_noisy, h_noisy),
        }
        for key, (z, h6) in combos.items():
            forecasts, states = rollout_after_update(model, z, h6)
            for step in range(RULES["horizon"]):
                xys[key][step].append(old.decode(probe, energy, forecasts[step]))
                features[key][step].append(_rms(forecasts[step][:, 4:]-real_learned[step][sl]))
                states_dev[key][step].append(_rms(states[step]-reference_states[step][sl]))
    return {k: summarize_steps(base_case,
                               [torch.cat(x, 0) for x in xys[k]],
                               [torch.cat(x, 0) for x in features[k]],
                               [torch.cat(x, 0) for x in states_dev[k]])
            for k in EXP3_GROUPS}


def check_reproduction(model, base_case, clean_forecasts):
    out = {}
    clean = base_case["clean"]
    n = base_case["n"]
    for gap in RULES["gaps"]:
        first, second, _ = prior.rollout_sequence(model, clean, gap)
        out[f"clean_k{gap}"] = bool(torch.equal(clean_forecasts[gap], first) and
                                    torch.equal(clean_forecasts[gap+1], second))
    for gap in RULES["gaps"]:
        unit = (base_case["noise_unit"] if gap == 2 else _noise_unit(n, 713+gap))
        noise_seq = clean.clone()
        noise_seq[:, 5] = old.camera(clean[:, 5], unit*RULES["query_noise"])
        flag = True
        for i in range(0, n, RULES["batch"]):
            sl = slice(i, min(i+RULES["batch"], n))
            first, second, _ = prior.rollout_sequence(model, noise_seq[sl], gap)
            ours, _ = rollout_horizon(model, noise_seq[sl], gap+2)
            flag = flag and torch.equal(ours[gap], first) and torch.equal(ours[gap+1], second)
        out[f"noise_k{gap}"] = bool(flag)
    return out
