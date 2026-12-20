# SPDX-FileCopyrightText: 2026 ljm-233
# SPDX-License-Identifier: AGPL-3.0-only
"""V7.1.6 autonomous H1–H8 evaluation, baselines, propagation and gates."""
from time import perf_counter

import torch

from experiments import motion_v2_score as calibrator
from experiments import motion_v61_score as readout
from experiments import motion_v710 as old
from experiments import motion_v714 as prev
from experiments import two_frame_motion as v1
from experiments import motion_v716_data as data
from experiments.motion_v2_data import require

RULES = dict(
    radius_m=.25,
    horizon=8,
    pairs=300,
    noise_scale=.06,
    main_noise_seed=716,
    main_noise_kind="positive",
    gate_noisy_steps=[4, 6],
    gate_clear_steps=[1, 4, 6],
    gate_speed_steps=[4, 6],
    gate_coverage_steps=[1, 4, 6],
    min_noisy_double_gain=.05,
    max_clear_double_drop=.02,
    max_speed_hit_drop=.02,
    min_coverage=.95,
    max_coverage_drop=.01,
    min_seeds=4,
    exploratory_levels=[0., .01, .03, .12],
    energy_atol=1e-4,
    energy_rtol=1e-4,
)
CHECKLIST = (
    dict(id="noisy_h4_double_gain", condition="noisy", step=4, metric="double_rate",
         subset="overall", threshold="B-A >= +5pp"),
    dict(id="noisy_h6_double_gain", condition="noisy", step=6, metric="double_rate",
         subset="overall", threshold="B-A >= +5pp"),
    dict(id="clear_h1_double_drop", condition="clear", step=1, metric="double_rate",
         subset="overall", threshold="A-B <= 2pp"),
    dict(id="clear_h4_double_drop", condition="clear", step=4, metric="double_rate",
         subset="overall", threshold="A-B <= 2pp"),
    dict(id="clear_h6_double_drop", condition="clear", step=6, metric="double_rate",
         subset="overall", threshold="A-B <= 2pp"),
    *[
        dict(id=f"hit_drop_{condition}_{speed}_h{step}", condition=condition, step=step,
             metric="hit_rate", subset=speed, threshold="A-B <= 2pp")
        for condition in ("clear", "noisy") for speed in ("slow", "fast")
        for step in RULES["gate_speed_steps"]
    ],
    *[
        dict(id=f"coverage_{condition}_h{step}", condition=condition, step=step,
             metric="coverage", subset="overall", threshold="B >= 95% and A-B <= 1pp")
        for condition in ("clear", "noisy") for step in RULES["gate_coverage_steps"]
    ],
)


def _rms(diff):
    return diff.double().square().flatten(1).mean(1).sqrt()


def _pair_noise(n, seed, frames=1):
    gen = torch.Generator().manual_seed(seed)
    return torch.rand((n//2, frames, 1, 64, 64), generator=gen).repeat_interleave(2, 0)


def _diff_stats(a, b):
    d = (a.double()-b.double())
    return dict(mean=float(d.mean()), rms=float(d.square().mean().sqrt()),
                pixels=int(d.numel()))


def _history_tensor(paths):
    points = [q for p in paths for q in data.history_points(p)]
    return v1.images(points).view(len(paths), 6, 1, 64, 64)


def make_base(paths, noise_seed=716):
    n = len(paths)
    require(n % 2 == 0 and all(len(p) >= 14 for p in paths), "bad eval paths")
    clean = _history_tensor(paths)
    pts = torch.tensor([p[4] for p in paths], dtype=torch.double)/2
    velocity = torch.tensor([(p[4][0]-p[3][0], p[4][1]-p[3][1]) for p in paths],
                            dtype=torch.double)/2
    speed = velocity.norm(dim=1)
    future = []
    for h in range(1, RULES["horizon"]+1):
        future.append(v1.images(p[4+h] for p in paths))
    future = torch.stack(future, 1)
    return dict(paths=paths, n=n, clean=clean, center=pts, velocity=velocity,
                speed=speed, slow=speed == .5,
                targets=[pts+h*velocity for h in range(1, RULES["horizon"]+1)],
                future_frames=future, noise_seed=noise_seed)


def observed_history(base, kind, scale=.06, seed=None):
    clean = base["clean"]
    n = base["n"]
    out = clean.clone()
    if kind == "clear":
        return out, dict(mean=0., rms=0., pixels=0)
    if kind == "positive":
        unit = _pair_noise(n, base["noise_seed"] if seed is None else seed)
        out[:, 5] = old.camera(clean[:, 5], unit[:, 0]*scale)
    elif kind == "zero_mean":
        unit = _pair_noise(n, base["noise_seed"] if seed is None else seed)
        out[:, 5] = old.camera(clean[:, 5], (unit[:, 0]-.5)*scale)
    elif kind == "six_frame_independent":
        unit = _pair_noise(n, base["noise_seed"] if seed is None else seed, frames=6)
        for j in range(6):
            out[:, j] = old.camera(clean[:, j], unit[:, j]*scale)
    elif kind == "fixed_background":
        gen = torch.Generator().manual_seed(base["noise_seed"] if seed is None else seed)
        fixed = torch.rand((1, 1, 64, 64), generator=gen)
        for j in range(6):
            out[:, j] = old.camera(clean[:, j], fixed*scale)
    else:
        raise ValueError("unknown noise kind: "+kind)
    return out, _diff_stats(out, clean)


def _rejections(flags, mask):
    return {key: int((value & mask).sum()) for key, value in flags.items()
            if value.dtype == torch.bool}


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
    side = (step[:, 0]*unit[:, 1] - step[:, 1]*unit[:, 0]).abs()
    valid_trans = valid & valid_prev
    direction_ok = valid_trans & (forward > side)
    stride = forward/base_case["speed"]
    err_vals = error[mask & valid]
    valid_adjacent = int((valid_trans & mask).sum())
    stride_vals = stride[mask & valid_trans & torch.isfinite(stride)]
    full_coverage = rows > 0 and bool(valid[mask].all())
    return dict(
        n=rows,
        coverage=float((valid & mask).sum())/rows if rows else None,
        hit_rate=float((hit & mask).sum())/rows if rows else None,
        mae_m=float(err_vals.mean()) if full_coverage else None,
        p95_m=float(err_vals.quantile(.95)) if full_coverage else None,
        valid_only_mae_m=float(err_vals.mean()) if len(err_vals) else None,
        valid_only_p95_m=float(err_vals.quantile(.95)) if len(err_vals) else None,
        valid_adjacent_endpoints=valid_adjacent,
        direction_denominator=valid_adjacent,
        stride_denominator=int(len(stride_vals)),
        direction=float((direction_ok & mask).sum())/valid_adjacent if valid_adjacent else None,
        stride=float(stride_vals.mean()) if len(stride_vals) else None,
        feature_rmse=(float(feature_dev[mask & torch.isfinite(feature_dev)].mean())
                      if feature_dev is not None and bool((mask & torch.isfinite(feature_dev)).any())
                      else None),
        state_deviation=(float(state_dev[mask & torch.isfinite(state_dev)].mean())
                         if state_dev is not None and bool((mask & torch.isfinite(state_dev)).any())
                         else None),
    )


def _speed_groups(base_case):
    speed = base_case["speed"]
    if bool((base_case["velocity"] != 0).all(dim=1).all()):
        require(bool((speed == speed[0]).all()), "expected one diagonal speed")
        return {"diagonal": (speed == speed[0], float(speed[0]))}
    require(bool(((speed == .5) | (speed == 1.)).all()), "unexpected axial speed")
    return {"slow": (speed == .5, .5), "fast": (speed == 1., 1.)}


def summarize_steps(base_case, xys, feature_dev, state_dev, start_from_truth=False):
    """Same missing-answer rules as V7.1.4; teacher-forced branches may use true starts."""
    n = base_case["n"]
    all_mask = torch.ones(n, dtype=torch.bool)
    groups = _speed_groups(base_case)
    steps = {}
    prev_xy = base_case["center"]
    for h in range(RULES["horizon"]):
        xy = xys[h]
        step_start = (base_case["center"] if h == 0 else base_case["targets"][h-1]) \
            if start_from_truth else prev_xy
        hit = old.hit(xy, base_case["targets"][h])
        pairs = hit[::2] & hit[1::2]
        block = _block_metrics(base_case, h, xy, step_start,
                               feature_dev[h], state_dev[h], all_mask)
        block["double_rate"] = float(pairs.sum())/len(pairs)
        block["double_count"] = int(pairs.sum())
        block["n_pairs"] = len(pairs)
        block["stride_start"] = ("truth_previous_target" if start_from_truth
                                 else "previous_prediction")
        block["by_speed"] = {}
        for name, (mask, speed) in groups.items():
            group = _block_metrics(base_case, h, xy, step_start, feature_dev[h], state_dev[h], mask)
            group["speed_m_s"] = speed
            block["by_speed"][name] = group
        steps[str(h+1)] = block
        prev_xy = xy
    return steps


def _decode(z, probe, energy):
    xy, flags = readout.decode(z, probe, energy)
    require(not flags["reject_score_nonfinite"].any(), "nonfinite score")
    return xy.double(), flags


@torch.inference_mode()
def rollout_and_summary(model, probe, base_case, observed, reference_states=None,
                        start_from_truth=False):
    forecasts, states = prev.rollout_full(model, observed)
    energy = readout.template_energy(probe)
    real = [model.encode_frame(base_case["future_frames"][:, h])[:, 4:]
            for h in range(RULES["horizon"])]
    xys, flags, feature, state_dev = [], [], [], []
    for h in range(RULES["horizon"]):
        xy, fl = _decode(forecasts[h], probe, energy)
        xys.append(xy)
        flags.append(fl)
        feature.append(_rms(forecasts[h][:, 4:]-real[h]))
        if reference_states is None:
            state_dev.append(torch.zeros(base_case["n"], dtype=torch.double))
        else:
            state_dev.append(_rms(states[h]-reference_states[h]))
    summary = summarize_steps(base_case, xys, feature, state_dev, start_from_truth)
    all_mask = torch.ones(base_case["n"], dtype=torch.bool)
    groups = _speed_groups(base_case)
    for h in range(RULES["horizon"]):
        block = summary[str(h+1)]
        block["rejections"] = dict(
            overall=_rejections(flags[h], all_mask),
            **{name: _rejections(flags[h], mask) for name, (mask, _) in groups.items()},
        )
    return dict(summary=summary, forecasts=forecasts, states=states, xys=xys)


def _prop_block(metrics, mask, available):
    def mean(key):
        vals = metrics[key][mask]
        vals = vals[torch.isfinite(vals)]
        return float(vals.mean()) if len(vals) else None
    out = {
        "raw_rmse_vs_clear": mean("raw_rmse_vs_clear"),
        "learned_rmse_vs_clear": mean("learned_rmse_vs_clear"),
        "hidden_rmse_vs_clear": mean("hidden_rmse_vs_clear"),
        "hidden_rmse_vs_real": None,
        "pred_delta_rmse_vs_clear": mean("pred_delta_rmse_vs_clear"),
        "raw_rmse_vs_real": mean("raw_rmse_vs_real"),
        "learned_rmse_vs_real": mean("learned_rmse_vs_real"),
        "pred_delta_rmse_vs_real": mean("pred_delta_rmse_vs_real"),
    }
    rows = int(mask.sum())
    if available:
        cos, inner = metrics["visual_cos"][mask], metrics["visual_inner"][mask]
        ok = torch.isfinite(cos) & torch.isfinite(inner)
        valid = int(ok.sum())
        out["visual_cosine"] = float(cos[ok].mean()) if valid else None
        out["visual_inner_product"] = float(inner[ok].mean()) if valid else None
        out["visual_valid_rows"] = valid
        out["visual_zero_norm_rows"] = rows-valid
    else:
        out.update(visual_cosine=None, visual_inner_product=None,
                   visual_valid_rows=None, visual_zero_norm_rows=None)
    for comp in ("raw", "learned", "all"):
        actual = metrics[f"{comp}_actual_delta_e"][mask]
        formula = metrics[f"{comp}_formula_delta_e"][mask]
        finite = torch.isfinite(actual) & torch.isfinite(formula)
        valid = int(finite.sum())
        if available and valid:
            a, f = actual[finite], formula[finite]
            err = (a-f).abs()
            scale = torch.maximum(a.abs(), f.abs())
            out[f"{comp}_delta_e"] = float(a.mean())
            out[f"{comp}_formula_delta_e"] = float(f.mean())
            out[f"{comp}_formula_max_abs_error"] = float(err.max())
            out[f"{comp}_formula_matches"] = bool(
                (err <= RULES["energy_atol"]+RULES["energy_rtol"]*scale).all())
            out[f"{comp}_amplified_ratio"] = float((a > 0).double().mean())
            out[f"{comp}_attenuated_ratio"] = float((a < 0).double().mean())
            out[f"{comp}_unchanged_ratio"] = float((a == 0).double().mean())
            out[f"{comp}_valid_samples"] = valid
        else:
            out.update({f"{comp}_delta_e": None, f"{comp}_formula_delta_e": None,
                        f"{comp}_formula_max_abs_error": None, f"{comp}_formula_matches": None,
                        f"{comp}_amplified_ratio": None, f"{comp}_attenuated_ratio": None,
                        f"{comp}_unchanged_ratio": None, f"{comp}_valid_samples": 0})
    out["next_increment_available"] = available
    return out


def propagation(model, base_case, clear_f, clear_s, noisy_f, noisy_s):
    n = base_case["n"]
    all_mask = torch.ones(n, dtype=torch.bool)
    groups = _speed_groups(base_case)
    real = [model.encode_frame(base_case["future_frames"][:, h])
            for h in range(RULES["horizon"])]
    clean_incs = [model.predict_delta(clear_s[h]) for h in range(RULES["horizon"])]
    noisy_incs = [model.predict_delta(noisy_s[h]) for h in range(RULES["horizon"])]
    keys = ("raw_rmse_vs_clear", "learned_rmse_vs_clear", "hidden_rmse_vs_clear",
            "pred_delta_rmse_vs_clear", "raw_rmse_vs_real", "learned_rmse_vs_real",
            "pred_delta_rmse_vs_real", "visual_cos", "visual_inner")
    metrics = {key: [] for key in keys}
    for comp in ("raw", "learned", "all"):
        metrics[f"{comp}_actual_delta_e"] = []
        metrics[f"{comp}_formula_delta_e"] = []
    for h in range(RULES["horizon"]):
        f, cf, s, cs = noisy_f[h], clear_f[h], noisy_s[h], clear_s[h]
        p = f-cf
        metrics["raw_rmse_vs_clear"].append(_rms(p[:, :4]))
        metrics["learned_rmse_vs_clear"].append(_rms(p[:, 4:]))
        metrics["hidden_rmse_vs_clear"].append(_rms(s-cs))
        metrics["pred_delta_rmse_vs_clear"].append(_rms(noisy_incs[h]-clean_incs[h]))
        metrics["raw_rmse_vs_real"].append(_rms(f[:, :4]-real[h][:, :4]))
        metrics["learned_rmse_vs_real"].append(_rms(f[:, 4:]-real[h][:, 4:]))
        metrics["pred_delta_rmse_vs_real"].append(
            _rms(noisy_incs[h]-(real[h]-real[h-1] if h else real[h]-model.encode_frame(base_case["clean"][:, 5]))))
        nan = torch.full((n,), float("nan"))
        if h < RULES["horizon"]-1:
            q = noisy_incs[h+1]-clean_incs[h+1]
            p_next = noisy_f[h+1]-clear_f[h+1]
            pv = p.double().flatten(1)
            qv = q.double().flatten(1)
            dot = (pv*qv).sum(1)
            norms = pv.norm(dim=1)*qv.norm(dim=1)
            cos = torch.where((pv.norm(dim=1) > 0) & (qv.norm(dim=1) > 0),
                              dot/norms, nan)
            inner = torch.where((pv.norm(dim=1) > 0) & (qv.norm(dim=1) > 0), dot, nan)
            metrics["visual_cos"].append(cos)
            metrics["visual_inner"].append(inner)
            for comp, channels in (("raw", slice(0, 4)), ("learned", slice(4, None)),
                                   ("all", slice(None))):
                pc = p[:, channels].double().flatten(1)
                nc = p_next[:, channels].double().flatten(1)
                qc = q[:, channels].double().flatten(1)
                actual = nc.square().sum(1)-pc.square().sum(1)
                formula = 2*(pc*qc).sum(1)+qc.square().sum(1)
                metrics[f"{comp}_actual_delta_e"].append(actual)
                metrics[f"{comp}_formula_delta_e"].append(formula)
        else:
            metrics["visual_cos"].append(nan)
            metrics["visual_inner"].append(nan)
            for comp in ("raw", "learned", "all"):
                metrics[f"{comp}_actual_delta_e"].append(nan)
                metrics[f"{comp}_formula_delta_e"].append(nan)
    metrics = {key: torch.stack(vals, 1) for key, vals in metrics.items()}
    out = {}
    for h in range(RULES["horizon"]):
        available = h < RULES["horizon"]-1
        one = {k: v[:, h:h+1] for k, v in metrics.items()}
        def b(m):
            return _prop_block(one, m, available)
        block = b(all_mask)
        block["by_speed"] = {name: dict(b(mask), speed_m_s=speed)
                             for name, (mask, speed) in groups.items()}
        out[str(h+1)] = block
    return out


@torch.inference_mode()
def baselines(model, probe, base_case, observed):
    energy = readout.template_energy(probe)
    real_xy = []
    for h in range(RULES["horizon"]):
        z = model.encode_frame(base_case["future_frames"][:, h])
        xy, _ = _decode(z, probe, energy)
        real_xy.append(xy)
    pixel_prev = v1.pixel_position((observed[:, 4] > .5).float()).double()
    pixel_cur = v1.pixel_position((observed[:, 5] > .5).float()).double()
    pixel = [pixel_cur+(h+1)*(pixel_cur-pixel_prev) for h in range(RULES["horizon"])]
    analytic = [base_case["center"]+h*base_case["velocity"]
                for h in range(1, RULES["horizon"]+1)]
    static = [base_case["center"].clone() for _ in range(RULES["horizon"])]
    none8 = [None]*RULES["horizon"]
    return dict(
        analytic=summarize_steps(base_case, analytic, none8, none8),
        real=summarize_steps(base_case, real_xy, none8, none8, start_from_truth=True),
        pixel=summarize_steps(base_case, pixel, none8, none8),
        static=summarize_steps(base_case, static, none8, none8),
    )


@torch.inference_mode()
def score_condition(model, probe, base_case, observed, reference_states=None,
                    compute_propagation=False, clear_pair=None):
    start = perf_counter()
    result = rollout_and_summary(model, probe, base_case, observed,
                                 reference_states=reference_states)
    out = dict(metrics=result["summary"], wall_s=perf_counter()-start,
               windows=base_case["n"])
    if compute_propagation:
        require(clear_pair is not None, "missing clear pair")
        cf, cs = clear_pair
        out["propagation"] = propagation(model, base_case, cf, cs,
                                         result["forecasts"], result["states"])
    return out, result


@torch.inference_mode()
def evaluate_main(model, probe, base_case):
    start = perf_counter()
    clear_obs, clear_stats = observed_history(base_case, "clear")
    noisy_obs, noisy_stats = observed_history(base_case, "positive",
                                              RULES["noise_scale"],
                                              base_case["noise_seed"])
    clear, clear_res = score_condition(model, probe, base_case, clear_obs)
    noisy, noisy_res = score_condition(model, probe, base_case, noisy_obs,
                                       reference_states=clear_res["states"],
                                       compute_propagation=True,
                                       clear_pair=(clear_res["forecasts"], clear_res["states"]))
    return dict(
        clear=clear["metrics"], noisy=noisy["metrics"],
        propagation=noisy["propagation"],
        baselines=dict(clear=baselines(model, probe, base_case, clear_obs),
                       noisy=baselines(model, probe, base_case, noisy_obs)),
        noise_stats=dict(clear=clear_stats, noisy=noisy_stats),
        cost=dict(main_wall_s=perf_counter()-start,
                  rollout_wall_s=clear["wall_s"]+noisy["wall_s"],
                  windows=base_case["n"], pairs=base_case["n"]//2),
    )


@torch.inference_mode()
def evaluate_exploratory(model, probe, base_case):
    out = {}
    start = perf_counter()
    # Each fixture needs its own clean reference. Reuse the first (clear) rollout.
    reference = None
    require(RULES["exploratory_levels"][0] == 0, "clean reference must run first")
    for scale in RULES["exploratory_levels"]:
        name = f"positive_{scale:.2f}"
        obs, stats = observed_history(base_case, "positive" if scale else "clear",
                                      scale, base_case["noise_seed"]+int(round(scale*1000)))
        summary, result = score_condition(model, probe, base_case, obs, reference)
        if scale == 0:
            reference = result["states"]
        del result
        out[name] = dict(metrics=summary["metrics"], noise_stats=stats)
    for kind in ("zero_mean", "six_frame_independent", "fixed_background"):
        name = f"{kind}_{RULES['noise_scale']:.2f}"
        obs, stats = observed_history(base_case, kind, RULES["noise_scale"],
                                      base_case["noise_seed"]+17)
        summary, _ = score_condition(model, probe, base_case, obs, reference)
        out[name] = dict(metrics=summary["metrics"], noise_stats=stats)
    diagonal = make_base(data.diagonal_paths(), base_case["noise_seed"]+29)
    reference = None
    for kind, scale in (("clear", 0.), ("positive", RULES["noise_scale"])):
        name = "diagonal_"+("clear" if kind == "clear" else f"positive_{scale:.2f}")
        obs, stats = observed_history(diagonal, kind, scale, diagonal["noise_seed"])
        summary, result = score_condition(model, probe, diagonal, obs, reference)
        if kind == "clear":
            reference = result["states"]
        out[name] = dict(metrics=summary["metrics"], noise_stats=stats)
    out["wall_s"] = perf_counter()-start
    return out


def calibrate(model, paths):
    views = [p[3:10] for p in paths]
    probe = calibrator.calibrate(model, views)
    require(all(torch.isfinite(t).all() for t in probe), "nonfinite probe")
    return probe


def _metric(summary, step, metric, subset="overall"):
    block = summary[str(step)]
    if subset != "overall":
        block = block["by_speed"][subset]
    return block.get(metric)


def compare_seed(seed, arms):
    """B is robust-training arm; A is clean baseline arm."""
    require(set(arms) == {"A", "B"}, "need A and B")
    a, b = arms["A"]["main"], arms["B"]["main"]
    eps = 1e-9
    checks = {}
    for step in RULES["gate_noisy_steps"]:
        ai = _metric(a["noisy"], step, "double_rate")
        bi = _metric(b["noisy"], step, "double_rate")
        checks[f"noisy_h{step}_double_gain"] = (
            ai is not None and bi is not None
            and bi-ai >= RULES["min_noisy_double_gain"]-eps)
    for step in RULES["gate_clear_steps"]:
        ai = _metric(a["clear"], step, "double_rate")
        bi = _metric(b["clear"], step, "double_rate")
        checks[f"clear_h{step}_double_drop"] = (
            ai is not None and bi is not None
            and ai-bi <= RULES["max_clear_double_drop"]+eps)
    for condition in ("clear", "noisy"):
        for speed in ("slow", "fast"):
            for step in RULES["gate_speed_steps"]:
                ai = _metric(a[condition], step, "hit_rate", speed)
                bi = _metric(b[condition], step, "hit_rate", speed)
                checks[f"hit_drop_{condition}_{speed}_h{step}"] = (
                    ai is not None and bi is not None
                    and ai-bi <= RULES["max_speed_hit_drop"]+eps)
        for step in RULES["gate_coverage_steps"]:
            ai = _metric(a[condition], step, "coverage")
            bi = _metric(b[condition], step, "coverage")
            checks[f"coverage_{condition}_h{step}"] = (
                ai is not None and bi is not None
                and bi >= RULES["min_coverage"]-eps
                and ai-bi <= RULES["max_coverage_drop"]+eps)
    h8 = {}
    for condition in ("clear", "noisy"):
        for arm, row in (("A", a), ("B", b)):
            h8[f"{arm}_{condition}"] = dict(
                double_rate=_metric(row[condition], 8, "double_rate"),
                hit_rate=_metric(row[condition], 8, "hit_rate"),
                coverage=_metric(row[condition], 8, "coverage"))
    return dict(seed=seed, checks=checks, supports=all(checks.values()), h8=h8)


def verdict(rows):
    require([r["seed"] for r in rows] == [1, 2, 3, 4, 5], "need five paired seeds")
    good = [r["seed"] for r in rows if r["supports"]]
    return dict(supporting_seeds=good, passed=len(good) >= RULES["min_seeds"],
                min_seeds=RULES["min_seeds"], h8_separate_report=True)
