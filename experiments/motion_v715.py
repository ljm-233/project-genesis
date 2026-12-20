# SPDX-FileCopyrightText: 2026 ljm-233
# SPDX-License-Identifier: AGPL-3.0-only
"""V7.1.5 latent-channel propagation diagnostics on frozen V7 Clear models."""
import torch

from experiments import motion_v710 as old
from experiments import motion_v714 as prev
from experiments.motion_v710 import v7, require

RULES = dict(
    horizon=8,
    batch=24,
    raw_channels=4,
    learned_channels=12,
    hidden_channels=16,
    factors=("raw", "learned", "hidden"),
    effect_metrics=("hit_rate", "double_rate", "coverage", "mae_m", "direction", "stride"),
    noise_scale=.06,
    energy_atol=1e-4,
    energy_rtol=1e-4,
    caveat=("Interventions can create internal states outside the training distribution; "
            "factorial effects are descriptive, not a unique causal mechanism."),
)
LEVELS = (("clear", 0), ("noisy", 1))
LEVEL_NAMES = ("clear", "noisy")
COMBOS = tuple(
    (f"r_{r}_l_{l}_h_{h}", (rv, lv, hv))
    for r, rv in LEVELS for l, lv in LEVELS for h, hv in LEVELS
)
COMBO_NAMES = tuple(name for name, _ in COMBOS)
COMBO_LEVELS = dict(COMBOS)
ENDPOINTS = {
    "z_clear_h_clear": "r_clear_l_clear_h_clear",
    "z_clear_h_noisy": "r_clear_l_clear_h_noisy",
    "z_noisy_h_clear": "r_noisy_l_noisy_h_clear",
    "z_noisy_h_noisy": "r_noisy_l_noisy_h_noisy",
}
EXP3_GROUPS = ("autonomous", "true_visual_features", "history_reset")
PROP_SCALAR_FIELDS = ("raw_rmse_vs_clear", "learned_rmse_vs_clear",
                      "hidden_rmse_vs_clear", "pred_delta_rmse_vs_clear",
                      "raw_rmse_vs_real", "learned_rmse_vs_real",
                      "pred_delta_rmse_vs_real")
PROP_VECTOR_FIELDS = ("visual_cos", "visual_inner")
ENERGY_COMPONENTS = ("raw", "learned", "all")
PROP_ENERGY_FIELDS = tuple(
    f"{comp}_{key}" for comp in ENERGY_COMPONENTS
    for key in ("actual_delta_e", "formula_delta_e"))


def audit():
    row = prev.audit()
    row.update(factors=list(RULES["factors"]),
               combos=[name for name, _ in COMBOS],
               endpoints=ENDPOINTS,
               raw_channels=RULES["raw_channels"],
               learned_channels=RULES["learned_channels"],
               hidden_channels=RULES["hidden_channels"],
               interpretation_caveat=RULES["caveat"])
    return row


def base(limit=None):
    return prev.base(limit)


def _rms(diff):
    return diff.double().square().flatten(1).mean(1).sqrt()


def encode_real_full(model, base_case):
    frames = base_case["future_frames"]
    return [model.encode_frame(frames[:, h]).clone() for h in range(RULES["horizon"])]


def _cos_inner(p, q):
    p = p.double().flatten(1)
    q = q.double().flatten(1)
    np = p.norm(dim=1)
    nq = q.norm(dim=1)
    valid = (np > 0) & (nq > 0)
    dot = (p*q).sum(1)
    denom = torch.where(valid, np*nq, torch.ones_like(np))
    nan = torch.full_like(dot, float("nan"))
    return torch.where(valid, dot/denom, nan), torch.where(valid, dot, nan)


def _prop_block(data, step, mask, available):
    rows = int(mask.sum())
    def mean_of(key):
        vals = data[key][step][mask & torch.isfinite(data[key][step])]
        return float(vals.mean()) if len(vals) else None
    out = {key: mean_of(key) for key in PROP_SCALAR_FIELDS}
    out["hidden_rmse_vs_real"] = None
    if available:
        cos = data["visual_cos"][step][mask]
        inner = data["visual_inner"][step][mask]
        ok = torch.isfinite(cos) & torch.isfinite(inner)
        valid = int(ok.sum())
        out["visual_cosine"] = float(cos[ok].mean()) if valid else None
        out["visual_inner_product"] = float(inner[ok].mean()) if valid else None
        out["visual_valid_rows"] = valid
        out["visual_zero_norm_rows"] = rows-valid
    else:
        out["visual_cosine"] = None
        out["visual_inner_product"] = None
        out["visual_valid_rows"] = None
        out["visual_zero_norm_rows"] = None
    for comp in ENERGY_COMPONENTS:
        actual = data[f"{comp}_actual_delta_e"][step][mask]
        formula = data[f"{comp}_formula_delta_e"][step][mask]
        finite = torch.isfinite(actual) & torch.isfinite(formula)
        valid = int(finite.sum())
        if available and valid:
            a, f = actual[finite], formula[finite]
            error = (a-f).abs()
            scale = torch.maximum(a.abs(), f.abs())
            matches = bool((error <= RULES["energy_atol"]+RULES["energy_rtol"]*scale).all())
            out[f"{comp}_delta_e"] = float(a.mean())
            out[f"{comp}_formula_delta_e"] = float(f.mean())
            out[f"{comp}_formula_max_abs_error"] = float(error.max())
            out[f"{comp}_formula_matches"] = matches
            out[f"{comp}_amplified_ratio"] = float((a > 0).double().mean())
            out[f"{comp}_attenuated_ratio"] = float((a < 0).double().mean())
            out[f"{comp}_unchanged_ratio"] = float((a == 0).double().mean())
            out[f"{comp}_valid_samples"] = valid
        else:
            out[f"{comp}_delta_e"] = None
            out[f"{comp}_formula_delta_e"] = None
            out[f"{comp}_formula_max_abs_error"] = None
            out[f"{comp}_formula_matches"] = None
            out[f"{comp}_amplified_ratio"] = None
            out[f"{comp}_attenuated_ratio"] = None
            out[f"{comp}_unchanged_ratio"] = None
            out[f"{comp}_valid_samples"] = 0
    out["next_increment_available"] = available
    return out


def _prop_steps(base_case, data):
    n = base_case["n"]
    all_mask = torch.ones(n, dtype=torch.bool)
    slow, fast = base_case["slow"], ~base_case["slow"]
    steps = {}
    for step in range(RULES["horizon"]):
        available = step < RULES["horizon"]-1
        block = _prop_block(data, step, all_mask, available)
        block["by_speed"] = dict(
            slow=_prop_block(data, step, slow, available),
            fast=_prop_block(data, step, fast, available),
        )
        block["by_speed"]["slow"]["speed_m_s"] = .5
        block["by_speed"]["fast"]["speed_m_s"] = 1.
        steps[str(step+1)] = block
    return steps


def evaluate_combos(model, probe, base_case, clean_forecasts, clean_states, real_full):
    energy = v7.prior.score.template_energy(probe)
    n = base_case["n"]
    acc = {}
    for name in COMBO_NAMES:
        acc[name] = dict(
            xys=[[] for _ in range(RULES["horizon"])],
            feature=[[] for _ in range(RULES["horizon"])],
            state=[[] for _ in range(RULES["horizon"])],
            prop={field: [[] for _ in range(RULES["horizon"])]
                  for field in PROP_SCALAR_FIELDS + PROP_VECTOR_FIELDS + PROP_ENERGY_FIELDS},
        )
    repro = {name: True for name in ENDPOINTS}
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
        raws = {"clear": z_clear[:, :RULES["raw_channels"]],
                "noisy": z_noisy[:, :RULES["raw_channels"]]}
        learns = {"clear": z_clear[:, RULES["raw_channels"]:],
                  "noisy": z_noisy[:, RULES["raw_channels"]:]}
        hs = {"clear": h_clear, "noisy": h_noisy}
        clean_incs = [model.predict_delta(clean_states[t][sl]) for t in range(RULES["horizon"])]
        batch_results = {}
        for name, (r, l, hv) in COMBOS:
            z = torch.cat((raws[LEVEL_NAMES[r]], learns[LEVEL_NAMES[l]]), 1)
            forecasts, states = prev.rollout_after_update(
                model, z, hs[LEVEL_NAMES[hv]], RULES["horizon"])
            batch_results[name] = (forecasts, states)
        for ref_name, combo_name in ENDPOINTS.items():
            if ref_name.startswith("z_clear_h_clear"):
                zref, href = z_clear, h_clear
            elif ref_name == "z_clear_h_noisy":
                zref, href = z_clear, h_noisy
            elif ref_name == "z_noisy_h_clear":
                zref, href = z_noisy, h_clear
            else:
                zref, href = z_noisy, h_noisy
            rf, rs = prev.rollout_after_update(model, zref, href, RULES["horizon"])
            cf, cs = batch_results[combo_name]
            ok = all(torch.equal(rf[t], cf[t]) and torch.equal(rs[t], cs[t])
                     for t in range(RULES["horizon"]))
            repro[ref_name] = repro[ref_name] and ok
        for name, (r, l, hv) in COMBOS:
            forecasts, states = batch_results[name]
            bucket = acc[name]
            for t in range(RULES["horizon"]):
                fc, st = forecasts[t], states[t]
                clean_f = clean_forecasts[t][sl]
                clean_s = clean_states[t][sl]
                real = real_full[t][sl]
                prev_real = real_full[t-1][sl] if t > 0 else z_clear
                inc = model.predict_delta(st)
                raw_clear = _rms(fc[:, :RULES["raw_channels"]] -
                                 clean_f[:, :RULES["raw_channels"]])
                learned_clear = _rms(fc[:, RULES["raw_channels"]:] -
                                     clean_f[:, RULES["raw_channels"]:])
                hidden_clear = _rms(st-clean_s)
                pred_clear = _rms(inc-clean_incs[t])
                raw_real = _rms(fc[:, :RULES["raw_channels"]] -
                                real[:, :RULES["raw_channels"]])
                learned_real = _rms(fc[:, RULES["raw_channels"]:] -
                                    real[:, RULES["raw_channels"]:])
                pred_real = _rms(inc-(real-prev_real))
                bucket["xys"][t].append(old.decode(probe, energy, fc))
                bucket["feature"][t].append(learned_real)
                bucket["state"][t].append(hidden_clear)
                bucket["prop"]["raw_rmse_vs_clear"][t].append(raw_clear)
                bucket["prop"]["learned_rmse_vs_clear"][t].append(learned_clear)
                bucket["prop"]["hidden_rmse_vs_clear"][t].append(hidden_clear)
                bucket["prop"]["pred_delta_rmse_vs_clear"][t].append(pred_clear)
                bucket["prop"]["raw_rmse_vs_real"][t].append(raw_real)
                bucket["prop"]["learned_rmse_vs_real"][t].append(learned_real)
                bucket["prop"]["pred_delta_rmse_vs_real"][t].append(pred_real)
                nan_rows = torch.full((len(clean),), float("nan"))
                if t < RULES["horizon"]-1:
                    pv = fc-clean_f
                    q = model.predict_delta(states[t+1])-clean_incs[t+1]
                    p_next = forecasts[t+1]-clean_forecasts[t+1][sl]
                    vc, vi = _cos_inner(pv, q)
                    for comp, channels in (("raw", slice(0, RULES["raw_channels"])),
                                           ("learned", slice(RULES["raw_channels"], None)),
                                           ("all", slice(None))):
                        pc = pv[:, channels].double().flatten(1)
                        nc = p_next[:, channels].double().flatten(1)
                        qc = q[:, channels].double().flatten(1)
                        actual = nc.square().sum(1)-pc.square().sum(1)
                        formula = 2*(pc*qc).sum(1)+qc.square().sum(1)
                        bucket["prop"][f"{comp}_actual_delta_e"][t].append(actual)
                        bucket["prop"][f"{comp}_formula_delta_e"][t].append(formula)
                else:
                    vc = vi = nan_rows
                    for comp in ENERGY_COMPONENTS:
                        bucket["prop"][f"{comp}_actual_delta_e"][t].append(nan_rows)
                        bucket["prop"][f"{comp}_formula_delta_e"][t].append(nan_rows)
                bucket["prop"]["visual_cos"][t].append(vc)
                bucket["prop"]["visual_inner"][t].append(vi)
    exp1, exp2 = {}, {}
    for name in COMBO_NAMES:
        bucket = acc[name]
        xys = [torch.cat(x, 0) for x in bucket["xys"]]
        feature = [torch.cat(x, 0) for x in bucket["feature"]]
        state = [torch.cat(x, 0) for x in bucket["state"]]
        prop_data = {k: [torch.cat(x, 0) for x in v] for k, v in bucket["prop"].items()}
        standard = prev.summarize_steps(base_case, xys, feature, state)
        exp1[name] = standard
        exp2[name] = dict(metrics=standard, propagation=_prop_steps(base_case, prop_data))
    return exp1, exp2, repro


def evaluate_references(model, probe, base_case, clean_forecasts, clean_states, real_full):
    energy = v7.prior.score.template_energy(probe)
    n = base_case["n"]
    real_learned = [r[:, RULES["raw_channels"]:] for r in real_full]
    out = {"autonomous": prev.evaluate_forecasts(
        model, probe, base_case, clean_forecasts, clean_states, clean_states, real_learned)}
    for name in ("true_visual_features", "history_reset"):
        out[name] = None
    acc = {name: dict(xys=[[] for _ in range(RULES["horizon"])],
                      feature=[[] for _ in range(RULES["horizon"])],
                      state=[[] for _ in range(RULES["horizon"])])
           for name in ("true_visual_features", "history_reset")}
    for i in range(0, n, RULES["batch"]):
        sl = slice(i, min(i+RULES["batch"], n))
        clean = base_case["clean"][sl]
        future = base_case["future_frames"][sl]
        h = clean.new_zeros(len(clean), model.hidden_channels, model.FEATURE_SIDE, model.FEATURE_SIDE)
        for j in range(5):
            h = model._update(model.encode_frame(clean[:, j]), h, None)
        current = model.encode_frame(clean[:, 5])
        for t in range(RULES["horizon"]):
            updated = model._update(current, h, None)
            forecast = current + model.predict_delta(updated)
            acc["true_visual_features"]["xys"][t].append(old.decode(probe, energy, forecast))
            acc["true_visual_features"]["feature"][t].append(
                _rms(forecast[:, RULES["raw_channels"]:] -
                     real_full[t][sl][:, RULES["raw_channels"]:]))
            acc["true_visual_features"]["state"][t].append(_rms(updated-clean_states[t][sl]))
            h, current = updated, real_full[t][sl]
        all_true = torch.cat((clean, future), 1)
        zero = clean.new_zeros(len(clean), model.hidden_channels, model.FEATURE_SIDE, model.FEATURE_SIDE)
        for t in range(RULES["horizon"]):
            seq = all_true[:, t:t+6]
            z = model.encode_frame(seq[:, -1])
            mem = zero
            for j in range(5):
                mem = model._update(model.encode_frame(seq[:, j]), mem, None)
            branch = old.advance(model, z, mem)
            acc["history_reset"]["xys"][t].append(old.decode(probe, energy, branch.forecast))
            acc["history_reset"]["feature"][t].append(
                _rms(branch.forecast[:, RULES["raw_channels"]:] -
                     real_full[t][sl][:, RULES["raw_channels"]:]))
            acc["history_reset"]["state"][t].append(_rms(branch.memory-clean_states[t][sl]))
    for name in ("true_visual_features", "history_reset"):
        bucket = acc[name]
        out[name] = prev.summarize_steps(
            base_case,
            [torch.cat(x, 0) for x in bucket["xys"]],
            [torch.cat(x, 0) for x in bucket["feature"]],
            [torch.cat(x, 0) for x in bucket["state"]],
        )
    return out


def _value(exp1, combo, step, metric, subset):
    block = exp1[combo][str(step)]
    if subset != "overall":
        block = block["by_speed"][subset]
    return block.get(metric)


def factorial_effects(exp1):
    out = {}
    for step in range(1, RULES["horizon"]+1):
        out[str(step)] = {}
        for metric in RULES["effect_metrics"]:
            out[str(step)][metric] = {}
            for subset in ("overall", "slow", "fast"):
                vals = [_value(exp1, name, step, metric, subset) for name in COMBO_NAMES]
                if any(v is None for v in vals):
                    out[str(step)][metric][subset] = None
                    continue
                sums = {k: 0. for k in ("raw", "learned", "hidden", "raw_x_learned",
                                        "raw_x_hidden", "learned_x_hidden",
                                        "raw_x_learned_x_hidden")}
                for (name, (r, l, h)), v in zip(COMBOS, vals, strict=True):
                    sr, sl, sh = (1 if r else -1), (1 if l else -1), (1 if h else -1)
                    sums["raw"] += sr*v
                    sums["learned"] += sl*v
                    sums["hidden"] += sh*v
                    sums["raw_x_learned"] += sr*sl*v
                    sums["raw_x_hidden"] += sr*sh*v
                    sums["learned_x_hidden"] += sl*sh*v
                    sums["raw_x_learned_x_hidden"] += sr*sl*sh*v
                out[str(step)][metric][subset] = {k: v/4. for k, v in sums.items()}
    return out
