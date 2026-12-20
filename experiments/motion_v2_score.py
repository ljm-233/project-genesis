# SPDX-FileCopyrightText: 2026 ljm-233
# SPDX-License-Identifier: AGPL-3.0-only
"""CPU-only frozen scoring. Invalid rows are counted, never silently discarded."""
from statistics import mean

import torch
from torch.nn import functional as F

from experiments import two_frame_motion as v1
from experiments.motion_v2_data import require

SPEEDS = (.5, 1.)
ARMS = ("model", "last_only", "swap", "real", "static", "pixel_cv")
RULES = dict(first_mae_increase_m=.01, first_pair_min=.98, first_pair_drop=.01,
             second_max=.25, slow_gain=.10, fast_max_increase=.03,
             fifth_relative_gain=.20, paired_wins=4)


@torch.inference_mode()
def calibrate(model, paths):
    # V1 phase templates, using only the 25 distinct t=0 images in the calibration family.
    points = list(dict.fromkeys(path[1] for path in paths))
    require(len(points) == 25, "expected one calibration family")
    bg = model.encode_frame(torch.zeros(1, 1, 64, 64))[:, 4:]
    maps = model.encode_frame(v1.images(points))[:, 4:] - bg
    bins = [[] for _ in range(16)]
    for z, (x, y) in zip(maps, points, strict=True):
        col, dx = divmod(x, 4)
        row, dy = divmod(128-y, 4)
        bins[dy*4+dx].append(z[:, row-2:row+3, col-2:col+3])
    require(all(bins), "missing readout phase")
    return bg.clone(), torch.stack([torch.stack(bucket).mean(0) for bucket in bins])


def diagnostics(z, probe, decoded, real_z):
    # Mirror the frozen decoder for attribution only. Its coordinates are authoritative.
    bg, bank = probe
    score = (2*F.conv2d(z[:, 4:]-bg, bank, padding=2)
             - bank.square().sum((1, 2, 3))[None, :, None, None]).flatten(1)
    peak, index = score.max(1)
    phase, cell = index // 1024, index % 1024
    xy = torch.stack((2*(cell % 32)+(phase % 4)/2, 64-2*(cell // 32)-(phase // 4)/2), 1)
    finite = torch.isfinite(score).all(1)
    masks = dict(learned_nonfinite=~torch.isfinite(z[:, 4:].flatten(1)).all(1),
                 score_nonfinite=~finite, nonpositive=peak <= 0,
                 tie=(score == peak[:, None]).sum(1) != 1,
                 outside=~((xy >= 1) & (xy <= 63)).all(1))
    valid = torch.ones_like(finite)
    result = {}
    for key, condition in masks.items():
        result["reject_"+key] = valid & condition
        valid = valid & ~condition
    torch.testing.assert_close(xy.masked_fill(~valid[:, None], float("nan")), decoded,
                               equal_nan=True, atol=0, rtol=0)
    result["latent_bad"] = ~torch.isfinite(z.flatten(1)).all(1)
    result["peak"] = peak.masked_fill(~finite, float("nan"))
    result["feature_rmse"] = (z[:, 4:]-real_z[:, 4:]).double().square().flatten(1).mean(1).sqrt()
    return result


def describe(stats, mask):
    summary = {}
    for key, tensor in stats.items():
        values = tensor[mask]
        if values.dtype == torch.bool:
            summary[key] = int(values.sum())
        else:
            summary[key+"_median"] = values.median().item() if torch.isfinite(values).all() else None
    return summary


def position(pred, target):
    valid = torch.isfinite(pred).all(1)
    out = dict(n=len(pred), valid=int(valid.sum()), coverage=valid.double().mean().item())
    if valid.all():
        error = (pred-target).norm(dim=1)
        out.update(mae_m=error.mean().item(), p95_m=error.quantile(.95).item(),
                   exact_rate=(error == 0).double().mean().item())
    return out


def by_speed(pred, target, speeds, h, stats=None):
    groups = {}
    for speed in SPEEDS:
        mask = speeds == speed
        row = position(pred[mask], target[mask])
        if "mae_m" in row:
            row["R"] = row["mae_m"]/(h*speed)
        if stats is not None:
            row.update(describe(stats, mask))
        groups[str(speed)] = row
    return groups


@torch.inference_mode()
def evaluate(model, probe, paths):
    """Free rollouts have no access to truth. Only the separate ES control resets."""
    require(not model.training and not any(p.requires_grad for p in model.parameters()), "freeze model")
    pairs = v1.same_early_pairs(paths)
    history = v1.images(p for path in paths for p in path[:2]).view(-1, 2, 1, 64, 64)
    center = torch.tensor([path[1] for path in paths], dtype=torch.float64)/2
    previous = torch.tensor([path[0] for path in paths], dtype=torch.float64)/2
    speeds = (center-previous).norm(dim=1)
    last = v1.pixel_position(history[:, 1]).double()
    velocity = last - v1.pixel_position(history[:, 0]).double()
    predictions, batches = [], []
    for offset in range(0, len(paths), 32):
        part = paths[offset:offset+32]
        x = history[offset:offset+32]
        opposite = x[:, 0].reshape(-1, 2, 1, 64, 64).flip(1).flatten(0, 1)
        inputs = dict(model=x, last_only=x[:, [1, 1]], swap=torch.stack((opposite, x[:, 1]), 1))
        pred = {}
        for name, obs in inputs.items():
            latent = model(obs, horizon=5, actions=None)
            pred[name] = v1.decode(latent.flatten(0, 1), probe).view(len(x), 5, 2)
            if name == "model":
                primary = latent.flatten(0, 1)
                torch.testing.assert_close(latent[:, :1], model(x, horizon=1, actions=None),
                                           rtol=0, atol=0, equal_nan=True)
        future = v1.images(p for path in part for p in path[2:])
        real_z = model.encode_frame(future)
        pred["real"] = v1.decode(real_z, probe).view(len(x), 5, 2)
        stats = diagnostics(primary, probe, pred["model"].flatten(0, 1), real_z)
        batches.append({k: v.view(len(x), 5) for k, v in stats.items()})
        reset = torch.stack((x[:, 1], future[::5]), 1)
        pred["ES"] = v1.decode(model(reset, horizon=1, actions=None)[:, 0], probe)
        predictions.append(pred)

    outputs = {k: torch.cat([p[k] for p in predictions]).double() for k in predictions[0]}
    stats = {k: torch.cat([b[k] for b in batches]) for k in batches[0]}
    report = []
    for h in range(1, 6):
        truth = torch.tensor([path[h+1] for path in paths], dtype=torch.float64)/2
        values = {k: p[:, h-1] for k, p in outputs.items() if k != "ES"}
        values.update(static=last, pixel_cv=last+h*velocity)
        row = {}
        for name, pred in values.items():
            metrics = v1.metrics(pred, truth, center, h, pairs)
            metrics.update(position(pred, truth))
            row[name] = metrics
        row["analytic_mae_m"] = (center+h*(center-previous)-truth).norm(dim=1).mean().item()
        diag = {k: v[:, h-1] for k, v in stats.items()}
        row["by_speed"] = by_speed(values["model"], truth, speeds, h, diag)
        if h == 2:
            row["ES_diagnostic_only"] = by_speed(outputs["ES"], truth, speeds, h)
        row["step"] = h
        row["complete"] = not diag["latent_bad"].any().item() and not any(row[k]["invalid"] for k in ARMS)
        row["controls_ok"] = (row["analytic_mae_m"] == 0 and row["real"].get("mae_m") == 0
                              and row["pixel_cv"].get("mae_m") == 0)
        row["passed"] = row["complete"] and row["controls_ok"] and v1.passes(row)
        report.append(row)
    return report, outputs


def pair_decision(a, b):
    """Apply V1 to each arm, then the paired V2 tests. The tests have distinct endpoints."""
    require([x["step"] for x in a] == [x["step"] for x in b] == [1, 2, 3, 4, 5], "missing horizon")
    ok = [x["complete"] and x["controls_ok"] and y["complete"] and y["controls_ok"]
          for x, y in zip(a, b, strict=True)]
    retention = a[0]["passed"] and b[0]["passed"]
    if retention:
        left, right = a[0]["model"], b[0]["model"]
        retention = (right["mae_m"] <= left["mae_m"]+RULES["first_mae_increase_m"]+1e-9
                     and all(right[k] >= RULES["first_pair_min"] and
                             right[k]+RULES["first_pair_drop"]+1e-9 >= left[k]
                             for k in ("pairs", "same_early_rate")))
    result = dict(complete_controls=all(ok), first_retained=retention, second_win=False,
                  fifth_win=False, first_failure={k: next((r["step"] for r in rows if not r["passed"]), None)
                                                  for k, rows in (("A", a), ("B", b))})
    if ok[1]:
        left, right = a[1]["model"]["per_speed"], b[1]["model"]["per_speed"]
        slow_gain = left["0.5"] - right["0.5"]
        fast_change = right["1.0"] - left["1.0"]
        result.update(slow_R_gain=slow_gain, fast_R_change=fast_change,
                      second_win=(max(right.values()) <= RULES["second_max"] and
                                  slow_gain+1e-9 >= RULES["slow_gain"] and
                                  fast_change <= RULES["fast_max_increase"]+1e-9))
    if ok[4]:
        left, right = a[4]["model"]["mae_m"], b[4]["model"]["mae_m"]
        result.update(fifth_win=right < left, fifth_A_m=left, fifth_B_m=right)
    return result


def verdict(pairs):
    require(len(pairs) == 5, "all five seed pairs are required")
    ready = all(p["complete_controls"] and p["first_retained"] for p in pairs)
    second = sum(p["second_win"] for p in pairs)
    fifth = sum(p["fifth_win"] for p in pairs)
    out = dict(all_prerequisites=ready, second_wins=second, fifth_wins=fifth,
               second_pass=ready and second >= RULES["paired_wins"], fifth_pass=False,
               stable={arm: all(p["first_failure"][arm] is None for p in pairs) for arm in ("A", "B")})
    if all("fifth_A_m" in p for p in pairs):
        a, b = [mean(p[f"fifth_{arm}_m"] for p in pairs) for arm in ("A", "B")]
        out.update(fifth_mean_A_m=a, fifth_mean_B_m=b, fifth_relative_gain=1-b/a if a else None,
                   fifth_pass=ready and fifth >= RULES["paired_wins"] and a > 0
                   and b <= (1-RULES["fifth_relative_gain"])*a+1e-9)
    out["paired_benefit"] = out["second_pass"] and out["fifth_pass"]
    return out
