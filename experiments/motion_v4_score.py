# SPDX-FileCopyrightText: 2026 ljm-233
# SPDX-License-Identifier: AGPL-3.0-only
"""Strict historical gates plus separate V3.1-compatible transition diagnostics."""
from collections import Counter

import torch

from experiments import motion_v2_score as v2
from experiments import motion_v3_score as v3
from experiments.motion_v2_data import require

CATEGORIES = ("MISS", "SIDE", "F05", "F10", "STOP", "BACK", "OTHER")


def categories(delta, unit):
    """Classify adjacent steps, including both sides of a missing endpoint."""
    forward = (delta*unit[:, None]).sum(-1)
    normal = torch.stack((-unit[:, 1], unit[:, 0]), dim=1)
    side = (delta*normal[:, None]).sum(-1)
    codes = torch.full_like(forward, 6, dtype=torch.long)
    codes[forward < 0] = 5
    codes[forward == 0] = 4
    codes[forward == 1] = 3
    codes[forward == .5] = 2
    codes[side != 0] = 1
    codes[~delta.isfinite().all(-1)] = 0
    return codes


def transitions(src, dst):
    matrix = Counter(CATEGORIES[a]+">"+CATEGORIES[b] for a, b in zip(src.tolist(), dst.tolist(), strict=True))
    switched = matrix["F05>F10"]+matrix["F10>F05"]
    valid = int(((src != 0) & (dst != 0)).sum())
    return dict(counts=dict(matrix), switches=switched, linked=valid,
                switch_rate=switched/len(src) if valid == len(src) else None)


def rounding_sensitivity(displacement, complete):
    """Exact start, hypothetical constant 2D velocity. Inclusive nearest-grid ties.

    Each observed coordinate x_h requires (x_h-e)/h <= v <= (x_h+e)/h.
    Test both axes jointly. This does not assume that the template decoder actually rounds.
    """
    time = torch.arange(1, 6, dtype=displacement.dtype).view(1, 5, 1)
    result = dict(complete=int(complete.sum()), unknown=int((~complete).sum()))
    for tol in (0., .25, .5):
        low = ((displacement-tol)/time).amax(1)
        high = ((displacement+tol)/time).amin(1)
        compatible = (low <= high).all(1)
        result[str(tol)] = dict(compatible=int((complete & compatible).sum()),
                                incompatible=int((complete & ~compatible).sum()))
    return result


def trajectories(pred, start, velocity):
    require(pred.shape == (len(start), 5, 2) and start.shape == velocity.shape,
            "wrong trajectory shape")
    speeds = velocity.norm(dim=1)
    require(((velocity != 0).sum(1) == 1).all() and ((speeds == .5) | (speeds == 1)).all(),
            "expected cardinal motion at V4 speeds")
    delta = torch.diff(torch.cat((start[:, None], pred), 1), dim=1)
    codes = categories(delta, velocity/speeds[:, None])
    result = {}
    for speed, correct in ((.5, 2), (1., 3)):
        mask = speeds == speed
        seq = codes[mask]
        n = len(seq)
        require(n > 0, "missing speed")
        complete = (seq != 0).all(1)
        alive = torch.ones(n, dtype=torch.bool)
        failed, missing = [], []
        for s in seq.T:
            failed.append(int((alive & (s != correct) & (s != 0)).sum()))
            missing.append(int((alive & (s == 0)).sum()))
            alive &= s == correct
        held = int(alive.sum())
        require(held + sum(failed) + sum(missing) == n, "wrong first-error denominator")
        result[str(speed)] = dict(
            n=n, complete=int(complete.sum()), correct_all_5=held, confirmed_rate=held/n,
            first_error_H1_to_H5=failed, first_missing_before_any_error_H1_to_H5=missing,
            missing_step=(seq == 0).sum(0).tolist(),
            transitions=[transitions(seq[:, j], seq[:, j+1]) for j in range(4)],
            rounding=rounding_sensitivity(pred[mask]-start[mask, None], complete))
    return result


def split_evidence(row):
    """Separate model quality from ablation validity. Never change row['passed']."""
    m = row["model"]
    valid = not m["invalid"] and not any(r["latent_bad"] for r in row["by_speed"].values())
    ablations = all(not row[k]["invalid"] for k in ("last_only", "swap"))
    row["model_ok_without_ablations"] = bool(
        valid and row["controls_ok"] and min(m["pairs"], m["same_early_rate"]) >= .9
        and max(m["per_speed"].values()) <= .25
        and m["normalized"] + .25 <= row["static"]["normalized"])
    row["ablation_coverage_ok"] = ablations
    row["history_margin_ok"] = (all(m["normalized"] + .25 <= row[k]["normalized"]
                                    for k in ("last_only", "swap")) if valid and ablations else None)


def evaluate(model, probe, paths):
    rows, outputs = v3.evaluate(model, probe, paths)
    for row in rows:
        split_evidence(row)
    points = torch.tensor([p[:2] for p in paths], dtype=torch.float64)/2
    diagnostics = trajectories(outputs["model"], points[:, 1], points[:, 1]-points[:, 0])
    return rows, outputs, diagnostics


def comparison(by_seed, arm):
    """In the V2 gates slot B always means the candidate being compared to A."""
    require(arm in ("C", "D") and set(by_seed) == set(range(1, 6)), "expected five paired seeds")
    pairs = [dict(seed=s, **v2.pair_decision(by_seed[s]["A"], by_seed[s][arm]))
             for s in range(1, 6)]
    result = v2.verdict(pairs)
    for pair in pairs:
        failure = pair["first_failure"]
        failure[arm] = failure.pop("B")
        if "fifth_B_m" in pair:
            pair[f"fifth_{arm}_m"] = pair.pop("fifth_B_m")
    result["stable"][arm] = result["stable"].pop("B")
    if "fifth_mean_B_m" in result:
        result[f"fifth_mean_{arm}_m"] = result.pop("fifth_mean_B_m")
    return dict(candidate=arm, pairs=pairs, verdict=result)


def paired_diagnostics(by_seed, series):
    """D minus C. A drop in switching alone includes stopping and cannot certify success."""
    def difference(c, d):
        return None if c is None or d is None else d-c

    out = []
    for seed, rows in sorted(by_seed.items()):
        error = [difference(a["model"].get("mae_m"), b["model"].get("mae_m"))
                 for a, b in zip(rows["C"], rows["D"], strict=True)]
        item = dict(seed=seed, mae_delta_m=error)
        for speed in ("0.5", "1.0"):
            c, d = [series[seed][arm][speed] for arm in "CD"]
            rates = [difference(x["switch_rate"], y["switch_rate"])
                     for x, y in zip(c["transitions"], d["transitions"], strict=True)]
            item[speed] = dict(switch_rate_delta=rates,
                               confirmed_all_five_delta=d["confirmed_rate"]-c["confirmed_rate"],
                               complete_delta=d["complete"]-c["complete"],
                               h3_confusion_delta=difference(*[rows[k][2]["motion"][speed].get(
                                   "confusion_rate") for k in "CD"]))
        out.append(item)
    return out
