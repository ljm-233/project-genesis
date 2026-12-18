# SPDX-FileCopyrightText: 2026 ljm-233
# SPDX-License-Identifier: AGPL-3.0-only
"""V2 gates plus exploratory, signed motion diagnostics derived after inference."""
import torch

from experiments import motion_v2_score as v2
from experiments.motion_v2_data import require


def motion(pred, previous, truth, velocity):
    speeds = velocity.norm(dim=1)
    require(((speeds == .5) | (speeds == 1)).all(), "unexpected speed")
    result = {}
    for speed in v2.SPEEDS:
        mask = speeds == speed
        u = velocity[mask]/speed
        p, before = pred[mask], previous[mask]
        good = p.isfinite().all(1)
        linked = good & before.isfinite().all(1)
        row = dict(n=len(p), endpoint_valid=int(good.sum()), transition_valid=int(linked.sum()))
        require(len(p) > 0, "missing speed")
        normal = torch.stack((-u[:, 1], u[:, 0]), 1)
        if good.all():
            error = p-truth[mask]
            row.update(bias_m=(error*u).sum(1).mean().item(),
                       abs_side_m=(error*normal).sum(1).abs().mean().item())
        if linked.all():
            delta = p-before
            forward = (delta*u).sum(1)
            pure = (delta*normal).sum(1) == 0
            slow = pure & (forward == .5)
            fast = pure & (forward == 1)
            confused = slow if speed == 1 else fast
            row.update(forward_m=forward.mean().item(), step_ratio=forward.mean().item()/speed,
                       straight_half=int(slow.sum()), straight_one=int(fast.sum()),
                       other=int((~(slow | fast)).sum()), lateral=int((~pure).sum()),
                       stationary=int((pure & (forward == 0)).sum()), backwards=int((forward < 0).sum()),
                       confusion_rate=confused.double().mean().item())
        result[str(speed)] = row
    return result


def evaluate(model, probe, paths):
    rows, outputs = v2.evaluate(model, probe, paths)
    # Only use ground truth here, after the unchanged V2 scorer returns every prediction.
    points = torch.tensor(paths, dtype=torch.float64)/2
    velocity = points[:, 1]-points[:, 0]
    prev = points[:, 1]
    for j, row in enumerate(rows):
        p = outputs["model"][:, j]
        row["motion"] = motion(p, prev, points[:, j+2], velocity)
        if j == 1:
            row["ES_motion"] = motion(outputs["ES"], points[:, 2], points[:, 3], velocity)
        prev = p
    return rows, outputs


def comparison(by_seed, arm):
    """V2's B slots denote the candidate. Relabel only after applying its unchanged gates."""
    require(arm in ("B", "C") and set(by_seed) == set(range(1, 6)), "expected five paired seeds")
    pairs = [dict(seed=s, **v2.pair_decision(by_seed[s]["A"], by_seed[s][arm]))
             for s in range(1, 6)]
    result = v2.verdict(pairs)
    if arm == "C":
        for pair in pairs:
            failure = pair["first_failure"]
            failure["C"] = failure.pop("B")
            if "fifth_B_m" in pair:
                pair["fifth_C_m"] = pair.pop("fifth_B_m")
        result["stable"]["C"] = result["stable"].pop("B")
        if "fifth_mean_B_m" in result:
            result["fifth_mean_C_m"] = result.pop("fifth_mean_B_m")
    return dict(candidate=arm, pairs=pairs, verdict=result)


def speed_deltas(by_seed):
    """Exploratory C minus B, never used to change the preregistered decision."""
    report = []
    for seed, runs in sorted(by_seed.items()):
        row = dict(seed=seed)
        for name, h, key in (("first", 0, "motion"), ("ES", 1, "ES_motion")):
            row[name] = {}
            for speed in ("0.5", "1.0"):
                b, c = [runs[k][h][key][speed].get("confusion_rate") for k in "BC"]
                row[name][speed] = None if b is None or c is None else c-b
        report.append(row)
    return report
