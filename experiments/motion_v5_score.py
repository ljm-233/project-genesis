# SPDX-FileCopyrightText: 2026 ljm-233
# SPDX-License-Identifier: AGPL-3.0-only
"""Keep V4 absolute gates separate from paired E/D and public state diagnostics."""
from statistics import mean

import torch

from experiments import motion_v4_score as v4
from experiments import motion_v5_train as train
from experiments import two_frame_motion as v1
from experiments.motion_v2_data import require

RULES = dict(first_mae_increase_m=.01, first_pair_min=.98, first_pair_drop=.01,
             third_mae_increase_m=.025, fifth_min_gain_m=.05,
             fifth_relative_gain=.20, paired_wins=4)


def evaluate(model, probe, paths):
    rows, outputs, diagnostics = v4.evaluate(model, probe, paths)
    points = torch.tensor(paths, dtype=torch.double)/2
    v = points[:, 1]-points[:, 0]
    speeds = v.norm(dim=1)
    start = points[:, 1]
    prev = start
    early = v1.same_early_pairs(paths)
    for h, row in enumerate(rows, 1):
        xy = outputs["model"][:, h-1]
        unit = v/speeds[:, None]
        diff = xy-start
        correct = (diff*unit).sum(1) > (diff*unit.flip(1)).sum(1).abs()
        for speed in (.5, 1.):
            mask = speeds == speed
            stats = row["by_speed"][str(speed)]
            motion = row["motion"][str(speed)]
            if motion["transition_valid"] == motion["n"]:
                delta = (xy-prev)[mask]
                motion["vector_error_m"] = (delta-v[mask]).norm(dim=1).mean().item()
                motion["step_abs_side_m"] = (delta*unit[mask].flip(1)).sum(1).abs().mean().item()
            if stats["valid"] == stats["n"]:
                pairs = early[mask[early[:, 0]]]
                stats["same_last_rate"] = correct[mask].view(-1, 2).all(1).double().mean().item()
                stats["same_early_n"] = len(pairs)
                stats["same_early_rate"] = (correct[pairs].all(1).double().mean().item()
                                            if len(pairs) else None)
        prev = xy
    return rows, outputs, diagnostics


def pair(seed, d, e):
    require([r["step"] for r in d] == [r["step"] for r in e] == list(range(1, 6)), "missing step")
    ok = [all(r["complete"] and r["controls_ok"] for r in both)
          for both in zip(d, e, strict=True)]
    a, b = d[0]["model"], e[0]["model"]
    first = (ok[0] and d[0]["passed"] and e[0]["passed"]
             and b["mae_m"] <= a["mae_m"]+RULES["first_mae_increase_m"]+1e-9
             and all(b[k] >= RULES["first_pair_min"] and
                     b[k]+RULES["first_pair_drop"]+1e-9 >= a[k] for k in ("pairs", "same_early_rate")))
    third = (ok[2] and (not d[2]["passed"] or e[2]["passed"]) and e[2]["model"]["mae_m"] <=
             d[2]["model"]["mae_m"]+RULES["third_mae_increase_m"]+1e-9)
    slow = all(y["by_speed"]["0.5"]["valid"] >= x["by_speed"]["0.5"]["valid"]
               for x, y in zip(d, e, strict=True))
    out = dict(seed=seed, complete_controls=all(ok), first_retained=first, third_retained=third,
               slow_coverage_retained=slow, fifth_win=False, fifth_comparable=ok[4],
               first_failure={k: next((r["step"] for r in rows if not r["passed"]), None)
                              for k, rows in (("D", d), ("E", e))})
    if ok[4]:
        left, right = d[4]["model"]["mae_m"], e[4]["model"]["mae_m"]
        out.update(fifth_D_m=left, fifth_E_m=right, fifth_gain_m=left-right,
                   fifth_win=left-right+1e-9 >= RULES["fifth_min_gain_m"])
    return out


def comparison(by_seed):
    require(set(by_seed) == set(range(1, 6)) and all(set(v) == {"D", "E"} for v in by_seed.values()),
            "expected five paired seeds")
    pairs = [pair(s, arms["D"], arms["E"]) for s, arms in sorted(by_seed.items())]
    ready = all(p["complete_controls"] and p["first_retained"] and p["third_retained"]
                and p["slow_coverage_retained"] for p in pairs)
    wins = sum(p["fifth_win"] for p in pairs)
    stable = {arm: all(p["first_failure"][arm] is None for p in pairs) for arm in "DE"}
    verdict = dict(all_prerequisites=ready, fifth_wins=wins, paired_benefit=False, stable=stable)
    if all(p["fifth_comparable"] for p in pairs):
        d, e = (mean(p[f"fifth_{arm}_m"] for p in pairs) for arm in "DE")
        verdict.update(fifth_mean_D_m=d, fifth_mean_E_m=e, fifth_relative_gain=1-e/d if d else None,
                       paired_benefit=ready and wins >= RULES["paired_wins"] and d > 0 and
                       e <= (1-RULES["fifth_relative_gain"])*d+1e-9)
    return dict(pairs=pairs, verdict=verdict)


@torch.inference_mode()
def public_states(model):
    """Only public fixture windows. Never send the real replay into autonomous inference."""
    paths = list(train.family(*train.geometry.FIXTURE))
    point = torch.tensor([p[:2] for p in paths], dtype=torch.double)/2
    speed = (point[:, 1]-point[:, 0]).norm(dim=1)
    batches = []
    for offset in range(0, len(paths), 16):
        batch = paths[offset:offset+16]
        past = v1.images(z for p in batch for z in p[:2]).view(-1, 2, 1, 64, 64)
        pred, states = train.capture(model, lambda: model(past, horizon=5))
        states.append(model._update(pred[:, -1], states[-1], None))
        real = v1.images(z for p in batch for z in p).view(-1, 7, 1, 64, 64)
        ref = train.replay(model, real)
        torch.testing.assert_close(states[0], ref[0])
        def rms(x):
            return x.double().square().flatten(1).mean(1).sqrt()
        batches.append(torch.stack([torch.stack((rms(a), rms(b), rms(a-b)), 1)
                                    for a, b in zip(states[1:], ref[1:], strict=True)], 1))
    values = torch.cat(batches)
    require(values.isfinite().all(), "nonfinite public memory")
    return {str(s): dict(n=int((speed == s).sum()), **dict(zip(
        ("free_rms", "teacher_rms", "difference_rms"), values[speed == s].mean(0).T.tolist(),
        strict=True))) for s in (.5, 1.)}
