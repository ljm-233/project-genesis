# SPDX-FileCopyrightText: 2026 ljm-233
# SPDX-License-Identifier: AGPL-3.0-only
"""Paired masked histories on the public V6.2 fixture, independent of the V6.1 draw."""
import torch

from experiments import motion_v61 as v61
from experiments.motion_v2_data import require

RULES = dict(tolerance_m=.25, mask_gray8=127, min_gain=10, min_per_speed=3, min_seeds=4)


def partner(x):
    return x.unflatten(0, (-1, 2)).flip(1).flatten(0, 1)


def fixture():
    # In the V6.1 parent, index 5 is the central position. Relabel it t=-1.
    paths = list(v61.data.family(*v61.data.FIXTURE))
    require(len(paths) == 200, "fixture size")
    points = torch.tensor(paths, dtype=torch.double)/2
    last, target = points[:, 5], points[:, 7]
    velocity = points[:, 6]-last
    speeds = velocity.norm(dim=1)
    require(torch.equal(target, last+2*velocity) and torch.equal(velocity, -partner(velocity))
            and len(last.unique(dim=0)) == 25 and torch.equal(last, partner(last))
            and all(int((speeds == s).sum()) == 100 for s in (.5, 1.)), "fixture geometry")
    require(((target-partner(target)).norm(dim=1) > 2*RULES["tolerance_m"]).all(), "ambiguous pair")
    # Observations t=-5..-1 only. Keep true t=0 separate until the visible reference.
    past = v61.v1.images(q for p in paths for q in p[1:6]).view(200, 5, 1, 64, 64)
    mask = torch.full_like(past[:, :1], RULES["mask_gray8"]/255.)
    masked = torch.cat((past, mask), 1)
    require(torch.equal(masked[:, -2:], partner(masked[:, -2:])), "different final suffix")
    require(not (past[:, -2] == partner(past[:, -2])).flatten(1).all(1).any(), "missing earlier cue")
    visible = v61.v1.images(p[6] for p in paths)
    return masked, visible, last, target


def intervene(model, x, mode):
    """Each call starts empty. Cut between t=-2 and the common t=-1,0 suffix."""
    require(mode in ("keep", "reset", "swap"), "unknown cut")
    n, k = x.shape[:2]
    z = model.encode_frame(x.flatten(0, 1)).unflatten(0, (n, k))
    h = z.new_zeros(n, model.hidden_channels, model.FEATURE_SIDE, model.FEATURE_SIDE)
    for obs in z[:, :-2].unbind(1):
        h = model._update(obs, h, None)
    if mode == "reset":
        h = torch.zeros_like(h)
    if mode == "swap":
        h = partner(h)
    for obs in z[:, -2:].unbind(1):
        h = model._update(obs, h, None)
    return z[:, -1]+model.predict_delta(h)


def masked_predictions(model, x):
    require(x.size(1) in (2, 4, 6) and torch.equal(x[:, -2:], partner(x[:, -2:])),
            "invalid paired history")
    preds = {mode: intervene(model, x, mode) for mode in ("keep", "reset", "swap")}
    donor = torch.cat((partner(x[:, :-2]), x[:, -2:]), 1)
    for key, history in (("keep", x), ("reset", x[:, -2:]), ("swap", donor)):
        ref = model(history, horizon=1, actions=None)[:, 0]
        torch.testing.assert_close(preds[key], ref, atol=0, rtol=0)
    torch.testing.assert_close(preds["swap"], partner(preds["keep"]), atol=0, rtol=0)
    require(torch.equal(preds["reset"], partner(preds["reset"])), "reset leaked history")
    if x.size(1) == 2:
        require(torch.equal(preds["keep"], preds["reset"]), "F2 has no prefix")
    return preds


def measure(xy, last, target):
    valid = xy.isfinite().all(1)
    hit = valid & ((xy-target).norm(dim=1) <= RULES["tolerance_m"])
    unit = (target-last)/(target-last).norm(dim=1, keepdim=True)
    diff = xy-last
    direction = valid & ((diff*unit).sum(1) > (diff*unit.flip(1)).sum(1).abs())
    both = valid.view(-1, 2).all(1)
    correct = hit.view(-1, 2).all(1)
    values = dict(valid=int(valid.sum()), rejected=int((~valid).sum()), hits=int(hit.sum()),
                  direction=int(direction.sum()), both_direction=int(direction.view(-1, 2).all(1).sum()),
                  both_valid=int(both.sum()), both_hit=int(correct.sum()))
    return values, both, correct


def summarize(outputs, last, target):
    result = dict(windows=len(last), pairs=len(last)//2)
    ans, hits = {}, {}
    for key, xy in outputs.items():
        result[key], ans[key], hits[key] = measure(xy, last, target)
    require(not hits["reset"].any(), "impossible reset double hit")
    result["swap_donor"] = measure(outputs["swap"], last, partner(target))[0]
    require(result["swap_donor"] == result["keep"], "donor replay mismatch")
    shared = ans["keep"] & ans["reset"]
    gain = hits["keep"] & ~hits["reset"]
    keep, reset = outputs["keep"], outputs["reset"]
    a, b = keep.isfinite().all(1), reset.isfinite().all(1)
    moved = a & b & (keep != reset).any(1)
    result.update(net_gain=int(hits["keep"].sum()-hits["reset"].sum()),
                  shared_both_valid=int(shared.sum()), gained_on_shared=int((gain & shared).sum()),
                  gained_on_recovery=int((gain & ~shared).sum()),
                  changed_xy=int(moved.sum()), changed_validity=int((a ^ b).sum()),
                  changed_outputs=int((moved | (a ^ b)).sum()))
    return result


@torch.inference_mode()
def diagnose(model, probe, fixture_data, arm):
    require(not model.training and not any(p.requires_grad for p in model.parameters()), "freeze model")
    masked, visible, last, target = fixture_data
    energy = v61.score.template_energy(probe)
    batches = []
    k = v61.data.LENGTH[arm]
    for offset in range(0, len(masked), 32):
        x = masked[offset:offset+32, -k:]
        preds = masked_predictions(model, x)
        clear = torch.cat((x[:, :-1], visible[offset:offset+32, None]), 1)
        preds["visible"] = model(clear, horizon=1, actions=None)[:, 0]
        require(all(z.isfinite().all() for z in preds.values()), "nonfinite prediction")
        batches.append({key: v61.score.decode(z, probe, energy)[0].double() for key, z in preds.items()})
    xy = {key: torch.cat([b[key] for b in batches]) for key in batches[0]}
    speed = (target-last).norm(dim=1)/2
    groups = {}
    for s in (.5, 1.):
        take = speed == s
        groups[str(s)] = summarize({name: v[take] for name, v in xy.items()}, last[take], target[take])
    return dict(overall=summarize(xy, last, target), by_speed=groups)


def screen(runs):
    require([(r["seed"], r["arm"]) for r in runs] == v61.train.runs(), "expected all 15 runs")
    rows = []
    for r in runs:
        if r["arm"] != "F6":
            continue
        full = r["overall"]
        enough = full["net_gain"] >= RULES["min_gain"]
        speeds = all(r["by_speed"][s]["net_gain"] >= RULES["min_per_speed"] for s in ("0.5", "1.0"))
        held = full["keep"]["both_valid"] >= full["reset"]["both_valid"]
        rows.append(dict(seed=r["seed"], enough=enough, both_speeds=speeds, coverage_held=held,
                         recovery_only=enough and not full["gained_on_shared"],
                         supports=enough and speeds and held))
    count = sum(p["supports"] for p in rows)
    return dict(primary="F6", seeds=rows, support_count=count, follow_up=count >= RULES["min_seeds"])
