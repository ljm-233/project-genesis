# SPDX-FileCopyrightText: 2026 ljm-233
# SPDX-License-Identifier: AGPL-3.0-only
"""V7.0 same-time controls, full-denominator paired comparisons and a single primary gate."""
import torch

from experiments import motion_v61_score as readout
from experiments import motion_v62_state as pairs
from experiments import motion_v7_data as data
from experiments import motion_v7_train as train
from experiments.motion_v2_data import require
from experiments import two_frame_motion as v1

# Integer percentages, applied to pairs. One pair counts only when both answers hit.
RULES = dict(primary="mixed_vs_clear_masked_k1", tolerance_m=.25, min_gain=10, min_speed_gain=6,
             min_hit=30, min_coverage=95, max_control_loss=5, min_seeds=4)


def masked_predictions(model, prefix, k):
    """No future images, trajectories or labels accepted. Reset before the shared suffix."""
    require(k in data.GAPS and prefix.shape[1] == data.VISIBLE and len(prefix) % 2 == 0, "bad cut")
    require(torch.equal(prefix[:, -1], pairs.partner(prefix[:, -1])), "pair order")
    if not k:
        return dict(masked=model(prefix, horizon=1)[:, 0], recent=model(prefix[:, -2:], horizon=1)[:, 0])
    blank = prefix.new_full((len(prefix), k, 1, 64, 64), data.GRAY/255.)
    x = torch.cat((prefix, blank), 1)
    reset = model(x[:, data.VISIBLE-1:], horizon=1)[:, 0]
    recent = reset if k == 1 else model(x[:, -2:], horizon=1)[:, 0]
    for z in (reset, recent):
        require(torch.equal(z, pairs.partner(z)), "shared suffix leaked earlier evidence")
    return dict(masked=model(x, horizon=1)[:, 0], reset=reset, recent=recent)


def metrics(xy, last, target):
    row, valid, _ = pairs.measure(xy, last, target)
    dist = (xy-target).norm(dim=1)
    row.update(n=len(xy), pairs=len(xy)//2, coverage=row["valid"]/len(xy),
               both_hit_rate=row["both_hit"]/(len(xy)//2),
               mae_m=float(dist.mean()) if valid.all() else None,
               p95_m=float(dist.quantile(.95)) if valid.all() else None,
               near_edge=int((xy.isfinite().all(1) & ((xy <= 3) | (xy >= 61)).any(1)).sum()))
    return row


def summarize(outputs, last, target, speed, k):
    row = dict(k=k, seconds_since_visible=k+1, longer_than_training=k > 1)
    for name, select in groups(speed).items():
        row[name] = {mode: metrics(xy[select], last[select], target[select]) for mode, xy in outputs.items()}
    full = row["overall"]
    if k:
        require(full["reset"]["both_hit"] == full["recent"]["both_hit"] == 0, "impossible suffix hit")
    for mode in ("real", "pixel", "analytic"):
        require(full[mode]["hits"] == len(target), "failed baseline: "+mode)
    require(full["static"]["hits"] == 0, "unexpected stationary hit")
    return row


def groups(speed):
    return dict(overall=torch.ones_like(speed, dtype=torch.bool), slow=speed == .5, fast=speed == 1.)


def geometry(paths):
    pts = torch.tensor(paths, dtype=torch.float64)/2
    last, velocity = pts[:, 4], pts[:, 4]-pts[:, 3]
    speed = velocity.norm(dim=1)
    require(torch.equal(last, pairs.partner(last)) and torch.equal(velocity, -pairs.partner(velocity))
            and (speed == .5).sum() == (speed == 1.).sum() == len(pts)//2, "bad pairs or speeds")
    return pts, last, velocity, speed


@torch.inference_mode()
def evaluate(model, probe, paths):
    require(not model.training and not any(p.requires_grad for p in model.parameters()), "unfrozen model")
    energy = readout.template_energy(probe)
    pts, last, v, speed = geometry(paths)
    batches = {k: [] for k in data.GAPS}
    for i in range(0, len(paths), 32):
        part = paths[i:i+32]
        prefix = v1.images(q for p in part for q in p[:5]).view(len(part), 5, 1, 64, 64)
        free = model(prefix, horizon=max(data.GAPS)+1)
        pixels = v1.pixel_position(prefix[:, -1]).double()
        dv = pixels-v1.pixel_position(prefix[:, -2]).double()
        for k in data.GAPS:
            # Compute both non-oracle paths before constructing any later visible observations.
            z = masked_predictions(model, prefix, k)
            z["free"] = free[:, k]
            if not k:
                require(torch.equal(z["free"], z["masked"]), "k=0 mismatch")
                z["visible"] = z["free"]
            else:
                context = v1.images(q for p in part for q in p[:5+k]).view(len(part), 5+k, 1, 64, 64)
                z["visible"] = model(context, horizon=1)[:, 0]
            z["real"] = model.encode_frame(v1.images(p[5+k] for p in part))
            coords = {}
            for name, latent in z.items():
                require(latent.isfinite().all(), "nonfinite latent")
                xy, checks = readout.decode(latent, probe, energy)
                require(not checks["reject_score_nonfinite"].any(), "nonfinite score")
                coords[name] = xy.double()
            coords["pixel"] = pixels+(k+1)*dv
            batches[k].append(coords)
    results, predictions = [], {}
    for k, parts in batches.items():
        outputs = {mode: torch.cat([part[mode] for part in parts]) for mode in parts[0]}
        outputs.update(analytic=last+(k+1)*v, static=last)
        results.append(summarize(outputs, last, pts[:, 5+k], speed, k))
        predictions[str(k)] = outputs
    return results, predictions


def difference(new, old, target):
    def pair(x):
        valid = x.isfinite().all(1)
        hit = valid & ((x-target).norm(dim=1) <= RULES["tolerance_m"])
        return valid.view(-1, 2).all(1), hit.view(-1, 2).all(1)
    va, a = pair(new)
    vb, b = pair(old)
    return dict(pairs=len(a), gained=int((a & ~b).sum()), lost=int((b & ~a).sum()),
                net=int(a.sum()-b.sum()), recovered_hits=int((a & ~vb).sum()),
                lost_to_rejection=int((b & ~va).sum()), shared_valid=int((va & vb).sum()))


def compare_seed(seed, arms, paths):
    pts, _, _, speed = geometry(paths)
    changes = {}
    for k in data.GAPS:
        mixed, clear = arms["mixed"][str(k)], arms["clear"][str(k)]
        targets = pts[:, 5+k]
        contrasts = {"training": (mixed["masked"], clear["masked"]),
                     "bypass": (mixed["masked"], mixed["free"])}
        if k:
            contrasts["history"] = mixed["masked"], mixed["reset"]
        changes[str(k)] = {name: {g: difference(a[sel], b[sel], targets[sel])
                                   for g, sel in groups(speed).items()}
                           for name, (a, b) in contrasts.items()}
    gains = changes["1"]["training"]
    main = arms["mixed"]["1"]["masked"]
    row = metrics(main, pts[:, 4], pts[:, 6])
    checks = dict(gain=100*gains["overall"]["net"] >= RULES["min_gain"]*row["pairs"],
                  both_speeds=all(100*gains[g]["net"] >= RULES["min_speed_gain"]*gains[g]["pairs"]
                                  for g in ("slow", "fast")),
                  hit=100*row["both_hit"] >= RULES["min_hit"]*row["pairs"],
                  coverage=100*row["both_valid"] >= RULES["min_coverage"]*row["pairs"])
    # Protect ordinary one-step, bypass and visible performance on the same pairs.
    for gap, mode in ((0, "visible"), (1, "visible"), (1, "free")):
        a, b = (arms[arm][str(gap)][mode] for arm in ("mixed", "clear"))
        d = difference(a, b, pts[:, 5+gap])
        checks[f"protect_{mode}_{gap}"] = (100*d["net"] >= -RULES["max_control_loss"]*d["pairs"]
                                          and bool(a.isfinite().all()) and bool(b.isfinite().all()))
    return dict(seed=seed, checks=checks, supports=all(checks.values()), changes=changes)


def verdict(rows):
    require([r["seed"] for r in rows] == list(train.SEEDS), "need all five paired seeds")
    supported = [r["seed"] for r in rows if r["supports"]]
    return dict(supporting_seeds=supported, primary_pass=len(supported) >= RULES["min_seeds"])
