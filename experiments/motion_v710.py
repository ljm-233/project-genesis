# SPDX-FileCopyrightText: 2026 ljm-233
# SPDX-License-Identifier: AGPL-3.0-only
"""Two competing visual states, resolved by a later observation. No fitting."""
from typing import NamedTuple

import torch
from torch.nn import functional as F

from experiments import motion_v7 as v7
from experiments.motion_v2_data import require

RULES = dict(primary="delayed_vs_observe_and_skip_at_t3", radius_m=.25, gain_pp=5,
             normal_loss_pp=5, coverage_pct=95, min_seeds=4, tie="skip", similarity="centered_cosine")
EVENTS = ("normal", "speed", "left", "right")
CENTERS = ((37, 10), (10, 27))
SMOKE = (54, 37)
NOISE = .06


def public(centers):
    paths = [p for center in centers for p in v7.data.family(*center)]
    pts = torch.tensor([p[:5] for p in paths])
    v = pts[:, 4]-pts[:, 3]
    c = pts[:, 4]
    turn = torch.stack((-v[:, 1], v[:, 0]), 1)
    speed = v.abs().sum(1, keepdim=True)
    changes = dict(normal=v, speed=(v//speed)*(3-speed), left=turn, right=-turn)
    return pts, changes


def raster(pts):
    return v7.v1.images(tuple(q) for q in pts.reshape(-1, 2).tolist()).view(*pts.shape[:-1], 1, 64, 64)


def audit():
    reserved = {v7.base.frame_hash(q) for center in (*v7.data.ANCHORS, v7.data.FIXTURE)
                for p in v7.data.family(*center) for q in p}
    for center in (SMOKE, *CENTERS):
        pts, changes = public([center])
        require(len(set(tuple(map(tuple, p)) for p in pts.tolist())) == len(pts) == 200, "duplicate prefix")
        c = pts[:, 4]
        all_pts = [pts.flatten(0, 1)]
        for event, d in changes.items():
            if event != "normal":
                # Separation at t=2 in metres equals the norm of the half-metre velocity difference.
                require(((d-changes["normal"]).double().norm(dim=1) > 2*RULES["radius_m"]).all(),
                        "overlapping targets")
            all_pts.extend(c+t*d for t in (1, 2, 3))
        q = torch.cat(all_pts).unique(dim=0)
        require(((q > 2) & (q < 126)).all(), "contact")
        pixels = {v7.base.frame_hash(tuple(p)) for p in q.tolist()}
        require(len(pixels) == len(q) and reserved.isdisjoint(pixels), "alias or family overlap")
        reserved.update(pixels)
    return dict(centers_m=[list(c) for c in CENTERS], smoke_m=list(SMOKE),
                v7_clean_raster_overlap=0, smoke_overlap=0, prefixes=400, strict_pairs_per_seed=2400)


class Branch(NamedTuple):
    forecast: torch.Tensor
    memory: torch.Tensor


def advance(model, z, h):
    updated = model._update(z, h, None)
    return Branch(z+model.predict_delta(updated), updated)


def fork(model, prefix, first):
    """Time +1. Only pixels through this time are in scope."""
    n = len(prefix)
    z = model.encode_frame(prefix.flatten(0, 1)).unflatten(0, (n, 5))
    zero = z.new_zeros(n, model.hidden_channels, model.FEATURE_SIDE, model.FEATURE_SIDE)
    h = zero
    for obs in z.unbind(1):
        h = model._update(obs, h, None)
    p1 = z[:, -1]+model.predict_delta(h)
    z1 = model.encode_frame(first)
    return dict(skip=advance(model, p1, h), observe=advance(model, z1, h),
                restart=advance(model, z1, model._update(z[:, -1], zero, None)))


def similarity(z, evidence):
    # Exclude the invertible pixel channels. Remove the spatial mean of each learned map.
    def features(x):
        learned = x[:, 4:]
        return (learned-learned.mean((-1, -2), keepdim=True)).flatten(1)
    return F.cosine_similarity(features(z), features(evidence), dim=1, eps=1e-8)


def resolve(model, states, second):
    """Compare t+2 forecasts to the incoming t+2 frame, then advance the selected memory."""
    z = model.encode_frame(second)
    margin = similarity(states["restart"].forecast, z)-similarity(states["skip"].forecast, z)
    require(margin.isfinite().all(), "bad evidence")
    choose = margin > 0
    pred = {k: advance(model, z, b.memory).forecast for k, b in states.items()}
    for name, alternative in (("delayed", "restart"), ("reuse_full", "observe")):
        h = torch.where(choose[:, None, None, None], states[alternative].memory, states["skip"].memory)
        pred[name] = advance(model, z, h).forecast
        torch.testing.assert_close(pred[name], torch.where(choose[:, None, None, None],
                                   pred[alternative], pred["skip"]), atol=0, rtol=0)
    return pred, margin


def decode(probe, energy, z):
    require(z.isfinite().all(), "nonfinite forecast")
    xy, flags = v7.prior.score.decode(z, probe, energy)
    require(not flags["reject_score_nonfinite"].any(), "nonfinite scores")
    return xy.double()


def hit(xy, target):
    return (xy-target).norm(dim=-1) <= RULES["radius_m"]


def report(xy, target):
    valid = xy.isfinite().all(-1)
    return dict(valid=int(valid.sum()), hits=int(hit(xy, target).sum()),
                mae_m=float((xy-target).norm(dim=-1).mean()) if valid.all() else None)


def paired(a, b):
    return dict(gained=int((a & ~b).sum()), lost=int((~a & b).sum()), net=int(a.sum()-b.sum()))


def summarize(first, worlds, selected):
    # Only here do we supply labels. A world is (t2 truth, t3 truth, predictions, margin).
    rows, double = {}, {}
    for label, (y2, y3, pred, margin) in worlds.items():
        t2, t3 = y2[selected], y3[selected]
        scores = {k: report(x[selected], t2) for k, x in first.items()}
        candidates = hit(first["restart"][selected], t2) | hit(first["skip"][selected], t2)
        choose = margin[selected] > 0
        correct = choose if label == "real" else ~choose
        forecasts = {k: val[selected] for k, val in pred.items()}
        if label != "normal":
            forecasts["source_reference"] = forecasts["restart" if label == "real" else "skip"]
        ok = {k: hit(val, t3) for k, val in forecasts.items()}
        counts = {k: report(val, t3) for k, val in forecasts.items()}
        rows[label] = dict(t2=scores, t2_either=int(candidates.sum()), t3=counts,
                           restart_choices=int(choose.sum()), ties=int((margin[selected] == 0).sum()),
                           mean_margin=float(margin[selected].mean()),
                           correct_choice=int(correct.sum()) if label != "normal" else None,
                           correct_choice_miss=int((correct & ~ok["delayed"]).sum()) if label != "normal" else None,
                           wrong_choice_hit=int((~correct & ok["delayed"]).sum()) if label != "normal" else None)
        double = {k: double[k] & h if k in double else h for k, h in ok.items()}
    n = int(selected.sum())
    if "fake" in rows:
        for xy in first.values():
            require(not (hit(xy[selected], worlds["real"][0][selected]) &
                         hit(xy[selected], worlds["fake"][0][selected])).any(), "blind ceiling")
    return dict(n=n, worlds=rows, hits_or_double={k: int(v.sum()) for k, v in double.items()},
                delayed_minus={k: paired(double["delayed"], double[k]) for k in double if k != "delayed"})


def camera(x, jitter):
    return ((x+jitter).clamp(0, 1)*255).round()/255


@torch.inference_mode()
def evaluate(model, probe, centers=CENTERS):
    require(not model.training and not any(p.requires_grad for p in model.parameters()), "unfrozen")
    pts, changes = public(centers)
    c, old = pts[:, 4], changes["normal"]
    prefix = raster(pts)
    energy = v7.prior.score.template_energy(probe)
    results = {}
    for noisy in (False, True):
        generator = torch.Generator().manual_seed(710031)
        shape = (len(pts), 1, 64, 64)
        j1, j2 = [torch.rand(shape, generator=generator)*(NOISE if noisy else 0.) for _ in range(2)]
        for event, d in changes.items():
            x1 = camera(raster(c+d), j1)
            alternatives = {"normal": old} if event == "normal" else {"real": d, "fake": old}
            obs = {name: camera(raster(c+2*v), j2) for name, v in alternatives.items()}
            if event != "normal":
                require((obs["real"] != obs["fake"]).flatten(1).any(1).all(), "no resolving evidence")
            first, later, margins = {}, {w: {} for w in obs}, {w: [] for w in obs}
            for i in range(0, len(pts), 32):
                sl = slice(i, i+32)
                # One shared computation guarantees identical information before the reveal.
                states = fork(model, prefix[sl], x1[sl])
                for k, state in states.items():
                    first.setdefault(k, []).append(decode(probe, energy, state.forecast))
                for w, x2 in obs.items():
                    pred, margin = resolve(model, states, x2[sl])
                    margins[w].append(margin)
                    for k, z in pred.items():
                        later[w].setdefault(k, []).append(decode(probe, energy, z))
                    truth = (c+3*alternatives[w])[sl]
                    real = decode(probe, energy, model.encode_frame(raster(truth)))
                    require(torch.equal(real, truth.double()/2), "real readout failed")
            first = {k: torch.cat(v) for k, v in first.items()}
            worlds = {}
            for w, v in alternatives.items():
                pred = {k: torch.cat(q) for k, q in later[w].items()}
                # Independent blind geometric control. t=0 and +2 are reliable in both worlds.
                p0 = v7.v1.pixel_position(prefix[:, -1])
                p2 = v7.v1.pixel_position((obs[w] > .5).float())
                pred["pixel"] = (p2+(p2-p0)/2).double()
                require(hit(pred["pixel"], (c+3*v).double()/2).all(), "pixel control failed")
                worlds[w] = ((c+2*v).double()/2, (c+3*v).double()/2, pred, torch.cat(margins[w]))
            slow = old.abs().sum(1) == 1
            groups = {"all": torch.ones_like(slow), "slow_start": slow, "fast_start": ~slow}
            key = ("noisy_" if noisy else "clean_")+event
            results[key] = {k: summarize(first, worlds, sel) for k, sel in groups.items()}
    return results


def assess(cases):
    strict = [v["all"] for k, v in cases.items() if not k.endswith("_normal")]
    normal = [v["all"] for k, v in cases.items() if k.endswith("_normal")]
    require(set(cases) == {a+"_"+b for a in ("clean", "noisy") for b in EVENTS}, "case inventory")
    total = sum(c["n"] for c in strict)
    hits = {mode: sum(c["hits_or_double"][mode] for c in strict)
            for mode in strict[0]["hits_or_double"]}
    checks = {mode: 100*(hits["delayed"]-hits[mode]) >= RULES["gain_pp"]*total
              for mode in ("observe", "skip", "restart")}
    checks["normal"] = all(100*c["delayed_minus"]["observe"]["net"] >= -RULES["normal_loss_pp"]*c["n"]
                           for c in normal)
    checks["coverage"] = all(100*w["t3"]["delayed"]["valid"] >= RULES["coverage_pct"]*c["n"]
                             for c in strict+normal for w in c["worlds"].values())
    return dict(strict_pairs=total, double_hits=hits, checks=checks, supports=all(checks.values()))


def screen(rows):
    require([r["seed"] for r in rows] == list(v7.base.SEEDS), "need all five seeds")
    good = [r["seed"] for r in rows if r["assessment"]["supports"]]
    return dict(supporting_seeds=good, follow_up=len(good) >= RULES["min_seeds"])
