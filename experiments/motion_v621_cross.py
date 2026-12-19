# SPDX-FileCopyrightText: 2026 ljm-233
# SPDX-License-Identifier: AGPL-3.0-only
"""Cross the residual base and the updated memory at the single missing observation."""
import torch

from experiments import motion_v62_state as prior
from experiments.motion_v2_data import require
from experiments.motion_v62_state import v61

# A/B differ only in residual base, A/C only in the input to the memory update.
CONTRASTS = ("BA", "CA", "DB", "DC", "DA")
RULES = dict(tolerance_m=prior.RULES["tolerance_m"], primary="F6", min_gain=10,
             min_per_speed=3, min_seeds=4, mask_gray8=prior.RULES["mask_gray8"])


def cross(model, x):
    """Input ends in the common synthetic mask. No labels or true t=0 argument."""
    n, k = x.shape[:2]
    require(k in (2, 4, 6) and n > 0 and n % 2 == 0, "invalid paired batch")
    require((x[:, -1] == RULES["mask_gray8"]/255.).all()
            and torch.equal(x[:, -2:], prior.partner(x[:, -2:])), "unexpected suffix")
    z = model.encode_frame(x.flatten(0, 1)).unflatten(0, (n, k))
    h = z.new_zeros(n, model.hidden_channels, model.FEATURE_SIDE, model.FEATURE_SIDE)
    for obs in z[:, :-1].unbind(1):
        h = model._update(obs, h, None)
    # h includes the last visible frame at -1. Both updates branch from it.
    m = z[:, -1]
    p = z[:, -2] + model.predict_delta(h)
    dm = model.predict_delta(model._update(m, h, None))
    dp = model.predict_delta(model._update(p, h, None))
    outputs = dict(A=m+dm, B=p+dm, C=m+dp, D=p+dp, P0=p)
    require(all(t.isfinite().all() for t in outputs.values()), "nonfinite latent")
    torch.testing.assert_close(outputs["A"], model(x, horizon=1)[:, 0], atol=0, rtol=0)
    if k > 2:
        free = model(x[:, :-1], horizon=2)
        torch.testing.assert_close(p, free[:, 0], atol=0, rtol=0)
        torch.testing.assert_close(outputs["D"], free[:, 1], atol=0, rtol=0)
    else:
        # forward() requires two frames. A one-frame prefix contains no direction cue.
        require(all(torch.equal(t, prior.partner(t)) for t in outputs.values()), "F2 leak")
    return outputs


def contrast(a, b):
    """Paired double-hit change a minus b. Never drop an invalid endpoint."""
    valid_a, hit_a = a
    valid_b, hit_b = b
    common = valid_a & valid_b
    gain, loss = hit_a & ~hit_b, hit_b & ~hit_a
    return dict(net=int(gain.sum()-loss.sum()), gained=int(gain.sum()), lost=int(loss.sum()),
                shared_both_valid=int(common.sum()), gained_shared=int((gain & common).sum()),
                lost_shared=int((loss & common).sum()), gained_recovered=int((gain & ~valid_b).sum()),
                lost_rejected=int((loss & ~valid_a).sum()),
                coverage_delta=int(valid_a.sum()-valid_b.sum()))


def summarize(xy, last, target):
    midpoint = (last+target)/2
    result = dict(windows=len(last), pairs=len(last)//2, location={})
    masks = {}
    for key, pred in xy.items():
        truth = midpoint if key == "P0" else target
        row, valid, hit = prior.measure(pred, last, truth)
        masks[key] = valid, hit
        # Report the original metrics verbatim for the A replay check.
        result[key] = row
        err = (pred-truth).norm(dim=1)
        ok = pred.isfinite().all(1)
        # A large off-centre bias can mimic correct direction from a single coordinate.
        result["location"][key] = dict(
            mae_m=float(err.mean()) if valid.all() else None,
            p95_m=float(err.quantile(.95)) if valid.all() else None,
            at_last=int((pred == last).all(1).sum()),
            at_midpoint=int((pred == midpoint).all(1).sum()),
            same_as_p0=int((pred == xy["P0"]).all(1).sum()),
            near_edge=int((ok & ((pred <= 3) | (pred >= 61)).any(1)).sum()))
    result["changes"] = {a+b: contrast(masks[a], masks[b]) for a, b in CONTRASTS}
    result["interaction_pairs"] = result["changes"]["DC"]["net"]-result["changes"]["BA"]["net"]
    return result


@torch.inference_mode()
def diagnose(model, probe, fixture, arm):
    require(not model.training and not any(p.requires_grad for p in model.parameters()), "freeze model")
    masked, last, target = fixture
    k = v61.data.LENGTH[arm]
    energy = v61.score.template_energy(probe)
    batches = []
    for x in masked[:, -k:].split(32):
        predictions = cross(model, x)
        batch = {}
        for key, z in predictions.items():
            pos, checks = v61.score.decode(z, probe, energy)
            require(not checks["reject_score_nonfinite"].any(), "nonfinite readout")
            batch[key] = pos.double()
        batches.append(batch)
    xy = {key: torch.cat([b[key] for b in batches]) for key in batches[0]}
    speed = (target-last).norm(dim=1)/2
    groups = {}
    for s in (.5, 1.):
        take = speed == s
        groups[str(s)] = summarize({key: p[take] for key, p in xy.items()}, last[take], target[take])
    return dict(visible_prefix=k-1, native_free_check=k > 2,
                overall=summarize(xy, last, target), by_speed=groups)


def screen(runs):
    require([(r["seed"], r["arm"]) for r in runs] == v61.train.runs(), "missing runs")
    rows = [r for r in runs if r["arm"] == RULES["primary"]]
    counts = {}
    for label in CONTRASTS:
        seeds = []
        for r in rows:
            d = r["overall"]["changes"][label]
            speeds = [r["by_speed"][s]["changes"][label] for s in ("0.5", "1.0")]
            if (d["net"] >= RULES["min_gain"] and d["coverage_delta"] >= 0
                    and all(g["net"] >= RULES["min_per_speed"] for g in speeds)):
                seeds.append(r["seed"])
        counts[label] = dict(seeds=seeds, supported=len(seeds) >= RULES["min_seeds"])
    return counts
