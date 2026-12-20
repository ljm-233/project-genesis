# SPDX-FileCopyrightText: 2026 ljm-233
# SPDX-License-Identifier: AGPL-3.0-only
"""Frozen public 2x2 screen. Prediction functions receive six observations only."""
import torch

from experiments import motion_v714 as fixture
from experiments.motion_v710 import require, v7

ARMS = {"A": (False, False), "B": (True, False),
        "C": (False, True), "D": (True, True)}
RULES = dict(history=6, horizon=8, batch=24, radius_m=.25, pairs=300, seeds=[1, 2, 3, 4, 5],
             noise_seed=715, last_positive=.06, noisy_h6_gain=30, clean_h8_gain=15,
             max_pair_loss=6, max_speed_loss=9, max_valid_loss=3, min_seeds=4)


def correct_last(x):
    """Per-image lower median. No labels, clean twin or estimated motion."""
    y = x.clone()
    last = x[:, -1]
    # median(dim) also emits indices, which can fail under deterministic CUDA.
    pixels = last.flatten(1)
    lower = (pixels.size(1) - 1) // 2
    offset = pixels.sort(dim=1, stable=True).values[:, lower, None, None, None]
    y[:, -1] = (last-offset).clamp(0, 1)
    return y


def feedback(z):
    return torch.cat((z[:, :4].clamp(0, 1), z[:, 4:]), 1)


def rollout(model, x, bounded):
    require(x.ndim == 5 and x.shape[1:] == (6, 1, 64, 64), "expected six frames")
    h = x.new_zeros(len(x), model.hidden_channels, 32, 32)
    for frame in x[:, :-1].unbind(1):
        h = model._update(model._encode(frame), h, None)
    z = model._encode(x[:, -1])
    forecasts, memories = [], []
    for step in range(8):
        h = model._update(z, h, None)
        z = z + model.predict_delta(h)
        # Save the prediction BEFORE intervening in the next transition.
        forecasts.append(z)
        memories.append(h)
        if bounded and step < 7:
            z = feedback(z)
    return torch.stack(forecasts, 1), torch.stack(memories, 1)


def inputs(case):
    clean = case["clean"]
    noisy = clean.clone()
    noisy[:, -1] = case["noisy_last"]
    require(torch.equal(clean, correct_last(clean)), "clean median control changed")
    require(torch.equal(noisy[::2, -1], noisy[1::2, -1]), "unpaired noise")
    require(torch.equal(case["slow"][::2], ~case["slow"][1::2]), "expected speed pairs")
    return {"clean": clean, "noisy": noisy}


def rate_block(xy, truth, select):
    x, y = xy[select], truth[select]
    valid = x.isfinite().all(-1)
    error = (x-y).norm(dim=-1)
    hits = valid & (error <= RULES["radius_m"])
    return dict(n=len(x), valid=int(valid.sum()), hits=int(hits.sum()),
                mae_m=float(error.mean()) if valid.all() else None,
                p95_m=float(error.quantile(.95)) if valid.all() else None), hits


def summarize(case, xy, drift):
    result, pairs = {}, []
    slow = case["slow"]
    for j, target in enumerate(case["targets"]):
        pred = xy[:, j]
        require((pred.isfinite().all(-1) | pred.isnan().all(-1)).all(), "malformed rejection")
        row, hits = rate_block(pred, target, slice(None))
        both = hits[::2] & hits[1::2]
        pairs.append(both)
        row.update(double=int(both.sum()), pairs=len(both),
                   slow=rate_block(pred, target, slow)[0], fast=rate_block(pred, target, ~slow)[0])
        row.update(dict(zip(("raw_outside_fraction", "raw_excess_rms", "raw_gap",
                             "learned_gap", "hidden_gap"), drift[:, j].mean(0).tolist(), strict=True)))
        result[str(j+1)] = row
    return result, torch.stack(pairs, 1)


def gap(x):
    return x.double().square().flatten(2).mean(2).sqrt()


def contrasts(scores, pairs):
    out = {}
    for name, a, b in (("input", "B", "A"), ("feedback", "C", "A"),
                       ("combined", "D", "A"), ("feedback_after_input", "D", "B")):
        out[name] = [dict(gained=int((x & ~y).sum()), lost=int((y & ~x).sum()),
                          net=int(x.sum()-y.sum()))
                     for x, y in zip(pairs[a].T, pairs[b].T, strict=True)]
    out["interaction_pairs"] = [
        scores["D"][j]["double"]-scores["B"][j]["double"]
        -scores["C"][j]["double"]+scores["A"][j]["double"] for j in scores["A"]]
    return out


@torch.inference_mode()
def evaluate(model, probe, case):
    require(not model.training and not any(p.requires_grad for p in model.parameters()), "freeze model")
    device = next(model.parameters()).device
    energy = v7.prior.score.template_energy(probe)
    histories = inputs(case)
    # Keep only compact summaries across batches. Clean trajectories are diagnostic references.
    collected = {(scene, arm): [] for scene in histories for arm in ARMS}
    for start in range(0, len(case["clean"]), RULES["batch"]):
        sl = slice(start, start+RULES["batch"])
        ref = {}
        for scene, history in histories.items():
            x = history[sl].to(device)
            corrected = correct_last(x)
            for arm, (correction, bounded) in ARMS.items():
                if scene == "clean" and correction:
                    # Identity checked on the fixture. Reuse identical inputs, never count extra trials.
                    require(torch.equal(x, corrected), "device clean control changed")
                    collected[scene, arm].append(collected[scene, "C" if bounded else "A"][-1])
                    continue
                z, h = rollout(model, corrected if correction else x, bounded)
                if scene == "clean":
                    ref[bounded] = z, h
                clean_z, clean_h = ref[bounded]
                raw = z[:, :, :4]
                residual = raw - raw.clamp(0, 1)
                drift = torch.stack(((residual != 0).double().flatten(2).mean(2), gap(residual),
                                     gap(raw-clean_z[:, :, :4]), gap(z[:, :, 4:]-clean_z[:, :, 4:]),
                                     gap(h-clean_h)), -1)
                xy, flags = v7.prior.score.decode(z.flatten(0, 1), probe, energy)
                bad = (flags["latent_bad"] | flags["reject_score_nonfinite"]).any() | ~h.isfinite().all()
                collected[scene, arm].append((xy.reshape(len(x), 8, 2), drift, bad))
    results = {}
    for scene in histories:
        scores, pairs = {}, {}
        for arm in ARMS:
            coords, drift, bad = zip(*collected[scene, arm], strict=True)
            require(not torch.stack(bad).any(), "nonfinite latent, memory or template score")
            scores[arm], pairs[arm] = summarize(case, torch.cat(coords).double().cpu(),
                                                torch.cat(drift).cpu())
        results[scene] = dict(scores=scores, contrasts=contrasts(scores, pairs))
    return results


def assess(results):
    clean, noisy = (results[s]["scores"] for s in ("clean", "noisy"))
    checks = {}
    for arm in ("B", "C", "D"):
        tests = {}
        for tag, scene in (("clean", clean), ("noisy", noisy)):
            for step in ("1", "4", "6", "8"):
                x, a = scene[arm][step], scene["A"][step]
                require(x["pairs"] == a["pairs"] == 300 and x["n"] == a["n"] == 600,
                        "screen requires all pairs")
                tests[tag+"_"+step+"_pairs"] = x["double"] >= a["double"]-RULES["max_pair_loss"]
                for speed in ("slow", "fast"):
                    p, q = x[speed], a[speed]
                    require(p["n"] == q["n"] == 300, "missing speed group")
                    key = tag+"_"+step+"_"+speed
                    tests[key+"_coverage"] = p["valid"] >= q["valid"]-RULES["max_valid_loss"]
                    tests[key+"_hits"] = p["hits"] >= q["hits"]-RULES["max_speed_loss"]
        if arm in ("B", "D"):
            tests["noise_gain"] = noisy[arm]["6"]["double"]-noisy["A"]["6"]["double"] >= RULES["noisy_h6_gain"]
        if arm in ("C", "D"):
            tests["clean_gain"] = clean[arm]["8"]["double"]-clean["A"]["8"]["double"] >= RULES["clean_h8_gain"]
        if arm == "D":
            tests["keep_input_gain"] = noisy["D"]["6"]["double"] >= noisy["B"]["6"]["double"]-RULES["max_pair_loss"]
        checks[arm] = dict(support=all(tests.values()), failed=[k for k, v in tests.items() if not v])
    return checks


def screen(rows):
    require([r["seed"] for r in rows] == RULES["seeds"], "missing or repeated seed")
    counts = {a: sum(r["checks"][a]["support"] for r in rows) for a in ("B", "C", "D")}
    return {a: dict(seeds=n, follow_up=n >= RULES["min_seeds"]) for a, n in counts.items()}
