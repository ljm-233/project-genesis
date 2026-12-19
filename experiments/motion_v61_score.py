# SPDX-FileCopyrightText: 2026 ljm-233
# SPDX-License-Identifier: AGPL-3.0-only
"""History-aware inputs and frozen V6 gates. Only F6 versus F2 is primary."""
import torch
from torch.nn import functional as F

from experiments import motion_v2_score as v2
from experiments import motion_v3_score as v3
from experiments import motion_v4_score as v4
from experiments import motion_v6_score as v6
from experiments import motion_v61_data as data
from experiments import two_frame_motion as v1
from experiments.motion_v2_data import SEEDS, require

RULES = v6.RULES


def template_energy(probe):
    """Squared norm after clipping each translated template to the finite map."""
    bg, bank = probe
    energy = F.conv2d(torch.ones_like(bg), bank.square(), padding=2)
    # Avoid even reduction-order drift for all full-support candidates.
    energy[:, :, 2:-2, 2:-2] = bank.square().sum((1, 2, 3))[None, :, None, None]
    return energy


def decode(z, probe, energy):
    """V6 rejection order, with a single score computation for decoding and diagnostics."""
    bg, bank = probe
    score = (2*F.conv2d(z[:, 4:]-bg, bank, padding=2)-energy).flatten(1)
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
    result["latent_bad"] = ~torch.isfinite(z.flatten(1)).all(1)
    result["peak"] = peak.masked_fill(~finite, float("nan"))
    return xy.masked_fill(~valid[:, None], float("nan")), result


def controls(x):
    """Keep t=0. Opposite histories are adjacent, even across 32-window batches."""
    n, k = x.shape[:2]
    require(n % 2 == 0 and torch.equal(x[::2, -1], x[1::2, -1]), "unpaired final frames")
    other = x[:, :-1].unflatten(0, (n//2, 2)).flip(1).flatten(0, 1)
    return dict(model=x, last_only=x[:, -1:].expand(-1, k, -1, -1, -1),
                swap=torch.cat((other, x[:, -1:]), 1))


@torch.inference_mode()
def evaluate(model, probe, parents, arm):
    require(not model.training and not any(p.requires_grad for p in model.parameters()), "freeze model")
    k = data.LENGTH[arm]
    energy = template_energy(probe)
    paths = data.common(parents)
    pairs = v1.same_early_pairs(paths)
    require(len(pairs) > 0, "no same-early pairs")
    history = v1.images(z for p in parents for z in p[6-k:6]).view(-1, k, 1, 64, 64)
    points = torch.tensor(paths, dtype=torch.double)/2
    previous, center = points[:, 0], points[:, 1]
    speed_vector = center-previous
    speeds = speed_vector.norm(dim=1)
    last = v1.pixel_position(history[:, -1]).double()
    velocity = last-v1.pixel_position(history[:, -2]).double()
    predictions, batches = [], []
    for offset in range(0, len(paths), 32):
        x = history[offset:offset+32]
        pred = {}
        for name, obs in controls(x).items():
            latent = model(obs, horizon=5, actions=None)
            xy, reasons = decode(latent.flatten(0, 1), probe, energy)
            pred[name] = xy.view(len(x), 5, 2)
            if name == "model":
                primary, stats = latent.flatten(0, 1), reasons
                torch.testing.assert_close(latent[:, :1], model(x, horizon=1, actions=None),
                                           rtol=0, atol=0, equal_nan=True)
        # Only after autonomous inference may we render the true future.
        future = v1.images(p for path in paths[offset:offset+32] for p in path[2:])
        real_z = model.encode_frame(future)
        pred["real"] = decode(real_z, probe, energy)[0].view(len(x), 5, 2)
        stats["feature_rmse"] = (primary[:, 4:]-real_z[:, 4:]).double().square().flatten(1).mean(1).sqrt()
        batches.append({key: v.view(len(x), 5) for key, v in stats.items()})
        reset = torch.cat((x[:, 1:], future[::5, None]), 1)
        pred["ES"] = decode(model(reset, horizon=1, actions=None)[:, 0], probe, energy)[0]
        predictions.append(pred)

    outputs = {key: torch.cat([p[key] for p in predictions]).double() for key in predictions[0]}
    stats = {key: torch.cat([b[key] for b in batches]) for key in batches[0]}
    rows = []
    prev = center
    for h in range(1, 6):
        truth = points[:, h+1]
        values = {key: p[:, h-1] for key, p in outputs.items() if key != "ES"}
        values.update(static=last, pixel_cv=last+h*velocity)
        row = dict(step=h)
        for name, pred in values.items():
            metrics = v1.metrics(pred, truth, center, h, pairs)
            metrics.update(v2.position(pred, truth))
            row[name] = metrics
        row["analytic_mae_m"] = (center+h*speed_vector-truth).norm(dim=1).mean().item()
        diag = {key: v[:, h-1] for key, v in stats.items()}
        xy = values["model"]
        row["by_speed"] = v2.by_speed(xy, truth, speeds, h, diag)
        if h == 2:
            row["ES_diagnostic_only"] = v2.by_speed(outputs["ES"], truth, speeds, h)
            row["ES_motion"] = v3.motion(outputs["ES"], points[:, 2], truth, speed_vector)
        row["complete"] = not diag["latent_bad"].any().item() and not any(row[a]["invalid"] for a in v2.ARMS)
        row["controls_ok"] = (row["analytic_mae_m"] == 0 and row["real"].get("mae_m") == 0
                              and row["pixel_cv"].get("mae_m") == 0)
        row["passed"] = row["complete"] and row["controls_ok"] and v1.passes(row)
        v4.split_evidence(row)
        row["motion"] = v3.motion(xy, prev, truth, speed_vector)
        add_speed_metrics(row, xy, prev, truth, center, speed_vector, speeds, pairs)
        rows.append(row)
        prev = xy
    return rows, outputs, v4.trajectories(outputs["model"], center, speed_vector)


def add_speed_metrics(row, xy, prev, truth, center, v, speeds, early):
    unit = v/speeds[:, None]
    diff = xy-center
    correct = (diff*unit).sum(1) > (diff*unit.flip(1)).sum(1).abs()
    hit = (xy-truth).norm(dim=1) <= RULES["diagnostic_hit_m"]
    for speed in v2.SPEEDS:
        mask = speeds == speed
        stats = row["by_speed"][str(speed)]
        stats["hits"] = int(hit[mask].sum())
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


def comparison(by_seed):
    require(set(by_seed) == set(SEEDS) and all(set(r) == set(data.LENGTH) for r in by_seed.values()),
            "expected five triples")
    require(all([r["step"] for r in rows] == [1, 2, 3, 4, 5]
                for arms in by_seed.values() for rows in arms.values()), "missing horizon")
    result = v6.comparison({s: {"D": arms["F2"], "F": arms["F6"]} for s, arms in by_seed.items()})
    verdict = result["verdict"]
    for pair in result["pairs"]:
        rows = by_seed[pair["seed"]]["F4"]
        pair["first_failure"] = dict(F2=pair["first_failure"]["D"], F6=pair["first_failure"]["F"],
                                     F4=next((r["step"] for r in rows if not r["passed"]), None))
        if pair["fifth_comparable"]:
            pair["fifth_F2_m"] = pair.pop("fifth_D_m")
            pair["fifth_F6_m"] = pair.pop("fifth_F_m")
    if "fifth_mean_D_m" in verdict:
        verdict["fifth_mean_F2_m"] = verdict.pop("fifth_mean_D_m")
        verdict["fifth_mean_F6_m"] = verdict.pop("fifth_mean_F_m")
    verdict["stable"] = {a: all(p["first_failure"][a] is None for p in result["pairs"])
                         for a in data.LENGTH}
    return result


def paired_counts(parents, predictions, arm):
    require(arm in ("F4", "F6"), "compare against F2 only")
    counts = v6.paired_counts(data.common(parents), predictions["F2"], predictions[arm])
    for row in counts.values():
        for key in ("valid", "hits"):
            row[key+"_F2"] = row.pop(key+"_D")
            row[key+"_"+arm] = row.pop(key+"_F")
        row["net_hit"] = [a-b for a, b in zip(row["gained_hit"], row["lost_hit"], strict=True)]
    return counts
