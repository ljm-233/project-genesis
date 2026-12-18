# SPDX-FileCopyrightText: 2026 ljm-233
# SPDX-License-Identifier: AGPL-3.0-only
"""One-step interventions at independent cuts of the same frozen public rollout."""
import torch

from experiments import motion_v41_metrics as metrics
from experiments import motion_v41_readout as ro
from experiments import two_frame_motion as v1
from experiments.motion_v2_data import require
from experiments.motion_v2_score import position

CUTS = (3, 4, 5)
BRANCHES = ("PL", "EL", "PS", "ES", "Reset")
READERS = ("original", "continuous")


def rms(x):
    return x.double().square().flatten(1).mean(1).sqrt()


def intervene(model, past, prefix):
    """past = images -1..h-1, prefix = free predictions 1..h-1. No target argument."""
    n, length = past.shape[:2]
    require(length-1 in CUTS and prefix.shape[:2] == (n, length-2), "wrong history cut")
    real = model.encode_frame(past.flatten(0, 1)).unflatten(0, (n, length))
    zero = real.new_zeros(n, model.hidden_channels, model.FEATURE_SIDE, model.FEATURE_SIDE)

    def replay(frames):
        memory = zero
        for z in frames:
            memory = model._update(z, memory, None)
        return memory

    # Stop both histories at h-2. The selected current feature enters exactly once.
    live = replay([real[:, 0], real[:, 1], *prefix[:, :-1].unbind(1)])
    teacher = replay(real[:, :-1].unbind(1))
    reset = replay([real[:, -2]])
    p, e = prefix[:, -1], real[:, -1]

    def predict(z, before):
        return z + model.predict_delta(model._update(z, before, None))

    predictions = dict(PL=predict(p, live), EL=predict(e, live),
                       PS=predict(p, teacher), ES=predict(e, teacher), Reset=predict(e, reset))
    require(torch.equal(predictions["ES"], model(past, horizon=1)[:, 0]), "ES replay mismatch")
    require(torch.equal(predictions["Reset"], model(past[:, -2:], horizon=1)[:, 0]),
            "Reset replay mismatch")
    drift = dict(memory_rms=rms(live-teacher), teacher_memory_rms=rms(teacher),
                 raw_input_rms=rms(p[:, :4]-e[:, :4]), learned_input_rms=rms(p[:, 4:]-e[:, 4:]))
    return predictions, drift


def measure(z, target_z, probe, calibration):
    xy, scores = ro.original(z, probe)
    cont, _ = ro.continuous(z, calibration)
    features = ro.feature_stats(z, target_z, calibration[0])
    return dict(original=xy, continuous=cont,
                **{k: scores[k] for k in ("nonfinite", "nonpositive", "tie", "outside")},
                **{k: features[k] for k in ("relative_l2", "cosine_to_truth", "norm_ratio",
                                             "latent_nonfinite")})


def batch_values(model, probe, calibration, batch):
    n = len(batch)
    history = v1.images(p for path in batch for p in path[:2]).view(n, 2, 1, 64, 64)
    free = model(history, horizon=5, actions=None)
    frames = v1.images(p for path in batch for p in path[2:]).view(n, 5, 1, 64, 64)
    full = torch.cat((history, frames), 1)
    values = {}
    for h in CUTS:
        outputs, drift = intervene(model, full[:, :h+1], free[:, :h-1])
        require(torch.equal(outputs["PL"], free[:, h-1]), "PL replay mismatch")
        values[h] = (outputs, drift)

    # Decode PL with exactly the same batch layout as V4.1, including the last batch.
    real = model.encode_frame(frames.flatten(0, 1))
    truth = torch.tensor(batch, dtype=torch.double)[:, 2:].flatten(0, 1)/2
    require(torch.equal(v1.decode(real, probe).double(), truth), "original real-frame control")
    continuous, _ = ro.continuous(real, calibration)
    metrics.check_real(continuous, truth)
    require(torch.equal(ro.half_grid(continuous), truth), "rounded real-frame control")
    baseline = measure(free.flatten(0, 1), real, probe, calibration)
    real_xy = dict(original=truth, continuous=continuous)
    result = {}
    for h, (outputs, drift) in values.items():
        slot = slice(h-1, None, 5)
        prev = slice(h-2, None, 5)
        result[h, "drift"] = drift
        result[h, "real"] = {k: v[slot] for k, v in real_xy.items()}
        for branch, z in outputs.items():
            row = ({k: v[slot] for k, v in baseline.items()} if branch == "PL"
                   else measure(z, real[slot], probe, calibration))
            # A correction at h cannot be linked to a different intervention at h-1.
            origin = baseline if branch in ("PL", "PS") else real_xy
            for k in READERS:
                row[k+"_delta"] = row[k]-origin[k][prev]
            result[h, branch] = row
    return result


def contrast(before, after, target):
    """Paired transitions with the full denominator even when either reader abstains."""
    a, b = [(xy-target).norm(dim=1) for xy in (before, after)]
    both = a.isfinite() & b.isfinite()
    hit_a, hit_b = a <= .25, b <= .25
    return dict(n=len(a), both_valid=int(both.sum()),
                lost_answer=int((a.isfinite() & ~b.isfinite()).sum()),
                new_answer=int((~a.isfinite() & b.isfinite()).sum()),
                new_answer_within_025m=int((~a.isfinite() & hit_b).sum()),
                gained_hit=int((~hit_a & hit_b).sum()), lost_hit=int((hit_a & ~hit_b).sum()),
                mae_reduction_m=(a-b).mean().item() if both.all() else None)


def summarize(values, points, reference=None):
    velocity = points[:, 1]-points[:, 0]
    report = {}
    for speed in (.5, 1.):
        mask = velocity.norm(dim=1) == speed
        require(mask.any(), "missing speed")
        rows = []
        for h in CUTS:
            truth = points[mask, h+1]
            cells, effects = {}, {}
            for branch in BRANCHES:
                raw = values[h, branch]
                cell = {}
                for k in READERS:
                    xy = raw[k][mask]
                    delta = raw[k+"_delta"][mask]
                    error = ro.norm(delta-velocity[mask])
                    stats = position(xy, truth)
                    stats["step_motion"] = metrics.step_metrics(delta, error, velocity[mask]/speed)
                    if branch == "PL" and reference is not None:
                        old = reference["by_speed"][str(speed)]["horizons"][h-1]
                        require(old["step"] == h and old[k] == stats, "V4.1 PL aggregate mismatch")
                    stats["within_025m"] = int(((xy-truth).norm(dim=1) <= .25).sum())
                    cell[k] = stats
                cell["features"] = metrics.feature_summary(
                    {k: v for k, v in raw.items() if k not in READERS and not k.endswith("_delta")}, mask)
                cells[branch] = cell
            for k in READERS:
                xy = {b: values[h, b][k][mask] for b in BRANCHES}
                pairs = ("PL_EL", "PL_PS", "PL_ES", "EL_ES", "PS_ES", "ES_Reset")
                effects[k] = {pair: contrast(*(xy[b] for b in pair.split("_")), truth) for pair in pairs}
                errors = [cells[b][k].get("mae_m") for b in BRANCHES[:4]]
                effects[k]["interaction_m"] = (errors[0]-errors[1]-errors[2]+errors[3]
                                               if None not in errors else None)
            rows.append(dict(step=h, branches=cells, effects=effects,
                             inputs=metrics.feature_summary(values[h, "drift"], mask),
                             real={k: position(values[h, "real"][k][mask], truth) for k in READERS}))
        report[str(speed)] = rows
    return report


@torch.inference_mode()
def diagnose(model, probe, paths, reference=None):
    require(not model.training and not any(p.requires_grad for p in model.parameters()), "freeze model")
    calibration = ro.calibrate(model)
    q = ro.controls()
    held, _ = ro.continuous(model.encode_frame(ro.pictures(q)), calibration)
    off_grid = metrics.check_real(held, torch.tensor(q, dtype=torch.double)/4)
    batches = [batch_values(model, probe, calibration, paths[i:i+16]) for i in range(0, len(paths), 16)]
    combined = {key: {field: torch.cat([batch[key][field] for batch in batches])
                      for field in fields} for key, fields in batches[0].items()}
    points = torch.tensor(paths, dtype=torch.double)/2
    return dict(off_grid=off_grid, by_speed=summarize(combined, points, reference))
