# SPDX-FileCopyrightText: 2026 ljm-233
# SPDX-License-Identifier: AGPL-3.0-only
"""Exploratory reports only. No V4 scoring, model selection, or temporal postprocessing."""
import torch

from experiments import motion_v41_readout as ro
from experiments import two_frame_motion as v1
from experiments.motion_v2_data import require
from experiments.motion_v2_score import position

STEP_TOL = .125


def describe(x):
    if not len(x) or not x.isfinite().all():
        return None
    values = x.double()
    return dict(mean=values.mean().item(), median=values.quantile(.5).item())


def feature_summary(stats, mask):
    return {k: int(v[mask].sum()) if v.dtype == torch.bool else describe(v[mask])
            for k, v in stats.items()}


def conditional_distance(xy, target, mask):
    """Prespecified rejection stratum. Never merge with the original decoder score."""
    if not mask.any():
        return dict(n=0)
    out = position(xy[mask], target[mask])
    out["confirmed_within_025m"] = int(((xy[mask]-target[mask]).norm(dim=1) <= .25).sum())
    return out


def steps(xy, start, velocity):
    delta = torch.diff(torch.cat((start[:, None], xy), dim=1), dim=1)
    error = ro.norm((delta-velocity[:, None]).flatten(0, 1)).view(len(xy), 5)
    return delta, error


def step_metrics(delta, error, u):
    good = delta.isfinite().all(1)
    row = dict(n=len(error), valid=int(good.sum()),
               within_tol=int((error <= STEP_TOL).sum()))
    if good.all():
        forward = (delta*u).sum(1)
        side = (delta*torch.stack((-u[:, 1], u[:, 0]), 1)).sum(1)
        row.update(forward_m=forward.mean().item(), abs_side_m=side.abs().mean().item(),
                   vector_error_m=error.mean().item())
    return row


def step_changes(delta, u, discrete):
    before, after = delta[:, :-1], delta[:, 1:]
    change = (after-before).norm(dim=-1)
    edges = []
    for j in range(4):
        q = change[:, j]
        valid = q.isfinite()
        row = dict(n=len(q), linked=int(valid.sum()))
        if valid.all():
            row["mean_change_m"] = q.mean().item()
        if discrete:
            x, y = before[:, j], after[:, j]
            switched = (((x == .5*u).all(1) & (y == u).all(1)) |
                        ((x == u).all(1) & (y == .5*u).all(1)))
            row["switches"] = int(switched.sum())
            row["switch_rate"] = row["switches"]/len(q) if valid.all() else None
        edges.append(row)
    return edges


def summarize(values, points):
    start = points[:, 1]
    velocity = start-points[:, 0]
    speeds = velocity.norm(dim=1)
    readers = ("original", "continuous", "rounded", "doubled", "real_continuous")
    movement = {name: steps(values[name], start, velocity) for name in readers}
    report = {}
    for speed in (.5, 1.):
        mask = speeds == speed
        n = int(mask.sum())
        require(n > 0, "missing speed")
        u = velocity[mask]/speed
        holds, changes = {}, {}
        for name, (delta, errors) in movement.items():
            changes[name] = step_changes(delta[mask], u, name in ("original", "rounded", "doubled"))
            e = errors[mask]
            holds[name] = dict(complete=int(e.isfinite().all(1).sum()),
                               confirmed=int((e <= STEP_TOL).all(1).sum()), n=n)
        rows = []
        for h in range(5):
            truth = points[mask, h+2]
            row = dict(step=h+1)
            for name, (delta, errors) in movement.items():
                stats = position(values[name][mask, h], truth)
                stats["step_motion"] = step_metrics(delta[mask, h], errors[mask, h], u)
                row[name] = stats
            stats = {k: v[mask, h] for k, v in values.items() if k not in readers}
            row["features"] = feature_summary(stats, torch.ones(n, dtype=torch.bool))
            rejected = ~values["original"][mask, h].isfinite().all(1)
            require(sum(row["features"][k] for k in ("nonfinite", "nonpositive", "tie", "outside"))
                    == int(rejected.sum()), "rejection count mismatch")
            row["on_original_rejects"] = {
                k: conditional_distance(values[k][mask, h], truth, rejected)
                for k in ("continuous", "rounded", "doubled")}
            for label, selected in (("accepted", ~rejected), ("rejected", rejected)):
                row[label+"_features"] = feature_summary(
                    {k: stats[k] for k in ("norm_ratio", "cosine_to_truth", "gain_on_truth",
                                            "peak_cos", "margin")}, selected) if selected.any() else None
            # Does a fast ball's discrete half-step persist under an independent readout?
            if speed == 1.:
                half = (movement["original"][0][mask, h] == .5*u).all(1)
                row["original_half_n"] = int(half.sum())
                if half.any():
                    for name in ("continuous", "rounded"):
                        delta, errors = movement[name]
                        row[name+"_on_original_half"] = step_metrics(
                            delta[mask, h][half], errors[mask, h][half], u[half])
            rows.append(row)
        report[str(speed)] = dict(horizons=rows, five_steps=holds, edges=changes)
    return report


def check_real(xy, truth):
    err = (xy-truth).norm(dim=1)
    require(err.isfinite().all() and err.max() <= ro.MAX_CONTROL_ERROR_M,
            "public real-frame control failed; stop without interpreting the readout")
    return dict(n=len(err), mae_m=err.mean().item(), max_m=err.max().item())


@torch.inference_mode()
def diagnose(model, probe, paths):
    require(not model.training and not any(p.requires_grad for p in model.parameters()), "freeze model")
    calibration = ro.calibrate(model)
    q = ro.controls()
    held, _ = ro.continuous(model.encode_frame(ro.pictures(q)), calibration)
    off_grid = check_real(held, torch.tensor(q, dtype=torch.double)/4)
    points = torch.tensor(paths, dtype=torch.float64)/2
    batches = []
    for offset in range(0, len(paths), 16):
        batch = paths[offset:offset+16]
        history = v1.images(p for path in batch for p in path[:2]).view(-1, 2, 1, 64, 64)
        # Same latent tensor for all readers. Complete the rollout before rendering any target.
        z = model(history, horizon=5, actions=None).flatten(0, 1)
        original, scores = ro.original(z, probe)
        xy, peak_cos = ro.continuous(z, calibration)
        real = model.encode_frame(v1.images(p for path in batch for p in path[2:]))
        real_cont, _ = ro.continuous(real, calibration)
        truth = points[offset:offset+len(batch), 2:].flatten(0, 1)
        require(torch.equal(v1.decode(real, probe).double(), truth), "original real-frame control failed")
        check_real(real_cont, truth)
        require(torch.equal(ro.half_grid(real_cont), truth), "rounded real-frame control failed")
        values = dict(original=original, continuous=xy, rounded=ro.half_grid(xy), doubled=ro.doubled(z, probe),
                      real_continuous=real_cont, peak_cos=peak_cos, **scores,
                      **ro.feature_stats(z, real, calibration[0]))
        batches.append({k: v.unflatten(0, (len(batch), 5)) for k, v in values.items()})
    combined = {k: torch.cat([b[k] for b in batches]) for k in batches[0]}
    return dict(off_grid=off_grid, original_real_max_m=0, rounded_real_max_m=0,
                by_speed=summarize(combined, points))
