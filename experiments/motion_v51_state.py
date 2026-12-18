# SPDX-FileCopyrightText: 2026 ljm-233
# SPDX-License-Identifier: AGPL-3.0-only
"""Public frozen-state contrasts. No fitting, score changes or feedback from a readout."""
import torch

from experiments import motion_v5 as v5
from experiments.motion_v2_data import require

v1, train = v5.v1, v5.train
TIMES = tuple(range(6))
LOW, HIGH = .05, .95
# Half-metre displacements in the public V5 generator's order.
VELOCITIES = ((1, 0), (-1, 0), (0, 1), (0, -1), (2, 0), (-2, 0), (0, 2), (0, -2))
PAIRS = {"opposite_slow": ((0, 1), (2, 3)), "opposite_fast": ((4, 5), (6, 7)),
         "same_direction_different_speed": ((0, 4), (1, 5), (2, 6), (3, 7))}


def fixture():
    paths = list(train.family(*train.geometry.FIXTURE))
    require(len(paths) == 200 and len({p[1] for p in paths}) == 25, "wrong fixture")
    for i, path in enumerate(paths):
        x, y = paths[i-i%8][1]
        u, v = VELOCITIES[i%8]
        require(path == tuple((x+j*u, y+j*v) for j in range(-1, 6)), "public order changed")
    # Even the translated histories below stay within 7 m of the fixture.
    x, y = train.geometry.FIXTURE
    require(all(max(abs(x-a), abs(y-b)) > 7+6 for a, b in v5.data.ANCHORS),
            "fixture near a V5 candidate")
    return paths


def matched(batch, t):
    """Move the initial observations so that *true* positions coincide at t."""
    require(t in TIMES, "bad cut")
    result = []
    for path in batch:
        x, y = path[1]
        dx, dy = x-path[t+1][0], y-path[t+1][1]
        result.append(tuple((a+dx, b+dy) for a, b in path[:t+2]))
    return result


def frames(paths, end):
    return v1.images(z for p in paths for z in p[:end]).view(len(paths), end, 1, 64, 64)


def rms(x):
    return x.double().square().flatten(1).mean(1).sqrt()


def free(model, past, t):
    # V5 captures memory before each predicted increment. At the cut process
    # the last prediction once more without predicting an extra frame.
    require(past.shape[1] == 2 and t in TIMES[1:], "two frames and a positive cut required")
    pred, states = train.capture(model, lambda: model(past, horizon=t))
    states.append(model._update(pred[:, -1], states[-1], None))
    return pred, states


def instrument(model, call):
    """Observe actual transition inputs/logits. Do not replace any forward output."""
    rows = []

    def hook(_, args, logits):
        require(logits.isfinite().all(), "nonfinite recurrent logits")
        gate, candidate = logits.chunk(2, 1)
        g, c = gate.sigmoid(), candidate.tanh()
        prev = args[0][:, model.latent_channels:model.latent_channels+model.hidden_channels]
        def avg(x):
            return x.flatten(1).double().mean(1)
        rows.append(dict(gate_mean=avg(g), gate_low=avg(g <= LOW), gate_high=avg(g >= HIGH),
                         candidate_saturated=avg(c.abs() >= HIGH), candidate_rms=rms(c),
                         update_rms=rms(torch.lerp(prev, c, g)-prev)))

    handle = model.transition.register_forward_hook(hook)
    try:
        result = call()
    finally:
        handle.remove()
    require(len(rows) == 7, "expected transitions -1 through 5")
    return result, {k: torch.stack([row[k] for row in rows[1:]], 1) for k in rows[0]}


def contrast(a, b):
    """Compare the direction of paired differences in free and observed states."""
    # a and b each contain [windows, channels, height, width].
    require(len(a) == len(b) and len(a) % 8 == 0, "incomplete velocity block")
    out = {}
    for key, pairs in PAIRS.items():
        def diff(x):
            z = x.flatten(1).double().unflatten(0, (-1, 8))
            return torch.cat([z[:, i]-z[:, j] for i, j in pairs])
        p, q = diff(a), diff(b)
        require(p.isfinite().all() and q.isfinite().all(), "nonfinite contrast")
        pn, qn = rms(p), rms(q)
        dot = (p*q).mean(1)
        scale = pn*qn
        valid = scale > 1e-24
        cosine = (dot/scale.clamp_min(1e-24)).clamp(-1., 1.)
        out[key] = dict(free=pn, teacher=qn, cosine=cosine, valid=valid,
                        aligned=valid & (cosine > 1e-8), reversed=valid & (cosine < -1e-8))
    return out


def pair_report(batches):
    result = {}
    for key in PAIRS:
        z = {k: torch.cat([b[key][k] for b in batches]) for k in batches[0][key]}
        n = len(z["valid"])
        result[key] = dict(n=n, free_rms=z["free"].mean().item(), teacher_rms=z["teacher"].mean().item(),
                           degenerate=int((~z["valid"]).sum()), aligned=int(z["aligned"].sum()),
                           reversed=int(z["reversed"].sum()),
                           cosine=z["cosine"].mean().item() if z["valid"].all() else None)
    return result


def trace(model, past, get_real):
    (pred, a), ga = instrument(model, lambda: free(model, past, 5))
    # No real future is rendered until the free rollout has finished.
    b, gb = instrument(model, lambda: train.replay(model, get_real()))
    torch.testing.assert_close(a[0], b[0])
    for seq, record in ((a, ga), (b, gb)):
        record["state_rms"] = torch.stack([rms(x) for x in seq], 1)
    return pred, (a, b), (ga, gb)


def batch_metrics(model, probe, batch, blank):
    pred, (a, b), (ga, gb) = trace(model, frames(batch, 2), lambda: frames(batch, 7))
    ba, bb = blank
    # Float subtraction before RMS matches the original public_states arithmetic.
    def gap(x, y):
        return torch.stack([rms(p-q) for p, q in zip(x, y, strict=True)], 1)
    ga["above_blank_rms"] = gap(a, ba)
    gb["above_blank_rms"] = gap(b, bb)
    residual = gap([x-u for x, u in zip(a, ba)], [y-v for y, v in zip(b, bb)])
    stats = {"free": ga, "teacher": gb,
             "gaps": dict(raw=gap(a, b), above_blank=residual)}
    valid = hit = None
    if probe is not None:
        xy = v1.decode(pred.flatten(0, 1), probe).view(len(batch), 5, 2)
        truth = torch.tensor(batch, dtype=torch.double)[:, 2:]/2
        valid = xy.isfinite().all(2)
        hit = (xy-truth).norm(dim=2) <= .25
    start = [contrast(x, y) for x, y in zip(a, b, strict=True)]
    endpoint = [start[0]]
    for t in TIMES[1:]:
        paths = matched(batch, t)
        _, seq = free(model, frames(paths, 2), t)
        ref = train.replay(model, frames(paths, t+2))
        endpoint.append(contrast(seq[-1], ref[-1]))
    return stats, valid, hit, start, endpoint


def means(record):
    return {k: v.mean(0).tolist() for k, v in record.items()}


@torch.inference_mode()
def diagnose(model, probe, paths, reference):
    require(not model.training and not any(p.requires_grad for p in model.parameters()), "freeze model")
    require(len(paths) and len(paths) % 8 == 0, "incomplete public fixture")
    blanks, batches = {}, []
    for i in range(0, len(paths), 16):
        batch = paths[i:i+16]
        n = len(batch)
        if n not in blanks:
            black = torch.zeros(n, 7, 1, 64, 64)
            blanks[n] = trace(model, black[:, :2].contiguous(), lambda: black)
        batches.append(batch_metrics(model, probe, batch, blanks[n][1]))
    _, (ba, bb), (ga, gb) = blanks[min(16, len(paths))]
    blank = dict(free=means(ga), teacher=means(gb),
                 difference_rms=[rms(x-y).mean().item() for x, y in zip(ba, bb, strict=True)])
    stats = {mode: {k: torch.cat([b[0][mode][k] for b in batches]) for k in row}
             for mode, row in batches[0][0].items()}
    if probe is not None:
        valid, hit = [torch.cat([b[i] for b in batches]) for i in (1, 2)]
    # Reconstruct V5's exact layout and reduction for all 30 reference scalars per model.
    raw = torch.stack((stats["free"]["state_rms"], stats["teacher"]["state_rms"],
                       stats["gaps"]["raw"]), 2)[:, 1:].contiguous()
    by_speed = {}
    for s, slow in (("0.5", True), ("1.0", False)):
        mask = (torch.arange(len(paths)) % 8 < 4) == slow
        row = {mode: means({k: z[mask] for k, z in r.items()}) for mode, r in stats.items()}
        replay = dict(n=int(mask.sum()), **dict(zip(("free_rms", "teacher_rms", "difference_rms"),
                                                    raw[mask].mean(0).T.tolist(), strict=True)))
        require(replay == reference[s], "V5 public state replay mismatch")
        row["n"] = int(mask.sum())
        if probe is not None:
            row.update(valid=valid[mask].sum(0).tolist(), within_025m=hit[mask].sum(0).tolist())
        by_speed[s] = row
    return dict(blank=blank, by_speed=by_speed,
                same_start=[pair_report([b[3][t] for b in batches]) for t in TIMES],
                same_endpoint=[pair_report([b[4][t] for b in batches]) for t in TIMES])
