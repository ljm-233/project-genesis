# SPDX-FileCopyrightText: 2026 ljm-233
# SPDX-License-Identifier: AGPL-3.0-only
"""Frozen public rollouts. Only the increment added to the latent is intervened on."""
from statistics import mean

import torch

from experiments import motion_v51_state as state
from experiments.motion_v2_data import require
from experiments.motion_v2_score import position
from experiments.motion_v41_metrics import step_metrics
from experiments.motion_v42_state import contrast

# Four nonzero shifts around the fixed random cycle (2,0,4,1,3), seed 52.
# Column k uses each wrong blank memory exactly once. Index 0 produces H1.
MATCH = (0, 1, 2, 3, 4)
WRONG = ((4, 3, 0, 2, 1), (1, 2, 4, 0, 3), (3, 0, 1, 4, 2), (2, 4, 3, 1, 0))
MODES = ("single", "continuous")
KINDS = ("hidden", "delta")
HIT = .25
AFFINE_ATOL = 2e-5


def reference_bank(model, past):
    """One unmodified autonomous path from two black images. Never recenter this path."""
    _, memories = state.free(model, torch.zeros_like(past), 5)
    # Include H5 in the reduction layout exactly as V5.1, then discard it.
    scale = torch.stack([state.rms(h) for h in memories], 1).mean(0).tolist()[:5]
    return [(z, model.predict_delta(z)) for z in memories[:5]], scale


def increment(head, memory, kind, blank):
    if kind == "original":
        return head(memory)
    if kind == "bias_only":
        return head(memory)-head.bias[None, :, None, None]
    background, delta = blank
    if kind == "hidden":
        return head(memory-background)
    require(kind == "delta", "unknown intervention")
    return head(memory)-delta


def branch(model, start, original, memories, bank, kind, order, continuous):
    """No reference to targets. In single mode each cut restarts from the free trace."""
    current, memory = start, memories[0]
    outputs = []
    for t, index in enumerate(order):
        if t and continuous:
            memory = model._update(current, memory, None)
        elif t:
            memory, current = memories[t], original[:, t-1]
        current = current + increment(model.predict_delta, memory, kind, bank[index])
        outputs.append(current)
    return torch.stack(outputs, 1)


def paths_and_controls(model, past, bank):
    require(past.size(1) == 2 and len(bank) == 5, "expected two inputs and five blank states")
    original, memories = state.train.capture(model, lambda: model(past, horizon=5))
    start = model.encode_frame(past.flatten(0, 1)).unflatten(0, (len(past), 2))[:, 1]
    head = model.predict_delta
    bias = head.bias[None, :, None, None]
    args = model, start, original, memories, bank
    for continuous in (False, True):
        unchanged = branch(*args, "original", MATCH, continuous)
        require(torch.equal(unchanged, original), "unchanged rollout mismatch")
    err = max((increment(head, h, "hidden", b)-increment(head, h, "delta", b)-bias)
              .abs().max().item() for h, b in zip(memories, bank, strict=True))
    require(err <= AFFINE_ATOL, "unexpected affine identity error")
    yield "original", original, err
    for kind in ("bias_only", *KINDS):
        for j, order in enumerate((MATCH,) if kind == "bias_only" else (MATCH, *WRONG)):
            name = kind if j == 0 else f"{kind}_wrong{j}"
            single = branch(*args, kind, order, False)
            yield ("single", name), single, err
            rolling = branch(*args, kind, order, True)
            require(torch.equal(rolling[:, 0], single[:, 0]), "different H1")
            yield ("continuous", name), rolling, err


def decode(model, probe, paths):
    batches, errors, banks = [], [], {}
    for i in range(0, len(paths), 16):
        batch = paths[i:i+16]
        past = state.frames(batch, 2)
        if len(batch) not in banks:
            banks[len(batch)] = reference_bank(model, past)
        values = {}
        for key, z, error in paths_and_controls(model, past, banks[len(batch)][0]):
            require(z.isfinite().all(), "nonfinite public latent")
            xy = state.v1.decode(z.flatten(0, 1), probe)
            values[key] = xy.view(len(batch), 5, 2).double()
            errors.append(error)
        batches.append(values)
    bank, scale = banks[len(paths[:16])]
    head = model.predict_delta
    def learned(x):
        return state.rms(x[:, 4:]).mean().item()
    scales = dict(blank_state_rms=scale,
                  blank_delta_learned_rms=[learned(d) for _, d in bank],
                  projected_blank_learned_rms=[learned(d-head.bias[None, :, None, None]) for _, d in bank],
                  bias_learned_rms=learned(head.bias[None, :, None, None]))
    return {k: torch.cat([b[k] for b in batches]) for k in batches[0]}, scales, max(errors)


def measure(xy, previous, target, velocity, baseline):
    row = position(xy, target)
    row["hits"] = int(((xy-target).norm(dim=1) <= HIT).sum())
    delta = xy-previous
    unit = velocity/velocity.norm(dim=1, keepdim=True)
    row["motion"] = step_metrics(delta, (delta-velocity).norm(dim=1), unit)
    if baseline is not None:
        row["vs_original"] = contrast(baseline, xy, target)
    return row


def summarize(values, paths, reference):
    points = torch.tensor(paths, dtype=torch.double)/2
    start = points[:, 1]
    velocity = start-points[:, 0]
    results = {}
    for speed in (.5, 1.):
        mask = velocity.norm(dim=1) == speed
        key = str(speed)
        raw = values["original"][mask]
        require(len(raw) > 0, "missing speed")
        rows = []
        for t in MATCH:
            target = points[mask, t+2]
            base = raw[:, t]
            prev = raw[:, t-1] if t else start[mask]
            original = measure(base, prev, target, velocity[mask], None)
            if reference is not None:
                expected = reference[key]
                require((original["n"], original["valid"], original["hits"]) ==
                        (expected["n"], expected["valid"][t], expected["within_025m"][t]),
                        "V5.1 public readout mismatch")
            row = dict(step=t+1, original=original)
            for mode in MODES:
                def report(name):
                    seq = values[mode, name][mask]
                    # Never difference outputs of two unrelated single-step cuts.
                    origin = seq[:, t-1] if mode == "continuous" and t else prev
                    return measure(seq[:, t], origin, target, velocity[mask], base)

                cells = {"bias_only": report("bias_only")}
                for kind in KINDS:
                    matched = report(kind)
                    controls = [report(f"{kind}_wrong{j}") for j in range(1, 5)]
                    hits = [c["hits"] for c in controls]
                    matched["wrong_time"] = dict(hits=hits, valid=[c["valid"] for c in controls],
                                                 hit_gain_vs_mean=matched["hits"]-mean(hits),
                                                 hit_gain_vs_best=matched["hits"]-max(hits))
                    cells[kind] = matched
                row[mode] = cells
            rows.append(row)
        results[key] = rows
    return results


@torch.inference_mode()
def diagnose(model, probe, paths, reference=None):
    require(not model.training and not any(p.requires_grad for p in model.parameters()), "freeze model")
    values, scales, err = decode(model, probe, paths)
    return dict(scales=scales, affine_max_error=err, by_speed=summarize(values, paths, reference))
