# SPDX-FileCopyrightText: 2026 ljm-233
# SPDX-License-Identifier: AGPL-3.0-only
"""V6.1: one eleven-frame parent per example, three nested histories."""
from fractions import Fraction
from hashlib import sha256

import torch

from experiments import motion_v2_data as base
from experiments import motion_v6_data as old
from experiments import two_frame_motion as v1
from experiments.exact_zero_g import State, advance
from experiments.motion_v2_data import frame_hash, require

ANCHORS = ((8, 16), (8, 32), (8, 48), (56, 16), (56, 32), (56, 48), (32, 8), (32, 56))
LENGTH = {"F2": 2, "F4": 4, "F6": 6}
CUT = 6  # first target, t=+1
FIXTURE = (32, 32)


def family(x, y):
    for path in base.family(x, y):
        (a, b), (u, v) = path[:2]
        full = tuple((u+t*(u-a), v+t*(v-b)) for t in range(-5, 6))
        require(full[4:] == path, "misaligned parent")
        yield full


def paths_for(ids):
    return [p for i in ids for p in family(*ANCHORS[i])]


def common(paths):
    """V6 geometry for calibration, pairing, position and trajectory metrics."""
    return [p[4:] for p in paths]


def hashes(paths):
    require(all(len(p) == 11 for p in paths), "expected eleven frames")
    return dict(parent=base.ordered_hash(paths),
                histories={arm: base.ordered_hash(p[CUT-k:CUT] for p in paths)
                           for arm, k in LENGTH.items()},
                targets=base.ordered_hash(p[CUT:] for p in paths))


def checked_paths(plan, split):
    paths = paths_for(plan["groups"][split])
    require(hashes(paths) == plan["frame_sha256"][split], "ordered frame hash mismatch")
    return paths


def prior_domain():
    anchors = (base.ANCHORS + (FIXTURE,) + old.v3.ANCHORS + (old.v3.FIXTURE,)
               + old.v4.ANCHORS + (old.v4.FIXTURE,) + old.v5.ANCHORS + old.ANCHORS)
    prior = list(v1.data.windows(range(16)))
    for anchor in anchors:
        prior.extend(base.family(*anchor))
    pixels = {point: frame_hash(point) for point in {p for path in prior for p in path}}
    frames = set(pixels.values())
    ro = old.ro
    frames.update(sha256(ro.raster(q)).digest() for q in ro.controls()+ro.phase_set(ro.CALIBRATION))
    for i in range(-5, 6):
        frames.add(sha256(ro.render_exact_frame(32+Fraction(i, 32), 32).pixels).digest())
    sequences = [tuple(pixels[p] for p in path) for path in prior]
    return frames, sequences


def audit():
    """No split or private files. Reserve all visible frames of the V6.2 fixture."""
    prior, sequences = prior_domain()
    adjacent = {(a, b) for path in sequences for a, b in zip(path, path[1:])}
    reserved = {frame_hash(p) for path in family(*FIXTURE) for p in path}
    seen, encoded = set(), []
    for anchor in ANCHORS:
        paths = list(family(*anchor))
        points = sorted({p for path in paths for p in path})
        frames = {p: frame_hash(p) for p in points}
        unique = set(frames.values())
        require(len(points) == len(unique) == 225 and unique.isdisjoint(seen | reserved),
                "frame collision or fixture overlap")
        seen.update(unique)
        center = v1.pixel_position(v1.images(points))
        require(torch.equal(center, torch.tensor(points)/2), "pixel center mismatch")
        require(len(paths) == 200 and len(v1.same_early_pairs(common(paths))) == 40, "pair count")
        for a, b in zip(paths[::2], paths[1::2], strict=True):
            require(a == b[::-1], "wrong opposite history")
        for path in paths:
            (x, y), (u, v) = path[:2]
            state = State(*(Fraction(i, 2) for i in (x, y, u-x, v-y)))
            for point in path[1:]:
                step = advance(state)
                state = step.state
                require(not step.events and (2*state.x, 2*state.y) == point, "physics mismatch")
            encoded.append(tuple(frames[p] for p in path))

    report = {}
    expected = {2: (1600, 0), 4: (2560, 360), 6: (3520, 840)}
    for arm, k in LENGTH.items():
        suffixes = {p[CUT-k:CUT] for p in encoded}
        earlier = {p[j:j+k] for p in sequences for j in range(len(p)-k+1)}
        inputs = {q for p in suffixes for q in p}
        pairs = {(a, b) for p in suffixes for a, b in zip(p, p[1:])}
        overlap = len(pairs & adjacent)
        require(len(suffixes) == len(encoded) == 1600 and suffixes.isdisjoint(earlier),
                "duplicate or historical input")
        require((len(pairs), overlap) == expected[k], "unexpected historical pair overlap")
        report[arm] = dict(unique_histories=len(suffixes), historical_histories=0,
                           distinct_input_frames=len(inputs), historical_input_frames=len(inputs & prior),
                           adjacent_pairs=len(pairs), historical_adjacent_pairs=overlap)
    targets = {q for path in encoded for q in path[CUT:]}
    require(len(seen) == len(targets) == 1800, "wrong frame count")
    return dict(families=len(ANCHORS), windows=len(encoded), distinct_frames=len(seen),
                inter_family_overlap=0, fixture_overlap=0, pixel_max_error_m=0.,
                histories=report, distinct_future_frames=len(targets),
                historical_future_frames=len(prior & targets),
                historical_future_by_step=[len({p[t] for p in encoded} & prior) for t in range(CUT, 11)])
