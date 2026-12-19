# SPDX-FileCopyrightText: 2026 ljm-233
# SPDX-License-Identifier: AGPL-3.0-only
"""V6 half-metre grid. Audit public pixel histories, including sliding pairs."""
from fractions import Fraction
from hashlib import sha256

from experiments import motion_v2_data as v2
from experiments import motion_v3_data as v3
from experiments import motion_v4_data as v4
from experiments import motion_v41_readout as ro
from experiments import motion_v5_data as v5
from experiments import two_frame_motion as v1
from experiments.exact_zero_g import State, advance
from experiments.motion_v2_data import frame_hash, require

ANCHORS = ((16, 24), (16, 40), (24, 16), (24, 48), (40, 16), (40, 48), (48, 24), (48, 40))


def paths_for(ids):
    return [path for i in ids for path in v2.family(*ANCHORS[i])]


def checked_paths(plan, split):
    paths = paths_for(plan["groups"][split])
    require(v2.ordered_hash(paths) == plan["frame_sha256"][split], "ordered frame hash mismatch")
    return paths


def audit():
    prior = list(v1.data.windows(range(16)))
    anchors = (v2.ANCHORS + ((32, 32),) + v3.ANCHORS + (v3.FIXTURE,)
               + v4.ANCHORS + (v4.FIXTURE,) + v5.ANCHORS)
    for anchor in anchors:
        prior.extend(v2.family(*anchor))
    pixels = {point: frame_hash(point) for path in prior for point in path}
    old = set(pixels.values())
    old_inputs = {pixels[p] for path in prior for p in path[:2]}
    adjacent = {(pixels[a], pixels[b]) for path in prior for a, b in zip(path, path[1:])}
    phases = ro.controls() + ro.phase_set(ro.CALIBRATION)
    old.update(sha256(ro.raster(q)).digest() for q in phases)
    for i in range(-5, 6):
        old.add(sha256(ro.render_exact_frame(32 + Fraction(i, 32), 32).pixels).digest())
    seen = {frame_hash(p) for path in v2.family(*v4.FIXTURE) for p in path}
    overlaps = [set() for _ in range(5)]
    histories, inputs, future = set(), set(), set()
    for anchor in ANCHORS:
        paths = list(v2.family(*anchor))
        frames = {frame_hash(p) for path in paths for p in path}
        require(len(frames) == len({p for path in paths for p in path}) == 225 and seen.isdisjoint(frames), "frame collision across families")
        seen.update(frames)
        require(len(paths) == 200 and len(v1.same_early_pairs(paths)) == 40, "pair counts")
        for a, b in zip(paths[::2], paths[1::2], strict=True):
            require(a[1] == b[1] and a[0] == b[2] and b[0] == a[2], "wrong pair")
        for path in paths:
            x, y = path[0]
            state = State(*(Fraction(i, 2) for i in (x, y, path[1][0]-x, path[1][1]-y)))
            for point in path[1:]:
                step = advance(state)
                state = step.state
                require(not step.events and (2*state.x, 2*state.y) == point, "physics mismatch")
            pair = tuple(map(frame_hash, path[:2]))
            histories.add(pair)
            inputs.update(pair)
            for group, point in zip(overlaps, path[2:], strict=True):
                frame = frame_hash(point)
                future.add(frame)
                if frame in old:
                    group.add(frame)
    require(len(inputs) == 520 and len(future) == 1800 and len(histories) == 1600
            and histories.isdisjoint(adjacent)
            and inputs.isdisjoint(old_inputs), "repeated or historical input")
    return dict(families=len(ANCHORS), unique_histories=len(histories), inter_family_overlap=0,
                historical_input_frames=len(old & inputs), distinct_input_frames=len(inputs),
                prior_input_to_input=0, prior_adjacent_to_history=0, historical_future_frames=len(old & future),
                distinct_future_frames=len(future), historical_future_by_step=list(map(len, overlaps)))
