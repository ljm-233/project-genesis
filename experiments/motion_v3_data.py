# SPDX-FileCopyrightText: 2026 ljm-233
# SPDX-License-Identifier: AGPL-3.0-only
"""Spatial holdout for V3. Only public geometry, never a V1/V2 draw or artifact."""
from fractions import Fraction
from hashlib import sha256
from itertools import product

from experiments import motion_v2_data as v2
from experiments import two_frame_motion as v1
from experiments.exact_zero_g import State, advance
from experiments.motion_v2_data import frame_hash, require
from experiments.physical_frames import render_exact_frame

FIXTURE = (28, 36)
ANCHORS = tuple(a for a in product((12, 28, 44), (20, 36, 52)) if a != FIXTURE)


def paths_for(ids):
    return [path for i in ids for path in v2.family(*ANCHORS[i])]


def checked_paths(plan, split):
    paths = paths_for(plan["groups"][split])
    require(v2.ordered_hash(paths) == plan["frame_sha256"][split], "ordered frame hash mismatch")
    return paths


def audit():
    old = {frame_hash(p) for path in v1.data.windows(range(16)) for p in path}
    for i in range(-5, 6):
        old.add(sha256(render_exact_frame(32 + Fraction(i, 32), 32).pixels).digest())
    old.update(frame_hash(p) for path in v2.paths_for(range(len(v2.ANCHORS))) for p in path)
    old.update(frame_hash(p) for path in v2.family(32, 32) for p in path)
    seen = {frame_hash(p) for path in v2.family(*FIXTURE) for p in path}
    histories, inputs, future = set(), set(), set()
    for anchor in ANCHORS:
        paths = list(v2.family(*anchor))
        frames = {frame_hash(p) for path in paths for p in path}
        require(len(frames) == 225 and seen.isdisjoint(frames), "frame collision across families")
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
            future.update(map(frame_hash, path[2:]))
    require(len(histories) == 1600 and inputs.isdisjoint(old), "repeated or historical input")
    return dict(families=len(ANCHORS), unique_histories=len(histories), inter_family_overlap=0,
                historical_input_frames=0, historical_future_frames=len(old & future),
                distinct_future_frames=len(future))
