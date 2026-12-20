# SPDX-FileCopyrightText: 2026 ljm-233
# SPDX-License-Identifier: AGPL-3.0-only
"""V7.0 public geometry. One family owns every duration, mask and direction variant."""
from fractions import Fraction
from hashlib import sha256

import torch

from experiments import motion_v61_data as past
from experiments.exact_zero_g import State, advance
from experiments.motion_v2_data import frame_hash, ordered_hash, require
from experiments import two_frame_motion as v1

ANCHORS = ((14, 14), (14, 50), (50, 14), (50, 50), (18, 35), (35, 46), (46, 29), (29, 18))
FIXTURE = (32, 32)
GAPS = (0, 1, 2, 4, 8)
VISIBLE = 5
GRAY = 127


def family(x, y):
    # Half-metre lattice. Last visible frame t=0, indices 0..13 span -4..+9.
    for (u, v), (a, b), *_ in past.base.family(x, y):
        yield tuple((a+t*(a-u), b+t*(b-v)) for t in range(-4, 10))


def paths_for(ids):
    return [p for i in ids for p in family(*ANCHORS[i])]


def hashes(paths):
    return dict(parent=ordered_hash(paths), prefix=ordered_hash(p[:VISIBLE] for p in paths),
                training=ordered_hash(p[:11] for p in paths),
                targets={str(k): ordered_hash((p[VISIBLE+k],) for p in paths) for k in GAPS})


def checked(plan, split):
    paths = paths_for(plan["groups"][split])
    require(hashes(paths) == plan["frame_sha256"][split], "split or renderer digest changed")
    return paths


def audit():
    prior_frames, sequences = past.prior_domain()
    for a in (*past.ANCHORS, past.FIXTURE):
        sequences.extend(tuple(map(frame_hash, p)) for p in past.family(*a))
    prior_frames.update(q for p in sequences for q in p)
    old = {p[j:j+VISIBLE] for p in sequences for j in range(len(p)-VISIBLE+1)}
    reserved = {frame_hash(q) for p in family(*FIXTURE) for q in p}
    mask = sha256(bytes([GRAY])*4096).digest()
    seen, prefixes = set(), set()
    for a in ANCHORS:
        paths = list(family(*a))
        pts = list({q for p in paths for q in p})
        hashes_by_point = {q: frame_hash(q) for q in pts}
        frames = set(hashes_by_point.values())
        require(len(pts) == len(frames) and frames.isdisjoint(seen | reserved | {mask}),
                "family or fixture overlap, alias or mask collision")
        seen.update(frames)
        require(torch.equal(v1.pixel_position(v1.images(pts)), torch.tensor(pts)/2), "pixel baseline")
        require(len(paths) == 200, "wrong family size")
        for l, r in zip(paths[::2], paths[1::2], strict=True):
            require(l[4] == r[4] and l[3] == r[5] and l[5] == r[3] and l[3] != r[3],
                    "wrong opposite pairing")
        for p in paths:
            prefixes.add(tuple(hashes_by_point[q] for q in p[:VISIBLE]))
            (x, y), (u, v) = p[:2]
            state = State(*(Fraction(i, 2) for i in (x, y, u-x, v-y)))
            for q in p[1:]:
                step = advance(state)
                state = step.state
                require(not step.events and (2*state.x, 2*state.y) == q, "contact or physics mismatch")
    require(len(prefixes) == 1600, "duplicate five-frame prefix")
    return dict(families=len(ANCHORS), unique_prefixes=len(prefixes), distinct_frames=len(seen),
                inter_family_overlap=0, fixture_overlap=0, historical_frames=len(seen & prior_frames),
                historical_prefixes=len(prefixes & old), shared_mask_sha256=mask.hex(),
                pixel_max_error_m=0., contacts=0)
