# SPDX-FileCopyrightText: 2026 ljm-233
# SPDX-License-Identifier: AGPL-3.0-only
"""Frame identity, spatial families and deterministic paired schedules for V2."""
from fractions import Fraction
from hashlib import sha256
from itertools import product
import json
from secrets import SystemRandom

import torch

from experiments import two_frame_motion as v1
from experiments.exact_zero_g import State, advance
from experiments.physical_frames import render_exact_frame

ANCHORS = tuple(p for p in product((16, 32, 48), repeat=2) if p != (32, 32))
SIZES = {"train": 4, "calibration": 1, "evaluation": 3}
SEEDS = (1, 2, 3, 4, 5)
HORIZONS = {"A": 1, "B": 2}
EPOCHS, BATCH = 40, 16
WINDOWS = 200


def require(condition, message):
    if not condition:
        raise ValueError(message)


def family(x, y):
    """Translate V1's 8 m anchor. Path coordinates are integer half-metres."""
    for path in v1.data.windows([0]):
        yield tuple((u + 2*x - 16, v + 2*y - 16) for u, v in path)


def paths_for(ids):
    return [path for i in ids for path in family(*ANCHORS[i])]


def validate_groups(groups):
    require(set(groups) == set(SIZES), "unexpected split names")
    for name, count in SIZES.items():
        require(isinstance(groups[name], list) and len(groups[name]) == count,
                f"wrong family count for {name}")
    ids = [i for group in groups.values() for i in group]
    require(all(type(i) is int for i in ids) and sorted(ids) == list(range(len(ANCHORS))),
            "missing, repeated or invalid family")


def draw_groups():
    ids = SystemRandom().sample(range(len(ANCHORS)), len(ANCHORS))
    return dict(train=ids[:4], calibration=ids[4:5], evaluation=ids[5:])


def frame_hash(point):
    return sha256(v1.data.frame(point)).digest()


def ordered_hash(paths):
    digest = sha256()
    for path in paths:
        for point in path:
            digest.update(frame_hash(point))
    return digest.hexdigest()


def audit():
    """Use the complete public V1 domain. Never open a V1 plan or result."""
    seen = {frame_hash(p) for path in v1.data.windows(range(16)) for p in path}
    require(len(seen) == 3600, "unexpected V1 renderer")
    for i in range(-5, 6):
        seen.add(sha256(render_exact_frame(32 + Fraction(i, 32), 32).pixels).digest())
    histories = set()
    for anchor in ANCHORS:
        paths = list(family(*anchor))
        points = {p for path in paths for p in path}
        pixels = {frame_hash(p) for p in points}
        require(len(points) == len(pixels) == 225 and seen.isdisjoint(pixels),
                "quantization collision or cross-family frame overlap")
        seen.update(pixels)
        require(len(paths) == WINDOWS and len(v1.same_early_pairs(paths)) == 40, "pair count")
        for left, right in zip(paths[::2], paths[1::2], strict=True):
            require(left[1] == right[1] and left[0] == right[2] and right[0] == left[2],
                    "opposite histories mispaired")
        for path in paths:
            a, b = path[:2]
            histories.add((frame_hash(a), frame_hash(b)))
            state = State(*(Fraction(n, 2) for n in (*a, b[0]-a[0], b[1]-a[1])))
            for x, y in path[1:]:
                step = advance(state)
                state = step.state
                require(not step.events and (2*state.x, 2*state.y) == (x, y),
                        "contact or disagreement with exact solver")
    require(len(histories) == 1600, "duplicate effective input")
    return dict(families=len(ANCHORS), unique_histories=len(histories),
                v1_frame_overlap=0, inter_family_frame_overlap=0)


def partition(groups):
    validate_groups(groups)
    return {name: ordered_hash(paths_for(ids)) for name, ids in groups.items()}


def checked_paths(plan, split):
    paths = paths_for(plan["groups"][split])
    require(ordered_hash(paths) == plan["frame_sha256"][split], f"{split} digest changed")
    return paths


def schedule(seed, n, epochs):
    rng = torch.Generator().manual_seed(1000 + seed)
    return [torch.randperm(n, generator=rng) for _ in range(epochs)]


def schedule_hash(order):
    encoded = json.dumps([epoch.tolist() for epoch in order], separators=(",", ":"))
    return sha256(encoded.encode()).hexdigest()


def run_order():
    return [(seed, arm) for seed in SEEDS for arm in ("AB" if seed % 2 else "BA")]
