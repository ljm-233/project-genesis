# SPDX-FileCopyrightText: 2026 ljm-233
# SPDX-License-Identifier: AGPL-3.0-only
"""V7.1.6 new paired families. Public code only; never opens an old archive."""
from fractions import Fraction
from hashlib import sha256
from secrets import SystemRandom

import torch

from experiments import motion_v2_data as v2
from experiments import motion_v61_data as v61
from experiments import motion_v7_data as v7
from experiments.exact_zero_g import State, advance
from experiments.motion_v2_data import frame_hash, ordered_hash, require

SIZES = {"train": 4, "calibration": 1, "evaluation": 3}
ANCHORS = ((23, 39), (41, 25), (26, 22), (38, 42),
           (12, 12), (52, 52), (18, 52), (46, 12))
PAIR_VELS = (((2, 0), (-1, 0)), ((-2, 0), (1, 0)),
             ((0, 2), (0, -1)), ((0, -2), (0, 1)))
HORIZON = 8
NOISE_SCALE = .06
TRAIN_HISTORY = 6  # full six-frame V7 F6 input window p[:6]
TRAIN_FUTURE = slice(6, 11)
EVAL_FUTURE = slice(5, 13)


def family(x, y):
    """Same public half-metre family generator as V7.0, on a new anchor."""
    yield from v7.family(x, y)


def paths_for(ids):
    return [p for i in ids for p in family(*ANCHORS[i])]


def validate_groups(groups):
    require(set(groups) == set(SIZES), "unexpected split names")
    for name, count in SIZES.items():
        require(isinstance(groups[name], list) and len(groups[name]) == count,
                f"wrong family count for {name}")
    ids = [i for group in groups.values() for i in group]
    require(all(type(i) is int and 0 <= i < len(ANCHORS) for i in ids)
            and sorted(ids) == list(range(len(ANCHORS))),
            "missing, repeated or invalid family")


def draw_groups():
    ids = SystemRandom().sample(range(len(ANCHORS)), len(ANCHORS))
    return dict(train=ids[:4], calibration=ids[4:5], evaluation=ids[5:])


def history_points(path):
    """Six frame history ending at p[4], same convention as V7.1.3–V7.1.5."""
    vx, vy = path[4][0]-path[3][0], path[4][1]-path[3][1]
    return ((path[4][0]-5*vx, path[4][1]-5*vy), *path[:5])


def hashes(paths):
    require(all(len(p) >= 14 for p in paths), "short path")
    return dict(parent=ordered_hash(paths),
                prefix=ordered_hash(p[:5] for p in paths),
                training=ordered_hash(p[:11] for p in paths),
                eval_history=ordered_hash(history_points(p) for p in paths),
                targets={str(h): ordered_hash((p[4+h],) for p in paths)
                         for h in range(1, HORIZON+1)})


def checked(plan, split):
    require(split in SIZES, "unknown split")
    paths = paths_for(plan["groups"][split])
    require(hashes(paths) == plan["frame_sha256"][split], "split or renderer digest changed")
    return paths


def pairs_for(ids):
    """300 V7.1.3-style pairs from three whole evaluation families (600 paths)."""
    require(len(ids) == 3 and len(set(ids)) == 3, "need three whole families")
    out = []
    for index in ids:
        paths = list(family(*ANCHORS[index]))
        by = {(p[4], (p[4][0]-p[3][0], p[4][1]-p[3][1])): p for p in paths}
        for p4 in sorted({p[4] for p in paths}):
            for v1, v2 in PAIR_VELS:
                out.extend((by[(p4, v1)], by[(p4, v2)]))
    require(len(out) == 600 and len({tuple(p) for p in out}) == 600, "wrong pair inventory")
    return out


def diagonal_paths():
    """Small public diagonal family set; no diagonal direction is in V7 training."""
    centres = [(70, 70), (78, 70), (86, 70), (94, 70),
               (70, 78), (78, 78), (86, 78), (94, 78)]
    velocities = ((2, 2), (-2, -2), (2, -2), (-2, 2))
    out = []
    for cx, cy in centres:
        for i in range(0, len(velocities), 2):
            for vx, vy in velocities[i:i+2]:
                out.append(tuple((cx+t*vx, cy+t*vy) for t in range(-4, 10)))
    require(len(out) == 32 and len({tuple(p) for p in out}) == 32, "diagonal inventory")
    return out


def motion_type(path):
    cx, cy = path[4]
    return tuple((x-cx, y-cy) for x, y in path)


def _historical_frames():
    prior_frames, _ = v61.prior_domain()
    frames = set(prior_frames)
    centres = (*v7.ANCHORS, v7.FIXTURE, *((37, 10), (10, 27), (27, 54), (54, 37)))
    for center in centres:
        for path in v7.family(*center):
            for point in path:
                try:
                    frames.add(frame_hash(point))
                except ValueError:
                    # Some historical public centres include out-of-frame edge paths;
                    # the rendered public domain is the set of valid frames.
                    continue
    return frames


def audit():
    """Audit new family isolation and explicitly count unavoidable public overlap."""
    prior = _historical_frames()
    seen_frames, seen_points = set(), set()
    per_anchor, totals = {}, {
        "all": [0, 0], "train_input": [0, 0], "eval_history": [0, 0],
        "train_future": [0, 0], "eval_future": [0, 0],
    }
    motion_types = set()
    for anchor in ANCHORS:
        paths = list(family(*anchor))
        require(len(paths) == 200 and all(len(p) == 14 for p in paths), "wrong family size")
        points = {q for p in paths for q in p}
        require(len(points) == 385 and all(2 <= x <= 126 and 2 <= y <= 126
                                           for x, y in points), "bounds or unique points")
        for left, right in zip(paths[::2], paths[1::2], strict=True):
            require(left[4] == right[4] and left[3] == right[5] and left[5] == right[3]
                    and left[3] != right[3], "opposite pair mismatch")
        for path in paths:
            # Exact free-flight check on the public integer half-metre path.
            (x0, y0), (x1, y1) = path[:2]
            state = State(*(Fraction(v, 2) for v in (x0, y0, x1-x0, y1-y0)))
            for point in path[1:]:
                step = advance(state)
                state = step.state
                require(not step.events and (2*state.x, 2*state.y) == point,
                        "physics mismatch")
        hashes_by_point = {q: frame_hash(q) for q in points}
        frames = set(hashes_by_point.values())
        require(len(frames) == len(points), "quantization collision")
        require(frames.isdisjoint(seen_frames) and points.isdisjoint(seen_points),
                "inter-family overlap")
        seen_frames.update(frames)
        seen_points.update(points)
        motion_types.update(motion_type(p) for p in paths)
        categories = {
            "all": points,
            "train_input": {q for p in paths for q in p[:TRAIN_HISTORY]},
            "eval_history": {q for p in paths for q in history_points(p)},
            "train_future": {q for p in paths for q in p[TRAIN_FUTURE]},
            "eval_future": {q for p in paths for q in p[EVAL_FUTURE]},
        }
        row = {}
        for name, points_in in categories.items():
            hashes_in = {hashes_by_point[q] for q in points_in}
            hit = len(hashes_in & prior)
            totals[name][0] += len(hashes_in)
            totals[name][1] += hit
            row[name] = dict(distinct=len(hashes_in), historical_overlap=hit,
                             historical_overlap_ratio=hit/len(hashes_in) if hashes_in else 0.)
        per_anchor[f"{anchor[0]},{anchor[1]}"] = row
    require(len(motion_types) == 8, "unexpected motion type inventory")
    historical_types = {motion_type(p) for p in v7.family(*v7.ANCHORS[0])}
    require(historical_types == motion_types, "motion types changed")
    overlap = {name: dict(distinct=values[0], historical_overlap=values[1],
                          historical_overlap_ratio=values[1]/values[0] if values[0] else 0.)
               for name, values in totals.items()}
    return dict(anchors_m=[list(a) for a in ANCHORS], families=len(ANCHORS),
                paths_per_family=200, unique_points_per_family=385,
                inter_family_overlap=0, historical_public_frames=len(prior),
                overlap=overlap, per_family=per_anchor,
                motion_types=dict(unique=len(motion_types),
                                  historical=len(historical_types),
                                  overlap=len(motion_types & historical_types),
                                  ratio=1.0,
                                  unavoidable=True,
                                  reason="each family is a translation of the same 200 public trajectories; 8 relative motion types"),
                pairing=dict(
                    training="same-speed opposite-direction adjacent pairs; training noise shares within these pairs",
                    evaluation="fast/slow opposite-direction pairs from PAIR_VELS; evaluation noise shares within these pairs",
                    changed=False),
                unavoidable_historical_overlap=True)
