# SPDX-FileCopyrightText: 2026 ljm-233
# SPDX-License-Identifier: AGPL-3.0-only
"""V7.4.0 public geometry, explicit S/O pairings, 16-frame timeline and audit."""
from fractions import Fraction
from functools import lru_cache
from hashlib import sha256
from itertools import product
import json
from secrets import SystemRandom

import torch

from experiments import motion_v2_data as base_data
from experiments import motion_v710 as v710
from experiments import motion_v723_data as d723
from experiments import motion_v723_score as s723
from experiments import motion_v724 as v724
from experiments import motion_v730 as v730
from experiments import motion_v731 as v731
from experiments import motion_v733 as old733
from experiments import two_frame_motion as v1
from experiments.exact_zero_g import State, advance
from experiments.motion_v2_data import frame_hash, ordered_hash, require

VERSION = "genesis-motion-v7.4.0"
CENTERS = ((38, 63), (93, 67), (60, 90), (63, 40),
           (88, 35), (33, 95), (87, 95), (33, 33))
VELOCITIES = ((2, 0), (-1, 0), (-2, 0), (1, 0),
              (0, 2), (0, -1), (0, -2), (0, 1))
T_START, T_STOP = -5, 11
FRAMES = 16
HISTORY = 6
HORIZON = 10
TRAIN_HORIZON = 8
TRAIN_FRAMES = HISTORY + TRAIN_HORIZON  # 14; H9/H10 never materialized
SEEDS = (1, 2, 3, 4, 5)
SIZES = {"train": 4, "calibration": 1, "evaluation": 3}
S_PAIRS_LOCAL = ((0, 3), (2, 1), (4, 7), (6, 5))
O_PAIRS_LOCAL = ((0, 2), (1, 3), (4, 6), (5, 7))
NOISE_SEED = 74001
NOISE_SCALE = 0.06
EXPECTED_ORDERED_HASH = (
    "fb1be3a771a64a01b9cf9d83a7db96f76a07d74d7a4d243713e1ed3cf431836d")
EXPECTED_UNIQUE_FRAMES = 3400
EXPECTED_OLD_FRAME_OVERLAP = 1717
EXPECTED_OLD_UNION_WITH_FIXTURES = 8165
EXPECTED_FAMILIES = 8
EXPECTED_ROWS = 1600
EXPECTED_PER_FAMILY = 200
PARITY_COUNT = 26


def path(x, y, u, v):
    return tuple((x + t * u, y + t * v) for t in range(T_START, T_STOP))


def family(x, y):
    return [path(x + i, y + j, u, v)
            for i, j in product(range(-2, 3), repeat=2)
            for u, v in VELOCITIES]


def paths_for(ids):
    return [p for i in ids for p in family(*CENTERS[i])]


def parity():
    pts = [(64, y, 1, 0) for y in range(14, 18)]
    pts += [(64, y, -1, 0) for y in range(14, 17)]
    pts += [(66, y, 0, v) for v in (1, -1) for y in (63, 64, 65)]
    return [path(x, y, k * u, k * v) for x, y, u, v in pts for k in (1, 2)]


def parity_pairs():
    paths = parity()
    require(len(paths) == PARITY_COUNT, "parity inventory")
    pairs = [(2 * i, 2 * i + 1) for i in range(PARITY_COUNT // 2)]
    verify_pairs(paths, pairs, "S")
    return pairs


def validate_groups(groups):
    require(isinstance(groups, dict) and set(groups) == set(SIZES),
            "unexpected split names")
    for name, count in SIZES.items():
        require(isinstance(groups[name], list) and len(groups[name]) == count,
                f"wrong family count for {name}")
    ids = [i for group in groups.values() for i in group]
    require(all(type(i) is int and 0 <= i < EXPECTED_FAMILIES for i in ids)
            and sorted(ids) == list(range(EXPECTED_FAMILIES)),
            "missing, repeated or invalid family")
    return True


def draw_groups(rng=None):
    rng = SystemRandom() if rng is None else rng
    ids = rng.sample(range(EXPECTED_FAMILIES), EXPECTED_FAMILIES)
    return dict(train=sorted(ids[:4]), calibration=[ids[4]],
                evaluation=sorted(ids[5:]))


def velocity_half(path_value):
    return (path_value[5][0] - path_value[4][0],
            path_value[5][1] - path_value[4][1])


def speed_of(path_value):
    u, v = velocity_half(path_value)
    return ((u * u + v * v) ** 0.5) / 2.0


def direction_of(path_value):
    u, v = velocity_half(path_value)
    norm = (u * u + v * v) ** 0.5
    return (u / norm, v / norm)


def pairs_for(n):
    require(type(n) is int and n > 0 and n % 8 == 0,
            "pair count must be whole 8-row blocks")
    pairs_s, pairs_o = [], []
    for start in range(0, n, 8):
        for left, right in S_PAIRS_LOCAL:
            pairs_s.append((start + left, start + right))
        for left, right in O_PAIRS_LOCAL:
            pairs_o.append((start + left, start + right))
    require(len(pairs_s) == len(pairs_o) == n // 2
            and all(len({i for pair in pairs for i in pair}) == n
                    for pairs in (pairs_s, pairs_o)),
            "S/O pairing coverage")
    return dict(S=pairs_s, O=pairs_o)


def verify_pairs(paths, pairs, kind):
    require(len({i for pair in pairs for i in pair}) == len(paths)
            and len(pairs) * 2 == len(paths), f"{kind} pair coverage")
    for left, right in pairs:
        require(left != right, f"{kind} self pair")
        p, q = paths[left], paths[right]
        require(p[5] == q[5], f"{kind} p[5] mismatch")
        vp, vq = velocity_half(p), velocity_half(q)
        np, nq = vp[0] ** 2 + vp[1] ** 2, vq[0] ** 2 + vq[1] ** 2
        if kind == "S":
            require(sorted((np, nq)) == [1, 4]
                    and vp[0] * vq[0] + vp[1] * vq[1] > 0,
                    "S pair must share direction and differ in speed")
        elif kind == "O":
            require(np == nq and vp[0] * vq[0] + vp[1] * vq[1] < 0,
                    "O pair must share speed and oppose direction")
        else:
            raise ValueError("unknown pair kind")
    return True


def pair_digest(pairs):
    encoded = json.dumps([list(pair) for pair in pairs], separators=(",", ":"))
    return sha256(encoded.encode()).hexdigest()


def hashes(paths):
    require(all(len(p) == FRAMES for p in paths), "expected sixteen frames")
    return dict(
        parent=ordered_hash(paths),
        history=ordered_hash(p[:HISTORY] for p in paths),
        future=ordered_hash(p[HISTORY:] for p in paths),
        targets={str(h): ordered_hash((p[5 + h],) for p in paths)
                 for h in range(1, HORIZON + 1)},
    )


def history_images(paths):
    return v1.images(q for p in paths for q in p[:HISTORY]).reshape(
        len(paths), HISTORY, 1, 64, 64)


def future_images(paths, horizon=HORIZON):
    require(1 <= horizon <= HORIZON, "future horizon")
    return v1.images(q for p in paths for q in p[HISTORY:HISTORY + horizon]).reshape(
        len(paths), horizon, 1, 64, 64)


def training_clips(paths):
    """Only 14 frames are materialized: six history + H1..H8. Never H9/H10."""
    require(all(len(p) == FRAMES for p in paths), "expected sixteen frames")
    return v1.images(q for p in paths for q in p[:TRAIN_FRAMES]).reshape(
        len(paths), TRAIN_FRAMES, 1, 64, 64)


def calibration_views(paths):
    views = [p[4:11] for p in paths]
    require(len({view[1] for view in views}) == 25,
            "calibration needs 25 distinct t=0 frames")
    return views


def pair_noise(n, pairs_s, seed=NOISE_SEED):
    """300/13 unique noise maps generated in S-pair-list order, scattered back."""
    require(len(pairs_s) * 2 == n and n % 2 == 0, "pair noise inventory")
    unit = s723._pair_noise(n, seed)
    require(unit.shape == (n, 1, 1, 64, 64), "unexpected pair noise shape")
    out = torch.zeros((n, 1, 64, 64), dtype=unit.dtype)
    for pair_index, (left, right) in enumerate(pairs_s):
        vector = unit[2 * pair_index, 0]
        out[left] = vector
        out[right] = vector
    return out


def observed_history(paths, pairs_s, seed=NOISE_SEED, scale=NOISE_SCALE):
    clear = history_images(paths)
    noise = pair_noise(len(paths), pairs_s, seed)
    noisy = clear.clone()
    noisy[:, 5] = v710.camera(clear[:, 5], noise * scale)
    diff = noisy[:, 5].double() - clear[:, 5].double()
    stats = dict(
        seed=seed, scale=scale, quantized=True,
        diff_mean=float(diff.mean()),
        diff_rms=float(diff.square().mean().sqrt()),
        observed_mean=float(noisy[:, 5].double().mean()),
        observed_rms=float(noisy[:, 5].double().square().mean().sqrt()),
        clean_mean=float(clear[:, 5].double().mean()),
        clean_rms=float(clear[:, 5].double().square().mean().sqrt()),
        pair_members_share_noise=True,
        generation_order="S_pair_list_scatter_back",
        pairs=len(pairs_s), pixels=int(diff.numel()),
    )
    return clear, noisy, stats


@lru_cache(maxsize=1)
def old_domain_frames():
    frames = set(old733.old_domain_union())
    for split in ("CAL", "EVAL"):
        frames.update(frame_hash(q) for p in old733.fixture_paths(split) for q in p)
    require(len(frames) == EXPECTED_OLD_UNION_WITH_FIXTURES,
            "V7.3.3 old domain plus fixtures inventory")
    return frozenset(frames)


@lru_cache(maxsize=1)
def _old_sequences():
    sequences = []
    for anchor in d723.ANCHORS:
        for p in d723.family(*anchor):
            sequences.append(tuple(frame_hash(q) for q in p))
    for p in v724.fixture_paths():
        seq = d723.history_points(p) + tuple(p[5:13])
        sequences.append(tuple(frame_hash(q) for q in seq))
    for seq in v730.fixture_sequences():
        sequences.append(tuple(frame_hash(q) for q in seq))
    for p in v731.fixture_paths():
        sequences.append(tuple(frame_hash(q) for q in p))
    for split in ("CAL", "EVAL"):
        for p in old733.fixture_paths(split):
            sequences.append(tuple(frame_hash(q) for q in p))
    return tuple(sequences)


@lru_cache(maxsize=1)
def _old_ngrams():
    six, adjacent = set(), set()
    for seq in _old_sequences():
        six.update(tuple(seq[i:i + HISTORY])
                   for i in range(len(seq) - HISTORY + 1))
        adjacent.update((seq[i], seq[i + 1]) for i in range(len(seq) - 1))
    return frozenset(six), frozenset(adjacent)


def _physics_check(path_value):
    (a, b), (u, v) = path_value[:2]
    state = State(*(Fraction(n, 2) for n in (a, b, u - a, v - b)))
    for x, y in path_value[1:]:
        step = advance(state)
        state = step.state
        require(not step.events and (2 * state.x, 2 * state.y) == (x, y),
                "contact or exact-solver disagreement")
    return True


@lru_cache(maxsize=1)
def audit():
    groups = [family(*c) for c in CENTERS]
    rows = sum(groups, [])
    require(len(groups) == EXPECTED_FAMILIES
            and all(len(g) == EXPECTED_PER_FAMILY for g in groups)
            and len(rows) == EXPECTED_ROWS
            and len({p[:HISTORY] for p in rows}) == EXPECTED_ROWS,
            "family or history inventory")
    seen = set()
    for group in groups + [parity()]:
        pts = sorted({q for p in group for q in p})
        images = {frame_hash(q) for q in pts}
        require(len(pts) == len(images) and not images & seen,
                "render collision or cross-group frame overlap")
        require(torch.equal(v1.pixel_position(v1.images(pts)),
                            torch.tensor(pts) / 2), "pixel position mismatch")
        seen.update(images)
    for p in rows + parity():
        _physics_check(p)
    hashes_all = {frame_hash(q) for p in rows for q in p}
    old_frames = old_domain_frames()
    overlap_old = len(hashes_all & old_frames)
    require(len(hashes_all) == EXPECTED_UNIQUE_FRAMES
            and overlap_old == EXPECTED_OLD_FRAME_OVERLAP,
            "frame inventory or old-domain overlap changed")
    ordered = ordered_hash(rows)
    require(ordered == EXPECTED_ORDERED_HASH, "public geometry ordered hash")
    old_six, old_adj = _old_ngrams()
    new_six = set()
    new_adj = set()
    for p in rows:
        seq = tuple(frame_hash(q) for q in p)
        new_six.update(tuple(seq[i:i + HISTORY])
                       for i in range(len(seq) - HISTORY + 1))
        new_adj.update((seq[i], seq[i + 1]) for i in range(len(seq) - 1))
    prefix_six_overlap = sum(
        1 for p in rows
        if tuple(frame_hash(q) for q in p[:HISTORY]) in old_six)
    return dict(
        families=len(groups), rows=len(rows), per_family=EXPECTED_PER_FAMILY,
        unique_histories=len({p[:HISTORY] for p in rows}),
        parity_paths=len(parity()), parity_frames=len({frame_hash(q)
                                                      for p in parity() for q in p}),
        unique_frames=len(hashes_all), ordered_sha256=ordered,
        old_domain_frames=len(old_frames), old_domain_overlap=overlap_old,
        old_six_window_overlap=len(new_six & old_six),
        prefix_six_overlap=prefix_six_overlap,
        old_adjacent_pair_overlap=len(new_adj & old_adj),
        pixel_max_error_m=0.0, physics_step_ok=True,
        family_parity_disjoint=True,
    )


__all__ = [
    "VERSION", "CENTERS", "VELOCITIES", "FRAMES", "HISTORY", "HORIZON",
    "TRAIN_HORIZON", "TRAIN_FRAMES", "SEEDS", "SIZES", "S_PAIRS_LOCAL",
    "O_PAIRS_LOCAL", "NOISE_SEED", "NOISE_SCALE", "EXPECTED_ORDERED_HASH",
    "path", "family", "paths_for", "parity", "parity_pairs",
    "validate_groups", "draw_groups", "velocity_half", "speed_of",
    "direction_of", "pairs_for", "verify_pairs", "pair_digest", "hashes",
    "history_images", "future_images", "training_clips", "calibration_views",
    "pair_noise", "observed_history", "old_domain_frames", "audit",
]
