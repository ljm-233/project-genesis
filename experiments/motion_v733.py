# SPDX-FileCopyrightText: 2026 ljm-233
# SPDX-License-Identifier: AGPL-3.0-only
"""V7.3.3 H5 adaptive memory reconstruction feasibility diagnostic.

Public synthetic fixture, signal extraction, locked nearest-neighbour router
and aggregate decision.  No private archive access or model updates here.
"""
from bisect import bisect_left, bisect_right
from collections import Counter
from functools import lru_cache
from hashlib import sha256
import json
import math
from time import perf_counter

import torch

from experiments import motion_v61_score as readout
from experiments import motion_v723_data as d723
from experiments import motion_v723_score as s723
from experiments import motion_v724 as v724
from experiments import motion_v730 as v730
from experiments import motion_v731 as v731
from experiments import motion_v732 as v732
from experiments import motion_v2_data as v2d
from experiments import two_frame_motion as v1
from experiments.motion_v2_data import frame_hash, ordered_hash, require

VERSION = "genesis-motion-v7.3.3"
BASE = "dacf7f8edb6846913206e33570009d6ed6a49b01"
TARGET_BRANCH = "experiment/motion-v7-3-2"
OLD_V730_VERSION = v731.OLD_V730_VERSION
OLD_V730_BASE = v731.OLD_V730_BASE
OLD_V730_COMMIT = v731.OLD_V730_COMMIT
OLD_V730_PROTOCOL_SHA256 = v731.OLD_V730_PROTOCOL_SHA256
OLD_V730_SUMMARY_SHA256 = v731.OLD_V730_SUMMARY_SHA256
OLD_V730_MANIFEST_SHA256 = v731.OLD_V730_MANIFEST_SHA256
OLD_V730_VERIFICATION_SHA256 = v731.OLD_V730_VERIFICATION_SHA256
OLD_V730_DECISION = v731.OLD_V730_DECISION
OLD_V731_VERSION = "genesis-motion-v7.3.1"
OLD_V731_SUMMARY_SHA256 = (
    "dd810b59d8d2bd2817efd3c4e0c670af75a8e5e9a33256a0a48232a333c93751")
OLD_V732_VERSION = "genesis-motion-v7.3.2"
OLD_V732_COMMIT = "dacf7f8edb6846913206e33570009d6ed6a49b01"
OLD_V732_SUMMARY_SHA256 = (
    "6727d00c9f218c3317839a2c3e3ad713ed4a5e2ff5a2223037ea09704e7c158c")
OLD_V732_VERIFICATION_SHA256 = (
    "3d88a329b5790fe244f454813703bbb10bcfa95cf96bef2df16abe722e06d904")
OLD_V723_VERSION = v731.OLD_V723_VERSION
OLD_V732_F = [117, 138, 103, 196, 118]
OLD_V732_KEEP_REPLAY_UNION = [132, 162, 113, 218, 120]
OLD_V732_HEADROOM_LOWER = [15, 24, 10, 22, 2]

SEEDS = (1, 2, 3, 4, 5)
SPLITS = ("CAL", "EVAL")
DIRECTIONS = ((1, 0), (-1, 0), (0, 1), (0, -1))
ROWS = 256
PAIRS = 128
DIRECTION_PAIRS = 32
HISTORY = 6
HORIZON = 8
H6_INDEX = 5
BATCH = 24
TAIL_BATCH = 16
RADIUS_M = .25
HALF_M = 2
LATENT = 16
HIDDEN = 16
FEATURE_SIDE = 32
ROUTER_ARMS = ("REPLAY", "KEEP", "HALF")
STRATEGIES = ("AUTO", "REPLAY", "KEEP", "HALF")
FEATURE_NAMES = (
    "state_last_ratio", "state_zero_ratio",
    "delta_last_ratio", "delta_first_ratio",
    "h5_peak", "h5_minus_h1_peak",
)
FEATURE_DIM = 6
NEIGHBOR_K = 16
NEIGHBOR_INDEX = NEIGHBOR_K - 1
MIN_DENOM = 1e-12
PATTERN_BITS = {"KEEP": 1, "HALF": 2, "REPLAY": 4}
EXPECTED_OLD_UNION_FRAMES = 6502
EXPECTED_FIXTURE = {
    "CAL": dict(unique_frames=682,
                six_sha256="7fdd2fc34bbac5b87c9adab29068c44f8b9793f4151b88019ddf18e7e5c7bfcc",
                full_sha256="e28923eb816e697d17cb6935380e76b57a0278c23f6b6a46877a419c7fc564c4"),
    "EVAL": dict(unique_frames=981,
                 six_sha256="e7766a4f01242e8056b5d5f0ae6311680584247c11b09154699049185680cf2f",
                 full_sha256="ec5e261ba7ee167ae4ca660c7e9425052919efe4decf5580f510a83d3ebb7dac"),
}
EXPECTED_FRAME_MIN = 4
EXPECTED_FRAME_MAX = 124

CENTERS = ((((24, 8),
   (36, 120),
   (56, 120),
   (100, 120),
   (21, 8),
   (61, 112),
   (93, 120),
   (97, 120),
   (18, 8),
   (26, 8),
   (46, 120),
   (106, 120),
   (15, 8),
   (27, 8),
   (43, 120),
   (95, 120),
   (16, 9),
   (88, 9),
   (92, 9),
   (108, 121),
   (57, 121),
   (61, 121),
   (93, 9),
   (93, 101),
   (26, 9),
   (58, 121),
   (90, 9),
   (102, 9),
   (19, 9),
   (39, 121),
   (91, 9),
   (95, 101)),
  ((20, 8),
   (40, 120),
   (104, 120),
   (108, 120),
   (33, 8),
   (57, 120),
   (65, 120),
   (101, 120),
   (22, 8),
   (34, 8),
   (58, 120),
   (66, 120),
   (23, 8),
   (31, 8),
   (47, 120),
   (55, 120),
   (24, 9),
   (96, 9),
   (100, 9),
   (104, 9),
   (33, 9),
   (53, 121),
   (97, 9),
   (113, 121),
   (62, 121),
   (94, 9),
   (98, 9),
   (102, 121),
   (59, 121),
   (99, 9),
   (99, 121),
   (107, 121)),
  ((8, 44),
   (8, 52),
   (8, 56),
   (8, 96),
   (9, 96),
   (121, 24),
   (121, 88),
   (121, 92),
   (8, 61),
   (8, 93),
   (120, 29),
   (120, 61),
   (9, 93),
   (73, 85),
   (121, 29),
   (121, 77),
   (8, 94),
   (120, 62),
   (120, 74),
   (120, 78),
   (9, 94),
   (121, 26),
   (121, 66),
   (121, 86),
   (8, 51),
   (8, 55),
   (8, 99),
   (120, 63),
   (9, 43),
   (9, 103),
   (121, 63),
   (121, 75)),
  ((8, 48),
   (8, 60),
   (120, 28),
   (120, 32),
   (121, 28),
   (121, 32),
   (121, 68),
   (121, 80),
   (8, 49),
   (8, 65),
   (8, 105),
   (120, 77),
   (9, 61),
   (9, 65),
   (9, 101),
   (9, 105),
   (8, 46),
   (8, 66),
   (120, 26),
   (120, 82),
   (121, 30),
   (121, 34),
   (121, 78),
   (121, 94),
   (8, 47),
   (8, 63),
   (8, 67),
   (72, 91),
   (9, 63),
   (9, 67),
   (121, 35),
   (121, 67))),
 (((24, 10),
   (36, 118),
   (56, 122),
   (108, 122),
   (21, 6),
   (57, 118),
   (61, 122),
   (97, 118),
   (14, 10),
   (38, 118),
   (94, 122),
   (98, 118),
   (15, 6),
   (15, 10),
   (95, 118),
   (107, 122),
   (24, 7),
   (44, 119),
   (88, 7),
   (100, 7),
   (17, 7),
   (61, 107),
   (61, 111),
   (97, 119),
   (18, 7),
   (54, 119),
   (90, 7),
   (102, 119),
   (23, 7),
   (91, 7),
   (95, 111),
   (107, 119)),
  ((20, 10),
   (32, 10),
   (40, 122),
   (104, 118),
   (33, 10),
   (49, 118),
   (53, 122),
   (101, 122),
   (34, 6),
   (42, 118),
   (66, 118),
   (66, 122),
   (35, 6),
   (47, 118),
   (67, 118),
   (99, 118),
   (20, 7),
   (60, 119),
   (96, 7),
   (100, 119),
   (21, 7),
   (49, 119),
   (97, 7),
   (101, 119),
   (34, 7),
   (58, 119),
   (102, 7),
   (114, 119),
   (35, 7),
   (47, 119),
   (67, 119),
   (99, 7)),
  ((6, 40),
   (6, 52),
   (6, 96),
   (10, 96),
   (7, 104),
   (119, 24),
   (119, 68),
   (119, 88),
   (6, 41),
   (10, 105),
   (118, 29),
   (122, 101),
   (7, 41),
   (67, 85),
   (75, 85),
   (119, 29),
   (10, 94),
   (118, 26),
   (122, 26),
   (122, 78),
   (7, 94),
   (119, 62),
   (119, 82),
   (119, 90),
   (6, 47),
   (6, 59),
   (6, 95),
   (118, 63),
   (7, 43),
   (7, 59),
   (7, 103),
   (119, 63)),
  ((6, 48),
   (122, 24),
   (122, 68),
   (122, 104),
   (7, 108),
   (119, 28),
   (119, 32),
   (119, 72),
   (6, 49),
   (6, 61),
   (10, 101),
   (122, 25),
   (7, 61),
   (7, 101),
   (7, 113),
   (119, 93),
   (6, 46),
   (6, 50),
   (6, 102),
   (118, 34),
   (7, 114),
   (119, 34),
   (119, 70),
   (119, 94),
   (6, 107),
   (74, 91),
   (118, 67),
   (122, 35),
   (7, 63),
   (7, 99),
   (71, 91),
   (119, 35))))

RULES = dict(
    version=VERSION,
    base=BASE,
    target_branch=TARGET_BRANCH,
    splits=list(SPLITS),
    directions=[list(d) for d in DIRECTIONS],
    rows=ROWS,
    pairs=PAIRS,
    direction_pairs=DIRECTION_PAIRS,
    history=HISTORY,
    horizon=HORIZON,
    batch=BATCH,
    tail_batch=TAIL_BATCH,
    radius_m=RADIUS_M,
    router_arms=list(ROUTER_ARMS),
    strategies=list(STRATEGIES),
    neighbor_k=NEIGHBOR_K,
    feature_names=list(FEATURE_NAMES),
    min_denom=MIN_DENOM,
    pattern_bits=PATTERN_BITS,
    main_gain=5,
    protection_max_drop=3,
    fixed_better_drop=5,
    safety_repair_min=1,
    headroom_min=5,
    min_seeds=4,
    h8_loss_flag=7,
    readout_rows_per_split=ROWS,
    readout_steps=HORIZON,
    readout_total_per_split=ROWS * HORIZON,
    optimizer_updates=0,
    training_permission=False,
)


def _require(ok, message):
    require(bool(ok), message)


def _split_index(split):
    _require(split in SPLITS, "unknown split")
    return SPLITS.index(split)


def _fixture_paths_range(split, t_start, t_stop):
    si = _split_index(split)
    paths = []
    for di, direction in enumerate(DIRECTIONS):
        for center in CENTERS[si][di]:
            for k in (1, 2):
                paths.append(tuple(
                    (center[0] + t * k * direction[0],
                     center[1] + t * k * direction[1])
                    for t in range(t_start, t_stop)))
    _require(len(paths) == ROWS, "V7.3.3 fixture path inventory")
    return tuple(paths)


@lru_cache(maxsize=2)
def fixture_history_paths(split):
    paths = _fixture_paths_range(split, -5, 1)
    _require(all(len(p) == HISTORY for p in paths),
             "V7.3.3 history path length")
    return paths


@lru_cache(maxsize=2)
def fixture_paths(split):
    paths = _fixture_paths_range(split, -5, 9)
    _require(len(paths) == ROWS and len(set(paths)) == ROWS,
             "V7.3.3 fixture path inventory")
    _require(all(len(p) == 14 for p in paths), "V7.3.3 fixture path length")
    coords = [v for p in paths for q in p for v in q]
    _require(min(coords) == EXPECTED_FRAME_MIN
             and max(coords) == EXPECTED_FRAME_MAX,
             "V7.3.3 fixture coordinate bounds")
    return paths


@lru_cache(maxsize=2)
def fixture_history_images(split):
    paths = fixture_history_paths(split)
    images = v1.images([q for p in paths for q in p]).reshape(
        ROWS, HISTORY, 1, 64, 64)
    _require(bool(torch.isfinite(images).all())
             and float(images.min()) >= 0 and float(images.max()) <= 1,
             "V7.3.3 history render range")
    return images


@lru_cache(maxsize=2)
def fixture_future_images(split):
    paths = fixture_paths(split)
    images = v1.images([q for p in paths for q in p[HISTORY:]]).reshape(
        ROWS, HORIZON, 1, 64, 64)
    _require(bool(torch.isfinite(images).all())
             and float(images.min()) >= 0 and float(images.max()) <= 1,
             "V7.3.3 future render range")
    return images


@lru_cache(maxsize=2)
def fixture_images(split):
    # Render all 14 frames in the authored order, as the public audit baseline.
    paths = fixture_paths(split)
    images = v1.images([q for p in paths for q in p]).reshape(
        ROWS, 14, 1, 64, 64)
    _require(bool(torch.isfinite(images).all())
             and float(images.min()) >= 0 and float(images.max()) <= 1,
             "V7.3.3 fixture render range")
    return images


@lru_cache(maxsize=1)
def old_domain_union():
    """Union of the specified public old-domain frame hashes (6,502 images)."""
    v723 = v724._old_domain_hashes()
    v724_frames = {
        frame_hash(q)
        for p in v724.fixture_paths()
        for q in d723.history_points(p) + tuple(p[5:13])
    }
    v730_frames = {
        frame_hash(q) for s in v730.fixture_sequences() for q in s
    }
    v731_frames = {
        frame_hash(q) for p in v731.fixture_paths() for q in p
    }
    _require(len(v723) == 3080 and len(v724_frames) == 345
             and len(v730_frames) == 1084 and len(v731_frames) == 1993,
             "V7.3.3 old public inventory changed")
    union = frozenset(v723 | v724_frames | v730_frames | v731_frames)
    _require(len(union) == EXPECTED_OLD_UNION_FRAMES,
             "V7.3.3 old public union size changed")
    return union


def _phase_of(center):
    return (center[0] % 4, center[1] % 4)


def _translation_classes(split):
    si = _split_index(split)
    classes = Counter()
    for di, direction in enumerate(DIRECTIONS):
        for center in CENTERS[si][di]:
            phase = _phase_of(center)
            for k in (1, 2):
                classes[(di, k, phase)] += 1
    return classes


def _quadrant(center):
    return (0 if center[0] < 64 else 1, 0 if center[1] < 64 else 1)


def fixture_distribution(split):
    si = _split_index(split)
    per_direction = {}
    for di, direction in enumerate(DIRECTIONS):
        centers = CENTERS[si][di]
        phases = Counter(_phase_of(c) for c in centers)
        horizontal = direction[1] == 0
        part = Counter((c[1] % 4 if horizontal else c[0] % 4)
                       for c in centers)
        quads = Counter(str(_quadrant(c)[0]) + str(_quadrant(c)[1])
                        for c in centers)
        walls = Counter(min(c[0], c[1], 128 - c[0], 128 - c[1])
                        for c in centers)
        wall_values = sorted(min(c[0], c[1], 128 - c[0], 128 - c[1])
                             for c in centers)
        _require(len(phases) == 8 and set(phases.values()) == {4},
                 "V7.3.3 phase inventory changed")
        _require(set(part) == ({0, 1} if si == 0 else {2, 3})
                 and set(part.values()) == {16},
                 "V7.3.3 phase partition changed")
        per_direction[str(di)] = dict(
            direction=list(direction),
            phase_counts={f"{k[0]},{k[1]}": v
                          for k, v in sorted(phases.items())},
            partition_key="y_mod_4" if horizontal else "x_mod_4",
            partition_counts={str(k): v for k, v in sorted(part.items())},
            quadrant_counts=dict(sorted(quads.items())),
            wall_distance_grid_units=dict(
                counts={str(k): v for k, v in sorted(walls.items())},
                min=min(wall_values), max=max(wall_values),
                mean=sum(wall_values) / len(wall_values),
                median=wall_values[len(wall_values) // 2]),
        )
    classes = _translation_classes(split)
    per_direction["translation_classes"] = {
        "count": len(classes),
        "size_min": min(classes.values()),
        "size_max": max(classes.values()),
    }
    return dict(split=split, directions=per_direction)


@lru_cache(maxsize=2)
def fixture_audit(split):
    si = _split_index(split)
    paths = fixture_paths(split)
    images = fixture_images(split)
    hist = fixture_history_images(split)
    fut = fixture_future_images(split)
    _require(torch.equal(images[:, :HISTORY], hist)
             and torch.equal(images[:, HISTORY:], fut),
             "history/future render split mismatch")
    six_hash = ordered_hash(p[:HISTORY] for p in paths)
    full_hash = ordered_hash(paths)
    expected = EXPECTED_FIXTURE[split]
    _require(six_hash == expected["six_sha256"], "V7.3.3 six-frame hash")
    _require(full_hash == expected["full_sha256"], "V7.3.3 full hash")
    frames = {frame_hash(q) for p in paths for q in p}
    _require(len(frames) == expected["unique_frames"],
             "V7.3.3 distinct frame count")
    for i in range(PAIRS):
        slow, fast = paths[2 * i], paths[2 * i + 1]
        _require(slow[5] == fast[5], "S pair last centre mismatch")
        _require(torch.equal(images[2 * i, 5], images[2 * i + 1, 5]),
                 "S pair last pixels mismatch")
        _require(not torch.equal(images[2 * i, 4], images[2 * i + 1, 4]),
                 "S pair penultimate pixels identical")
        vs = (slow[5][0] - slow[4][0], slow[5][1] - slow[4][1])
        vf = (fast[5][0] - fast[4][0], fast[5][1] - fast[4][1])
        _require(vs[0] ** 2 + vs[1] ** 2 == 1
                 and vf[0] ** 2 + vf[1] ** 2 == 4
                 and vf[0] == 2 * vs[0] and vf[1] == 2 * vs[1],
                 "S pair speed/direction mismatch")
    other = "EVAL" if split == "CAL" else "CAL"
    other_paths = fixture_paths(other)
    other_frames = {frame_hash(q) for p in other_paths for q in p}
    old = old_domain_union()
    overlap_cross = len(frames & other_frames)
    overlap_old = len(frames & old)
    _require(overlap_cross == 0 and overlap_old == 0,
             "V7.3.3 frame isolation violated")
    _require({tuple(p) for p in paths}.isdisjoint({tuple(p) for p in other_paths}),
             "V7.3.3 trajectory isolation violated")
    classes = _translation_classes(split)
    other_classes = _translation_classes(other)
    _require(len(classes) == 64 and len(other_classes) == 64,
             "translation class inventory")
    overlap_classes = len(set(classes) & set(other_classes))
    _require(overlap_classes == 0
             and all(v == 4 for v in classes.values()),
             "translation classes overlap or size changed")
    return dict(
        split=split, rows=ROWS, pairs=PAIRS,
        unique_frames=len(frames), six_sha256=six_hash,
        full_sha256=full_hash,
        coordinate_min=min(v for p in paths for q in p for v in q),
        coordinate_max=max(v for p in paths for q in p for v in q),
        pairs_S=PAIRS,
        old_union_frames=len(old), overlap_old_union=overlap_old,
        other_split=other, overlap_other_split=overlap_cross,
        translation_classes=len(classes),
        translation_class_overlap_other_split=overlap_classes,
        distribution=fixture_distribution(split),
    )


def make_base(split):
    paths = fixture_paths(split)
    n = len(paths)
    center = torch.tensor([p[5] for p in paths], dtype=torch.double) / HALF_M
    prev = torch.tensor([p[4] for p in paths], dtype=torch.double) / HALF_M
    velocity = center - prev
    speed = velocity.norm(dim=1)
    _require(bool(((speed == .5) | (speed == 1.)).all()), "base speed")
    targets = [
        torch.tensor([p[5 + h] for p in paths], dtype=torch.double) / HALF_M
        for h in range(1, HORIZON + 1)
    ]
    for h in range(HORIZON):
        _require(torch.equal(targets[h], center + (h + 1) * velocity),
                 "analytic target mismatch")
    pairs_S = [(2 * i, 2 * i + 1) for i in range(PAIRS)]
    _require(all(speed[2 * i] == .5 and speed[2 * i + 1] == 1.
                 for i in range(PAIRS)),
             "S pair speed order")
    direction_idx = [i // 64 for i in range(n)]
    quadrants = [str(_quadrant(p[5])[0]) + str(_quadrant(p[5])[1])
                 for p in paths]
    return dict(
        split=split, paths=paths, n=n, center=center, velocity=velocity,
        speed=speed, slow=speed == .5, targets=targets,
        pairs_S=pairs_S, direction_idx=direction_idx, quadrants=quadrants,
    )


def verify_baselines(split):
    base = make_base(split)
    images = fixture_images(split)
    return v732.verify_baselines(base, images)


# ---------------------------------------------------------------------------
# Signals and router


def _readout_peak(z, probe, energy):
    _require(z.ndim == 4 and z.shape[1:] == (LATENT, FEATURE_SIDE, FEATURE_SIDE),
             "peak latent shape")
    xy, flags = readout.decode(z, probe, energy)
    _require(not bool(flags["latent_bad"].any()), "latent_bad")
    _require(not bool(flags["reject_score_nonfinite"].any()),
             "nonfinite score")
    peak = flags["peak"]
    _require(bool(torch.isfinite(peak).all()), "nonfinite peak")
    # xy coordinates are intentionally unused; legal rejections keep finite peak.
    return peak.double()


def signals(prefix, probe, energy):
    """Six H5 features exactly from Appendix B; CPU float64 output."""
    _require(isinstance(prefix, dict)
             and prefix["states"].ndim == 5
             and prefix["states"].shape[1:] == (5, HIDDEN, FEATURE_SIDE, FEATURE_SIDE)
             and prefix["deltas"].shape == prefix["states"].shape
             and prefix["preds"].shape == prefix["states"].shape,
             "prefix shape")
    _require(bool(torch.isfinite(prefix["states"]).all())
             and bool(torch.isfinite(prefix["deltas"]).all())
             and bool(torch.isfinite(prefix["preds"]).all()),
             "nonfinite prefix")
    def rms(t):
        return t.double().flatten(1).square().mean(1).sqrt()
    def ratio(a, b):
        return a / b.clamp_min(MIN_DENOM)
    m = prefix["states"]
    d = prefix["deltas"]
    z = prefix["preds"]
    p = _readout_peak(z[:, 4], probe, energy)
    p1 = _readout_peak(z[:, 0], probe, energy)
    out = torch.stack([
        ratio(rms(m[:, 4] - m[:, 3]), rms(m[:, 3])),
        ratio(rms(m[:, 4]), rms(m[:, 0])),
        ratio(rms(d[:, 4] - d[:, 3]), rms(d[:, 3])),
        ratio(rms(d[:, 4]), rms(d[:, 0])),
        p, p - p1,
    ], 1)
    _require(bool(torch.isfinite(out).all()), "nonfinite H5 features")
    return out.cpu()


def midrank2(x, ordered):
    return bisect_left(ordered, x) + bisect_right(ordered, x)


def _validate_features(features, rows=ROWS, dim=FEATURE_DIM):
    _require(isinstance(features, (list, tuple)) and len(features) == rows,
             "feature row count")
    out = []
    for row in features:
        _require(isinstance(row, (list, tuple)) and len(row) == dim,
                 "feature dimension")
        vals = []
        for value in row:
            _require(isinstance(value, (int, float)) and not isinstance(value, bool)
                     and math.isfinite(float(value)), "nonfinite feature")
            vals.append(float(value))
        out.append(vals)
    return out


def _validate_hits(hits, rows=ROWS):
    _require(isinstance(hits, (list, tuple)) and len(hits) == rows,
             "hit label rows")
    out = []
    for row in hits:
        _require(isinstance(row, (list, tuple)) and len(row) == len(ROUTER_ARMS),
                 "hit label columns")
        vals = []
        for value in row:
            _require(type(value) is int and value in (0, 1), "hit label value")
            vals.append(int(value))
        out.append(vals)
    return out


def _build_table_core(features, hits, feature_indices):
    indices = tuple(int(i) for i in feature_indices)
    _require(len(indices) == len(set(indices))
             and all(0 <= i < FEATURE_DIM for i in indices),
             "feature indices")
    selected = [[row[i] for i in indices] for row in features]
    cols = tuple(tuple(sorted(col)) for col in zip(*selected))
    def ranks(x):
        return tuple(midrank2(x[j], cols[j]) for j in range(len(indices)))
    bank = tuple((ranks(row), tuple(y)) for row, y in zip(selected, hits))
    return dict(
        feature_indices=list(indices),
        columns=[list(c) for c in cols],
        bank=[[list(r), list(y)] for r, y in bank],
    )


def build_seed_tables(seed, features, hits):
    features = _validate_features(features)
    hits = _validate_hits(hits)
    tables = {
        "full": _build_table_core(features, hits, range(FEATURE_DIM)),
        "ablation_01": _build_table_core(features, hits, (0, 1)),
        "ablation_23": _build_table_core(features, hits, (2, 3)),
        "ablation_45": _build_table_core(features, hits, (4, 5)),
    }
    counts = [sum(row[i] for row in hits) for i in range(len(ROUTER_ARMS))]
    best = max(range(len(ROUTER_ARMS)),
               key=lambda i: (counts[i], -i))
    artifact = dict(
        seed=str(seed),
        feature_type="float64",
        feature_names=list(FEATURE_NAMES),
        arm_order=list(ROUTER_ARMS),
        row_count=ROWS,
        features=features,
        hits=hits,
        tables=tables,
        cal_h8_arm_hits={arm: counts[i] for i, arm in enumerate(ROUTER_ARMS)},
        cal_fixed_arm=ROUTER_ARMS[best],
    )
    artifact["table_digests"] = table_digests(artifact)
    artifact["digest"] = calibration_digest(artifact)
    return artifact


def table_digests(artifact):
    payload = dict(
        seed=str(artifact["seed"]),
        feature_type=artifact["feature_type"],
        feature_names=artifact["feature_names"],
        arm_order=artifact["arm_order"],
        row_count=artifact["row_count"],
        features=artifact["features"],
        hits=artifact["hits"],
        tables=artifact["tables"],
        cal_h8_arm_hits=artifact["cal_h8_arm_hits"],
        cal_fixed_arm=artifact["cal_fixed_arm"],
    )
    # Digest is over canonical serialization of the full locked table artifact.
    return sha256(json.dumps(payload, sort_keys=True, separators=(",", ":"),
                             allow_nan=False).encode()).hexdigest()


def calibration_digest(artifact):
    return table_digests(artifact)


def _validate_table_structure(table):
    _require(isinstance(table, dict)
             and set(table) == {"feature_indices", "columns", "bank"},
             "table object keys")
    indices = table["feature_indices"]
    cols = table["columns"]
    bank = table["bank"]
    _require(isinstance(indices, list) and indices
             and len(indices) == len(set(indices))
             and all(type(i) is int and 0 <= i < FEATURE_DIM for i in indices),
             "table feature indices")
    _require(isinstance(cols, list) and len(cols) == len(indices)
             and all(isinstance(col, list) and len(col) == ROWS
                     and all(isinstance(v, (int, float))
                             and not isinstance(v, bool) and math.isfinite(v)
                             for v in col) for col in cols),
             "table columns")
    _require(isinstance(bank, list) and len(bank) == ROWS,
             "table bank rows")
    for row in bank:
        _require(isinstance(row, list) and len(row) == 2
                 and isinstance(row[0], list)
                 and len(row[0]) == len(indices)
                 and all(type(v) is int for v in row[0])
                 and isinstance(row[1], list)
                 and len(row[1]) == len(ROUTER_ARMS)
                 and all(type(v) is int and v in (0, 1) for v in row[1]),
                 "table bank entry")
    return True


def validate_table(artifact_or_table):
    _require(isinstance(artifact_or_table, dict), "table object")
    if "tables" in artifact_or_table:
        _require(isinstance(artifact_or_table.get("digest"), str)
                 and len(artifact_or_table["digest"]) == 64,
                 "missing calibration digest")
        _require(isinstance(artifact_or_table.get("tables"), dict)
                 and set(artifact_or_table["tables"])
                 == {"full", "ablation_01", "ablation_23", "ablation_45"},
                 "calibration tables inventory")
        for table in artifact_or_table["tables"].values():
            _validate_table_structure(table)
        _require(table_digests(artifact_or_table) == artifact_or_table["digest"],
                 "calibration table digest mismatch")
    else:
        _validate_table_structure(artifact_or_table)
    return True


def _query_distances(table, x):
    _require(isinstance(x, (list, tuple)) and len(x) == FEATURE_DIM,
             "query dimension")
    _require(all(isinstance(v, (int, float)) and not isinstance(v, bool)
                 and math.isfinite(float(v)) for v in x), "query finite")
    indices = table["feature_indices"]
    cols = table["columns"]
    _require(len(indices) == len(cols), "table columns")
    q = tuple(midrank2(float(x[i]), col) for i, col in zip(indices, cols))
    _require(len(table["bank"]) == ROWS, "table bank rows")
    ds = []
    for r, _ in table["bank"]:
        _require(len(r) == len(q), "bank rank dimension")
        ds.append(sum((a - b) ** 2 for a, b in zip(q, r)))
    return q, ds


def query_router(table, x):
    """One row six numbers + one locked CAL table only; returns action/scores."""
    q, ds = _query_distances(table, x)
    _require(len(ds) == ROWS, "router row count")
    ordered = sorted(ds)
    cutoff = ordered[NEIGHBOR_INDEX]
    selected = [tuple(y) for d, (_, y) in zip(ds, table["bank"])
                if d <= cutoff]
    _require(selected, "empty neighbourhood")
    wins = [sum(y[i] for y in selected) for i in range(len(ROUTER_ARMS))]
    best_score = max(wins)
    tie_count = sum(1 for value in wins if value == best_score)
    best = max(range(len(ROUTER_ARMS)), key=lambda i: (wins[i], -i))
    return dict(
        action=ROUTER_ARMS[best],
        wins=wins,
        arm_order=list(ROUTER_ARMS),
        neighbor_count=len(selected),
        cutoff=cutoff,
        query_ranks=list(q),
        tie_count=tie_count,
        score_tied=bool(tie_count > 1),
    )


def nearest_keep_rate(table, x):
    """1-neighbourhood KEEP hit rate; all ties at min distance averaged."""
    _, ds = _query_distances(table, x)
    minimum = min(ds)
    ys = [tuple(y) for d, (_, y) in zip(ds, table["bank"]) if d == minimum]
    keep_index = ROUTER_ARMS.index("KEEP")
    rate = sum(y[keep_index] for y in ys) / len(ys)
    return dict(keep_rate=rate, min_distance=minimum, tie_count=len(ys))


def decide_row(tables, x):
    result = {"features": [float(v) for v in x]}
    for name, table in (("full", tables["full"]),
                        ("ablation_01", tables["ablation_01"]),
                        ("ablation_23", tables["ablation_23"]),
                        ("ablation_45", tables["ablation_45"])):
        query = query_router(table, x)
        key = "AUTO" if name == "full" else name
        result[key] = query["action"]
        if name == "full":
            result.update(
                wins=query["wins"],
                arm_order=query["arm_order"],
                neighbor_count=query["neighbor_count"],
                cutoff=query["cutoff"],
                query_ranks=query["query_ranks"],
                tie_count=query["tie_count"],
                score_tied=query["score_tied"],
            )
    return result


def decide_actions_for_features(features, calibration_artifact):
    _require(isinstance(features, (list, tuple)) and len(features) > 0,
             "query row inventory")
    features = _validate_features(features, rows=len(features))
    validate_table(calibration_artifact)
    rows = [decide_row(calibration_artifact["tables"], row)
            for row in features]
    return rows


# ---------------------------------------------------------------------------
# Encoding, calibration, action consistency and evaluation arrays


def _validate_frozen(model, probe):
    require(not model.training
            and not any(p.requires_grad for p in model.parameters()),
            "freeze model")
    require(all(torch.isfinite(p).all() for p in model.parameters()),
            "nonfinite model")
    require(all(torch.isfinite(t).all() for t in probe), "nonfinite probe")


@torch.inference_mode()
def encode_slices(model, frames, device, batch_size=BATCH):
    """Encode [n,T,1,64,64] with fixed per-time batch shapes; CPU output."""
    frames = frames.detach().cpu()
    _require(frames.ndim == 5 and frames.shape[2:] == (1, 64, 64),
             "frame tensor shape")
    _require(frames.shape[1] in (HISTORY, HORIZON, 14),
             "frame step count")
    n, steps = frames.shape[:2]
    chunks = []
    for start in range(0, n, batch_size):
        end = min(start + batch_size, n)
        per_time = []
        for t in range(steps):
            x = frames[start:end, t].to(device)
            _require(bool(torch.isfinite(x).all()) and float(x.min()) >= 0
                     and float(x.max()) <= 1, "bad frame input")
            z = model.encode_frame(x)
            _require(z.shape[1:] == (LATENT, FEATURE_SIDE, FEATURE_SIDE)
                     and bool(torch.isfinite(z).all()), "bad frame encoding")
            per_time.append(z.detach().cpu())
        chunks.append(torch.stack(per_time, 1))
    out = torch.cat(chunks, 0)
    _require(out.shape[:2] == (n, steps), "encoded shape")
    return out


def encode_history(model, images, device, batch_size=BATCH):
    _require(images.ndim == 5 and images.shape[1:] == (HISTORY, 1, 64, 64),
             "history image shape")
    return encode_slices(model, images, device, batch_size)


def encode_future(model, images, device, batch_size=BATCH):
    _require(images.ndim == 5 and images.shape[1:] == (HORIZON, 1, 64, 64),
             "future image shape")
    return encode_slices(model, images, device, batch_size)


@torch.inference_mode()
def calibrate_seed(seed, model, probe, base_cal, history_images_cal, device,
                   batch_size=BATCH):
    """Build one seed's locked CAL router artifact; CAL only, zero updates."""
    _validate_frozen(model, probe)
    _require(base_cal.get("split") == "CAL", "calibration split must be CAL")
    _require(history_images_cal.shape[:2] == (ROWS, HISTORY),
             "calibration history shape")
    enc = encode_history(model, history_images_cal, device, batch_size)
    energy = readout.template_energy(probe)
    features_rows = []
    hits_rows = [[0] * len(ROUTER_ARMS) for _ in range(ROWS)]
    for start in range(0, ROWS, batch_size):
        end = min(start + batch_size, ROWS)
        enc_b = enc[start:end].to(device)
        prefix = v732.prefix_rollout(model, enc_b)
        features_rows.extend(signals(prefix, probe, energy).tolist())
        buffer = torch.stack(
            [enc_b[:, 5]] + [prefix["preds"][:, i] for i in range(5)], 1)
        z5 = buffer[:, -1]
        target = base_cal["targets"][7][start:end].double()
        for arm_idx, arm in enumerate(ROUTER_ARMS):
            m5 = v732.arm_m5(model, arm, prefix, buffer)
            suffix = v732.arm_suffix(model, z5, m5)
            xy, _ = v732._decode_z(suffix["preds"][:, 2], probe, energy)
            valid = torch.isfinite(xy).all(-1)
            hit = valid & ((xy - target).norm(dim=-1) <= RADIUS_M)
            for offset in range(end - start):
                hits_rows[start + offset][arm_idx] = int(hit[offset].item())
    artifact = build_seed_tables(seed, features_rows, hits_rows)
    return artifact


def calibration_summary_seed(artifact):
    validate_table(artifact)
    return dict(
        seed=int(artifact["seed"]),
        table_digest=artifact["digest"],
        table_digests=artifact["table_digests"],
        cal_h8_arm_hits=artifact["cal_h8_arm_hits"],
        cal_fixed_arm=artifact["cal_fixed_arm"],
        row_count=artifact["row_count"],
        feature_type=artifact["feature_type"],
        feature_names=artifact["feature_names"],
        arm_order=artifact["arm_order"],
    )


@torch.inference_mode()
def decide_seed_features(model, probe, history_images_eval, artifact, device,
                         batch_size=BATCH):
    """EVAL decision pass: history-only model calls, no targets/suffixes."""
    _validate_frozen(model, probe)
    validate_table(artifact)
    _require(history_images_eval.shape[:2] == (ROWS, HISTORY),
             "decision history shape")
    enc = encode_history(model, history_images_eval, device, batch_size)
    energy = readout.template_energy(probe)
    rows = []
    for start in range(0, ROWS, batch_size):
        end = min(start + batch_size, ROWS)
        enc_b = enc[start:end].to(device)
        prefix = v732.prefix_rollout(model, enc_b)
        features = signals(prefix, probe, energy).tolist()
        for feat in features:
            rows.append(decide_row(artifact["tables"], feat))
    _require(len(rows) == ROWS, "decision row count")
    return rows, enc


def _check_expected_row(computed, expected, row_idx):
    for key in ("AUTO", "ablation_01", "ablation_23", "ablation_45",
                "wins", "neighbor_count", "cutoff", "query_ranks",
                "tie_count", "score_tied"):
        _require(key in expected, f"expected action field missing {key}")
        _require(computed[key] == expected[key],
                 f"action mismatch row {row_idx} field {key}")
    _require(computed["features"] == expected.get("features"),
             f"feature mismatch row {row_idx}")


@torch.inference_mode()
def action_check_seed(model, probe, history_images_eval, artifact,
                      expected_actions, device, batch_size=BATCH):
    """Recompute EVAL prefix/actions without targets or branch execution."""
    _validate_frozen(model, probe)
    validate_table(artifact)
    rows, _ = decide_seed_features(
        model, probe, history_images_eval, artifact, device, batch_size)
    _require(len(expected_actions) == ROWS, "expected action rows")
    for idx, (computed, expected) in enumerate(zip(rows, expected_actions)):
        _check_expected_row(computed, expected, idx)
    return dict(rows=ROWS, checked=True,
                action_counts=_action_counts(rows))


def _action_counts(rows, key="AUTO"):
    counts = {arm: 0 for arm in ROUTER_ARMS}
    for row in rows:
        action = row[key]
        _require(action in counts, f"unknown action {action}")
        counts[action] += 1
    return counts


def _empty_array_acc(steps):
    return dict(
        xy=[], valid=[], hits=[],
        reject={k: [] for k in s723.REJECT_KEYS},
    )


def _append_array_acc(acc, arr):
    acc["xy"].append(arr["xy"])
    acc["valid"].append(arr["valid"])
    acc["hits"].append(arr["hits"])
    for key in s723.REJECT_KEYS:
        acc["reject"][key].append(arr["reject"][key])


def _concat_array_acc(acc):
    return dict(
        xy=torch.cat(acc["xy"], 0),
        valid=torch.cat(acc["valid"], 0),
        hits=torch.cat(acc["hits"], 0),
        reject={k: torch.cat(acc["reject"][k], 0)
                for k in s723.REJECT_KEYS},
    )


def _arrays_equal(left, right):
    if not (torch.equal(left["valid"], right["valid"])
            and torch.equal(left["hits"], right["hits"])
            and all(torch.equal(left["reject"][k], right["reject"][k])
                    for k in s723.REJECT_KEYS)):
        return False
    both = left["valid"] & right["valid"]
    return not bool(both.any()) or torch.equal(left["xy"][both], right["xy"][both])


def _select_rows(arrays, indices):
    idx = torch.as_tensor(indices, dtype=torch.long)
    return dict(
        xy=arrays["xy"][idx],
        valid=arrays["valid"][idx],
        hits=arrays["hits"][idx],
        reject={k: arrays["reject"][k][idx] for k in s723.REJECT_KEYS},
    )


def _selected_arm_tensors(arm_suffixes, actions, key, batch_size):
    out = {}
    for field in ("preds", "deltas", "states"):
        out[field] = torch.stack(
            [arm_suffixes[a][field][i] for i, a in enumerate(actions)], 0)
    _require(out["preds"].shape[0] == batch_size, "selected suffix batch")
    return out


@torch.inference_mode()
def evaluate_seed(model, probe, base_eval, history_images_eval, artifact,
                  expected_actions, device, batch_size=BATCH):
    """Second pass: recompute prefix/actions, run three arms, RESTORE and
    independent selected-suffix validation.  Future truth is not an input."""
    _validate_frozen(model, probe)
    validate_table(artifact)
    _require(base_eval.get("split") == "EVAL", "evaluation split must be EVAL")
    expected_actions = list(expected_actions)
    _require(len(expected_actions) == ROWS, "expected action rows")
    if device == "cuda":
        torch.cuda.synchronize()
    encode_start = perf_counter()
    enc = encode_history(model, history_images_eval, device, batch_size)
    if device == "cuda":
        torch.cuda.synchronize()
    encode_wall = perf_counter() - encode_start
    energy = readout.template_energy(probe)
    arm_acc = {arm: _empty_array_acc(3) for arm in ROUTER_ARMS}
    auto_acc = _empty_array_acc(3)
    h5_acc = _empty_array_acc(1)
    restore_wall = 0.0
    independent_wall = 0.0
    restore_batches = 0
    independent_batches = 0
    checks = dict(action_replayed=False, restore_equal_keep=True,
                  restore_max_abs=0.0, independent_suffix_equal=False,
                  independent_suffix_max_abs=0.0)
    for start in range(0, ROWS, batch_size):
        end = min(start + batch_size, ROWS)
        enc_b = enc[start:end].to(device)
        prefix = v732.prefix_rollout(model, enc_b)
        feat_b = signals(prefix, probe, energy).tolist()
        computed_rows = [decide_row(artifact["tables"], f) for f in feat_b]
        for local, computed in enumerate(computed_rows):
            _check_expected_row(computed, expected_actions[start + local],
                                start + local)
        buffer = torch.stack(
            [enc_b[:, 5]] + [prefix["preds"][:, i] for i in range(5)], 1)
        z5 = buffer[:, -1]
        m5s = {arm: v732.arm_m5(model, arm, prefix, buffer)
               for arm in ROUTER_ARMS}
        suffix = {arm: v732.arm_suffix(model, z5, m5s[arm])
                  for arm in ROUTER_ARMS}
        decoded = {}
        for arm in ROUTER_ARMS:
            decoded[arm] = v732._decode_batch(
                base_eval, start, end, probe, energy,
                suffix[arm]["preds"], offset=H6_INDEX)
            _append_array_acc(arm_acc[arm], decoded[arm])
        # RESTORE programmatic control.
        if device == "cuda":
            torch.cuda.synchronize()
        segment_start = perf_counter()
        restore_m5 = v732.arm_m5(model, "RESTORE", prefix, buffer)
        restore_suffix = v732.arm_suffix(model, z5, restore_m5)
        same = (torch.equal(suffix["KEEP"]["preds"], restore_suffix["preds"])
                and torch.equal(suffix["KEEP"]["deltas"], restore_suffix["deltas"])
                and torch.equal(suffix["KEEP"]["states"], restore_suffix["states"]))
        restore_decoded = v732._decode_batch(
            base_eval, start, end, probe, energy,
            restore_suffix["preds"], offset=H6_INDEX)
        if device == "cuda":
            torch.cuda.synchronize()
        restore_wall += perf_counter() - segment_start
        restore_batches += 1
        if not same or not _arrays_equal(decoded["KEEP"], restore_decoded):
            checks["restore_equal_keep"] = False
            _require(False, f"RESTORE mismatch seed={artifact['seed']}")
        # Locked action selects the complete three-step suffix.
        actions = [expected_actions[start + i]["AUTO"] for i in range(end - start)]
        assembled = _selected_arm_tensors(suffix, actions, "AUTO", end - start)
        selected_m5 = torch.stack(
            [m5s[a][i] for i, a in enumerate(actions)], 0)
        if device == "cuda":
            torch.cuda.synchronize()
        segment_start = perf_counter()
        independent = v732.arm_suffix(model, z5, selected_m5)
        ind_same = (torch.equal(assembled["preds"], independent["preds"])
                    and torch.equal(assembled["deltas"], independent["deltas"])
                    and torch.equal(assembled["states"], independent["states"]))
        independent_decoded = v732._decode_batch(
            base_eval, start, end, probe, energy,
            independent["preds"], offset=H6_INDEX)
        if device == "cuda":
            torch.cuda.synchronize()
        independent_wall += perf_counter() - segment_start
        independent_batches += 1
        # Assemble AUTO decoded arrays from the precomputed three arms.
        auto_decoded = {}
        for field in ("xy", "valid", "hits"):
            ref = decoded[ROUTER_ARMS[0]][field]
            parts = [decoded[a][field][i] for i, a in enumerate(actions)]
            auto_decoded[field] = torch.stack(parts, 0)
        auto_decoded["reject"] = {}
        for key in s723.REJECT_KEYS:
            parts = [decoded[a]["reject"][key][i]
                     for i, a in enumerate(actions)]
            auto_decoded["reject"][key] = torch.stack(parts, 0)
        if not ind_same or not _arrays_equal(auto_decoded, independent_decoded):
            checks["independent_suffix_equal"] = False
            _require(False, f"independent suffix mismatch seed={artifact['seed']}")
        _append_array_acc(auto_acc, auto_decoded)
        # H5 common prefix readout (z5, target H5).
        h5_dec = v732._decode_batch(
            base_eval, start, end, probe, energy,
            prefix["preds"][:, 4:5], offset=4)
        _append_array_acc(h5_acc, h5_dec)
    checks["action_replayed"] = True
    checks["restore_equal_keep"] = True
    checks["restore_max_abs"] = 0.0
    checks["independent_suffix_equal"] = True
    checks["independent_suffix_max_abs"] = 0.0
    return dict(
        arms={arm: _concat_array_acc(arm_acc[arm]) for arm in ROUTER_ARMS},
        auto=_concat_array_acc(auto_acc),
        h5=_concat_array_acc(h5_acc),
        checks=checks,
        cost=dict(encode_wall_s=encode_wall,
                  restore_wall_s=restore_wall,
                  independent_wall_s=independent_wall,
                  restore_batches=restore_batches,
                  independent_batches=independent_batches),
    )


@torch.inference_mode()
def true_readout_seed(model, probe, base, future_images, device,
                      batch_size=BATCH):
    """Offline true-frame readout H1-H8; encode future frames only."""
    _validate_frozen(model, probe)
    _require(future_images.shape[:2] == (ROWS, HORIZON),
             "true readout future shape")
    enc = encode_future(model, future_images, device, batch_size)
    energy = readout.template_energy(probe)
    acc = _empty_array_acc(HORIZON)
    for start in range(0, ROWS, batch_size):
        end = min(start + batch_size, ROWS)
        preds = enc[start:end].to(device)
        arr = v732._decode_batch(base, start, end, probe, energy,
                                 preds, offset=0)
        _append_array_acc(acc, arr)
    arrays = _concat_array_acc(acc)
    return dict(arrays=arrays, summary=readout_summary(arrays))


def readout_summary(arrays):
    valid = arrays["valid"]
    hits = arrays["hits"]
    total = int(valid.numel())
    v = int(valid.sum())
    h = int(hits.sum())
    steps = {}
    for idx in range(HORIZON):
        step_valid = valid[:, idx]
        step_hits = hits[:, idx]
        steps[str(idx + 1)] = dict(
            n=ROWS,
            valid=int(step_valid.sum()),
            hits=int(step_hits.sum()),
            rejections={k: int(arrays["reject"][k][:, idx].sum())
                        for k in s723.REJECT_KEYS},
        )
    all_valid = bool(valid.all())
    all_hit = bool(hits.all())
    return dict(total=total, valid=v, hits=h,
                all_valid=all_valid, all_hit=all_hit,
                ok=bool(all_valid and all_hit), steps=steps)


# ---------------------------------------------------------------------------
# Metrics, patterns, comparisons, risk and utility decision


def _single_counts(arrays, step_idx, mask):
    n = int(mask.sum())
    valid = arrays["valid"][mask, step_idx]
    hits = arrays["hits"][mask, step_idx]
    return dict(
        n=n, valid=int(valid.sum()),
        missing=int(n - int(valid.sum())),
        hits=int(hits.sum()),
        hit_rate=(float(hits.double().mean()) if n else None),
        rejections={k: int(arrays["reject"][k][mask, step_idx].sum())
                    for k in s723.REJECT_KEYS},
    )


def _pair_counts(arrays, step_idx, pairs):
    if not pairs:
        return dict(n_pairs=0, pair_valid=0, double_count=0)
    left = torch.tensor([p[0] for p in pairs], dtype=torch.long)
    right = torch.tensor([p[1] for p in pairs], dtype=torch.long)
    valid = arrays["valid"][:, step_idx]
    hits = arrays["hits"][:, step_idx]
    answered = valid[left] & valid[right]
    double = answered & hits[left] & hits[right]
    return dict(n_pairs=len(pairs), pair_valid=int(answered.sum()),
                double_count=int(double.sum()))


def summarize_strategy(base, arrays):
    masks = {
        "overall": torch.ones(base["n"], dtype=torch.bool),
        "slow": base["slow"],
        "fast": ~base["slow"],
    }
    steps = {}
    for local_idx in range(3):
        step = str(local_idx + 6)
        block = {"single": {}, "S": _pair_counts(
            arrays, local_idx, base["pairs_S"])}
        for scope, mask in masks.items():
            block["single"][scope] = _single_counts(arrays, local_idx, mask)
        steps[step] = block
    continuous_double = 0
    for left, right in base["pairs_S"]:
        ok = True
        for step_idx in range(3):
            ok = ok and bool(
                arrays["valid"][left, step_idx]
                and arrays["valid"][right, step_idx]
                and arrays["hits"][left, step_idx]
                and arrays["hits"][right, step_idx])
        continuous_double += int(ok)
    return dict(steps=steps,
                continuous={"pair_S": {"double_count": continuous_double}})


def h8_patterns(base, arm_arrays):
    hits = {arm: arm_arrays[arm]["hits"][:, 2] for arm in ROUTER_ARMS}
    mask = (hits["KEEP"].long() * PATTERN_BITS["KEEP"]
            + hits["HALF"].long() * PATTERN_BITS["HALF"]
            + hits["REPLAY"].long() * PATTERN_BITS["REPLAY"])
    out = {}
    for scope, rows in (("overall", torch.ones(base["n"], dtype=torch.bool)),
                        ("slow", base["slow"]), ("fast", ~base["slow"])):
        vals = mask[rows]
        out[scope] = {str(k): int((vals == k).sum()) for k in range(8)}
    return out


def _state_codes(arrays, step_idx, mask):
    hits = arrays["hits"][mask, step_idx]
    valid = arrays["valid"][mask, step_idx]
    code = torch.full((int(mask.sum()),), 2, dtype=torch.long)
    code[valid] = 1
    code[hits] = 0
    return code


def _pair_codes(arrays, step_idx, pairs):
    left = torch.tensor([p[0] for p in pairs], dtype=torch.long)
    right = torch.tensor([p[1] for p in pairs], dtype=torch.long)
    valid = arrays["valid"][:, step_idx]
    hits = arrays["hits"][:, step_idx]
    answered = valid[left] & valid[right]
    double = answered & hits[left] & hits[right]
    code = torch.full((len(pairs),), 2, dtype=torch.long)
    code[answered] = 1
    code[double] = 0
    return code


def compare_block(cand_codes, ref_codes):
    table = v731.cross_table(cand_codes, ref_codes)
    block = v731.compare_cross(table)
    block["cross_table"] = table
    block["reverse_cross_table"] = v731.transpose_table(table)
    block["reverse"] = v731.compare_cross(block["reverse_cross_table"])
    return block


def compare_auto_fixed(base, auto_arrays, fixed_arrays):
    out = {}
    masks = {
        "overall": torch.ones(base["n"], dtype=torch.bool),
        "slow": base["slow"],
        "fast": ~base["slow"],
    }
    for arm in STRATEGIES[1:]:
        name = f"AUTO_vs_{arm}"
        out[name] = {}
        ref = fixed_arrays[arm]
        for step_idx in range(3):
            step = str(step_idx + 6)
            block = {}
            for scope, mask in masks.items():
                block[scope] = compare_block(
                    _state_codes(auto_arrays, step_idx, mask),
                    _state_codes(ref, step_idx, mask))
            block["pair_S"] = compare_block(
                _pair_codes(auto_arrays, step_idx, base["pairs_S"]),
                _pair_codes(ref, step_idx, base["pairs_S"]))
            out[name][step] = block
    return out


def compute_headroom(base, strategies, patterns):
    fixed = {arm: strategies[arm]["steps"]["8"]["single"]["overall"]
             for arm in ROUTER_ARMS}
    f_arm = ROUTER_ARMS[0]
    for arm in ROUTER_ARMS[1:]:
        if fixed[arm]["hits"] > fixed[f_arm]["hits"]:
            f_arm = arm
    f_hits = fixed[f_arm]["hits"]
    f_valid = fixed[f_arm]["valid"]
    oracle = sum(patterns["overall"][str(k)] for k in range(1, 8))
    g = oracle - f_hits
    auto = strategies["AUTO"]["steps"]["8"]["single"]["overall"]
    return dict(
        F_arm=f_arm, F_hits=f_hits, F_valid=f_valid,
        O=oracle, G=g, headroom_ok=bool(g >= RULES["headroom_min"]),
        AUTO_hits=auto["hits"], AUTO_valid=auto["valid"],
        AUTO_minus_F=int(auto["hits"] - f_hits),
        oracle_minus_AUTO=int(oracle - auto["hits"]),
        AUTO_valid_minus_F=int(auto["valid"] - f_valid),
    )


def compute_main_comparison(base, auto_arrays, fixed_arrays, f_arm):
    mask = torch.ones(base["n"], dtype=torch.bool)
    block = compare_block(
        _state_codes(auto_arrays, 2, mask),
        _state_codes(fixed_arrays[f_arm], 2, mask))
    block["F_arm"] = f_arm
    block["raw_hit_gate"] = bool(block["d"] >= RULES["main_gain"])
    block["coverage_sensitive"] = bool(
        block["d"] >= RULES["main_gain"]
        and (block["c"] < RULES["main_gain"]
             or block["lower"] < RULES["main_gain"]))
    return block


def _loss_source_scope(base, auto_arr, keep_arr, replay_arr, half_arr, mask):
    keep_hit = keep_arr["hits"][mask, 2]
    replay_hit = replay_arr["hits"][mask, 2]
    half_hit = half_arr["hits"][mask, 2]
    auto_hit = auto_arr["hits"][mask, 2]
    keep_win_replay_miss = keep_hit & ~replay_hit
    replay_win_keep_miss = replay_hit & ~keep_hit
    both_fail_half_only = ~keep_hit & ~replay_hit & half_hit
    return dict(
        keep_hit_replay_miss=int(keep_win_replay_miss.sum()),
        auto_kept_keep_wins=int((keep_win_replay_miss & auto_hit).sum()),
        replay_hit_keep_miss=int(replay_win_keep_miss.sum()),
        auto_preserved_replay_gains=int(
            (replay_win_keep_miss & auto_hit).sum()),
        both_fail_half_only=int(both_fail_half_only.sum()),
        auto_rescued_half_only=int((both_fail_half_only & auto_hit).sum()),
    )


def compute_loss_source(base, auto_arr, arm_arrays):
    out = {}
    for scope, mask in (
            ("overall", torch.ones(base["n"], dtype=torch.bool)),
            ("slow", base["slow"]), ("fast", ~base["slow"])):
        out[scope] = _loss_source_scope(
            base, auto_arr, arm_arrays["KEEP"], arm_arrays["REPLAY"],
            arm_arrays["HALF"], mask)
    return out


def compute_safety(base, auto_arr, arm_arrays):
    slow = base["slow"]
    fast = ~base["slow"]
    auto_h = auto_arr["hits"][:, 2]
    keep_h = arm_arrays["KEEP"]["hits"][:, 2]
    replay_h = arm_arrays["REPLAY"]["hits"][:, 2]
    half_h = arm_arrays["HALF"]["hits"][:, 2]
    keep_miss_replay = slow & keep_h & ~replay_h
    rescued = keep_miss_replay & auto_h
    lost = slow & replay_h & ~auto_h
    gained = slow & auto_h & ~replay_h
    both_fail_half = slow & ~keep_h & ~replay_h & half_h
    auto_half = both_fail_half & auto_h
    replay_h8_slow = int(replay_h[slow].sum())
    replay_h8_fast = int(replay_h[fast].sum())
    auto_h8_slow = int(auto_h[slow].sum())
    auto_h8_fast = int(auto_h[fast].sum())
    loss_slow = replay_h8_slow - auto_h8_slow
    loss_fast = replay_h8_fast - auto_h8_fast
    return dict(
        slow=dict(
            keep_hit_replay_miss=int(keep_miss_replay.sum()),
            auto_rescued=int(rescued.sum()),
            safety1=bool(int(rescued.sum()) >= RULES["safety_repair_min"]),
            replay_hit_auto_miss=int(lost.sum()),
            auto_hit_replay_miss=int(gained.sum()),
            safety2=bool(int(lost.sum()) <= int(gained.sum())),
            both_fail_half_only=int(both_fail_half.sum()),
            auto_rescued_half_only=int(auto_half.sum()),
            replay_hits=int(replay_h8_slow), auto_hits=int(auto_h8_slow),
            replay_loss=int(loss_slow),
        ),
        fast=dict(
            replay_hits=int(replay_h8_fast), auto_hits=int(auto_h8_fast),
            replay_loss=int(loss_fast),
        ),
        h8_loss_ge7=bool(loss_slow >= RULES["h8_loss_flag"]
                         or loss_fast >= RULES["h8_loss_flag"]),
        h8_loss_ge7_slow=bool(loss_slow >= RULES["h8_loss_flag"]),
        h8_loss_ge7_fast=bool(loss_fast >= RULES["h8_loss_flag"]),
    )


def compute_h5_stratification(base, h5_hit, auto_arr, arm_arrays):
    out = {"post_hoc_only": True, "used_in_decision": False, "scopes": {}}
    for scope, mask in (
            ("overall", torch.ones(base["n"], dtype=torch.bool)),
            ("slow", base["slow"]), ("fast", ~base["slow"])):
        block = {}
        for label, flag in (("h5_hit", True), ("h5_miss", False)):
            sel = mask & (h5_hit if flag else ~h5_hit)
            block[label] = dict(
                n=int(sel.sum()),
                H8=dict(
                    AUTO=int(auto_arr["hits"][sel, 2].sum()),
                    KEEP=int(arm_arrays["KEEP"]["hits"][sel, 2].sum()),
                    HALF=int(arm_arrays["HALF"]["hits"][sel, 2].sum()),
                    REPLAY=int(arm_arrays["REPLAY"]["hits"][sel, 2].sum()),
                ),
            )
        out["scopes"][scope] = block
    return out


def auroc(scores, labels):
    """Tie-half AUROC; returns None when either class is empty."""
    _require(len(scores) == len(labels) and len(scores) > 0,
             "auroc input length")
    _require(all(isinstance(s, (int, float)) and math.isfinite(float(s))
                 for s in scores), "nonfinite auroc score")
    _require(all(type(y) is int and y in (0, 1) for y in labels),
             "auroc label")
    npos = sum(labels)
    nneg = len(labels) - npos
    if npos == 0 or nneg == 0:
        return None
    pairs = sorted(zip(scores, labels), key=lambda item: item[0])
    rank_sum_pos = 0.0
    i = 0
    while i < len(pairs):
        j = i
        while j < len(pairs) and pairs[j][0] == pairs[i][0]:
            j += 1
        avg_rank = ((i + 1) + j) / 2.0
        for k in range(i, j):
            if pairs[k][1] == 1:
                rank_sum_pos += avg_rank
        i = j
    return (rank_sum_pos - npos * (npos + 1) / 2.0) / (npos * nneg)


def _auroc_block(scores, labels):
    npos = sum(labels)
    nneg = len(labels) - npos
    auc = auroc(scores, labels) if npos and nneg else None
    return dict(auroc=auc, positive=int(npos), negative=int(nneg),
                sparse=bool(npos < 5 or nneg < 5))


def compute_risk(base, features, calibration_artifact, arm_arrays):
    table = calibration_artifact["tables"]["full"]
    keep_hit = arm_arrays["KEEP"]["hits"][:, 2]
    keep_valid = arm_arrays["KEEP"]["valid"][:, 2]
    replay_hit = arm_arrays["REPLAY"]["hits"][:, 2]
    scores_keep = []
    scores_route = []
    for row in features:
        near = nearest_keep_rate(table, row)
        query = query_router(table, row)
        scores_keep.append(1.0 - near["keep_rate"])
        denom = query["neighbor_count"]
        scores_route.append(
            (query["wins"][0] - query["wins"][1]) / denom)
    out = {}
    for scope, mask in (
            ("overall", torch.ones(base["n"], dtype=torch.bool)),
            ("slow", base["slow"]), ("fast", ~base["slow"])):
        idx = mask.nonzero(as_tuple=False).flatten().tolist()
        keep_labels = [0 if bool(keep_hit[i]) else 1 for i in idx]
        km = _auroc_block([scores_keep[i] for i in idx], keep_labels)
        km["reject_count"] = int((~keep_valid[mask]).sum())
        km["valid_miss_count"] = int(
            ((~keep_hit[mask]) & keep_valid[mask]).sum())
        route_idx = [i for i in idx if bool(replay_hit[i]) != bool(keep_hit[i])]
        route_labels = [1 if bool(replay_hit[i]) else 0 for i in route_idx]
        rc = _auroc_block([scores_route[i] for i in route_idx], route_labels)
        rc["positive"] = int(sum(1 for i in route_idx
                                 if bool(replay_hit[i]) and not bool(keep_hit[i])))
        rc["negative"] = int(sum(1 for i in route_idx
                                 if bool(keep_hit[i]) and not bool(replay_hit[i])))
        rc["sparse"] = bool(rc["positive"] < 5 or rc["negative"] < 5)
        out[scope] = dict(keep_miss=km, route_choice=rc)
    return out


def compute_ablations(base, arm_arrays, action_rows):
    out = {}
    for mode in ("ablation_01", "ablation_23", "ablation_45"):
        counts = _action_counts(action_rows, key=mode)
        hits = {scope: 0 for scope in ("overall", "slow", "fast")}
        valid = {scope: 0 for scope in ("overall", "slow", "fast")}
        for scope, mask in (
                ("overall", torch.ones(base["n"], dtype=torch.bool)),
                ("slow", base["slow"]), ("fast", ~base["slow"])):
            rows = mask.nonzero(as_tuple=False).flatten().tolist()
            for i in rows:
                arm = action_rows[i][mode]
                hits[scope] += int(arm_arrays[arm]["hits"][i, 2])
                valid[scope] += int(arm_arrays[arm]["valid"][i, 2])
        out[mode] = dict(action_counts=counts, h8_hits=hits, h8_valid=valid)
    return out


def compute_ablations_with_fixed(base, arm_arrays, action_rows, cal_fixed_arm):
    out = compute_ablations(base, arm_arrays, action_rows)
    counts = {arm: 0 for arm in ROUTER_ARMS}
    counts[cal_fixed_arm] = ROWS
    hits = {scope: 0 for scope in ("overall", "slow", "fast")}
    valid = {scope: 0 for scope in ("overall", "slow", "fast")}
    for scope, mask in (
            ("overall", torch.ones(base["n"], dtype=torch.bool)),
            ("slow", base["slow"]), ("fast", ~base["slow"])):
        hits[scope] = int(arm_arrays[cal_fixed_arm]["hits"][mask, 2].sum())
        valid[scope] = int(arm_arrays[cal_fixed_arm]["valid"][mask, 2].sum())
    out["cal_fixed"] = dict(cal_fixed_arm=cal_fixed_arm,
                            action_counts=counts, h8_hits=hits,
                            h8_valid=valid)
    return out


def summarize_eval_seed(seed, base, result, actions_rows, cal_artifact,
                        readout, checks, cost=None):
    arms = result["arms"]
    auto = result["auto"]
    strategies = {"AUTO": summarize_strategy(base, auto)}
    for arm in ROUTER_ARMS:
        strategies[arm] = summarize_strategy(base, arms[arm])
    patterns = h8_patterns(base, arms)
    headroom = compute_headroom(base, strategies, patterns)
    comparisons = compare_auto_fixed(base, auto, arms)
    main_comparison = compute_main_comparison(
        base, auto, arms, headroom["F_arm"])
    safety = compute_safety(base, auto, arms)
    loss_source = compute_loss_source(base, auto, arms)
    h5_hit = result["h5"]["hits"][:, 0]
    h5_stratification = compute_h5_stratification(
        base, h5_hit, auto, arms)
    features = [row["features"] for row in actions_rows]
    risk = compute_risk(base, features, cal_artifact, arms)
    ablations = compute_ablations_with_fixed(
        base, arms, actions_rows, cal_artifact["cal_fixed_arm"])
    action_counts = {
        "AUTO": _action_counts(actions_rows, "AUTO"),
        "ablation_01": _action_counts(actions_rows, "ablation_01"),
        "ablation_23": _action_counts(actions_rows, "ablation_23"),
        "ablation_45": _action_counts(actions_rows, "ablation_45"),
    }
    h5_summary = {
        "hits": int(result["h5"]["hits"].sum()),
        "valid": int(result["h5"]["valid"].sum()),
        "n": ROWS,
        "slow_hits": int(result["h5"]["hits"][base["slow"]].sum()),
        "fast_hits": int(result["h5"]["hits"][~base["slow"]].sum()),
    }
    fixed_h8 = {arm: int(strategies[arm]["steps"]["8"]["single"]["overall"]["hits"])
                for arm in ROUTER_ARMS}
    auto_counts = action_counts["AUTO"]
    per_arm_expected = {
        arm: auto_counts[arm] * fixed_h8[arm] / ROWS
        for arm in ROUTER_ARMS
    }
    matched_random = dict(
        expected_hits=float(sum(per_arm_expected.values())),
        per_arm_expected=per_arm_expected,
        action_counts=dict(auto_counts),
        fixed_arm_h8_hits=fixed_h8,
        formula="sum(n[a] * fixed_arm_h8_hits[a]) / 256",
        offline_only=True,
        applies_to_single_rows_only=True,
        pair_expected=False,
        used_in_decision=False,
    )
    entry = dict(
        seed=seed,
        strategies=strategies,
        h8_patterns=patterns,
        headroom=headroom,
        comparisons=comparisons,
        main_comparison=main_comparison,
        safety=safety,
        loss_source=loss_source,
        h5_stratification=h5_stratification,
        h5=h5_summary,
        risk=risk,
        ablations=ablations,
        action_counts=action_counts,
        matched_random=matched_random,
        readout=readout,
        checks=checks,
        cost=cost or {},
    )
    entry["protection"] = _protection_details(entry)
    return entry


def _readout_ok(entry):
    readout = entry.get("readout")
    if not isinstance(readout, dict):
        return False
    for split in SPLITS:
        block = readout.get(split)
        if not isinstance(block, dict):
            return False
        if (block.get("total") != RULES["readout_total_per_split"]
                or block.get("valid") != RULES["readout_total_per_split"]
                or block.get("hits") != RULES["readout_total_per_split"]
                or block.get("ok") is not True):
            return False
    return True


def _strategy_single(entry, strategy, step, scope):
    return entry["strategies"][strategy]["steps"][str(step)]["single"][scope]


def _strategy_pair(entry, strategy, step):
    return entry["strategies"][strategy]["steps"][str(step)]["S"]


def _continuous_double(entry, strategy):
    return int(entry["strategies"][strategy]["continuous"]["pair_S"]["double_count"])


def _protection_details(entry):
    auto = entry["strategies"]["AUTO"]
    replay = entry["strategies"]["REPLAY"]
    limit = RULES["protection_max_drop"]
    details = {"h8": {}, "pair_steps": {}, "continuous": {}, "max_drop": limit}
    ok = True
    for scope in ("slow", "fast"):
        ah = _strategy_single(entry, "AUTO", 8, scope)
        rh = _strategy_single(entry, "REPLAY", 8, scope)
        hits_drop = int(rh["hits"] - ah["hits"])
        valid_drop = int(rh["valid"] - ah["valid"])
        passed = bool(hits_drop <= limit and valid_drop <= limit)
        details["h8"][scope] = dict(
            replay_hits=rh["hits"], auto_hits=ah["hits"],
            hits_drop=hits_drop, valid_drop=valid_drop, pass_hits=passed)
        ok = ok and passed
    for step in (6, 7, 8):
        ap = _strategy_pair(entry, "AUTO", step)
        rp = _strategy_pair(entry, "REPLAY", step)
        double_drop = int(rp["double_count"] - ap["double_count"])
        valid_drop = int(rp["pair_valid"] - ap["pair_valid"])
        passed = bool(double_drop <= limit and valid_drop <= limit)
        details["pair_steps"][str(step)] = dict(
            replay_double=rp["double_count"], auto_double=ap["double_count"],
            double_drop=double_drop, valid_drop=valid_drop, pass_all=passed)
        ok = ok and passed
    ac = _continuous_double(entry, "AUTO")
    rc = _continuous_double(entry, "REPLAY")
    drop = int(rc - ac)
    details["continuous"] = dict(
        replay=rc, auto=ac, drop=drop, pass_all=bool(drop <= limit))
    ok = ok and drop <= limit
    details["all"] = bool(ok)
    return details


def decide_utility(per_seed):
    """Recompute the V7.3.3 utility decision from aggregate counts/tables."""
    require(set(per_seed) == {str(s) for s in SEEDS}, "seed inventory")
    main_seeds, fixed_better_seeds, followup_seeds = [], [], []
    claim_seeds, safety_seeds, readout_ok_seeds = [], [], []
    available_headroom, insufficient_headroom_seeds = [], []
    h8_loss_ge7_seeds = []
    details = {}
    for seed in SEEDS:
        entry = per_seed[str(seed)]
        readout_ok = _readout_ok(entry)
        if readout_ok:
            readout_ok_seeds.append(seed)
        auto8 = _strategy_single(entry, "AUTO", 8, "overall")
        replay8 = _strategy_single(entry, "REPLAY", 8, "overall")
        fixed = {arm: _strategy_single(entry, arm, 8, "overall")
                 for arm in ROUTER_ARMS}
        f_arm = ROUTER_ARMS[0]
        for arm in ROUTER_ARMS[1:]:
            if fixed[arm]["hits"] > fixed[f_arm]["hits"]:
                f_arm = arm
        f_hits = fixed[f_arm]["hits"]
        f_valid = fixed[f_arm]["valid"]
        patterns = entry["h8_patterns"]
        oracle = sum(patterns["overall"][str(k)] for k in range(1, 8))
        g = int(oracle - f_hits)
        headroom_ok = bool(g >= RULES["headroom_min"])
        if headroom_ok:
            available_headroom.append(seed)
        else:
            insufficient_headroom_seeds.append(seed)
        auto_minus_f = int(auto8["hits"] - f_hits)
        main_pass = bool(auto_minus_f >= RULES["main_gain"]
                         and auto8["valid"] >= f_valid)
        if main_pass:
            main_seeds.append(seed)
        fixed_better_seed = bool(f_hits - auto8["hits"] >= RULES["fixed_better_drop"])
        if fixed_better_seed:
            fixed_better_seeds.append(seed)
        protection = _protection_details(entry)
        safety = entry["safety"]
        slow_safety = safety["slow"]
        rescued = int(slow_safety["auto_rescued"])
        keep_miss = int(slow_safety["keep_hit_replay_miss"])
        safety1 = bool(rescued >= RULES["safety_repair_min"])
        lost = int(slow_safety["replay_hit_auto_miss"])
        gained = int(slow_safety["auto_hit_replay_miss"])
        safety2 = bool(lost <= gained)
        if safety1 and safety2:
            safety_seeds.append(seed)
        slow_loss = int(
            _strategy_single(entry, "REPLAY", 8, "slow")["hits"]
            - _strategy_single(entry, "AUTO", 8, "slow")["hits"])
        fast_loss = int(_strategy_single(entry, "REPLAY", 8, "fast")["hits"]
                        - _strategy_single(entry, "AUTO", 8, "fast")["hits"])
        loss_ge7 = bool(slow_loss >= RULES["h8_loss_flag"]
                        or fast_loss >= RULES["h8_loss_flag"])
        if loss_ge7:
            h8_loss_ge7_seeds.append(seed)
        followup_seed = bool(main_pass and protection["all"])
        if followup_seed:
            followup_seeds.append(seed)
        claim_seed = bool(followup_seed and safety1 and safety2)
        if claim_seed:
            claim_seeds.append(seed)
        main_table = entry["main_comparison"]
        main_rec = v731.compare_cross(main_table["cross_table"])
        require(main_rec["total"] == ROWS, "main comparison denominator")
        auto_vs_replay = dict(
            overall=dict(
                hits=int(auto8["hits"] - replay8["hits"]),
                valid=int(auto8["valid"] - replay8["valid"])),
            slow=dict(
                hits=int(_strategy_single(entry, "AUTO", 8, "slow")["hits"]
                         - _strategy_single(entry, "REPLAY", 8, "slow")["hits"]),
                valid=int(_strategy_single(entry, "AUTO", 8, "slow")["valid"]
                          - _strategy_single(entry, "REPLAY", 8, "slow")["valid"])),
            fast=dict(
                hits=int(_strategy_single(entry, "AUTO", 8, "fast")["hits"]
                         - _strategy_single(entry, "REPLAY", 8, "fast")["hits"]),
                valid=int(_strategy_single(entry, "AUTO", 8, "fast")["valid"]
                          - _strategy_single(entry, "REPLAY", 8, "fast")["valid"])),
        )
        details[str(seed)] = dict(
            seed=seed, readout_ok=readout_ok,
            headroom=dict(F_arm=f_arm, F_hits=f_hits, F_valid=f_valid,
                          O=oracle, G=g, headroom_ok=headroom_ok,
                          AUTO_hits=auto8["hits"], AUTO_valid=auto8["valid"],
                          AUTO_minus_F=auto_minus_f,
                          oracle_minus_AUTO=int(oracle-auto8["hits"]),
                          AUTO_valid_minus_F=int(auto8["valid"]-f_valid)),
            main=dict(
                d=main_rec["d"], c=main_rec["c"],
                lower=main_rec["lower"], upper=main_rec["upper"],
                coverage_sensitive=bool(main_table.get("coverage_sensitive")),
                raw_hit_gate=bool(main_table.get("raw_hit_gate")),
                pass_main=main_pass),
            protection=protection,
            safety=dict(
                slow=dict(keep_hit_replay_miss=keep_miss,
                          auto_rescued=rescued, safety1=safety1,
                          replay_hit_auto_miss=lost,
                          auto_hit_replay_miss=gained, safety2=safety2,
                          both_fail_half_only=int(
                              slow_safety["both_fail_half_only"]),
                          auto_rescued_half_only=int(
                              slow_safety["auto_rescued_half_only"])),
                h8_loss_slow=slow_loss, h8_loss_fast=fast_loss,
                h8_loss_ge7=loss_ge7),
            followup_seed=followup_seed,
            claim_seed=claim_seed,
            fixed_better_seed=fixed_better_seed,
            auto_vs_replay_h8=auto_vs_replay,
        )
    utility_supported = len(main_seeds) >= RULES["min_seeds"]
    fixed_better = len(fixed_better_seeds) >= RULES["min_seeds"]
    insufficient_headroom = len(available_headroom) < RULES["min_seeds"]
    readout_unresolved = len(readout_ok_seeds) != len(SEEDS)
    follow_up = bool(len(followup_seeds) >= RULES["min_seeds"]
                     and not readout_unresolved)
    reduced_harm = bool(len(claim_seeds) >= RULES["min_seeds"]
                        and not readout_unresolved)
    if utility_supported:
        decision_label = "utility_supported"
    elif insufficient_headroom:
        decision_label = "insufficient_headroom"
    elif fixed_better:
        decision_label = "fixed_better"
    else:
        decision_label = "unresolved"
    if readout_unresolved:
        next_step = "readout_unresolved"
    elif utility_supported:
        next_step = "validate_on_new_domain_before_adaptive_timing"
    elif insufficient_headroom:
        next_step = "insufficient_headroom_no_threshold_lowering"
    elif fixed_better:
        next_step = "fixed_strategy_better_than_auto"
    else:
        next_step = "unresolved"
    fixed_replay_loss = {
        str(seed): details[str(seed)]["auto_vs_replay_h8"]
        for seed in SEEDS
    }
    return dict(
        version=VERSION, rules=RULES,
        main_hypothesis="AUTO_H8_hits_ge_F_plus_5_and_valid_ge_F",
        decision_label=decision_label,
        utility_supported=bool(utility_supported),
        follow_up=follow_up,
        reduced_harm_and_net_utility=reduced_harm,
        fixed_better=bool(fixed_better),
        insufficient_headroom=bool(insufficient_headroom),
        main_support_seeds=main_seeds,
        followup_seeds=followup_seeds,
        claim_seeds=claim_seeds,
        safety_supported_seeds=safety_seeds,
        fixed_better_seeds=fixed_better_seeds,
        fixed_better_replay_loss=fixed_replay_loss,
        available_headroom_seeds=available_headroom,
        headroom_insufficient_seeds=insufficient_headroom_seeds,
        h8_loss_ge7_seeds=h8_loss_ge7_seeds,
        readout_ok_seeds=readout_ok_seeds,
        readout_unresolved=readout_unresolved,
        readout_unresolved_seeds=[s for s in SEEDS
                                  if s not in readout_ok_seeds],
        per_seed=details,
        unresolved_reasons=dict(
            headroom_insufficient_seeds=insufficient_headroom_seeds,
            main_shortfall_seeds=[s for s in SEEDS
                                  if s not in main_seeds],
            readout_unresolved_seeds=[s for s in SEEDS
                                      if s not in readout_ok_seeds],
            safety_claim_not_met_seeds=[s for s in SEEDS
                                        if s not in claim_seeds],
        ),
        next_step=next_step,
        training_permission=False,
        fixed_time_only=True,
        no_independent_generalization_claim=True,
    )


# ---------------------------------------------------------------------------
# Synthetic reachability and self-test helpers


def _bool_array(hits, valid=None):
    h = torch.as_tensor(hits, dtype=torch.bool)
    _require(h.shape == (ROWS, 3), "synthetic hits shape")
    if valid is None:
        v = torch.ones_like(h)
    else:
        v = torch.as_tensor(valid, dtype=torch.bool)
        _require(v.shape == h.shape, "synthetic valid shape")
        h = h & v
    reject = {k: torch.zeros_like(h) for k in s723.REJECT_KEYS}
    reject["reject_nonpositive"] = ~v
    return dict(xy=torch.zeros((ROWS, 3, 2), dtype=torch.double),
                valid=v, hits=h, reject=reject)


def synthetic_seed(seed, hits_by_strategy, valid_by_strategy=None,
                   readout_ok=True):
    """Build a complete aggregate entry from boolean H6-H8 hit masks."""
    base = dict(
        n=ROWS, slow=torch.tensor([i % 2 == 0 for i in range(ROWS)]),
        pairs_S=[(2 * i, 2 * i + 1) for i in range(PAIRS)],
    )
    arrays = {}
    for name in STRATEGIES:
        hits = hits_by_strategy[name]
        valid = None if valid_by_strategy is None else valid_by_strategy.get(name)
        arrays[name] = _bool_array(hits, valid)
    strategies = {name: summarize_strategy(base, arrays[name])
                  for name in STRATEGIES}
    patterns = h8_patterns(
        base, {arm: arrays[arm] for arm in ROUTER_ARMS})
    headroom = compute_headroom(base, strategies, patterns)
    comparison = compute_main_comparison(
        base, arrays["AUTO"], {arm: arrays[arm] for arm in ROUTER_ARMS},
        headroom["F_arm"])
    safety = compute_safety(
        base, arrays["AUTO"], {arm: arrays[arm] for arm in ROUTER_ARMS})
    readout = {}
    for split in SPLITS:
        if readout_ok:
            readout[split] = dict(total=2048, valid=2048, hits=2048,
                                  all_valid=True, all_hit=True, ok=True)
        else:
            readout[split] = dict(total=2048, valid=2047, hits=2047,
                                  all_valid=False, all_hit=False, ok=False)
    return dict(
        seed=seed, strategies=strategies, h8_patterns=patterns,
        headroom=headroom, main_comparison=comparison, safety=safety,
        readout=readout,
    )


def _mask_rows(all_hit=True, miss_rows=()):
    hits = torch.ones((ROWS, 3), dtype=torch.bool)
    for row in miss_rows:
        hits[row, :] = False
    return hits


def synthetic_reachability():
    """Public arithmetic/branch reachability construction for section 6."""
    per = {}
    for seed in SEEDS:
        # Each fixed arm misses 8 distinct rows (all answered); AUTO is all-hit.
        misses = {"KEEP": set(range(0, 8)), "HALF": set(range(8, 16)),
                  "REPLAY": set(range(16, 24))}
        hits = {"AUTO": torch.ones((ROWS, 3), dtype=torch.bool)}
        for arm in ROUTER_ARMS:
            a = torch.ones((ROWS, 3), dtype=torch.bool)
            for row in misses[arm]:
                a[row, 2] = False
            hits[arm] = a
        per[str(seed)] = synthetic_seed(seed, hits, readout_ok=True)
    d = decide_utility(per)
    _require(d["utility_supported"] is True
             and d["follow_up"] is True
             and d["reduced_harm_and_net_utility"] is True
             and d["fixed_better"] is False
             and d["decision_label"] == "utility_supported",
             "V7.3.3 reachability construction failed")
    _require(all(d["per_seed"][str(s)]["headroom"]["G"] == 8
                 for s in SEEDS), "reachability G changed")
    return dict(
        kind="mathematical_construction_not_model_result",
        note=("five public synthetic seeds: each fixed arm misses a "
              "different 8 rows, AUTO all-hit, H6/H7 all-hit"),
        per_seed_G={str(s): d["per_seed"][str(s)]["headroom"]["G"]
                    for s in SEEDS},
        decision_label=d["decision_label"],
        utility_supported=d["utility_supported"],
        follow_up=d["follow_up"],
        reduced_harm_and_net_utility=d["reduced_harm_and_net_utility"],
        fixed_better=d["fixed_better"],
        insufficient_headroom=d["insufficient_headroom"],
    )


def synthetic_checks():
    reach = synthetic_reachability()
    # All arms identical -> no headroom.
    per = {}
    all_hits = _mask_rows(miss_rows=range(0, 8))
    for seed in SEEDS:
        per[str(seed)] = synthetic_seed(seed, {
            "AUTO": all_hits, "KEEP": all_hits,
            "HALF": all_hits, "REPLAY": all_hits})
    d_same = decide_utility(per)
    _require(d_same["headroom_insufficient_seeds"] == list(SEEDS)
             and d_same["decision_label"] == "insufficient_headroom",
             "identical arms reachability")
    # Only four rows recoverable.
    per = {}
    for seed in SEEDS:
        hits = {"AUTO": torch.ones((ROWS, 3), dtype=torch.bool)}
        missing = {"KEEP": set(range(0, 4)),
                   "HALF": set(range(4, 8)),
                   "REPLAY": set(range(8, 12))}
        for arm in ROUTER_ARMS:
            a = torch.ones((ROWS, 3), dtype=torch.bool)
            for row in missing[arm]:
                a[row, 2] = False
            hits[arm] = a
        per[str(seed)] = synthetic_seed(seed, hits)
    d4 = decide_utility(per)
    _require(d4["headroom_insufficient_seeds"] == list(SEEDS)
             and all(d4["per_seed"][str(s)]["headroom"]["G"] == 4
                     for s in SEEDS), "four-row headroom check")
    # All reject.
    per = {}
    zero_hits = torch.zeros((ROWS, 3), dtype=torch.bool)
    zero_valid = torch.zeros((ROWS, 3), dtype=torch.bool)
    for seed in SEEDS:
        per[str(seed)] = synthetic_seed(
            seed, {s: zero_hits for s in STRATEGIES},
            {s: zero_valid for s in STRATEGIES})
    d_rej = decide_utility(per)
    _require(d_rej["headroom_insufficient_seeds"] == list(SEEDS),
             "all-reject headroom check")
    # Readout failure blocks follow-up.
    hits = {"AUTO": torch.ones((ROWS, 3), dtype=torch.bool)}
    for arm in ROUTER_ARMS:
        a = torch.ones((ROWS, 3), dtype=torch.bool)
        for row in {"KEEP": range(0, 8), "HALF": range(8, 16),
                    "REPLAY": range(16, 24)}[arm]:
            a[row, 2] = False
        hits[arm] = a
    per = {str(s): synthetic_seed(s, hits, readout_ok=(s != 1))
           for s in SEEDS}
    d_ro = decide_utility(per)
    _require(d_ro["utility_supported"] is True
             and d_ro["readout_unresolved"] is True
             and d_ro["readout_unresolved_seeds"] == [1]
             and d_ro["follow_up"] is False
             and d_ro["readout_ok_seeds"] == [2, 3, 4, 5],
             "readout failure blocking")
    # Wrong answers filled as rejects must not count as hits and can fail
    # the AUTO-valid >= F-valid guard even when raw hit gain >= 5.
    per = {}
    for seed in SEEDS:
        hits = {"AUTO": torch.ones((ROWS, 3), dtype=torch.bool)}
        valid = {"AUTO": torch.ones((ROWS, 3), dtype=torch.bool)}
        for arm, miss in (("KEEP", range(0, 8)),
                          ("HALF", range(8, 16)),
                          ("REPLAY", range(16, 24))):
            a = torch.ones((ROWS, 3), dtype=torch.bool)
            for row in miss:
                a[row, 2] = False
            hits[arm] = a
            valid[arm] = torch.ones((ROWS, 3), dtype=torch.bool)
        for row in (0, 1):
            valid["AUTO"][row, 2] = False
        per[str(seed)] = synthetic_seed(seed, hits, valid)
    d_wr = decide_utility(per)
    _require(d_wr["utility_supported"] is False
             and d_wr["headroom_insufficient_seeds"] == []
             and all(d_wr["per_seed"][str(s)]["headroom"]["G"] == 8
                     for s in SEEDS)
             and all(d_wr["per_seed"][str(s)]["main"]["pass_main"] is False
                     for s in SEEDS)
             and d_wr["decision_label"] == "unresolved",
             "wrong-to-reject guard failed")
    # Exact +5 versus +4 main boundary with sufficient headroom.
    for gain, expected in ((5, True), (4, False)):
        # F fixed arms at 248 with disjoint misses -> O=256, G=8 >=5.
        per = {}
        for seed in SEEDS:
            base_hits = {}
            for arm, miss in (("KEEP", range(0, 8)),
                              ("HALF", range(8, 16)),
                              ("REPLAY", range(16, 24))):
                a = torch.ones((ROWS, 3), dtype=torch.bool)
                for row in miss:
                    a[row, 2] = False
                base_hits[arm] = a
            auto = torch.ones((ROWS, 3), dtype=torch.bool)
            # Make AUTO miss (8-gain) rows so AUTO-F = gain.
            for row in range(gain, 8):
                auto[row, 2] = False
            per[str(seed)] = synthetic_seed(
                seed, {"AUTO": auto, **base_hits})
        dd = decide_utility(per)
        _require(dd["utility_supported"] is expected,
                 f"exact gain {gain}")
    # Protection -3/-4 boundary on H8 slow hit drop.
    for drop, expected in ((3, True), (4, False)):
        per = {}
        for seed in SEEDS:
            a = torch.ones((ROWS, 3), dtype=torch.bool)
            r = torch.ones((ROWS, 3), dtype=torch.bool)
            for row in range(1, 16, 2):
                r[row, 2] = False
            # Lose `drop` slow rows against REPLAY.
            for row in range(0, 2 * drop, 2):
                a[row, 2] = False
            per[str(seed)] = synthetic_seed(
                seed, {"AUTO": a, "KEEP": r.clone(), "HALF": r.clone(),
                       "REPLAY": r})
        dd = decide_utility(per)
        _require(dd["per_seed"]["1"]["protection"]["h8"]["slow"][
            "pass_hits"] is expected, f"protection drop {drop}")
    # 3/5 vs 4/5 main/follow-up and different-seed pooling.
    for count, expected in ((3, False), (4, True)):
        per = {}
        for seed in SEEDS:
            hits = {}
            for arm, miss in (("KEEP", range(0, 8)),
                              ("HALF", range(8, 16)),
                              ("REPLAY", range(16, 24))):
                a = torch.ones((ROWS, 3), dtype=torch.bool)
                for row in miss:
                    a[row, 2] = False
                hits[arm] = a
            auto = torch.ones((ROWS, 3), dtype=torch.bool)
            if seed > count:
                for row in range(0, 8):
                    auto[row, 2] = False
            per[str(seed)] = synthetic_seed(seed, {"AUTO": auto, **hits})
        dd = decide_utility(per)
        _require(dd["utility_supported"] is expected,
                 f"seed pooling {count}")
    # fixed_better threshold 4/5.
    for count, expected in ((3, False), (4, True)):
        per = {}
        for seed in SEEDS:
            base_hits = {}
            for arm, miss in (("KEEP", range(0, 8)),
                              ("HALF", range(8, 16)),
                              ("REPLAY", range(16, 24))):
                a = torch.ones((ROWS, 3), dtype=torch.bool)
                for row in miss:
                    a[row, 2] = False
                base_hits[arm] = a
            auto = torch.ones((ROWS, 3), dtype=torch.bool)
            if seed <= count:
                for row in range(0, 13):
                    auto[row, 2] = False
            per[str(seed)] = synthetic_seed(
                seed, {"AUTO": auto, **base_hits})
        dd = decide_utility(per)
        _require(dd["fixed_better"] is expected,
                 f"fixed_better {count}")
    return dict(reachability=reach, boundaries=True)
