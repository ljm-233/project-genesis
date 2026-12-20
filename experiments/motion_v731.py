# SPDX-FileCopyrightText: 2026 ljm-233
# SPDX-License-Identifier: AGPL-3.0-only
"""V7.3.1 frozen diagnostic: history length and hidden-state accumulation.

Only public synthetic fixtures are used by this module.  Locked V7.3.0 and
V7.2.3 archive access lives in motion_v731_run.py behind one-time locks.
"""
from collections import Counter
from functools import lru_cache
from hashlib import sha256
import json
from statistics import fmean

import torch

from experiments import motion_v723_data as d723
from experiments import motion_v723_score as s723
from experiments import motion_v724 as v724
from experiments import motion_v730 as v730
from experiments import two_frame_motion as v1
from experiments.motion_v2_data import frame_hash, ordered_hash, require

VERSION = "genesis-motion-v7.3.1"
BASE = "323044805342856d046ae4749f13c9171ae91d8d"
TARGET_BRANCH = "experiment/motion-v7-3-0"
OLD_V730_VERSION = "genesis-motion-v7.3.0"
OLD_V730_BASE = "498c0924b55624add216f4f5ed36e36956b92f7f"
OLD_V730_COMMIT = "323044805342856d046ae4749f13c9171ae91d8d"
OLD_V730_PROTOCOL_SHA256 = (
    "0d752b1ab4504d3d4e4e109dad435f4d290e714d81f5a5f6b4525ade894b311f")
OLD_V730_SUMMARY_SHA256 = (
    "c15d14f545d32b794f43f90c1afda7f6348f65ec09171d676b6fbf97e8264d4f")
OLD_V730_MANIFEST_SHA256 = (
    "abe13dc1f442c713d55ead66f7113d0817f164c9e1eeeb49c247099cf4c2fbc1")
OLD_V730_VERIFICATION_SHA256 = (
    "bbeca076124ceb03106b4fbacc813bfe94b78f957910251d1e8f1a4d4bd1ec71")
OLD_V730_DECISION = "joint_only"
OLD_V723_VERSION = "genesis-motion-v7.2.3"

SEEDS = (1, 2, 3, 4, 5)
ARMS = ("A",)
GROUPS = ("L2", "L4", "L6", "L8", "L11", "RESET", "HALF")
HISTORY_GROUPS = ("L2", "L4", "L6", "L8", "L11")
STATE_GROUPS = ("L6", "L11", "RESET", "HALF")
LENGTHS = {"L2": 2, "L4": 4, "L6": 6, "L8": 8, "L11": 11,
           "RESET": 11, "HALF": 11}
HORIZON = 3
ROWS = 256
PAIRS = 128
BATCH = 24
TAIL_BATCH = 16
RADIUS_M = .25
HALF_M = 2  # half-metre grid coordinate to metres
FRAME_SIDE = 64
LATENT = 16
HIDDEN = 16
FEATURE_SIDE = 32
IDENTITY_ATOL = 1e-6
IDENTITY_RTOL = 1e-6

DIRECTIONS = ((1, 0), (-1, 0), (0, 1), (0, -1))
CENTERS = (
    (
        (25, 52), (30, 54), (30, 56), (30, 57), (31, 51), (32, 53), (33, 52), (33, 58),
        (40, 116), (47, 75), (47, 76), (47, 77), (50, 115), (56, 115), (60, 115), (62, 116),
        (68, 117), (71, 14), (71, 100), (71, 113), (71, 114), (74, 13), (80, 14), (84, 12),
        (86, 11), (86, 14), (112, 74), (117, 11), (117, 17), (117, 107), (117, 109), (117, 114),
    ),
    (
        (12, 114), (16, 116), (17, 54), (18, 55), (18, 58), (19, 59), (40, 117), (46, 116),
        (48, 115), (57, 108), (57, 109), (57, 110), (58, 12), (58, 14), (58, 15), (59, 11),
        (66, 13), (67, 13), (68, 13), (72, 12), (72, 14), (81, 15), (81, 39), (83, 13),
        (89, 108), (89, 113), (91, 110), (91, 112), (91, 114), (91, 116), (92, 115), (94, 117),
    ),
    (
        (11, 51), (11, 68), (12, 56), (12, 61), (14, 70), (15, 69), (17, 50), (18, 51),
        (18, 52), (18, 116), (19, 50), (20, 50), (20, 68), (28, 71), (29, 71), (31, 71),
        (68, 95), (69, 26), (70, 95), (76, 25), (76, 26), (77, 93), (83, 93), (109, 37),
        (110, 81), (113, 39), (114, 74), (114, 81), (115, 36), (115, 114), (117, 28), (117, 36),
    ),
    (
        (12, 90), (12, 92), (12, 94), (13, 51), (14, 39), (14, 90), (14, 92), (14, 94),
        (15, 45), (16, 43), (16, 92), (18, 53), (18, 92), (19, 55), (21, 52), (32, 57),
        (69, 11), (69, 81), (75, 12), (79, 11), (110, 65), (111, 13), (111, 58), (112, 65),
        (113, 96), (114, 67), (115, 12), (115, 94), (116, 67), (117, 22), (117, 58), (117, 97),
    ),
)

EXPECTED_HASHES = {
    "2": "e78385ceb05ebb953fb1e316fc2e4fb1bd8bbd8f90dfc809564c558bfa5a87e9",
    "4": "c10d76dc9484cc56eee3f59e322b38cab7b732f98a3116575526f56bd54354ef",
    "6": "4683a175c0f9fa69759eeeee08162de059f6bb36d0ade550e06ccd646a0e9e74",
    "8": "2a062ee5ff0e7eeeb9fcc879a2d7ff26d94e0361637b3f6772a3000d50005a38",
    "11": "94413d639cc89d4095c3321fe8fb301ee6051461303b6107ac29f7c22bbcc05a",
    "all": "38afc72e733ea05cccbd26d7714fdf1b6a1ab35267c175a7e0f3bb3430df6ad3",
    "targets": "dff7bf69f71ea292c53c12f7cf6966f0c8aa5eea1e351cd2808b1c370b1a12f1",
    "fp32": "5b69d79ef1fd45e8c089b87b53718d84641fe2dade9f37ec315f954fc50c44a7",
}
EXPECTED_UNIQUE_FRAMES = 1993
EXPECTED_FRAME_MIN = 5
EXPECTED_FRAME_MAX = 123
EXPECTED_OLD_V723_UNIQUE = 3080
EXPECTED_OLD_V724_UNIQUE = 345
EXPECTED_OLD_V730_UNIQUE = 1084
EXPECTED_OLD_OVERLAP = 0
EXPECTED_V730_FULL_HASH = "7f1f521991e9d38c7c2d250c9971b9c34fab2b76522e8a4e260e22c0f041f2a1"

RULES = dict(
    radius_m=RADIUS_M,
    horizon=HORIZON,
    rows=ROWS,
    pairs=PAIRS,
    batch=BATCH,
    tail_batch=TAIL_BATCH,
    seeds=list(SEEDS),
    arms=list(ARMS),
    groups=list(GROUPS),
    lengths=dict(LENGTHS),
    min_valid=122,
    main_gain=13,
    min_seeds=4,
    protect_floor=-6,
    protect_pair_gain=7,
    identity_atol=IDENTITY_ATOL,
    identity_rtol=IDENTITY_RTOL,
    half_m=HALF_M,
    v723_arms=list(ARMS),
    v730_decision=OLD_V730_DECISION,
    v730_ru_support=4,
    v730_h8_sustained_seeds=2,
)

CHECKPOINT_NAMES = (
    "before_minus5", "after_minus5", "after_minus4", "after_minus3",
    "after_minus2", "after_minus1", "after_zero",
    "after_predict1", "after_predict2",
)


def _require(ok, message):
    require(bool(ok), message)


def _json_digest(obj):
    return sha256(json.dumps(obj, sort_keys=True, allow_nan=False).encode()).hexdigest()


def _tensor_digest(tensor):
    return v724._tensor_digest(tensor)


def _summary_stats(values):
    return v724._summary_stats(values)


def _decode_z(z, probe, energy):
    xy, flags = s723._decode_step(z, probe, energy)
    valid = torch.isfinite(xy).all(-1)
    _require(bool((valid | xy.isnan().all(-1)).all()),
             "malformed rejection coordinates")
    return xy, flags


def _quadrant_of_center(point):
    x, y = point
    return (1 if x >= 64 else 0) + (2 if y >= 64 else 0)


@lru_cache(maxsize=1)
def fixture_paths():
    paths = tuple(
        tuple((cx + t * k * dx, cy + t * k * dy) for t in range(-10, 4))
        for (dx, dy), centers in zip(DIRECTIONS, CENTERS, strict=True)
        for cx, cy in centers
        for k in (1, 2)
    )
    _require(len(paths) == ROWS and len(set(paths)) == ROWS, "fixture path inventory")
    _require(all(len(p) == 14 for p in paths), "fixture path length")
    return paths


@lru_cache(maxsize=1)
def fixture_images():
    paths = fixture_paths()
    points = [q for p in paths for q in p]
    images = v1.images(points).reshape(ROWS, 14, 1, FRAME_SIDE, FRAME_SIDE)
    _require(bool(torch.isfinite(images).all())
             and float(images.min()) >= 0 and float(images.max()) <= 1,
             "fixture render range")
    return images


@lru_cache(maxsize=1)
def _old_public_frames():
    v723 = v724._old_domain_hashes()
    v724_frames = {
        frame_hash(q)
        for p in v724.fixture_paths()
        for q in d723.history_points(p) + tuple(p[5:13])
    }
    v730_frames = {
        frame_hash(q) for s in v730.fixture_sequences() for q in s
    }
    _require(len(v723) == EXPECTED_OLD_V723_UNIQUE, "V7.2.3 public frame inventory")
    _require(len(v724_frames) == EXPECTED_OLD_V724_UNIQUE, "V7.2.4 frame inventory")
    _require(len(v730_frames) == EXPECTED_OLD_V730_UNIQUE, "V7.3.0 frame inventory")
    return v723, v724_frames, v730_frames


@lru_cache(maxsize=1)
def fixture_audit():
    paths = list(fixture_paths())
    images = fixture_images()
    hashes = {
        str(L): ordered_hash(p[11 - L:11] for p in paths)
        for L in (2, 4, 6, 8, 11)
    }
    hashes["all"] = ordered_hash(paths)
    hashes["targets"] = ordered_hash(p[11:14] for p in paths)
    hashes["fp32"] = _tensor_digest(images)
    for key, expected in EXPECTED_HASHES.items():
        _require(hashes[key] == expected, f"V7.3.1 fixture hash changed: {key}")
    for L in (2, 4, 6, 8, 11):
        unique = len({tuple(p[11 - L:11]) for p in paths})
        _require(unique == ROWS, f"unique L{L} history count")
    frames = {frame_hash(q) for p in paths for q in p}
    _require(len(frames) == EXPECTED_UNIQUE_FRAMES, "unique frame count")
    coords = [v for p in paths for q in p for v in q]
    _require(min(coords) == EXPECTED_FRAME_MIN and max(coords) == EXPECTED_FRAME_MAX,
             "fixture coordinate bounds")
    v723, v724_frames, v730_frames = _old_public_frames()
    overlaps = {
        "v723": len(frames & v723),
        "v724": len(frames & v724_frames),
        "v730": len(frames & v730_frames),
    }
    _require(all(v == EXPECTED_OLD_OVERLAP for v in overlaps.values()),
             "new domain overlaps old public frames")
    # Pair geometry and distribution.
    for i in range(PAIRS):
        slow_path, fast_path = paths[2 * i], paths[2 * i + 1]
        _require(slow_path[10] == fast_path[10], "pair last centre mismatch")
        _require(torch.equal(images[2 * i, 10], images[2 * i + 1, 10]),
                 "pair last frame pixels mismatch")
        _require(not torch.equal(images[2 * i, 9], images[2 * i + 1, 9]),
                 "pair penultimate frame identical")
        for h in (1, 2, 3):
            d = torch.tensor(fast_path[10 + h], dtype=torch.double) - torch.tensor(
                slow_path[10 + h], dtype=torch.double)
            _require(float(d.norm()) / HALF_M == h * .5,
                     "pair target separation changed")
    direction_counts = []
    for di, (dx, dy) in enumerate(DIRECTIONS):
        rows = paths[di * 64:(di + 1) * 64]
        _require(len(rows) == 64, "direction row count")
        centers = [rows[2 * i][10] for i in range(32)]
        _require(len(set(centers)) == 32, "direction centre count")
        quadrants = [0, 0, 0, 0]
        for c in centers:
            quadrants[_quadrant_of_center(c)] += 1
        _require(quadrants == [8, 8, 8, 8], "direction quadrant counts")
        phases = Counter((x % 4, y % 4) for x, y in centers)
        _require(len(phases) == 16 and set(phases.values()) == {2},
                 "direction phase counts")
        for i in range(32):
            _require(centers[i] == CENTERS[di][i], "direction center order")
            _require(rows[2 * i + 1][10] == centers[i]
                     and rows[2 * i][10] == centers[i], "pair centre mismatch")
            _require((rows[2 * i][10][0] - rows[2 * i][9][0],
                      rows[2 * i][10][1] - rows[2 * i][9][1]) == (dx, dy),
                     "slow velocity mismatch")
            _require((rows[2 * i + 1][10][0] - rows[2 * i + 1][9][0],
                      rows[2 * i + 1][10][1] - rows[2 * i + 1][9][1])
                     == (2 * dx, 2 * dy), "fast velocity mismatch")
        direction_counts.append(32)
    all_centers = [p[10] for p in paths[::2]]
    _require(len(set(all_centers)) == 128, "duplicate last centre")
    return dict(
        paths=ROWS, pairs=PAIRS, unique_histories=ROWS,
        unique_frames=len(frames), hashes=hashes,
        old_v723_overlap=overlaps["v723"], old_v724_overlap=overlaps["v724"],
        old_v730_overlap=overlaps["v730"],
        directions=4, direction_pairs=direction_counts,
        quadrants=4, phases=16,
        pair_last_frame_identical=True, pair_penultimate_different=True,
        target_separations_m=[.5, 1., 1.5],
        coord_min=EXPECTED_FRAME_MIN, coord_max=EXPECTED_FRAME_MAX,
        batch=BATCH, tail_batch=TAIL_BATCH,
        length_hashes={str(k): v for k, v in hashes.items()
                       if k in ("2", "4", "6", "8", "11")},
        all_sha256=hashes["all"], targets_sha256=hashes["targets"],
        fp32_sha256=hashes["fp32"],
    )


def make_base(paths=None):
    paths = list(fixture_paths() if paths is None else paths)
    n = len(paths)
    _require(n > 0 and n % 2 == 0, "even path count required")
    center = torch.tensor([p[10] for p in paths], dtype=torch.double) / HALF_M
    prev = torch.tensor([p[9] for p in paths], dtype=torch.double) / HALF_M
    velocity = center - prev
    speed = velocity.norm(dim=1)
    _require(bool(((speed == .5) | (speed == 1.)).all()), "unexpected speed")
    targets = [
        torch.tensor([p[10 + h] for p in paths], dtype=torch.double) / HALF_M
        for h in range(1, HORIZON + 1)
    ]
    for h in range(HORIZON):
        _require(torch.equal(targets[h], center + (h + 1) * velocity),
                 "analytic target mismatch")
    pairs_s = [(2 * i, 2 * i + 1) for i in range(n // 2)]
    meta = None
    if n == ROWS:
        directions = []
        quadrants = []
        for i in range(PAIRS):
            directions.append(i // 32)
            x, y = paths[2 * i][10]
            quadrants.append(_quadrant_of_center((x, y)))
        meta = dict(directions=directions, quadrants=quadrants)
    return dict(paths=paths, n=n, center=center, velocity=velocity,
                speed=speed, slow=speed == .5, targets=targets,
                pairs_S=pairs_s, meta=meta)


@lru_cache(maxsize=1)
def old_bridge_sequences():
    seq = v730.fixture_sequences()
    _require(len(seq) == ROWS and all(len(s) == 14 for s in seq),
             "old bridge sequence inventory")
    _require(ordered_hash(seq) == EXPECTED_V730_FULL_HASH,
             "old bridge sequence hash changed (slice or fixture off by one)")
    return seq


def validate_old_bridge_sequence(seq):
    seq = list(seq)
    _require(len(seq) == ROWS and all(len(s) == 14 for s in seq),
             "old bridge sequence inventory")
    _require(ordered_hash(seq) == EXPECTED_V730_FULL_HASH,
             "old bridge sequence hash changed (slice or fixture off by one)")
    return True


@lru_cache(maxsize=1)
def old_bridge_images():
    seq = old_bridge_sequences()
    images = v1.images([q for s in seq for q in s]).reshape(
        ROWS, 14, 1, FRAME_SIDE, FRAME_SIDE)
    _require(bool(torch.isfinite(images).all())
             and float(images.min()) >= 0 and float(images.max()) <= 1,
             "old bridge render range")
    return images


OLD_BRIDGE_SLICES = {
    "X": dict(history=slice(0, 6), targets=slice(6, 9), endpoint=5),
    "Y": dict(history=slice(5, 11), targets=slice(11, 14), endpoint=10),
    "Z": dict(history=slice(0, 11), targets=slice(11, 14), endpoint=10),
}


def bridge_archived_labels(step_idx):
    _require(step_idx in (0, 1, 2), "old bridge step index")
    return str(step_idx + 1), str(step_idx + 6)



def old_bridge_base(which, seq=None):
    _require(which in OLD_BRIDGE_SLICES, "unknown old bridge group")
    if seq is None:
        seq = old_bridge_sequences()
    else:
        validate_old_bridge_sequence(seq)
    paths = list(seq)
    spec = OLD_BRIDGE_SLICES[which]
    endpoint = spec["endpoint"]
    center = torch.tensor([p[endpoint] for p in paths], dtype=torch.double) / HALF_M
    prev = torch.tensor([p[endpoint - 1] for p in paths], dtype=torch.double) / HALF_M
    velocity = center - prev
    speed = velocity.norm(dim=1)
    _require(bool(((speed == .5) | (speed == 1.)).all()), "old bridge speed")
    targets = [
        torch.tensor([p[endpoint + h] for p in paths], dtype=torch.double) / HALF_M
        for h in range(1, HORIZON + 1)
    ]
    pair_s, pair_o = v730.pairings()
    _require(len(pair_s) == len(pair_o) == PAIRS, "old bridge pair count")
    return dict(paths=paths, n=ROWS, center=center, velocity=velocity,
                speed=speed, slow=speed == .5, targets=targets,
                pairs_S=pair_s, pairs_O=pair_o, meta=None)


def verify_baselines(base, images):
    _require(images.shape[0] == base["n"]
             and images.shape[1:] == (14, 1, FRAME_SIDE, FRAME_SIDE),
             "baseline image shape")
    targets = torch.stack(base["targets"], 1)
    n = base["n"]
    center = base["center"]
    velocity = base["velocity"]
    analytic = torch.stack([center + h * velocity for h in range(1, HORIZON + 1)], 1)
    _require(torch.equal(analytic, targets), "analytic baseline changed")
    prev = v1.pixel_position((images[:, 9] > .5).float()).double()
    cur = v1.pixel_position((images[:, 10] > .5).float()).double()
    delta = cur - prev
    pixel = torch.stack([cur + h * delta for h in range(1, HORIZON + 1)], 1)
    static = center[:, None, :].expand(-1, HORIZON, -1)
    def hits(xy):
        valid = torch.isfinite(xy).all(-1)
        h = valid & ((xy - targets).norm(dim=-1) <= RADIUS_M)
        return int(valid.sum()), int(h.sum())
    av, ah = hits(analytic)
    pv, ph = hits(pixel)
    sv, sh = hits(static)
    _require(av == pv == n * HORIZON and ah == ph == n * HORIZON,
             "pixel/analytic baseline not perfect")
    _require(sv == n * HORIZON and sh == 0, "static baseline not zero-hit")
    pixel_target_max = float((pixel - targets).abs().max())
    analytic_target_max = float((analytic - targets).abs().max())
    pixel_analytic_max = float((pixel - analytic).abs().max())
    _require(pixel_target_max == 0.0 and analytic_target_max == 0.0
             and pixel_analytic_max == 0.0, "baseline coordinate mismatch")
    return dict(
        analytic=dict(valid=av, hits=ah, total=n * HORIZON),
        pixel=dict(valid=pv, hits=ph, total=n * HORIZON,
                   target_max_abs=pixel_target_max),
        static=dict(valid=sv, hits=sh, total=n * HORIZON),
        pixel_analytic_max_abs=pixel_analytic_max,
    )


@torch.inference_mode()
def encode_frames(model, frames, device, batch_size=BATCH):
    """Encode [n,T,1,64,64] once per time slice with fixed batch shapes."""
    _require(frames.ndim == 5 and frames.shape[2:] == (1, FRAME_SIDE, FRAME_SIDE),
             "frame tensor shape")
    n, steps = frames.shape[:2]
    chunks = []
    for start in range(0, n, batch_size):
        end = min(start + batch_size, n)
        batch_out = []
        for t in range(steps):
            x = frames[start:end, t].to(device)
            _require(bool(torch.isfinite(x).all()) and float(x.min()) >= 0
                     and float(x.max()) <= 1, "bad frame input")
            z = model.encode_frame(x)
            _require(z.shape[1:] == (LATENT, FEATURE_SIDE, FEATURE_SIDE)
                     and bool(torch.isfinite(z).all()), "bad frame encoding")
            batch_out.append(z.detach().cpu())
        chunks.append(torch.stack(batch_out, 1))
    out = torch.cat(chunks, 0)
    _require(out.shape[:2] == (n, steps), "encoded shape")
    return out


@torch.inference_mode()
def run_history(model, history, reset=False, half=False, track=False):
    """Unified fixed-batch per-frame kernel over one encoded history."""
    _require(history.ndim == 5 and history.shape[2:] == (LATENT, FEATURE_SIDE, FEATURE_SIDE),
             "history shape")
    _require(bool(torch.isfinite(history).all()), "nonfinite encoded history")
    batch, steps = history.shape[:2]
    _require(steps in (2, 4, 6, 8, 11), "unsupported history length")
    _require(not (reset and half), "reset/half mutually exclusive")
    if reset or half:
        _require(steps == 11, "reset/half require L11")
    _require(model.hidden_channels == HIDDEN, "hidden channels")
    memory = history.new_zeros((batch, HIDDEN, FEATURE_SIDE, FEATURE_SIDE))
    suffix_start = steps - 6
    pre_suffix = None
    prefix_state = None
    suffix_states = []
    for j in range(steps):
        if track and j == suffix_start:
            pre_suffix = memory.clone()
        if (reset or half) and j == 5:
            if track:
                prefix_state = memory.clone()
            if reset:
                memory = torch.zeros_like(memory)
            else:
                memory = 0.5 * memory
            if track:
                pre_suffix = memory.clone()
        memory = model._update(history[:, j], memory, None)
        _require(bool(torch.isfinite(memory).all()), "nonfinite memory")
        if track and j >= suffix_start:
            suffix_states.append(memory.clone())
    z = history[:, -1]
    preds, deltas, pred_states, after_predict = [], [], [], []
    for h in range(HORIZON):
        if track:
            pred_states.append(memory.clone())
        delta = model.predict_delta(memory)
        _require(bool(torch.isfinite(delta).all()), "nonfinite delta")
        z = z + delta
        _require(bool(torch.isfinite(z).all()), "nonfinite prediction")
        preds.append(z)
        deltas.append(delta)
        if h < HORIZON - 1:
            memory = model._update(z, memory, None)
            _require(bool(torch.isfinite(memory).all()), "nonfinite memory")
            if track:
                after_predict.append(memory.clone())
    out = dict(preds=torch.stack(preds, 1), deltas=torch.stack(deltas, 1))
    if track:
        _require(len(suffix_states) == 6 and len(after_predict) == 2,
                 "tracked checkpoint count")
        out.update(
            states=[pre_suffix] + suffix_states + after_predict,
            prefix_state=prefix_state, reset=bool(reset), half=bool(half),
            pred_states=pred_states,
        )
    return out


# ---------------------------------------------------------------------------
# Metrics, cross tables and decisions


def _single_metrics(base, arrays, step_idx, mask):
    xy_all = arrays["xy"][:, step_idx]
    valid_all = arrays["valid"][:, step_idx]
    xy = xy_all[mask]
    valid = valid_all[mask]
    hits = arrays["hits"][mask, step_idx]
    reject = arrays["reject"]
    group_n = int(mask.sum())
    if group_n == 0:
        return dict(n=0, valid=0, missing=0, coverage=None, hits=0,
                    hit_rate=None, mae_m=None, p95_m=None, direction=None,
                    direction_denominator=0, stride=None, stride_denominator=0,
                    endpoint_valid=0, both_endpoints_valid=0,
                    rejections={k: 0 for k in s723.REJECT_KEYS})
    target = base["targets"][step_idx][mask]
    center = base["center"][mask]
    velocity = base["velocity"][mask]
    speed = base["speed"][mask]
    unit = velocity / speed[:, None]
    normal = torch.stack((-unit[:, 1], unit[:, 0]), 1)
    if step_idx == 0:
        prev = center
        prev_valid = torch.ones(group_n, dtype=torch.bool)
    else:
        prev = arrays["xy"][:, step_idx - 1][mask]
        prev_valid = arrays["valid"][:, step_idx - 1][mask]
    delta = xy - prev
    linked = valid & prev_valid
    forward = (delta * unit).sum(-1)
    side = (delta * normal).sum(-1).abs()
    linked_n = int(linked.sum())
    direction_hits = int(((forward > side) & linked).sum())
    stride = forward / speed
    stride_vals = stride[linked & torch.isfinite(stride)]
    err = (xy - target).norm(dim=-1)
    full = group_n > 0 and bool(valid.all())
    return dict(
        n=group_n,
        valid=int(valid.sum()),
        missing=int(group_n - int(valid.sum())),
        coverage=float(valid.double().mean()),
        hits=int(hits.sum()),
        hit_rate=float(hits.double().mean()),
        mae_m=float(err.mean()) if full else None,
        p95_m=float(torch.quantile(err, .95)) if full else None,
        direction=(direction_hits / linked_n) if linked_n else None,
        direction_denominator=linked_n,
        stride=(float(stride_vals.mean()) if len(stride_vals) else None),
        stride_denominator=int(len(stride_vals)),
        endpoint_valid=int(valid.sum()),
        both_endpoints_valid=linked_n,
        rejections={k: int(reject[k][mask, step_idx].sum())
                    for k in s723.REJECT_KEYS},
    )


def _pair_metrics(arrays, step_idx, pairs):
    if not pairs:
        return dict(n_pairs=0, pair_valid=0, pair_coverage=None,
                    double_count=0, double_rate=None, missing_pair_valid=0)
    left = torch.tensor([p[0] for p in pairs], dtype=torch.long)
    right = torch.tensor([p[1] for p in pairs], dtype=torch.long)
    valid = arrays["valid"][:, step_idx]
    hits = arrays["hits"][:, step_idx]
    double_answered = valid[left] & valid[right]
    double = hits[left] & hits[right]
    return dict(
        n_pairs=len(pairs),
        pair_valid=int(double_answered.sum()),
        pair_coverage=float(double_answered.double().mean()),
        double_count=int(double.sum()),
        double_rate=float(double.double().mean()),
        missing_pair_valid=int(len(pairs) - int(double_answered.sum())),
    )


def _pair_state_codes(arrays, step_idx, pairs):
    _require(bool(pairs), "pair list empty")
    left = torch.tensor([p[0] for p in pairs], dtype=torch.long)
    right = torch.tensor([p[1] for p in pairs], dtype=torch.long)
    valid = arrays["valid"][:, step_idx]
    hits = arrays["hits"][:, step_idx]
    double_answered = valid[left] & valid[right]
    double = hits[left] & hits[right]
    code = torch.full((len(pairs),), 2, dtype=torch.long)
    code[double_answered] = 1
    code[double] = 0
    return code


def _single_state_codes(arrays, step_idx, mask):
    hits = arrays["hits"][mask, step_idx]
    valid = arrays["valid"][mask, step_idx]
    code = torch.full((int(mask.sum()),), 2, dtype=torch.long)
    code[valid] = 1
    code[hits] = 0
    return code


def cross_table(candidate_states, reference_states):
    c = torch.as_tensor(candidate_states, dtype=torch.long)
    r = torch.as_tensor(reference_states, dtype=torch.long)
    _require(c.ndim == 1 and c.shape == r.shape, "cross table shape")
    _require(bool(((c >= 0) & (c <= 2)).all() and ((r >= 0) & (r <= 2)).all()),
             "cross state range")
    table = [[0, 0, 0] for _ in range(3)]
    for cand in range(3):
        for ref in range(3):
            table[cand][ref] = int(((c == cand) & (r == ref)).sum())
    return table


def transpose_table(table):
    _validate_table(table)
    return [[table[j][i] for j in range(3)] for i in range(3)]


def _validate_table(table):
    _require(isinstance(table, (list, tuple)) and len(table) == 3
             and all(isinstance(row, (list, tuple)) and len(row) == 3 for row in table),
             "cross table shape")
    _require(all(type(v) is int and v >= 0 for row in table for v in row),
             "cross table integers")
    return table


def compare_cross(table, k=None):
    table = _validate_table(table)
    total = sum(sum(row) for row in table)
    cand_hits = sum(table[0][j] for j in range(3))
    ref_hits = sum(table[i][0] for i in range(3))
    cand_valid = sum(table[i][j] for i in (0, 1) for j in range(3))
    ref_valid = sum(table[i][j] for i in range(3) for j in (0, 1))
    common = sum(table[i][j] for i in (0, 1) for j in (0, 1))
    common_cand_hit = sum(table[0][j] for j in (0, 1))
    common_ref_hit = sum(table[i][0] for i in (0, 1))
    u_cand = sum(table[2][j] for j in range(3))
    u_ref = sum(table[i][2] for i in range(3))
    d = cand_hits - ref_hits
    c = common_cand_hit - common_ref_hit
    lower = d - u_ref
    upper = d + u_cand
    res = dict(
        total=total, candidate_hits=cand_hits, reference_hits=ref_hits,
        candidate_valid=cand_valid, reference_valid=ref_valid,
        common_answered=common, common_hits_candidate=common_cand_hit,
        common_hits_reference=common_ref_hit,
        candidate_missing=u_cand, reference_missing=u_ref,
        valid_difference=cand_valid - ref_valid,
        d=d, c=c, lower=lower, upper=upper,
        gained=table[0][1] + table[0][2],
        lost=table[1][0] + table[2][0],
        miss_to_hit=table[0][1],
        reject_to_hit=table[0][2],
        hit_to_miss=table[1][0],
        hit_to_reject=table[2][0],
        valid_to_reject=sum(table[2][j] for j in (0, 1)),
        reject_to_valid=sum(table[i][2] for i in (0, 1)),
    )
    if k is not None:
        res.update(
            threshold=int(k),
            raw_pass=bool(d >= k),
            common_pass=bool(c >= k),
            lower_pass=bool(lower >= k),
            passed=bool(d >= k and c >= k and lower >= k),
            coverage_sensitive=bool(d >= k and (c < k or lower < k)),
        )
    return res


def summarize_arrays(base, arrays, pairs_s, pairs_o=None):
    steps = {}
    for step_idx in range(HORIZON):
        block = {"single": {}, "S": _pair_metrics(arrays, step_idx, pairs_s)}
        if pairs_o is not None:
            block["O"] = _pair_metrics(arrays, step_idx, pairs_o)
        for name, mask in (("overall", torch.ones(base["n"], dtype=torch.bool)),
                           ("slow", base["slow"]), ("fast", ~base["slow"])):
            block["single"][name] = _single_metrics(base, arrays, step_idx, mask)
        steps[str(step_idx + 1)] = block
    continuous = {"single": {}, "pair_S": {}}
    for name, mask in (("overall", torch.ones(base["n"], dtype=torch.bool)),
                       ("slow", base["slow"]), ("fast", ~base["slow"])):
        triple = (arrays["hits"][:, 0] & arrays["hits"][:, 1]
                  & arrays["hits"][:, 2])[mask]
        continuous["single"][name] = int(triple.sum())
    pair_triple = []
    for i in range(len(pairs_s)):
        l, r = pairs_s[i]
        ok = True
        for step_idx in range(HORIZON):
            ok = ok and bool(arrays["hits"][l, step_idx]
                             and arrays["hits"][r, step_idx])
        pair_triple.append(ok)
    continuous["pair_S"]["double_count"] = int(sum(pair_triple))
    if pairs_o is not None:
        pair_triple_o = []
        for l, r in pairs_o:
            ok = True
            for step_idx in range(HORIZON):
                ok = ok and bool(arrays["hits"][l, step_idx]
                                 and arrays["hits"][r, step_idx])
            pair_triple_o.append(ok)
        continuous["pair_O"] = dict(double_count=int(sum(pair_triple_o)))
    return dict(steps=steps, continuous=continuous)


def _comparison_block(candidate_states, reference_states):
    table = cross_table(candidate_states, reference_states)
    block = compare_cross(table)
    block["cross_table"] = table
    block["reverse_cross_table"] = transpose_table(table)
    block["reverse"] = compare_cross(block["reverse_cross_table"])
    return block


def compare_groups(base, arrays_by_group):
    """Full 3x3 L6-minus-L11 tables for slow, fast and S pairs per step."""
    out = {}
    for step_idx in range(HORIZON):
        step = str(step_idx + 1)
        block = {}
        for name, mask in (("slow", base["slow"]), ("fast", ~base["slow"])):
            block[name] = _comparison_block(
                _single_state_codes(arrays_by_group["L6"], step_idx, mask),
                _single_state_codes(arrays_by_group["L11"], step_idx, mask))
        block["pair_S"] = _comparison_block(
            _pair_state_codes(arrays_by_group["L6"], step_idx, base["pairs_S"]),
            _pair_state_codes(arrays_by_group["L11"], step_idx, base["pairs_S"]))
        out[step] = block
    return out


def _readout_counts_ok(entry):
    for step in ("1", "2", "3"):
        block = entry["real_readout"]["steps"][step]["single"]["overall"]
        if block["n"] != ROWS or block["valid"] != ROWS or block["hits"] != ROWS:
            return False
    return True


def _cross(entry, step, population):
    comp = entry["comparisons"]["L6_minus_L11"][str(step)][population]
    table = comp["cross_table"]
    res = compare_cross(table)
    _require(res["total"] == PAIRS, "cross table denominator")
    return res


def _cross_reverse(entry, step, population):
    comp = entry["comparisons"]["L6_minus_L11"][str(step)][population]
    res = compare_cross(transpose_table(comp["cross_table"]))
    _require(res["total"] == PAIRS, "reverse cross table denominator")
    return res


def _group_valid(entry, group, step, population):
    block = entry["groups"][group]["steps"][str(step)]
    if population in ("slow", "fast"):
        return int(block["single"][population]["valid"])
    if population == "pair_S":
        return int(block["S"]["pair_valid"])
    raise ValueError("unknown population")


def _group_continuous_double(entry, group):
    return int(entry["groups"][group]["continuous"]["pair_S"]["double_count"])


def decide(per_seed):
    """Recompute the pre-registered decision from per-seed counts/tables only."""
    require(set(per_seed) == {str(s) for s in SEEDS}, "seed inventory")
    details = {}
    readout_ok_seeds = []
    short_seeds, long_seeds, followup_seeds = [], [], []
    coverage_fail_seeds, amplitude_seeds, direction_signs = [], [], {}
    for seed in SEEDS:
        entry = per_seed[str(seed)]
        ok_readout = _readout_counts_ok(entry)
        if ok_readout:
            readout_ok_seeds.append(seed)
        valid6 = _group_valid(entry, "L6", 3, "slow")
        valid11 = _group_valid(entry, "L11", 3, "slow")
        cov_ok = valid6 >= RULES["min_valid"] and valid11 >= RULES["min_valid"]
        short = _cross(entry, 3, "slow")
        reverse = _cross_reverse(entry, 3, "slow")
        pass_short = bool(cov_ok and short["d"] >= RULES["main_gain"]
                          and short["c"] >= RULES["main_gain"]
                          and short["lower"] >= RULES["main_gain"])
        pass_long = bool(cov_ok and reverse["d"] >= RULES["main_gain"]
                         and reverse["c"] >= RULES["main_gain"]
                         and reverse["lower"] >= RULES["main_gain"])
        if pass_short:
            short_seeds.append(seed)
        if pass_long:
            long_seeds.append(seed)
        if not cov_ok:
            coverage_fail_seeds.append(seed)
        if short["d"] > 0:
            direction_signs[seed] = 1
        elif short["d"] < 0:
            direction_signs[seed] = -1
        else:
            direction_signs[seed] = 0
        shortfall = max(0, RULES["main_gain"]
                        - min(short["d"], short["c"], short["lower"]))
        if not pass_short and not pass_long:
            amplitude_seeds.append(dict(seed=seed, shortfall_to_13=shortfall))
        # Protection lines for follow-up reset.
        fast3 = _cross(entry, 3, "fast")
        fast3_ok = bool(
            _group_valid(entry, "L6", 3, "fast") >= RULES["min_valid"]
            and _group_valid(entry, "L11", 3, "fast") >= RULES["min_valid"]
            and fast3["d"] >= RULES["protect_floor"]
            and fast3["c"] >= RULES["protect_floor"]
            and fast3["lower"] >= RULES["protect_floor"])
        pair12_ok = True
        pair12_details = {}
        for step in (1, 2):
            cmp_s = _cross(entry, step, "pair_S")
            ok_step = bool(
                _group_valid(entry, "L6", step, "pair_S") >= RULES["min_valid"]
                and _group_valid(entry, "L11", step, "pair_S") >= RULES["min_valid"]
                and cmp_s["d"] >= RULES["protect_floor"]
                and cmp_s["c"] >= RULES["protect_floor"]
                and cmp_s["lower"] >= RULES["protect_floor"])
            pair12_details[str(step)] = ok_step
            pair12_ok = pair12_ok and ok_step
        pair3 = _cross(entry, 3, "pair_S")
        pair3_ok = bool(
            _group_valid(entry, "L6", 3, "pair_S") >= RULES["min_valid"]
            and _group_valid(entry, "L11", 3, "pair_S") >= RULES["min_valid"]
            and pair3["d"] >= RULES["protect_pair_gain"]
            and pair3["c"] >= RULES["protect_pair_gain"]
            and pair3["lower"] >= RULES["protect_pair_gain"]
            and _group_continuous_double(entry, "L6")
            >= _group_continuous_double(entry, "L11"))
        protection_ok = bool(fast3_ok and pair12_ok and pair3_ok)
        followup = bool(pass_short and protection_ok)
        if followup:
            followup_seeds.append(seed)
        details[str(seed)] = dict(
            seed=seed, readout_ok=ok_readout, coverage_ok=cov_ok,
            valid_L6_slow=valid6, valid_L11_slow=valid11,
            short=dict(d=short["d"], c=short["c"], lower=short["lower"],
                       upper=short["upper"], missing_candidate=short["candidate_missing"],
                       missing_reference=short["reference_missing"]),
            reverse=dict(d=reverse["d"], c=reverse["c"], lower=reverse["lower"],
                         upper=reverse["upper"]),
            pass_shorter=pass_short, pass_longer=pass_long,
            protection=dict(fast3=fast3_ok, pair_steps=pair12_details,
                            pair3=pair3_ok, all=protection_ok),
            followup_reset=followup,
            shortfall_to_13=shortfall,
            upper_bound=short["upper"],
            continuous_double=dict(
                L6=_group_continuous_double(entry, "L6"),
                L11=_group_continuous_double(entry, "L11")),
        )
    short_supported = len(short_seeds) >= RULES["min_seeds"]
    long_supported = len(long_seeds) >= RULES["min_seeds"]
    if short_supported:
        label = "shorter_supported"
    elif long_supported:
        label = "longer_supported"
    else:
        label = "unresolved"
    follow_up_reset = len(followup_seeds) >= RULES["min_seeds"]
    readout_unresolved = len(readout_ok_seeds) != len(SEEDS)
    if follow_up_reset:
        next_step = "research_reset_strategy_without_truth_feed"
        interpretation = "reset_followup_candidate"
    elif short_supported:
        next_step = "slow_ball_effect_only"
        interpretation = "slow_ball_effect_only_protection_failed"
    elif long_supported:
        next_step = "pause_shortening_history"
        interpretation = "longer_history_advantage"
    else:
        next_step = "distinguish_coverage_start_and_seed_differences"
        interpretation = "unresolved"
    pair_answer_by_step = {}
    for step in (1, 2, 3):
        pair_answer_by_step[str(step)] = {}
        for seed in SEEDS:
            entry = per_seed[str(seed)]
            l6 = _group_valid(entry, "L6", step, "pair_S")
            l11 = _group_valid(entry, "L11", step, "pair_S")
            pair_answer_by_step[str(step)][str(seed)] = dict(
                L6=l6, L11=l11, difference=l6 - l11)
    unresolved_reasons = dict(
        coverage_insufficient_seeds=coverage_fail_seeds,
        direction_mixed=bool(1 in direction_signs.values()
                             and -1 in direction_signs.values()),
        direction_signs={str(s): direction_signs[s] for s in SEEDS},
        amplitude_below_threshold=amplitude_seeds,
        per_seed_shortfalls=[details[str(s)]["shortfall_to_13"] for s in SEEDS],
        readout_unresolved=readout_unresolved,
        readout_unresolved_seeds=[s for s in SEEDS if s not in readout_ok_seeds],
    )
    return dict(
        version=VERSION, rules=RULES, main_hypothesis="slow_step3_L6_gt_L11",
        decision_label=label,
        shorter_supported=bool(short_supported),
        longer_supported=bool(long_supported),
        shorter_support_seeds=short_seeds,
        longer_support_seeds=long_seeds,
        readout_ok_seeds=readout_ok_seeds,
        readout_unresolved_seeds=[s for s in SEEDS if s not in readout_ok_seeds],
        readout_unresolved=readout_unresolved,
        follow_up_reset=bool(follow_up_reset),
        followup_seeds=followup_seeds,
        per_seed=details,
        unresolved_reasons=unresolved_reasons,
        pair_double_answer_by_step=pair_answer_by_step,
        interpretation=interpretation,
        next_step=next_step,
        training_permission=False,
        only_l6_vs_l11=True,
        no_all_length_optimality_claim=True,
        intervention_not_deployable=True,
    )


# ---------------------------------------------------------------------------
# New-domain evaluator with alignable state diagnostics


def _empty_arrays(n):
    return dict(
        xy=[], valid=[], targets=[], reject={k: [] for k in s723.REJECT_KEYS},
        hits=[],
    )


def _finalize_arrays(parts, n):
    xy = torch.cat(parts["xy"], 0)
    valid = torch.cat(parts["valid"], 0)
    reject = {k: torch.cat(parts["reject"][k], 0) for k in s723.REJECT_KEYS}
    hits = torch.cat(parts["hits"], 0)
    _require(xy.shape[0] == n and xy.shape[1:] == (HORIZON, 2), "xy shape")
    _require(valid.shape == (n, HORIZON) and hits.shape == (n, HORIZON),
             "mask shape")
    reject_any = torch.stack([reject[k] for k in s723.REJECT_KEYS], -1).any(-1)
    _require(torch.equal(valid, ~reject_any), "rejection flags mismatch")
    return dict(xy=xy, valid=valid, hits=hits, reject=reject)


def _decoded_batch_builder(base, start, end, device, probe, energy, preds):
    n = end - start
    parts = _empty_arrays(n)
    for h in range(HORIZON):
        xy, flags = _decode_z(preds[:, h], probe, energy)
        valid = torch.isfinite(xy).all(-1)
        _require(bool((valid | xy.isnan().all(-1)).all()),
                 "malformed rejection coordinates")
        target = base["targets"][h][start:end].double()
        hit = valid & ((xy - target).norm(dim=-1) <= RADIUS_M)
        parts["xy"].append(xy.double().cpu())
        parts["valid"].append(valid.cpu())
        parts["hits"].append(hit.cpu())
        for k in s723.REJECT_KEYS:
            parts["reject"][k].append(flags[k].cpu().bool())
    return dict(
        xy=torch.stack(parts["xy"], 1),
        valid=torch.stack(parts["valid"], 1),
        hits=torch.stack(parts["hits"], 1),
        reject={k: torch.stack(parts["reject"][k], 1) for k in s723.REJECT_KEYS},
    )


def _append_arrays(dst, src):
    dst["xy"].append(src["xy"])
    dst["valid"].append(src["valid"])
    dst["hits"].append(src["hits"])
    for k in s723.REJECT_KEYS:
        dst["reject"][k].append(src["reject"][k])


def _new_empty_acc():
    return dict(
        xy=[], valid=[], hits=[], reject={k: [] for k in s723.REJECT_KEYS},
    )


def _concat_acc(acc):
    return dict(
        xy=torch.cat(acc["xy"], 0),
        valid=torch.cat(acc["valid"], 0),
        hits=torch.cat(acc["hits"], 0),
        reject={k: torch.cat(acc["reject"][k], 0) for k in s723.REJECT_KEYS},
    )


def _append_stats(store, key_prefix, speed, values):
    store.setdefault(key_prefix, {}).setdefault(speed, []).append(values)


def _finalize_stats(store):
    out = {}
    for key, by_speed in store.items():
        out[key] = {}
        for speed, vals in by_speed.items():
            tensor = torch.cat(vals, 0) if vals else torch.empty(0, dtype=torch.double)
            out[key][speed] = _summary_stats(tensor)
    return out


def _prediction_mse(store, group, step, speed, err):
    for name, sl in (("raw4", slice(0, 4)), ("learned", slice(4, 16))):
        mse = err[:, sl].square().flatten(1).mean(1)
        _append_stats(store, f"{group}.step{step}.{name}.mse", speed, mse)


def _state_metrics(store, mode, checkpoint, speed, a, b):
    ad = a.double()
    bd = b.double()
    diff = ad - bd
    diff_rms = diff.square().flatten(1).mean(1).sqrt()
    a_rms = ad.square().flatten(1).mean(1).sqrt()
    b_rms = bd.square().flatten(1).mean(1).sqrt()
    dot = (ad * bd).flatten(1).sum(1)
    denom = a_rms * b_rms * (HIDDEN * FEATURE_SIDE * FEATURE_SIDE)
    cosine = torch.where(denom > 0, dot / denom,
                         torch.full_like(dot, float("nan")))
    for metric, values in (("diff_rms", diff_rms), ("mode_rms", a_rms),
                           ("l6_rms", b_rms), ("cosine", cosine)):
        _append_stats(store, f"{mode}.{checkpoint}.{metric}", speed, values)


def _decoded_arrays_model(base, model, probe, encoded, device, batch_size=BATCH,
                          need_state=False, compute_readout=False):
    energy = v724.readout.template_energy(probe)
    n = base["n"]
    group_acc = {g: _new_empty_acc() for g in GROUPS}
    state_acc = {}
    delta_acc = {}
    mse_acc = {}
    readout_acc = _new_empty_acc() if compute_readout else None
    checks = dict(reset_equal_l6=True, reset_prefix_nonzero=True,
                  half_executed=True, half_prefix_nonzero=True,
                  half_decay_applied=True,
                  first_step_identity_ok=True, first_step_identity_max_abs=0.0,
                  state_checks=True)
    meta = base.get("meta")
    speed = base["slow"]
    for start in range(0, n, batch_size):
        end = min(start + batch_size, n)
        b = end - start
        enc_cpu = encoded[start:end]
        enc = enc_cpu.to(device)
        local_track = {}
        outputs = {}
        for group in GROUPS:
            if group in HISTORY_GROUPS:
                L = LENGTHS[group]
                hist = enc[:, 11 - L:11]
                track = need_state and group in STATE_GROUPS
                reset = False
                half = False
            elif group == "RESET":
                hist = enc[:, 0:11]
                track = need_state
                reset = True
                half = False
            elif group == "HALF":
                hist = enc[:, 0:11]
                track = need_state
                reset = False
                half = True
            else:
                raise ValueError("unknown group")
            result = run_history(model, hist, reset=reset, half=half, track=track)
            outputs[group] = result
            decoded = _decoded_batch_builder(
                base, start, end, device, probe, energy, result["preds"])
            _append_arrays(group_acc[group], decoded)
            if compute_readout:
                pass
            # Prediction MSE vs true target encoding (CPU FP64).
            for h in range(HORIZON):
                pred_cpu = result["preds"][:, h].detach().double().cpu()
                true_cpu = enc_cpu[:, 11 + h].double()
                err = pred_cpu - true_cpu
                for speed_name, mask in (("slow", speed[start:end]),
                                         ("fast", ~speed[start:end])):
                    sel = mask
                    if bool(sel.any()):
                        _prediction_mse(mse_acc, group, h + 1, speed_name,
                                        err[sel])
            if group in STATE_GROUPS and track:
                local_track[group] = result
                if group == "RESET":
                    prefix = result["prefix_state"]
                    checks["reset_prefix_nonzero"] = bool(
                        checks["reset_prefix_nonzero"]
                        and prefix is not None
                        and float(prefix.abs().max()) > 0.0)
                if group == "HALF":
                    checks["half_executed"] = bool(
                        checks["half_executed"] and result["half"] is True
                        and result["reset"] is False)
                    prefix = result["prefix_state"]
                    checks["half_prefix_nonzero"] = bool(
                        checks["half_prefix_nonzero"]
                        and prefix is not None
                        and float(prefix.abs().max()) > 0.0)
        # First-step L6/L11 shared-last-feature identity.
        p6 = outputs["L6"]["preds"][:, 0].double()
        p11 = outputs["L11"]["preds"][:, 0].double()
        d6 = outputs["L6"]["deltas"][:, 0].double()
        d11 = outputs["L11"]["deltas"][:, 0].double()
        pred_diff = p6 - p11
        delta_diff = d6 - d11
        ident_abs = float((pred_diff - delta_diff).abs().max())
        checks["first_step_identity_max_abs"] = max(
            checks["first_step_identity_max_abs"], ident_abs)
        if not bool(torch.allclose(pred_diff, delta_diff,
                                   atol=IDENTITY_ATOL, rtol=IDENTITY_RTOL)):
            checks["first_step_identity_ok"] = False
        # Reset exact equivalence against L6 (states, deltas, predictions).
        if need_state:
            out_l6 = outputs["L6"]
            out_reset = outputs["RESET"]
            same = (torch.equal(out_l6["preds"], out_reset["preds"])
                    and torch.equal(out_l6["deltas"], out_reset["deltas"]))
            if same:
                same = all(torch.equal(a, b) for a, b in
                           zip(out_l6["states"], out_reset["states"], strict=True))
            if not same:
                checks["reset_equal_l6"] = False
            # HALF must actually scale the post-prefix state by 0.5.
            half_pre = outputs["HALF"]["states"][0]
            l11_pre = outputs["L11"]["states"][0]
            if not (float(l11_pre.abs().max()) > 0.0
                    and torch.equal(half_pre, 0.5 * l11_pre)
                    and not torch.equal(half_pre, l11_pre)):
                checks["half_decay_applied"] = False
            # State diagnostics vs L6 for L11/RESET/HALF.
            for mode in ("L11", "RESET", "HALF"):
                mout = outputs[mode]
                if len(mout["states"]) != len(CHECKPOINT_NAMES):
                    checks["state_checks"] = False
                    continue
                for ci, cp_name in enumerate(CHECKPOINT_NAMES):
                    a_cpu = mout["states"][ci].detach().cpu()
                    b_cpu = out_l6["states"][ci].detach().cpu()
                    for speed_name, mask in (("slow", speed[start:end]),
                                             ("fast", ~speed[start:end])):
                        if bool(mask.any()):
                            _state_metrics(
                                state_acc, mode, cp_name, speed_name,
                                a_cpu[mask], b_cpu[mask])
                for h in range(HORIZON):
                    md = mout["deltas"][:, h].detach().double().cpu()
                    ld = out_l6["deltas"][:, h].detach().double().cpu()
                    diff = md - ld
                    rms = diff.square().flatten(1).mean(1).sqrt()
                    for speed_name, mask in (("slow", speed[start:end]),
                                             ("fast", ~speed[start:end])):
                        if bool(mask.any()):
                            _append_stats(
                                delta_acc,
                                f"{mode}.step{h + 1}.delta_diff_rms",
                                speed_name, rms[mask])
        if compute_readout:
            dec_true = _decoded_batch_builder(
                base, start, end, device, probe, energy,
                torch.stack([enc[:, 11 + h] for h in range(HORIZON)], 1))
            _append_arrays(readout_acc, dec_true)
    _require(checks["reset_equal_l6"], "RESET does not equal L6")
    _require(checks["reset_prefix_nonzero"], "RESET prefix updates did not run")
    _require(checks["half_executed"] and checks["half_prefix_nonzero"],
             "HALF path did not execute")
    _require(checks["half_decay_applied"], "HALF decay was not applied")
    _require(checks["first_step_identity_ok"], "first-step L6/L11 identity failed")
    _require(checks["state_checks"], "state checkpoint inventory failed")
    arrays = {g: _concat_acc(group_acc[g]) for g in GROUPS}
    if compute_readout:
        arrays["real"] = _concat_acc(readout_acc)
    out = dict(arrays=arrays, checks=checks)
    if need_state:
        # Verify decoded RESET/L6 coordinates, validity and rejection flags.
        l6, rs = arrays["L6"], arrays["RESET"]
        _require(torch.equal(l6["valid"], rs["valid"])
                 and torch.equal(l6["hits"], rs["hits"])
                 and all(torch.equal(l6["reject"][k], rs["reject"][k])
                         for k in s723.REJECT_KEYS),
                 "RESET/L6 decoded mismatch")
        both = l6["valid"]
        if bool(both.any()):
            _require(torch.equal(l6["xy"][both], rs["xy"][both]),
                     "RESET/L6 coordinate mismatch")
        out["state_diagnostics"] = dict(
            checkpoints=list(CHECKPOINT_NAMES),
            states=_finalize_stats(state_acc),
            delta_diff=_finalize_stats(delta_acc),
            prediction_mse=_finalize_stats(mse_acc),
        )
    else:
        out["prediction_mse"] = _finalize_stats(mse_acc)
    if compute_readout:
        real = arrays["real"]
        out["real_readout"] = summarize_single_only(base, real)
    return out


def summarize_single_only(base, arrays):
    steps = {}
    for step_idx in range(HORIZON):
        block = {}
        for name, mask in (("overall", torch.ones(base["n"], dtype=torch.bool)),
                           ("slow", base["slow"]), ("fast", ~base["slow"])):
            block[name] = _single_metrics(base, arrays, step_idx, mask)
        steps[str(step_idx + 1)] = dict(single=block)
    total = base["n"] * HORIZON
    valid = int(arrays["valid"].sum())
    hits = int(arrays["hits"].sum())
    return dict(steps=steps, total=total, valid=valid, hits=hits,
                all_valid=bool(arrays["valid"].all()),
                all_hit=bool(arrays["hits"].all()),
                ok=bool(arrays["valid"].all() and arrays["hits"].all()))


def evaluate_new_domain(model, probe, base, encoded, batch_size=BATCH,
                        need_state=True):
    require(not model.training and not any(p.requires_grad for p in model.parameters()),
            "freeze model")
    require(all(torch.isfinite(p).all() for p in model.parameters()), "nonfinite model")
    require(all(torch.isfinite(t).all() for t in probe), "nonfinite probe")
    device = next(model.parameters()).device
    res = _decoded_arrays_model(
        base, model, probe, encoded, device, batch_size=batch_size,
        need_state=need_state, compute_readout=True)
    arrays = res["arrays"]
    groups = {g: summarize_arrays(base, arrays[g], base["pairs_S"])
              for g in GROUPS}
    # Attach prediction MSE to each group.
    diag = res.get("state_diagnostics")
    if diag is not None:
        pred_mse = diag.pop("prediction_mse")
        for g in GROUPS:
            block = {}
            for step in (1, 2, 3):
                block[str(step)] = {}
                for sp in ("slow", "fast"):
                    block[str(step)][sp] = {
                        name: pred_mse[f"{g}.step{step}.{name}.mse"][sp]
                        for name in ("raw4", "learned")}
            groups[g]["prediction_mse"] = block
    else:
        pred_mse = res["prediction_mse"]
        for g in GROUPS:
            block = {}
            for step in (1, 2, 3):
                block[str(step)] = {}
                for sp in ("slow", "fast"):
                    block[str(step)][sp] = {
                        name: pred_mse[f"{g}.step{step}.{name}.mse"][sp]
                        for name in ("raw4", "learned")}
            groups[g]["prediction_mse"] = block
    comparisons = compare_groups(base, arrays)
    descriptive = {}
    if base.get("meta") is not None and base["n"] == ROWS:
        meta = base["meta"]
        directions = meta["directions"]
        quadrants = meta["quadrants"]
        for grouping_name, values, counts in (
                ("direction", directions, 4), ("quadrant", quadrants, 4)):
            block = {}
            for idx in range(counts):
                pair_ids = [i for i, v in enumerate(values) if v == idx]
                l6_states = _pair_state_codes(arrays["L6"], 2, [
                    (2 * i, 2 * i + 1) for i in pair_ids])
                l11_states = _pair_state_codes(arrays["L11"], 2, [
                    (2 * i, 2 * i + 1) for i in pair_ids])
                rows = [r for i in pair_ids for r in (2 * i, 2 * i + 1)]
                slow6 = int(arrays["L6"]["hits"][rows, 2][base["slow"][rows]].sum())
                slow11 = int(arrays["L11"]["hits"][rows, 2][base["slow"][rows]].sum())
                fast6 = int(arrays["L6"]["hits"][rows, 2][~base["slow"][rows]].sum())
                fast11 = int(arrays["L11"]["hits"][rows, 2][~base["slow"][rows]].sum())
                dbl6 = int((l6_states == 0).sum())
                dbl11 = int((l11_states == 0).sum())
                block[str(idx)] = dict(
                    pairs=len(pair_ids),
                    slow_hits_L6=slow6, slow_hits_L11=slow11,
                    slow_diff=slow6 - slow11,
                    fast_hits_L6=fast6, fast_hits_L11=fast11,
                    fast_diff=fast6 - fast11,
                    double_L6=dbl6, double_L11=dbl11,
                    double_diff=dbl6 - dbl11,
                )
            descriptive[f"{grouping_name}_step3"] = block
        dq = {}
        for d in range(4):
            for q in range(4):
                pair_ids = [i for i in range(PAIRS)
                            if directions[i] == d and quadrants[i] == q]
                _require(len(pair_ids) == 8, "direction quadrant pair count")
                rows = [r for i in pair_ids for r in (2 * i, 2 * i + 1)]
                slow6 = int(arrays["L6"]["hits"][rows, 2][base["slow"][rows]].sum())
                slow11 = int(arrays["L11"]["hits"][rows, 2][base["slow"][rows]].sum())
                fast6 = int(arrays["L6"]["hits"][rows, 2][~base["slow"][rows]].sum())
                fast11 = int(arrays["L11"]["hits"][rows, 2][~base["slow"][rows]].sum())
                dq[f"{d}/{q}"] = dict(
                    pairs=len(pair_ids),
                    slow_hits_L6=slow6, slow_hits_L11=slow11,
                    slow_diff=slow6 - slow11,
                    fast_hits_L6=fast6, fast_hits_L11=fast11,
                    fast_diff=fast6 - fast11,
                )
        descriptive["direction_quadrant_step3"] = dq
        # Maximal length curve summary.
        curve = {}
        for g in ("L2", "L4", "L6", "L8", "L11"):
            curve[g] = dict(
                slow_h3_hits=groups[g]["steps"]["3"]["single"]["slow"]["hits"],
                fast_h3_hits=groups[g]["steps"]["3"]["single"]["fast"]["hits"],
                S_h3_double=groups[g]["steps"]["3"]["S"]["double_count"],
                by_step={
                    step: dict(
                        slow_hits=groups[g]["steps"][step]["single"]["slow"]["hits"],
                        fast_hits=groups[g]["steps"][step]["single"]["fast"]["hits"],
                        S_double=groups[g]["steps"][step]["S"]["double_count"],
                    ) for step in ("1", "2", "3")},
            )
        descriptive["length_curve"] = curve
        l6_half = groups["HALF"]["steps"]["3"]["single"]["slow"]["hits"]
        l6_v = groups["L6"]["steps"]["3"]["single"]["slow"]["hits"]
        l11_v = groups["L11"]["steps"]["3"]["single"]["slow"]["hits"]
        descriptive["half_slow_h3_between"] = bool(
            min(l6_v, l11_v) <= l6_half <= max(l6_v, l11_v))
        descriptive["half_slow_h3"] = dict(
            HALF=l6_half, L6=l6_v, L11=l11_v)
    res["groups"] = groups
    res["comparisons"] = comparisons
    res["descriptive"] = descriptive
    return res


def evaluate_bridge_group(model, probe, base, encoded, which, batch_size=BATCH):
    require(not model.training and not any(p.requires_grad for p in model.parameters()),
            "freeze model")
    require(all(torch.isfinite(p).all() for p in model.parameters()), "nonfinite model")
    require(all(torch.isfinite(t).all() for t in probe), "nonfinite probe")
    dev = next(model.parameters()).device
    spec = OLD_BRIDGE_SLICES[which]
    acc = _new_empty_acc()
    n = base["n"]
    energy = v724.readout.template_energy(probe)
    for start in range(0, n, batch_size):
        end = min(start + batch_size, n)
        enc = encoded[start:end].to(dev)
        hist_slice = spec["history"]
        hist = enc[:, hist_slice]
        # For Y, [5:11] has length 6; for X [0:6]; for Z [0:11].
        out = run_history(model, hist)
        dec = _decoded_batch_builder(base, start, end, dev, probe, energy,
                                     out["preds"])
        _append_arrays(acc, dec)
    arrays = _concat_acc(acc)
    return arrays


# ---------------------------------------------------------------------------
# Old bridge summaries/comparison and decision support helpers


def summarize_bridge(base, arrays, pairs_s, pairs_o):
    return summarize_arrays(base, arrays, pairs_s, pairs_o)


def pair_masks_new(arrays, step_idx, pairs):
    left = torch.tensor([p[0] for p in pairs], dtype=torch.long)
    right = torch.tensor([p[1] for p in pairs], dtype=torch.long)
    valid = arrays["valid"][:, step_idx]
    hits = arrays["hits"][:, step_idx]
    answered = valid[left] & valid[right]
    double = hits[left] & hits[right]
    return dict(valid=answered.tolist(), double=double.tolist())


def _block_match(errors, label, got, expected):
    if got != expected:
        errors.append(f"{label}: got={got!r} expected={expected!r}")


def compare_bridge_block(computed_block, archived_block, label):
    """Compare integer counts and pair counts required by section 3."""
    errors = []
    for scope in ("overall", "slow", "fast"):
        c = computed_block["single"][scope]
        a = archived_block["single"][scope]
        for key in ("valid", "hits", "rejections"):
            _block_match(errors, f"{label}.{scope}.{key}", c[key], a[key])
    for pair in ("S", "O"):
        c = computed_block[pair]
        a = archived_block[pair]
        for key in ("n_pairs", "pair_valid", "double_count"):
            _block_match(errors, f"{label}.{pair}.{key}", c[key], a[key])
    if errors:
        raise ValueError("old bridge block mismatch: " + "; ".join(errors[:8]))
    return True


def compare_bridge_masks(computed_masks, archived_masks, label):
    for key in ("valid", "double"):
        got = computed_masks[key]
        expected = archived_masks[key]
        if list(got) != list(expected):
            raise ValueError(f"old bridge mask mismatch: {label}.{key}")
    return True


def bridge_decomposition(base_x, base_y, base_z, arrays_x, arrays_y, arrays_z):
    """All-row signed hit differences and coverage/rejection controls."""
    out = {}
    for step_idx in range(HORIZON):
        step = str(step_idx + 1)
        block = {}
        masks = {
            "overall": torch.ones(base_x["n"], dtype=torch.bool),
            "slow": base_x["slow"],
            "fast": ~base_x["slow"],
        }
        for scope, mask in masks.items():
            hits_x = arrays_x["hits"][mask, step_idx]
            hits_y = arrays_y["hits"][mask, step_idx]
            hits_z = arrays_z["hits"][mask, step_idx]
            d_xz = int(hits_x.sum() - hits_z.sum())
            d_xy = int(hits_x.sum() - hits_y.sum())
            d_yz = int(hits_y.sum() - hits_z.sum())
            _require(d_xz == d_xy + d_yz, "bridge decomposition algebra")
            def single_cmp(a_arrays, b_arrays):
                a_valid = a_arrays["valid"][mask, step_idx]
                b_valid = b_arrays["valid"][mask, step_idx]
                table = cross_table(
                    torch.where(a_arrays["hits"][mask, step_idx], 0,
                                torch.where(a_valid, 1, 2)),
                    torch.where(b_arrays["hits"][mask, step_idx], 0,
                                torch.where(b_valid, 1, 2)))
                return compare_cross(table)
            block[scope] = dict(
                hits=dict(X=int(hits_x.sum()), Y=int(hits_y.sum()),
                          Z=int(hits_z.sum())),
                valid=dict(
                    X=int(arrays_x["valid"][mask, step_idx].sum()),
                    Y=int(arrays_y["valid"][mask, step_idx].sum()),
                    Z=int(arrays_z["valid"][mask, step_idx].sum())),
                rejections=dict(
                    X={k: int(arrays_x["reject"][k][mask, step_idx].sum())
                       for k in s723.REJECT_KEYS},
                    Y={k: int(arrays_y["reject"][k][mask, step_idx].sum())
                       for k in s723.REJECT_KEYS},
                    Z={k: int(arrays_z["reject"][k][mask, step_idx].sum())
                       for k in s723.REJECT_KEYS}),
                X_minus_Z=d_xz, X_minus_Y=d_xy, Y_minus_Z=d_yz,
                algebra_ok=True,
                comparisons=dict(
                    X_vs_Z=single_cmp(arrays_x, arrays_z),
                    X_vs_Y=single_cmp(arrays_x, arrays_y),
                    Y_vs_Z=single_cmp(arrays_y, arrays_z)),
            )
        # S/O pair common-answer and rejection controls.
        for pname, pairs in (("S", base_x["pairs_S"]), ("O", base_x["pairs_O"])):
            cx = _pair_state_codes(arrays_x, step_idx, pairs)
            cy = _pair_state_codes(arrays_y, step_idx, pairs)
            cz = _pair_state_codes(arrays_z, step_idx, pairs)
            block[pname] = dict(
                X_minus_Z=compare_cross(cross_table(cx, cz)),
                X_minus_Y=compare_cross(cross_table(cx, cy)),
                Y_minus_Z=compare_cross(cross_table(cy, cz)),
            )
        out[step] = block
    return out


def native_forward_check(model, probe, base, images, encoded, device,
                         batch_size=BATCH):
    """Compare fixed-batch kernel features with independent native forward."""
    probe = tuple(t.to(device) for t in probe)
    energy = v724.readout.template_energy(probe)
    n = base["n"]
    results = {}
    max_feature_abs = 0.0
    max_coord_abs = 0.0
    for group in HISTORY_GROUPS:
        L = LENGTHS[group]
        got_xy = []
        nat_xy = []
        group_feat = 0.0
        for start in range(0, n, batch_size):
            end = min(start + batch_size, n)
            enc = encoded[start:end, 11 - L:11].to(device)
            fixed = run_history(model, enc)["preds"]
            native = model(images[start:end, 11 - L:11].to(device), horizon=HORIZON)
            _require(torch.allclose(fixed, native, atol=IDENTITY_ATOL,
                                    rtol=IDENTITY_RTOL),
                     f"native forward feature mismatch: {group}")
            diff = float((fixed - native).abs().max())
            group_feat = max(group_feat, diff)
            for h in range(HORIZON):
                xy_f, fl_f = _decode_z(fixed[:, h], probe, energy)
                xy_n, fl_n = _decode_z(native[:, h], probe, energy)
                vf = torch.isfinite(xy_f).all(-1)
                vn = torch.isfinite(xy_n).all(-1)
                _require(torch.equal(vf, vn), f"native valid mismatch: {group}")
                for k in s723.REJECT_KEYS:
                    _require(torch.equal(fl_f[k], fl_n[k]),
                             f"native reject mismatch: {group}.{k}")
                target = base["targets"][h][start:end].double()
                hf = vf & ((xy_f - target).norm(dim=-1) <= RADIUS_M)
                hn = vn & ((xy_n - target).norm(dim=-1) <= RADIUS_M)
                _require(torch.equal(hf, hn), f"native hit mismatch: {group}")
                both = vf & vn
                if bool(both.any()):
                    max_coord_abs = max(max_coord_abs,
                                        float((xy_f[both] - xy_n[both]).abs().max()))
                got_xy.append(xy_f)
                nat_xy.append(xy_n)
        max_feature_abs = max(max_feature_abs, group_feat)
        results[group] = dict(feature_max_abs=group_feat)
    return dict(groups=results, feature_max_abs=max_feature_abs,
                coord_max_abs=max_coord_abs)


def synthetic_checks():
    """Public logical boundary checks for self-test/preflight."""
    # Main 12/13/14 boundary: candidate hits, reference misses; all valid.
    for d, expected in ((12, False), (13, True), (14, True)):
        table = [[0, d, 0], [0, PAIRS - d, 0], [0, 0, 0]]
        c = compare_cross(table, k=13)
        _require(c["passed"] is expected, f"main boundary {d}")
    # Protection +6/+7/+8 boundary.
    for d, expected in ((6, False), (7, True), (8, True)):
        table = [[0, d, 0], [0, PAIRS - d, 0], [0, 0, 0]]
        _require(compare_cross(table, k=7)["passed"] is expected,
                 f"gain boundary {d}")
    # Protection floor -7/-6/-5 boundary: reference has hits, candidate none.
    for ref_hits, expected in ((7, False), (6, True), (5, True)):
        table = [[0, 0, 0],
                 [ref_hits, PAIRS - ref_hits, 0], [0, 0, 0]]
        c = compare_cross(table, k=-6)
        _require(c["d"] == -ref_hits and c["passed"] is expected,
                 f"floor boundary {-ref_hits}")
    # Missing lower bound direction (raw/common pass, lower fails).
    table = [[0, 13, 0], [0, 114, 1], [0, 0, 0]]
    c = compare_cross(table, k=13)
    _require(c["d"] == 13 and c["c"] == 13 and c["reference_missing"] == 1
             and c["lower"] == 12 and not c["passed"]
             and c["coverage_sensitive"], "missing bound direction")
    # Reverse of the same table uses transposed rows/columns.
    rev = compare_cross(transpose_table(table), k=13)
    _require(rev["d"] == -13 and rev["candidate_missing"] == 1,
             "reverse bound direction")
    # 121/122/123 validity boundary.
    for valid, expected in ((121, False), (122, True), (123, True)):
        _require((valid >= RULES["min_valid"]) is expected,
                 f"valid boundary {valid}")
    # 3/5 vs 4/5 support.
    _require((3 >= RULES["min_seeds"]) is False
             and (4 >= RULES["min_seeds"]) is True, "seed boundary")
    # Three-state table sums, transitions and transpose.
    table3 = [[10, 2, 1], [3, 100, 4], [2, 1, 5]]
    _require(sum(map(sum, table3)) == 128, "table total")
    c3 = compare_cross(table3)
    _require(c3["total"] == 128 and c3["candidate_valid"] == table3[0][0]
             + table3[0][1] + table3[0][2] + table3[1][0] + table3[1][1]
             + table3[1][2], "candidate valid sum")
    _require(sum(map(sum, transpose_table(table3))) == 128, "transpose total")
    return dict(boundaries=True)


if __name__ == "__main__":
    print(json.dumps(fixture_audit(), indent=2, allow_nan=False))
