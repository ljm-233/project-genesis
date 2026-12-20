# SPDX-FileCopyrightText: 2026 ljm-233
# SPDX-License-Identifier: AGPL-3.0-only
"""V7.2.4 frozen diagnostic: spatial signal, speed, internal state and H5 swaps.

Only public fixtures are used by this module.  Formal archive access lives in
motion_v724_run.py behind the staged lock protocol.
"""
from collections import Counter
from hashlib import sha256
import json
from copy import deepcopy
from functools import lru_cache
from time import perf_counter
from statistics import fmean

import torch

from experiments import motion_v2_data as base_data
from experiments import motion_v2_data as v2data
from experiments import motion_v61_score as readout
from experiments import motion_v710 as old
from experiments import motion_v716_data as v716
from experiments import motion_v721 as v721
from experiments import motion_v723_data as d723
from experiments import motion_v723_score as s723
from experiments import two_frame_motion as v1
from experiments.motion_v2_data import frame_hash, ordered_hash, require

VERSION = "genesis-motion-v7.2.4"
BASE = "7a98d998750e3c723926f2dfec0212d7f0f77913"
TARGET_BRANCH = "experiment/motion-v7-2-3"
OLD_VERSION = "genesis-motion-v7.2.3"
OLD_BASE = "0eaaba41996dfb8cee36d3084d28fa5ed32af170"
OLD_COMMIT = "7a98d998750e3c723926f2dfec0212d7f0f77913"
OLD_SUMMARY_SHA256 = "bd23a0a2d8c1e47cd7dd2e090d9ca64f5552df41d099741403b121eaf211296a"
OLD_PLAN_PIN = "8c463e7bbfbbdb1f3f2f62a1b4c69e4f169058d932c60f2622a995a33db5b24a"
OLD_BINDING_PIN = "fda504238502e09f26d0c4be56c1a86c1b84a4382f3e93620eb7562658a83a4f"
CENTER_HALF_TICKS = (24, 48)
ARMS = ("A", "B", "C", "D")
SEEDS = (1, 2, 3, 4, 5)
CONDITIONS = ("clear", "noise_72401", "noise_72402")
NOISE_SEEDS = (72401, 72402)
NOISE_SCALE = .06
HISTORY = 6
HORIZON = 8
RADIUS_M = .25
BRANCHES = ("PP", "TP", "PT", "TT")

# Public fixture audit constants fixed by the design.
EXPECTED_HISTORY_HASH = "1eb31954f3e821c1176fb51df8bcfdf34d4058fa2b119ec23c7d8284a461dd9f"
EXPECTED_FULL_HASH = "75c47c006eb24a57ad3758e38d2e5da745a11af6ee1357b3ee2ad6c744854019"
EXPECTED_PATHS = 200
EXPECTED_PAIRS = 100
EXPECTED_UNIQUE_HISTORIES = 200
EXPECTED_UNIQUE_CLEAN_IMAGES = 345
EXPECTED_OLD_DOMAIN_TOTAL = 1600
EXPECTED_OLD_DOMAIN_UNIQUE = 3080
EXPECTED_OLD_DOMAIN_OVERLAP = 0
EXPECTED_NEIGHBOR_IMAGES = 100
EXPECTED_NEIGHBOR_UNIQUE = 45
EXPECTED_NEIGHBOR_OLD_OVERLAP = 0
EXPECTED_NEIGHBOR_NEW_OVERLAP = 45
EXPECTED_OLD_COUNTS = {
    "clear": {"A": 910, "B": 280, "C": 209, "D": 269},
    "noisy": {"A": 117, "B": 426, "C": 330, "D": 432},
}
EXPECTED_OLD_VERDICT = {
    "task_pass": False,
    "clean_teacher_benefit": False,
    "supporting_main_seeds": [],
    "supporting_clean_teacher_seeds": [],
    "min_seeds": 4,
    "outcome": "task_fail_retain_A_clear_control",
    "h8_separate_report": True,
}

RULES = dict(
    radius_m=RADIUS_M,
    horizon=HORIZON,
    history=HISTORY,
    pairs=EXPECTED_PAIRS,
    windows=EXPECTED_PATHS,
    batch=24,
    tail_batch=8,
    seeds=list(SEEDS),
    arms=list(ARMS),
    conditions=list(CONDITIONS),
    noise_seeds=list(NOISE_SEEDS),
    noise_scale=NOISE_SCALE,
    min_seeds=4,
    common_min_pairs=95,
    reproduce_loss_pairs=5,
    spatial_ratio_max=.90,
    scale_ratio_low=.95,
    scale_ratio_high=1.05,
    noise_ratio_max=.90,
    early_gap_loss_pairs=5,
    early_preserved_loss=2,
    late_double_loss_pairs=10,
    h6_localization_loss=2,
    recovery_gain_pairs=10,
    recovery_lead_pairs=5,
    c_minus_d_gap_reduction=5,
    reference_decline_max=2,
    ceiling_pairs=95,
    h5_consumed_index=4,
    h6_prediction_index=5,
    ratio_floor=1e-8,
)


def _require(ok, message):
    require(bool(ok), message)


def _sha_text(value):
    return sha256(str(value).encode()).hexdigest()


def _json_digest(obj):
    return sha256(json.dumps(obj, sort_keys=True, allow_nan=False).encode()).hexdigest()


def _tensor_digest(tensor):
    raw = tensor.detach().cpu().contiguous().reshape(-1).view(torch.uint8).reshape(-1)
    digest = sha256()
    step = 1 << 20
    for start in range(0, raw.numel(), step):
        digest.update(bytes(raw[start:start + step].tolist()))
    return digest.hexdigest()


def _summary_stats(values):
    if not torch.is_tensor(values):
        values = torch.as_tensor(values, dtype=torch.float64)
    values = values.detach().cpu().double().reshape(-1)
    finite = torch.isfinite(values)
    n_null = int((~finite).sum())
    vals = values[finite]
    if len(vals) == 0:
        return dict(n=int(len(values)), n_valid=0, median=None, p95=None,
                    null_count=n_null)
    return dict(n=int(len(values)), n_valid=int(len(vals)),
                median=float(torch.quantile(vals, .5)),
                p95=float(torch.quantile(vals, .95)), null_count=n_null)


def _ratio_or_null(num, den):
    return s723.ratio_or_null(num, den)


def _rms_last(x):
    return x.double().square().flatten(-3).mean(-1).sqrt()


def _rms_all(x):
    return x.double().square().mean().sqrt()


def _float_or_none(value):
    if value is None:
        return None
    value = float(value)
    return value if value == value and abs(value) != float("inf") else None


@lru_cache(maxsize=1)
def fixture_paths():
    paths = tuple(d723._pairs_for_center(CENTER_HALF_TICKS))
    require(len(paths) == EXPECTED_PATHS and len({tuple(p) for p in paths}) == EXPECTED_PATHS,
            "wrong V7.2.4 fixture paths")
    require(all(len(p) == 14 for p in paths), "short V7.2.4 path")
    return paths


def velocity_ticks(path):
    return (path[4][0] - path[3][0], path[4][1] - path[3][1])


def pairings(paths=None):
    """Return explicit S (same p4/direction slow-fast) and O (original adjacent) pairs."""
    paths = list(fixture_paths() if paths is None else paths)
    require(len(paths) % 8 == 0, "expected whole 8-row position groups")
    s = []
    by = {}
    for index, path in enumerate(paths):
        vx, vy = velocity_ticks(path)
        norm = vx ** 2 + vy ** 2
        require(norm in (1, 4), "unexpected speed in fixture")
        scale = 1 if norm == 1 else 2
        key = (path[4], (vx // scale, vy // scale))
        by.setdefault(key, []).append(index)
    for group in range(0, len(paths), 8):
        rows = paths[group:group + 8]
        p4 = rows[0][4]
        require(all(p[4] == p4 for p in rows), "position group is not contiguous")
        directions = sorted({
            (lambda v: (v[0] // (1 if v[0] ** 2 + v[1] ** 2 == 1 else 2),
                        v[1] // (1 if v[0] ** 2 + v[1] ** 2 == 1 else 2)))(
                velocity_ticks(p)) for p in rows})
        require(len(directions) == 4, "expected four directions per position")
        for direction in directions:
            ids = by[(p4, direction)]
            require(len(ids) == 2, "S pairing needs one slow and one fast row")
            speeds = sorted(((paths[i][4][0] - paths[i][3][0]) ** 2
                             + (paths[i][4][1] - paths[i][3][1]) ** 2, i)
                            for i in ids)
            require(speeds[0][0] == 1 and speeds[1][0] == 4, "S speed mismatch")
            s.append((speeds[0][1], speeds[1][1]))
    require(len(s) == len(paths) // 2 and len({i for pair in s for i in pair}) == len(paths),
            "S pairing did not cover rows once")
    o = [(index, index + 1) for index in range(0, len(paths), 2)]
    for left, right in o:
        p, q = paths[left], paths[right]
        require(p[4] == q[4], "O pair changed p4")
        vp, vq = velocity_ticks(p), velocity_ticks(q)
        require(sorted((vp[0] ** 2 + vp[1] ** 2, vq[0] ** 2 + vq[1] ** 2)) == [1, 4],
                "O pair needs one slow and one fast row")
        require(vp[0] * vq[0] + vp[1] * vq[1] < 0, "O pair is not opposite directions")
    require(len(o) == len(paths) // 2 and len({i for pair in o for i in pair}) == len(paths),
            "O pairing did not cover rows once")
    # Explicit bidirectional lookup: every original row appears in one pair,
    # with both directions recoverable without relying on adjacent rows.
    for name, pairs in (("S", s), ("O", o)):
        lookup = {}
        for pair_index, (left, right) in enumerate(pairs):
            require(left != right, f"{name} self pair")
            lookup[left] = (pair_index, 0)
            lookup[right] = (pair_index, 1)
        require(len(lookup) == len(paths)
                and all(lookup[i] == (pi, role)
                        for pi, pair in enumerate(pairs) for role, i in enumerate(pair)),
                f"{name} pairing inverse mismatch")
    s.sort()
    return s, o


@lru_cache(maxsize=1)
def _old_domain_hashes():
    frames = set()
    for anchor in d723.ANCHORS:
        for path in d723.family(*anchor):
            for point in path:
                frames.add(frame_hash(point))
    require(len(frames) == EXPECTED_OLD_DOMAIN_UNIQUE,
            "old public domain frame inventory changed")
    return frozenset(frames)


def fixture_audit():
    paths = list(fixture_paths())
    histories = [d723.history_points(p) for p in paths]
    fulls = [d723.history_points(p) + tuple(p[5:13]) for p in paths]
    history_hash = ordered_hash(histories)
    full_hash = ordered_hash(fulls)
    require(history_hash == EXPECTED_HISTORY_HASH, "history hash changed")
    require(full_hash == EXPECTED_FULL_HASH, "full history hash changed")
    unique_histories = len({tuple(h) for h in histories})
    unique_clean = len({frame_hash(point) for frame in fulls for point in frame})
    require(unique_histories == EXPECTED_UNIQUE_HISTORIES, "unique history count")
    require(unique_clean == EXPECTED_UNIQUE_CLEAN_IMAGES, "unique clean image count")
    old_hashes = _old_domain_hashes()
    new_hashes = {frame_hash(point) for frame in fulls for point in frame}
    overlap = len(new_hashes & old_hashes)
    require(overlap == EXPECTED_OLD_DOMAIN_OVERLAP, "old domain overlap changed")
    pair_s, pair_o = pairings(paths)
    return dict(
        paths=len(paths), unique_histories=unique_histories,
        unique_clean_images=unique_clean,
        history_sha256=history_hash, full14_sha256=full_hash,
        old_domain_paths=EXPECTED_OLD_DOMAIN_TOTAL,
        old_domain_unique=len(old_hashes),
        old_domain_overlap=overlap,
        pair_S=len(pair_s), pair_O=len(pair_o),
        pair_S_sha256=_json_digest(pair_s), pair_O_sha256=_json_digest(pair_o),
        conditions=list(CONDITIONS), noise_seeds=list(NOISE_SEEDS),
        noise_scale=NOISE_SCALE,
        batch=24, tail_batch=8,
    )


def neighbor_audit():
    """25 centres x four half-metre-tick neighbours; offline audit only."""
    paths = list(fixture_paths())
    positions = [paths[i][4] for i in range(0, len(paths), 8)]
    require(len(positions) == 25, "expected 25 positions")
    offsets = ((1, 0), (0, 1), (-1, 0), (0, -1))
    points = [(cx + dx, cy + dy) for cx, cy in positions for dx, dy in offsets]
    images = v1.images(points)
    require(bool(torch.isfinite(images).all()) and float(images.min()) >= 0
            and float(images.max()) <= 1, "neighbor image range")
    hashes = [frame_hash(point) for point in points]
    new_hashes = {frame_hash(point) for path in paths
                  for point in (d723.history_points(path) + tuple(path[5:13]))}
    old_hashes = _old_domain_hashes()
    unique = len(set(hashes))
    require(unique == EXPECTED_NEIGHBOR_UNIQUE, "neighbor unique inventory changed")
    require(len(set(hashes) & old_hashes) == EXPECTED_NEIGHBOR_OLD_OVERLAP,
            "neighbor old-domain overlap changed")
    require(len(set(hashes) & new_hashes) == EXPECTED_NEIGHBOR_NEW_OVERLAP,
            "neighbor new-fixture overlap changed")
    return dict(
        positions=len(positions), offsets_per_position=len(offsets),
        neighbor_images=len(points), unique_images=unique,
        pixel_min=float(images.min()), pixel_max=float(images.max()),
        neighbor_sha256=sha256(b"".join(hashes)).hexdigest(),
        old_domain_overlap=len(set(hashes) & old_hashes),
        new_fixture_overlap=len(set(hashes) & new_hashes),
        images=images,
        point_hash_lists=[[hashes[i * 4 + j].hex() for j in range(4)]
                          for i in range(len(positions))],
    )


def neighbor_images_by_position():
    out = neighbor_audit()
    return out["images"].view(25, 4, 1, 64, 64)


def make_base(paths=None):
    paths = list(fixture_paths() if paths is None else paths)
    return s723.make_base(paths, NOISE_SEEDS[0])


def _position_groups(paths):
    groups = []
    for start in range(0, len(paths), 8):
        rows = list(range(start, start + 8))
        p4 = paths[start][4]
        require(all(paths[i][4] == p4 for i in rows), "position group mismatch")
        groups.append((start, rows))
    return groups


def condition_observations(base_case):
    """Build clear and two last-frame positive-noise conditions once (CPU FP32)."""
    clean = base_case["clean"]
    paths = base_case["paths"]
    n = base_case["n"]
    groups = _position_groups(paths)
    require(n == base_case["n"] and n % 8 == 0, "bad batch grouping")
    out = {
        "clear": dict(
            observed=clean.clone(),
            stats=dict(h0_diff=dict(mean=0., rms=0., pixels=0),
                       history_diff=dict(mean=0., rms=0., pixels=0),
                       unit_sha256=None, variant_sha256=_tensor_digest(clean),
                       group_pixel_identical=True, history_unchanged=True),
        )
    }
    for seed in NOISE_SEEDS:
        gen = torch.Generator().manual_seed(seed)
        unit = torch.rand((len(groups), 1, 64, 64), generator=gen, dtype=torch.float32)
        expanded = unit.repeat_interleave(8, 0)
        observed = clean.clone()
        observed[:, 5] = old.camera(clean[:, 5], expanded * NOISE_SCALE)
        require(torch.equal(observed[:, :5], clean[:, :5]), "noise changed history")
        group_ok = True
        for start, rows in groups:
            if not torch.equal(observed[rows, 5],
                               observed[start:start + 1, 5].expand(len(rows), 1, 64, 64)):
                group_ok = False
        require(group_ok, "noise not identical within p4 group")
        diff0 = observed[:, 5].double() - clean[:, 5].double()
        diff_hist = observed.double() - clean.double()
        stats = dict(
            h0_diff=dict(mean=float(diff0.mean()), rms=float(diff0.square().mean().sqrt()),
                         pixels=int(diff0.numel())),
            history_diff=dict(mean=float(diff_hist.mean()),
                              rms=float(diff_hist.square().mean().sqrt()),
                              pixels=int(diff_hist.numel())),
            unit_sha256=_tensor_digest(unit),
            variant_sha256=_tensor_digest(observed),
            group_pixel_identical=True, history_unchanged=True,
        )
        out[f"noise_{seed}"] = dict(observed=observed, stats=stats)
    return out


def verify_condition_baselines(base_case, observations):
    """Assert pixel/analytic exact coordinate equality and static zero double hits."""
    out = {}
    for name, item in observations.items():
        observed = item["observed"]
        coords = s723._baseline_coords(base_case, observed)
        diff = (coords["pixel"] - coords["analytic"]).abs()
        max_abs = float(diff.max())
        require(max_abs == 0.0, f"{name}: pixel baseline coordinate differs")
        baseline = s723._baseline_summary(base_case, observed)
        static_hits = sum(int(block["hits"]) for block in baseline["static"].values())
        static_double = sum(int(block["double_count"]) for block in baseline["static"].values())
        require(static_hits == 0 and static_double == 0, f"{name}: static baseline nonzero")
        require(sum(int(block["hits"]) for block in baseline["analytic"].values())
                == base_case["n"] * HORIZON, "analytic baseline imperfect")
        require(sum(int(block["hits"]) for block in baseline["pixel"].values())
                == base_case["n"] * HORIZON, "pixel baseline imperfect")
        out[name] = dict(
            pixel_analytic_max_abs=0.0,
            pixel_analytic_equal=True,
            static_hits=static_hits, static_double=static_double,
            analytic_hits=base_case["n"] * HORIZON,
            pixel_hits=base_case["n"] * HORIZON,
        )
    return out


def _first_indices(paths):
    return [start for start, _ in _position_groups(paths)]


def _centers_for_positions(base_case, paths):
    first = _first_indices(paths)
    return base_case["center"][first].double(), first


def _five_way(L_clear, L_neighbors, L_query):
    # Shape [P,12,32,32] and [P,4,12,32,32]; use full learned encoding L2.
    p = L_clear.shape[0]
    cand = torch.stack([L_clear, *[L_neighbors[:, j] for j in range(4)]], 1)
    cand = cand.double().reshape(p, 5, -1)
    query = L_query.double().reshape(p, 1, -1)
    dist = (cand - query).norm(dim=-1)
    min_dist = dist.min(dim=1, keepdim=True).values
    winners = dist == min_dist
    tie = winners.sum(1) != 1
    correct = winners[:, 0] & ~tie
    return dict(
        correct=int(correct.sum()), ties=int(tie.sum()),
        wrong=int((~tie & ~winners[:, 0]).sum()), total=int(p),
        self_unique=bool(correct.all() and not bool(tie.any())),
    )


@torch.inference_mode()
def h0_metrics(model, probe, base_case, observations, neighbor_images, device,
               batch_size=24):
    require(not model.training and not any(p.requires_grad for p in model.parameters()),
            "freeze model")
    require(all(torch.isfinite(p).all() for p in model.parameters()), "nonfinite model")
    require(all(torch.isfinite(t).all() for t in probe), "nonfinite probe")
    paths = base_case["paths"]
    centers, first = _centers_for_positions(base_case, paths)
    clean_h0 = base_case["clean"][first, 5].to(device)
    black = torch.zeros((len(first), 1, 64, 64), device=device)
    neigh = neighbor_images.view(-1, 1, 64, 64).to(device)
    # Encode position images once; a 24+tail split still exercises tail code.
    def encode_positions(frames):
        chunks = []
        for start in range(0, len(frames), batch_size):
            x = frames[start:start + batch_size]
            z = model.encode_frame(x)
            require(bool(torch.isfinite(z).all()), "nonfinite H0 encoding")
            chunks.append(z.detach().cpu())
        return torch.cat(chunks, 0)

    z_clear = encode_positions(clean_h0)
    z_black = encode_positions(black)
    z_neighbors = []
    for start in range(0, len(neigh), batch_size):
        z = model.encode_frame(neigh[start:start + batch_size])
        require(bool(torch.isfinite(z).all()), "nonfinite neighbor encoding")
        z_neighbors.append(z.detach().cpu())
    z_neighbors = torch.cat(z_neighbors, 0).view(len(first), 4, 16, 32, 32)
    L_clear = z_clear[:, 4:].double()
    L_black = z_black[:, 4:].double()
    L_neigh = z_neighbors[:, :, 4:].double()
    # Old-style ball/background region diagnostics on the clear H0 true ball.
    region_masks = s723._region_masks(clean_h0.cpu())
    region_masks = {
        "ball": region_masks,
        "background": ~region_masks,
    }
    region_cells = {
        name: float(mask.double().sum((-1, -2)).mean()) for name, mask in region_masks.items()
    }
    def region_block(L_query, L_noise):
        out = {}
        for rname, mask in region_masks.items():
            clear_r = s723._region_rms(L_clear, mask)
            noise_r = s723._region_rms(L_noise - L_query, mask)
            signal_r = s723._region_rms(L_query - L_black, mask)
            ratio_r = _ratio_or_null(noise_r, signal_r)
            out[rname] = dict(
                clear_rms=_summary_stats(clear_r),
                noise_diff_rms=_summary_stats(noise_r),
                signal_rms=_summary_stats(signal_r),
                ratio=_summary_stats(ratio_r),
            )
        return dict(regions=out, feature_cells_mean=region_cells)
    S = _rms_last(L_clear - L_black)
    P_dirs = _rms_last(L_clear.unsqueeze(1) - L_neigh)
    P = P_dirs.mean(1)
    energy = readout.template_energy(probe)

    out = {}
    for name, item in observations.items():
        noisy_h0 = item["observed"][first, 5].to(device)
        z_noisy = encode_positions(noisy_h0)
        L_noisy = z_noisy[:, 4:].double()
        N = _rms_last(L_noisy - L_clear)
        NS = _ratio_or_null(N, S)
        NP = _ratio_or_null(N, P)
        raw_diff = z_noisy[:, :4].double() - z_clear[:, :4].double()
        raw_rms = _rms_last(raw_diff)
        # clear/noisy readouts use the same frozen probe.
        clear_xy, clear_flags = s723._decode_step(z_clear.to(device), probe, energy)
        noisy_xy, noisy_flags = s723._decode_step(z_noisy.to(device), probe, energy)
        def readout_block(xy_value, flags_value):
            valid = torch.isfinite(xy_value).all(-1)
            hits = valid & ((xy_value - centers).norm(dim=-1) <= RADIUS_M)
            return dict(
                valid=int(valid.sum()), hits=int(hits.sum()), total=int(len(first)),
                valid_mask=valid.tolist(), hit_mask=hits.tolist(),
                rejections={k: int(flags_value[k].sum()) for k in s723.REJECT_KEYS},
            )
        five_clear = _five_way(L_clear, L_neigh, L_clear)
        five_noisy = _five_way(L_clear, L_neigh, L_noisy)
        out[name] = dict(
            positions=len(first),
            S=_summary_stats(S), N=_summary_stats(N), N_over_S=_summary_stats(NS),
            P=_summary_stats(P), P_over_S=_summary_stats(_ratio_or_null(P, S)),
            N_over_P=_summary_stats(NP),
            raw4_noise_rms=_summary_stats(raw_rms),
            h0_regions=region_block(L_clear, L_noisy),
            readout=readout_block(noisy_xy if name != "clear" else clear_xy,
                                  noisy_flags if name != "clear" else clear_flags),
            readout_clear=readout_block(clear_xy, clear_flags),
            five_way_clear=five_clear,
            five_way_noisy=five_clear if name == "clear" else five_noisy,
        )
    return out


@torch.inference_mode()
def encode_true_frames(model, base_case, device, batch_size=24):
    frames = base_case["future_frames"][:, :5].reshape(-1, 1, 64, 64)
    n = base_case["n"]
    chunks = []
    for start in range(0, len(frames), batch_size):
        x = frames[start:start + batch_size].to(device)
        z = model.encode_frame(x)
        require(z.shape[1:] == (16, 32, 32) and bool(torch.isfinite(z).all()),
                "bad true-frame encoding")
        chunks.append(z.detach().cpu())
    return torch.cat(chunks, 0).view(n, 5, 16, 32, 32)


@torch.inference_mode()
def encode_full_frame(model, frame, device):
    x = frame.to(device)
    z = model.encode_frame(x)
    require(z.shape[1:] == (16, 32, 32) and bool(torch.isfinite(z).all()),
            "bad frame encoding")
    return z


@torch.inference_mode()
def evaluate_condition(model, probe, base_case, observed, pairs_S, pairs_O,
                       true_enc, device, batch_size=24):
    """One autonomous rollout + independent H5 swaps on a given condition."""
    require(not model.training and not any(p.requires_grad for p in model.parameters()),
            "freeze model")
    require(all(torch.isfinite(p).all() for p in model.parameters()), "nonfinite model")
    require(all(torch.isfinite(t).all() for t in probe), "nonfinite probe")
    require(observed.shape[1:] == (6, 1, 64, 64)
            and observed.shape[0] == base_case["n"], "bad observed history")
    energy = readout.template_energy(probe)
    n = base_case["n"]
    chunks_xy = [[] for _ in range(HORIZON)]
    chunks_reject = [[] for _ in range(HORIZON)]
    learned_chunks, hidden_chunks = [], []
    branch_xy = {name: [] for name in BRANCHES}
    branch_reject = {name: [[] for _ in range(1)] for name in BRANCHES}
    branch_parts = {name: {"xy": [], "reject": []} for name in BRANCHES}
    pp_equal, tt_equal = True, True
    rollout_wall = 0.0
    intervention_wall = 0.0
    for start in range(0, n, batch_size):
        end = min(start + batch_size, n)
        x = observed[start:end].to(device)
        batch_start = perf_counter()
        require(bool(torch.isfinite(x).all()) and float(x.min()) >= 0
                and float(x.max()) <= 1, "bad observed input")
        z, h = v721.rollout(model, x, "A")
        require(z.shape[1:] == (8, 16, 32, 32) and h.shape[1:] == (8, 16, 32, 32),
                "unexpected rollout shape")
        require(bool(torch.isfinite(z).all()) and bool(torch.isfinite(h).all()),
                "nonfinite rollout state")
        for step in range(HORIZON):
            xy, flags = s723._decode_step(z[:, step], probe, energy)
            chunks_xy[step].append(xy)
            chunks_reject[step].append(flags)
        h0_l = model.encode_frame(x[:, 5])[:, 4:]
        pred_l = z[:, :, 4:]
        learned = torch.cat([h0_l.unsqueeze(1), pred_l], 1)
        m8 = model._update(z[:, -1], h[:, -1], None)
        hidden = torch.cat([h, m8.unsqueeze(1)], 1)
        require(bool(torch.isfinite(learned).all()) and bool(torch.isfinite(hidden).all()),
                "nonfinite internal state")
        learned_chunks.append(learned.detach().cpu())
        hidden_chunks.append(hidden.detach().cpu())
        rollout_wall += perf_counter() - batch_start
        int_start = perf_counter()
        true_b = true_enc[start:end].to(device)
        m0 = h[:, 0]
        m4 = h[:, 4]
        z5 = z[:, 4]
        pp_m5 = model._update(z5, m4, None)
        pp_z6 = z5 + model.predict_delta(pp_m5)
        if not (torch.equal(pp_m5, h[:, 5]) and torch.equal(pp_z6, z[:, 5])):
            pp_equal = False
        m4_pt = m0
        for j in range(4):
            m4_pt = model._update(true_b[:, j], m4_pt, None)
        z5_true = true_b[:, 4]
        branches = {}
        branches["PP"] = (z5, pp_m5)
        tp_m5 = model._update(z5_true, m4, None)
        branches["TP"] = (z5_true, tp_m5)
        pt_m5 = model._update(z5, m4_pt, None)
        branches["PT"] = (z5, pt_m5)
        tt_m5 = model._update(z5_true, m4_pt, None)
        branches["TT"] = (z5_true, tt_m5)
        target6 = base_case["targets"][5][start:end].to(device).double()
        for name, (base_z, m5) in branches.items():
            pred = base_z + model.predict_delta(m5)
            require(bool(torch.isfinite(pred).all()), f"{name} nonfinite H6")
            xy, flags = s723._decode_step(pred, probe, energy)
            branch_parts[name]["xy"].append(xy)
            branch_parts[name]["reject"].append(flags)
        # Explicit chronological -5..+5 loop for TT, avoiding forward().
        h_expl = x.new_zeros((len(x), model.hidden_channels, 32, 32))
        for frame in x[:, :5].unbind(1):
            h_expl = model._update(model._encode(frame), h_expl, None)
        h_expl = model._update(model._encode(x[:, 5]), h_expl, None)
        for j in range(5):
            h_expl = model._update(true_b[:, j], h_expl, None)
        z6_expl = true_b[:, 4] + model.predict_delta(h_expl)
        if not (torch.equal(h_expl, tt_m5) and torch.equal(z6_expl, branches["TT"][0]
                                                            + model.predict_delta(tt_m5))):
            tt_equal = False
        intervention_wall += perf_counter() - int_start
    require(pp_equal, "PP did not reproduce native H6")
    require(tt_equal, "TT explicit loop mismatch")
    xy = torch.stack([torch.cat(parts, 0) for parts in chunks_xy], 1)
    reject = {}
    for key in s723.REJECT_KEYS:
        reject[key] = torch.stack(
            [torch.cat([flags[key] for flags in step_parts], 0)
             for step_parts in chunks_reject], 1)
    valid = xy.isfinite().all(-1)
    require(torch.equal(valid, ~torch.stack([reject[k] for k in s723.REJECT_KEYS], -1).any(-1)),
            "rejection flags do not match coordinates")
    arrays = dict(xy=xy, valid=valid, reject=reject)
    s723._add_hits(base_case, arrays)
    arrays["learned"] = torch.cat(learned_chunks, 0)
    arrays["hidden"] = torch.cat(hidden_chunks, 0)
    branches_out = {}
    for name in BRANCHES:
        b_xy = torch.cat(branch_parts[name]["xy"], 0)
        b_rej = {
            key: torch.cat([flags[key] for flags in branch_parts[name]["reject"]], 0)
            for key in s723.REJECT_KEYS
        }
        b_valid = b_xy.isfinite().all(-1)
        require(torch.equal(b_valid,
                            ~torch.stack([b_rej[k] for k in s723.REJECT_KEYS], -1).any(-1)),
                f"{name} rejection mismatch")
        target6 = base_case["targets"][5].double()
        branches_out[name] = dict(
            xy=b_xy, valid=b_valid, reject=b_rej,
            hits=b_valid & ((b_xy - target6).norm(dim=-1) <= RADIUS_M),
        )
    return dict(arrays=arrays, interventions=branches_out,
                pp_native_equal=pp_equal, tt_loop_equal=tt_equal,
                timing=dict(rollout_and_decode_wall_s=rollout_wall,
                            intervention_wall_s=intervention_wall))


def _pair_classification(base_case, xy, valid, hits, pairs, step):
    """Pair counts and per-pair masks; pairs are (left,right) row indices."""
    require(len(pairs) == len(xy) // 2, "pair denominator mismatch")
    left = torch.tensor([p[0] for p in pairs], dtype=torch.long)
    right = torch.tensor([p[1] for p in pairs], dtype=torch.long)
    v = valid[left] & valid[right]
    dbl = hits[left] & hits[right]
    vel = base_case["velocity"].double()
    exp = (vel[right] - vel[left]) * step
    pred = xy[right] - xy[left]
    err = (pred - exp).norm(dim=-1)
    sep = v & (err <= RADIUS_M)
    valid_both = int(v.sum())
    err_vals = err[v]
    return dict(
        n_pairs=len(pairs),
        pair_valid=valid_both,
        pair_coverage=float(v.double().mean()) if len(pairs) else None,
        double_count=int(dbl.sum()),
        double_rate=float(dbl.double().mean()) if len(pairs) else None,
        separation_correct=int(sep.sum()),
        separation_rate=float(sep.double().mean()) if len(pairs) else None,
        separation_error_mean_m=float(err_vals.mean()) if len(err_vals) else None,
        separation_error_p95_m=(float(torch.quantile(err_vals, .95))
                                if len(err_vals) == len(pairs) and len(pairs) else None),
        missing_pair_valid=int(len(pairs) - valid_both),
    ), dict(valid=v.tolist(), double=dbl.tolist(), sep=sep.tolist())


def _s_pair_extras(base_case, xy, valid, pairs, step):
    slow = torch.tensor([p[0] for p in pairs], dtype=torch.long)
    fast = torch.tensor([p[1] for p in pairs], dtype=torch.long)
    v = valid[slow] & valid[fast]
    if not len(pairs):
        return dict(forward_ratio_mean=None, forward_error_mean_m=None,
                    lateral_error_mean_m=None, lateral_signed_mean_m=None)
    vel = base_case["velocity"].double()
    sp = base_case["speed"].double()
    u = vel[fast] / sp[fast, None]
    normal = torch.stack((-u[:, 1], u[:, 0]), 1)
    exp = (vel[fast] - vel[slow]) * step
    pred = xy[fast] - xy[slow]
    delta = pred - exp
    fwd = (pred * u).sum(-1)
    denom = (exp * u).sum(-1)
    ratio = torch.where(denom.abs() > 1e-8, fwd / denom,
                        torch.full_like(fwd, float("nan")))
    fwd = fwd[v]
    ratio = ratio[v]
    return dict(
        forward_ratio_mean=float(ratio.mean()) if len(ratio) else None,
        forward_error_mean_m=float((delta * u).sum(-1)[v].mean()) if int(v.sum()) else None,
        lateral_error_mean_m=(float((delta * normal).sum(-1).abs()[v].mean())
                              if int(v.sum()) else None),
        lateral_signed_mean_m=(float((delta * normal).sum(-1)[v].mean())
                               if int(v.sum()) else None),
    )


def _pair_classification_from_vel(velocity, xy, valid, hits, pairs, step):
    require(len(pairs) > 0, "empty pair list")
    require(len(pairs) == len(xy) // 2, "pair denominator mismatch")
    require(xy.ndim == 2 and xy.shape[1] == 2, "pair xy must be [n,2]")
    require(valid.ndim == 1 and hits.ndim == 1
            and len(valid) == len(hits) == len(xy), "pair masks must be [n]")
    require(velocity.ndim == 2 and velocity.shape == xy.shape, "pair velocity shape")
    left = torch.tensor([p[0] for p in pairs], dtype=torch.long)
    right = torch.tensor([p[1] for p in pairs], dtype=torch.long)
    require(int(left.min()) >= 0 and int(right.min()) >= 0
            and int(left.max()) < len(xy) and int(right.max()) < len(xy),
            "pair index out of range")
    v = valid[left] & valid[right]
    dbl = hits[left] & hits[right]
    exp = (velocity[right] - velocity[left]) * step
    pred = xy[right] - xy[left]
    err = (pred - exp).norm(dim=-1)
    sep = v & (err <= RADIUS_M)
    masks = {"valid": v.tolist(), "double": dbl.tolist(), "sep": sep.tolist()}
    require(all(len(values) == len(pairs) for values in masks.values()),
            "pair mask denominator mismatch")
    return None, masks


def summarize_motion(base_case, arrays, pairs_S, pairs_O, step_indices=range(8)):
    n = base_case["n"]
    all_mask = torch.ones(n, dtype=torch.bool)
    slow = base_case["slow"]
    out = {}
    for step_idx in step_indices:
        step = step_idx + 1
        block = {"single": {}}
        for name, mask in (("overall", all_mask), ("slow", slow), ("fast", ~slow)):
            block["single"][name] = s723._group_metrics(
                base_case, arrays, step_idx, mask, start_from_truth=False)
        fast_stride = block["single"]["fast"].get("stride")
        slow_stride = block["single"]["slow"].get("stride")
        block["single"]["stride_fast_minus_slow"] = (
            fast_stride - slow_stride if fast_stride is not None and slow_stride is not None
            else None)
        slow_fwd = block["single"]["slow"].get("forward_mean_m")
        fast_fwd = block["single"]["fast"].get("forward_mean_m")
        block["single"]["forward_fast_minus_slow_m"] = (
            fast_fwd - slow_fwd if fast_fwd is not None and slow_fwd is not None else None)
        for pname, pairs in (("S", pairs_S), ("O", pairs_O)):
            cnt, _ = _pair_classification(
                base_case, arrays["xy"][:, step_idx].double().cpu(),
                arrays["valid"][:, step_idx].cpu(), arrays["hits"][:, step_idx].cpu(),
                pairs, step)
            if pname == "S":
                cnt.update(_s_pair_extras(
                    base_case, arrays["xy"][:, step_idx].double().cpu(),
                    arrays["valid"][:, step_idx].cpu(), pairs, step))
            else:
                cnt.update(forward_ratio_mean=None, forward_error_mean_m=None,
                           lateral_error_mean_m=None, lateral_signed_mean_m=None)
            block[pname] = cnt
        out[str(step)] = block
    return out


def motion_masks_from_arrays(base_case, arrays, pairs_S, pairs_O, steps=(0, 5)):
    require(len(pairs_S) == base_case["n"] // 2
            and len(pairs_O) == base_case["n"] // 2,
            "pair denominator must be n/2")
    out = {}
    xy = arrays["xy"].double().cpu()
    valid = arrays["valid"].cpu().bool()
    hits = arrays["hits"].cpu().bool()
    vel = base_case["velocity"].double().cpu()
    for step_idx in steps:
        step = step_idx + 1
        block = {}
        for name, pairs in (("S", pairs_S), ("O", pairs_O)):
            _, masks = _pair_classification_from_vel(
                vel, xy[:, step_idx], valid[:, step_idx], hits[:, step_idx],
                pairs, step)
            for key in ("valid", "double", "sep"):
                values = masks[key]
                require(len(values) == len(pairs), "mask denominator mismatch")
                block[f"{name}_{key}"] = values
        out[str(step)] = block
    return out


def summarize_internal_state(model, learned, hidden, black_learned, black_hidden,
                             pairs_S):
    require(learned.ndim == 5 and learned.shape[1] == 9
            and hidden.ndim == 5 and hidden.shape[1] == 9,
            "state shape")
    slow = torch.tensor([p[0] for p in pairs_S], dtype=torch.long)
    fast = torch.tensor([p[1] for p in pairs_S], dtype=torch.long)
    out = {}
    h0_diff = (learned[fast, 0].double() - learned[slow, 0].double()).abs().max()
    h0_val = float(h0_diff) if h0_diff.numel() else 0.
    require(h0_val == 0.0, "H0 learned channels differ within S pair")
    for step in range(9):
        lf = learned[fast, step].double()
        ls = learned[slow, step].double()
        hf = hidden[fast, step].double()
        hs = hidden[slow, step].double()
        bl = black_learned[step].double().unsqueeze(0)
        bh = black_hidden[step].double().unsqueeze(0)
        l_diff = _rms_last(lf - ls)
        h_diff = _rms_last(hf - hs)
        l_den = (_rms_last(lf - bl) + _rms_last(ls - bl)) / 2
        h_den = (_rms_last(hf - bh) + _rms_last(hs - bh)) / 2
        out[str(step)] = dict(
            consumed_frame_index=step,
            prediction_uses_hidden_index=(step - 1 if step > 0 else None),
            learned_rms=_summary_stats(l_diff),
            learned_relative_ratio=_summary_stats(_ratio_or_null(l_diff, l_den)),
            hidden_rms=_summary_stats(h_diff),
            hidden_relative_ratio=_summary_stats(_ratio_or_null(h_diff, h_den)),
        )
    return dict(h0_learned_pair_max_abs_diff=h0_val, steps=out)


@torch.inference_mode()
def black_baseline(model, device):
    black_hist = torch.zeros((1, 6, 1, 64, 64), device=device)
    z, h = v721.rollout(model, black_hist, "A")
    require(bool(torch.isfinite(z).all()) and bool(torch.isfinite(h).all()),
            "nonfinite black baseline")
    h0_l = model.encode_frame(black_hist[:, 5])[:, 4:]
    learned = torch.cat([h0_l.unsqueeze(1), z[:, :, 4:]], 1).squeeze(0).detach().cpu()
    m8 = model._update(z[:, -1], h[:, -1], None)
    hidden = torch.cat([h, m8.unsqueeze(1)], 1).squeeze(0).detach().cpu()
    return learned, hidden


def _bit_transition(candidate, reference, candidate_valid, reference_valid):
    """Measure success changes separately from availability changes."""
    require(candidate.shape == reference.shape == candidate_valid.shape == reference_valid.shape,
            "transition shape mismatch")
    return dict(
        gained=int((candidate & ~reference).sum()),
        lost=int((~candidate & reference).sum()),
        net=int(candidate.sum() - reference.sum()),
        candidate=int(candidate.sum()), reference=int(reference.sum()),
        valid_to_reject=int((reference_valid & ~candidate_valid).sum()),
        reject_to_valid=int((~reference_valid & candidate_valid).sum()),
    )


def summarize_interventions(arrays_by_branch, base_case, pairs_S, pairs_O):
    n = base_case["n"]
    slow = base_case["slow"]
    require(arrays_by_branch.get("pp_native_equal") is True
            and arrays_by_branch.get("tt_loop_equal") is True,
            "intervention equivalence flags missing or false")
    out = dict(
        branches={}, transitions={}, interactions={},
        pp_native_equal=True, tt_loop_equal=True,
        consumed_index=4, prediction_index=5,
    )
    counts, bit_masks = {}, {}
    singles = {}
    for name in BRANCHES:
        item = arrays_by_branch[name]
        valid = item["valid"].cpu().bool()
        hits = item["hits"].cpu().bool()
        xy = item["xy"].double().cpu()
        block = dict(
            valid=int(valid.sum()), hits=int(hits.sum()),
            valid_slow=int(valid[slow].sum()), valid_fast=int(valid[~slow].sum()),
            hits_slow=int(hits[slow].sum()), hits_fast=int(hits[~slow].sum()),
            rejections={k: int(item["reject"][k].sum()) for k in s723.REJECT_KEYS},
        )
        bit_masks[name] = {}
        for pname, pairs in (("S", pairs_S), ("O", pairs_O)):
            cnt, masks = _pair_classification(base_case, xy, valid, hits, pairs, 6)
            block[pname] = cnt
            bit_masks[name][pname] = {
                key: torch.tensor(value, dtype=torch.bool)
                for key, value in masks.items()
            }
        out["branches"][name] = block
        singles[name] = dict(
            hits=hits, hits_slow=hits[slow], hits_fast=hits[~slow], valid=valid, valid_slow=valid[slow], valid_fast=valid[~slow])
        counts[name] = {
            "S": block["S"], "O": block["O"],
            "hits": int(hits.sum()), "hits_slow": int(hits[slow].sum()),
            "hits_fast": int(hits[~slow].sum()), "valid": int(valid.sum()),
        }
    pp = counts["PP"]
    for name in ("TP", "PT", "TT"):
        cur = counts[name]
        tr = {}
        for pname in ("S", "O"):
            for key in ("double", "sep"):
                c_bits = bit_masks[name][pname][key]
                r_bits = bit_masks["PP"][pname][key]
                tr[f"{pname}_double_count" if key == "double"
                   else f"{pname}_separation_correct"] = _bit_transition(
                       c_bits, r_bits, bit_masks[name][pname]["valid"],
                       bit_masks["PP"][pname]["valid"])
            # valid pair transition is useful for coverage confounding diagnostics
            cv, rv = bit_masks[name][pname]["valid"], bit_masks["PP"][pname]["valid"]
            tr[f"{pname}_valid"] = _bit_transition(cv, rv, cv, rv)
        for metric in ("hits", "hits_slow", "hits_fast", "valid"):
            validity = metric.replace("hits", "valid")
            tr[f"single_{metric}"] = _bit_transition(
                singles[name][metric], singles["PP"][metric],
                singles[name][validity], singles["PP"][validity])
        out["transitions"][name] = tr
    for pname in ("S", "O"):
        out["interactions"][f"{pname}_double"] = (
            counts["TT"][pname]["double_count"] - counts["TP"][pname]["double_count"]
            - counts["PT"][pname]["double_count"] + counts["PP"][pname]["double_count"])
        out["interactions"][f"{pname}_separation"] = (
            counts["TT"][pname]["separation_correct"]
            - counts["TP"][pname]["separation_correct"]
            - counts["PT"][pname]["separation_correct"]
            + counts["PP"][pname]["separation_correct"])
    return out


def intervention_masks(arrays_by_branch, base_case, pairs_S, pairs_O):
    out = {}
    vel = base_case["velocity"].double().cpu()
    for name in BRANCHES:
        item = arrays_by_branch[name]
        xy = item["xy"].double().cpu()
        valid = item["valid"].cpu().bool()
        hits = item["hits"].cpu().bool()
        block = {}
        for pname, pairs in (("S", pairs_S), ("O", pairs_O)):
            _, masks = _pair_classification_from_vel(vel, xy, valid, hits, pairs, 6)
            for key in ("valid", "double", "sep"):
                block[f"{pname}_{key}"] = masks[key]
        out[name] = block
    return out


def motion_transitions(base_case, arm_arrays, pairs_S, pairs_O):
    """Gained/lost/net counts for single hits and S/O pair double/separation."""
    out = {"conditions": {}}
    refs = {"C_vs_A": ("C", "A"), "B_vs_A": ("B", "A"), "D_vs_A": ("D", "A"),
            "D_vs_B": ("D", "B"), "C_vs_B": ("C", "B"), "C_vs_D": ("C", "D")}
    vel = base_case["velocity"].double().cpu()
    slow = base_case["slow"]
    for cond, by_arm in arm_arrays.items():
        block = {}
        for step_idx in range(8):
            step = step_idx + 1
            step_block = {}
            for label, (cand, ref) in refs.items():
                c_arr, r_arr = by_arm[cand], by_arm[ref]
                tr = {}
                for metric, mask in (("overall", torch.ones(base_case["n"], dtype=torch.bool)),
                                     ("slow", slow), ("fast", ~slow)):
                    c_hit = c_arr["hits"][mask, step_idx].cpu().bool()
                    r_hit = r_arr["hits"][mask, step_idx].cpu().bool()
                    c_val = c_arr["valid"][mask, step_idx].cpu().bool()
                    r_val = r_arr["valid"][mask, step_idx].cpu().bool()
                    tr[metric] = dict(
                        gained=int((c_hit & ~r_hit).sum()),
                        lost=int((~c_hit & r_hit).sum()),
                        net=int(c_hit.sum() - r_hit.sum()),
                        valid_to_reject=int(((~c_val) & r_val).sum()),
                        reject_to_valid=int((c_val & (~r_val)).sum()),
                    )
                for pname, pairs in (("S", pairs_S), ("O", pairs_O)):
                    c_masks = _pair_classification_from_vel(
                        vel, c_arr["xy"][:, step_idx].double().cpu(),
                        c_arr["valid"][:, step_idx].cpu(),
                        c_arr["hits"][:, step_idx].cpu(), pairs, step)[1]
                    r_masks = _pair_classification_from_vel(
                        vel, r_arr["xy"][:, step_idx].double().cpu(),
                        r_arr["valid"][:, step_idx].cpu(),
                        r_arr["hits"][:, step_idx].cpu(), pairs, step)[1]
                    for key in ("valid", "double", "sep"):
                        c_bool = torch.tensor(c_masks[key], dtype=torch.bool)
                        r_bool = torch.tensor(r_masks[key], dtype=torch.bool)
                        tr[f"{pname}_{key}"] = _bit_transition(
                            c_bool, r_bool, torch.tensor(c_masks["valid"], dtype=torch.bool),
                            torch.tensor(r_masks["valid"], dtype=torch.bool))
                step_block[label] = tr
            block[str(step)] = step_block
        out["conditions"][cond] = block
    return out


@torch.inference_mode()
def real_readout(model, probe, base_case, device):
    energy = readout.template_energy(probe)
    require(not model.training and not any(p.requires_grad for p in model.parameters()),
            "freeze model")
    frames = base_case["future_frames"]
    targets = base_case["targets"]
    out = {}
    for label, idx in (("h1", 0), ("h6", 5)):
        xy_parts, rej_parts = [], []
        for start in range(0, base_case["n"], 24):
            z = encode_full_frame(model, frames[start:start + 24, idx].to(device), device)
            xy, flags = s723._decode_step(z, probe, energy)
            xy_parts.append(xy)
            rej_parts.append(flags)
        xy = torch.cat(xy_parts, 0)
        valid = torch.isfinite(xy).all(-1)
        target = targets[idx].double()
        hits = valid & ((xy - target).norm(dim=-1) <= RADIUS_M)
        reject = {k: sum(int(f[k].sum()) for f in rej_parts) for k in s723.REJECT_KEYS}
        out[label] = dict(valid=int(valid.sum()), hits=int(hits.sum()),
                          total=int(base_case["n"]),
                          all_valid=bool(valid.all()), all_hit=bool(hits.all()),
                          rejections=reject)
    out["ok"] = bool(out["h1"]["all_valid"] and out["h1"]["all_hit"]
                     and out["h6"]["all_valid"] and out["h6"]["all_hit"])
    return out


# ---------------------------------------------------------------------------
# Old V7.2.3 aggregate extraction (read-only; only the aggregate file itself).
# ---------------------------------------------------------------------------

def verify_old_summary_structure(summary):
    require(isinstance(summary, dict), "old summary is not an object")
    require(summary.get("version") == OLD_VERSION, "old summary version changed")
    require(summary.get("commit") == OLD_COMMIT, "old summary commit changed")
    require(summary.get("base") == OLD_BASE, "old summary base changed")
    require(summary.get("plan_pin") == OLD_BINDING_PIN, "old summary plan pin changed")
    require(summary.get("training_optimizer_updates") == 40000, "old training budget")
    require(summary.get("scoring_optimizer_updates") == 0, "old scoring updates")
    require(summary.get("exit_code") == 0, "old exit code")
    require(json.loads(json.dumps(summary.get("rules")))
            == json.loads(json.dumps(s723.RULES)), "old scoring rules changed")
    verdict = summary.get("verdict")
    require(isinstance(verdict, dict), "old verdict missing")
    for key, value in EXPECTED_OLD_VERDICT.items():
        require(verdict.get(key) == value, f"old verdict {key} changed")
    checklist = summary.get("comparison_checklist")
    require(isinstance(checklist, dict) and checklist.get("verdict") == verdict,
            "embedded old checklist verdict mismatch")
    runs = summary.get("runs")
    require(isinstance(runs, list) and len(runs) == 5, "old run table")
    require([r.get("seed") for r in runs] == list(SEEDS), "old seeds changed")
    counts = {cond: {arm: 0 for arm in ARMS} for cond in ("clear", "noisy")}
    per_seed = []
    for row in runs:
        require(set(row.get("arms", {})) == set(ARMS), "old arm inventory")
        seed_counts = {}
        for cond in ("clear", "noisy"):
            seed_counts[cond] = {}
            for arm in ARMS:
                arms = row["arms"][arm]
                require("mechanism" in arms and "real_readout" in arms and "main" in arms,
                        "old arm fields missing")
                block = arms["main"][cond]["6"]
                value = int(block["double_count"])
                counts[cond][arm] += value
                seed_counts[cond][arm] = value
        per_seed.append(dict(seed=row["seed"], counts=seed_counts))
        require("shrinkage" in row, "old row shrinkage missing")
    require(counts == EXPECTED_OLD_COUNTS, "old H6 count rows changed")
    return dict(counts=counts, per_seed=per_seed)


def extract_old_mechanism(runs):
    out = {}
    for row in runs:
        seed = str(row["seed"])
        out[seed] = {}
        for arm in ARMS:
            mech = row["arms"][arm]["mechanism"]
            steps = {}
            for step in map(str, range(9)):
                require(step in mech.get("steps", {}), "old mechanism step missing")
                steps[step] = {}
                for scope in ("overall", "slow", "fast"):
                    src = mech["steps"][step][scope]
                    steps[step][scope] = {}
                    for metric in ("noise_diff_rms", "signal_rms", "ratio"):
                        require(metric in src, "old mechanism metric missing")
                        val = src[metric]
                        steps[step][scope][metric] = {
                            key: val.get(key) for key in
                            ("n", "n_valid", "median", "p95", "null_count")
                        }
            for key in ("h0_regions", "template_energy",
                        "h6_fast_half_meter_rate"):
                require(key in mech and mech[key] is not None,
                        f"old mechanism field missing: {key}")
            require("real_readout" in row["arms"][arm]
                    and row["arms"][arm]["real_readout"] is not None,
                    "old real_readout missing")
            out[seed][arm] = dict(
                steps=steps,
                h0_regions=mech["h0_regions"],
                template_energy=mech["template_energy"],
                real_readout=row["arms"][arm]["real_readout"],
                h6_fast_half_meter_rate=mech["h6_fast_half_meter_rate"],
            )
    return out


def extract_old_shrinkage(summary):
    rows = summary["runs"]
    checklist = summary["comparison_checklist"]
    require(isinstance(checklist.get("per_seed"), dict), "old checklist per_seed missing")
    entries = []
    flag_counts = Counter()
    combo_counts = Counter()
    localization_combo_counts = Counter()
    per_ref_step = {}
    for row in rows:
        seed = row["seed"]
        recomputed = s723.shrinkage_report(row["arms"])
        require(recomputed == row["shrinkage"], f"seed {seed}: shrinkage recompute mismatch")
        chk = checklist["per_seed"].get(str(seed), {}).get("shrinkage")
        require(recomputed == chk, f"seed {seed}: checklist shrinkage mismatch")
        for ref in ("A", "B", "D"):
            per_ref_step.setdefault(ref, {})
            for step in ("0", "6"):
                block = recomputed["references"][ref][step]
                loc = block["localization_worse"]
                c_arm = row["arms"]["C"]
                y_arm = row["arms"][ref]
                c_step = c_arm["mechanism"]["steps"][step]["overall"]
                y_step = y_arm["mechanism"]["steps"][step]["overall"]
                entry = dict(
                    seed=seed, reference=ref, step=step,
                    localization_step="H6",
                    bias_reduced=bool(block["bias_reduced"]),
                    signal_shrunk=bool(block["signal_shrunk"]),
                    real_readout_worse=bool(block["real_readout_worse"]),
                    localization_worse_clear=bool(loc["clear"]),
                    localization_worse_noisy=bool(loc["noisy"]),
                    positioning_worse=bool(block["positioning_worse"]),
                    shrinkage_risk=bool(block["shrinkage_risk"]),
                    c_noise_median=c_step["noise_diff_rms"]["median"],
                    ref_noise_median=y_step["noise_diff_rms"]["median"],
                    c_signal_median=c_step["signal_rms"]["median"],
                    ref_signal_median=y_step["signal_rms"]["median"],
                    c_real_hits=c_arm["real_readout"]["hits"],
                    ref_real_hits=y_arm["real_readout"]["hits"],
                    c_real_ok=c_arm["real_readout"]["ok"],
                    ref_real_ok=y_arm["real_readout"]["ok"],
                    c_clear_h6_double=c_arm["main"]["clear"]["6"]["double_count"],
                    ref_clear_h6_double=y_arm["main"]["clear"]["6"]["double_count"],
                    c_noisy_h6_double=c_arm["main"]["noisy"]["6"]["double_count"],
                    ref_noisy_h6_double=y_arm["main"]["noisy"]["6"]["double_count"],
                )
                entries.append(entry)
                for key in ("bias_reduced", "signal_shrunk", "real_readout_worse",
                            "localization_worse_clear", "localization_worse_noisy",
                            "positioning_worse", "shrinkage_risk"):
                    if key == "localization_worse_clear":
                        flag = loc["clear"]
                    elif key == "localization_worse_noisy":
                        flag = loc["noisy"]
                    else:
                        flag = block[key]
                    if flag:
                        flag_counts[key] += 1
                combo = (entry["bias_reduced"], entry["signal_shrunk"],
                         entry["real_readout_worse"], entry["positioning_worse"])
                combo_counts["".join("1" if x else "0" for x in combo)] += 1
                loc_combo = (entry["bias_reduced"], entry["signal_shrunk"],
                             entry["real_readout_worse"],
                             entry["localization_worse_clear"],
                             entry["localization_worse_noisy"])
                localization_combo_counts[
                    "".join("1" if x else "0" for x in loc_combo)] += 1
        per_ref_step[ref][str(seed)] = recomputed["references"][ref]
    return dict(
        entries=entries,
        flag_counts=dict(flag_counts),
        combo_counts=dict(combo_counts),
        localization_combo_counts=dict(localization_combo_counts),
        localization_note="localization_worse uses H6 at both steps 0 and 6",
        per_seed=per_ref_step,
    )


def analyze_old_summary(summary):
    shape = verify_old_summary_structure(summary)
    mechanism = extract_old_mechanism(summary["runs"])
    shrinkage = extract_old_shrinkage(summary)
    return dict(
        version=summary["version"], commit=summary["commit"],
        plan_pin=summary["plan_pin"],
        verdict=summary["verdict"],
        counts=shape["counts"], per_seed_counts=shape["per_seed"],
        mechanism=mechanism, shrinkage=shrinkage,
        localization_note="localization_worse uses H6 at both steps 0 and 6",
    )


# ---------------------------------------------------------------------------
# Decision logic (pure JSON; verify recomputes this from the new summary).
# ---------------------------------------------------------------------------

def _median(block):
    return None if block is None or block.get("null_count", 0) else block.get("median")


def _ratio(a, b):
    if a is None or b is None or b <= 0:
        return None
    return float(a) / float(b)


def _bits_count(bits, mask=None):
    if mask is None:
        return int(sum(1 for x in bits if x))
    require(len(bits) == len(mask), "bit mask length mismatch")
    return int(sum(1 for x, m in zip(bits, mask) if x and m))


def _get_bits(seed_row, arm, condition, step, pairing, field, branch=None):
    cond = seed_row["arms"][arm]["conditions"][condition]
    if branch is None:
        return cond["motion_masks"][str(step)][f"{pairing}_{field}"]
    return cond["intervention_masks"][branch][f"{pairing}_{field}"]


def _common_mask(lists):
    require(lists and all(isinstance(item, (list, tuple)) for item in lists),
            "mask input")
    length = len(lists[0])
    require(length == RULES["pairs"] and all(len(item) == length for item in lists),
            "mask length mismatch")
    return [all(item[i] for item in lists) for i in range(length)]


def _arm_common_mask(seed_row, condition, steps, pairing, arms=ARMS):
    masks = []
    for arm in arms:
        for step in steps:
            masks.append(_get_bits(seed_row, arm, condition, step, pairing, "valid"))
    return _common_mask(masks)


def _intervention_common_mask(seed_row, condition, pairing="S", arms=ARMS,
                             branches=BRANCHES):
    masks = []
    for arm in arms:
        for branch in branches:
            masks.append(_get_bits(seed_row, arm, condition, 6, pairing, "valid",
                                   branch=branch))
    return _common_mask(masks)


def _control(cand_bits, ref_bits, mask, predicate, common_min=95):
    require(len(cand_bits) == RULES["pairs"] and len(ref_bits) == RULES["pairs"]
            and len(mask) == RULES["pairs"], "control denominator mismatch")
    orig_c, orig_r = _bits_count(cand_bits), _bits_count(ref_bits)
    common_c = _bits_count(cand_bits, mask)
    common_r = _bits_count(ref_bits, mask)
    n = int(sum(1 for x in mask if x))
    common_diff = common_c - common_r
    orig_diff = orig_c - orig_r
    return dict(
        original=dict(candidate=orig_c, reference=orig_r, difference=orig_diff,
                      passed=bool(predicate(orig_diff))),
        common=dict(n=n, candidate=common_c, reference=common_r,
                    difference=common_diff, passed=bool(predicate(common_diff)),
                    coverage_confounded=bool(n < common_min)),
        supported=bool(predicate(orig_diff) and n >= common_min
                       and predicate(common_diff)),
    )


def _diff_control(cand_count, ref_count, mask, cand_bits, ref_bits, predicate,
                  common_min=95):
    require(len(mask) == RULES["pairs"] and len(cand_bits) == RULES["pairs"]
            and len(ref_bits) == RULES["pairs"], "control denominator mismatch")
    common_c = _bits_count(cand_bits, mask)
    common_r = _bits_count(ref_bits, mask)
    n = int(sum(1 for x in mask if x))
    return dict(
        original=dict(candidate=int(cand_count), reference=int(ref_count),
                      difference=int(cand_count) - int(ref_count),
                      passed=bool(predicate(int(cand_count) - int(ref_count)))),
        common=dict(n=n, candidate=common_c, reference=common_r,
                    difference=common_c - common_r,
                    passed=bool(predicate(common_c - common_r)),
                    coverage_confounded=bool(n < common_min)),
        supported=bool(predicate(cand_count - ref_count) and n >= common_min
                       and predicate(common_c - common_r)),
    )


def _movement_seed(seed_row, ref, condition):
    c = seed_row["arms"]["C"]["conditions"][condition]
    y = seed_row["arms"][ref]["conditions"][condition]
    arms = ("C", ref)  # Only participants in this comparison.
    m1 = _arm_common_mask(seed_row, condition, ["1"], "S", arms)
    m6 = _arm_common_mask(seed_row, condition, ["6"], "S", arms)
    m_cross = [a and b for a, b in zip(m1, m6)]
    def bits(arm, step, field):
        return _get_bits(seed_row, arm, condition, step, "S", field)
    h1_c = c["motion"]["1"]["S"]["separation_correct"]
    h1_r = y["motion"]["1"]["S"]["separation_correct"]
    h6_c = c["motion"]["6"]["S"]["double_count"]
    h6_r = y["motion"]["6"]["S"]["double_count"]
    h6s_c = c["motion"]["6"]["S"]["separation_correct"]
    h6s_r = y["motion"]["6"]["S"]["separation_correct"]
    early = _diff_control(h1_c, h1_r, m1, bits("C", 1, "sep"),
                          bits(ref, 1, "sep"), lambda d: d <= -RULES["early_gap_loss_pairs"])
    late_h1_common = _diff_control(
        h1_c, h1_r, m_cross, bits("C", 1, "sep"), bits(ref, 1, "sep"),
        lambda d: d >= -RULES["early_preserved_loss"])
    late_h6_common = _diff_control(
        h6_c, h6_r, m_cross, bits("C", 6, "double"), bits(ref, 6, "double"),
        lambda d: d <= -RULES["late_double_loss_pairs"])
    late_orig = ((h1_c - h1_r) >= -RULES["early_preserved_loss"]
                 and (h6_c - h6_r) <= -RULES["late_double_loss_pairs"])
    late_common = ((late_h1_common["common"]["difference"]
                    >= -RULES["early_preserved_loss"])
                   and (late_h6_common["common"]["difference"]
                        <= -RULES["late_double_loss_pairs"])
                   and m_cross and sum(1 for x in m_cross if x) >= RULES["common_min_pairs"])
    late = dict(
        original=dict(h1_separation_diff=h1_c - h1_r, h6_double_diff=h6_c - h6_r,
                      passed=bool(late_orig)),
        common=dict(n=sum(1 for x in m_cross if x),
                    h1_separation_diff=late_h1_common["common"]["difference"],
                    h6_double_diff=late_h6_common["common"]["difference"],
                    passed=bool(late_common),
                    coverage_confounded=bool(sum(1 for x in m_cross if x)
                                             < RULES["common_min_pairs"])),
        supported=bool(late_orig and late_common),
        h1_common=late_h1_common, h6_common=late_h6_common,
    )
    local_double = _diff_control(h6_c, h6_r, m6, bits("C", 6, "double"),
                                 bits(ref, 6, "double"), lambda d: d < 0)
    local_sep = _diff_control(h6s_c, h6s_r, m6, bits("C", 6, "sep"),
                              bits(ref, 6, "sep"), lambda d: d >= -RULES["h6_localization_loss"])
    abstention = dict(
        double_regressed=local_double, sep_not_worse=local_sep,
        flag=bool((h6_c - h6_r) < 0 and (h6s_c - h6s_r) >= -RULES["h6_localization_loss"]),
        common_flag=bool(local_double["common"]["difference"] < 0
                         and local_sep["common"]["difference"]
                         >= -RULES["h6_localization_loss"]),
        pair_valid_diff_original=int(c["motion"]["6"]["S"]["pair_valid"]
                                     - y["motion"]["6"]["S"]["pair_valid"]),
        supported=bool(local_double["supported"] and local_sep["supported"]
                       and (h6_c - h6_r) < 0
                       and (h6s_c - h6s_r) >= -RULES["h6_localization_loss"]),
    )
    return dict(early_gap=early, late_gap=late, h6_localization=abstention,
                h1_separation=dict(candidate=h1_c, reference=h1_r),
                h6_double=dict(candidate=h6_c, reference=h6_r),
                h6_separation=dict(candidate=h6s_c, reference=h6s_r),
                common_counts=dict(h1=sum(1 for x in m1 if x),
                                   h6=sum(1 for x in m6 if x),
                                   cross=sum(1 for x in m_cross if x)))


def _spatial_seed(seed_row, ref):
    c = {cond: seed_row["arms"]["C"]["conditions"][cond]["h0"] for cond in CONDITIONS}
    y = {cond: seed_row["arms"][ref]["conditions"][cond]["h0"] for cond in CONDITIONS}
    def vals(block):
        return dict(P=_median(block["P"]), S=_median(block["S"]),
                    PS=_median(block["P_over_S"]), NP=_median(block["N_over_P"]),
                    five_correct=block["five_way_noisy"]["correct"],
                    five_ties=block["five_way_noisy"]["ties"],
                    readout_valid=block["readout"]["valid"],
                    readout_hits=block["readout"]["hits"])
    cv = {cond: vals(c[cond]) for cond in CONDITIONS}
    yv = {cond: vals(y[cond]) for cond in CONDITIONS}
    p_ratio = _ratio(cv["clear"]["P"], yv["clear"]["P"])
    s_ratio = _ratio(cv["clear"]["S"], yv["clear"]["S"])
    ps_ratio = _ratio(cv["clear"]["PS"], yv["clear"]["PS"])
    contrast_defined = p_ratio is not None and ps_ratio is not None
    contrast_pass = bool(contrast_defined and p_ratio <= RULES["spatial_ratio_max"]
                         and ps_ratio <= RULES["spatial_ratio_max"])
    scale_defined = p_ratio is not None and s_ratio is not None and ps_ratio is not None
    scale_pass = bool(scale_defined and p_ratio <= RULES["spatial_ratio_max"]
                      and s_ratio <= RULES["spatial_ratio_max"]
                      and RULES["scale_ratio_low"] <= ps_ratio <= RULES["scale_ratio_high"])
    noise_blocks = {}
    noise_all = True
    noise_defined = True
    for seed_name, cond in (("72401", "noise_72401"), ("72402", "noise_72402")):
        ratio_np = _ratio(cv[cond]["NP"], yv[cond]["NP"])
        five_diff = (cv[cond]["five_correct"] - yv[cond]["five_correct"]
                     if cv[cond]["five_correct"] is not None
                     and yv[cond]["five_correct"] is not None else None)
        defined = ratio_np is not None and five_diff is not None
        passed = bool(defined and ratio_np <= RULES["noise_ratio_max"] and five_diff >= 0)
        noise_blocks[seed_name] = dict(
            candidate=cv[cond], reference=yv[cond],
            N_over_P_ratio=ratio_np, five_way_correct_diff=five_diff,
            defined=defined, passed=passed,
        )
        noise_defined = noise_defined and defined
        noise_all = noise_all and passed
    return dict(
        conditions=dict(candidate=cv, reference=yv),
        spatial_contrast=dict(P_ratio=p_ratio, P_over_S_ratio=ps_ratio,
                              defined=contrast_defined, passed=contrast_pass),
        scale_change=dict(P_ratio=p_ratio, S_ratio=s_ratio, P_over_S_ratio=ps_ratio,
                          defined=scale_defined, passed=scale_pass),
        noise_robustness=dict(per_noise=noise_blocks, defined=noise_defined,
                              passed=bool(noise_defined and noise_all)),
    )


def _recovery_seed(seed_row, ref):
    cond = "clear"
    # Compare C and its reference on the same four branches. Unrelated arms
    # have their own descriptive controls and do not veto TP or PT.
    mask = _intervention_common_mask(seed_row, cond, "S", ("C", ref), BRANCHES)
    n_common = int(sum(1 for x in mask if x))
    counts = {}
    for arm in ARMS:
        arm_mask = (mask if arm in ("C", ref) else
                    _intervention_common_mask(seed_row, cond, "S", (arm,), BRANCHES))
        counts[arm] = {}
        for branch in BRANCHES:
            bits = _get_bits(seed_row, arm, cond, 6, "S", "double", branch=branch)
            valid = _get_bits(seed_row, arm, cond, 6, "S", "valid", branch=branch)
            counts[arm][branch] = dict(
                original=_bits_count(bits),
                common=_bits_count(bits, arm_mask),
                valid_original=_bits_count(valid),
                valid_common=_bits_count(valid, arm_mask),
            )
    arm_reports = {}
    def gain_ok(arm, branch):
        c = counts[arm]
        n_common = c["PP"]["valid_common"]
        pp = c["PP"]
        b = c[branch]
        if branch == "TP":
            orig = (b["original"] - pp["original"] >= RULES["recovery_gain_pairs"]
                    and b["original"] - c["PT"]["original"] >= RULES["recovery_lead_pairs"])
            common = (b["common"] - pp["common"] >= RULES["recovery_gain_pairs"]
                      and b["common"] - c["PT"]["common"] >= RULES["recovery_lead_pairs"])
        elif branch == "PT":
            orig = (b["original"] - pp["original"] >= RULES["recovery_gain_pairs"]
                    and b["original"] - c["TP"]["original"] >= RULES["recovery_lead_pairs"])
            common = (b["common"] - pp["common"] >= RULES["recovery_gain_pairs"]
                      and b["common"] - c["TP"]["common"] >= RULES["recovery_lead_pairs"])
        elif branch == "TT":
            orig = (b["original"] - pp["original"] >= RULES["recovery_gain_pairs"]
                    and b["original"] - max(c["TP"]["original"], c["PT"]["original"])
                    >= RULES["recovery_lead_pairs"])
            common = (b["common"] - pp["common"] >= RULES["recovery_gain_pairs"]
                      and b["common"] - max(c["TP"]["common"], c["PT"]["common"])
                      >= RULES["recovery_lead_pairs"])
        else:
            orig = common = False
        return dict(
            original=dict(gain_reference=b["original"] - pp["original"],
                          lead=b["original"] - (max(c["TP"]["original"], c["PT"]["original"])
                                                if branch == "TT" else
                                                c["PT" if branch == "TP" else "TP"]["original"]),
                          passed=bool(orig)),
            common=dict(n=n_common, gain_reference=b["common"] - pp["common"],
                        lead=b["common"] - (max(c["TP"]["common"], c["PT"]["common"])
                                            if branch == "TT" else
                                            c["PT" if branch == "TP" else "TP"]["common"]),
                        passed=bool(common), coverage_confounded=bool(
                            n_common < RULES["common_min_pairs"])),
            supported=bool(orig and common and n_common >= RULES["common_min_pairs"]),
        )
    for arm in ARMS:
        arm_reports[arm] = {
            branch: gain_ok(arm, branch) for branch in ("TP", "PT", "TT")
        }
    # A TT-only universal effect cannot explain C's extra degradation; a
    # differential C gain over every other arm is kept distinguishable.
    tt_gains = {
        arm: counts[arm]["TT"]["original"] - counts[arm]["PP"]["original"]
        for arm in ARMS
    }
    tt_universal = all(g >= RULES["recovery_gain_pairs"]
                       for g in tt_gains.values())
    tt_specific = bool(
        tt_gains["C"] - max(tt_gains[arm] for arm in ARMS if arm != "C")
        >= RULES["recovery_lead_pairs"])
    tt_universal_excluded = bool(tt_universal and not tt_specific)
    # C vs reference gap reduction on each branch.
    branch_conditions = {}
    for branch in ("TP", "PT", "TT"):
        gap_pp_orig = (counts["C"]["PP"]["original"] - counts[ref]["PP"]["original"])
        gap_b_orig = (counts["C"][branch]["original"]
                      - counts[ref][branch]["original"])
        gap_pp_common = (counts["C"]["PP"]["common"] - counts[ref]["PP"]["common"])
        gap_b_common = (counts["C"][branch]["common"]
                        - counts[ref][branch]["common"])
        reduction_orig = gap_b_orig - gap_pp_orig
        reduction_common = gap_b_common - gap_pp_common
        ref_decline_orig = (counts[ref]["PP"]["original"]
                            - counts[ref][branch]["original"])
        ref_decline_common = (counts[ref]["PP"]["common"]
                              - counts[ref][branch]["common"])
        orig_pass = (reduction_orig >= RULES["c_minus_d_gap_reduction"]
                     and ref_decline_orig <= RULES["reference_decline_max"])
        common_pass = (reduction_common >= RULES["c_minus_d_gap_reduction"]
                       and ref_decline_common <= RULES["reference_decline_max"])
        branch_conditions[branch] = dict(
            gap_PP_original=gap_pp_orig, gap_branch_original=gap_b_orig,
            gap_reduction_original=reduction_orig,
            reference_decline_original=ref_decline_orig,
            gap_PP_common=gap_pp_common, gap_branch_common=gap_b_common,
            gap_reduction_common=reduction_common,
            reference_decline_common=ref_decline_common,
            original_passed=bool(orig_pass),
            common_passed=bool(common_pass),
            coverage_confounded=bool(n_common < RULES["common_min_pairs"]),
            supported=bool(orig_pass and common_pass
                           and n_common >= RULES["common_min_pairs"]),
        )
    leading = []
    for branch in ("TP", "PT", "TT"):
        if not arm_reports["C"][branch]["supported"]:
            continue
        if branch == "TT" and tt_universal_excluded:
            continue
        if branch_conditions[branch]["supported"]:
            leading.append(branch)
    ceiling = bool(counts["C"]["PP"]["original"] >= RULES["ceiling_pairs"]
                   and counts[ref]["PP"]["original"] >= RULES["ceiling_pairs"])
    return dict(
        condition=cond, common_pairs=n_common,
        counts=counts, arms=arm_reports,
        tt_gains=tt_gains,
        tt_specific_to_C=tt_specific,
        tt_universal_effect=bool(tt_universal),
        tt_universal_excluded=tt_universal_excluded,
        branch_conditions=branch_conditions,
        leading_branches=leading,
        ceiling_limit=ceiling,
        differential_recovery_supported=bool(len(leading) > 0),
    )


def _reproduction_seed(seed_row, ref):
    out = {}
    for pairing in ("S", "O"):
        mask = _arm_common_mask(seed_row, "clear", ["6"], pairing, ("C", ref))
        c_bits = _get_bits(seed_row, "C", "clear", 6, pairing, "double")
        r_bits = _get_bits(seed_row, ref, "clear", 6, pairing, "double")
        out[pairing] = _control(
            c_bits, r_bits, mask,
            lambda d: d <= -RULES["reproduce_loss_pairs"])
    return out


def decide_seed(seed_row):
    seed = seed_row["seed"]
    readout_ok = all(seed_row["arms"][arm]["real_readout"]["ok"] for arm in ARMS)
    c_clear = seed_row["arms"]["C"]["conditions"]["clear"]["motion"]["6"]["S"]["double_count"]
    y_clear = {arm: seed_row["arms"][arm]["conditions"]["clear"]["motion"]["6"]["S"]["double_count"]
               for arm in ARMS}
    c_bits = _get_bits(seed_row, "C", "clear", 6, "S", "double")
    loss_vs_a = {}
    for arm in ARMS:
        bits = _get_bits(seed_row, arm, "clear", 6, "S", "double")
        if arm == "A":
            continue
        mask_clear = _arm_common_mask(seed_row, "clear", ["6"], "S", ("A", arm))
        loss_vs_a[arm] = _diff_control(
            y_clear[arm], y_clear["A"], mask_clear, bits,
            _get_bits(seed_row, "A", "clear", 6, "S", "double"),
            lambda d: d < 0)
    refs = {}
    for ref in ("D", "B"):
        reproduction = _reproduction_seed(seed_row, ref)
        spatial = _spatial_seed(seed_row, ref)
        movement = {cond: _movement_seed(seed_row, ref, cond) for cond in CONDITIONS}
        recovery = _recovery_seed(seed_row, ref)
        pair_readout_ok = all(seed_row["arms"][a]["real_readout"]["ok"] for a in ("C", ref))
        repro_ok = reproduction["S"]["supported"]
        spatial_seed = bool(
            repro_ok and spatial["spatial_contrast"]["passed"]
            and movement["clear"]["early_gap"]["supported"] and pair_readout_ok)
        stability_seed = bool(
            repro_ok and movement["clear"]["late_gap"]["supported"]
            and recovery["differential_recovery_supported"] and pair_readout_ok)
        refs[ref] = dict(
            reproduction=reproduction, spatial=spatial, movement=movement,
            recovery=recovery, readout_ok=pair_readout_ok,
            readout_confound=bool(not pair_readout_ok),
            routes=dict(spatial_training=spatial_seed,
                        rollout_stability=stability_seed),
            overall=dict(supported=bool(spatial_seed or stability_seed)),
        )
    return dict(
        seed=seed, readout_ok=bool(readout_ok),
        readout_confound=bool(not readout_ok),
        clear_h6_double_by_arm=y_clear,
        clear_h6_loss_vs_A=loss_vs_a,
        references=refs,
    )


def decide(per_seed):
    reports = [decide_seed(per_seed[str(seed)] if str(seed) in per_seed else per_seed[seed])
               for seed in SEEDS]
    refs = {}
    for ref in ("D", "B"):
        routes = {}
        for route in ("spatial_training", "rollout_stability"):
            supported_seeds = [rep["seed"] for rep in reports
                               if rep["references"][ref]["routes"][route]]
            routes[route] = dict(
                seeds=supported_seeds, count=len(supported_seeds),
                supported=bool(len(supported_seeds) >= RULES["min_seeds"]))
        repro = {}
        for pairing in ("S", "O"):
            supported_seeds = [rep["seed"] for rep in reports
                               if rep["references"][ref]["reproduction"][pairing]["supported"]]
            repro[pairing] = dict(
                seeds=supported_seeds, count=len(supported_seeds),
                supported=bool(len(supported_seeds) >= RULES["min_seeds"]))
        if repro["O"]["supported"] and not repro["S"]["supported"]:
            dependency = "O_only"
        elif repro["S"]["supported"] and not repro["O"]["supported"]:
            dependency = "S_only"
        elif repro["S"]["supported"] and repro["O"]["supported"]:
            dependency = "both"
        else:
            dependency = "none"
        refs[ref] = dict(routes=routes, reproduction=repro,
                         pairing_dependency=dependency)
    d_routes = [route for route in ("spatial_training", "rollout_stability")
                if refs["D"]["routes"][route]["supported"]]
    b_routes = [route for route in ("spatial_training", "rollout_stability")
                if refs["B"]["routes"][route]["supported"]]
    cross = [route for route in ("spatial_training", "rollout_stability")
             if refs["D"]["routes"][route]["supported"]
             and refs["B"]["routes"][route]["supported"]]
    if (len(cross) > 1 or len(d_routes) > 1 or len(b_routes) > 1
            or (d_routes and b_routes and not cross)):
        label = "mixed"
    elif len(cross) == 1:
        label = cross[0]
    elif len(d_routes) == 1:
        label = "teacher_target_condition_difference_only"
    else:
        label = "unresolved"
    d_only = [route for route in d_routes if route not in b_routes]
    b_only = [route for route in b_routes if route not in d_routes]
    # Clear H6 S double losses C/B/D vs A, per seed and aggregate (original + common).
    losses = {}
    for arm in ("B", "C", "D"):
        vals = []
        common_vals = []
        for rep in reports:
            block = rep["clear_h6_loss_vs_A"][arm]
            vals.append(block["original"]["difference"])
            common_vals.append(block["common"]["difference"])
        losses[arm] = dict(per_seed=vals, total=sum(vals),
                           mean=fmean(vals) if vals else None,
                           common_per_seed=common_vals,
                           common_total=sum(common_vals))
    return dict(
        version=VERSION, rules=RULES,
        per_seed_summary=[dict(seed=rep["seed"], readout_ok=rep["readout_ok"],
                               references={ref: rep["references"][ref]["overall"]
                                          for ref in ("D", "B")})
                          for rep in reports],
        references=refs,
        cross_supported_routes=cross,
        label=label,
        limited_to_teacher_target_condition_difference=bool(
            label == "teacher_target_condition_difference_only"),
        d_only_routes=d_only,
        b_only_routes=b_only,
        clear_h6_loss_vs_A=losses,
        candidate_signals=dict(
            spatial_training=refs["D"]["routes"]["spatial_training"]["supported"],
            rollout_stability=refs["D"]["routes"]["rollout_stability"]["supported"]),
        training_permission=False,
        v725_new_training_recommendation=bool(
            len(cross) == 1 and label == cross[0]
            and len(d_routes) == 1 and len(b_routes) == 1),
        v725_requirement="same route must independently reach 4/5 in C-B",
        per_seed_reports=reports,
    )


def synthetic_decision_checks():
    """Public logical boundary/counterexample checks used by preflight/self-test."""
    def empty_seed():
        masks_zero = [False] * 100
        cond_block = dict(
            h0=dict(
                P={"median": 1.0}, S={"median": 1.0},
                P_over_S={"median": 1.0}, N_over_P={"median": 0.1},
                five_way_noisy={"correct": 25, "ties": 0},
                readout={"valid": 25, "hits": 25},
            ),
            motion={str(step): {"S": {"double_count": 0, "separation_correct": 0,
                                      "pair_valid": 100},
                                "O": {"double_count": 0, "separation_correct": 0,
                                      "pair_valid": 100}}
                    for step in range(1, 9)},
            motion_masks={str(step): {
                "S_valid": [True] * 100, "S_double": masks_zero,
                "S_sep": masks_zero, "O_valid": [True] * 100,
                "O_double": masks_zero, "O_sep": masks_zero,
            } for step in range(1, 9)},
            intervention_masks={b: {
                "S_valid": [True] * 100, "S_double": masks_zero,
                "S_sep": masks_zero, "O_valid": [True] * 100,
                "O_double": masks_zero, "O_sep": masks_zero,
            } for b in BRANCHES},
        )
        arms = {}
        for arm in ARMS:
            arms[arm] = dict(real_readout={"ok": True},
                             conditions={cond: deepcopy(cond_block) for cond in CONDITIONS})
        return dict(seed=1, arms=arms)
    seed = empty_seed()
    # Proportional scaling of C (P, S, P/S all scaled together: P/S ratio stays 1)
    # must not be labelled relative spatial-contrast decline; the strict label is
    # scale change only when P and S both shrink.
    for arm in ARMS:
        for cond in CONDITIONS:
            if arm == "C":
                seed["arms"][arm]["conditions"][cond]["h0"]["P"]["median"] = 0.8
                seed["arms"][arm]["conditions"][cond]["h0"]["S"]["median"] = 0.8
                seed["arms"][arm]["conditions"][cond]["h0"]["P_over_S"]["median"] = 1.0
    spatial = _spatial_seed(seed, "D")
    require(not spatial["spatial_contrast"]["passed"],
            "proportional scale must not be relative spatial contrast")
    require(spatial["scale_change"]["passed"], "proportional scaling check")
    # Relative contrast decline: P drops without P/S dropping cannot be scale-only.
    for arm in ARMS:
        for cond in CONDITIONS:
            if arm == "C":
                seed["arms"][arm]["conditions"][cond]["h0"]["P"]["median"] = 0.8
                seed["arms"][arm]["conditions"][cond]["h0"]["S"]["median"] = 1.0
                seed["arms"][arm]["conditions"][cond]["h0"]["P_over_S"]["median"] = 0.8
    spatial2 = _spatial_seed(seed, "D")
    require(spatial2["spatial_contrast"]["passed"], "relative contrast check")
    require(not spatial2["scale_change"]["passed"], "scale change needs both P and S shrink")
    # zero signal -> ratio null, never pass
    for arm in ARMS:
        for cond in CONDITIONS:
            h0 = seed["arms"][arm]["conditions"][cond]["h0"]
            h0["S"]["median"] = 0.0
            h0["P_over_S"]["median"] = None
            h0["N_over_P"]["median"] = None
    spatial0 = _spatial_seed(seed, "D")
    require(not spatial0["spatial_contrast"]["passed"], "zero signal must not pass")
    return dict(spatial_counterexample=True,
                proportional_scale=spatial["scale_change"]["passed"],
                zero_signal=not spatial0["spatial_contrast"]["passed"],
                common_min=RULES["common_min_pairs"],
                min_seeds=RULES["min_seeds"])
