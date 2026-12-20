# SPDX-FileCopyrightText: 2026 ljm-233
# SPDX-License-Identifier: AGPL-3.0-only
"""Genesis V7.3.0 frozen diagnostic: R/U/M fork, long-horizon error propagation.

Public fixtures and the reference kernel only.  Formal archive access lives in
motion_v730_run.py behind the staged lock protocol.
"""
from collections import Counter
from hashlib import sha256
from itertools import product
import json
from functools import lru_cache
from statistics import fmean

import torch

from experiments import motion_v2_data as base_data
from experiments import motion_v710 as old
from experiments import motion_v721 as v721
from experiments import motion_v723_data as d723
from experiments import motion_v723_score as s723
from experiments import motion_v724 as v724
from experiments import two_frame_motion as v1
from experiments.motion_v2_data import frame_hash, ordered_hash, require
from experiments.motion_v2_data import SEEDS as V2_SEEDS

VERSION = "genesis-motion-v7.3.0"
BASE = "498c0924b55624add216f4f5ed36e36956b92f7f"
TARGET_BRANCH = "experiment/motion-v7-2-4"
V724_VERSION = "genesis-motion-v7.2.4"
V724_COMMIT = "498c0924b55624add216f4f5ed36e36956b92f7f"
V724_BASE = "7a98d998750e3c723926f2dfec0212d7f0f77913"
V724_SUMMARY_SHA256 = "5629794291770ff36f3ff9089aec95e90e347608ba784bae4bf07a5ab90770c5"
V724_MANIFEST_SHA256 = "311cc718fc8c80913a710d18686947a445f94d36d2179508021c9b414f5c4c0b"
V724_VERIFICATION_SHA256 = "0805b5f19e67500d3724e21a4e95e950e4bc3d693f286a081fc10fc9cd837ac6"
V724_DECISION_LABEL = "unresolved"
V723_VERSION = "genesis-motion-v7.2.3"
V723_ARCHIVE_HINT = "/tmp/v723-final-prep-c581de0"

SEEDS = tuple(V2_SEEDS)
ARMS = ("A", "B", "C", "D")
CONDITIONS = ("clear", "noise_73001")
NOISE_SEED = 73001
NOISE_SCALE = .06
WINDOWS = 256
POSITIONS_COUNT = 32
PAIRS = 128
HISTORY = 6
HORIZON = 8
RADIUS_M = .25
BATCH = 24
NEW_TAIL_BATCH = 16
OLD_WINDOWS = 200
OLD_PAIRS = 100
OLD_BATCH = 24
OLD_TAIL_BATCH = 8
BRANCHES = ("000", "100", "010", "001", "110", "101", "011", "111")
BRANCH_SET = frozenset(BRANCHES)
LABEL_BRANCH = {
    "R": "100", "U": "010", "M": "001",
    "RU_extra": "110", "RUM_extra": "111",
}
LABEL_NAMES = ("R", "U", "M", "RU_extra", "RUM_extra")
SINGLE_LABELS = ("R", "U", "M")
JOINT_LABELS = ("RU_extra", "RUM_extra")
OLD_ENDPOINT_BRANCH = {"PP": "000", "TP": "110", "PT": "001", "TT": "111"}
OLD_BRANCHES = ("PP", "TP", "PT", "TT")

POSITIONS = (
    (22, 29), (26, 27), (23, 27), (22, 28), (23, 28), (27, 27), (25, 27), (23, 29),
    (27, 102), (29, 106), (29, 103), (27, 106), (27, 104), (29, 101), (28, 105), (27, 105),
    (100, 22), (94, 27), (94, 22), (100, 27), (97, 26), (93, 24), (96, 24), (98, 22),
    (104, 97), (84, 82), (101, 69), (101, 84), (106, 89), (92, 83), (102, 92), (104, 100),
)
VELOCITIES = ((2, 0), (-1, 0), (-2, 0), (1, 0),
              (0, 2), (0, -1), (0, -2), (0, 1))
QUADRANT_COUNT = 4

EXPECTED_HISTORY_HASH = "f723fc833f77dba9b2f7659141ffe9f250f89be059a084e8028f8521bdc8c576"
EXPECTED_FULL_HASH = "7f1f521991e9d38c7c2d250c9971b9c34fab2b76522e8a4e260e22c0f041f2a1"
EXPECTED_UNIQUE_FRAMES = 1084
EXPECTED_CLEAR_HISTORY_DIGEST = "a7a0810105a795c1edb51cf1ce1a045b94e06783a671beeb92a7f1699b187511"
EXPECTED_NOISE_HISTORY_DIGEST = "0dcdf9398d81eb033989c11d7714abf7a63d71acd0f2318226682ee2f4717b26"
IDENTITY_ATOL = 1e-6
IDENTITY_RTOL = 1e-6

RULES = dict(
    radius_m=RADIUS_M,
    horizon=HORIZON,
    history=HISTORY,
    new_positions=POSITIONS_COUNT,
    new_paths=WINDOWS,
    new_pairs=PAIRS,
    new_conditions=list(CONDITIONS),
    noise_seed=NOISE_SEED,
    noise_scale=NOISE_SCALE,
    batch=BATCH,
    new_tail_batch=NEW_TAIL_BATCH,
    old_windows=OLD_WINDOWS,
    old_pairs=OLD_PAIRS,
    old_batch=OLD_BATCH,
    old_tail_batch=OLD_TAIL_BATCH,
    seeds=list(SEEDS),
    arms=list(ARMS),
    branches=list(BRANCHES),
    branch_steps=[6, 7, 8],
    lead_gain_pairs=13,
    lead_vs_other_pairs=7,
    sustain_h8_pairs=7,
    min_seeds=4,
    primary_arm="A",
    primary_condition="clear",
    denom_pairs=PAIRS,
    old_denom_pairs=OLD_PAIRS,
    ratio_float_tol=1e-12,
    identity_atol=IDENTITY_ATOL,
    identity_rtol=IDENTITY_RTOL,
)


def _require(ok, message):
    require(bool(ok), message)


def _summary_stats(values):
    return v724._summary_stats(values)


def _json_digest(obj):
    return sha256(json.dumps(obj, sort_keys=True, allow_nan=False).encode()).hexdigest()


def _tensor_digest(tensor):
    return v724._tensor_digest(tensor)


def _rms_last(x):
    return x.double().square().flatten(-3).mean(-1).sqrt()


def _safe_max_abs(a, b):
    a = a.detach().double()
    b = b.detach().double()
    d = (a - b).abs()
    return float(d.max()) if d.numel() else 0.0


@lru_cache(maxsize=1)
def fixture_paths():
    paths = tuple(
        tuple((x + t * vx, y + t * vy) for t in range(-4, 10))
        for x, y in POSITIONS for vx, vy in VELOCITIES
    )
    require(len(paths) == WINDOWS and len({tuple(p) for p in paths}) == WINDOWS,
            "wrong V7.3.0 fixture paths")
    require(all(len(p) == 14 for p in paths), "short V7.3.0 path")
    return paths


@lru_cache(maxsize=1)
def fixture_sequences():
    seq = tuple(d723.history_points(p) + tuple(p[5:13]) for p in fixture_paths())
    require(len(seq) == WINDOWS and all(len(s) == 14 for s in seq), "bad sequences")
    return seq


def fixture_audit():
    paths = list(fixture_paths())
    seq = list(fixture_sequences())
    hist_hash = ordered_hash(d723.history_points(p) for p in paths)
    full_hash = ordered_hash(seq)
    require(hist_hash == EXPECTED_HISTORY_HASH, "V7.3.0 history hash changed")
    require(full_hash == EXPECTED_FULL_HASH, "V7.3.0 full sequence hash changed")
    histories = {tuple(d723.history_points(p)) for p in paths}
    require(len(histories) == WINDOWS, "V7.3.0 unique history count")
    frames = {frame_hash(q) for s in seq for q in s}
    require(len(frames) == EXPECTED_UNIQUE_FRAMES, "V7.3.0 unique frame count")
    old_hashes = v724._old_domain_hashes()
    v724_frames = {
        frame_hash(q)
        for p in v724.fixture_paths()
        for q in d723.history_points(p) + tuple(p[5:13])
    }
    require(len(v724_frames) == 345, "V7.2.4 frame audit changed")
    overlap_old = len(frames & old_hashes)
    overlap_v724 = len(frames & v724_frames)
    require(overlap_old == 0 and overlap_v724 == 0, "new domain overlaps old domain")
    phases = Counter((x % 4, y % 4) for x, y in POSITIONS)
    require(len(phases) == 16 and set(phases.values()) == {2},
            "phase inventory changed")
    quadrants = [0, 0, 0, 0]
    for x, y in POSITIONS:
        quadrants[(1 if x > 64 else 0) + (2 if y > 64 else 0)] += 1
    require(quadrants == [8, 8, 8, 8], "quadrant inventory changed")
    require(len(set(VELOCITIES)) == 8 and len(VELOCITIES) == 8
            and all(tuple(p[4][j] - p[3][j] for j in range(2)) in VELOCITIES
                    for p in paths)
            and all(sum(1 for p in paths if tuple(p[4][j] - p[3][j] for j in range(2))
                        == vel) == POSITIONS_COUNT for vel in VELOCITIES),
            "velocity direction inventory changed")
    # Validate all mother points and rendered frames through the public renderer.
    for s in seq:
        require(all(isinstance(q, tuple) and len(q) == 2 for q in s), "bad point")
    images = v1.images([q for s in seq for q in s[:14]])
    require(bool(torch.isfinite(images).all())
            and float(images.min()) >= 0 and float(images.max()) <= 1,
            "fixture render range")
    pair_s, pair_o = pairings(paths)
    require(len(pair_s) == PAIRS and len(pair_o) == PAIRS, "pair inventory")
    return dict(
        paths=len(paths), positions=POSITIONS_COUNT,
        unique_histories=len(histories),
        unique_frames=len(frames),
        history_sha256=hist_hash, full14_sha256=full_hash,
        old_v723_overlap=overlap_old, old_v724_overlap=overlap_v724,
        phases=16, phase_multiplicity=2,
        quadrants=QUADRANT_COUNT,
        pair_S=len(pair_s), pair_O=len(pair_o),
        pair_S_sha256=_json_digest(pair_s),
        pair_O_sha256=_json_digest(pair_o),
        conditions=list(CONDITIONS),
        noise_seed=NOISE_SEED, noise_scale=NOISE_SCALE,
        batch=BATCH, tail_batch=NEW_TAIL_BATCH,
    )


def pairings(paths=None):
    paths = list(fixture_paths() if paths is None else paths)
    s, o = v724.pairings(paths)
    require(len(s) == len(paths) // 2 and len(o) == len(paths) // 2,
            "pair denominator mismatch")
    require(len(s) == PAIRS and len(o) == PAIRS if len(paths) == WINDOWS else True,
            "full pair denominator mismatch")
    return s, o


def make_base(paths=None):
    paths = list(fixture_paths() if paths is None else paths)
    return s723.make_base(paths)


def _position_groups(paths):
    groups = []
    for start in range(0, len(paths), 8):
        rows = list(range(start, start + 8))
        p4 = paths[start][4]
        require(all(paths[i][4] == p4 for i in rows), "position group mismatch")
        groups.append((start, rows))
    return groups


def condition_observations(base_case, check_reference=True):
    clean = base_case["clean"]
    paths = base_case["paths"]
    groups = _position_groups(paths)
    out = {
        "clear": dict(
            observed=clean.clone(),
            stats=dict(
                h0_diff=dict(mean=0., rms=0., pixels=0),
                history_diff=dict(mean=0., rms=0., pixels=0),
                unit_sha256=None,
                history_sha256=_tensor_digest(clean),
                group_pixel_identical=True, history_unchanged=True),
        )
    }
    gen = torch.Generator().manual_seed(NOISE_SEED)
    unit = torch.rand((len(groups), 1, 64, 64), generator=gen, dtype=torch.float32)
    expanded = unit.repeat_interleave(8, 0)
    observed = clean.clone()
    observed[:, 5] = old.camera(clean[:, 5], expanded * NOISE_SCALE)
    require(torch.equal(observed[:, :5], clean[:, :5]), "noise changed history")
    for start, rows in groups:
        require(torch.equal(observed[rows, 5],
                            observed[start:start + 1, 5].expand(len(rows), 1, 64, 64)),
                "noise not identical within p4 group")
    diff0 = observed[:, 5].double() - clean[:, 5].double()
    diff_hist = observed.double() - clean.double()
    stats = dict(
        h0_diff=dict(mean=float(diff0.mean()),
                     rms=float(diff0.square().mean().sqrt()),
                     pixels=int(diff0.numel())),
        history_diff=dict(mean=float(diff_hist.mean()),
                          rms=float(diff_hist.square().mean().sqrt()),
                          pixels=int(diff_hist.numel())),
        unit_sha256=_tensor_digest(unit),
        history_sha256=_tensor_digest(observed),
        history_sha256_clear=_tensor_digest(clean),
        group_pixel_identical=True, history_unchanged=True,
    )
    if check_reference and len(paths) == WINDOWS:
        require(stats["history_sha256_clear"] == EXPECTED_CLEAR_HISTORY_DIGEST,
                "clear history digest changed")
        require(stats["history_sha256"] == EXPECTED_NOISE_HISTORY_DIGEST,
                "noise history digest changed (PyTorch version review required)")
    out["noise_73001"] = dict(observed=observed, stats=stats)
    return out


def verify_condition_baselines(base_case, observations):
    return v724.verify_condition_baselines(base_case, observations)


def _quadrant_of_path(index):
    return (index // 8) // 8


def _quadrant_path_mask(n):
    return [torch.tensor([_quadrant_of_path(i) == q for i in range(n)], dtype=torch.bool)
            for q in range(QUADRANT_COUNT)]


@torch.inference_mode()
def fork5(model, z5, m4, y5, mt4):
    """Reference kernel: bits in order residual base, update input, memory."""
    out = {}
    for u, m in product((0, 1), repeat=2):
        h5 = model._update(y5 if u else z5, mt4 if m else m4, None)
        delta = model.predict_delta(h5)
        for r in (0, 1):
            z = (y5 if r else z5) + delta
            h = h5
            zs = [z]
            for _ in range(2):
                h = model._update(z, h, None)
                z = z + model.predict_delta(h)
                zs.append(z)
            out[f"{r}{u}{m}"] = (h5, delta, torch.stack(zs, 1))
    return out


@torch.inference_mode()
def explicit_111(model, x_observed, y1_to_y5):
    """Independent chronological -5..+5 loop for branch 111."""
    h = x_observed.new_zeros((len(x_observed), model.hidden_channels, 32, 32))
    for frame in x_observed[:, :5].unbind(1):
        h = model._update(model._encode(frame), h, None)
    h = model._update(model._encode(x_observed[:, 5]), h, None)
    for j in range(5):
        h = model._update(y1_to_y5[:, j], h, None)
    h5 = h
    delta = model.predict_delta(h5)
    z = y1_to_y5[:, 4] + delta
    zs = [z]
    for _ in range(2):
        h = model._update(z, h, None)
        z = z + model.predict_delta(h)
        zs.append(z)
    return h5, delta, torch.stack(zs, 1)


def _encode_flat(model, frames, device, batch_size=BATCH):
    frames_cpu = frames.detach().cpu()
    flat = frames_cpu.reshape(-1, 1, 64, 64)
    chunks = []
    for start in range(0, len(flat), batch_size):
        z = model.encode_frame(flat[start:start + batch_size].to(device))
        require(z.shape[1:] == (16, 32, 32) and bool(torch.isfinite(z).all()),
                "bad frame encoding")
        chunks.append(z.detach().cpu())
    return torch.cat(chunks, 0).reshape(frames_cpu.shape[0], frames_cpu.shape[1],
                                        16, 32, 32)


@torch.inference_mode()
def encode_true_all(model, base_case, device):
    """H1-H5 through unchanged v724.encode_true_frames order; H6-H8 appended."""
    first = v724.encode_true_frames(model, base_case, device, batch_size=BATCH)
    tail = _encode_flat(model, base_case["future_frames"][:, 5:8], device, BATCH)
    out = torch.cat([first, tail], 1)
    require(out.shape[:2] == (base_case["n"], 8), "true encoding shape")
    return out


def _decode_z(z, probe, energy):
    xy, flags = s723._decode_step(z, probe, energy)
    valid = torch.isfinite(xy).all(-1)
    require(bool((valid | xy.isnan().all(-1)).all()),
            "malformed rejection coordinates")
    return xy, flags


def _single_metrics(base_case, xy, valid, hits, reject, step_idx, target_idx, mask):
    n = int(mask.sum())
    v = valid[mask, step_idx]
    h = hits[mask, step_idx]
    target = base_case["targets"][target_idx][mask].double()
    err = (xy[mask, step_idx].double() - target).norm(dim=-1)
    full = n > 0 and bool(v.all())
    rej = {key: int(reject[key][mask, step_idx].sum()) for key in s723.REJECT_KEYS}
    return dict(
        n=n, valid=int(v.sum()),
        coverage=float(v.double().mean()) if n else None,
        hits=int(h.sum()), hit_rate=float(h.double().mean()) if n else None,
        mae_m=float(err.mean()) if full else None,
        p95_m=float(torch.quantile(err, .95)) if full else None,
        rejections=rej,
    )


def _pair_counts(base_case, xy, valid, hits, pairs, step):
    if not pairs:
        counts = dict(
            n_pairs=0, pair_valid=0, pair_coverage=None, double_count=0,
            double_rate=None, separation_correct=0, separation_rate=None,
            separation_error_mean_m=None, separation_error_p95_m=None,
            missing_pair_valid=0)
        return counts, {"valid": [], "double": [], "sep": []}
    left = torch.tensor([p[0] for p in pairs], dtype=torch.long)
    right = torch.tensor([p[1] for p in pairs], dtype=torch.long)
    require(int(left.min()) >= 0 and int(right.min()) >= 0
            and int(left.max()) < len(xy) and int(right.max()) < len(xy),
            "pair index out of range")
    v = valid[left] & valid[right]
    dbl = hits[left] & hits[right]
    exp = (base_case["velocity"].double()[right]
           - base_case["velocity"].double()[left]) * step
    pred = xy[right].double() - xy[left].double()
    err = (pred - exp).norm(dim=-1)
    sep = v & (err <= RADIUS_M)
    vals = err[v]
    counts = dict(
        n_pairs=len(pairs), pair_valid=int(v.sum()),
        pair_coverage=float(v.double().mean()),
        double_count=int(dbl.sum()),
        double_rate=float(dbl.double().mean()),
        separation_correct=int(sep.sum()),
        separation_rate=float(sep.double().mean()),
        separation_error_mean_m=float(vals.mean()) if len(vals) else None,
        separation_error_p95_m=(float(torch.quantile(vals, .95))
                                if len(vals) == len(pairs) and len(pairs) else None),
        missing_pair_valid=int(len(pairs) - int(v.sum())),
    )
    masks = {"valid": v.tolist(), "double": dbl.tolist(), "sep": sep.tolist()}
    require(all(len(x) == len(pairs) for x in masks.values()),
            "pair mask denominator mismatch")
    return counts, masks


def _s_pair_extras(base_case, xy, valid, pairs, step):
    if not pairs:
        return dict(forward_ratio_mean=None, forward_error_mean_m=None,
                    lateral_error_mean_m=None, lateral_signed_mean_m=None)
    slow = torch.tensor([p[0] for p in pairs], dtype=torch.long)
    fast = torch.tensor([p[1] for p in pairs], dtype=torch.long)
    v = valid[slow] & valid[fast]
    vel = base_case["velocity"].double()
    sp = base_case["speed"].double()
    require(bool((sp[fast] == 1.0).all()) and bool((sp[slow] == .5).all()),
            "S pair orientation changed")
    u = vel[fast] / sp[fast, None]
    normal = torch.stack((-u[:, 1], u[:, 0]), 1)
    exp = (vel[fast] - vel[slow]) * step
    pred = xy[fast].double() - xy[slow].double()
    delta = pred - exp
    fwd = (pred * u).sum(-1)
    denom = (exp * u).sum(-1)
    ratio = torch.where(denom.abs() > 1e-8, fwd / denom,
                        torch.full_like(fwd, float("nan")))
    vals = v
    return dict(
        forward_ratio_mean=float(ratio[vals].mean()) if int(vals.sum()) else None,
        forward_error_mean_m=(float((delta * u).sum(-1)[vals].mean())
                              if int(vals.sum()) else None),
        lateral_error_mean_m=(float((delta * normal).sum(-1).abs()[vals].mean())
                              if int(vals.sum()) else None),
        lateral_signed_mean_m=(float((delta * normal).sum(-1)[vals].mean())
                               if int(vals.sum()) else None),
    )


def summarize_sequence_metrics(base_case, arrays, pairs_s, pairs_o, targets):
    """Summarize single/S/O metrics for arrays with local target indices."""
    n = len(arrays["xy"])
    slow = base_case["slow"]
    all_mask = torch.ones(n, dtype=torch.bool)
    out = {}
    for local_idx, target_idx in enumerate(targets):
        step = target_idx + 1
        block = {"single": {}, "S": {}, "O": {}}
        for name, mask in (("overall", all_mask), ("slow", slow), ("fast", ~slow)):
            block["single"][name] = _single_metrics(
                base_case, arrays["xy"], arrays["valid"], arrays["hits"],
                arrays["reject"], local_idx, target_idx, mask)
        for pname, pairs in (("S", pairs_s), ("O", pairs_o)):
            xy_s = arrays["xy"][:, local_idx]
            valid_s = arrays["valid"][:, local_idx]
            hits_s = arrays["hits"][:, local_idx]
            counts, _ = _pair_counts(base_case, xy_s, valid_s, hits_s, pairs, step)
            if pname == "S":
                counts.update(_s_pair_extras(base_case, xy_s, valid_s, pairs, step))
            else:
                counts.update(forward_ratio_mean=None, forward_error_mean_m=None,
                              lateral_error_mean_m=None, lateral_signed_mean_m=None)
            block[pname] = counts
        out[str(step)] = block
    return out


def summarize_quadrants(base_case, arrays, pairs_s, pairs_o):
    n = len(arrays["xy"])
    qmasks = _quadrant_path_mask(n)
    out = {}
    for q, qmask in enumerate(qmasks):
        block = {"paths": int(qmask.sum()), "steps": {}}
        for local_idx, target_idx in enumerate((5, 6, 7)):
            step = target_idx + 1
            sblock = {"single": {}}
            for name, mask in (("overall", qmask), ("slow", qmask & base_case["slow"]),
                               ("fast", qmask & ~base_case["slow"])):
                sblock["single"][name] = _single_metrics(
                    base_case, arrays["xy"], arrays["valid"], arrays["hits"],
                    arrays["reject"], local_idx, target_idx, mask)
            for pname, pairs in (("S", pairs_s), ("O", pairs_o)):
                q_pairs = [p for p in pairs if _quadrant_of_path(p[0]) == q]
                require(all(_quadrant_of_path(p[1]) == q for p in q_pairs),
                        "pair crossed quadrant")
                counts, _ = _pair_counts(
                    base_case, arrays["xy"][:, local_idx].double(),
                    arrays["valid"][:, local_idx], arrays["hits"][:, local_idx],
                    q_pairs, step)
                if pname == "S":
                    counts.update(_s_pair_extras(
                        base_case, arrays["xy"][:, local_idx].double(),
                        arrays["valid"][:, local_idx], q_pairs, step))
                else:
                    counts.update(forward_ratio_mean=None, forward_error_mean_m=None,
                                  lateral_error_mean_m=None, lateral_signed_mean_m=None)
                sblock[pname] = counts
            block["steps"][str(step)] = sblock
        out[str(q)] = block
    return out


def _pair_masks_all_steps(base_case, arrays, pairs, steps=(5, 6, 7)):
    out = {}
    for local_idx, target_idx in enumerate((5, 6, 7)):
        xy = arrays["xy"][:, local_idx]
        valid = arrays["valid"][:, local_idx]
        hits = arrays["hits"][:, local_idx]
        _, masks = _pair_counts(base_case, xy, valid, hits, pairs, target_idx + 1)
        out[str(target_idx + 1)] = masks
    return out


def _bit_transition(candidate, reference, candidate_valid, reference_valid):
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


def branch_transitions(base_case, branch_arrays, pairs_s, pairs_o):
    ref = branch_arrays["000"]
    ref_masks = {
        pname: _pair_masks_all_steps(base_case, ref, pairs)
        for pname, pairs in (("S", pairs_s), ("O", pairs_o))
    }
    out = {}
    for branch in BRANCHES:
        arr = branch_arrays[branch]
        bm = {pname: _pair_masks_all_steps(base_case, arr, pairs)
              for pname, pairs in (("S", pairs_s), ("O", pairs_o))}
        trans = {}
        for local_idx, target_idx in enumerate((5, 6, 7)):
            step = str(target_idx + 1)
            sblock = {}
            for scope, mask in (("overall", torch.ones(len(arr["xy"]), dtype=torch.bool)),
                                ("slow", base_case["slow"]),
                                ("fast", ~base_case["slow"])):
                c_hit = arr["hits"][mask, local_idx]
                r_hit = ref["hits"][mask, local_idx]
                c_val = arr["valid"][mask, local_idx]
                r_val = ref["valid"][mask, local_idx]
                sblock[scope] = dict(
                    hits=_bit_transition(c_hit, r_hit, c_val, r_val),
                    valid=_bit_transition(c_val, r_val, c_val, r_val),
                )
            pblock = {}
            for pname in ("S", "O"):
                cp = bm[pname][step]
                rp = ref_masks[pname][step]
                pblock[pname] = {
                    "valid": _bit_transition(
                        torch.tensor(cp["valid"]), torch.tensor(rp["valid"]),
                        torch.tensor(cp["valid"]), torch.tensor(rp["valid"])),
                    "double": _bit_transition(
                        torch.tensor(cp["double"]), torch.tensor(rp["double"]),
                        torch.tensor(cp["valid"]), torch.tensor(rp["valid"])),
                    "sep": _bit_transition(
                        torch.tensor(cp["sep"]), torch.tensor(rp["sep"]),
                        torch.tensor(cp["valid"]), torch.tensor(rp["valid"])),
                }
            trans[step] = dict(single=sblock, pairs=pblock)
        out[branch] = trans
    return out


def continuity_vs_000(base_case, branch_arrays, pairs_s, pairs_o):
    ref = branch_arrays["000"]
    ref_pair = {
        pname: _pair_masks_all_steps(base_case, ref, pairs)
        for pname, pairs in (("S", pairs_s), ("O", pairs_o))
    }
    out = {}
    for branch in BRANCHES:
        arr = branch_arrays[branch]
        b_pair = {
            pname: _pair_masks_all_steps(base_case, arr, pairs)
            for pname, pairs in (("S", pairs_s), ("O", pairs_o))
        }
        single = {
            "triple_hits": int((arr["hits"][:, 0] & arr["hits"][:, 1]
                                & arr["hits"][:, 2]).sum()),
            "slow_triple_hits": int((arr["hits"][base_case["slow"], 0]
                                     & arr["hits"][base_case["slow"], 1]
                                     & arr["hits"][base_case["slow"], 2]).sum()),
            "fast_triple_hits": int((arr["hits"][~base_case["slow"], 0]
                                     & arr["hits"][~base_case["slow"], 1]
                                     & arr["hits"][~base_case["slow"], 2]).sum()),
            "h6_gained": int((arr["hits"][:, 0] & ~ref["hits"][:, 0]).sum()),
            "h6_gained_kept_to_h8": int(
                (arr["hits"][:, 0] & ~ref["hits"][:, 0]
                 & arr["hits"][:, 1] & arr["hits"][:, 2]).sum()),
            "h6_gained_lost_by_h8": int(
                (arr["hits"][:, 0] & ~ref["hits"][:, 0]
                 & ~arr["hits"][:, 2]).sum()),
            "h8_new_losses_vs_000": int(
                (~arr["hits"][:, 2] & ref["hits"][:, 2]).sum()),
            "h8_new_gains_vs_000": int(
                (arr["hits"][:, 2] & ~ref["hits"][:, 2]).sum()),
        }
        pairs = {}
        for pname in ("S", "O"):
            c = b_pair[pname]
            r = ref_pair[pname]
            pairs[pname] = dict(
                triple_double=int(sum(
                    1 for x, y, z in zip(c["6"]["double"], c["7"]["double"],
                                         c["8"]["double"]) if x and y and z)),
                h6_gained=int(sum(1 for x, y in zip(c["6"]["double"], r["6"]["double"])
                                  if x and not y)),
                h6_gained_kept_to_h8=int(sum(
                    1 for x6, y6, x7, x8 in zip(
                        c["6"]["double"], r["6"]["double"],
                        c["7"]["double"], c["8"]["double"])
                    if x6 and not y6 and x7 and x8)),
                h6_gained_lost_by_h8=int(sum(
                    1 for x6, y6, x8 in zip(
                        c["6"]["double"], r["6"]["double"], c["8"]["double"])
                    if x6 and not y6 and not x8)),
                h8_new_losses_vs_000=int(sum(
                    1 for x8, y8 in zip(c["8"]["double"], r["8"]["double"])
                    if not x8 and y8)),
                h8_new_gains_vs_000=int(sum(
                    1 for x8, y8 in zip(c["8"]["double"], r["8"]["double"])
                    if x8 and not y8)),
            )
        out[branch] = dict(single=single, pairs=pairs)
    return out


def _effects_for_counts(counts):
    """Simple effects, pair interactions and third-order contrast for one metric."""
    y = {b: int(counts[b]) for b in BRANCHES}

    def diff(a, b):
        return y[a] - y[b]

    single = {"R": diff("100", "000"), "U": diff("010", "000"),
              "M": diff("001", "000")}
    simple = {
        "R": {
            "U0M0": diff("100", "000"), "U0M1": diff("101", "001"),
            "U1M0": diff("110", "010"), "U1M1": diff("111", "011"),
        },
        "U": {
            "R0M0": diff("010", "000"), "R0M1": diff("011", "001"),
            "R1M0": diff("110", "100"), "R1M1": diff("111", "101"),
        },
        "M": {
            "R0U0": diff("001", "000"), "R0U1": diff("011", "010"),
            "R1U0": diff("101", "100"), "R1U1": diff("111", "110"),
        },
    }
    for key in simple:
        simple[key]["mean"] = fmean(simple[key][v] for v in simple[key])
    i_ru_m0 = y["110"] - y["100"] - y["010"] + y["000"]
    i_ru_m1 = y["111"] - y["101"] - y["011"] + y["001"]
    i_rm_u0 = y["101"] - y["100"] - y["001"] + y["000"]
    i_rm_u1 = y["111"] - y["110"] - y["011"] + y["010"]
    i_um_r0 = y["011"] - y["010"] - y["001"] + y["000"]
    i_um_r1 = y["111"] - y["110"] - y["101"] + y["100"]
    return dict(
        single_swaps_vs_000=single,
        simple=simple,
        interactions_second={
            "RU_M0": i_ru_m0, "RU_M1": i_ru_m1,
            "RM_U0": i_rm_u0, "RM_U1": i_rm_u1,
            "UM_R0": i_um_r0, "UM_R1": i_um_r1,
        },
        interactions_third={
            "RUM": i_ru_m1 - i_ru_m0,
        },
    )


def behavioral_effects(branch_metrics):
    metrics = (
        "S_double", "O_double", "S_sep", "O_sep",
        "S_pair_valid", "O_pair_valid",
        "single_hits", "single_valid",
        "single_hits_slow", "single_hits_fast",
        "single_valid_slow", "single_valid_fast",
    )
    out = {}
    for step in (6, 7, 8):
        out[str(step)] = {}
        for metric in metrics:
            counts = {}
            for branch in BRANCHES:
                block = branch_metrics[branch][str(step)]
                if metric == "S_double":
                    v = block["S"]["double_count"]
                elif metric == "O_double":
                    v = block["O"]["double_count"]
                elif metric == "S_sep":
                    v = block["S"]["separation_correct"]
                elif metric == "O_sep":
                    v = block["O"]["separation_correct"]
                elif metric == "S_pair_valid":
                    v = block["S"]["pair_valid"]
                elif metric == "O_pair_valid":
                    v = block["O"]["pair_valid"]
                elif metric == "single_hits":
                    v = block["single"]["overall"]["hits"]
                elif metric == "single_valid":
                    v = block["single"]["overall"]["valid"]
                elif metric == "single_hits_slow":
                    v = block["single"]["slow"]["hits"]
                elif metric == "single_hits_fast":
                    v = block["single"]["fast"]["hits"]
                elif metric == "single_valid_slow":
                    v = block["single"]["slow"]["valid"]
                else:
                    v = block["single"]["fast"]["valid"]
                counts[branch] = v
            eff = _effects_for_counts(counts)
            eff["counts"] = counts
            out[str(step)][metric] = eff
    return out


def compare_masks(cand, ref, k=None):
    require(len(cand["double"]) == len(cand["valid"]) == len(ref["double"])
            == len(ref["valid"]) == PAIRS, "mask denominator mismatch")
    require(all(isinstance(x, bool) for x in cand["double"] + cand["valid"]
                + ref["double"] + ref["valid"]), "masks must be booleans")
    x_dbl = torch.tensor(cand["double"], dtype=torch.bool)
    y_dbl = torch.tensor(ref["double"], dtype=torch.bool)
    x_val = torch.tensor(cand["valid"], dtype=torch.bool)
    y_val = torch.tensor(ref["valid"], dtype=torch.bool)
    raw = int(x_dbl.sum() - y_dbl.sum())
    m_x = PAIRS - int(x_val.sum())
    m_y = PAIRS - int(y_val.sum())
    common = x_val & y_val
    both_double_answered = int(common.sum())
    common_diff = int((x_dbl & common).sum() - (y_dbl & common).sum())
    lower = raw - m_y
    upper = raw + m_x
    res = dict(
        raw_difference=raw, common_answered=both_double_answered,
        common_difference=common_diff,
        candidate_double=int(x_dbl.sum()), reference_double=int(y_dbl.sum()),
        missing_candidate=m_x, missing_reference=m_y,
        range_lower=lower, range_upper=upper,
        candidate_valid=int(x_val.sum()), reference_valid=int(y_val.sum()),
    )
    if k is not None:
        res.update(
            threshold=int(k),
            raw_pass=bool(raw >= k),
            common_pass=bool(common_diff >= k),
            lower_pass=bool(lower >= k),
            passed=bool(raw >= k and common_diff >= k and lower >= k),
            coverage_sensitive=bool(raw >= k and (common_diff < k or lower < k)),
        )
    return res


def pairwise_h6(base_case, branch_arrays, pairs_s):
    masks = {}
    for branch in BRANCHES:
        xy = branch_arrays[branch]["xy"][:, 0]
        valid = branch_arrays[branch]["valid"][:, 0]
        hits = branch_arrays[branch]["hits"][:, 0]
        _, m = _pair_counts(base_case, xy, valid, hits, pairs_s, 6)
        masks[branch] = dict(double=m["double"], valid=m["valid"])
    out = []
    for i, x in enumerate(BRANCHES):
        for y in BRANCHES[i + 1:]:
            block = compare_masks(masks[x], masks[y])
            block["X"] = x
            block["Y"] = y
            out.append(block)
    return out


def _masked_stat(samples):
    return _summary_stats(torch.cat(samples, 0) if samples else torch.empty(0))


def _cosine_stats(ep, q):
    dot = (ep * q).flatten(1).sum(1)
    den = ep.flatten(1).norm(dim=1) * q.flatten(1).norm(dim=1)
    cos = torch.where(den > 0, dot / den, torch.full_like(dot, float("nan")))
    return cos


def _decode_equal(a, b, probe, energy):
    xa, fa = _decode_z(a, probe, energy)
    xb, fb = _decode_z(b, probe, energy)
    va = torch.isfinite(xa).all(-1)
    vb = torch.isfinite(xb).all(-1)
    ok = torch.equal(va, vb) and all(
        torch.equal(fa[k], fb[k]) for k in s723.REJECT_KEYS)
    both = va & vb
    if bool(both.any()):
        ok = ok and torch.equal(xa[both], xb[both])
    return bool(ok)


@torch.inference_mode()
def evaluate_condition_v730(model, probe, base_case, observed, true_enc, device,
                            pairs_s=None, pairs_o=None, batch_size=BATCH,
                            return_raw=False, check_explicit_111=False):
    require(not model.training and not any(p.requires_grad for p in model.parameters()),
            "freeze model")
    require(all(torch.isfinite(p).all() for p in model.parameters()), "nonfinite model")
    require(all(torch.isfinite(t).all() for t in probe), "nonfinite probe")
    require(observed.shape[0] == base_case["n"]
            and observed.shape[1:] == (6, 1, 64, 64), "bad observed history")
    if pairs_s is None or pairs_o is None:
        pairs_s, pairs_o = pairings(base_case["paths"])
    require(len(pairs_s) == len(pairs_o) == base_case["n"] // 2,
            "pair denominator")
    n = base_case["n"]
    true_enc = true_enc.detach().cpu()
    require(true_enc.shape[:2] == (n, 8), "true encoding shape")
    energy = v724.readout.template_energy(probe)
    branch_xy = {b: [[] for _ in range(3)] for b in BRANCHES}
    branch_rej = {b: {k: [[] for _ in range(3)] for k in s723.REJECT_KEYS}
                  for b in BRANCHES}
    native_xy = [[] for _ in range(5)]
    native_rej = {k: [[] for _ in range(5)] for k in s723.REJECT_KEYS}
    cont_acc = {}
    def acc(key, val):
        cont_acc.setdefault(key, []).append(val.detach().cpu().double())
    r_max = 0.0
    identity_max = 0.0
    checks = dict(
        native_000_equal=True, native_delta_equal=True,
        r_identity_ok=True, raw4_negative_ok=True,
        continuous_identity_ok=True,
        explicit_111_checked=bool(check_explicit_111),
        explicit_111_equal=True if check_explicit_111 else None,
    )
    for start in range(0, n, batch_size):
        end = min(start + batch_size, n)
        x = observed[start:end].to(device)
        require(bool(torch.isfinite(x).all()) and float(x.min()) >= 0
                and float(x.max()) <= 1, "bad observed input")
        z, h = v721.rollout(model, x, "A")
        require(z.shape[1:] == (8, 16, 32, 32) and h.shape[1:] == (8, 16, 32, 32),
                "unexpected rollout shape")
        require(bool(torch.isfinite(z).all()) and bool(torch.isfinite(h).all()),
                "nonfinite rollout state")
        z5, m4, m0 = z[:, 4], h[:, 4], h[:, 0]
        true_b = true_enc[start:end].to(device)
        y5 = true_b[:, 4]
        mt4 = m0
        for j in range(4):
            mt4 = model._update(true_b[:, j], mt4, None)
        require(bool(torch.isfinite(mt4).all()), "nonfinite mt4")
        out = fork5(model, z5, m4, y5, mt4)
        require(set(out) == BRANCH_SET, "fork branch inventory")
        for b, (h5, delta, zs) in out.items():
            require(bool(torch.isfinite(h5).all()) and bool(torch.isfinite(delta).all())
                    and bool(torch.isfinite(zs).all()), f"nonfinite branch {b}")
        if not torch.equal(out["000"][2], z[:, 5:8]):
            checks["native_000_equal"] = False
        require(checks["native_000_equal"], "000 does not match native H6-H8")
        if check_explicit_111:
            h_exp, d_exp, zs_exp = explicit_111(model, x, true_b[:, :5])
            if not (torch.equal(h_exp, out["111"][0])
                    and torch.equal(d_exp, out["111"][1])
                    and torch.equal(zs_exp, out["111"][2])):
                checks["explicit_111_equal"] = False
            require(checks["explicit_111_equal"], "111 independent loop mismatch")
        # Native H1-H5 decoded results.
        for s in range(5):
            xy, fl = _decode_z(z[:, s], probe, energy)
            native_xy[s].append(xy)
            for k in s723.REJECT_KEYS:
                native_rej[k][s].append(fl[k])
        # All eight branches H6-H8 decoded results.
        for b in BRANCHES:
            zs = out[b][2]
            for s in range(3):
                xy, fl = _decode_z(zs[:, s], probe, energy)
                branch_xy[b][s].append(xy)
                for k in s723.REJECT_KEYS:
                    branch_rej[b][k][s].append(fl[k])
        # Actual native increments, errors and FP64 identity.
        z0 = model.encode_frame(x[:, 5])
        y0 = model.encode_frame(base_case["clean"][start:end, 5].to(device))
        require(bool(torch.isfinite(z0).all()) and bool(torch.isfinite(y0).all()),
                "nonfinite H0 encoding")
        y_b = true_b
        eps = torch.finfo(torch.float32).eps
        e_prev = z0 - y0
        y_prev = y0
        for gname, sl in (("raw4", slice(0, 4)), ("learned", slice(4, 16))):
            acc(f"e0.{gname}.mse", e_prev[:, sl].double().square().flatten(1).mean(1))
        for t in range(8):
            h_prev = h[:, t]
            delta_t = model.predict_delta(h_prev)
            require(bool(torch.isfinite(delta_t).all()), "nonfinite native delta")
            prev = z0 if t == 0 else z[:, t - 1]
            if not torch.equal(prev + delta_t, z[:, t]):
                checks["native_delta_equal"] = False
            require(checks["native_delta_equal"], "native increment mismatch")
            y_t = y_b[:, t]
            q_t = delta_t - (y_t - y_prev)
            e_t = z[:, t] - y_t
            require(bool(torch.isfinite(q_t).all()) and bool(torch.isfinite(e_t).all()),
                    "nonfinite error")
            for gname, sl in (("raw4", slice(0, 4)), ("learned", slice(4, 16))):
                ep = e_prev[:, sl].double()
                qq = q_t[:, sl].double()
                ee = e_t[:, sl].double()
                mse_e_prev = ep.square().flatten(1).mean(1)
                mse_e = ee.square().flatten(1).mean(1)
                mse_q = qq.square().flatten(1).mean(1)
                cross = (ep * qq).flatten(1).mean(1)
                rhs = mse_e_prev + mse_q + 2 * cross
                id_abs = (mse_e - rhs).abs()
                id_rel = id_abs / rhs.abs().clamp_min(1e-30)
                identity_max = max(identity_max, float(id_abs.max()))
                if not bool(torch.allclose(mse_e, rhs, atol=IDENTITY_ATOL, rtol=IDENTITY_RTOL)):
                    checks["continuous_identity_ok"] = False
                acc(f"step{t+1}.{gname}.mse_e", mse_e)
                acc(f"step{t+1}.{gname}.mse_q", mse_q)
                acc(f"step{t+1}.{gname}.cross", cross)
                acc(f"step{t+1}.{gname}.cosine", _cosine_stats(ep, qq))
                acc(f"step{t+1}.{gname}.identity_abs", id_abs)
                acc(f"step{t+1}.{gname}.identity_rel", id_rel)
            e_prev = e_t
            y_prev = y_t
        require(checks["continuous_identity_ok"], "error energy identity failed")
        # R identity: same U/M, different R share m5/delta; H6 diff = y5-z5.
        for u, m in product((0, 1), repeat=2):
            o0 = out[f"0{u}{m}"]
            o1 = out[f"1{u}{m}"]
            require(torch.equal(o0[0], o1[0]) and torch.equal(o0[1], o1[1]),
                    "R changed m5/delta")
            diff = (o1[2][:, 0] - o0[2][:, 0]).double()
            target = (y5 - z5).double()
            r_max = max(r_max, float((diff - target).abs().max()))
            if not bool(torch.allclose(diff, target, atol=IDENTITY_ATOL, rtol=IDENTITY_RTOL)):
                checks["r_identity_ok"] = False
            # Raw-4-only negative control: learned H6 and readout unchanged.
            z5_mix = torch.cat([y5[:, :4], z5[:, 4:]], dim=1)
            z6_neg = z5_mix + o0[1]
            z6_ref = o0[2][:, 0]
            if not torch.equal(z6_neg[:, 4:], z6_ref[:, 4:]):
                checks["raw4_negative_ok"] = False
            if not _decode_equal(z6_neg, z6_ref, probe, energy):
                checks["raw4_negative_ok"] = False
        require(checks["r_identity_ok"], "R difference identity failed")
        require(checks["raw4_negative_ok"], "raw-4 negative control failed")
        # H6 special errors.
        y6 = y_b[:, 5]
        true_inc = y6 - y5
        for u, m in product((0, 1), repeat=2):
            key = f"UM_{u}{m}"
            err = out[f"0{u}{m}"][1] - true_inc
            for gname, sl in (("raw4", slice(0, 4)), ("learned", slice(4, 16))):
                ee = err[:, sl].double()
                acc(f"h6_delta_error.{key}.{gname}.mse", ee.square().flatten(1).mean(1))
                acc(f"h6_delta_error.{key}.{gname}.cosine",
                    _cosine_stats(ee, true_inc[:, sl].double()))
        for b in BRANCHES:
            err = out[b][2][:, 0] - y6
            for gname, sl in (("raw4", slice(0, 4)), ("learned", slice(4, 16))):
                ee = err[:, sl].double()
                acc(f"h6_branch_error.{b}.{gname}.mse", ee.square().flatten(1).mean(1))
                acc(f"h6_branch_error.{b}.{gname}.cosine",
                    _cosine_stats(ee, y6[:, sl].double()))
    # Concatenate arrays.
    branch_arrays = {}
    for b in BRANCHES:
        xy = torch.stack([torch.cat(branch_xy[b][s], 0) for s in range(3)], 1)
        rej = {
            k: torch.stack([torch.cat(branch_rej[b][k][s], 0) for s in range(3)], 1)
            for k in s723.REJECT_KEYS
        }
        valid = xy.isfinite().all(-1)
        require(torch.equal(valid, ~torch.stack(
            [rej[k] for k in s723.REJECT_KEYS], -1).any(-1)),
            "branch rejection flags mismatch")
        arr = dict(xy=xy, valid=valid, reject=rej)
        target_all = torch.stack([base_case["targets"][5 + s].double()
                                  for s in range(3)], 1)
        arr["hits"] = valid & ((xy - target_all).norm(dim=-1) <= RADIUS_M)
        branch_arrays[b] = arr
    native_xy_t = torch.stack([torch.cat(native_xy[s], 0) for s in range(5)], 1)
    native_rej_t = {
        k: torch.stack([torch.cat(native_rej[k][s], 0) for s in range(5)], 1)
        for k in s723.REJECT_KEYS
    }
    native_valid = native_xy_t.isfinite().all(-1)
    require(torch.equal(native_valid, ~torch.stack(
        [native_rej_t[k] for k in s723.REJECT_KEYS], -1).any(-1)),
        "native rejection flags mismatch")
    native_arrays = dict(xy=native_xy_t, valid=native_valid, reject=native_rej_t)
    native_targets = torch.stack([base_case["targets"][s].double()
                                  for s in range(5)], 1)
    native_arrays["hits"] = native_valid & (
        (native_xy_t - native_targets).norm(dim=-1) <= RADIUS_M)
    branch_metrics = {
        b: summarize_sequence_metrics(base_case, branch_arrays[b],
                                       pairs_s, pairs_o, targets=[5, 6, 7])
        for b in BRANCHES
    }
    native_h1_h5 = summarize_sequence_metrics(
        base_case, native_arrays, pairs_s, pairs_o, targets=[0, 1, 2, 3, 4])
    decision_masks = {}
    for b in BRANCHES:
        sm = _pair_masks_all_steps(base_case, branch_arrays[b], pairs_s)
        decision_masks[b] = {
            "6": {"double": sm["6"]["double"], "valid": sm["6"]["valid"]},
            "8": {"double": sm["8"]["double"], "valid": sm["8"]["valid"]},
        }
    quadrants = {b: summarize_quadrants(base_case, branch_arrays[b],
                                         pairs_s, pairs_o) for b in BRANCHES}
    transitions = branch_transitions(base_case, branch_arrays, pairs_s, pairs_o)
    continuity = continuity_vs_000(base_case, branch_arrays, pairs_s, pairs_o)
    effects = behavioral_effects(branch_metrics)
    pairwise = pairwise_h6(base_case, branch_arrays, pairs_s) if len(pairs_s) == PAIRS else None
    continuous = {}
    for key, vals in cont_acc.items():
        continuous[key] = _summary_stats(torch.cat(vals, 0))
    result = dict(
        branch_metrics=branch_metrics,
        native_000_h1_h5=native_h1_h5,
        decision_masks=decision_masks,
        quadrants=quadrants,
        transitions=transitions,
        continuity=continuity,
        behavioral_effects=effects,
        pairwise_h6=pairwise,
        continuous=continuous,
        checks=dict(checks, r_identity_max_abs=r_max,
                    continuous_identity_max_abs=identity_max),
    )
    if return_raw:
        result["raw"] = dict(branch_arrays=branch_arrays,
                             native_arrays=native_arrays)
    return result


def real_readout_all(model, probe, base_case, true_enc, device, batch_size=BATCH):
    energy = v724.readout.template_energy(probe)
    out = {}
    n = base_case["n"]
    for idx in range(8):
        xy_parts, rej_parts = [], []
        for start in range(0, n, batch_size):
            sl = slice(start, min(start + batch_size, n))
            z = true_enc[sl, idx].to(device)
            xy, fl = _decode_z(z, probe, energy)
            xy_parts.append(xy)
            rej_parts.append(fl)
        xy = torch.cat(xy_parts, 0)
        valid = torch.isfinite(xy).all(-1)
        target = base_case["targets"][idx].double()
        hits = valid & ((xy - target).norm(dim=-1) <= RADIUS_M)
        reject = {k: sum(int(f[k].sum()) for f in rej_parts) for k in s723.REJECT_KEYS}
        out[str(idx + 1)] = dict(
            valid=int(valid.sum()), hits=int(hits.sum()), total=int(n),
            all_valid=bool(valid.all()), all_hit=bool(hits.all()),
            ok=bool(valid.all() and hits.all()), rejections=reject)
    out["eligible_h5_h6"] = bool(out["5"]["ok"] and out["6"]["ok"])
    out["eligible_h8"] = bool(out["8"]["ok"])
    return out


LABEL_REQUIREMENTS = {
    "R": [("100", "000", 13), ("100", "010", 7), ("100", "001", 7)],
    "U": [("010", "000", 13), ("010", "100", 7), ("010", "001", 7)],
    "M": [("001", "000", 13), ("001", "100", 7), ("001", "010", 7)],
    "RU_extra": [("110", "000", 13), ("110", "100", 7), ("110", "010", 7)],
    "RUM_extra": [("111", "000", 13), ("111", "110", 7),
                  ("111", "101", 7), ("111", "011", 7)],
}
ROUTE_GUIDANCE = {
    "R": "prioritise residual-base correction without true frames",
    "U": "prioritise input feedback versus true-encoding distribution gap",
    "M": "prioritise repairing recurrent state from autonomous history",
    "joint_only": "prioritise two-path consistency research",
    "multiple_single": "multiple single-swap leads; keep routes separate",
    "unresolved": "inspect separation, abstention and error cross terms first",
}


def _get_arm_condition(per_seed, seed, arm, cond):
    return per_seed[str(seed)]["arms"][arm]["conditions"][cond]


def _get_s_masks(condition_entry, step, branch):
    block = condition_entry["decision_masks"][branch][str(step)]
    require(set(block) == {"double", "valid"}, "decision mask fields")
    return block


def _readout_step_ok(block):
    return bool(block["total"] == WINDOWS and block["valid"] == WINDOWS
                and block["hits"] == WINDOWS)


def _readout_eligible_h5_h6(arm_entry):
    real = arm_entry["real_readout"]
    return bool(_readout_step_ok(real["5"]) and _readout_step_ok(real["6"]))


def _readout_eligible_h8(arm_entry):
    return _readout_step_ok(arm_entry["real_readout"]["8"])


def _seed_arm_condition_report(per_seed, seed, arm, cond):
    row = per_seed[str(seed)]
    arm_entry = row["arms"][arm]
    cond_entry = arm_entry["conditions"][cond]
    eligible = _readout_eligible_h5_h6(arm_entry)
    label_checks = {}
    labels = {}
    for label, requirements in LABEL_REQUIREMENTS.items():
        checks = []
        passed = True
        for cand, ref, k in requirements:
            cmp = compare_masks(
                _get_s_masks(cond_entry, 6, cand),
                _get_s_masks(cond_entry, 6, ref), k)
            checks.append(dict(candidate=cand, reference=ref, **cmp))
            passed = passed and bool(cmp["passed"])
        label_checks[label] = checks
        labels[label] = bool(eligible and passed)
    return dict(seed=seed, arm=arm, condition=cond, eligible=eligible,
                labels=labels, label_checks=label_checks)


def _aggregate_arm_condition(per_seed, arm, cond):
    reports = [_seed_arm_condition_report(per_seed, seed, arm, cond)
               for seed in SEEDS]
    support = {}
    for label in LABEL_NAMES:
        seeds = [r["seed"] for r in reports if r["labels"][label]]
        support[label] = dict(
            seeds=seeds, count=len(seeds),
            supported=bool(len(seeds) >= RULES["min_seeds"]))
    single_supported = [l for l in SINGLE_LABELS if support[l]["supported"]]
    joint_supported = [l for l in JOINT_LABELS if support[l]["supported"]]
    if single_supported:
        route = single_supported[0] if len(single_supported) == 1 else "multiple_single"
    elif joint_supported:
        route = "joint_only"
    else:
        route = "unresolved"
    sustained = {}
    for label in LABEL_NAMES:
        if not support[label]["supported"]:
            continue
        branch = LABEL_BRANCH[label]
        supporting = support[label]["seeds"]
        details = []
        sustain_seeds = []
        for seed in supporting:
            row = per_seed[str(seed)]
            arm_entry = row["arms"][arm]
            cond_entry = arm_entry["conditions"][cond]
            h6_cmp = compare_masks(
                _get_s_masks(cond_entry, 6, branch),
                _get_s_masks(cond_entry, 6, "000"))
            h8_cmp = compare_masks(
                _get_s_masks(cond_entry, 8, branch),
                _get_s_masks(cond_entry, 8, "000"), RULES["sustain_h8_pairs"])
            h8_readout_ok = _readout_eligible_h8(arm_entry)
            h6_d = _get_s_masks(cond_entry, 6, branch)
            r6_d = _get_s_masks(cond_entry, 6, "000")
            h8_d = _get_s_masks(cond_entry, 8, branch)
            r8_d = _get_s_masks(cond_entry, 8, "000")
            gains_h8 = sum(1 for x, y in zip(h8_d["double"], r8_d["double"])
                           if x and not y)
            losses_h8 = sum(1 for x, y in zip(h8_d["double"], r8_d["double"])
                            if y and not x)
            sample_swap = bool(gains_h8 > 0 and losses_h8 > 0)
            net_gain_smaller = bool(h8_cmp["raw_difference"]
                                    < h6_cmp["raw_difference"])
            keep = bool(h8_cmp["passed"] and h8_readout_ok)
            if keep:
                sustain_seeds.append(seed)
            details.append(dict(
                seed=seed, h6_comparison=h6_cmp, h8_comparison=h8_cmp,
                h8_readout_ok=h8_readout_ok, sustained=keep,
                coverage_sensitive=bool(h8_cmp["coverage_sensitive"]),
                net_gain_smaller=net_gain_smaller,
                sample_swap=sample_swap,
                h8_gained=gains_h8, h8_lost=losses_h8,
                h6_headroom=PAIRS - int(sum(r6_d["double"])),
                h8_headroom=PAIRS - int(sum(r8_d["double"])),
            ))
        is_sustained = bool(len(sustain_seeds) >= RULES["min_seeds"])
        sustained[label] = dict(
            branch=branch, supporting_seeds=supporting,
            sustain_seeds=sustain_seeds, sustained=is_sustained,
            status="sustained_to_h8" if is_sustained else "not_confirmed",
            details=details,
            coverage_sensitive_seeds=[d["seed"] for d in details if d["coverage_sensitive"]],
            net_gain_smaller_seeds=[d["seed"] for d in details if d["net_gain_smaller"]],
            sample_swap_seeds=[d["seed"] for d in details if d["sample_swap"]],
            h6_headroom_min=min((d["h6_headroom"] for d in details), default=None),
            h8_headroom_min=min((d["h8_headroom"] for d in details), default=None),
        )
    return dict(
        arm=arm, condition=cond,
        per_seed=reports, support=support,
        single_supported=single_supported,
        joint_supported=joint_supported,
        supported_labels=single_supported + joint_supported,
        route=route,
        route_guidance=ROUTE_GUIDANCE[route],
        sustained_to_h8=sustained,
        training_permission=False,
        v731_requires_separate_design=True,
    )


def decide(per_seed):
    require(set(per_seed) == {str(s) for s in SEEDS}, "seed inventory")
    independent = {}
    for arm in ARMS:
        for cond in CONDITIONS:
            independent[f"{arm}/{cond}"] = _aggregate_arm_condition(
                per_seed, arm, cond)
    primary = independent["A/clear"]
    return dict(
        version=VERSION, rules=RULES,
        primary="A/clear",
        primary_route=primary["route"],
        primary_supported_labels=primary["supported_labels"],
        primary_sustained_to_h8={
            label: block["sustained"]
            for label, block in primary["sustained_to_h8"].items()
        },
        primary_result=primary,
        independent=independent,
        training_permission=False,
        v731_requires_separate_design=True,
        truth_intervention_not_deployable=True,
    )


def _old_endpoints(model, z5, m4, y5, mt4):
    out = {}
    h5 = model._update(z5, m4, None)
    out["PP"] = z5 + model.predict_delta(h5)
    h5 = model._update(y5, m4, None)
    out["TP"] = y5 + model.predict_delta(h5)
    h5 = model._update(z5, mt4, None)
    out["PT"] = z5 + model.predict_delta(h5)
    h5 = model._update(y5, mt4, None)
    out["TT"] = y5 + model.predict_delta(h5)
    return out


@torch.inference_mode()
def old_domain_rollout(model, probe, base_case, observed, true_enc,
                       pairs_s, pairs_o, device, batch_size=OLD_BATCH):
    require(observed.shape[0] == base_case["n"] == OLD_WINDOWS,
            "old domain inventory")
    energy = v724.readout.template_energy(probe)
    branch_xy = {b: [] for b in OLD_BRANCHES}
    branch_rej = {b: {k: [] for k in s723.REJECT_KEYS} for b in OLD_BRANCHES}
    target6 = base_case["targets"][5].double()
    for start in range(0, base_case["n"], batch_size):
        end = min(start + batch_size, base_case["n"])
        x = observed[start:end].to(device)
        require(bool(torch.isfinite(x).all()), "nonfinite old input")
        z, h = v721.rollout(model, x, "A")
        require(bool(torch.isfinite(z).all()) and bool(torch.isfinite(h).all()),
                "nonfinite old rollout")
        z5, m4, m0 = z[:, 4], h[:, 4], h[:, 0]
        true_b = true_enc[start:end].to(device)
        y5 = true_b[:, 4]
        mt4 = m0
        for j in range(4):
            mt4 = model._update(true_b[:, j], mt4, None)
        eps = _old_endpoints(model, z5, m4, y5, mt4)
        for branch in OLD_BRANCHES:
            require(bool(torch.isfinite(eps[branch]).all()), "nonfinite old endpoint")
            xy, fl = _decode_z(eps[branch], probe, energy)
            branch_xy[branch].append(xy)
            for k in s723.REJECT_KEYS:
                branch_rej[branch][k].append(fl[k])
    out = {}
    slow = base_case["slow"]
    for branch in OLD_BRANCHES:
        xy = torch.cat(branch_xy[branch], 0)
        rej = {k: torch.cat(branch_rej[branch][k], 0) for k in s723.REJECT_KEYS}
        valid = xy.isfinite().all(-1)
        require(torch.equal(valid, ~torch.stack(
            [rej[k] for k in s723.REJECT_KEYS], -1).any(-1)),
            "old rejection mismatch")
        hits = valid & ((xy - target6).norm(dim=-1) <= RADIUS_M)
        S, ms = _pair_counts(base_case, xy, valid, hits, pairs_s, 6)
        O, mo = _pair_counts(base_case, xy, valid, hits, pairs_o, 6)
        summary = dict(
            valid=int(valid.sum()), hits=int(hits.sum()),
            valid_slow=int(valid[slow].sum()), valid_fast=int(valid[~slow].sum()),
            hits_slow=int(hits[slow].sum()), hits_fast=int(hits[~slow].sum()),
            rejections={k: int(rej[k].sum()) for k in s723.REJECT_KEYS},
            S=S, O=O,
        )
        masks = {
            "S_valid": ms["valid"], "S_double": ms["double"], "S_sep": ms["sep"],
            "O_valid": mo["valid"], "O_double": mo["double"], "O_sep": mo["sep"],
        }
        out[branch] = dict(summary=summary, masks=masks)
    return out


def compare_old_domain_block(computed, expected_summary, expected_masks):
    """Exact block comparison; any mask or count exchange fails."""
    if computed["summary"] != expected_summary:
        return False, "summary"
    if computed["masks"] != expected_masks:
        return False, "masks"
    return True, None


def _compare_mask_lists(x, y, k):
    require(len(x["double"]) == len(x["valid"]) == len(y["double"])
            == len(y["valid"]) == PAIRS, "mask denominator mismatch")
    return compare_masks(x, y, k)


def synthetic_checks():
    """Public logical boundary checks for self-test/preflight (no archive)."""
    require(len(fixture_paths()) == WINDOWS, "fixture count")
    # R/U/M threshold boundary: exact 13/7 passes, 12/6 fails.
    good100 = [True] * 13 + [False] * (PAIRS - 13)
    good010 = [True] * 6 + [False] * (PAIRS - 6)
    good001 = [True] * 0 + [False] * PAIRS
    base = {"double": [False] * PAIRS, "valid": [True] * PAIRS}
    c100 = {"double": good100, "valid": [True] * PAIRS}
    c010 = {"double": good010, "valid": [True] * PAIRS}
    c001 = {"double": good001, "valid": [True] * PAIRS}
    require(compare_masks(c100, base, 13)["passed"], "13 boundary")
    require(not compare_masks(c100, base, 14)["passed"], "13 exact boundary")
    require(compare_masks(c100, c010, 7)["passed"], "7 boundary")
    require(not compare_masks(c100, c010, 8)["passed"], "7 exact boundary")
    # Missing pairs lower bound: one reference miss can invalidate raw pass.
    ref_missing = {"double": [False] * PAIRS,
                   "valid": [True] * (PAIRS - 1) + [False]}
    cand = {"double": [True] * 13 + [False] * (PAIRS - 13),
            "valid": [True] * PAIRS}
    cmp = compare_masks(cand, ref_missing, 13)
    require(cmp["raw_pass"] and not cmp["lower_pass"]
            and cmp["coverage_sensitive"], "missing lower bound")
    require(cmp["range_lower"] == 12 and cmp["range_upper"] == 13,
            "range direction")
    require(c100 != c010, "distinct masks")
    return dict(fixture_paths=WINDOWS, pairs=PAIRS,
                threshold_13_7=True, missing_bounds=True)
