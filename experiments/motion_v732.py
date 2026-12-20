# SPDX-FileCopyrightText: 2026 ljm-233
# SPDX-License-Identifier: AGPL-3.0-only
"""V7.3.2 frozen diagnostic: one-shot prediction replay at fixed H6.

Only public synthetic fixtures are used here.  Locked archive access lives
in motion_v732_run.py behind the staged one-time locks.
"""
from functools import lru_cache
from hashlib import sha256
import json

import torch

from experiments import motion_v723_score as s723
from experiments import motion_v721 as v721
from experiments import motion_v724 as v724
from experiments import motion_v730 as v730
from experiments import motion_v731 as v731
from experiments import two_frame_motion as v1
from experiments.motion_v2_data import frame_hash, ordered_hash, require

VERSION = "genesis-motion-v7.3.2"
BASE = "af34d6e495713f53190cb5842cbfcd9a15929d4f"
TARGET_BRANCH = "experiment/motion-v7-3-1"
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
OLD_V723_VERSION = v731.OLD_V723_VERSION

SEEDS = (1, 2, 3, 4, 5)
ARMS = ("KEEP", "REPLAY", "HALF", "RESTORE", "DROP")
VOTING_ARMS = ("KEEP", "REPLAY")
INTERVENTIONS = ("REPLAY", "HALF", "RESTORE", "DROP")
HISTORY = 6
HORIZON = 8
H6_INDEX = 5  # zero-based target index: H6
ROWS = 256
PAIRS = 128
BATCH = 24
TAIL_BATCH = 16
RADIUS_M = .25
HALF_M = 2
LATENT = 16
HIDDEN = 16
FEATURE_SIDE = 32
DECODE_TOL = 1e-6

EXPECTED_FIXTURE_HASH = v730.EXPECTED_FULL_HASH
EXPECTED_HISTORY_HASH = v730.EXPECTED_HISTORY_HASH
EXPECTED_UNIQUE_FRAMES = v730.EXPECTED_UNIQUE_FRAMES

BUFFER_META = dict(
    length=6,
    order=["y0", "z1", "z2", "z3", "z4", "z5"],
    times=[0, 1, 2, 3, 4, 5],
    real_entries=[0],
    predicted_entries=[1, 2, 3, 4, 5],
    persisted_to_real_observation_store=False,
)

RULES = dict(
    radius_m=RADIUS_M,
    history=HISTORY,
    horizon=HORIZON,
    rows=ROWS,
    pairs=PAIRS,
    batch=BATCH,
    tail_batch=TAIL_BATCH,
    seeds=list(SEEDS),
    arms=list(ARMS),
    voting_arms=list(VOTING_ARMS),
    interventions=list(INTERVENTIONS),
    min_valid=122,
    main_gain=13,
    protect_floor=-6,
    protect_pair_gain=7,
    drop_gain=7,
    min_seeds=4,
    half_scale=.5,
    h6_index=H6_INDEX,
    old_v731_summary_sha256=OLD_V731_SUMMARY_SHA256,
    v730_decision=OLD_V730_DECISION,
    v730_ru_support=4,
    v730_h8_sustained_seeds=2,
)

REVISION_R1 = "r1"
REVISION_R2 = "r2"
REVISION = REVISION_R2

# Public Astra review r2 blocking table for V7.3.0 clear A branch 000.
# Units: valid/hits for singles, pair_valid/double_count for S pairs.
R2_KEEP_000_TABLE = {
    "1": dict(H8_slow_valid=116, H8_slow_hits=38,
              H8_fast_valid=120, H8_fast_hits=27,
              H6_S_valid=128, H6_S_hits=66,
              H7_S_valid=124, H7_S_hits=16,
              H8_S_valid=114, H8_S_hits=8),
    "2": dict(H8_slow_valid=111, H8_slow_hits=58,
              H8_fast_valid=128, H8_fast_hits=53,
              H6_S_valid=128, H6_S_hits=83,
              H7_S_valid=124, H7_S_hits=62,
              H8_S_valid=111, H8_S_hits=32),
    "3": dict(H8_slow_valid=58, H8_slow_hits=8,
              H8_fast_valid=120, H8_fast_hits=69,
              H6_S_valid=128, H6_S_hits=55,
              H7_S_valid=109, H7_S_hits=30,
              H8_S_valid=58, H8_S_hits=8),
    "4": dict(H8_slow_valid=128, H8_slow_hits=104,
              H8_fast_valid=128, H8_fast_hits=81,
              H6_S_valid=128, H6_S_hits=114,
              H7_S_valid=128, H7_S_hits=85,
              H8_S_valid=128, H8_S_hits=59),
    "5": dict(H8_slow_valid=108, H8_slow_hits=16,
              H8_fast_valid=116, H8_fast_hits=51,
              H6_S_valid=128, H6_S_hits=65,
              H7_S_valid=120, H7_S_hits=40,
              H8_S_valid=102, H8_S_hits=10),
}
R2_KEEP_000_TABLE_SHA256 = sha256(json.dumps(
    R2_KEEP_000_TABLE, sort_keys=True, separators=(",", ":")).encode()).hexdigest()

R2_RULES = dict(
    RULES,
    revision=REVISION_R2,
    r1_preserved=True,
    r2_coverage="per_layer_REPLAY_valid>=122_and_REPLAY_valid>=KEEP_valid",
    keep_absolute_floor=None,
    r2_reverse_harm=("transposed_table_d_rev>=13_and_c_rev>=13_and_"
                     "lower_rev>=13_no_coverage_4_of_5"),
    r2_net_hit_change="H8_slow_all_denominator_d_no_coverage_gate_net_only",
    drop_rule="original_r1_unchanged",
)


def _require(ok, message):
    require(bool(ok), message)


def _summary_stats(values):
    return v724._summary_stats(values)


def _decode_z(z, probe, energy):
    return v731._decode_z(z, probe, energy)


@lru_cache(maxsize=1)
def fixture_sequences():
    seq = v730.fixture_sequences()
    _require(len(seq) == ROWS and all(len(s) == 14 for s in seq),
             "V7.3.0 fixture sequence inventory")
    _require(ordered_hash(seq) == EXPECTED_FIXTURE_HASH,
             "V7.3.0 fixture sequence hash changed")
    return seq


@lru_cache(maxsize=1)
def fixture_images():
    seq = fixture_sequences()
    images = v1.images([q for s in seq for q in s]).reshape(
        ROWS, 14, 1, 64, 64)
    _require(bool(torch.isfinite(images).all())
             and float(images.min()) >= 0 and float(images.max()) <= 1,
             "fixture render range")
    return images


def fixture_audit():
    seq = fixture_sequences()
    hist_hash = ordered_hash(s[:HISTORY] for s in seq)
    full_hash = ordered_hash(seq)
    _require(hist_hash == EXPECTED_HISTORY_HASH, "history hash changed")
    frames = {frame_hash(q) for s in seq for q in s}
    _require(len(frames) == EXPECTED_UNIQUE_FRAMES, "unique frame count")
    pair_s, pair_o = v730.pairings()
    _require(len(pair_s) == len(pair_o) == PAIRS, "pair inventory")
    return dict(
        rows=ROWS, pairs=PAIRS, unique_frames=len(frames),
        history_sha256=hist_hash, full_sha256=full_hash,
        pair_S_sha256=sha256(json.dumps(pair_s).encode()).hexdigest(),
        pair_O_sha256=sha256(json.dumps(pair_o).encode()).hexdigest(),
        same_domain_as="V7.3.0",
    )


def make_base():
    seq = fixture_sequences()
    center = torch.tensor([s[5] for s in seq], dtype=torch.double) / HALF_M
    prev = torch.tensor([s[4] for s in seq], dtype=torch.double) / HALF_M
    velocity = center - prev
    speed = velocity.norm(dim=1)
    _require(bool(((speed == .5) | (speed == 1.)).all()), "unexpected speed")
    targets = [
        torch.tensor([s[5 + h] for s in seq], dtype=torch.double) / HALF_M
        for h in range(1, HORIZON + 1)
    ]
    for h in range(HORIZON):
        _require(torch.equal(targets[h], center + (h + 1) * velocity),
                 "analytic target mismatch")
    pair_s, pair_o = v730.pairings()
    _require(len(pair_s) == len(pair_o) == PAIRS, "pair count")
    return dict(paths=seq, n=ROWS, center=center, velocity=velocity,
                speed=speed, slow=speed == .5, targets=targets,
                pairs_S=pair_s, pairs_O=pair_o)


def slice_base(base, indices):
    """Small row subset with pair indices remapped; for public smoke tests."""
    idx = torch.tensor(list(indices), dtype=torch.long)
    pos = {int(old): new for new, old in enumerate(indices)}
    def remap(pairs):
        return [(pos[int(l)], pos[int(r)]) for l, r in pairs
                if int(l) in pos and int(r) in pos]
    return dict(
        paths=[base["paths"][int(i)] for i in indices],
        n=len(indices), center=base["center"][idx],
        velocity=base["velocity"][idx], speed=base["speed"][idx],
        slow=base["slow"][idx],
        targets=[t[idx] for t in base["targets"]],
        pairs_S=remap(base["pairs_S"]), pairs_O=remap(base["pairs_O"]),
    )


@torch.inference_mode()
def encode_frames(model, frames, device, batch_size=BATCH):
    frames = frames.detach().cpu()
    _require(frames.ndim == 5 and frames.shape[1:] == (14, 1, 64, 64),
             "frame tensor shape")
    n = frames.shape[0]
    chunks = []
    for start in range(0, n, batch_size):
        end = min(start + batch_size, n)
        batch_out = []
        for t in range(14):
            x = frames[start:end, t].to(device)
            _require(bool(torch.isfinite(x).all()) and float(x.min()) >= 0
                     and float(x.max()) <= 1, "bad frame input")
            z = model.encode_frame(x)
            _require(z.shape[1:] == (LATENT, FEATURE_SIDE, FEATURE_SIDE)
                     and bool(torch.isfinite(z).all()), "bad frame encoding")
            batch_out.append(z.detach().cpu())
        chunks.append(torch.stack(batch_out, 1))
    out = torch.cat(chunks, 0)
    _require(out.shape[:2] == (n, 14), "encoded shape")
    return out


@torch.inference_mode()
def prefix_rollout(model, y_hist):
    """Consume y[-5]..y[0], return m[-1], m0..m4 and z1..z5."""
    _require(y_hist.ndim == 5
             and y_hist.shape[1:] == (HISTORY, LATENT, FEATURE_SIDE, FEATURE_SIDE),
             "history encoding shape")
    _require(bool(torch.isfinite(y_hist).all()), "nonfinite history encoding")
    _require(model.hidden_channels == HIDDEN, "hidden channels")
    batch = y_hist.shape[0]
    memory = y_hist.new_zeros((batch, HIDDEN, FEATURE_SIDE, FEATURE_SIDE))
    m_minus1 = None
    for j in range(HISTORY):
        memory = model._update(y_hist[:, j], memory, None)
        _require(bool(torch.isfinite(memory).all()), "nonfinite memory")
        if j == 4:
            m_minus1 = memory.clone()
    m = memory
    z = y_hist[:, 5]
    preds, deltas, states = [], [], [m.clone()]  # states: m0
    for h in range(5):
        delta = model.predict_delta(m)
        _require(bool(torch.isfinite(delta).all()), "nonfinite prefix delta")
        z = z + delta
        _require(bool(torch.isfinite(z).all()), "nonfinite prefix prediction")
        preds.append(z)
        deltas.append(delta)
        if h < 4:
            m = model._update(z, m, None)
            _require(bool(torch.isfinite(m).all()), "nonfinite prefix memory")
            states.append(m.clone())
    return dict(
        preds=torch.stack(preds, 1),
        deltas=torch.stack(deltas, 1),
        states=torch.stack(states, 1),  # m0..m4
        m_minus1=m_minus1,
    )


@torch.inference_mode()
def consume_buffer(model, start, buffer, extra_z5=False):
    """Consume W=[y0,z1..z5] from start state; optional double z5 negative."""
    memory = start
    for j in range(buffer.shape[1]):
        memory = model._update(buffer[:, j], memory, None)
        _require(bool(torch.isfinite(memory).all()), "nonfinite replay memory")
    if extra_z5:
        memory = model._update(buffer[:, -1], memory, None)
        _require(bool(torch.isfinite(memory).all()), "nonfinite replay memory")
    return memory


@torch.inference_mode()
def arm_m5(model, arm, prefix, buffer):
    batch = buffer.shape[0]
    zero = buffer.new_zeros((batch, HIDDEN, FEATURE_SIDE, FEATURE_SIDE))
    z5 = buffer[:, -1]
    if arm == "KEEP":
        m5 = model._update(z5, prefix["states"][:, 4], None)
    elif arm == "REPLAY":
        m5 = consume_buffer(model, zero, buffer)
    elif arm == "HALF":
        m5 = consume_buffer(model, RULES["half_scale"] * prefix["m_minus1"], buffer)
    elif arm == "RESTORE":
        m5 = consume_buffer(model, prefix["m_minus1"], buffer)
    elif arm == "DROP":
        m5 = model._update(z5, zero, None)
    else:
        raise ValueError("unknown arm")
    _require(bool(torch.isfinite(m5).all()), "nonfinite arm memory")
    return m5


@torch.inference_mode()
def arm_suffix(model, z5, m5):
    z = z5
    m = m5
    preds, deltas, states = [], [], []
    for h in range(3):
        states.append(m.clone())
        delta = model.predict_delta(m)
        _require(bool(torch.isfinite(delta).all()), "nonfinite arm delta")
        z = z + delta
        _require(bool(torch.isfinite(z).all()), "nonfinite arm prediction")
        preds.append(z)
        deltas.append(delta)
        if h < 2:
            m = model._update(z, m, None)
            _require(bool(torch.isfinite(m).all()), "nonfinite arm memory")
    return dict(
        preds=torch.stack(preds, 1),
        deltas=torch.stack(deltas, 1),
        states=torch.stack(states, 1),  # m5, m6, m7
    )


# ---------------------------------------------------------------------------
# Metrics


def _single_metrics(base, arrays, step_idx, target_idx, mask,
                    prev_xy=None, prev_valid=None):
    xy_all = arrays["xy"][:, step_idx]
    valid_all = arrays["valid"][:, step_idx]
    xy = xy_all[mask]
    valid = valid_all[mask]
    hits = arrays["hits"][mask, step_idx]
    group_n = int(mask.sum())
    if group_n == 0:
        return dict(n=0, valid=0, missing=0, coverage=None, hits=0,
                    hit_rate=None, mae_m=None, p95_m=None, direction=None,
                    direction_denominator=0, stride=None, stride_denominator=0,
                    endpoint_valid=0, both_endpoints_valid=0,
                    rejections={k: 0 for k in s723.REJECT_KEYS})
    target = base["targets"][target_idx][mask]
    center = base["center"][mask]
    velocity = base["velocity"][mask]
    speed = base["speed"][mask]
    unit = velocity / speed[:, None]
    normal = torch.stack((-unit[:, 1], unit[:, 0]), 1)
    if prev_xy is not None:
        prev = prev_xy[mask]
        prev_valid = prev_valid[mask]
    elif step_idx == 0:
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
        n=group_n, valid=int(valid.sum()),
        missing=int(group_n - int(valid.sum())),
        coverage=float(valid.double().mean()),
        hits=int(hits.sum()), hit_rate=float(hits.double().mean()),
        mae_m=float(err.mean()) if full else None,
        p95_m=float(torch.quantile(err, .95)) if full else None,
        direction=(direction_hits / linked_n) if linked_n else None,
        direction_denominator=linked_n,
        stride=(float(stride_vals.mean()) if len(stride_vals) else None),
        stride_denominator=int(len(stride_vals)),
        endpoint_valid=int(valid.sum()),
        both_endpoints_valid=linked_n,
        rejections={k: int(arrays["reject"][k][mask, step_idx].sum())
                    for k in s723.REJECT_KEYS},
    )


def verify_baselines(base, images):
    _require(images.shape[0] == base["n"]
             and images.shape[1:] == (14, 1, 64, 64), "baseline image shape")
    targets = torch.stack(base["targets"], 1)
    n = base["n"]
    center = base["center"]
    velocity = base["velocity"]
    analytic = torch.stack([center + h * velocity
                            for h in range(1, HORIZON + 1)], 1)
    _require(torch.equal(analytic, targets), "analytic baseline changed")
    prev = v1.pixel_position((images[:, 4] > .5).float()).double()
    cur = v1.pixel_position((images[:, 5] > .5).float()).double()
    delta = cur - prev
    pixel = torch.stack([cur + h * delta
                         for h in range(1, HORIZON + 1)], 1)
    static = center[:, None, :].expand(-1, HORIZON, -1)
    def hits(xy):
        valid = torch.isfinite(xy).all(-1)
        return int(valid.sum()), int((valid & (
            (xy - targets).norm(dim=-1) <= RADIUS_M)).sum())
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
        pixel_analytic_target_max_abs=analytic_target_max,
    )


def _pair_metrics(arrays, step_idx, pairs):
    if not pairs:
        return dict(n_pairs=0, pair_valid=0, pair_coverage=None,
                    double_count=0, double_rate=None, missing_pair_valid=0)
    left = torch.tensor([p[0] for p in pairs], dtype=torch.long)
    right = torch.tensor([p[1] for p in pairs], dtype=torch.long)
    valid = arrays["valid"][:, step_idx]
    hits = arrays["hits"][:, step_idx]
    answered = valid[left] & valid[right]
    double = answered & hits[left] & hits[right]
    return dict(
        n_pairs=len(pairs),
        pair_valid=int(answered.sum()),
        pair_coverage=float(answered.double().mean()),
        double_count=int(double.sum()),
        double_rate=float(double.double().mean()),
        missing_pair_valid=int(len(pairs) - int(answered.sum())),
    )


def summarize_prefix(base, arrays, pairs_s, pairs_o):
    steps = {}
    for step_idx in range(5):
        block = {"single": {}, "S": _pair_metrics(arrays, step_idx, pairs_s),
                 "O": _pair_metrics(arrays, step_idx, pairs_o)}
        for name, mask in (("overall", torch.ones(base["n"], dtype=torch.bool)),
                           ("slow", base["slow"]), ("fast", ~base["slow"])):
            block["single"][name] = _single_metrics(
                base, arrays, step_idx, step_idx, mask)
        steps[str(step_idx + 1)] = block
    continuous = dict(pair_S=dict(double_count=_pair_double_all(
        arrays, pairs_s, range(5))))
    return dict(steps=steps, continuous=continuous)


def summarize_arm(base, arrays, pairs_s, pairs_o, z5_xy, z5_valid):
    steps = {}
    for local_idx in range(3):
        step = str(local_idx + 6)
        block = {"single": {}, "S": _pair_metrics(arrays, local_idx, pairs_s),
                 "O": _pair_metrics(arrays, local_idx, pairs_o)}
        for name, mask in (("overall", torch.ones(base["n"], dtype=torch.bool)),
                           ("slow", base["slow"]), ("fast", ~base["slow"])):
            block["single"][name] = _single_metrics(
                base, arrays, local_idx, H6_INDEX + local_idx, mask,
                prev_xy=z5_xy if local_idx == 0 else None,
                prev_valid=z5_valid if local_idx == 0 else None)
        steps[step] = block
    continuous = dict(
        pair_S=dict(double_count=_pair_double_all(
            arrays, pairs_s, range(3))),
        pair_O=dict(double_count=_pair_double_all(
            arrays, pairs_o, range(3))),
        single=dict(
            overall=int((arrays["hits"][:, 0] & arrays["hits"][:, 1]
                         & arrays["hits"][:, 2]).sum()),
            slow=int((arrays["hits"][base["slow"], 0]
                      & arrays["hits"][base["slow"], 1]
                      & arrays["hits"][base["slow"], 2]).sum()),
            fast=int((arrays["hits"][~base["slow"], 0]
                      & arrays["hits"][~base["slow"], 1]
                      & arrays["hits"][~base["slow"], 2]).sum()),
        ),
    )
    return dict(steps=steps, continuous=continuous)


def _pair_double_all(arrays, pairs, steps):
    count = 0
    for l, r in pairs:
        ok = True
        for step_idx in steps:
            ok = ok and bool(arrays["valid"][l, step_idx]
                             and arrays["valid"][r, step_idx]
                             and arrays["hits"][l, step_idx]
                             and arrays["hits"][r, step_idx])
        count += int(ok)
    return count


def pair_masks_new(arrays, step_idx, pairs):
    left = torch.tensor([p[0] for p in pairs], dtype=torch.long)
    right = torch.tensor([p[1] for p in pairs], dtype=torch.long)
    valid = arrays["valid"][:, step_idx]
    hits = arrays["hits"][:, step_idx]
    return dict(valid=(valid[left] & valid[right]).tolist(),
                double=(hits[left] & hits[right]).tolist())


# ---------------------------------------------------------------------------
# Three-state comparisons


def _single_codes(arrays, step_idx, mask):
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


def _comparison_block(cand_codes, ref_codes):
    table = v731.cross_table(cand_codes, ref_codes)
    block = v731.compare_cross(table)
    block["cross_table"] = table
    block["reverse_cross_table"] = v731.transpose_table(table)
    block["reverse"] = v731.compare_cross(block["reverse_cross_table"])
    return block


def compare_arms(base, arms_arrays):
    out = {}
    pairs = base["pairs_S"]
    comps = (("REPLAY", "KEEP"), ("HALF", "KEEP"),
             ("RESTORE", "KEEP"), ("DROP", "KEEP"),
             ("REPLAY", "DROP"))
    for cand, ref in comps:
        name = f"{cand}_vs_{ref}"
        out[name] = {}
        ca, ra = arms_arrays[cand], arms_arrays[ref]
        for local_idx in range(3):
            step = str(local_idx + 6)
            block = {}
            for sp, mask in (("slow", base["slow"]),
                             ("fast", ~base["slow"])):
                block[sp] = _comparison_block(
                    _single_codes(ca, local_idx, mask),
                    _single_codes(ra, local_idx, mask))
            block["pair_S"] = _comparison_block(
                _pair_codes(ca, local_idx, pairs),
                _pair_codes(ra, local_idx, pairs))
            out[name][step] = block
    return out


# ---------------------------------------------------------------------------
# Evaluation


def _empty_acc():
    return dict(xy=[], valid=[], hits=[],
                reject={k: [] for k in s723.REJECT_KEYS})


def _append_decoded(acc, arrays):
    acc["xy"].append(arrays["xy"])
    acc["valid"].append(arrays["valid"])
    acc["hits"].append(arrays["hits"])
    for k in s723.REJECT_KEYS:
        acc["reject"][k].append(arrays["reject"][k])


def _concat_acc(acc):
    return dict(
        xy=torch.cat(acc["xy"], 0),
        valid=torch.cat(acc["valid"], 0),
        hits=torch.cat(acc["hits"], 0),
        reject={k: torch.cat(acc["reject"][k], 0)
                for k in s723.REJECT_KEYS},
    )


def _decode_batch(base, start, end, probe, energy, preds, offset):
    parts = _empty_acc()
    for h in range(preds.shape[1]):
        xy, flags = _decode_z(preds[:, h], probe, energy)
        valid = torch.isfinite(xy).all(-1)
        _require(bool((valid | xy.isnan().all(-1)).all()),
                 "malformed rejection coordinates")
        target = base["targets"][offset + h][start:end].double()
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
        reject={k: torch.stack(parts["reject"][k], 1)
                for k in s723.REJECT_KEYS},
    )


def _append_stats(store, key, speed, values):
    store.setdefault(key, {}).setdefault(speed, []).append(values)


def _finalize_stats(store):
    out = {}
    for key, by_speed in store.items():
        out[key] = {}
        for speed, vals in by_speed.items():
            tensor = torch.cat(vals, 0) if vals else torch.empty(0, dtype=torch.double)
            out[key][speed] = _summary_stats(tensor)
    return out


def _array_equal(left, right):
    if not (torch.equal(left["valid"], right["valid"])
            and torch.equal(left["hits"], right["hits"])
            and all(torch.equal(left["reject"][k], right["reject"][k])
                    for k in s723.REJECT_KEYS)):
        return False
    both = left["valid"] & right["valid"]
    return not bool(both.any()) or torch.equal(left["xy"][both], right["xy"][both])


def summarize_single_only(base, arrays, steps):
    out_steps = {}
    for local_idx, global_step in enumerate(steps):
        block = {}
        for name, mask in (("overall", torch.ones(base["n"], dtype=torch.bool)),
                           ("slow", base["slow"]), ("fast", ~base["slow"])):
            block[name] = _single_metrics(
                base, arrays, local_idx, global_step - 1, mask)
        out_steps[str(global_step)] = dict(single=block)
    total = base["n"] * len(steps)
    valid = int(arrays["valid"].sum())
    hits = int(arrays["hits"].sum())
    return dict(steps=out_steps, total=total, valid=valid, hits=hits,
                all_valid=bool(arrays["valid"].all()),
                all_hit=bool(arrays["hits"].all()),
                ok=bool(arrays["valid"].all() and arrays["hits"].all()))


def evaluate_v732(model, probe, base, encoded, batch_size=BATCH):
    require(not model.training and not any(p.requires_grad for p in model.parameters()),
            "freeze model")
    require(all(torch.isfinite(p).all() for p in model.parameters()),
            "nonfinite model")
    require(all(torch.isfinite(t).all() for t in probe), "nonfinite probe")
    device = next(model.parameters()).device
    energy = v724.readout.template_energy(probe)
    prefix_acc = _empty_acc()
    arm_acc = {arm: _empty_acc() for arm in ARMS}
    readout_acc = _empty_acc()
    state_stats = {}
    delta_stats = {}
    pred_mse_stats = {}
    checks = dict(restore_equal_keep=True, restore_max_abs=0.0,
                  prefix_complete=False)
    n = base["n"]
    slow = base["slow"]
    for start in range(0, n, batch_size):
        end = min(start + batch_size, n)
        enc_cpu = encoded[start:end]
        enc = enc_cpu.to(device)
        y_hist = enc[:, :HISTORY]
        prefix = prefix_rollout(model, y_hist)
        require(prefix["preds"].shape[:2] == (end - start, 5)
                and prefix["states"].shape[1] == 5
                and prefix["m_minus1"] is not None, "prefix shape")
        buffer = torch.stack(
            [y_hist[:, 5]] + [prefix["preds"][:, i] for i in range(5)], 1)
        z5 = buffer[:, -1]  # final predicted latent z5, not y0 encoding
        require(buffer.shape[:2] == (end - start, 6), "buffer shape")
        pref_dec = _decode_batch(base, start, end, probe, energy,
                                 prefix["preds"], offset=0)
        _append_decoded(prefix_acc, pref_dec)
        arm_decoded = {}
        arm_results = {}
        for arm in ARMS:
            m5 = arm_m5(model, arm, prefix, buffer)
            suffix = arm_suffix(model, z5, m5)
            arm_results[arm] = suffix
            arm_decoded[arm] = _decode_batch(
                base, start, end, probe, energy, suffix["preds"], offset=H6_INDEX)
            _append_decoded(arm_acc[arm], arm_decoded[arm])
        keep = arm_results["KEEP"]
        restore = arm_results["RESTORE"]
        same = (torch.equal(keep["preds"], restore["preds"])
                and torch.equal(keep["deltas"], restore["deltas"])
                and torch.equal(keep["states"], restore["states"]))
        if same:
            max_abs = 0.0
        else:
            checks["restore_equal_keep"] = False
            max_abs = max(
                float((keep["preds"] - restore["preds"]).abs().max()),
                float((keep["deltas"] - restore["deltas"]).abs().max()),
            )
        checks["restore_max_abs"] = max(checks["restore_max_abs"], max_abs)
        # True future readout (H1..H8 encodings are never forward inputs).
        true_preds = torch.stack([enc[:, 6 + h] for h in range(HORIZON)], 1)
        readout = _decode_batch(base, start, end, probe, energy,
                                true_preds, offset=0)
        _append_decoded(readout_acc, readout)
        # State/delta differences vs KEEP, prediction MSE vs true encoding.
        for arm in INTERVENTIONS:
            for h in range(3):
                a_state = arm_results[arm]["states"][:, h].double().cpu()
                k_state = keep["states"][:, h].double().cpu()
                diff = a_state - k_state
                rms = diff.square().flatten(1).mean(1).sqrt()
                a_delta = arm_results[arm]["deltas"][:, h].double().cpu()
                k_delta = keep["deltas"][:, h].double().cpu()
                drms = (a_delta - k_delta).square().flatten(1).mean(1).sqrt()
                for sp, mask in (("slow", slow[start:end]),
                                 ("fast", ~slow[start:end])):
                    if bool(mask.any()):
                        _append_stats(state_stats,
                                      f"{arm}.m{5 + h}.state_diff_rms", sp, rms[mask])
                        _append_stats(delta_stats,
                                      f"{arm}.m{5 + h}.delta_diff_rms", sp, drms[mask])
        for arm in ARMS:
            for h in range(3):
                pred_cpu = arm_results[arm]["preds"][:, h].detach().double().cpu()
                true_cpu = enc_cpu[:, 11 + h].double()
                err = pred_cpu - true_cpu
                for sp, mask in (("slow", slow[start:end]),
                                 ("fast", ~slow[start:end])):
                    if bool(mask.any()):
                        for name, sl in (("raw4", slice(0, 4)),
                                         ("learned", slice(4, 16))):
                            mse = err[mask][:, sl].square().flatten(1).mean(1)
                            _append_stats(
                                pred_mse_stats,
                                f"{arm}.H{6 + h}.{name}.mse", sp, mse)
        # Decoded RESTORE/KEEP exact equality per batch.
        if not _array_equal(arm_decoded["KEEP"], arm_decoded["RESTORE"]):
            checks["restore_equal_keep"] = False
        _require(checks["restore_equal_keep"], "RESTORE does not equal KEEP")
    checks["prefix_complete"] = True
    prefix = _concat_acc(prefix_acc)
    arms = {arm: _concat_acc(arm_acc[arm]) for arm in ARMS}
    readout = _concat_acc(readout_acc)
    common_h5 = dict(
        xy=prefix["xy"][:, 4], valid=prefix["valid"][:, 4],
        hits=prefix["hits"][:, 4],
        reject={k: prefix["reject"][k][:, 4] for k in s723.REJECT_KEYS},
    )
    require(_array_equal(arms["KEEP"], arms["RESTORE"]),
            "RESTORE decoded mismatch")
    prefix_summary = summarize_prefix(
        base, prefix, base["pairs_S"], base["pairs_O"])
    arms_summary = {
        arm: summarize_arm(base, arms[arm], base["pairs_S"], base["pairs_O"],
                           common_h5["xy"], common_h5["valid"])
        for arm in ARMS
    }
    comparisons = compare_arms(base, arms)
    h5_to_h8 = {}
    h5_codes = torch.where(common_h5["hits"], 0,
                           torch.where(common_h5["valid"], 1, 2))
    for arm in ARMS:
        h8_codes = _single_codes(arms[arm], 2,
                                 torch.ones(base["n"], dtype=torch.bool))
        block = {}
        for sp, mask in (("overall", torch.ones(base["n"], dtype=torch.bool)),
                         ("slow", base["slow"]), ("fast", ~base["slow"])):
            block[sp] = v731.cross_table(h5_codes[mask], h8_codes[mask])
        h5_to_h8[arm] = block
    state_diagnostics = dict(
        states=_finalize_stats(state_stats),
        delta_diff=_finalize_stats(delta_stats),
        prediction_mse=_finalize_stats(pred_mse_stats),
    )
    real_readout = summarize_single_only(
        base, readout, list(range(1, HORIZON + 1)))
    return dict(
        prefix=prefix_summary, arms=arms_summary,
        comparisons=comparisons, h5_to_h8=h5_to_h8,
        state_diagnostics=state_diagnostics,
        checks=checks, real_readout=real_readout,
        arrays=dict(prefix=prefix, arms=arms, common_h5=common_h5,
                    readout=readout),
    )


# ---------------------------------------------------------------------------
# Decision


def _readout_counts_ok(entry):
    for step in map(str, range(1, HORIZON + 1)):
        block = entry["real_readout"]["steps"][step]["single"]["overall"]
        if block["n"] != ROWS or block["valid"] != ROWS or block["hits"] != ROWS:
            return False
    return True


def _cross(entry, comp, step, population):
    block = entry["comparisons"][comp][str(step)][population]
    table = block["cross_table"]
    res = v731.compare_cross(table)
    _require(res["total"] == PAIRS, "cross table denominator")
    return res


def _cross_reverse(entry, comp, step, population):
    block = entry["comparisons"][comp][str(step)][population]
    res = v731.compare_cross(v731.transpose_table(block["cross_table"]))
    _require(res["total"] == PAIRS, "reverse cross table denominator")
    return res


def _arm_valid(entry, arm, step, population):
    block = entry["arms"][arm]["steps"][str(step)]
    if population in ("slow", "fast"):
        return int(block["single"][population]["valid"])
    if population == "pair_S":
        return int(block["S"]["pair_valid"])
    raise ValueError("unknown population")


def _arm_continuous_double(entry, arm):
    return int(entry["arms"][arm]["continuous"]["pair_S"]["double_count"])


def decide(per_seed):
    require(set(per_seed) == {str(s) for s in SEEDS}, "seed inventory")
    main_seeds, reverse_seeds, followup_raw = [], [], []
    readout_ok_seeds, coverage_fail, direction_signs, amplitude = [], [], {}, []
    drop_comparable, drop_support = [], []
    details = {}
    for seed in SEEDS:
        entry = per_seed[str(seed)]
        readout_ok = _readout_counts_ok(entry)
        if readout_ok:
            readout_ok_seeds.append(seed)
        rv = _arm_valid(entry, "REPLAY", 8, "slow")
        kv = _arm_valid(entry, "KEEP", 8, "slow")
        cov_ok = rv >= RULES["min_valid"] and kv >= RULES["min_valid"]
        main = _cross(entry, "REPLAY_vs_KEEP", 8, "slow")
        rev = _cross_reverse(entry, "REPLAY_vs_KEEP", 8, "slow")
        pass_main = bool(cov_ok and main["d"] >= RULES["main_gain"]
                         and main["c"] >= RULES["main_gain"]
                         and main["lower"] >= RULES["main_gain"])
        pass_rev = bool(cov_ok and rev["d"] >= RULES["main_gain"]
                        and rev["c"] >= RULES["main_gain"]
                        and rev["lower"] >= RULES["main_gain"])
        if pass_main:
            main_seeds.append(seed)
        if pass_rev:
            reverse_seeds.append(seed)
        if not cov_ok:
            coverage_fail.append(seed)
        direction_signs[seed] = (1 if main["d"] > 0 else
                                 -1 if main["d"] < 0 else 0)
        shortfall = max(0, RULES["main_gain"]
                        - min(main["d"], main["c"], main["lower"]))
        if not pass_main and not pass_rev:
            amplitude.append(dict(seed=seed, shortfall_to_13=shortfall))
        # Protections.
        fast8 = _cross(entry, "REPLAY_vs_KEEP", 8, "fast")
        fast_ok = bool(
            _arm_valid(entry, "REPLAY", 8, "fast") >= RULES["min_valid"]
            and _arm_valid(entry, "KEEP", 8, "fast") >= RULES["min_valid"]
            and fast8["d"] >= RULES["protect_floor"]
            and fast8["c"] >= RULES["protect_floor"]
            and fast8["lower"] >= RULES["protect_floor"])
        pair_steps = {}
        pair_ok = True
        for step in (6, 7):
            s_cmp = _cross(entry, "REPLAY_vs_KEEP", step, "pair_S")
            ok_step = bool(
                _arm_valid(entry, "REPLAY", step, "pair_S") >= RULES["min_valid"]
                and _arm_valid(entry, "KEEP", step, "pair_S") >= RULES["min_valid"]
                and s_cmp["d"] >= RULES["protect_floor"]
                and s_cmp["c"] >= RULES["protect_floor"]
                and s_cmp["lower"] >= RULES["protect_floor"])
            pair_steps[str(step)] = ok_step
            pair_ok = pair_ok and ok_step
        s8 = _cross(entry, "REPLAY_vs_KEEP", 8, "pair_S")
        s8_ok = bool(
            _arm_valid(entry, "REPLAY", 8, "pair_S") >= RULES["min_valid"]
            and _arm_valid(entry, "KEEP", 8, "pair_S") >= RULES["min_valid"]
            and s8["d"] >= RULES["protect_pair_gain"]
            and s8["c"] >= RULES["protect_pair_gain"]
            and s8["lower"] >= RULES["protect_pair_gain"]
            and _arm_continuous_double(entry, "REPLAY")
            >= _arm_continuous_double(entry, "KEEP"))
        protection_ok = bool(fast_ok and pair_ok and s8_ok)
        follow_raw = bool(pass_main and protection_ok)
        if follow_raw:
            followup_raw.append(seed)
        # DROP comparison.
        dv = _arm_valid(entry, "DROP", 8, "slow")
        drop_cmp = _cross(entry, "REPLAY_vs_DROP", 8, "slow")
        comparable = bool(rv >= RULES["min_valid"] and dv >= RULES["min_valid"])
        drop_pass = bool(comparable and drop_cmp["d"] >= RULES["drop_gain"]
                         and drop_cmp["c"] >= RULES["drop_gain"]
                         and drop_cmp["lower"] >= RULES["drop_gain"])
        if comparable:
            drop_comparable.append(seed)
        if drop_pass:
            drop_support.append(seed)
        details[str(seed)] = dict(
            seed=seed, readout_ok=readout_ok, coverage_ok=cov_ok,
            valid_REPLAY_slow=rv, valid_KEEP_slow=kv,
            main=dict(d=main["d"], c=main["c"], lower=main["lower"],
                      upper=main["upper"],
                      missing_candidate=main["candidate_missing"],
                      missing_reference=main["reference_missing"]),
            reverse=dict(d=rev["d"], c=rev["c"], lower=rev["lower"],
                         upper=rev["upper"]),
            pass_main=pass_main, pass_reverse=pass_rev,
            protection=dict(fast8=fast_ok, pair_steps=pair_steps,
                            pair8=s8_ok, all=protection_ok),
            followup_raw=follow_raw,
            drop=dict(comparable=comparable, pass_drop=drop_pass,
                      valid_DROP_slow=dv,
                      d=drop_cmp["d"], c=drop_cmp["c"],
                      lower=drop_cmp["lower"], upper=drop_cmp["upper"]),
            shortfall_to_13=shortfall,
            upper_bound=main["upper"],
            continuous_double=dict(
                REPLAY=_arm_continuous_double(entry, "REPLAY"),
                KEEP=_arm_continuous_double(entry, "KEEP")),
        )
    main_supported = len(main_seeds) >= RULES["min_seeds"]
    reverse_supported = len(reverse_seeds) >= RULES["min_seeds"]
    readout_unresolved = len(readout_ok_seeds) != len(SEEDS)
    follow_up = bool(len(followup_raw) >= RULES["min_seeds"]
                     and not readout_unresolved)
    if len(drop_comparable) < RULES["min_seeds"]:
        drop_status = "not_comparable"
    elif len(drop_support) >= RULES["min_seeds"]:
        drop_status = "replay_better"
    else:
        drop_status = "not_supported"
    decision_label = "replay_supported" if main_supported else "unresolved"
    if readout_unresolved:
        next_step = "readout_unresolved"
    elif follow_up:
        next_step = "research_replay_reset_strategy_without_truth_feed"
    elif main_supported:
        next_step = "replay_supported_followup_not_confirmed"
    elif reverse_supported:
        next_step = "reverse_harm_supported"
    else:
        next_step = "inspect_coverage_direction_and_gap"
    return dict(
        version=VERSION, rules=RULES,
        main_hypothesis="H8_slow_REPLAY_gt_KEEP",
        decision_label=decision_label,
        replay_supported=bool(main_supported),
        reverse_supported=bool(reverse_supported),
        main_support_seeds=main_seeds,
        reverse_support_seeds=reverse_seeds,
        readout_ok_seeds=readout_ok_seeds,
        readout_unresolved=readout_unresolved,
        readout_unresolved_seeds=[s for s in SEEDS if s not in readout_ok_seeds],
        followup_seeds_raw=followup_raw,
        follow_up_reset=follow_up,
        drop_support_seeds=drop_support,
        drop_comparable_seeds=drop_comparable,
        drop_comparison_status=drop_status,
        per_seed=details,
        unresolved_reasons=dict(
            coverage_insufficient_seeds=coverage_fail,
            direction_signs={str(s): direction_signs[s] for s in SEEDS},
            direction_mixed=bool(1 in direction_signs.values()
                                 and -1 in direction_signs.values()),
            amplitude_below_threshold=amplitude,
            readout_unresolved_seeds=[s for s in SEEDS
                                      if s not in readout_ok_seeds],
        ),
        next_step=next_step,
        training_permission=False,
        fixed_time_only=True,
        no_independent_generalization_claim=True,
    )


def _r2_layer_pairs(seed):
    row = R2_KEEP_000_TABLE[str(seed)]
    return {
        "H8_slow": (row["H8_slow_valid"], row["H8_slow_hits"]),
        "H8_fast": (row["H8_fast_valid"], row["H8_fast_hits"]),
        "H6_S": (row["H6_S_valid"], row["H6_S_hits"]),
        "H7_S": (row["H7_S_valid"], row["H7_S_hits"]),
        "H8_S": (row["H8_S_valid"], row["H8_S_hits"]),
    }


def ideal_candidate_table(valid, hits):
    """All-answered all-correct ideal candidate table for review reachability."""
    _require(0 <= hits <= valid <= PAIRS, "ideal table counts")
    return [[hits, valid - hits, PAIRS - valid], [0, 0, 0], [0, 0, 0]]


def threshold_reachability():
    """Mathematical reachability on the public review table, not model scores."""
    rows = {}
    upper = []
    r1_main, r2_main, r1_full, r2_full = [], [], [], []
    thresholds = {"H8_slow": RULES["main_gain"],
                  "H8_fast": RULES["protect_floor"],
                  "H6_S": RULES["protect_floor"],
                  "H7_S": RULES["protect_floor"],
                  "H8_S": RULES["protect_pair_gain"]}
    for seed in SEEDS:
        layers = _r2_layer_pairs(seed)
        layer_info = {}
        for name, (valid, hits) in layers.items():
            rec = v731.compare_cross(ideal_candidate_table(valid, hits))
            _require(rec["total"] == PAIRS
                     and rec["candidate_valid"] == PAIRS
                     and rec["reference_valid"] == valid
                     and rec["candidate_hits"] == PAIRS
                     and rec["reference_hits"] == hits
                     and rec["d"] == PAIRS - hits
                     and rec["c"] == valid - hits
                     and rec["lower"] == valid - hits,
                     f"ideal table algebra {seed}.{name}")
            threshold = thresholds[name]
            passes = bool(rec["d"] >= threshold
                          and rec["c"] >= threshold
                          and rec["lower"] >= threshold)
            layer_info[name] = dict(
                keep_valid=valid, keep_hits=hits,
                d=rec["d"], c=rec["c"], lower=rec["lower"],
                threshold=threshold, passes_threshold=passes,
                r1_coverage_eligible=bool(PAIRS >= RULES["min_valid"]
                                          and valid >= RULES["min_valid"]),
                r2_coverage_eligible=bool(PAIRS >= RULES["min_valid"]
                                          and PAIRS >= valid),
            )
        upper.append(layer_info["H8_slow"]["c"])
        cont_ok = True  # ideal candidate continuous double = 128 >= KEEP
        def full_ok(revision):
            key = f"{revision}_coverage_eligible"
            main_ok = bool(layer_info["H8_slow"][key]
                           and layer_info["H8_slow"]["passes_threshold"])
            prot_ok = bool(
                all(layer_info[name][key] and layer_info[name]["passes_threshold"]
                    for name in ("H8_fast", "H6_S", "H7_S", "H8_S"))
                and cont_ok)
            return main_ok, prot_ok, bool(main_ok and prot_ok)
        r1_m, r1_p, r1_f = full_ok("r1")
        r2_m, r2_p, r2_f = full_ok("r2")
        if r1_m:
            r1_main.append(seed)
        if r2_m:
            r2_main.append(seed)
        if r1_f:
            r1_full.append(seed)
        if r2_f:
            r2_full.append(seed)
        rows[str(seed)] = dict(
            seed=seed, layers=layer_info,
            continuous_ideal_ok=cont_ok,
            r1_main=r1_m, r1_protection=r1_p, r1_full=r1_f,
            r2_main=r2_m, r2_protection=r2_p, r2_full=r2_f,
        )
    _require(upper == [78, 53, 50, 24, 92], "review slow upper limits changed")
    _require(r1_main == [4] and r1_full == [4],
             "r1 ideal reachability must be seed 4 only")
    _require(r2_main == list(SEEDS) and r2_full == list(SEEDS),
             "r2 ideal reachability must be all five seeds")
    return dict(
        revision="r1+r2",
        kind="mathematical_reachability_not_model_result",
        note=("ideal candidate answers all 128 and is correct everywhere; "
              "this is an arithmetic reachability check, not a model score"),
        slow_conservative_upper=upper,
        r2_review_table_sha256=R2_KEEP_000_TABLE_SHA256,
        r1=dict(eligible_seeds=r1_full, count=len(r1_full),
                main_seeds=r1_main, main_count=len(r1_main),
                full_seeds=r1_full, full_count=len(r1_full)),
        r2=dict(eligible_seeds=r2_full, count=len(r2_full),
                main_seeds=r2_main, main_count=len(r2_main),
                full_seeds=r2_full, full_count=len(r2_full)),
        per_seed=rows,
    )


def verify_v730_r2_table(summary):
    """Lock-time verification of the review blocking table in V7.3.0 summary."""
    _require(isinstance(summary, dict)
             and isinstance(summary.get("per_seed"), dict),
             "V7.3.0 summary per_seed missing")
    for seed in SEEDS:
        try:
            cond = summary["per_seed"][str(seed)]["arms"]["A"]["conditions"]["clear"]
            branch = cond["branch_metrics"]["000"]
            got = dict(
                H8_slow_valid=int(branch["8"]["single"]["slow"]["valid"]),
                H8_slow_hits=int(branch["8"]["single"]["slow"]["hits"]),
                H8_fast_valid=int(branch["8"]["single"]["fast"]["valid"]),
                H8_fast_hits=int(branch["8"]["single"]["fast"]["hits"]),
                H6_S_valid=int(branch["6"]["S"]["pair_valid"]),
                H6_S_hits=int(branch["6"]["S"]["double_count"]),
                H7_S_valid=int(branch["7"]["S"]["pair_valid"]),
                H7_S_hits=int(branch["7"]["S"]["double_count"]),
                H8_S_valid=int(branch["8"]["S"]["pair_valid"]),
                H8_S_hits=int(branch["8"]["S"]["double_count"]),
            )
        except (KeyError, TypeError, ValueError) as exc:
            raise ValueError(f"V7.3.0 000 table missing seed {seed}") from exc
        _require(got == R2_KEEP_000_TABLE[str(seed)],
                 f"V7.3.0 000 table mismatch seed {seed}")
    return True


def decide_r2(per_seed):
    """r2 exploratory coverage rule; r1 decide() is kept untouched."""
    require(set(per_seed) == {str(s) for s in SEEDS}, "seed inventory")
    main_seeds, followup_raw, readout_ok_seeds = [], [], []
    reverse_harm_seeds, net_d_le, net_d_ge = [], [], []
    drop_comparable, drop_support = [], []
    coverage_fail, layer_coverage_fail = [], {}
    direction_signs, amplitude = {}, []
    details = {}
    layer_specs = {
        "H8_slow": (8, "slow", RULES["main_gain"]),
        "H8_fast": (8, "fast", RULES["protect_floor"]),
        "H6_S": (6, "pair_S", RULES["protect_floor"]),
        "H7_S": (7, "pair_S", RULES["protect_floor"]),
        "H8_S": (8, "pair_S", RULES["protect_pair_gain"]),
    }
    for seed in SEEDS:
        entry = per_seed[str(seed)]
        readout_ok = _readout_counts_ok(entry)
        if readout_ok:
            readout_ok_seeds.append(seed)
        layers = {}
        for name, (step, pop, threshold) in layer_specs.items():
            rv = _arm_valid(entry, "REPLAY", step, pop)
            kv = _arm_valid(entry, "KEEP", step, pop)
            rec = _cross(entry, "REPLAY_vs_KEEP", step, pop)
            cov = bool(rv >= RULES["min_valid"] and rv >= kv)
            passes = bool(cov and rec["d"] >= threshold
                          and rec["c"] >= threshold
                          and rec["lower"] >= threshold)
            layers[name] = dict(
                threshold=threshold, valid_REPLAY=rv, valid_KEEP=kv,
                coverage_ok_r2=cov, candidate_ge_keep=rv >= kv,
                d=rec["d"], c=rec["c"], lower=rec["lower"],
                upper=rec["upper"], passes=passes)
            if not cov:
                layer_coverage_fail.setdefault(str(seed), []).append(name)
        pass_main = bool(layers["H8_slow"]["passes"])
        if pass_main:
            main_seeds.append(seed)
        elif not layers["H8_slow"]["coverage_ok_r2"]:
            coverage_fail.append(seed)
        main = layers["H8_slow"]
        direction_signs[seed] = (1 if main["d"] > 0 else
                                 -1 if main["d"] < 0 else 0)
        shortfall = max(0, RULES["main_gain"]
                        - min(main["d"], main["c"], main["lower"]))
        if not pass_main:
            amplitude.append(dict(seed=seed, shortfall_to_13=shortfall))
        continuous_replay = _arm_continuous_double(entry, "REPLAY")
        continuous_keep = _arm_continuous_double(entry, "KEEP")
        continuous_ok = continuous_replay >= continuous_keep
        protection_ok = bool(
            layers["H8_fast"]["passes"] and layers["H6_S"]["passes"]
            and layers["H7_S"]["passes"] and layers["H8_S"]["passes"]
            and continuous_ok)
        follow_raw = bool(pass_main and protection_ok)
        if follow_raw:
            followup_raw.append(seed)
        # Net hit change: all-denominator d, no coverage gate, net only.
        net_d = main["d"]
        if net_d <= -RULES["main_gain"]:
            net_d_le.append(seed)
        if net_d >= RULES["main_gain"]:
            net_d_ge.append(seed)
        # Reverse conservative harm: transposed table, no coverage filter.
        rev = _cross_reverse(entry, "REPLAY_vs_KEEP", 8, "slow")
        rev_pass = bool(rev["d"] >= RULES["main_gain"]
                        and rev["c"] >= RULES["main_gain"]
                        and rev["lower"] >= RULES["main_gain"])
        if rev_pass:
            reverse_harm_seeds.append(seed)
        # DROP original rule unchanged.
        rv_slow = layers["H8_slow"]["valid_REPLAY"]
        dv = _arm_valid(entry, "DROP", 8, "slow")
        drop_cmp = _cross(entry, "REPLAY_vs_DROP", 8, "slow")
        comparable = bool(rv_slow >= RULES["min_valid"]
                          and dv >= RULES["min_valid"])
        drop_pass = bool(comparable and drop_cmp["d"] >= RULES["drop_gain"]
                         and drop_cmp["c"] >= RULES["drop_gain"]
                         and drop_cmp["lower"] >= RULES["drop_gain"])
        if comparable:
            drop_comparable.append(seed)
        if drop_pass:
            drop_support.append(seed)
        details[str(seed)] = dict(
            seed=seed, readout_ok=readout_ok,
            valid_REPLAY_slow=rv_slow,
            valid_KEEP_slow=layers["H8_slow"]["valid_KEEP"],
            coverage_ok_r2=layers["H8_slow"]["coverage_ok_r2"],
            main=layers["H8_slow"],
            layers=layers,
            pass_main=pass_main,
            protection=dict(fast8=layers["H8_fast"]["passes"],
                            pair_steps={"6": layers["H6_S"]["passes"],
                                        "7": layers["H7_S"]["passes"]},
                            pair8=layers["H8_S"]["passes"],
                            continuous=dict(ok=continuous_ok,
                                            REPLAY=continuous_replay,
                                            KEEP=continuous_keep),
                            all=protection_ok),
            followup_raw=follow_raw,
            net_hit_change=dict(
                d=net_d, c=main["c"], lower=main["lower"],
                d_le_minus13=bool(net_d <= -RULES["main_gain"]),
                d_ge_13=bool(net_d >= RULES["main_gain"]),
                coverage_filtered=False),
            reverse_harm=dict(
                comparison_direction="KEEP_minus_REPLAY_transposed",
                d_rev=rev["d"], c_rev=rev["c"], lower_rev=rev["lower"],
                upper_rev=rev["upper"],
                coverage_filtered=False, passes=rev_pass),
            drop=dict(comparable=comparable, pass_drop=drop_pass,
                      valid_DROP_slow=dv,
                      d=drop_cmp["d"], c=drop_cmp["c"],
                      lower=drop_cmp["lower"], upper=drop_cmp["upper"],
                      rule="original_r1_unchanged"),
            shortfall_to_13=shortfall,
        )
    main_supported = len(main_seeds) >= RULES["min_seeds"]
    reverse_harm_supported = len(reverse_harm_seeds) >= RULES["min_seeds"]
    readout_unresolved = len(readout_ok_seeds) != len(SEEDS)
    follow_up = bool(len(followup_raw) >= RULES["min_seeds"]
                     and not readout_unresolved)
    if len(drop_comparable) < RULES["min_seeds"]:
        drop_status = "not_comparable"
    elif len(drop_support) >= RULES["min_seeds"]:
        drop_status = "replay_better"
    else:
        drop_status = "not_supported"
    decision_label = ("replay_supported_r2" if main_supported
                      else "unresolved_r2")
    if readout_unresolved:
        next_step = "readout_unresolved_r2"
    elif follow_up:
        next_step = "research_replay_reset_strategy_without_truth_feed_r2"
    elif main_supported:
        next_step = "replay_supported_r2_followup_not_confirmed"
    elif reverse_harm_supported:
        next_step = "reverse_harm_supported_r2"
    else:
        next_step = "inspect_coverage_direction_and_gap_r2"
    return dict(
        version=VERSION, revision=REVISION_R2, rules=R2_RULES,
        main_hypothesis="H8_slow_REPLAY_gt_KEEP_r2_coverage",
        coverage_rule=("per-layer REPLAY valid >=122 and REPLAY valid "
                       ">= KEEP valid; KEEP has no absolute floor"),
        decision_label=decision_label,
        replay_supported=bool(main_supported),
        reverse_harm_supported=bool(reverse_harm_supported),
        reverse_harm_direction="KEEP_minus_REPLAY_transposed",
        reverse_harm_threshold=dict(d_rev=RULES["main_gain"],
                                    c_rev=RULES["main_gain"],
                                    lower_rev=RULES["main_gain"],
                                    coverage_filtered=False,
                                    min_seeds=RULES["min_seeds"]),
        main_support_seeds=main_seeds,
        reverse_harm_seeds=reverse_harm_seeds,
        net_hit_change_h8_slow=dict(
            denominator="all_128_no_coverage_gate",
            coverage_filtered=False,
            note=("all-denominator net hit change only; not harm, "
                  "not causal, no coverage gate"),
            d_le_minus13_seeds=net_d_le,
            d_ge_13_seeds=net_d_ge,
            d_le_minus13_count=len(net_d_le),
            d_ge_13_count=len(net_d_ge)),
        readout_ok_seeds=readout_ok_seeds,
        readout_unresolved=readout_unresolved,
        readout_unresolved_seeds=[s for s in SEEDS if s not in readout_ok_seeds],
        followup_seeds_raw=followup_raw,
        follow_up_reset=follow_up,
        drop_support_seeds=drop_support,
        drop_comparable_seeds=drop_comparable,
        drop_comparison_status=drop_status,
        drop_rule="original_r1_unchanged",
        per_seed=details,
        unresolved_reasons=dict(
            coverage_insufficient_seeds=coverage_fail,
            layer_coverage_failures=layer_coverage_fail,
            direction_signs={str(s): direction_signs[s] for s in SEEDS},
            direction_mixed=bool(1 in direction_signs.values()
                                 and -1 in direction_signs.values()),
            amplitude_below_threshold=amplitude,
            readout_unresolved_seeds=[s for s in SEEDS
                                      if s not in readout_ok_seeds],
        ),
        next_step=next_step,
        training_permission=False,
        fixed_time_only=True,
        no_independent_generalization_claim=True,
        r1_preserved=True,
    )


@torch.inference_mode()
def native_check(model, probe, base, images, encoded, device,
                 batch_size=BATCH):
    """Compare prefix + KEEP H6..H8 with the independent V7.2.1 rollout."""
    probe = tuple(t.to(device) for t in probe)
    energy = v724.readout.template_energy(probe)
    n = base["n"]
    max_feature_abs = 0.0
    max_coord_abs = 0.0
    for start in range(0, n, batch_size):
        end = min(start + batch_size, n)
        enc = encoded[start:end].to(device)
        prefix = prefix_rollout(model, enc[:, :HISTORY])
        z5 = prefix["preds"][:, 4]
        keep = arm_suffix(model, z5, arm_m5(
            model, "KEEP", prefix,
            torch.stack([enc[:, 5]] + [prefix["preds"][:, i]
                                       for i in range(5)], 1)))
        fixed = torch.cat([prefix["preds"], keep["preds"]], 1)
        native = v721.rollout(model, images[start:end, :HISTORY].to(device), "A")[0]
        _require(fixed.shape == native.shape == (end - start, HORIZON, LATENT,
                                                   FEATURE_SIDE, FEATURE_SIDE),
                 "native shape")
        diff = float((fixed - native).abs().max())
        max_feature_abs = max(max_feature_abs, diff)
        _require(torch.allclose(fixed, native, atol=1e-6, rtol=1e-6),
                 "native feature mismatch")
        for h in range(HORIZON):
            xy_f, fl_f = _decode_z(fixed[:, h], probe, energy)
            xy_n, fl_n = _decode_z(native[:, h], probe, energy)
            vf = torch.isfinite(xy_f).all(-1)
            vn = torch.isfinite(xy_n).all(-1)
            _require(torch.equal(vf, vn), "native valid mismatch")
            for key in s723.REJECT_KEYS:
                _require(torch.equal(fl_f[key], fl_n[key]),
                         "native reject mismatch")
            target = base["targets"][h][start:end].double()
            hf = vf & ((xy_f - target).norm(dim=-1) <= RADIUS_M)
            hn = vn & ((xy_n - target).norm(dim=-1) <= RADIUS_M)
            _require(torch.equal(hf, hn), "native hit mismatch")
            both = vf & vn
            if bool(both.any()):
                max_coord_abs = max(
                    max_coord_abs,
                    float((xy_f[both] - xy_n[both]).abs().max()))
    _require(max_coord_abs <= 1e-6, "native coordinate mismatch")
    return dict(feature_max_abs=max_feature_abs,
                coord_max_abs=max_coord_abs,
                discrete_equal=True)


def synthetic_checks():
    # Threshold boundaries on synthetic compare_cross tables.
    for gain, expected in ((12, False), (13, True), (14, True)):
        table = [[PAIRS - gain, gain, 0], [0, 0, 0], [0, 0, 0]]
        res = v731.compare_cross(table)
        _require(res["d"] == gain and res["c"] == gain
                 and res["lower"] == gain, f"gain synthetic {gain}")
        _require((res["d"] >= 13 and res["c"] >= 13
                  and res["lower"] >= 13) is expected,
                 f"main boundary {gain}")
    for gain, expected in ((6, False), (7, True), (8, True)):
        table = [[PAIRS - gain, gain, 0], [0, 0, 0], [0, 0, 0]]
        res = v731.compare_cross(table)
        _require((res["d"] >= 7 and res["c"] >= 7
                  and res["lower"] >= 7) is expected,
                 f"gain boundary {gain}")
    for loss, threshold, expected in ((7, 6, False), (6, 6, True),
                                      (5, 6, True)):
        table = [[PAIRS - loss, 0, 0], [loss, 0, 0], [0, 0, 0]]
        res = v731.compare_cross(table)
        _require(res["d"] == -loss and res["c"] == -loss
                 and res["lower"] == -loss, f"floor synthetic {loss}")
        _require((res["d"] >= -threshold and res["c"] >= -threshold
                  and res["lower"] >= -threshold) is expected,
                 f"floor boundary {-loss}")
    for valid, expected in ((121, False), (122, True), (123, True)):
        _require((valid >= RULES["min_valid"]) is expected,
                 f"valid boundary {valid}")
    _require((3 >= RULES["min_seeds"]) is False
             and (4 >= RULES["min_seeds"]) is True, "seed boundary")
    reach = threshold_reachability()
    _require(reach["r1"]["count"] == 1 and reach["r2"]["count"] == 5,
             "threshold reachability counts")
    _require(reach["slow_conservative_upper"] == [78, 53, 50, 24, 92],
             "threshold reachability upper bounds")
    return dict(boundaries=True, reachability=reach,
                r2_review_table_sha256=R2_KEEP_000_TABLE_SHA256)


if __name__ == "__main__":
    print(json.dumps(fixture_audit(), indent=2, allow_nan=False))
