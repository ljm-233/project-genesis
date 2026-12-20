# SPDX-FileCopyrightText: 2026 ljm-233
# SPDX-License-Identifier: AGPL-3.0-only
"""V7.4.0 frozen scoring, parity, T/V endpoints and pre-registered decisions."""
from copy import deepcopy
import math
from time import perf_counter

import torch
from torch.nn import functional as F

from experiments import motion_v61_score as readout
from experiments import motion_v723_score as old_score
from experiments import motion_v740_data as data
from experiments import motion_v740_train as train
from experiments import motion_v710 as v710
from experiments import two_frame_motion as v1
from experiments.motion_v2_data import require

VERSION = data.VERSION
ARMS = train.ARMS
SEEDS = data.SEEDS
CONDITIONS = ("clear", "noisy")
SPEEDS = (0.5, 1.0)
HORIZON = data.HORIZON
RADIUS_M = 0.25
BATCH = 24
PARITY_BATCH = 24
PARITY_TAIL = 2
NOISE_SEED = data.NOISE_SEED
NOISE_SCALE = data.NOISE_SCALE
REJECT_KEYS = old_score.REJECT_KEYS
MAIN_GAIN = 15
MAIN_COMMON_GAIN = 8
MAIN_VALID_DROP = 3
PROTECT_MAX_DROP = 6
HARM_THRESHOLD = 15
BEYOND_GAIN = 15
BEYOND_VALID_DROP = 3
MIN_SEEDS = 4
PAIRS = 300
ROWS = 600
READOUT_TOTAL = ROWS * HORIZON
RULES = dict(
    version=VERSION, arms=list(ARMS), seeds=list(SEEDS),
    conditions=list(CONDITIONS), speeds=list(SPEEDS),
    horizon=HORIZON, rows=ROWS, pairs=PAIRS, radius_m=RADIUS_M,
    batch=BATCH, parity_batch=PARITY_BATCH, parity_tail=PARITY_TAIL,
    noise_seed=NOISE_SEED, noise_scale=NOISE_SCALE,
    main_gain=MAIN_GAIN, main_common_gain=MAIN_COMMON_GAIN,
    main_valid_drop=MAIN_VALID_DROP, protect_max_drop=PROTECT_MAX_DROP,
    harm_threshold=HARM_THRESHOLD, beyond_gain=BEYOND_GAIN,
    beyond_valid_drop=BEYOND_VALID_DROP, min_seeds=MIN_SEEDS,
    readout_total=READOUT_TOTAL, training_permission=False,
)


def _probe_on(probe, device):
    return tuple(t.to(device) for t in probe)


def _freeze_checks(model, probe):
    require(not model.training and not any(p.requires_grad for p in model.parameters()),
            "model must be frozen")
    require(all(torch.isfinite(p).all() for p in model.parameters()), "nonfinite model")
    require(all(torch.isfinite(t).all() for t in probe), "nonfinite probe")


def _decode_prediction(z, probe, energy):
    require(bool(torch.isfinite(z).all()), "nonfinite forecast")
    xy, flags = readout.decode(z, probe, energy)
    require(not bool(flags["latent_bad"].any()), "latent_bad")
    require(not bool(flags["reject_score_nonfinite"].any()), "nonfinite score")
    require(bool(torch.isfinite(flags["peak"]).all()), "nonfinite peak")
    valid = torch.isfinite(xy).all(-1)
    reject_any = torch.stack([flags[k] for k in REJECT_KEYS], 0).any(0)
    require(torch.equal(valid, ~reject_any), "rejection flags mismatch coordinates")
    return (xy.detach().double().cpu(), valid.detach().cpu(),
            {k: flags[k].detach().cpu().bool() for k in REJECT_KEYS})


def predict_arrays(model, probe, history, device, batch_size=BATCH):
    """Run native forward(history,10) and decode all ten steps; no truth."""
    _freeze_checks(model, probe)
    require(history.ndim == 5 and history.shape[1:] == (data.HISTORY, 1, 64, 64),
            "history shape")
    probe_dev = _probe_on(probe, device)
    energy = readout.template_energy(probe_dev)
    xy_chunks, valid_chunks, reject_chunks = [], [], {k: [] for k in REJECT_KEYS}
    batch_shapes = []
    with torch.inference_mode():
        for start in range(0, len(history), batch_size):
            end = min(start + batch_size, len(history))
            batch_shapes.append(end - start)
            batch = history[start:end].to(device)
            z = model(batch, horizon=HORIZON, actions=None)
            require(z.shape == (end - start, HORIZON, 16, 32, 32),
                    "native forward shape")
            xy, valid, flags = _decode_prediction(
                z.flatten(0, 1), probe_dev, energy)
            xy_chunks.append(xy.view(end - start, HORIZON, 2))
            valid_chunks.append(valid.view(end - start, HORIZON))
            for key in REJECT_KEYS:
                reject_chunks[key].append(
                    flags[key].view(end - start, HORIZON))
    arrays = dict(
        xy=torch.cat(xy_chunks, 0),
        valid=torch.cat(valid_chunks, 0),
        reject={k: torch.cat(reject_chunks[k], 0) for k in REJECT_KEYS},
        batch_shapes=batch_shapes,
    )
    require(arrays["xy"].shape == (len(history), HORIZON, 2), "array shape")
    return arrays


def add_hits(arrays, base):
    target = base["targets"] if "targets" in base else base["targets_tensor"]
    require(target.shape == (arrays["xy"].shape[0], HORIZON, 2),
            "target shape")
    arrays["hits"] = arrays["valid"] & (
        (arrays["xy"] - target.double()).norm(dim=-1) <= RADIUS_M)
    return arrays


def make_base(paths, pairs_s=None, seed=NOISE_SEED, scale=NOISE_SCALE):
    n = len(paths)
    require(n > 0, "empty base")
    pairs_s = data.parity_pairs() if pairs_s is None and n == data.PARITY_COUNT else (
        data.pairs_for(n)["S"] if pairs_s is None else pairs_s)
    if n % 8 == 0:
        pairs_o = data.pairs_for(n)["O"]
        data.verify_pairs(paths, pairs_s, "S")
        data.verify_pairs(paths, pairs_o, "O")
    else:
        data.verify_pairs(paths, pairs_s, "S")
        pairs_o = []
    clear, noisy, noise_stats = data.observed_history(
        paths, pairs_s, seed, scale)
    future = data.future_images(paths, HORIZON)
    center = torch.tensor([p[5] for p in paths], dtype=torch.double) / 2.0
    velocity = torch.tensor(
        [(p[5][0] - p[4][0], p[5][1] - p[4][1]) for p in paths],
        dtype=torch.double) / 2.0
    speeds = velocity.norm(dim=1)
    require(bool(((speeds == 0.5) | (speeds == 1.0)).all()),
            "unexpected speed")
    targets = torch.stack([center + h * velocity
                           for h in range(1, HORIZON + 1)], 1)
    truth = torch.tensor([[p[5 + h] for p in paths]
                          for h in range(1, HORIZON + 1)],
                         dtype=torch.double).permute(1, 0, 2) / 2.0
    require(torch.equal(targets, truth), "analytic target mismatch")
    return dict(
        paths=paths, n=n, pairs_S=list(pairs_s), pairs_O=list(pairs_o),
        clear=clear, noisy=noisy, noise=noise_stats, future=future,
        center=center, velocity=velocity, speed=speeds,
        slow=speeds == 0.5, targets=targets,
        history={"clear": clear, "noisy": noisy},
    )


def baseline_metrics(base):
    """Analytic, thresholded pixel-CV and static baselines for both conditions."""
    n = base["n"]
    out = {}
    targets = base["targets"]
    analytic_xy = targets
    analytic_valid = torch.isfinite(analytic_xy).all(-1)
    analytic_hits = analytic_valid & (
        (analytic_xy - targets).norm(dim=-1) <= RADIUS_M)
    analytic = dict(total=n * HORIZON,
                    valid=int(analytic_valid.sum()),
                    hits=int(analytic_hits.sum()))
    for condition in CONDITIONS:
        hist = base[condition]
        last = v1.pixel_position((hist[:, 5] > 0.5).float()).double()
        prev = v1.pixel_position((hist[:, 4] > 0.5).float()).double()
        velocity = last - prev
        pixel_xy = torch.stack(
            [last + h * velocity for h in range(1, HORIZON + 1)], 1)
        pixel_valid = torch.isfinite(pixel_xy).all(-1)
        pixel_hits = pixel_valid & (
            (pixel_xy - targets).norm(dim=-1) <= RADIUS_M)
        static_xy = last[:, None, :].expand(-1, HORIZON, -1)
        static_hits = ((static_xy - targets).norm(dim=-1) <= RADIUS_M)
        out[condition] = dict(
            analytic=dict(analytic),
            pixel_cv=dict(total=n * HORIZON,
                          valid=int(pixel_valid.sum()),
                          hits=int(pixel_hits.sum())),
            static=dict(total=n * HORIZON,
                        valid=int(torch.isfinite(static_xy).all(-1).sum()),
                        hits=int(static_hits.sum())),
        )
    return out


def verify_baselines(base):
    metrics = baseline_metrics(base)
    total = base["n"] * HORIZON
    for condition in CONDITIONS:
        block = metrics[condition]
        require(block["analytic"]["hits"] == total
                and block["pixel_cv"]["hits"] == total
                and block["static"]["hits"] == 0
                and block["analytic"]["valid"] == total
                and block["pixel_cv"]["valid"] == total
                and block["static"]["valid"] == total,
                f"baseline anomaly in {condition}")
    return dict(metrics=metrics, ok=True,
                total=total, analytic_hits=total,
                pixel_cv_hits={c: metrics[c]["pixel_cv"]["hits"]
                               for c in CONDITIONS},
                static_hits={c: metrics[c]["static"]["hits"]
                             for c in CONDITIONS})


def true_readout(model, probe, base, device, batch_size=BATCH):
    """True future-frame readout for every row and all ten steps."""
    _freeze_checks(model, probe)
    probe_dev = _probe_on(probe, device)
    energy = readout.template_energy(probe_dev)
    future = base["future"]
    target = base["targets"]
    xy_rows, valid_rows, hit_rows = [], [], []
    reject_counts = {k: 0 for k in REJECT_KEYS}
    with torch.inference_mode():
        for start in range(0, base["n"], batch_size):
            end = min(start + batch_size, base["n"])
            batch = future[start:end].to(device)
            z = model.encode_frame(batch.flatten(0, 1))
            xy, valid, flags = _decode_prediction(z, probe_dev, energy)
            xy = xy.view(end - start, HORIZON, 2)
            valid = valid.view(end - start, HORIZON)
            hit = valid & ((xy - target[start:end].double()).norm(dim=-1)
                           <= RADIUS_M)
            xy_rows.append(xy)
            valid_rows.append(valid)
            hit_rows.append(hit)
            for key in REJECT_KEYS:
                reject_counts[key] += int(flags[key].sum())
    valid = torch.cat(valid_rows, 0)
    hits = torch.cat(hit_rows, 0)
    total = base["n"] * HORIZON
    v = int(valid.sum())
    h = int(hits.sum())
    return dict(total=total, valid=v, hits=h,
                all_valid=bool(v == total), all_hit=bool(h == total),
                ok=bool(v == total and h == total),
                rejections=reject_counts)


def _single_metrics(arrays, base, step_idx, mask):
    n = int(mask.sum())
    valid_all = arrays["valid"][mask, step_idx]
    hit_all = arrays["hits"][mask, step_idx]
    xy_all = arrays["xy"][mask, step_idx]
    target = base["targets"][mask, step_idx]
    reject = {k: int(arrays["reject"][k][mask, step_idx].sum())
              for k in REJECT_KEYS}
    v = int(valid_all.sum())
    h = int(hit_all.sum())
    out = dict(n=n, valid=v, missing=n - v,
               coverage=v / n if n else None, hits=h,
               hit_rate=h / n if n else None, rejections=reject,
               mae_m=None, p95_m=None,
               direction_rate=None, forward_stride_mean=None,
               true_stride_mean=None, forward_stride_ratio=None,
               side_mean=None, valid_endpoints=0)
    if n and bool(valid_all.all()):
        error = (xy_all - target).norm(dim=1)
        out["mae_m"] = float(error.mean())
        out["p95_m"] = float(error.quantile(0.95))
    prev = base["center"][mask] if step_idx == 0 else arrays["xy"][mask, step_idx - 1]
    prev_valid = (torch.ones(n, dtype=torch.bool)
                  if step_idx == 0 else arrays["valid"][mask, step_idx - 1])
    both = valid_all & prev_valid
    endpoints = int(both.sum())
    out["valid_endpoints"] = endpoints
    if endpoints:
        delta = xy_all[both] - prev[both]
        unit = base["velocity"][mask][both] / base["speed"][mask][both][:, None]
        forward = (delta * unit).sum(1)
        side = (delta * unit.flip(1)).sum(1).abs()
        true_stride = base["speed"][mask][both]
        out.update(
            direction_rate=float((forward > side).double().mean()),
            forward_stride_mean=float(forward.mean()),
            true_stride_mean=float(true_stride.mean()),
            forward_stride_ratio=float(forward.sum() / true_stride.sum()),
            side_mean=float(side.mean()),
        )
    return out


def _pair_metrics(arrays, pairs, step_idx):
    left = torch.tensor([p[0] for p in pairs], dtype=torch.long)
    right = torch.tensor([p[1] for p in pairs], dtype=torch.long)
    valid = arrays["valid"][:, step_idx]
    hits = arrays["hits"][:, step_idx]
    answered = valid[left] & valid[right]
    double = answered & hits[left] & hits[right]
    return dict(n_pairs=len(pairs), pair_valid=int(answered.sum()),
                double_count=int(double.sum()))


def _pair_continuous(arrays, pairs, indices):
    left = torch.tensor([p[0] for p in pairs], dtype=torch.long)
    right = torch.tensor([p[1] for p in pairs], dtype=torch.long)
    pair_valid = torch.ones(len(pairs), dtype=torch.bool)
    double = torch.ones(len(pairs), dtype=torch.bool)
    for idx in indices:
        v = arrays["valid"][:, idx]
        h = arrays["hits"][:, idx]
        pair_valid &= v[left] & v[right]
        double &= v[left] & v[right] & h[left] & h[right]
    return dict(n_pairs=len(pairs), pair_valid=int(pair_valid.sum()),
                double_count=int(double.sum()))


def pair_state_codes(arrays, pairs, indices):
    left = torch.tensor([p[0] for p in pairs], dtype=torch.long)
    right = torch.tensor([p[1] for p in pairs], dtype=torch.long)
    pair_valid = torch.ones(len(pairs), dtype=torch.bool)
    double = torch.ones(len(pairs), dtype=torch.bool)
    for idx in indices:
        v = arrays["valid"][:, idx]
        h = arrays["hits"][:, idx]
        pair_valid &= v[left] & v[right]
        double &= v[left] & v[right] & h[left] & h[right]
    codes = torch.full((len(pairs),), 2, dtype=torch.long)
    codes[pair_valid] = 1
    codes[double] = 0
    return codes


def single_state_codes(arrays, step_idx):
    valid = arrays["valid"][:, step_idx]
    hit = arrays["hits"][:, step_idx]
    code = torch.full((len(valid),), 2, dtype=torch.long)
    code[valid] = 1
    code[hit] = 0
    return code


def cross_table(cand_codes, ref_codes):
    c = torch.as_tensor(cand_codes, dtype=torch.long)
    r = torch.as_tensor(ref_codes, dtype=torch.long)
    require(c.ndim == 1 and c.shape == r.shape, "state shape")
    require(bool(((c >= 0) & (c <= 2)).all() and ((r >= 0) & (r <= 2)).all()),
            "state range")
    table = [[0, 0, 0] for _ in range(3)]
    for i in range(3):
        for j in range(3):
            table[i][j] = int(((c == i) & (r == j)).sum())
    return table


def contrast_table_stats(table):
    require(isinstance(table, (list, tuple)) and len(table) == 3
            and all(isinstance(row, (list, tuple)) and len(row) == 3
                    and all(type(v) is int and v >= 0 for v in row)
                    for row in table), "3x3 table")
    total = sum(map(sum, table))
    t_c = sum(table[0])
    t_r = sum(table[i][0] for i in range(3))
    v_c = sum(table[0]) + sum(table[1])
    v_r = sum(table[i][0] for i in range(3)) + sum(table[i][1] for i in range(3))
    return dict(
        total=total, candidate_T=t_c, reference_T=t_r,
        candidate_V=v_c, reference_V=v_r,
        net_T=t_c - t_r, common_net=table[0][1] - table[1][0],
        gained=table[0][1] + table[0][2],
        lost=table[1][0] + table[2][0],
        valid_net=v_c - v_r,
        max_T_gain=total - t_r,
        max_common_gain=v_r - t_r,
    )


def summarize_condition(arrays, base):
    masks = {
        "overall": torch.ones(base["n"], dtype=torch.bool),
        "slow": base["slow"],
        "fast": ~base["slow"],
    }
    steps = {}
    for step_idx in range(HORIZON):
        block = {"single": {}, "pairs": {}}
        for scope, mask in masks.items():
            block["single"][scope] = _single_metrics(arrays, base, step_idx, mask)
        for kind, pairs in (("S", base["pairs_S"]), ("O", base["pairs_O"])):
            block["pairs"][kind] = _pair_metrics(arrays, pairs, step_idx)
        steps[str(step_idx + 1)] = block
    pair_summary = {}
    windows = {
        "H6_H8": (5, 6, 7),
        "H6_H10": (5, 6, 7, 8, 9),
        "H9_H10": (8, 9),
        "H1_H10": tuple(range(10)),
    }
    for kind, pairs in (("S", base["pairs_S"]), ("O", base["pairs_O"])):
        pair_summary[kind] = dict(
            steps={str(i + 1): {
                "pair_valid": int(
                    (_pair_metrics(arrays, pairs, i)["pair_valid"])),
                "double_count": int(
                    (_pair_metrics(arrays, pairs, i)["double_count"])),
            } for i in range(HORIZON)},
            continuous={name: _pair_continuous(arrays, pairs, idxs)
                        for name, idxs in windows.items()},
        )
    return dict(steps=steps, pairs=pair_summary)


def build_contrast(cand_arrays, ref_arrays, base):
    out = {"T_tables": {}, "T_stats": {}, "stepwise": {},
           "changes": {}, "harm": []}
    c_S = base["pairs_S"]
    for condition in CONDITIONS:
        ca = cand_arrays[condition]
        ra = ref_arrays[condition]
        t_codes_c = pair_state_codes(ca, c_S, (5, 6, 7))
        t_codes_r = pair_state_codes(ra, c_S, (5, 6, 7))
        table = cross_table(t_codes_c, t_codes_r)
        out["T_tables"][condition] = table
        out["T_stats"][condition] = contrast_table_stats(table)
        stepwise = {}
        for step_idx in range(HORIZON):
            table_single = cross_table(
                single_state_codes(ca, step_idx),
                single_state_codes(ra, step_idx))
            table_pair = cross_table(
                pair_state_codes(ca, c_S, (step_idx,)),
                pair_state_codes(ra, c_S, (step_idx,)))
            stepwise[str(step_idx + 1)] = dict(
                single_overall=table_single, pair_S=table_pair)
        out["stepwise"][condition] = stepwise
        changes = {}
        for label, idxs in (("H8", (7,)), ("H9", (8,)), ("H10", (9,))):
            cc = _pair_continuous(ca, c_S, idxs)
            rr = _pair_continuous(ra, c_S, idxs)
            changes[label] = dict(
                candidate=cc, reference=rr,
                double_delta=cc["double_count"] - rr["double_count"],
                pair_valid_delta=cc["pair_valid"] - rr["pair_valid"])
        for label, idxs in (("H6_H10", (5, 6, 7, 8, 9)),
                            ("H9_H10", (8, 9)),
                            ("H6_H8", (5, 6, 7)),
                            ("H1_H10", tuple(range(10)))):
            cc = _pair_continuous(ca, c_S, idxs)
            rr = _pair_continuous(ra, c_S, idxs)
            changes[label] = dict(
                candidate=cc, reference=rr,
                double_delta=cc["double_count"] - rr["double_count"],
                pair_valid_delta=cc["pair_valid"] - rr["pair_valid"])
        out["changes"][condition] = changes
    return out


def harm_for_candidate(per_seed_arms, candidate):
    """Any condition/step/speed where candidate loses >=15 hits vs A."""
    rows = []
    for seed in SEEDS:
        arms = per_seed_arms[str(seed)]["arms"]
        ca = arms[candidate]["conditions"]
        aa = arms["A"]["conditions"]
        for condition in CONDITIONS:
            for step in range(1, HORIZON + 1):
                for speed in ("slow", "fast"):
                    ch = ca[condition]["steps"][str(step)]["single"][speed]["hits"]
                    ah = aa[condition]["steps"][str(step)]["single"][speed]["hits"]
                    loss = ah - ch
                    if loss >= HARM_THRESHOLD:
                        rows.append(dict(
                            seed=seed, condition=condition, step=step,
                            speed=speed, candidate=candidate,
                            candidate_hits=ch, A_hits=ah, loss=loss))
    rows.sort(key=lambda r: (-r["loss"], r["seed"], r["condition"],
                             r["step"], r["speed"]))
    return rows


def _protection_result(cand, ref):
    clear_c = cand["conditions"]["clear"]
    clear_r = ref["conditions"]["clear"]
    details = dict(pair_steps={}, hit_steps={}, failures=[])
    ok = True
    for step in range(1, 6):
        cS = clear_c["pairs"]["S"]["steps"][str(step)]
        rS = clear_r["pairs"]["S"]["steps"][str(step)]
        for key in ("double_count", "pair_valid"):
            delta = cS[key] - rS[key]
            passed = delta >= -PROTECT_MAX_DROP
            details["pair_steps"][f"H{step}_{key}"] = dict(
                candidate=cS[key], reference=rS[key],
                delta=delta, passed=passed)
            if not passed:
                ok = False
                details["failures"].append(f"H{step}_{key}")
    for step in range(6, 9):
        for speed in ("slow", "fast"):
            cs = clear_c["steps"][str(step)]["single"][speed]
            rs = clear_r["steps"][str(step)]["single"][speed]
            for key in ("hits", "valid"):
                delta = cs[key] - rs[key]
                passed = delta >= -PROTECT_MAX_DROP
                details["hit_steps"][f"H{step}_{speed}_{key}"] = dict(
                    candidate=cs[key], reference=rs[key],
                    delta=delta, passed=passed)
                if not passed:
                    ok = False
                    details["failures"].append(f"H{step}_{speed}_{key}")
    details["all"] = bool(ok)
    return details


def decide(per_seed, baselines_ok=True, parity_ok=True):
    """Pure aggregate decision from stored per-seed arm counts and T tables."""
    require(set(per_seed) == {str(s) for s in SEEDS}, "seed inventory")
    readout_bad = []
    for seed in SEEDS:
        for arm in ARMS:
            block = per_seed[str(seed)]["arms"][arm].get("readout")
            if (not isinstance(block, dict)
                    or block.get("total") != READOUT_TOTAL
                    or block.get("valid") != READOUT_TOTAL
                    or block.get("hits") != READOUT_TOTAL
                    or block.get("ok") is not True):
                readout_bad.append(dict(seed=seed, arm=arm))
    readout_unresolved = bool(readout_bad)
    foundation_ok = bool(baselines_ok and parity_ok)

    def evaluate_contrast(name):
        cand_arm, ref_arm = name.split("_vs_")
        per_seed_details = {}
        main_seeds, protection_seeds, pass_seeds = [], [], []
        headroom_seeds = []
        for seed in SEEDS:
            arms = per_seed[str(seed)]["arms"]
            table = per_seed[str(seed)]["contrasts"][name]["T_tables"]["clear"]
            stats = contrast_table_stats(table)
            require(stats["total"] == PAIRS, f"{name} T table total")
            main_pass = bool(
                stats["net_T"] >= MAIN_GAIN
                and stats["common_net"] >= MAIN_COMMON_GAIN
                and stats["candidate_V"] >= stats["reference_V"] - MAIN_VALID_DROP)
            headroom_ok = bool(stats["max_T_gain"] >= MAIN_GAIN
                               and stats["max_common_gain"] >= MAIN_COMMON_GAIN)
            protection = _protection_result(arms[cand_arm], arms[ref_arm])
            primary_pass = bool(main_pass and protection["all"])
            if main_pass:
                main_seeds.append(seed)
            if protection["all"]:
                protection_seeds.append(seed)
            if primary_pass:
                pass_seeds.append(seed)
            if headroom_ok:
                headroom_seeds.append(seed)
            changes = per_seed[str(seed)]["contrasts"][name]["changes"]
            beyond_clear = changes["clear"]["H9_H10"]
            beyond_pass = bool(
                beyond_clear["double_delta"] >= BEYOND_GAIN
                and beyond_clear["pair_valid_delta"] >= -BEYOND_VALID_DROP)
            per_seed_details[str(seed)] = dict(
                main_pass=main_pass, protection_pass=protection["all"],
                primary_pass=primary_pass, headroom_ok=headroom_ok,
                beyond_pass=beyond_pass, T=stats,
                protection=protection, beyond_clear=beyond_clear,
                changes=per_seed[str(seed)]["contrasts"][name]["changes"],
            )
        insufficient = len(headroom_seeds) < MIN_SEEDS
        supported = bool(len(pass_seeds) >= MIN_SEEDS and foundation_ok
                         and not readout_unresolved)
        tradeoff = bool(len(main_seeds) >= MIN_SEEDS and len(pass_seeds) < MIN_SEEDS
                        and foundation_ok and not readout_unresolved)
        return dict(
            contrast=name, candidate=cand_arm, reference=ref_arm,
            main_support_seeds=main_seeds,
            protection_pass_seeds=protection_seeds,
            primary_pass_seeds=pass_seeds,
            headroom_seeds=headroom_seeds,
            insufficient_headroom=insufficient,
            supported=supported, tradeoff=tradeoff,
            per_seed=per_seed_details,
        )

    contrasts = {name: evaluate_contrast(name)
                 for name in ("B_vs_A", "C_vs_A", "B_vs_C", "C_vs_B")}
    if readout_unresolved:
        for contrast in contrasts.values():
            contrast["supported"] = False
            contrast["tradeoff"] = False
            for detail in contrast["per_seed"].values():
                detail["primary_pass"] = False
    primary = contrasts["B_vs_A"]
    primary_supported = bool(
        primary["supported"] and foundation_ok and not readout_unresolved)
    tradeoff = bool(
        primary["tradeoff"] and foundation_ok and not readout_unresolved)
    insufficient = bool(primary["insufficient_headroom"])
    if readout_unresolved:
        decision_label = "unresolved"
    elif primary_supported:
        decision_label = "primary_supported"
    elif tradeoff:
        decision_label = "tradeoff"
    elif insufficient:
        decision_label = "insufficient_headroom"
    else:
        decision_label = "unresolved"
    primary_set = set(primary["primary_pass_seeds"])
    b_c_set = set(contrasts["B_vs_C"]["primary_pass_seeds"])
    same_full = sorted(primary_set & b_c_set)
    full_backprop = bool(
        len(same_full) >= MIN_SEEDS and foundation_ok
        and not readout_unresolved
        and contrasts["B_vs_C"]["supported"])
    beyond_seeds = sorted(
        s for s in primary_set
        if primary["per_seed"][str(s)]["beyond_pass"])
    beyond = bool(len(beyond_seeds) >= MIN_SEEDS and foundation_ok
                  and not readout_unresolved)
    harm = {
        "B_vs_A": harm_for_candidate(per_seed, "B"),
        "C_vs_A": harm_for_candidate(per_seed, "C"),
    }
    if readout_unresolved:
        primary_supported = False
        tradeoff = False
        full_backprop = False
        beyond = False
    c_success_while_b_fails = bool(
        not primary_supported
        and contrasts["C_vs_A"]["supported"]
        and foundation_ok and not readout_unresolved)
    both_gain_no_clear = bool(
        primary_supported and contrasts["C_vs_A"]["supported"]
        and not contrasts["B_vs_C"]["supported"]
        and not contrasts["C_vs_B"]["supported"]
        and foundation_ok and not readout_unresolved)
    follow_up = bool(primary_supported and foundation_ok
                     and not readout_unresolved)
    if readout_unresolved:
        next_step = "readout_unresolved"
    elif follow_up:
        next_step = "independent_replication_only"
    elif insufficient:
        next_step = "insufficient_headroom_no_threshold_lowering"
    elif tradeoff:
        next_step = "tradeoff"
    else:
        next_step = "unresolved"
    return dict(
        version=VERSION, rules=RULES,
        decision_label=decision_label,
        primary_supported=primary_supported,
        tradeoff=tradeoff,
        insufficient_headroom=insufficient,
        readout_unresolved=readout_unresolved,
        readout_bad_arms=readout_bad,
        baselines_ok=bool(baselines_ok), parity_ok=bool(parity_ok),
        foundation_ok=foundation_ok,
        follow_up=follow_up,
        beyond_horizon_supported=beyond,
        beyond_horizon_seeds=beyond_seeds,
        full_backprop_extra_supported=full_backprop,
        full_backprop_same_seeds=same_full,
        c_success_while_b_fails=c_success_while_b_fails,
        both_gain_no_clear_advantage=both_gain_no_clear,
        contrasts=contrasts,
        harm=harm,
        next_step=next_step,
        training_permission=False,
    )


def _exact_arrays(a, b):
    require(torch.equal(a["valid"], b["valid"]), "valid repeat mismatch")
    require(torch.equal(a["hits"], b["hits"]), "hits repeat mismatch")
    for key in REJECT_KEYS:
        require(torch.equal(a["reject"][key], b["reject"][key]),
                f"reject repeat mismatch {key}")
    both = a["valid"] & b["valid"]
    if bool(both.any()):
        require(torch.equal(a["xy"][both], b["xy"][both]),
                "valid coordinate repeat mismatch")
    return True


def _compare_device_arrays(cpu, cuda, base):
    require(torch.equal(cpu["valid"], cuda["valid"]),
            "CPU/CUDA valid mismatch")
    require(torch.equal(cpu["hits"], cuda["hits"]),
            "CPU/CUDA hit mismatch")
    for key in REJECT_KEYS:
        require(torch.equal(cpu["reject"][key], cuda["reject"][key]),
                f"CPU/CUDA reject mismatch {key}")
    both = cpu["valid"] & cuda["valid"]
    max_err = 0.0
    if bool(both.any()):
        max_err = float((cpu["xy"][both] - cuda["xy"][both]).abs().max())
        require(max_err <= 1e-6, "CPU/CUDA valid coordinate difference")
    return max_err


def parity_compare(cpu_arrays, cuda_arrays, base):
    out = {}
    for condition in CONDITIONS:
        c, d = cpu_arrays[condition], cuda_arrays[condition]
        require(c["batch_shapes"] == [24, 2] == d["batch_shapes"],
                "parity batch/tail shape")
        max_err = _compare_device_arrays(c, d, base)
        pairs = base["pairs_S"]
        for idx in range(HORIZON):
            require(torch.equal(pair_state_codes(c, pairs, (idx,)),
                                pair_state_codes(d, pairs, (idx,))),
                    "CPU/CUDA pair mask mismatch")
        for idxs in ((5, 6, 7), (5, 6, 7, 8, 9), (8, 9),
                     tuple(range(10))):
            cc = _pair_continuous(c, pairs, idxs)
            dd = _pair_continuous(d, pairs, idxs)
            require(cc == dd, "CPU/CUDA continuous mask mismatch")
        out[condition] = dict(
            coord_max_abs=max_err,
            valid_equal=True, hits_equal=True, rejections_equal=True,
            pair_double_equal=True, continuous_mask_equal=True,
            batch_shapes=d["batch_shapes"],
        )
    return out


def parity_model(model, probe, device="cuda", paths=None):
    """Full public parity (26 rows, batch24 tail2) for one model/readout."""
    paths = data.parity() if paths is None else paths
    require(len(paths) == data.PARITY_COUNT, "parity path count")
    base = make_base(paths, pairs_s=data.parity_pairs())
    cpu_model = deepcopy(model).cpu().eval().requires_grad_(False)
    probe_cpu = tuple(t.cpu() for t in probe)
    try:
        train.set_cpu_reference()
        cpu_arrays = {}
        cpu_repeat = {}
        for cond in CONDITIONS:
            cpu_arrays[cond] = add_hits(predict_arrays(
                cpu_model, probe_cpu, base[cond], "cpu", PARITY_BATCH), base)
            cpu_repeat[cond] = add_hits(predict_arrays(
                cpu_model, probe_cpu, base[cond], "cpu", PARITY_BATCH), base)
    finally:
        train.restore_cpu_threads(6)
    for cond in CONDITIONS:
        _exact_arrays(cpu_arrays[cond], cpu_repeat[cond])
        require(cpu_arrays[cond]["batch_shapes"] == [24, 2],
                "CPU parity batch/tail shape")
        require(cpu_repeat[cond]["batch_shapes"] == [24, 2],
                "CPU parity repeat batch/tail shape")
    if device == "cuda":
        require(torch.cuda.is_available(), "CUDA unavailable; no CPU fallback")
        cuda_model = deepcopy(model).to("cuda").eval().requires_grad_(False)
        probe_dev = _probe_on(probe, "cuda")
        cuda_arrays = {}
        cuda_repeat = {}
        for cond in CONDITIONS:
            cuda_arrays[cond] = add_hits(predict_arrays(
                cuda_model, probe_dev, base[cond], "cuda", PARITY_BATCH), base)
            cuda_repeat[cond] = add_hits(predict_arrays(
                cuda_model, probe_dev, base[cond], "cuda", PARITY_BATCH), base)
        for cond in CONDITIONS:
            _exact_arrays(cuda_arrays[cond], cuda_repeat[cond])
        compared = parity_compare(cpu_arrays, cuda_arrays, base)
        return dict(
            paths=len(paths), pairs=len(base["pairs_S"]),
            conditions=list(CONDITIONS),
            batch_shapes=cpu_arrays["clear"]["batch_shapes"],
            cpu_repeat_equal=True, cuda_repeat_equal=True,
            compared=compared, passed=True,
            note="public parity only; not a full-domain equivalence claim",
        )
    return dict(
        paths=len(paths), pairs=len(base["pairs_S"]),
        conditions=list(CONDITIONS),
        batch_shapes=cpu_arrays["clear"]["batch_shapes"],
        cpu_repeat_equal=True, cuda_repeat_equal=None,
        compared=None, passed=True,
        note="CPU public parity smoke only",
    )


def mechanism_stats(model, probe, base, condition, device, batch_size=BATCH):
    """Latent mechanism diagnostic after main rollout; no cross-model subtraction."""
    _freeze_checks(model, probe)
    require(condition in CONDITIONS, "condition")
    history = base[condition]
    n = base["n"]
    preds_chunks = []
    state_chunks = []
    delta_chunks = []
    with torch.inference_mode():
        for start in range(0, n, batch_size):
            end = min(start + batch_size, n)
            batch = history[start:end].to(device)
            trace = train.rollout(model, batch, horizon=HORIZON, cut=None)
            preds = torch.stack(trace["preds"], 1)
            states = torch.stack(trace["states"], 1)
            deltas = torch.stack(trace["deltas"], 1)
            preds_chunks.append(preds.detach().cpu())
            state_chunks.append(states.detach().double().square().mean(
                (2, 3, 4)).sqrt().cpu())
            delta_chunks.append(deltas.detach().double().square().mean(
                (2, 3, 4)).sqrt().cpu())
        bg = model.encode_frame(torch.zeros(
            1, 1, 64, 64,
            device=next(model.parameters()).device))[:, 4:].detach().double().cpu().squeeze(0)
        raw4 = []
        raw12 = []
        true_rms = []
        pred_rms = []
        cosines = []
        for index, start in enumerate(range(0, n, batch_size)):
            end = min(start + batch_size, n)
            batch = base["future"][start:end].to(device)
            truth = model.encode_frame(batch.flatten(0, 1)).unflatten(
                0, (end - start, HORIZON)).detach().double().cpu()
            pred = preds_chunks[index].double()
            err = pred - truth
            raw4.append(err[:, :, :4].square().mean((2, 3, 4)).sqrt())
            raw12.append(err[:, :, 4:].square().mean((2, 3, 4)).sqrt())
            tl = truth[:, :, 4:] - bg[None, None]
            pl = pred[:, :, 4:] - bg[None, None]
            true_rms.append(tl.square().mean((2, 3, 4)).sqrt())
            pred_rms.append(pl.square().mean((2, 3, 4)).sqrt())
            tn = tl.flatten(2).norm(dim=2)
            pn = pl.flatten(2).norm(dim=2)
            dot = (tl * pl).sum((2, 3, 4))
            denom = tn * pn
            cos = torch.where(denom > 0, dot / denom.clamp_min(1e-30),
                              torch.full_like(denom, float("nan")))
            cosines.append(cos)
    states = torch.cat(state_chunks, 0)
    deltas = torch.cat(delta_chunks, 0)
    raw4 = torch.cat(raw4, 0)
    raw12 = torch.cat(raw12, 0)
    true_rms = torch.cat(true_rms, 0)
    pred_rms = torch.cat(pred_rms, 0)
    cosines = torch.cat(cosines, 0)
    zero_true = (true_rms == 0)
    zero_pred = (pred_rms == 0)
    null_cos = ~torch.isfinite(cosines)
    masks = {
        "overall": torch.ones(n, dtype=torch.bool),
        "slow": base["slow"],
        "fast": ~base["slow"],
    }
    steps = {}
    for idx in range(HORIZON):
        step_block = {}
        for scope, mask in masks.items():
            def mean_or_none(t):
                vals = t[mask, idx]
                return float(vals.mean()) if int(mask.sum()) else None
            cos_mask = mask & ~null_cos[:, idx]
            step_block[scope] = dict(
                n=int(mask.sum()),
                raw4_rms=mean_or_none(raw4),
                learned12_rms=mean_or_none(raw12),
                true_learned_rms=mean_or_none(true_rms),
                pred_learned_rms=mean_or_none(pred_rms),
                cosine=(float(cosines[cos_mask, idx].mean())
                        if int(cos_mask.sum()) else None),
                zero_true_norm_count=int((mask & zero_true[:, idx]).sum()),
                zero_pred_norm_count=int((mask & zero_pred[:, idx]).sum()),
                null_cosine_count=int((mask & null_cos[:, idx]).sum()),
                hidden_state_rms=mean_or_none(states),
                residual_rms=mean_or_none(deltas),
            )
        steps[str(idx + 1)] = step_block
    return dict(condition=condition, n=n, steps=steps,
                cross_model_subtraction=False)


def score_arm_arrays(model, probe, base, device, batch_size=BATCH):
    arrays = {}
    for condition in CONDITIONS:
        a = predict_arrays(model, probe, base[condition], device, batch_size)
        add_hits(a, base)
        arrays[condition] = a
    return arrays


def build_seed_entry(seed, arm_arrays, base, readouts, mechanisms=None):
    arms = {}
    for arm in ARMS:
        conditions = {
            cond: summarize_condition(arm_arrays[arm][cond], base)
            for cond in CONDITIONS}
        entry = dict(conditions=conditions, readout=readouts[arm])
        if mechanisms is not None and arm in mechanisms:
            entry["mechanism"] = mechanisms[arm]
        arms[arm] = entry
    contrasts = {}
    for name, cand, ref in (
            ("B_vs_A", "B", "A"), ("C_vs_A", "C", "A"),
            ("B_vs_C", "B", "C"), ("C_vs_B", "C", "B")):
        contrasts[name] = build_contrast(
            arm_arrays[cand], arm_arrays[ref], base)
    condition_differences = {}
    for arm in ARMS:
        clear = arms[arm]["conditions"]["clear"]
        noisy = arms[arm]["conditions"]["noisy"]
        step_diff = {}
        for step in range(1, HORIZON + 1):
            ks = str(step)
            step_diff[ks] = dict(
                single={
                    scope: dict(
                        hits_delta=clear["steps"][ks]["single"][scope]["hits"]
                        - noisy["steps"][ks]["single"][scope]["hits"],
                        valid_delta=clear["steps"][ks]["single"][scope]["valid"]
                        - noisy["steps"][ks]["single"][scope]["valid"],
                    ) for scope in ("overall", "slow", "fast")},
                pairs={kind: dict(
                    double_delta=clear["steps"][ks]["pairs"][kind]["double_count"]
                    - noisy["steps"][ks]["pairs"][kind]["double_count"],
                    pair_valid_delta=clear["steps"][ks]["pairs"][kind]["pair_valid"]
                    - noisy["steps"][ks]["pairs"][kind]["pair_valid"],
                ) for kind in ("S", "O")})
        condition_differences[arm] = dict(
            steps=step_diff,
            continuous={kind: {name: dict(
                double_delta=clear["pairs"][kind]["continuous"][name]["double_count"]
                - noisy["pairs"][kind]["continuous"][name]["double_count"],
                pair_valid_delta=clear["pairs"][kind]["continuous"][name]["pair_valid"]
                - noisy["pairs"][kind]["continuous"][name]["pair_valid"])
                for name in clear["pairs"][kind]["continuous"]}
                for kind in ("S", "O")},
        )
    return dict(seed=seed, arms=arms, contrasts=contrasts,
                condition_differences=condition_differences)


def _synth_empty_condition():
    steps = {}
    for step in range(1, HORIZON + 1):
        steps[str(step)] = dict(
            single={
                "overall": dict(n=ROWS, valid=ROWS, hits=420,
                                missing=0, rejections={k: 0 for k in REJECT_KEYS}),
                "slow": dict(n=ROWS // 2, valid=ROWS // 2, hits=210,
                             missing=0, rejections={k: 0 for k in REJECT_KEYS}),
                "fast": dict(n=ROWS // 2, valid=ROWS // 2, hits=210,
                             missing=0, rejections={k: 0 for k in REJECT_KEYS}),
            },
            pairs={
                "S": dict(n_pairs=PAIRS, pair_valid=PAIRS, double_count=120),
                "O": dict(n_pairs=PAIRS, pair_valid=PAIRS, double_count=60),
            },
        )
    windows = {"H6_H8": 120, "H6_H10": 100, "H9_H10": 80,
               "H1_H10": 60}
    pairs = {
        "S": dict(
            steps={str(i + 1): dict(pair_valid=PAIRS, double_count=120)
                   for i in range(HORIZON)},
            continuous={k: dict(n_pairs=PAIRS, pair_valid=PAIRS,
                                double_count=v)
                        for k, v in windows.items()}),
        "O": dict(
            steps={str(i + 1): dict(pair_valid=PAIRS, double_count=60)
                   for i in range(HORIZON)},
            continuous={k: dict(n_pairs=PAIRS, pair_valid=PAIRS,
                                double_count=50)
                        for k in windows}),
    }
    return dict(steps=steps, pairs=pairs)


def synthetic_seed(seed, *, b_table=None, c_table=None,
                   b_vs_c_table=None, c_vs_b_table=None,
                   protection_b_delta=0, protection_c_delta=0,
                   readout_ok=True, beyond_delta=0,
                   harm_b_delta=0, harm_c_delta=0):
    """Build compact synthetic per-seed counts matching decide()'s schema."""
    arms = {}
    for arm in ARMS:
        conds = {}
        for condition in CONDITIONS:
            conds[condition] = _synth_empty_condition()
        delta = protection_b_delta if arm == "B" else (
            protection_c_delta if arm == "C" else 0)
        delta = min(0, int(delta))
        for condition in CONDITIONS:
            for step in range(1, 6):
                pair_step = conds[condition]["pairs"]["S"]["steps"][str(step)]
                pair_step["double_count"] += delta
                pair_step["pair_valid"] += delta
            for step in range(6, 9):
                for speed in ("slow", "fast"):
                    c = conds[condition]["steps"][str(step)]["single"][speed]
                    c["hits"] += delta
                    c["valid"] += delta
        if (arm == "B" and harm_b_delta) or (arm == "C" and harm_c_delta):
            loss = harm_b_delta if arm == "B" else harm_c_delta
            conds["clear"]["steps"]["8"]["single"]["slow"]["hits"] -= int(loss)
            conds["clear"]["steps"]["8"]["single"]["overall"]["hits"] -= int(loss)
        read = dict(total=READOUT_TOTAL, valid=READOUT_TOTAL,
                    hits=READOUT_TOTAL, ok=True)
        if not readout_ok and arm == "A":
            read = dict(total=READOUT_TOTAL, valid=READOUT_TOTAL - 1,
                        hits=READOUT_TOTAL - 1, ok=False)
        arms[arm] = dict(conditions=conds, readout=read)
    neutral = [[0, 0, 0], [0, 300, 0], [0, 0, 0]]
    tables = {
        "B_vs_A": b_table if b_table is not None else neutral,
        "C_vs_A": c_table if c_table is not None else neutral,
        "B_vs_C": b_vs_c_table if b_vs_c_table is not None else neutral,
        "C_vs_B": c_vs_b_table if c_vs_b_table is not None else neutral,
    }
    contrasts = {}
    for name, table in tables.items():
        changes = {}
        for condition in CONDITIONS:
            changes[condition] = {}
            for label in ("H8", "H9", "H10", "H6_H10", "H9_H10",
                          "H6_H8", "H1_H10"):
                double_delta = (int(beyond_delta)
                                if name == "B_vs_A"
                                and condition == "clear" and label == "H9_H10"
                                else 0)
                changes[condition][label] = dict(
                    candidate=dict(double_count=0, pair_valid=PAIRS),
                    reference=dict(double_count=0, pair_valid=PAIRS),
                    double_delta=double_delta, pair_valid_delta=0)
        contrasts[name] = dict(
            T_tables={"clear": deepcopy(table), "noisy": deepcopy(table)},
            T_stats={"clear": contrast_table_stats(table),
                     "noisy": contrast_table_stats(table)},
            stepwise={}, changes=changes)
    condition_differences = {
        arm: dict(steps={}, continuous={}) for arm in ARMS}
    return dict(seed=seed, arms=arms, contrasts=contrasts,
                condition_differences=condition_differences)


def synthetic_checks():
    neutral = [[0, 0, 0], [0, 300, 0], [0, 0, 0]]
    ideal = [[100, 200, 0], [0, 0, 0], [0, 0, 0]]
    per = {str(seed): synthetic_seed(
        seed, b_table=ideal, c_table=neutral,
        b_vs_c_table=ideal, c_vs_b_table=neutral,
        beyond_delta=15) for seed in SEEDS}
    decision = decide(per)
    require(decision["primary_supported"]
            and decision["decision_label"] == "primary_supported"
            and decision["follow_up"] and decision["beyond_horizon_supported"]
            and decision["full_backprop_extra_supported"]
            and not decision["readout_unresolved"]
            and decision["training_permission"] is False,
            "synthetic primary reachability failed")
    # Boundary helpers used by public tests: +14/+15, +7/+8, V -3/-4.
    def table_with(d, common, v_c, v_r=300, t_r=100):
        # Build a valid 3x3 table with exact d of T and common net.
        # T_c = t_r + d; state distributions determined by T,V and table[0][1].
        t_c = t_r + d
        x = common + 1  # not used; construct directly where feasible
        return None
    return dict(
        kind="public_synthetic_not_model_result",
        primary_supported=decision["primary_supported"],
        decision_label=decision["decision_label"],
        follow_up=decision["follow_up"],
        beyond_horizon_supported=decision["beyond_horizon_supported"],
        full_backprop_extra_supported=decision["full_backprop_extra_supported"],
        readout_unresolved=decision["readout_unresolved"],
        training_permission=False,
    )


__all__ = [
    "VERSION", "ARMS", "SEEDS", "CONDITIONS", "SPEEDS", "HORIZON",
    "RADIUS_M", "BATCH", "PARITY_BATCH", "PARITY_TAIL", "NOISE_SEED",
    "NOISE_SCALE", "REJECT_KEYS", "MAIN_GAIN", "MAIN_COMMON_GAIN",
    "MAIN_VALID_DROP", "PROTECT_MAX_DROP", "HARM_THRESHOLD", "BEYOND_GAIN",
    "BEYOND_VALID_DROP", "MIN_SEEDS", "PAIRS", "ROWS", "READOUT_TOTAL",
    "RULES", "predict_arrays", "add_hits", "make_base", "baseline_metrics",
    "verify_baselines", "true_readout", "summarize_condition",
    "build_contrast", "harm_for_candidate", "decide", "parity_model",
    "parity_compare", "mechanism_stats", "score_arm_arrays",
    "build_seed_entry", "synthetic_seed", "synthetic_checks",
]
