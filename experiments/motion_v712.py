# SPDX-FileCopyrightText: 2026 ljm-233
# SPDX-License-Identifier: AGPL-3.0-only
"""V7.1.2 consecutive observation memory and content retrieval diagnostics."""
from time import perf_counter

import torch

from experiments import motion_v710 as old
from experiments.motion_v710 import v7, require
from experiments.observation_memory import Forecast, Ledger, Observation, Scope

RULES = dict(
    radius_m=.25,
    pairs=300,
    max_age=50,
    lengths=(2, 4, 6),
    query_noise=.06,
    exp1_min_double_h2=.90,
    exp1_min_gain=.20,
    exp1_min_coverage=.99,
    exp2_min_recall=.90,
    exp2_min_gain=.05,
    exp2_min_coverage=.95,
    min_seeds=4,
    horizon=2,
    sequence_frames=2,
)
CENTERS = ((37, 10), (10, 27), (27, 54))
EXP1_GROUPS = ("A", "B", "C", "D", "E", "F")
EXP2_MODES = ("latest", "sse", "sequence")
GRAY = bytes([127]) * 4096


def _paths():
    paths = [p for center in CENTERS for p in v7.data.family(*center)]
    require(len(paths) == 600, "expected three public families")
    require(len(paths) % 2 == 0, "unpaired family")
    for l, r in zip(paths[::2], paths[1::2], strict=True):
        require(l[4] == r[4] and l[3] == r[5] and l[5] == r[3] and l[3] != r[3],
                "wrong opposite pair")
    return paths


def _history_points(path):
    vx, vy = path[4][0] - path[3][0], path[4][1] - path[3][1]
    return ((path[4][0] - 5*vx, path[4][1] - 5*vy), *path[:5])


def _frames(points):
    return v7.v1.images(tuple(q) for q in points).reshape(-1, 6, 1, 64, 64)


def _frame_bytes(frame):
    return bytes((frame*255).round().clamp(0, 255).byte().flatten().tolist())


def _obs_frame(obs):
    return torch.frombuffer(bytearray(obs.pixels), dtype=torch.uint8).reshape(1, 64, 64).float() / 255


def _stack_obs(rows):
    return torch.stack([_obs_frame(o) for o in rows], 0)


def _base(noisy, limit=None):
    paths = _paths()
    n = len(paths) if limit is None else limit
    require(isinstance(n, int) and n > 0 and n % 2 == 0 and n <= len(paths), "invalid limit")
    cache = {}
    def history(idx):
        if idx not in cache:
            pts = _history_points(paths[idx])
            cache[idx] = _frames(pts)[0]
        return cache[idx]
    clean_current = torch.stack([history(i)[5] for i in range(n)], 0)
    if noisy:
        gen = torch.Generator().manual_seed(712)
        noise = torch.rand((n//2, 1, 64, 64), generator=gen).repeat_interleave(2, 0)*RULES["query_noise"]
        current = old.camera(clean_current, noise)
    else:
        current = clean_current.clone()
    current_bytes = [_frame_bytes(current[i]) for i in range(n)]
    return dict(paths=paths, n=n, history=history, current=current,
                current_bytes=current_bytes,
                target1=torch.tensor([paths[i][5] for i in range(n)], dtype=torch.double)/2,
                target2=torch.tensor([paths[i][6] for i in range(n)], dtype=torch.double)/2,
                center=torch.tensor([paths[i][4] for i in range(n)], dtype=torch.double)/2,
                speed=torch.tensor([sum(abs(paths[i][4][j]-paths[i][3][j]) for j in (0, 1))
                                    for i in range(n)], dtype=torch.double)/2)


def audit():
    paths = _paths()
    reserved = {v7.base.frame_hash(q) for center in (*v7.data.ANCHORS, v7.data.FIXTURE)
                for path in v7.data.family(*center) for q in path}
    seen = set()
    points = set()
    for path in paths:
        hist = _history_points(path)
        require(len(hist) == 6, "wrong history")
        pts = [*hist, path[5], path[6]]
        require(all(2 <= a <= 126 and 2 <= b <= 126 for a, b in pts), "contact or bounds")
        for q in pts:
            points.add(q)
            seen.add(v7.base.frame_hash(q))
    require(not seen & reserved, "V7.0 clean overlap")
    require(len(seen) == len(points), "quantization collision")
    ordered = sorted(points)
    pixels = v7.v1.pixel_position(v7.v1.images(ordered))
    require(torch.equal(pixels, torch.tensor(ordered, dtype=torch.float64)/2), "pixel offset")
    return dict(centers_m=[list(c) for c in CENTERS], windows=len(paths), pairs=len(paths)//2,
                unique_histories=len({tuple(_history_points(p)) for p in paths}),
                distinct_frames=len(seen), v7_clean_overlap=0, pixel_max_error_m=0.)


def _recall(ledger, scope, length, mode="content", sequence_frames=2):
    start = perf_counter()
    got = ledger.recall_window(scope, 1, length, mode=("content" if mode == "sse" else mode),
                               max_age=RULES["max_age"], sequence_frames=sequence_frames)
    return got, perf_counter()-start


def fixture1(noisy, limit=None):
    b = _base(noisy, limit)
    n, history = b["n"], b["history"]
    got = {k: [] for k in ("A", "B", "C", "D", "E", "F")}
    recall_ok = {k: torch.zeros(n, dtype=torch.bool) for k in ("A", "B", "C", "D", "F")}
    recall_ok["E"] = torch.ones(n, dtype=torch.bool)
    lookup = {k: 0. for k in ("A", "B", "C", "D", "E", "F")}
    calls = {k: 0 for k in ("A", "B", "C", "D", "E", "F")}
    for i in range(n):
        scope = Scope("clear", "public", "v712-exp1", str(i))
        ledger = Ledger()
        hb = [_frame_bytes(history(i)[j]) for j in range(6)]
        for j in range(6):
            ledger.append(scope, Observation(j-7, j-7, hb[j], True, 1))
        ledger.append(scope, Observation(-1, -1, hb[4], True, 2))
        ledger.append(scope, Observation(0, 0, b["current_bytes"][i], True, 2))
        ledger.append(scope, Observation(1, 1, GRAY, False, 2))
        q = b["current"][i]
        windows = {}
        for length in (2, 4, 6):
            window, dt = _recall(ledger, scope, length)
            require(window is not None and len(window) == length, "missing exp1 recall")
            require([o.time for o in window] == list(range(-2-length+1, -1)), "wrong timeline")
            want = hb[6-length:6]
            ok = all(a.pixels == w for a, w in zip(window, want, strict=True))
            windows[length] = (window, ok)
            if length == 2:
                lookup["A"] += dt; lookup["D"] += dt
                calls["A"] += 1; calls["D"] += 1
            elif length == 4:
                lookup["B"] += dt; calls["B"] += 1
            else:
                lookup["C"] += dt; lookup["F"] += dt
                calls["C"] += 1; calls["F"] += 1
        (o2, ok2), (o4, ok4), (o6, ok6) = windows[2], windows[4], windows[6]
        # Current q replaces the old clip's last frame; no duplicate encoding.
        qframe = _obs_frame(Observation(0, 0, b["current_bytes"][i], True, 2))
        old2 = _stack_obs(o2)
        old4 = _stack_obs(o4)
        old6 = _stack_obs(o6)
        seqs = dict(
            A=torch.stack((old2[0], qframe), 0),
            B=torch.cat((old4[:3], qframe[None]), 0),
            C=torch.cat((old6[:5], qframe[None]), 0),
            D=torch.stack((old2[0], old2[1], old2[0], old2[1], old2[0], qframe), 0),
            F=torch.stack((old6[3], old6[2], old6[1], old6[0], old6[4], qframe), 0),
            E=torch.cat((history(i)[:5], qframe[None]), 0),
        )
        for key, seq in seqs.items():
            got[key].append(seq)
        recall_ok["A"][i] = ok2
        recall_ok["B"][i] = ok4
        recall_ok["C"][i] = ok6
        recall_ok["D"][i] = ok2
        recall_ok["F"][i] = ok6
    groups = {k: torch.stack(v, 0) for k, v in got.items()}
    return dict(groups=groups, target1=b["target1"], target2=b["target2"], center=b["center"],
                speed=b["speed"], slow=b["speed"] == .5, recall_ok=recall_ok,
                lookup_s=lookup, lookup_calls=calls,
                storage=dict(observations_per_episode=9, raw_bytes_per_episode=9*4096,
                             total_raw_bytes=9*4096*n),
                audit=dict(n=n, pairs=n//2, groups={k: list(v.shape[1:]) for k, v in groups.items()}))


def _candidate_map(paths):
    by = {}
    for idx, path in enumerate(paths):
        vel = (path[4][0]-path[3][0], path[4][1]-path[3][1])
        by[(idx//200, path[4], vel)] = idx
    return by


def _other_mag(vel):
    return tuple(0 if v == 0 else (2*v if abs(v) == 1 else v//2) for v in vel)


def fixture2(noisy, limit=None):
    b = _base(noisy, limit)
    paths = b["paths"]
    n = b["n"]
    by = _candidate_map(paths)
    cache_bytes = {}
    cache_frames = {}
    def hist_tensor(idx):
        if idx not in cache_frames:
            cache_frames[idx] = _frames(_history_points(paths[idx]))[0]
        return cache_frames[idx]
    def hist_bytes(idx):
        if idx not in cache_bytes:
            cache_bytes[idx] = [_frame_bytes(hist_tensor(idx)[j]) for j in range(6)]
        return cache_bytes[idx]
    got = {k: [] for k in (*EXP2_MODES, "oracle")}
    recall_ok = {k: torch.zeros(n, dtype=torch.bool) for k in (*EXP2_MODES, "oracle")}
    recall_ok["oracle"][:] = True
    lookup = {k: 0. for k in (*EXP2_MODES, "oracle")}
    calls = {k: 0 for k in (*EXP2_MODES, "oracle")}
    correct_ranks = [0, 0, 0]
    correct_rank_pairs = [0, 0, 0]
    kinds = ("correct", "direction", "speed", "irrelevant", "expired")
    order_counts = {kind: [0]*5 for kind in kinds}
    for i in range(n):
        path = paths[i]
        ci = i // 200
        vel = (path[4][0]-path[3][0], path[4][1]-path[3][1])
        dir_idx = by[(ci, path[4], (-vel[1], vel[0]))]
        speed_idx = by[(ci, path[4], _other_mag(vel))]
        other_center = (ci + 1) % 3
        irr_idx = other_center*200 + ((i*7 + 11) % 200)
        exp_idx = i ^ 1
        ends = (-14, -26, -38)
        rank = (i // 2) % 3
        correct_ranks[rank] += 1
        if i % 2 == 0:
            correct_rank_pairs[rank] += 1
        correct_end = ends[rank]
        rest = [e for e in ends if e != correct_end]
        dir_end, speed_end = rest[0], rest[1]
        # Entries are inserted in a rotating order; times are balanced separately.
        entries = [
            ("correct", i, correct_end, 1),
            ("direction", dir_idx, dir_end, 2),
            ("speed", speed_idx, speed_end, 3),
            ("irrelevant", irr_idx, -2, 4),
            ("expired", exp_idx, -100, 5),
        ]
        entries = entries[i % 5:] + entries[:i % 5]
        for slot, (kind, cand_idx, end, visit) in enumerate(entries):
            order_counts[kind][slot] += 1
        scope = Scope("clear", "public", "v712-exp2", str(i))
        ledger = Ledger()
        for kind, cand_idx, end, visit in entries:
            cb = hist_bytes(cand_idx)
            for j in range(6):
                ledger.append(scope, Observation(end-5+j, end-5+j, cb[j], True, visit))
        prev = hist_tensor(i)[4]
        ledger.append(scope, Observation(-1, -1, _frame_bytes(prev), True, 9))
        ledger.append(scope, Observation(0, 0, b["current_bytes"][i], True, 9))
        ledger.append(scope, Observation(1, 1, GRAY, False, 9))
        qframe = _obs_frame(Observation(0, 0, b["current_bytes"][i], True, 9))
        oracle = torch.cat((hist_tensor(i)[:5], qframe[None]), 0)
        got["oracle"].append(oracle)
        for mode in EXP2_MODES:
            window, dt = _recall(ledger, scope, 6, mode=mode,
                                 sequence_frames=RULES["sequence_frames"])
            require(window is not None, "missing exp2 recall")
            require(all(o.received <= 1 and o.visible for o in window), "bad recall source")
            require(all(o.time > -100 for o in window), "expired recall")
            lookup[mode] += dt; calls[mode] += 1
            ok = all(a.pixels == w for a, w in zip(window, hist_bytes(i), strict=True))
            recall_ok[mode][i] = ok
            got[mode].append(torch.cat((_stack_obs(window)[:5], qframe[None]), 0))
    prev_current = torch.stack([hist_tensor(i)[4] for i in range(n)], 0)
    pos_prev = v7.v1.pixel_position((prev_current > .5).float()).double()
    pos_cur = v7.v1.pixel_position((b["current"] > .5).float()).double()
    pixel_cv = (2*pos_cur - pos_prev, 3*pos_cur - 2*pos_prev)
    groups = {k: torch.stack(v, 0) for k, v in got.items()}
    return dict(groups=groups, target1=b["target1"], target2=b["target2"], center=b["center"],
                speed=b["speed"], slow=b["speed"] == .5, recall_ok=recall_ok,
                pixel_cv=pixel_cv, lookup_s=lookup, lookup_calls=calls,
                storage=dict(observations_per_episode=33, raw_bytes_per_episode=33*4096,
                             total_raw_bytes=33*4096*n),
                audit=dict(n=n, pairs=n//2, correct_ranks=correct_ranks,
                           correct_rank_pairs=correct_rank_pairs,
                           slot_order_balance=order_counts, groups={k: list(v.shape[1:]) for k, v in groups.items()}))


def fixture_ambiguous(noisy=True, limit=None):
    b = _base(noisy, limit)
    paths, n = b["paths"], b["n"]
    cache_bytes = {}
    cache_frames = {}
    def hist_tensor(idx):
        if idx not in cache_frames:
            cache_frames[idx] = _frames(_history_points(paths[idx]))[0]
        return cache_frames[idx]
    def hist_bytes(idx):
        if idx not in cache_bytes:
            cache_bytes[idx] = [_frame_bytes(hist_tensor(idx)[j]) for j in range(6)]
        return cache_bytes[idx]
    got = {k: [] for k in EXP2_MODES}
    recall_ok = {k: torch.zeros(n, dtype=torch.bool) for k in EXP2_MODES}
    lookup = {k: 0. for k in EXP2_MODES}
    calls = {k: 0 for k in EXP2_MODES}
    pair_checks = 0
    for pair in range(n//2):
        i, j = 2*pair, 2*pair + 1
        late, early = i, j
        entries = [("late", late, -2, 1), ("early", early, -14, 2)]
        if pair % 2:
            entries = entries[::-1]
        require(hist_bytes(late)[5] == hist_bytes(early)[5], "ambiguous endpoints differ")
        require(b["current_bytes"][i] == b["current_bytes"][j], "ambiguous current differs")
        ledger_signatures = {}
        for row in (i, j):
            scope = Scope("clear", "public", "v712-ambiguous", str(row))
            ledger = Ledger()
            for kind, cand_idx, end, visit in entries:
                for step in range(6):
                    ledger.append(scope, Observation(end-5+step, end-5+step, hist_bytes(cand_idx)[step], True, visit))
            ledger.append(scope, Observation(0, 0, b["current_bytes"][row], True, 9))
            ledger.append(scope, Observation(1, 1, GRAY, False, 9))
            ledger_signatures[row] = tuple(
                (o.time, o.received, o.visible, o.visit, o.pixels)
                for o in ledger._camera[scope].values())
            qframe = _obs_frame(Observation(0, 0, b["current_bytes"][row], True, 9))
            for mode in EXP2_MODES:
                window, dt = _recall(ledger, scope, 6, mode=mode,
                                     sequence_frames=RULES["sequence_frames"])
                require(window is not None, "missing ambiguous recall")
                lookup[mode] += dt; calls[mode] += 1
                ok = all(a.pixels == w for a, w in zip(window, hist_bytes(row), strict=True))
                recall_ok[mode][row] = ok
                got[mode].append(torch.cat((_stack_obs(window)[:5], qframe[None]), 0))
        # Candidate content, time, insertion order and current input are identical within a pair.
        require(ledger_signatures[i] == ledger_signatures[j], "ambiguous ledger differs")
        pair_checks += 1
    groups = {k: torch.stack(v, 0) for k, v in got.items()}
    return dict(groups=groups, target1=b["target1"], target2=b["target2"], center=b["center"],
                speed=b["speed"], slow=b["speed"] == .5, recall_ok=recall_ok,
                lookup_s=lookup, lookup_calls=calls,
                storage=dict(observations_per_episode=14, raw_bytes_per_episode=14*4096,
                             total_raw_bytes=14*4096*n),
                audit=dict(n=n, pairs=n//2, pair_checks=pair_checks,
                           pair_identical=True, theoretical_ceiling_recall=.5,
                           theoretical_ceiling_double_h2=0., identical_last_frame=True,
                           groups={k: list(v.shape[1:]) for k, v in groups.items()}))


def rollout(model, sequence):
    require(sequence.ndim == 5 and sequence.shape[2:] == (1, 64, 64), "bad sequence")
    z = model.encode_frame(sequence[:, -1])
    h = z.new_zeros(len(z), model.hidden_channels, model.FEATURE_SIDE, model.FEATURE_SIDE)
    for frame in sequence[:, :-1].unbind(1):
        h = model._update(model.encode_frame(frame), h, None)
    first = old.advance(model, z, h)
    second = old.advance(model, first.forecast, first.memory)
    return first, second


def _rms(diff):
    return diff.double().square().flatten(1).mean(1).sqrt()


def _direction_stride(xy, center, target, valid):
    delta = target - center
    length = delta.norm(dim=1)
    unit = delta / length[:, None]
    disp = xy - center
    forward = (disp*unit).sum(1)
    side = (disp*unit.flip(1)).sum(1).abs()
    direction = (forward > side) & valid
    stride = torch.where(valid, forward/length, torch.full_like(forward, float("nan")))
    return direction, stride


def _block(xy1, xy2, case, mask, state_dev, recall_ok):
    n = len(case["center"])
    pairs = mask[::2]
    valid1 = torch.isfinite(xy1).all(1)
    valid2 = torch.isfinite(xy2).all(1)
    hit1 = old.hit(xy1, case["target1"])
    hit2 = old.hit(xy2, case["target2"])
    double1 = hit1[::2] & hit1[1::2]
    double2 = hit2[::2] & hit2[1::2]
    dir1, stride1 = _direction_stride(xy1, case["center"], case["target1"], valid1)
    dir2, stride2 = _direction_stride(xy2, case["center"], case["target2"], valid2)
    valid_step = valid1 & valid2
    step_truth = case["target2"] - case["target1"]
    step_len = step_truth.norm(dim=1)
    step_unit = step_truth / step_len[:, None]
    step_pred = xy2 - xy1
    step_forward = (step_pred*step_unit).sum(1)
    step_side = (step_pred*step_unit.flip(1)).sum(1).abs()
    step_dir = (step_forward > step_side) & valid_step
    step_stride = torch.where(valid_step, step_forward/step_len,
                              torch.full_like(step_forward, float("nan")))
    rows = int(mask.sum())
    npairs = int(pairs.sum())
    def rate(num, den):
        return float(num)/den if den else None
    def mean_valid(values):
        vals = values[mask & torch.isfinite(values)]
        return float(vals.mean()) if len(vals) else None
    rec = None if recall_ok is None else int((recall_ok & mask).sum())
    return dict(
        n=rows, n_pairs=npairs,
        coverage=rate(int((valid2 & mask).sum()), rows),
        hits_h1=int((hit1 & mask).sum()), hit_rate_h1=rate(int((hit1 & mask).sum()), rows),
        double_h1=int((double1 & pairs).sum()), double_rate_h1=rate(int((double1 & pairs).sum()), npairs),
        hits_h2=int((hit2 & mask).sum()), hit_rate_h2=rate(int((hit2 & mask).sum()), rows),
        double_h2=int((double2 & pairs).sum()), double_rate_h2=rate(int((double2 & pairs).sum()), npairs),
        direction_h1=rate(int((dir1 & mask).sum()), rows),
        direction_h2=rate(int((dir2 & mask).sum()), rows),
        stride_h1=mean_valid(stride1), stride_h2=mean_valid(stride2),
        step_valid_endpoints=int((valid_step & mask).sum()),
        step_direction=rate(int((step_dir & mask).sum()), int((valid_step & mask).sum())),
        step_stride=mean_valid(step_stride),
        state_deviation=float(state_dev[mask].mean()) if state_dev is not None and rows else None,
        recall_correct=rec,
        recall_correct_rate=rate(rec or 0, rows) if recall_ok is not None else None,
        recall_correct_but_miss_h2=(int((recall_ok & mask & ~hit2).sum()) if recall_ok is not None else None),
    )


def summarize(case, xys1, xys2, state_devs, lookup=None):
    n = len(case["center"])
    mask = torch.ones(n, dtype=torch.bool)
    slow = case["slow"]
    result = {}
    for key in xys1:
        recall_ok = case["recall_ok"].get(key)
        block = _block(xys1[key], xys2[key], case, mask, state_devs.get(key), recall_ok)
        block["by_speed"] = dict(
            slow=_block(xys1[key], xys2[key], case, slow, state_devs.get(key), recall_ok),
            fast=_block(xys1[key], xys2[key], case, ~slow, state_devs.get(key), recall_ok))
        block["by_speed"]["slow"]["speed_m_s"] = .5
        block["by_speed"]["fast"]["speed_m_s"] = 1.
        block["lookup_s_total"] = None if lookup is None else lookup.get(key)
        block["lookup_calls"] = None if lookup is None else None
        result[key] = block
    return result


@torch.inference_mode()
def evaluate_groups(model, probe, case, keys, reference_key=None):
    require(not model.training and not any(p.requires_grad for p in model.parameters()), "unfrozen")
    energy = v7.prior.score.template_energy(probe)
    xys1 = {k: [] for k in keys}
    xys2 = {k: [] for k in keys}
    states = {k: [] for k in keys}
    n = len(case["center"])
    for i in range(0, n, 24):
        sl = slice(i, i+24)
        for key in keys:
            first, second = rollout(model, case["groups"][key][sl])
            xys1[key].append(old.decode(probe, energy, first.forecast))
            xys2[key].append(old.decode(probe, energy, second.forecast))
            states[key].append(first.memory)
    xys1 = {k: torch.cat(v, 0) for k, v in xys1.items()}
    xys2 = {k: torch.cat(v, 0) for k, v in xys2.items()}
    states = {k: torch.cat(v, 0) for k, v in states.items()}
    ref = states[reference_key] if reference_key else None
    devs = {k: (_rms(states[k]-ref) if ref is not None else torch.zeros(n)) for k in keys}
    summary = summarize(case, xys1, xys2, devs, lookup=case["lookup_s"])
    for key in keys:
        if summary[key]["lookup_s_total"] is not None:
            calls = case["lookup_calls"].get(key, 0)
            summary[key]["lookup_calls"] = calls
            summary[key]["lookup_s_per_call"] = (summary[key]["lookup_s_total"]/calls
                                                 if calls else None)
    return summary


def evaluate1(model, probe, noisy=False, limit=None):
    case = fixture1(noisy, limit)
    summary = evaluate_groups(model, probe, case, EXP1_GROUPS, reference_key="E")
    return dict(groups=summary, storage=case["storage"], audit=case["audit"])


def _pixel_cv_summary(case):
    xy1, xy2 = case["pixel_cv"]
    n = len(case["center"])
    mask = torch.ones(n, dtype=torch.bool)
    slow = case["slow"]
    ref = _block(xy1, xy2, case, mask, None, None)
    ref["by_speed"] = dict(slow=_block(xy1, xy2, case, slow, None, None),
                           fast=_block(xy1, xy2, case, ~slow, None, None))
    ref["by_speed"]["slow"]["speed_m_s"] = .5
    ref["by_speed"]["fast"]["speed_m_s"] = 1.
    ref.update(lookup_s_total=None, lookup_calls=None, lookup_s_per_call=None)
    return ref


def evaluate2_case(model, probe, case):
    summary = evaluate_groups(model, probe, case, (*EXP2_MODES, "oracle"), reference_key="oracle")
    summary["pixel_cv"] = _pixel_cv_summary(case)
    return summary


def evaluate2(model, probe, noisy=False, limit=None):
    case = fixture2(noisy, limit)
    summary = evaluate2_case(model, probe, case)
    return dict(groups=summary, storage=case["storage"], audit=case["audit"])


def assert_ambiguous(summary):
    groups = summary["groups"] if "groups" in summary else summary
    for mode in EXP2_MODES:
        g = groups[mode]
        require((g["recall_correct_rate"] or 0.) <= .5, "ambiguous recall above ceiling")
        require(g["double_h2"] == 0, "ambiguous H2 double hit")
    return True


def evaluate_ambiguous(model, probe, noisy=True, limit=None):
    case = fixture_ambiguous(noisy, limit)
    summary = evaluate_groups(model, probe, case, EXP2_MODES, reference_key=None)
    result = dict(groups=summary, storage=case["storage"], audit=case["audit"])
    assert_ambiguous(result)
    return result


def assess1(cases):
    require(set(cases) == {"clean", "noise"}, "incomplete conditions")
    result = {}
    for name, row in cases.items():
        g = row["groups"]
        c = g["C"]
        checks = dict(
            c_double_h2=(c["double_rate_h2"] or 0.) >= RULES["exp1_min_double_h2"],
            c_vs_a=((c["double_rate_h2"] or 0.) - (g["A"]["double_rate_h2"] or 0.)) >= RULES["exp1_min_gain"],
            c_vs_d=((c["double_rate_h2"] or 0.) - (g["D"]["double_rate_h2"] or 0.)) >= RULES["exp1_min_gain"],
            c_coverage=(c["coverage"] or 0.) >= RULES["exp1_min_coverage"],
        )
        result[name] = dict(checks=checks, supports=all(checks.values()))
    return result


def assess2(cases):
    require(set(cases) == {"clean", "noise"}, "incomplete conditions")
    result = {}
    for name, row in cases.items():
        g = row["groups"]
        s = g["sequence"]
        checks = dict(
            sequence_recall=(s["recall_correct_rate"] or 0.) >= RULES["exp2_min_recall"],
            sequence_vs_latest=((s["double_rate_h2"] or 0.) - (g["latest"]["double_rate_h2"] or 0.)) >= RULES["exp2_min_gain"],
            sequence_vs_sse=((s["double_rate_h2"] or 0.) - (g["sse"]["double_rate_h2"] or 0.)) >= RULES["exp2_min_gain"],
            sequence_coverage=(s["coverage"] or 0.) >= RULES["exp2_min_coverage"],
        )
        result[name] = dict(checks=checks, supports=all(checks.values()))
    return result


def screen(rows, field):
    require([r["seed"] for r in rows] == list(range(1, 6)), "seed inventory")
    good = [r["seed"] for r in rows if r[field]]
    return dict(support=len(good), supporting_seeds=good,
                follow_up=len(good) >= RULES["min_seeds"])
