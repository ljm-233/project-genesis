# SPDX-FileCopyrightText: 2026 ljm-233
# SPDX-License-Identifier: AGPL-3.0-only
"""V7.1.3 memory necessity across known missing frames with frozen V7 Clear models."""
from time import perf_counter

import torch

from experiments import motion_v710 as old
from experiments.motion_v710 import v7, require
from experiments.observation_memory import Ledger, Observation, Scope

RULES = dict(
    radius_m=.25,
    pairs=300,
    gaps=(2, 4, 6),
    primary_gap=2,
    early_frames=6,
    max_age=50,
    query_noise=.06,
    min_h1_double=.80,
    min_h2_double=.70,
    min_coverage=.95,
    min_gain=.30,
    min_seeds=4,
    horizon_extra=2,
)
CENTERS = ((37, 10), (10, 27), (27, 54))
PAIR_VELS = (((2, 0), (-1, 0)), ((-2, 0), (1, 0)), ((0, 2), (0, -1)), ((0, -2), (0, 1)))
GROUPS = ("R", "S", "M2", "M4", "M6", "O", "E", "W_wrong", "W_reverse",
          "X_static", "X_cv", "X_analytic")
MODEL_GROUPS = ("R", "S", "M2", "M4", "M6", "O", "E", "W_wrong", "W_reverse")
FIXED_GROUPS = ("X_static", "X_cv", "X_analytic")
RECALL_GROUPS = ("M2", "M4", "M6")
GRAY = bytes([127]) * 4096


def _pairs():
    out = []
    for center in CENTERS:
        paths = list(v7.data.family(*center))
        by = {(p[4], (p[4][0]-p[3][0], p[4][1]-p[3][1])): p for p in paths}
        for p4 in sorted({p[4] for p in paths}):
            for v1, v2 in PAIR_VELS:
                out.extend((by[(p4, v1)], by[(p4, v2)]))
    require(len(out) == 600 and len({tuple(p) for p in out}) == 600, "wrong geometry inventory")
    return out


def _history(path):
    vx, vy = path[4][0]-path[3][0], path[4][1]-path[3][1]
    return ((path[4][0]-5*vx, path[4][1]-5*vy), *path[:5])


def _frame_bytes(frame):
    return bytes((frame*255).round().clamp(0, 255).byte().flatten().tolist())


def _obs_frame(obs):
    return torch.frombuffer(bytearray(obs.pixels), dtype=torch.uint8).reshape(1, 64, 64).float() / 255


def _stack_obs(rows):
    return torch.stack([_obs_frame(o) for o in rows], 0)


def _point_distance(a, b):
    return ((a[0]-b[0])**2 + (a[1]-b[1])**2)**.5 / 2


def audit():
    paths = _pairs()
    reserved = {v7.base.frame_hash(q) for center in (*v7.data.ANCHORS, v7.data.FIXTURE)
                for path in v7.data.family(*center) for q in path}
    seen, points, histories = set(), set(), set()
    for path in paths:
        hist = _history(path)
        histories.add(tuple(hist))
        require(len(path) >= 14, "short parent")
        for gap in RULES["gaps"]:
            pts = [*hist, path[gap+5], path[gap+6]]
            require(all(2 <= a <= 126 and 2 <= b <= 126 for a, b in pts), "contact or bounds")
        for q in hist:
            points.add(q)
            seen.add(v7.base.frame_hash(q))
        require(all(2 <= a <= 126 and 2 <= b <= 126 for a, b in path[:13]), "target bounds")
    require(not seen & reserved, "V7.0 clean overlap")
    require(len(seen) == len(points) == 675, "frame inventory")
    require(len(histories) == 600, "duplicate early history")
    min_dist = {}
    for gap in RULES["gaps"]:
        limits = []
        for a, b in zip(paths[::2], paths[1::2], strict=True):
            require(a[4] == b[4], "pair last visible frame differs")
            require(_history(a) != _history(b), "pair early history identical")
            limits.append(min(_point_distance(a[gap+5], b[gap+5]),
                              _point_distance(a[gap+6], b[gap+6])))
        require(min(limits) >= 4., "pair target distance below 4 m")
        min_dist[str(gap)] = min(limits)
    return dict(centers_m=[list(c) for c in CENTERS], pairs=300, windows=600,
                unique_histories=600, distinct_frames=len(seen), input_overlap=0,
                recent_identical=True, min_target_distance_m=min_dist)


def _analytic_targets(paths, gap):
    initial = torch.tensor([p[0] for p in paths], dtype=torch.double)/2
    v0 = torch.tensor([(p[1][0]-p[0][0], p[1][1]-p[0][1]) for p in paths],
                       dtype=torch.double)/2
    return initial + (gap+5)*v0, initial + (gap+6)*v0


def _base(gap, noisy, limit=None):
    require(gap in RULES["gaps"], "unsupported gap")
    all_paths = _pairs()
    n = len(all_paths) if limit is None else limit
    require(isinstance(n, int) and n > 0 and n % 2 == 0 and n <= len(all_paths), "invalid limit")
    paths = all_paths[:n]
    all_points = [q for p in paths for q in _history(p)]
    clean = v7.v1.images(all_points).reshape(n, 6, 1, 64, 64)
    observed = clean.clone()
    if noisy:
        gen = torch.Generator().manual_seed(713+gap)
        noise = torch.rand((n//2, 1, 64, 64), generator=gen).repeat_interleave(2, 0)*RULES["query_noise"]
        observed[:, 5] = old.camera(clean[:, 5], noise)
    center = torch.tensor([p[4] for p in paths], dtype=torch.double)/2
    velocity = torch.tensor([(p[4][0]-p[3][0], p[4][1]-p[3][1]) for p in paths],
                            dtype=torch.double)/2
    target1 = center + (gap+1)*velocity
    target2 = center + (gap+2)*velocity
    analytic1, analytic2 = _analytic_targets(paths, gap)
    speed = velocity.norm(dim=1)
    return dict(paths=paths, n=n, clean=clean, observed=observed, center=center,
                velocity=velocity, target1=target1, target2=target2,
                analytic1=analytic1, analytic2=analytic2, speed=speed,
                slow=speed == .5,
                observed_bytes=[[_frame_bytes(observed[i, j]) for j in range(6)] for i in range(n)])


def fixture(gap, noisy, limit=None):
    b = _base(gap, noisy, limit)
    n, observed, clean = b["n"], b["observed"], b["clean"]
    got = {k: [] for k in MODEL_GROUPS if k not in ("R", "E")}
    recall_ok = {k: torch.zeros(n, dtype=torch.bool) for k in RECALL_GROUPS}
    lookup = {k: 0. for k in RECALL_GROUPS}
    calls = {k: 0 for k in RECALL_GROUPS}
    for i in range(n):
        scope = Scope("clear", "public", "v713", str(i))
        ledger = Ledger()
        ob = b["observed_bytes"][i]
        for j in range(6):
            ledger.append(scope, Observation(j-5, j-5, ob[j], True, 1))
        for t in range(1, gap+1):
            ledger.append(scope, Observation(t, t, GRAY, False, 1))
        windows = {}
        for length in (2, 4, 6):
            start = perf_counter()
            window = ledger.recall_visible_before_gap(scope, gap, gap, length,
                                                      max_age=RULES["max_age"])
            dt = perf_counter()-start
            require(window is not None and len(window) == length, "missing early recall")
            require([o.time for o in window] == list(range(-length+1, 1)), "wrong early timeline")
            want = ob[6-length:6]
            ok = all(a.pixels == w for a, w in zip(window, want, strict=True))
            windows[length] = (window, ok)
            key = f"M{length}"
            recall_ok[key][i] = ok
            lookup[key] += dt; calls[key] += 1
        partner = i ^ 1
        got["M2"].append(_stack_obs(windows[2][0]))
        got["M4"].append(_stack_obs(windows[4][0]))
        got["M6"].append(_stack_obs(windows[6][0]))
        got["S"].append(observed[i])
        got["O"].append(clean[i])
        got["W_wrong"].append(observed[partner])
        got["W_reverse"].append(torch.flip(observed[i], (0,)))
    groups = {k: torch.stack(v, 0) for k, v in got.items()}
    m6_s_equal = torch.equal(groups["M6"], groups["S"])
    m6_o_equal = torch.equal(groups["M6"], groups["O"])
    require(m6_s_equal, "recalled six differs from streamed six")
    if not noisy:
        require(m6_o_equal, "clean simulator six differs")
    pos_prev = v7.v1.pixel_position((observed[:, 4] > .5).float()).double()
    pos_cur = v7.v1.pixel_position((observed[:, 5] > .5).float()).double()
    delta = pos_cur-pos_prev
    fixed = dict(
        X_static=(b["center"].clone(), b["center"].clone()),
        X_cv=(pos_cur+(gap+1)*delta, pos_cur+(gap+2)*delta),
        X_analytic=(b["analytic1"].clone(), b["analytic2"].clone()),
    )
    return dict(groups=groups, target1=b["target1"], target2=b["target2"], center=b["center"],
                speed=b["speed"], slow=b["slow"], recall_ok=recall_ok, fixed=fixed,
                lookup_s=lookup, lookup_calls=calls, gap=gap, noisy=noisy,
                storage=dict(observations_per_episode=6+gap,
                             raw_bytes_per_episode=(6+gap)*4096,
                             total_raw_bytes=(6+gap)*4096*n),
                audit=dict(gap=gap, noisy=noisy, n=n, pairs=n//2,
                           m6_s_equal=m6_s_equal, m6_o_equal=m6_o_equal,
                           recall_counts={k: int(v.sum()) for k, v in recall_ok.items()},
                           recent_identical=True, groups={k: list(v.shape[1:]) for k, v in groups.items()}))


def rollout_sequence(model, sequence, gap):
    z = model.encode_frame(sequence[:, -1])
    h = z.new_zeros(len(z), model.hidden_channels, model.FEATURE_SIDE, model.FEATURE_SIDE)
    for frame in sequence[:, :-1].unbind(1):
        h = model._update(model.encode_frame(frame), h, None)
    forecasts, memories = [], []
    for _ in range(gap+2):
        branch = old.advance(model, z, h)
        forecasts.append(branch.forecast)
        memories.append(branch.memory)
        z, h = branch.forecast, branch.memory
    return forecasts[gap], forecasts[gap+1], memories[gap]


def rollout_zero(model, count, gap):
    z = torch.zeros(count, model.latent_channels, model.FEATURE_SIDE, model.FEATURE_SIDE,
                    dtype=torch.float32)
    h = torch.zeros(count, model.hidden_channels, model.FEATURE_SIDE, model.FEATURE_SIDE,
                    dtype=torch.float32)
    forecasts = []
    for _ in range(gap+2):
        branch = old.advance(model, z, h)
        forecasts.append(branch.forecast)
        z, h = branch.forecast, branch.memory
    return forecasts[gap], forecasts[gap+1]


def _direction_stride(xy, center, target, valid):
    delta = target-center
    length = delta.norm(dim=1)
    unit = delta/length[:, None]
    disp = xy-center
    forward = (disp*unit).sum(1)
    side = (disp*unit.flip(1)).sum(1).abs()
    return (forward > side) & valid, torch.where(valid, forward/length,
                                                 torch.full_like(forward, float("nan")))


def _block(xy1, xy2, case, mask, recall_ok):
    valid1 = torch.isfinite(xy1).all(1)
    valid2 = torch.isfinite(xy2).all(1)
    hit1 = old.hit(xy1, case["target1"])
    hit2 = old.hit(xy2, case["target2"])
    double1 = hit1[::2] & hit1[1::2]
    double2 = hit2[::2] & hit2[1::2]
    dir1, stride1 = _direction_stride(xy1, case["center"], case["target1"], valid1)
    dir2, stride2 = _direction_stride(xy2, case["center"], case["target2"], valid2)
    rows = int(mask.sum())
    pairs = int(mask[::2].sum())
    def rate(num, den):
        return float(num)/den if den else None
    def mean_valid(values):
        vals = values[mask & torch.isfinite(values)]
        return float(vals.mean()) if len(vals) else None
    rec = None if recall_ok is None else int((recall_ok & mask).sum())
    return dict(
        n=rows, n_pairs=pairs,
        coverage_h1=rate(int((valid1 & mask).sum()), rows),
        coverage_h2=rate(int((valid2 & mask).sum()), rows),
        hits_h1=int((hit1 & mask).sum()), hit_rate_h1=rate(int((hit1 & mask).sum()), rows),
        double_h1=int((double1 & mask[::2]).sum()),
        double_rate_h1=rate(int((double1 & mask[::2]).sum()), pairs),
        hits_h2=int((hit2 & mask).sum()), hit_rate_h2=rate(int((hit2 & mask).sum()), rows),
        double_h2=int((double2 & mask[::2]).sum()),
        double_rate_h2=rate(int((double2 & mask[::2]).sum()), pairs),
        direction_h1=rate(int((dir1 & mask).sum()), rows),
        direction_h2=rate(int((dir2 & mask).sum()), rows),
        stride_h1=mean_valid(stride1), stride_h2=mean_valid(stride2),
        recall_correct=rec,
        recall_correct_rate=rate(rec or 0, rows) if recall_ok is not None else None,
        recall_correct_but_miss_h1=(int((recall_ok & mask & ~hit1).sum())
                                    if recall_ok is not None else None),
        recall_correct_but_miss_h2=(int((recall_ok & mask & ~hit2).sum())
                                    if recall_ok is not None else None),
    )


def assert_zero_controls(summary):
    groups = summary["groups"] if "groups" in summary else summary
    for key in ("R", "E"):
        require(groups[key]["double_h1"] == 0 and groups[key]["double_h2"] == 0,
                "zero control double hit")
    return True


@torch.inference_mode()
def evaluate_case(model, probe, case):
    require(not model.training and not any(p.requires_grad for p in model.parameters()), "unfrozen")
    energy = v7.prior.score.template_energy(probe)
    gap = case["gap"]
    n = len(case["center"])
    xys1 = {k: [] for k in GROUPS}
    xys2 = {k: [] for k in GROUPS}
    for i in range(0, n, 24):
        sl = slice(i, i+24)
        count = min(24, n-i)
        for key in MODEL_GROUPS:
            if key in ("R", "E"):
                first, second = rollout_zero(model, count, gap)
            else:
                first, second, _ = rollout_sequence(model, case["groups"][key][sl], gap)
            xys1[key].append(old.decode(probe, energy, first))
            xys2[key].append(old.decode(probe, energy, second))
    for key in GROUPS:
        if key in FIXED_GROUPS:
            xy1, xy2 = case["fixed"][key]
            xys1[key], xys2[key] = xy1, xy2
        else:
            xys1[key] = torch.cat(xys1[key], 0)
            xys2[key] = torch.cat(xys2[key], 0)
    mask = torch.ones(n, dtype=torch.bool)
    summary = {}
    for key in GROUPS:
        rec = case["recall_ok"].get(key)
        block = _block(xys1[key], xys2[key], case, mask, rec)
        block["lookup_s_total"] = case["lookup_s"].get(key)
        block["lookup_calls"] = case["lookup_calls"].get(key)
        block["lookup_s_per_call"] = (block["lookup_s_total"]/block["lookup_calls"]
                                      if block["lookup_calls"] else None)
        summary[key] = block
    assert_zero_controls(summary)
    return dict(groups=summary, storage=case["storage"], audit=case["audit"],
                gap=gap, noisy=case["noisy"])


def assess(cases):
    require(set(cases) == {"clean", "noise"}, "incomplete conditions")
    out = {}
    for name, row in cases.items():
        g = row["groups"]
        m6, r, e = g["M6"], g["R"], g["E"]
        h2 = m6["double_rate_h2"] or 0.
        reverse_gain = h2 - (g["W_reverse"]["double_rate_h2"] or 0.)
        checks = dict(
            m6_h1_double=(m6["double_rate_h1"] or 0.) >= RULES["min_h1_double"],
            m6_h2_double=h2 >= RULES["min_h2_double"],
            coverage_h1=(m6["coverage_h1"] or 0.) >= RULES["min_coverage"],
            coverage_h2=(m6["coverage_h2"] or 0.) >= RULES["min_coverage"],
            m6_vs_r=h2 - (r["double_rate_h2"] or 0.) >= RULES["min_gain"],
            m6_vs_e=h2 - (e["double_rate_h2"] or 0.) >= RULES["min_gain"],
            m6_vs_wrong=h2 - (g["W_wrong"]["double_rate_h2"] or 0.) >= RULES["min_gain"],
            r_zero=r["double_h1"] == 0 and r["double_h2"] == 0,
            e_zero=e["double_h1"] == 0 and e["double_h2"] == 0,
        )
        out[name] = dict(checks=checks, supports=all(checks.values()),
                         diagnostics=dict(m6_vs_reverse=reverse_gain >= RULES["min_gain"],
                                          m6_h2_minus_reverse=reverse_gain))
    return out


def screen(rows):
    require([r["seed"] for r in rows] == list(range(1, 6)), "seed inventory")
    good = [r["seed"] for r in rows if r["supports"]]
    return dict(support=len(good), supporting_seeds=good,
                follow_up=len(good) >= RULES["min_seeds"])
