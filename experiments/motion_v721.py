# SPDX-FileCopyrightText: 2026 ljm-233
# SPDX-License-Identifier: AGPL-3.0-only
"""V7.2.1 latent consistency and autonomous drift mechanism screen."""
import torch
from torch.nn import functional as F

from experiments import motion_v710 as old
from experiments import motion_v714 as fixture
from experiments import motion_v720 as previous
from experiments.motion_v710 import require, v7

VERSION = "genesis-motion-v7.2.1"
MAIN_ARMS = ("A", "U", "P", "C")
SIGN_ARMS = ("N", "G")
PROBE_ARMS = ("Q", "J")
CLEAN_GROUPS = ("A", "U", "P", "C", "N", "G", "Q", "J")
NOISY_GROUPS = ("A", "U", "P", "C", "Q", "J")
REPLICATION_CONDITIONS = ("noise_72101", "noise_72102", "noise_72103", "constant_003")
REJECT_KEYS = ("reject_learned_nonfinite", "reject_score_nonfinite",
               "reject_nonpositive", "reject_tie", "reject_outside")
RAW_KEYS = ("lower_fraction", "upper_fraction", "lower_excess_rms",
            "upper_excess_rms", "excess_rms")

RULES = dict(
    history=6,
    horizon=8,
    batch=24,
    radius_m=.25,
    pairs=300,
    seeds=[1, 2, 3, 4, 5],
    noise_seed=715,
    last_positive=.06,
    new_noise_seeds=[72101, 72102, 72103],
    constant_jitter=.03,
    vote_gap=15,
    min_seeds=4,
    interaction_gap=15,
    probe_alpha=.5,
    probe_gain=15,
    probe_min_seeds=4,
    budget_paths=18,
    budget_windows=54000,
    main_steps=["1", "4", "6", "8"],
    probe_steps=["4", "6", "8"],
)

# Historical V7.2.0 main-group double-hit counts, ordered by seeds 1..5.
ANCHORS = {
    "clean": {
        "6": {"A": [134, 196, 100, 243, 143], "C": [97, 104, 44, 116, 108]},
        "8": {"A": [8, 90, 17, 165, 56], "C": [0, 10, 2, 0, 10]},
    },
    "noisy": {
        "6": {"A": [2, 12, 8, 0, 63], "C": [0, 8, 2, 0, 50]},
    },
}

ARM_FLAGS = {
    "A": (None, False, False),
    "U": ("clip", True, False),
    "P": ("clip", False, True),
    "C": ("clip", True, True),
    "N": ("lower", True, True),
    "G": ("upper", True, True),
}


def transform(z, kind=None):
    """Return a new latent with only the raw channels transformed."""
    require(z.ndim in (4, 5) and z.shape[-3] == 16, "expected latent tensor")
    if kind is None:
        return z
    channel = z.ndim-3
    raw = z.narrow(channel, 0, 4)
    learned = z.narrow(channel, 4, 12)
    if kind == "clip":
        raw = raw.clamp(0, 1)
    elif kind == "lower":
        raw = raw.clamp_min(0)
    elif kind == "upper":
        raw = raw.clamp_max(1)
    else:
        raise ValueError("unknown raw transform")
    return torch.cat((raw, learned), dim=channel)


def phi(model, raw):
    """Frozen learned-image map applied directly to raw channels."""
    shape = raw.shape
    flat = raw.reshape(-1, 4, shape[-2], shape[-1])
    out = F.silu(model.learned_image(flat))
    return out.reshape(*shape[:-3], out.shape[1], shape[-2], shape[-1])


def rms_last(x):
    """Per-example RMS over all trailing feature channels and pixels."""
    return x.double().square().flatten(-3).mean(-1).sqrt()


def consistency_residual(model, z):
    raw = z.narrow(-3, 0, 4)
    learned = z.narrow(-3, 4, 12)
    return learned - phi(model, raw)


def rollout(model, x, arm="A"):
    """Run one six-frame autonomous rollout with the arm's non-in-place intervention."""
    require(x.ndim == 5 and x.shape[1:] == (6, 1, 64, 64), "expected six frames")
    mode, clamp_update, clamp_base = ARM_FLAGS[arm]
    h = x.new_zeros(len(x), model.hidden_channels, 32, 32)
    for frame in x[:, :-1].unbind(1):
        h = model._update(model._encode(frame), h, None)
    z = model._encode(x[:, -1])
    update_input = z
    base_input = z
    forecasts, memories = [], []
    for step in range(RULES["horizon"]):
        h = model._update(update_input, h, None)
        z = base_input + model.predict_delta(h)
        forecasts.append(z)
        memories.append(h)
        if step < RULES["horizon"]-1:
            update_input = transform(z, mode) if clamp_update else z
            base_input = transform(z, mode) if clamp_base else z
    return torch.stack(forecasts, 1), torch.stack(memories, 1)


def _algebra_check(e_new, e_old, alpha):
    # FP32 absolute and relative check; never divide by a possibly zero norm.
    train = getattr(torch, "testing", None)
    if train is not None:
        train.assert_close(e_new, (1.0+alpha)*e_old, atol=1e-6, rtol=1e-6)
    else:  # pragma: no cover
        require(torch.allclose(e_new, (1.0+alpha)*e_old, atol=1e-6, rtol=1e-6),
                "consistency residual algebra changed")


def fork_after_h3(model, z_a, h_a, alpha):
    """Branch once from A's H3 snapshot, changing only the H3->H4 update L input."""
    require(z_a.shape[1:] == (8, 16, 32, 32) and h_a.shape[1:] == (8, 16, 32, 32),
            "expected eight-step predictions")
    require(isinstance(alpha, (int, float)) and alpha in (-RULES["probe_alpha"], 0.0, RULES["probe_alpha"]),
            "unsupported probe strength")
    z3, h3 = z_a[:, 2], h_a[:, 2]
    e3 = consistency_residual(model, z3)
    learned = z3[:, 4:] if alpha == 0.0 else z3[:, 4:] + alpha*e3
    raw = z3[:, :4]
    e_new = learned - phi(model, raw)
    _algebra_check(e_new, e3, alpha)
    if abs(alpha) == RULES["probe_alpha"]:
        intervention = learned-z3[:, 4:]
        torch.testing.assert_close(intervention, alpha*e3, atol=1e-6, rtol=1e-6)
    update_input = torch.cat((raw, learned), 1)
    h = model._update(update_input, h3, None)
    z = z3 + model.predict_delta(h)
    forecasts, memories = [z], [h]
    for _ in range(4):
        h = model._update(z, h, None)
        z = z + model.predict_delta(h)
        forecasts.append(z)
        memories.append(h)
    z_all = torch.cat((z_a[:, :3], torch.stack(forecasts, 1)), 1)
    h_all = torch.cat((h_a[:, :3], torch.stack(memories, 1)), 1)
    return z_all, h_all


def _check_public_order(case):
    """Reconstruct the public row order independently of fixture._pairs.

    The three centres are in metres. Offsets and velocities below are half-metre
    ticks. Four different directions share one last frame at every location.
    This check is CPU-only, before archive access. Labels never enter rollout.
    """
    n = len(case["clean"])
    require(0 < n <= 600 and n % 2 == 0, "unexpected public row count")
    directions = ((2, 0), (-1, 0), (-2, 0), (1, 0),
                  (0, 2), (0, -1), (0, -2), (0, 1))
    rows = [(2*cx+i, 2*cy+j, dx, dy)
            for cx, cy in ((37, 10), (10, 27), (27, 54))
            for i in range(-2, 3) for j in range(-2, 3)
            for dx, dy in directions][:n]
    origin, velocity = torch.tensor(rows, dtype=torch.float64).chunk(2, 1)
    require(torch.equal(case["slow"], velocity.abs().sum(1) == 1), "speed order changed")
    require(len(case["targets"]) == 8 and case["future_frames"].shape == (n, 8, 1, 64, 64),
            "future inventory changed")
    for t in range(-5, 9):
        points = [(x+t*dx, y+t*dy) for x, y, dx, dy in rows]
        expected = v7.v1.images(points)
        if t <= 0:
            require(torch.equal(case["clean"][:, t+5], expected), "history row order changed")
        else:
            require(torch.equal(case["targets"][t-1], (origin+t*velocity)/2), "target order changed")
            require(torch.equal(case["future_frames"][:, t-1], expected), "future row order changed")


def _check_noise_order(case, units):
    n = len(case["clean"])
    for seed in (RULES["noise_seed"], *RULES["new_noise_seeds"]):
        rng = torch.Generator().manual_seed(seed)
        expected = torch.rand(n//2, 1, 64, 64, generator=rng).repeat_interleave(2, 0)
        if seed == RULES["noise_seed"]:
            expected = old.camera(case["clean"][:, -1], expected*RULES["last_positive"])
            actual = case["noisy_last"]
        else:
            actual = units[seed]
        require(torch.equal(actual, expected), f"noise order changed for {seed}")


def prepare_inputs(case):
    clean = case["clean"]
    n = len(clean)
    require(clean.ndim == 5 and clean.shape[1:] == (6, 1, 64, 64), "unexpected history shape")
    require(n > 0 and n % 2 == 0 and len(case["slow"]) == n, "paired trajectories required")
    require(torch.equal(case["slow"][::2], ~case["slow"][1::2]), "expected speed pairs")
    require(torch.equal(case["noisy_last"][::2], case["noisy_last"][1::2]), "unpaired noise")
    require(torch.equal(clean[:, -1:], previous.correct_last(clean[:, -1:])),
            "clean median control changed")
    _check_public_order(case)
    units = {seed: fixture._noise_unit(n, seed) for seed in RULES["new_noise_seeds"]}
    _check_noise_order(case, units)
    for unit in units.values():
        require(torch.equal(unit[::2], unit[1::2]), "unpaired new noise")
    constant_last = old.camera(clean[:, 5], RULES["constant_jitter"])
    require(torch.equal(constant_last[::2], constant_last[1::2]), "unpaired constant control")
    stats = {}

    def add(name, last):
        diff = (last-clean[:, 5]).double()
        stats[name] = dict(mean=float(diff.mean()), rms=float(diff.square().mean().sqrt()),
                           pixels=int(diff.numel()))

    add("clean", clean[:, 5])
    add("noisy", case["noisy_last"])
    for seed, unit in units.items():
        add(f"noise_{seed}", old.camera(clean[:, 5], unit*RULES["last_positive"]))
    add("constant_003", constant_last)
    return dict(units=units, constant_last=constant_last, stats=stats)


def history(case, name, prepared, sl=slice(None)):
    clean = case["clean"]
    if name == "clean":
        return clean[sl]
    x = clean[sl].clone()
    if name == "noisy":
        x[:, -1] = case["noisy_last"][sl]
    elif name == "constant_003":
        x[:, -1] = prepared["constant_last"][sl]
    elif name.startswith("noise_"):
        seed = int(name.split("_", 1)[1])
        require(seed in prepared["units"], "unknown noise seed")
        x[:, -1] = old.camera(clean[sl][:, 5], prepared["units"][seed][sl]*RULES["last_positive"])
    else:
        raise ValueError("unknown condition")
    return x


def _bucket(aux=False, raw=False):
    out = {"xy": [], "valid": [], "hits": [], "reject": {key: [] for key in REJECT_KEYS}}
    if aux:
        out.update(e=[], true_r=[], true_l=[], h0=[])
    if raw:
        out["raw"] = []
    return out


def _process_prediction(model, probe, energy, z, h, case, sl, bucket,
                        aux=False, raw=False, h0=None):
    batch = len(z)
    require(z.shape[1:] == (8, 16, 32, 32) and h.shape[1:] == (8, 16, 32, 32),
            "unexpected prediction shape")
    require(bool(torch.isfinite(z).all()) and bool(torch.isfinite(h).all()),
            "nonfinite prediction or state")
    xy, flags = v7.prior.score.decode(z.flatten(0, 1), probe, energy)
    require(all(key in flags for key in (*REJECT_KEYS, "latent_bad")), "missing decode flag")
    require(not bool((flags["latent_bad"] | flags["reject_score_nonfinite"]).any()),
            "nonfinite latent or template score")
    xy = xy.reshape(batch, 8, 2)
    valid = xy.isfinite().all(-1)
    require(bool((valid | xy.isnan().all(-1)).all()), "malformed rejection coordinates")
    reject_any = torch.stack([flags[key].reshape(batch, 8) for key in REJECT_KEYS]).any(0)
    require(torch.equal(valid, ~reject_any), "rejection flags do not match coordinates")
    xy_cpu = xy.detach().double().cpu()
    target = torch.stack([case["targets"][j][sl].to(torch.float64) for j in range(8)], 1)
    valid = xy_cpu.isfinite().all(-1)
    hits = valid & ((xy_cpu-target).norm(dim=-1) <= RULES["radius_m"])
    bucket["xy"].append(xy_cpu)
    bucket["valid"].append(valid)
    bucket["hits"].append(hits)
    for key in REJECT_KEYS:
        bucket["reject"][key].append(flags[key].detach().cpu().bool().reshape(batch, 8))
    if aux:
        e_rms = rms_last(consistency_residual(model, z)).cpu()
        require(bool(torch.isfinite(e_rms).all()), "nonfinite consistency residual")
        bucket["e"].append(e_rms)
        require(h0 is not None, "H0 residual required")
        bucket["h0"].append(h0.detach().cpu())
    if raw:
        values = raw_metrics(z).cpu()
        require(bool(torch.isfinite(values).all()), "nonfinite raw-channel metric")
        bucket["raw"].append(values)


def _concat(bucket):
    out = {}
    for key in ("xy", "valid", "hits", "e", "true_r", "true_l", "h0", "raw"):
        if key in bucket:
            require(bucket[key], f"empty bucket {key}")
            out[key] = torch.cat(bucket[key], 0)
    out["reject"] = {key: torch.cat(bucket["reject"][key], 0) for key in REJECT_KEYS}
    return out


def _rate_block(xy, valid, hits, truth, reject, select):
    x = xy[select]
    v = valid[select]
    h = hits[select]
    n = len(x)
    err = (x-truth[select]).norm(dim=-1)
    full = n > 0 and bool(v.all())
    reasons = {key: int(reject[key][select].sum()) for key in REJECT_KEYS}
    return dict(
        n=n,
        valid=int(v.sum()),
        coverage=float(v.double().mean()) if n else None,
        hits=int(h.sum()),
        hit_rate=float(h.double().mean()) if n else None,
        mae_m=float(err.mean()) if full else None,
        p95_m=float(torch.quantile(err, .95)) if full else None,
        reject_reasons=reasons,
    )


def summarize(case, arrays):
    n = len(arrays["xy"])
    require(len(arrays["valid"]) == n and len(arrays["hits"]) == n, "length mismatch")
    require(n == len(case["slow"]) and n % 2 == 0, "paired denominator required")
    slow = case["slow"].bool()
    all_rows = torch.ones(n, dtype=torch.bool)
    result = {}
    for j, truth in enumerate(case["targets"]):
        require(truth.shape == (n, 2), "target shape changed")
        accept = arrays["reject"]
        row = _rate_block(arrays["xy"][:, j], arrays["valid"][:, j], arrays["hits"][:, j],
                          truth, {key: accept[key][:, j] for key in REJECT_KEYS}, all_rows)
        both = arrays["hits"][::2, j] & arrays["hits"][1::2, j]
        row.update(
            double=int(both.sum()),
            pairs=int(len(both)),
            double_rate=float(both.double().mean()) if len(both) else None,
            slow=_rate_block(arrays["xy"][:, j], arrays["valid"][:, j], arrays["hits"][:, j],
                             truth, {key: accept[key][:, j] for key in REJECT_KEYS}, slow),
            fast=_rate_block(arrays["xy"][:, j], arrays["valid"][:, j], arrays["hits"][:, j],
                             truth, {key: accept[key][:, j] for key in REJECT_KEYS}, ~slow),
        )
        result[str(j+1)] = row
    return result


def _pair_diff(first, second):
    fd = first[::2] & first[1::2]
    sd = second[::2] & second[1::2]
    return dict(double_first=int(fd.sum()), double_second=int(sd.sum()),
                diff=int(fd.sum()-sd.sum()),
                first_only=int((fd & ~sd).sum()), second_only=int((sd & ~fd).sum()))


def _loss_breakdown(first_hits, first_valid, second_hits, second_valid):
    fd = first_hits[::2] & first_hits[1::2]
    sd = second_hits[::2] & second_hits[1::2]
    lost = fd & ~sd
    both_valid = second_valid[::2] & second_valid[1::2]
    total = int(lost.sum())
    both_valid_miss = int((lost & both_valid).sum())
    rejection = int((lost & ~both_valid).sum())
    return dict(total=total, both_valid_miss=both_valid_miss, rejection=rejection,
                coverage_sensitive=bool(total and rejection > both_valid_miss))


def main_assess_counts(a, u, p, c):
    gap = RULES["vote_gap"]
    du, dpc, dap, duc = a-u, p-c, a-p, u-c
    big_u = (du+dpc)/2.0
    big_p = (dap+duc)/2.0
    require(abs(big_u+big_p-(a-c)) < 1e-9, "damage sum check failed")
    require(abs((big_u-big_p)-(p-u)) < 1e-9, "damage difference check failed")
    interaction = c-u-p+a
    update_vote = (a-c >= gap and du >= 0 and dpc >= 0 and p-u >= gap)
    base_vote = (a-c >= gap and dap >= 0 and duc >= 0 and u-p >= gap)
    direction = "update" if update_vote else ("base" if base_vote else "unresolved")
    return dict(
        counts=dict(a=a, u=u, p=p, c=c),
        simple=dict(a_minus_u=du, p_minus_c=dpc, a_minus_p=dap, u_minus_c=duc),
        damage=dict(U=big_u, P=big_p, sum_check=True),
        interaction=interaction,
        votes=dict(update=bool(update_vote), base=bool(base_vote)),
        direction=direction,
        strong_interaction=bool(abs(interaction) >= RULES["interaction_gap"]),
        sign_conflict=dict(update=bool(du*dpc < 0), base=bool(dap*duc < 0)),
    )


def main_seed(scores):
    require(all(arm in scores for arm in MAIN_ARMS), "missing main arm")
    counts = {arm: scores[arm]["6"]["double"] for arm in MAIN_ARMS}
    return main_assess_counts(counts["A"], counts["U"], counts["P"], counts["C"])


def main_screen(rows):
    require([r["seed"] for r in rows] == RULES["seeds"], "missing or repeated seed")
    votes = {key: sum(r["main"]["direction"] == key for r in rows)
             for key in ("update", "base", "unresolved")}
    strong = sum(r["main"]["strong_interaction"] for r in rows)
    minimum = RULES["min_seeds"]
    return dict(
        votes=votes,
        follow_up=dict(update=votes["update"] >= minimum, base=votes["base"] >= minimum,
                       minimum=minimum),
        direction=("update" if votes["update"] >= minimum else
                   "base" if votes["base"] >= minimum else "unresolved"),
        strong_interaction=dict(seeds=strong, joint_follow_up=strong >= minimum,
                                minimum=minimum),
    )


def qj_assess_counts(q, a, j):
    gain = RULES["probe_gain"]
    return dict(
        counts=dict(q=q, a=a, j=j),
        differences=dict(q_minus_a=q-a, j_minus_a=j-a, q_minus_j=q-j),
        forward=bool(q-a >= gain and a-j >= gain),
        reverse=bool(j-a >= gain and a-q >= gain),
        threshold=gain,
    )


def qj_screen(rows):
    require([r["seed"] for r in rows] == RULES["seeds"], "missing or repeated seed")
    forward = sum(r["qj"]["forward"] for r in rows)
    reverse = sum(r["qj"]["reverse"] for r in rows)
    minimum = RULES["probe_min_seeds"]
    return dict(
        forward=dict(seeds=forward, follow_up=forward >= minimum, minimum=minimum),
        reverse=dict(seeds=reverse, follow_up=reverse >= minimum, minimum=minimum),
    )


def _stats(values, select=None):
    if select is not None:
        values = values[select]
    if len(values) == 0:
        return dict(n=0, mean=None, p95=None)
    return dict(n=int(len(values)), mean=float(values.mean()),
                p95=float(torch.quantile(values, .95)))


def _contrast_scores(arm_scores, ref_scores, step, arm_hits=None, ref_hits=None):
    arm, ref = arm_scores[step], ref_scores[step]
    out = dict(double_arm=arm["double"], double_ref=ref["double"],
               double_diff=arm["double"]-ref["double"],
               slow_valid_diff=arm["slow"]["valid"]-ref["slow"]["valid"],
               fast_valid_diff=arm["fast"]["valid"]-ref["fast"]["valid"],
               speed_coverage={
                   "slow": {"arm": arm["slow"]["coverage"], "ref": ref["slow"]["coverage"]},
                   "fast": {"arm": arm["fast"]["coverage"], "ref": ref["fast"]["coverage"]},
               })
    if arm_hits is not None and ref_hits is not None:
        out["pairs"] = _pair_diff(arm_hits, ref_hits)
    return out


def _summarize_main_contrasts(arrays, scores, condition):
    out = {}
    for step in range(1, 9):
        idx = step-1
        label = str(step)
        out[label] = {
            "A_minus_U": _pair_diff(arrays["A"]["hits"][:, idx], arrays["U"]["hits"][:, idx]),
            "P_minus_C": _pair_diff(arrays["P"]["hits"][:, idx], arrays["C"]["hits"][:, idx]),
            "A_minus_P": _pair_diff(arrays["A"]["hits"][:, idx], arrays["P"]["hits"][:, idx]),
            "U_minus_C": _pair_diff(arrays["U"]["hits"][:, idx], arrays["C"]["hits"][:, idx]),
        }
    return out


def _summarize_sign(arrays, scores, slow):
    raw = {}
    for arm in ("A", "C", "N", "G"):
        if "raw" not in arrays[arm]:
            continue
        raw[arm] = {}
        for step in range(1, 9):
            values = arrays[arm]["raw"][:, step-1]
            raw[arm][str(step)] = {}
            for label, select in (("overall", torch.ones(len(values), dtype=torch.bool)),
                                  ("slow", slow), ("fast", ~slow)):
                means = values[select].mean(0).tolist() if bool(select.any()) else [None]*5
                raw[arm][str(step)][label] = dict(zip(RAW_KEYS, means, strict=True))
    contrasts = {}
    for step in range(1, 9):
        label = str(step)
        a, n, g, c = (scores[arm][label]["double"] for arm in ("A", "N", "G", "C"))
        contrasts[label] = dict(
            A_minus_N=a-n,
            A_minus_G=a-g,
            interaction_C_N_G_A=c-n-g+a,
            A_vs_N=_pair_diff(arrays["A"]["hits"][:, step-1], arrays["N"]["hits"][:, step-1]),
            A_vs_G=_pair_diff(arrays["A"]["hits"][:, step-1], arrays["G"]["hits"][:, step-1]),
        )
    return dict(raw=raw, contrasts=contrasts)


def _summarize_aux(array, slow):
    e = array["e"]
    tr, tl = array["true_r"], array["true_l"]
    out = dict(e={}, true_gap={}, hit_transitions={})
    for label, values in (("0", array["h0"]), *[(str(j+1), e[:, j]) for j in range(8)]):
        out["e"][label] = {
            "overall": _stats(values),
            "slow": _stats(values, slow),
            "fast": _stats(values, ~slow),
        }
    for j in range(8):
        label = str(j+1)
        row = {}
        for name, select in (("overall", torch.ones(len(tr), dtype=torch.bool)),
                             ("slow", slow), ("fast", ~slow)):
            rs = _stats(tr[:, j], select)
            ls = _stats(tl[:, j], select)
            row[name] = dict(n=rs["n"], r_rms_mean=rs["mean"], r_rms_p95=rs["p95"],
                             l_rms_mean=ls["mean"], l_rms_p95=ls["p95"])
        out["true_gap"][label] = row
    hits, valid = array["hits"], array["valid"]
    for t in range(7):
        current_hit = hits[:, t]
        next_hit = hits[:, t+1]
        next_valid = valid[:, t+1]
        masks = {"continue": current_hit & next_hit,
                 "valid_miss": current_hit & next_valid & ~next_hit,
                 "rejection": current_hit & ~next_valid}
        row = {}
        for speed_name, speed_select in (("overall", torch.ones(len(e), dtype=torch.bool)),
                                         ("slow", slow), ("fast", ~slow)):
            row[speed_name] = {}
            for key, mask in masks.items():
                select = speed_select & mask
                n = int(select.sum())
                row[speed_name][key] = dict(
                    n=n, mean_e=float(e[select, t].mean()) if n else None)
        out["hit_transitions"][str(t+1)] = row
    return out


def _summarize_probes(arrays, scores, slow):
    out = {}
    for step in (4, 6, 8):
        label = str(step)
        row = {}
        for name, arm in (("Q_minus_A", "Q"), ("J_minus_A", "J"), ("Q_minus_J", "Q")):
            ref = "J" if name == "Q_minus_J" else "A"
            row[name] = _contrast_scores(scores[arm], scores[ref], label,
                                         arrays[arm]["hits"][:, step-1],
                                         arrays[ref]["hits"][:, step-1])
        row["speed_coverage"] = {
            label2: {arm: dict(valid=scores[arm][label][label2]["valid"],
                               coverage=scores[arm][label][label2]["coverage"])
                     for arm in ("A", "Q", "J")}
            for label2 in ("slow", "fast")
        }
        out[label] = row
    return out


def _noise_recheck(clear_hits, clear_valid, noisy_a, rep_arrays, slow):
    new_names = [f"noise_{seed}" for seed in RULES["new_noise_seeds"]]

    def condition_summary(arr):
        out = {}
        for step_label, idx in (("6", 5), ("8", 7)):
            out[step_label] = {}
            for speed_name, select in (("overall", torch.ones(len(slow), dtype=torch.bool)),
                                       ("slow", slow), ("fast", ~slow)):
                c = clear_hits[select, idx]
                h = arr["hits"][select, idx]
                v = arr["valid"][select, idx]
                cv = clear_valid[select, idx]
                out[step_label][speed_name] = dict(
                    gained=int((h & ~c).sum()),
                    lost=int((c & ~h).sum()),
                    net=int(h.sum()-c.sum()),
                    valid_change=int(v.sum()-cv.sum()),
                )
        return out

    per_condition = {name: condition_summary(rep_arrays[name])
                     for name in [*new_names, "constant_003"]}
    historical = condition_summary(noisy_a)
    hist = {}
    for step_label, idx in (("6", 5), ("8", 7)):
        k = sum(rep_arrays[name]["hits"][:, idx].long() for name in new_names)
        status = {
            "clear_hit": clear_hits[:, idx],
            "clear_valid_miss": clear_valid[:, idx] & ~clear_hits[:, idx],
            "clear_rejection": ~clear_valid[:, idx],
        }
        hist[step_label] = {}
        for speed_name, select in (("overall", torch.ones(len(slow), dtype=torch.bool)),
                                   ("slow", slow), ("fast", ~slow)):
            hist[step_label][speed_name] = {}
            for key, mask in status.items():
                base = select & mask
                hist[step_label][speed_name][key] = [
                    int((base & (k == j)).sum()) for j in range(4)]
    return dict(per_condition=per_condition, historical_715_reference=historical,
                histograms=hist)


def raw_metrics(z):
    r = z[:, :, :4]
    lower_frac = (r < 0).double().flatten(2).mean(2)
    upper_frac = (r > 1).double().flatten(2).mean(2)
    lower_mag = (-r).clamp_min(0)
    upper_mag = (r-1).clamp_min(0)
    excess = r-r.clamp(0, 1)
    return torch.stack((lower_frac, upper_frac, rms_last(lower_mag),
                        rms_last(upper_mag), rms_last(excess)), -1)


def _append_true_gap(z, true_z, bucket):
    require(bool(torch.isfinite(true_z).all()), "nonfinite true future encoding")
    true_r = rms_last(z[:, :, :4]-true_z[:, :, :4]).cpu()
    true_l = rms_last(z[:, :, 4:]-true_z[:, :, 4:]).cpu()
    require(bool(torch.isfinite(true_r).all() and torch.isfinite(true_l).all()),
            "nonfinite true-future deviation")
    bucket["true_r"].append(true_r)
    bucket["true_l"].append(true_l)


def anchor_counts(result):
    out = {}
    for cond, steps in ANCHORS.items():
        out[cond] = {}
        for step in steps:
            out[cond][step] = {arm: result["scores"][cond][arm][step]["double"]
                               for arm in ("A", "C")}
    return out


@torch.inference_mode()
def evaluate(model, probe, case, prepared=None):
    require(not model.training and not any(p.requires_grad for p in model.parameters()),
            "freeze model")
    device = next(model.parameters()).device
    energy = v7.prior.score.template_energy(probe)
    prep = prepare_inputs(case) if prepared is None else prepared
    n = len(case["clean"])
    require(n % 2 == 0, "paired trajectories required")
    require("future_frames" in case and case["future_frames"].shape[:2] == (n, 8),
            "future frames required for independent diagnostics")
    slow = case["slow"].bool().cpu()
    buckets = {}
    for cond, groups in (("clean", CLEAN_GROUPS), ("noisy", NOISY_GROUPS)):
        for arm in groups:
            buckets[cond, arm] = _bucket(aux=arm in MAIN_ARMS, raw=(cond == "clean" and arm in ("A", "C", "N", "G")))
    for cond in REPLICATION_CONDITIONS:
        buckets["rep", cond] = _bucket()
    for start in range(0, n, RULES["batch"]):
        sl = slice(start, min(start+RULES["batch"], n))
        batch = len(case["clean"][sl])
        for cond in ("clean", "noisy"):
            x = history(case, cond, prep, sl).to(device)
            z0 = model._encode(x[:, -1])
            require(bool(torch.isfinite(z0).all()), "nonfinite H0 encoding")
            phi0 = phi(model, z0[:, :4])
            torch.testing.assert_close(z0[:, 4:], phi0, atol=0, rtol=0)
            h0 = rms_last(z0[:, 4:]-phi0).cpu()
            z_a = h_a = None
            main_z = {}
            for arm in ("A", "U", "P", "C"):
                z, h = rollout(model, x, arm)
                _process_prediction(model, probe, energy, z, h, case, sl,
                                    buckets[cond, arm], aux=True,
                                    raw=(cond == "clean" and arm in ("A", "C")), h0=h0)
                main_z[arm] = z
                if arm == "A":
                    z_a, h_a = z, h
            require(z_a is not None and h_a is not None, "missing A snapshot")
            for arm, alpha in (("Q", -RULES["probe_alpha"]), ("J", RULES["probe_alpha"])):
                z, h = fork_after_h3(model, z_a, h_a, alpha)
                _process_prediction(model, probe, energy, z, h, case, sl,
                                    buckets[cond, arm])
            if cond == "clean":
                for arm in SIGN_ARMS:
                    z, h = rollout(model, x, arm)
                    _process_prediction(model, probe, energy, z, h, case, sl,
                                        buckets[cond, arm], raw=True)
            # True future frames are encoded only after all autonomous predictions
            # for this condition/batch have completed; they never enter the model.
            future = case["future_frames"][sl].to(device, dtype=torch.float32)
            true_z = torch.stack([model._encode(future[:, j]) for j in range(8)], 1)
            for arm in MAIN_ARMS:
                _append_true_gap(main_z[arm], true_z, buckets[cond, arm])
            del main_z, z_a, h_a
        for cond in REPLICATION_CONDITIONS:
            x = history(case, cond, prep, sl).to(device)
            z, h = rollout(model, x, "A")
            _process_prediction(model, probe, energy, z, h, case, sl,
                                buckets["rep", cond])
    arrays = {key: _concat(bucket) for key, bucket in buckets.items()}
    scores = {"clean": {}, "noisy": {}}
    for cond, groups in (("clean", CLEAN_GROUPS), ("noisy", NOISY_GROUPS)):
        for arm in groups:
            scores[cond][arm] = summarize(case, arrays[cond, arm])
    rep_scores = {cond: {"A": summarize(case, arrays["rep", cond])}
                  for cond in REPLICATION_CONDITIONS}
    main = main_seed(scores["clean"])
    # Loss breakdown at H6 for the four main comparisons.
    loss = {}
    for key, first, second in (("A_minus_U", "A", "U"), ("P_minus_C", "P", "C"),
                               ("A_minus_P", "A", "P"), ("U_minus_C", "U", "C")):
        loss[key] = _loss_breakdown(
            arrays["clean", first]["hits"][:, 5], arrays["clean", first]["valid"][:, 5],
            arrays["clean", second]["hits"][:, 5], arrays["clean", second]["valid"][:, 5])
    main["loss_breakdown"] = loss
    main_contrasts = {
        cond: _summarize_main_contrasts(
            {arm: arrays[cond, arm] for arm in MAIN_ARMS}, scores[cond], cond)
        for cond in ("clean", "noisy")
    }
    # Replication condition inputs are not used for the main contrasts.
    sign = _summarize_sign({arm: arrays["clean", arm] for arm in ("A", "C", "N", "G")},
                           scores["clean"], slow)
    probes = {
        "clean": _summarize_probes({arm: arrays["clean", arm] for arm in ("A", "Q", "J")},
                                   scores["clean"], slow),
        "noisy": _summarize_probes({arm: arrays["noisy", arm] for arm in ("A", "Q", "J")},
                                   scores["noisy"], slow),
    }
    qj = qj_assess_counts(scores["clean"]["Q"]["6"]["double"],
                          scores["clean"]["A"]["6"]["double"],
                          scores["clean"]["J"]["6"]["double"])
    aux = {}
    for cond in ("clean", "noisy"):
        aux[cond] = {arm: _summarize_aux(arrays[cond, arm], slow) for arm in MAIN_ARMS}
    noise = _noise_recheck(arrays["clean", "A"]["hits"], arrays["clean", "A"]["valid"],
                           arrays["noisy", "A"],
                           {cond: arrays["rep", cond] for cond in REPLICATION_CONDITIONS}, slow)
    result = {
        "noise_stats": prep["stats"],
        "scores": scores,
        "replication": rep_scores,
        "main": main,
        "main_contrasts": main_contrasts,
        "sign": sign,
        "probes": probes,
        "qj": qj,
        "aux": aux,
        "noise_recheck": noise,
    }
    result["anchors"] = anchor_counts(result)
    return result
