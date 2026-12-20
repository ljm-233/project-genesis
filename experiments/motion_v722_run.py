# SPDX-FileCopyrightText: 2026 ljm-233
# SPDX-License-Identifier: AGPL-3.0-only
"""V7.2.2. Default is a public, archive-free CPU self-test."""
import argparse
import json
from pathlib import Path
import subprocess
import sys
from time import perf_counter

import torch
from torch.nn import functional as F

from experiments import motion_v2_data as v2_data
from experiments import motion_v2_score as v2_score
from experiments import motion_v720 as previous
from experiments import motion_v722 as study
from experiments.motion_v710_run import BASE, PINS, REPO, archive, deserialize, require, v7
from experiments.motion_v7164_fast import configure_fast

DESIGN_BASE = "62d847e5e9bc310fdef8f7617f21c755535686f0"
WORKTREE_BASE = "ae904cb2843659aad9e53ba0aa649a0557ca4ecc"
V721_SUMMARY_SHA = "9a4c8fcdf6a802ea42f19d0bb43cbe0b84997557195f5516a155a5e7d2e3cc40"


def _readout_equal(model, probe, energy, a, b):
    xa, fa = v7.prior.score.decode(a, probe, energy)
    xb, fb = v7.prior.score.decode(b, probe, energy)
    torch.testing.assert_close(xa, xb, atol=0, rtol=0, equal_nan=True)
    for key in fa:
        if key != "peak":
            require(torch.equal(fa[key], fb[key]), "readout rejection changed")


def _manual_rollout(model, x, update_mode=None, base_mode=None):
    h = x.new_zeros(len(x), model.hidden_channels, 32, 32)
    for frame in x[:, :-1].unbind(1):
        h = model._update(model._encode(frame), h, None)
    z = model._encode(x[:, -1])
    update_input, base_input = z, z
    forecasts, memories = [], []
    for step in range(study.RULES["horizon"]):
        h = model._update(update_input, h, None)
        z = base_input + model.predict_delta(h)
        forecasts.append(z)
        memories.append(h)
        if step < study.RULES["horizon"]-1:
            update_input = study.prev.transform(z, update_mode) if update_mode else z
            base_input = study.prev.transform(z, base_mode) if base_mode else z
    return torch.stack(forecasts, 1), torch.stack(memories, 1)


def _custom_variant_checks():
    torch.manual_seed(722)
    r = torch.zeros(5, 4, 32, 32, dtype=torch.float32)
    r[1, 0, 3, 5] = -0.77
    r[2, :, :, :] = -0.25
    r[3, :, :2, :] = 2.5
    varying = torch.linspace(-2.0, 2.0, 32*32).reshape(32, 32)
    r[4, :, :, :] = varying
    keys_single, _ = study.generate_keys(1)
    keys = keys_single[study.PERM_SEEDS[0]][0].unsqueeze(0).expand(5, 4, 1024)
    r_before = r.clone()
    keys_before = keys.clone()
    variants, stats, alphas = study.build_fork_variants(r, keys)
    require(torch.equal(r, r_before) and torch.equal(keys, keys_before),
            "fork variants mutated input")
    for name in study.MAIN_BRANCHES:
        require(torch.equal(variants[name][:4], r[:4]), f"zero dose changed {name}")
        require(bool(torch.isfinite(variants[name]).all()), "nonfinite variant")
    require(stats["units"] == 20 and stats["zero_dose_units"] == 16,
            "zero-dose count")
    require(stats["negative_units"] == 9
            and stats["negative_cells"] == int((r < 0).sum()),
            "negative support count")
    require(stats["moved_cells"] > 0 and len(alphas["all"]) == 20
            and len(alphas["negative"]) == 9, "alpha inventory")
    # Explicit equal-norm and X-support checks with a reversal key.
    m = torch.arange(1, 1025, dtype=torch.float64).reshape(1, 1, 32, 32).repeat(1, 4, 1, 1)
    reversed_keys = (1023-torch.arange(1024, dtype=torch.long)).view(1, 1, 1024).expand(1, 4, 1024)
    r2 = (-m).float()
    var2, _, _ = study.build_fork_variants(r2, reversed_keys)
    m_rev = m.flip(-1).flip(-2).float()
    require(torch.equal(torch.clamp(-var2["X"], min=0), m_rev),
            "reversal key did not reverse M")
    deltas = {name: var2[name].double()-r2.double() for name in study.MAIN_BRANCHES}
    norms = {name: torch.linalg.vector_norm(delta.reshape(1, 4, 1024), dim=-1)
             for name, delta in deltas.items()}
    for name in ("S", "W", "T"):
        torch.testing.assert_close(norms[name], norms["S"], atol=1e-5, rtol=1e-5)
    torch.testing.assert_close(norms["X"], 2*norms["S"], atol=1e-5, rtol=1e-5)
    require(torch.equal(torch.sort(var2["X"].reshape(1, 4, 1024), dim=-1).values,
                        torch.sort(r2.reshape(1, 4, 1024), dim=-1).values),
            "X histogram changed on equal-norm case")


def _key_checks():
    keys, digests = study.generate_keys(3)
    keys2, digests2 = study.generate_keys(3)
    require(digests == digests2 and all(torch.equal(keys[s], keys2[s])
                                        for s in study.PERM_SEEDS), "key determinism")
    longer, _ = study.generate_keys(4)
    require(all(torch.equal(keys[s], longer[s][:3]) for s in study.PERM_SEEDS),
            "global pair keys reset when pair count changes")
    require(len(set(digests.values())) == len(study.PERM_SEEDS), "key digest collision")
    require(study.digest_keys(keys) == digests, "key digest recomputation mismatch")
    tampered = {seed: table.clone() for seed, table in keys.items()}
    tampered[study.PERM_SEEDS[0]][0, 0, 0] = (tampered[study.PERM_SEEDS[0]][0, 0, 0]+1) % 1024
    require(study.digest_keys(tampered) != digests, "tampered key digest unchanged")
    for table in keys.values():
        require(table.shape == (3, 4, 1024) and table.dtype == torch.int32,
                "key shape")
        for pair in range(3):
            for channel in range(4):
                require(torch.equal(torch.sort(table[pair, channel]).values,
                                    torch.arange(1024, dtype=torch.int32)),
                        "key not a permutation")
        require(not torch.equal(table[0, 0], table[1, 0]), "pair key reused")
        require(not torch.equal(table[0, 0], table[0, 1]), "channel key reused")
    # Same pair key with different masks and shuffled batch restoration.
    generator = torch.Generator().manual_seed(9)
    r = torch.rand(4, 4, 32, 32, generator=generator)
    r = torch.where(r < .35, -torch.rand_like(r), r)
    pair_index = torch.tensor([0, 0, 1, 1])
    batch_keys = keys[study.PERM_SEEDS[0]][pair_index]
    variants, _, _ = study.build_fork_variants(r, batch_keys)
    def naive_mpi(row, key):
        m = torch.clamp(-row.double().reshape(4, 1024), min=0)
        out = torch.zeros_like(m)
        for channel in range(4):
            positions = torch.nonzero(m[channel] > 0, as_tuple=False).flatten()
            if len(positions):
                order = torch.argsort(key[channel, positions])
                out[channel, positions] = m[channel, positions][order]
        return out
    for i in range(4):
        single, _, _ = study.build_fork_variants(r[i:i+1], batch_keys[i:i+1])
        for name in study.MAIN_BRANCHES:
            require(torch.equal(variants[name][i], single[name][0]),
                    "pair key isolation/batch restore failed")
        expected = naive_mpi(r[i], batch_keys[i])
        actual = torch.clamp(-variants["X"][i].double(), min=0).reshape(4, 1024)
        require(torch.equal(actual, expected), "naive per-row permutation mismatch")
    order = torch.tensor([2, 0, 3, 1])
    shuffled, _, _ = study.build_fork_variants(r[order], batch_keys[order])
    restored = torch.empty_like(shuffled["S"])
    restored[order] = shuffled["S"]
    require(torch.equal(restored, variants["S"]), "shuffled batch restore failed")


def _motion_checks():
    n = 8
    case = dict(
        slow=torch.ones(n, dtype=torch.bool),
        center=torch.zeros(n, 2, dtype=torch.float64),
        velocity=torch.tensor([[1., 0.]]).repeat(n, 1),
        speed=torch.ones(n, dtype=torch.float64),
        targets=[torch.zeros(n, 2, dtype=torch.float64) for _ in range(8)],
    )
    xy = torch.zeros(n, 8, 2, dtype=torch.float64)
    xy[:, 1:, :] = 0.0
    xy[0, 0] = torch.tensor([.5, 0.])
    xy[1, 0] = torch.tensor([1., 0.])
    xy[2, 0] = torch.tensor([0., 0.])
    xy[3, 0] = torch.tensor([-.2, 0.])
    xy[4, 0] = torch.tensor([.3, 0.])
    xy[5, 0] = torch.tensor([.2, .1])
    xy[6, 0] = torch.tensor([float("nan"), 0.])
    xy[7, 0] = torch.tensor([.5, 0.])
    valid = xy.isfinite().all(-1)
    arrays = dict(xy=xy, valid=valid,
                  reject={key: torch.zeros(n, 8, dtype=torch.bool)
                          for key in study.REJECT_KEYS})
    summary = study.motion_summary(case, arrays)
    row = summary["1"]["slow"]
    require(row["n"] == n and sum(row["categories"].values()) == n,
            "motion denominator")
    expected = dict(MISS=1, SIDE=1, F05=2, F10=1, STOP=1, BACK=1, OTHER=1)
    require(row["categories"] == expected, "motion category priority")
    require(row["endpoint_valid"] == 7 and row["both_endpoints_valid"] == 7,
            "motion endpoint counts")
    expected_forward = (.5+1+0-.2+.3+.2+.5)/7
    require(abs(row["forward_mean_m"]-expected_forward) < 1e-6,
            "motion missing endpoint zero-fill")
    require(abs(row["stride_mean"]-expected_forward) < 1e-6, "stride normalization")
    # Rejection denominators and null MAE/P95 through the reused scorer.
    small = dict(slow=torch.tensor([True, False, True, False, True, False]),
                 targets=[torch.zeros(6, 2, dtype=torch.float64) for _ in range(8)])
    xy2 = torch.zeros(6, 8, 2, dtype=torch.float64)
    xy2[1, 0, 0] = float("nan")
    valid2 = xy2.isfinite().all(-1)
    hits2 = valid2 & (xy2.norm(dim=-1) <= study.RULES["radius_m"])
    reject2 = {key: torch.zeros(6, 8, dtype=torch.bool) for key in study.REJECT_KEYS}
    reject2["reject_nonpositive"][1, 0] = True
    scores = study.prev.summarize(small, dict(xy=xy2, valid=valid2, hits=hits2,
                                             reject=reject2))
    require(scores["1"]["pairs"] == 3 and scores["1"]["valid"] == 5
            and scores["1"]["double"] == 2, "rejection denominator")
    require(scores["1"]["mae_m"] is None and scores["1"]["p95_m"] is None,
            "incomplete MAE/P95 must be null")
    require(scores["1"]["reject_reasons"]["reject_nonpositive"] == 1,
            "rejection reason count")


def _fake_main_arrays(diff_map, pairs=200):
    n = pairs*2
    arrays = {}

    def put(name, double, invalid_from=None):
        hits = torch.zeros(n, 8, dtype=torch.bool)
        valid = torch.ones(n, 8, dtype=torch.bool)
        hits[:2*double, 5] = True
        if invalid_from is not None:
            valid[2*invalid_from:, :] = False
            hits[2*invalid_from:, 5] = False
        arrays["clear", name] = dict(hits=hits, valid=valid)

    a = 120
    s = a-diff_map["A_minus_S"]
    w = s+diff_map["W_minus_S"]
    t = s+diff_map["T_minus_S"]
    x = a-diff_map["A_minus_X"]
    require(0 <= min(a, s, w, t, x) <= pairs and max(a, s, w, t, x) <= pairs,
            "fake counts out of range")
    put("A", a)
    put("S", s, invalid_from=(s if diff_map.get("coverage_bad") else None))
    put("W", w)
    put("T", t)
    put("X", x, invalid_from=(x if diff_map.get("coverage_bad") else None))
    return arrays


def _main_checks():
    perms = list(study.PERM_SEEDS)
    good = {"A_minus_S": 15, "W_minus_S": 15, "T_minus_S": 15, "A_minus_X": 15}
    fail14 = {"A_minus_S": 14, "W_minus_S": 20, "T_minus_S": 20, "A_minus_X": 20}
    pass16 = {"A_minus_S": 16, "W_minus_S": 16, "T_minus_S": 16, "A_minus_X": 16}
    for diff, votes in ((fail14, 0), (good, 3), (pass16, 3)):
        arrays = {}
        for perm in perms:
            for key, value in _fake_main_arrays(diff).items():
                arrays[key] = value
            for branch in ("S", "W", "T", "X"):
                arrays["clear", f"{branch}_{perm}"] = arrays["clear", branch]
        result = study.main_seed({}, arrays)
        require(result["location_votes"] == votes, "14/15/16 pair gate or 2/3 perm gate")
    # Z rejects one member of a pair that Y also missed. Dropping the row
    # instead of subtracting the full count would incorrectly preserve 15.
    arrays = _fake_main_arrays(good, pairs=300)
    arrays["clear", "S"]["valid"][-1, 5] = False
    for perm in perms:
        for branch in study.MAIN_BRANCHES:
            arrays["clear", f"{branch}_{perm}"] = arrays["clear", branch]
    result = study.main_seed({}, arrays)
    item = result["permutations"][str(perms[0])]["comparisons"]["A_minus_S"]
    require((item["raw"], item["second_rejected_pairs"], item["conservative"]) == (15, 1, 14)
            and result["location_votes"] == 0, "rejection outside first hits lost")
    # A raw pass with conservative failure must not vote.
    bad = dict(good, coverage_bad=True)
    arrays = {}
    for perm in perms:
        for key, value in _fake_main_arrays(bad).items():
            arrays[key] = value
        for branch in ("S", "W", "T", "X"):
            arrays["clear", f"{branch}_{perm}"] = arrays["clear", branch]
    result = study.main_seed({}, arrays)
    require(result["location_votes"] == 0 and len(result["coverage_sensitive_permutations"]) == 3,
            "coverage-sensitive gate")
    for perm in perms:
        require(result["permutations"][str(perm)]["raw_pass"]
                and not result["permutations"][str(perm)]["conservative_pass"],
                "coverage-sensitive flag")
    # 1/3 and 2/3 permutations.
    failing = dict(good, A_minus_S=10)
    for passing in (1, 2):
        arrays = {}
        for index, perm in enumerate(perms):
            payload = good if index < passing else failing
            base = _fake_main_arrays(payload)
            for key, value in base.items():
                arrays[key] = value
            for branch in ("S", "W", "T", "X"):
                arrays["clear", f"{branch}_{perm}"] = base["clear", branch]
        result = study.main_seed({}, arrays)
        require(result["location_votes"] == passing, "permission vote count")
        require(result["seed_vote"] == (passing >= 2), "2/3 permutation boundary")
    # Four diffs cannot be assembled across permutations.
    arrays = {}
    supply = [
        {"A_minus_S": 20, "W_minus_S": 0, "T_minus_S": 0, "A_minus_X": 0},
        {"A_minus_S": 0, "W_minus_S": 20, "T_minus_S": 0, "A_minus_X": 0},
        {"A_minus_S": 0, "W_minus_S": 0, "T_minus_S": 20, "A_minus_X": 20},
    ]
    for perm, payload in zip(perms, supply, strict=True):
        base = _fake_main_arrays(payload)
        for key, value in base.items():
            arrays[key] = value
        for branch in ("S", "W", "T", "X"):
            arrays["clear", f"{branch}_{perm}"] = base["clear", branch]
    result = study.main_seed({}, arrays)
    require(result["location_votes"] == 0, "cross-permutation assembly leaked")
    # 3/5 and 4/5 model boundaries.
    rows = [dict(seed=i, main=dict(seed_vote=i <= 3, raw_votes=0, permutations={}))
            for i in range(1, 6)]
    require(study.main_screen(rows)["spatial_follow_up"] is False, "3/5 boundary")
    rows[3]["main"]["seed_vote"] = True
    require(study.main_screen(rows)["spatial_follow_up"] is True, "4/5 boundary")


def _histogram_checks():
    n = 4
    headers = ("A", "N", "N3", "U_minus", "P_minus")
    scores = {"clear": {}}
    arrays = {}
    pair_flags = [[1, 1, 1, 0, 0], [1, 0, 1, 0, 0]]
    flags = torch.tensor([pair_flags[0], pair_flags[0], pair_flags[1], pair_flags[1]],
                         dtype=torch.bool)
    for arm_index, arm in enumerate(headers):
        hits = torch.zeros(n, 8, dtype=torch.bool)
        hits[:, 5] = flags[:, arm_index]
        valid = torch.ones(n, 8, dtype=torch.bool)
        arrays["clear", arm] = dict(hits=hits, valid=valid,
                                    xy=torch.zeros(n, 8, 2, dtype=torch.float64))
        scores["clear"][arm] = {}
        for step in map(str, range(1, 9)):
            idx = int(step)-1
            scores["clear"][arm][step] = dict(
                double=int((hits[::2, idx] & hits[1::2, idx]).sum()),
                hits=int(hits[:, idx].sum()), valid=int(valid[:, idx].sum()),
                slow=dict(hits=int(hits[:, idx].sum())),
                fast=dict(hits=0),
            )
    signed = {key: torch.zeros(n, 8, dtype=torch.float64) for key in ("R", "L", "h")}
    negative = dict(areas=[torch.ones(n, 8, 3, dtype=torch.long)],
                    counts=[torch.zeros(n, 8, 3, dtype=torch.long)],
                    energies=[torch.zeros(n, 8, 3, dtype=torch.float64)],
                    total=[torch.zeros(n, 8, dtype=torch.float64)])
    result = study._section3(scores, arrays, signed, negative,
                             torch.tensor([True, False, True, False]))
    item = result["histograms"]["6"]
    require(sum(item["counts"]) == 2 and item["both_single_damaged"] == 2
            and item["joint_recovery"] == 1, "16-cell histogram")
    require(item["interaction_from_histogram"] == result["contrasts"]["6"]["interaction"]["double"],
            "histogram interaction mismatch")


def _replace_checks(model, probe, case, prep):
    result = study.evaluate(model, probe, case, prepared=prep)
    future = dict(case, future_frames=torch.zeros_like(case["future_frames"]))
    result_f = study.evaluate(model, probe, future, prepared=prep)
    for key in ("scores", "main", "fork_stats", "motion", "key_digests",
                "a_prediction_sha256", "compute"):
        require(result[key] == result_f[key], f"future replacement changed {key}")
    require(result["section3"]["contrasts"] == result_f["section3"]["contrasts"]
            and result["section3"]["histograms"] == result_f["section3"]["histograms"]
            and result["section3"]["signed_interaction_rms"]
            == result_f["section3"]["signed_interaction_rms"],
            "future replacement changed precomputed prediction summaries")
    require(result["section3"]["negative_regions"] != result_f["section3"]["negative_regions"],
            "future replacement did not change post-hoc region stats")
    shifted = [t+0.75 for t in case["targets"]]
    targets = dict(case, targets=shifted)
    result_t = study.evaluate(model, probe, targets, prepared=prep)
    for key in ("fork_stats", "key_digests", "a_prediction_sha256"):
        require(result[key] == result_t[key], f"target replacement changed {key}")
    require(result["section3"]["negative_regions"]
            == result_t["section3"]["negative_regions"]
            and result["section3"]["signed_interaction_rms"]
            == result_t["section3"]["signed_interaction_rms"],
            "target replacement changed prediction-derived stats")
    require(result["brightness"]["pixel_stats"] == result_t["brightness"]["pixel_stats"],
            "target replacement changed brightness inputs")
    require(result["scores"] != result_t["scores"] and result["motion"] != result_t["motion"],
            "target replacement did not change post-hoc scoring")


def self_test(device="cpu"):
    env = configure_fast(device, cpu_threads=6, batch_size=study.RULES["batch"])
    model = v7.engine.fresh(42).eval().requires_grad_(False)
    probe = v2_score.calibrate(model, list(v2_data.family(32, 32)))
    model = model.to(device).eval().requires_grad_(False)
    probe = tuple(p.to(device) for p in probe)
    energy = v7.prior.score.template_energy(probe)
    case = study.fixture.base(limit=8)
    prep = study.prepare_inputs(case)
    x = study.prev.history(case, "clean", prep).to(device)
    x_before = x.clone()
    z_a, h_a = study.prev.rollout(model, x, "A")
    z_n, h_n = study.prev.rollout(model, x, "N")
    z_old, h_old = previous.rollout(model, x, False)
    require(torch.equal(z_a, z_old) and torch.equal(h_a, h_old),
            "A changed against V7.2.0 same-device rollout")
    for z, h, mode in ((z_a, h_a, (None, None)), (z_n, h_n, ("lower", "lower"))):
        zm, hm = _manual_rollout(model, x, *mode)
        require(torch.equal(z, zm) and torch.equal(h, hm),
                "A/N changed against V7.2.1 same-device reference")
    z_u, h_u = study.rollout_continuous(model, x, True, False)
    z_p, h_p = study.rollout_continuous(model, x, False, True)
    z_n_alt, h_n_alt = study.rollout_continuous(model, x, True, True)
    require(torch.equal(z_n, z_n_alt) and torch.equal(h_n, h_n_alt),
            "continuous N changed against V7.2.1 N")
    for z, h, modes in ((z_u, h_u, ("lower", None)), (z_p, h_p, (None, "lower"))):
        zm, hm = _manual_rollout(model, x, *modes)
        require(torch.equal(z, zm) and torch.equal(h, hm),
                "continuous control changed against manual reference")
    for z, h in ((z_n, h_n), (z_u, h_u), (z_p, h_p)):
        require(torch.equal(z[:, 0], z_a[:, 0]) and torch.equal(h[:, 0], h_a[:, 0]),
                "continuous control H1 changed")
    require(torch.equal(h_p[:, 1], h_a[:, 1])
            and torch.equal(z_p[:, 1, 4:], z_a[:, 1, 4:]),
            "H2 A=P_minus invariant failed")
    _readout_equal(model, probe, energy, z_a[:, 1], z_p[:, 1])
    require(torch.equal(h_u[:, 1], h_n[:, 1])
            and torch.equal(z_u[:, 1, 4:], z_n[:, 1, 4:]),
            "H2 U_minus=N invariant failed")
    _readout_equal(model, probe, energy, z_u[:, 1], z_n[:, 1])
    require(not torch.equal(z_p[:, 2, 4:], z_a[:, 2, 4:]),
            "P_minus did not first reach learned channels at H3")
    require(torch.equal(x, x_before), "input tensor mutated")
    # Main forks: prefix, zero strength, non-mutation and invariants.
    r3 = z_a[:, 2, :4]
    keys = study.batch_keys(prep["keys"][study.PERM_SEEDS[0]], 0, len(x), device)
    z_before, h_before, r_before = z_a.clone(), h_a.clone(), r3.clone()
    variants, stats, alphas = study.build_fork_variants(r3, keys)
    require(torch.equal(z_a, z_before) and torch.equal(h_a, h_before)
            and torch.equal(r3, r_before), "fork construction mutated A/raw")
    require(max(stats["branch_max_abs_error"].values()) < 1e-6,
            "fork norm error above tolerance")
    identity_z, identity_h = study.fork_star(model, z_a, h_a, r3)
    require(torch.equal(identity_z, z_a) and torch.equal(identity_h, h_a),
            "identity fork did not reproduce A all steps")
    z_n3, h_n3 = study.fork_star(model, z_a, h_a, r3.clamp_min(0))
    require(torch.equal(z_n3[:, :3], z_a[:, :3]) and torch.equal(h_n3[:, :3], h_a[:, :3]),
            "N3 fork changed H1-H3 prefix")
    for branch in study.MAIN_BRANCHES:
        for perm in study.PERM_SEEDS:
            k = study.batch_keys(prep["keys"][perm], 0, len(x), device)
            v, _, _ = study.build_fork_variants(r3, k)
            z, h = study.fork_star(model, z_a, h_a, v[branch])
            require(torch.equal(z[:, :3], z_a[:, :3])
                    and torch.equal(h[:, :3], h_a[:, :3]),
                    "single fork changed H1-H3 prefix")
    require(torch.equal(z_a, z_before) and torch.equal(h_a, h_before)
            and torch.equal(r3, r_before), "fork rollout mutated A/raw")
    _custom_variant_checks()
    _key_checks()
    _motion_checks()
    _main_checks()
    _histogram_checks()
    # Brightness controls and recombination.
    bright = prep["brightness"]
    clean_last = case["clean"][:, 5]
    full = bright["last"]["Full"]
    bg = bright["last"]["BG"]
    fg = bright["last"]["FG"]
    require(torch.equal(torch.where(clean_last == 0, bg, fg), full),
            "BG/FG do not recombine to Full")
    changed_full = full != clean_last
    changed_bg = bg != clean_last
    changed_fg = fg != clean_last
    require(torch.equal(changed_bg | changed_fg, changed_full)
            and not bool((changed_bg & changed_fg).any()),
            "brightness masks do not partition changes")
    require(bright["stats"]["BG"]["mask_pixels"]+bright["stats"]["FG"]["mask_pixels"]
            == clean_last.numel(), "brightness mask partition")
    for name in study.BRIGHTNESS_GROUPS:
        item = bright["stats"][name]
        levels = item["increment_levels"]
        require(len({level["steps"] for level in levels}) == len(levels)
                and all(isinstance(level["steps"], int)
                        and abs(level["value"]*255-level["steps"]) < 1e-9
                        for level in levels)
                and sum(level["count"] for level in levels) == item["changed_pixels"],
                f"brightness quantized increment levels invalid for {name}")
    noisy_x = study.prev.history(case, "noisy", prep["base"]).to(device)
    z_ref, h_ref = study.prev.rollout(model, noisy_x, "A")
    z_rand_h, h_rand_h = study.prev.rollout(
        model, study.brightness_history(case, bright, "Rand").to(device), "A")
    require(torch.equal(z_ref, z_rand_h) and torch.equal(h_ref, h_rand_h),
            "Rand input differs from V7.2.1 noisy reference")
    # Three spatial regions conserve area, pixel counts and negative energy.
    area, count, energy_b, total_b = study._negative_region_batch(z_a, case, slice(None))
    require(bool((area.sum(-1) == 4096).all()), "spatial region area conservation")
    gray = F.pixel_shuffle(z_a[:, :, :4].reshape(-1, 4, 32, 32), 2).reshape(len(x), 8, 64, 64)
    require(torch.equal(count.sum(-1), (gray < 0).sum((-1, -2)).cpu()),
            "spatial region pixel conservation")
    torch.testing.assert_close(energy_b.sum(-1), total_b, atol=1e-5, rtol=1e-6)
    # Full evaluation structure, histograms and compute accounting.
    result = study.evaluate(model, probe, case, prepared=prep)
    require(set(result["scores"]["clear"]) == set([
        "A", "N", "U_minus", "P_minus", "N3",
        *[f"{b}_{p}" for p in study.PERM_SEEDS for b in study.MAIN_BRANCHES],
    ]), "clear score arms")
    require(set(result["scores"]["brightness"]) == set(study.BRIGHTNESS_GROUPS),
            "brightness score arms")
    require(result["compute"]["windows"] == len(x)*21
            and result["compute"]["future_steps"]
            == len(x)*((4+len(study.BRIGHTNESS_GROUPS))*8
                       +(1+len(study.PERM_SEEDS)*len(study.MAIN_BRANCHES))*5),
            "compute accounting")
    for step in map(str, range(1, 9)):
        hist = result["section3"]["histograms"][step]
        require(sum(hist["counts"]) == len(x)//2, "histogram denominator")
        require(hist["interaction_from_histogram"]
                == result["section3"]["contrasts"][step]["interaction"]["double"],
                "histogram interaction")
    for perm, item in result["fork_stats"].items():
        require(item["invariants_ok"] and item["norm_max_abs_error"] < 1e-6,
                f"fork stats invalid for {perm}")
        require(item["alpha"]["n"] == item["units"]
                and item["alpha_negative"]["n"] == item["negative_units"],
                "alpha count")
    rows = [dict(seed=i, **result) for i in range(1, 6)]
    require(study.main_screen(rows)["min_seeds"] == 4, "main screen shape")
    # Small post-hoc replacement checks.
    small = study.fixture.base(limit=2)
    prep_small = study.prepare_inputs(small)
    _replace_checks(model, probe, small, prep_small)
    # Tail batch and malformed ordering must fail/keep global pair mapping.
    tail = study.fixture.base(limit=26)
    prep_tail = study.prepare_inputs(tail)
    require(len(prep_tail["keys"][study.PERM_SEEDS[0]]) == 13, "tail key inventory")
    result_tail = study.evaluate(model, probe, tail, prepared=prep_tail)
    require(result_tail["scores"]["clear"]["A"]["1"]["n"] == 26
            and result_tail["scores"]["clear"]["A"]["1"]["pairs"] == 13,
            "tail batch denominator")
    require(result_tail["scores"]["clear"]["A"]["1"]["slow"]["n"] == 13
            and result_tail["scores"]["clear"]["A"]["1"]["fast"]["n"] == 13,
            "tail speed denominator")
    require(result_tail["compute"]["windows"] == 26*21
            and result_tail["compute"]["future_steps"] == 26*129
            and result_tail["key_digests"] == prep_tail["key_digests"],
            "tail compute accounting")
    bad = dict(tail, clean=tail["clean"][[0, 3, 2, 1, *range(4, 26)]])
    try:
        study.prepare_inputs(bad)
    except ValueError as exc:
        require("history row order" in str(exc), "wrong clean order error")
    else:
        raise ValueError("swapped clean rows were not rejected")
    pairs = [2, 3, 0, 1]
    bad_noise = dict(tail, noisy_last=tail["noisy_last"][pairs+list(range(4, 26))])
    try:
        study.prepare_inputs(bad_noise)
    except ValueError as exc:
        require("noise order changed for 715" in str(exc), "wrong noise order error")
    else:
        raise ValueError("swapped noisy rows were not rejected")
    return dict(
        environment=env,
        reference_match=True,
        h1_match=True,
        h2_identity=True,
        fork_prefix=True,
        zero_perturbation=True,
        norm_and_invariants=True,
        random_key_isolation=True,
        non_mutating=True,
        brightness_recombination=True,
        spatial_region_conservation=True,
        histogram_interaction=True,
        rejection_and_stride=True,
        gate_boundaries=True,
        future_independent=True,
        tail_batch=True,
        mismatch_order=True,
        archive_reads=0,
        optimizer_updates=0,
    )


def save(path, data):
    v7.v1.save(path, data)
    digest = v7.v1.digest(path)
    pin = path.with_suffix(".sha256")
    with pin.open("x") as out:
        out.write(digest+"  "+path.name+"\n")
    pin.chmod(0o400)
    require(digest == v7.v1.digest(path), "output digest changed")
    return digest


def check_anchors(rows):
    require([r["seed"] for r in rows] == study.RULES["seeds"], "missing or repeated seed")
    for name, spec in study.ANCHORS["groups"].items():
        cond = "clear" if spec["clear"] else "brightness"
        for step in ("6", "8"):
            actual = [r["scores"][cond][name][step]["double"] for r in rows]
            require(actual == spec[step],
                    f"historical anchor mismatch {name} H{step}: {actual}")
    for arm, expected in study.ANCHORS["fast_hits_h6"].items():
        actual = [r["scores"]["clear"][arm]["6"]["fast"]["hits"] for r in rows]
        require(actual == expected,
                f"historical fast-hit anchor mismatch {arm} H6: {actual}")


def _branch_name():
    value = subprocess.check_output(["git", "branch", "--show-current"],
                                    cwd=REPO, text=True).strip()
    if value:
        return value
    refs = subprocess.check_output(
        ["git", "for-each-ref", "--points-at=HEAD", "--format=%(refname:short)",
         "refs/heads"], cwd=REPO, text=True).splitlines()
    return refs[0] if len(refs) == 1 else "detached"


def run(args):
    start = perf_counter()
    out = args.out
    require(args.device == "cuda", "formal run requires CUDA; no CPU fallback")
    require(bool(getattr(args, "execute_diagnostic", False)),
            "--execute-diagnostic is required for formal run")
    require(not out.exists() and not out.is_symlink() and out.parent.is_dir()
            and all(not out.resolve().is_relative_to(p.resolve())
                    for p in (args.root, args.pins, REPO)),
            "use a fresh directory outside the archive and repo")
    require(not subprocess.check_output(["git", "status", "--porcelain"], cwd=REPO),
            "dirty checkout")
    commit = v7.protocol()["commit"]
    require(commit == args.commit, "unexpected commit")
    branch = _branch_name()
    t0 = perf_counter()
    checks = self_test(args.device)
    self_test_s = perf_counter()-t0
    t0 = perf_counter()
    audit = study.fixture.audit()
    require(audit["pairs"] == study.RULES["pairs"]
            and study.fixture.RULES["noise_seed"] == study.RULES["noise_seed"]
            and study.fixture.RULES["query_noise"] == study.RULES["last_positive"],
            "fixture changed")
    case = study.fixture.base()
    require(case["n"] == 600, "expected 600 trajectories")
    prepared = study.prepare_inputs(case)
    recomputed_keys = study.digest_keys(prepared["keys"])
    require(recomputed_keys == prepared["key_digests"], "prepared key table changed")
    audit_s = perf_counter()-t0
    t0 = perf_counter()
    blobs = archive(args.root, args.pins)
    require(sorted(blobs) == study.RULES["seeds"], "missing Clear pair")
    archive_s = perf_counter()-t0
    out.mkdir(mode=0o700)
    code_sha = {
        "motion_v722": v7.v1.digest(Path(study.__file__)),
        "motion_v722_run": v7.v1.digest(Path(__file__)),
    }
    budget = dict(
        paths_per_seed=study.RULES["budget_paths"],
        seeds=len(study.RULES["seeds"]),
        trajectories=case["n"],
        max_eight_step_windows=study.RULES["budget_windows"],
        max_future_steps=study.RULES["budget_future_steps"],
        full_paths_per_seed=study.RULES["budget_full_paths"],
        h3_forks_per_seed=study.RULES["budget_h3_forks"],
        future_steps_per_window=study.RULES["budget_full_paths"]*study.RULES["horizon"]
        +study.RULES["budget_h3_forks"]*(study.RULES["horizon"]-3),
        formula="5 seeds * 21 paths * 600 windows = 63,000; 5*600*(8*8+13*5)=387,000",
        conditions=["clear", "brightness"],
        continuous_controls=["N", "U_minus", "P_minus", "N3"],
        main_perm_seeds=list(study.PERM_SEEDS),
        main_branches=list(study.MAIN_BRANCHES),
        brightness_controls=list(study.BRIGHTNESS_GROUPS),
    )
    protocol = dict(
        version=study.VERSION, commit=commit, branch=branch,
        design_baseline_commit=DESIGN_BASE, worktree_base_commit=WORKTREE_BASE,
        v721_results_aggregate_sha256=V721_SUMMARY_SHA,
        archive_base=BASE, pins=PINS, audit=audit, rules=study.RULES,
        checks=checks, anchors=study.ANCHORS, code_sha=code_sha,
        key_digests=recomputed_keys,
        brightness_stats=prepared["brightness"]["stats"],
        noise_stats=prepared["base"]["stats"], budget=budget,
    )
    lock = out/"protocol.json"
    pin = save(lock, protocol)
    rows = []
    seed_wall_s = {}
    if args.device == "cuda":
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
    for seed in sorted(blobs):
        if args.device == "cuda":
            torch.cuda.synchronize()
        before = perf_counter()
        model, probe = deserialize(blobs[seed])
        result = study.evaluate(model.to(args.device),
                                tuple(p.to(args.device) for p in probe),
                                case, prepared=prepared)
        if args.device == "cuda":
            torch.cuda.synchronize()
        wall = perf_counter()-before
        require(result["key_digests"] == recomputed_keys,
                "key digests changed during evaluation")
        seed_wall_s[str(seed)] = wall
        rows.append(dict(seed=seed, wall_s=wall, **result))
        print("finished Clear", seed, file=sys.stderr, flush=True)
        del model, probe
    check_anchors(rows)
    require(v7.v1.digest(lock) == pin, "protocol changed")
    main_screen = study.main_screen(rows)
    compute_totals = dict(full_paths=0, h3_forks=0, paths=0, trajectories=0,
                          windows=0, future_steps=0)
    for row in rows:
        for key in compute_totals:
            compute_totals[key] += int(row.get("compute", {}).get(key, 0))
    require(compute_totals["windows"] <= study.RULES["budget_windows"],
            "window budget exceeded")
    require(compute_totals["future_steps"] <= study.RULES["budget_future_steps"],
            "future-step budget exceeded")
    memory = None
    if args.device == "cuda":
        torch.cuda.synchronize()
        memory = dict(allocated=torch.cuda.max_memory_allocated(),
                      reserved=torch.cuda.max_memory_reserved())
    stage_wall_s = dict(self_test_s=self_test_s, audit_s=audit_s,
                        archive_s=archive_s, seed_wall_s=seed_wall_s,
                        total_s=perf_counter()-start)
    summary = dict(
        protocol_pin=pin, commit=commit, branch=branch,
        design_baseline_commit=DESIGN_BASE, worktree_base_commit=WORKTREE_BASE,
        v721_results_aggregate_sha256=V721_SUMMARY_SHA, code_sha=code_sha,
        optimizer_updates=0,
        environment=checks.get("environment", {}), rules=study.RULES,
        seeds=list(study.RULES["seeds"]), budget=budget,
        anchors=study.ANCHORS, anchors_verified=True,
        clear_pairs_verified=len(blobs), key_digests=recomputed_keys,
        brightness_stats=prepared["brightness"]["stats"],
        compute_counts=compute_totals, main_screen=main_screen,
        runs=rows, cuda_peak_bytes=memory, stage_wall_s=stage_wall_s, exit_code=0,
    )
    digest = save(out/"summary.json", summary)
    return dict(protocol_sha256=pin, summary_sha256=digest,
                main_screen=main_screen, compute_counts=compute_totals,
                stage_wall_s=stage_wall_s, cuda_peak_bytes=memory, exit_code=0)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    stages = parser.add_subparsers(dest="stage")
    check = stages.add_parser("self-test", allow_abbrev=False)
    check.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    diag = stages.add_parser("run", allow_abbrev=False)
    for key in ("root", "pins", "out"):
        diag.add_argument("--"+key, type=Path, required=True)
    diag.add_argument("--commit", required=True)
    diag.add_argument("--device", required=True, choices=("cuda",))
    diag.add_argument("--execute-diagnostic", required=True, action="store_true")
    args = parser.parse_args(argv)
    result = run(args) if args.stage == "run" else self_test(getattr(args, "device", "cpu"))
    print(json.dumps(result, allow_nan=False))


if __name__ == "__main__":
    main()
