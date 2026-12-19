# SPDX-FileCopyrightText: 2026 ljm-233
# SPDX-License-Identifier: AGPL-3.0-only
"""Repeated visits with a known camera dropout. Frozen model, public scenes only."""
from time import perf_counter
import torch

from experiments import motion_v710 as old
from experiments.motion_v710 import v7, require
from experiments.observation_memory import Ledger, Observation, Scope

RULES = dict(radius_m=.25, pairs=300, min_gain_pairs=15, min_valid=570, min_seeds=4,
             visits=3, centers_m=(*old.CENTERS, (27, 54)), query_noise=0.06,
             distance="pixel SSE, latest tie", horizon_s=2)
MODES = ("content", "latest", "far", "empty")
COMPARISONS = {"content": ("recent", "latest", "far", "empty"),
               "state_content": ("state", "state_latest", "state_far", "state_empty")}


def tensor(rows):
    return torch.frombuffer(bytearray().join(rows), dtype=torch.uint8).view(-1, 1, 64, 64).float()/255


def retrieve(history, current, missing):
    chosen, indices, timings = {}, {}, {}
    for mode in MODES:
        chosen[mode], indices[mode], timings[mode] = [], [], 0.
    ledger = Ledger()
    for i, (past, frame) in enumerate(zip(history, current, strict=True)):
        key = Scope("clear", "public", "revisit", str(i))
        for j, raw in enumerate(past):
            ledger.append(key, Observation(j-6, j-6, raw, True, j//2))
        ledger.append(key, Observation(0, 0, frame, True, 3))
        ledger.append(key, Observation(1, 1, missing[i], False, 3))
        for mode in MODES:
            start = perf_counter()
            pair = ledger.recall(key, 1, mode)
            timings[mode] += perf_counter()-start
            if mode == "empty":
                require(pair is None, "nonempty null")
                continue
            a, b = pair
            require(a.time+1 == b.time < 0, "invalid replay")
            chosen[mode].append(a.pixels)
            indices[mode].append(b.visit)
        ledger.clear(key)
    return {k: tensor(v) for k, v in chosen.items() if v}, indices, timings


def fixture(noisy):
    # Three locations per episode. Counterbalance the matching visit across all slots.
    pts, _ = old.public(RULES["centers_m"])
    visits = old.raster(pts[:, 3:5])
    data = (visits*255).round().byte().reshape(3, 200, 2, -1)
    past, slots = [], []
    for site in range(3):
        for j in range(200):
            slot = (j//2+site) % 3
            slots.append(slot)
            clips = [data[k, j if k == site else (37*(j//2)+11*k) % 200]
                     for k in range(3)]
            order = [(site+i-slot) % 3 for i in range(3)]
            past.append([bytes(x.tolist()) for k in order for x in clips[k]])
    query = visits[:, 1]
    if noisy:
        noise = torch.rand((300, 1, 64, 64), generator=torch.Generator().manual_seed(711))
        query = old.camera(query, noise.repeat_interleave(2, 0)*RULES["query_noise"])
    current = [bytes(x.tolist()) for x in (query*255).round().byte().flatten(1)]
    gray = [bytes([127])*4096]*600
    replay, indices, timings = retrieve(past, current, gray)
    counts = {k: sum(a == b for a, b in zip(ids, slots)) for k, ids in indices.items()}
    require(counts == dict(content=600, latest=200, far=0, empty=0), "unexpected key recovery")
    target = pts[:, 4]+2*(pts[:, 4]-pts[:, 3])
    require(torch.equal(query[::2], query[1::2]) and
            ((target[::2]-target[1::2]).float().norm(dim=1) >= 4).all(), "invalid twins")
    history = tensor([x for row in past for x in row]).unflatten(0, (600, 6))
    for i in range(0, 600, 2):
        require([j for j in range(6) if past[i][j] != past[i+1][j]] == [2*slots[i]], "side cue")
    pixel = v7.v1.pixel_position((tensor(current) > .5).float())
    prior = v7.v1.pixel_position(replay["content"])
    require(torch.equal(pixel+2*(pixel-prior), target/2), "retrieved pixel check")
    return dict(history=history, query=tensor(current), replay=replay, target=target/2,
                visible=old.raster(pts[:, 4]+pts[:, 4]-pts[:, 3]), slots=torch.tensor(slots),
                slow=(pts[:, 4]-pts[:, 3]).abs().sum(1) == 1,
                audit=dict(recalled=counts, lookup_s=timings, observation_bytes_per_episode=8*4096,
                           pixel_hits=600, pairs=300))


def audit():
    reserved = {v7.base.frame_hash(q) for center in (*v7.data.ANCHORS, v7.data.FIXTURE)
                for path in v7.data.family(*center) for q in path}
    frames = {v7.base.frame_hash(q) for center in RULES["centers_m"]
              for path in v7.data.family(*center) for q in path[3:7]}
    require(not frames & reserved, "V7.0 clean overlap")
    return dict(v7_clean_overlap=0, clean_frames=len(frames), reuses_v710_locations=True)


def forward(model, history, query, replay):
    # Recurrent baseline consumes every survey in order. Recall is an extra
    # phase-aligned update, never a claim that the visits are consecutive.
    z = model.encode_frame(query)
    zero = z.new_zeros(len(z), model.hidden_channels, model.FEATURE_SIDE, model.FEATURE_SIDE)
    h = zero
    for frame in history.unbind(1):
        h = model._update(model.encode_frame(frame), h, None)
    first = old.advance(model, z, h)
    out = {}
    for prefix, initial in (("", zero), ("state_", h)):
        for mode, prior in dict(replay, empty=None).items():
            start = initial if prior is None else model._update(model.encode_frame(prior), initial, None)
            one = old.advance(model, z, start)
            out[prefix+mode] = old.advance(model, one.forecast, one.memory).forecast
    out["recent"] = old.advance(model, *old.advance(model, z, zero)).forecast
    out["state"] = old.advance(model, *first).forecast
    for a, b in (("recent", "empty"), ("state", "state_empty")):
        require(torch.equal(out[a], out[b]), "null slots changed predictions")
    return out


def summarize(xys, case):
    target = case["target"]
    hits, result = {}, {}
    for key, xy in xys.items():
        ok = old.hit(xy, target)
        both = hits[key] = ok[::2] & ok[1::2]
        stats = old.report(xy, target)
        stats.update(double=int(both.sum()), by_slot=[int(both[case["slots"][::2] == i].sum())
                                                      for i in range(3)])
        for name, mask in (("slow", case["slow"]), ("fast", ~case["slow"])):
            stats[name] = old.report(xy[mask], target[mask])
            stats[name]["double"] = int(both[mask[::2]].sum())
        if key != "visible_state":
            # Same evidence, opposite relaunch. Do not rerun or select between targets.
            stale = old.hit(xy, target.reshape(-1, 2, 2).flip(1).reshape(-1, 2))
            require(not (ok & stale).any(), "incompatible answers")
            stats.update(stale_hits=int(stale.sum()), stale_double=int((stale[::2] & stale[1::2]).sum()))
        result[key] = stats
    require(result["recent"]["double"] == 0, "ambiguous suffix leak")
    contrasts = {}
    for strategy, controls in COMPARISONS.items():
        a = hits[strategy]
        contrasts[strategy] = {b: dict(gained=int((a & ~hits[b]).sum()), lost=int((~a & hits[b]).sum()),
                                      net=int(a.sum()-hits[b].sum())) for b in controls}
    return dict(metrics=result, contrasts=contrasts)


@torch.inference_mode()
def evaluate(model, probe, fixtures):
    require(not model.training and not any(p.requires_grad for p in model.parameters()), "unfrozen")
    energy = v7.prior.score.template_energy(probe)
    cases = {}
    for name, case in fixtures.items():
        rows = {}
        for i in range(0, len(case["query"]), 24):
            sl = slice(i, i+24)
            past, q = case["history"][sl], case["query"][sl]
            out = forward(model, past, q, {k: v[sl] for k, v in case["replay"].items()})
            visible = torch.cat((past, q[:, None], case["visible"][sl, None]), 1)
            out["visible_state"] = model(visible, 1)[:, 0]
            for k, z in out.items():
                rows.setdefault(k, []).append(old.decode(probe, energy, z))
        cases[name] = summarize({k: torch.cat(v) for k, v in rows.items()}, case)
    return cases


def assess(cases):
    require(set(cases) == {"clean", "noise"}, "incomplete conditions")
    return {k: all(c["metrics"][k]["valid"] >= RULES["min_valid"] and
                   all(c["contrasts"][k][b]["net"] >= RULES["min_gain_pairs"] for b in controls)
                   for c in cases.values()) for k, controls in COMPARISONS.items()}


def screen(rows):
    require([r["seed"] for r in rows] == list(range(1, 6)), "seed inventory")
    counts = {k: sum(r["assessment"][k] for r in rows) for k in COMPARISONS}
    return dict(support=counts, follow_up=counts["content"] >= RULES["min_seeds"],
                recurrent_follow_up=counts["state_content"] >= RULES["min_seeds"])
