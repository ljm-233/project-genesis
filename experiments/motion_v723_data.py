# SPDX-FileCopyrightText: 2026 ljm-233
# SPDX-License-Identifier: AGPL-3.0-only
"""V7.2.3 public families and bounded history isolation audit."""
from fractions import Fraction
from secrets import SystemRandom

from experiments import motion_v61_data as v61
from experiments import motion_v716_data as v716
from experiments import motion_v7_data as v7
from experiments.exact_zero_g import State, advance
from experiments.motion_v2_data import frame_hash, ordered_hash, require

SIZES = {"train": 4, "calibration": 1, "evaluation": 3}
ANCHORS = ((28, 36), (52, 24), (40, 30), (24, 12),
           (12, 40), (40, 52), (36, 18), (21, 24))
PAIR_VELS = v716.PAIR_VELS
HORIZON = 8
NOISE_SCALE = .06
TRAIN_HISTORY = 6
TRAIN_FUTURE = slice(6, 11)
EVAL_FUTURE = slice(5, 13)
PARITY_CENTER = (32, 32)
PARITY_MAIN_PAIRS = 12
PARITY_TAIL_PAIRS = 1
REFERENCE_EXTRA_CENTERS = ((32, 32), (37, 10), (10, 27), (27, 54), (54, 37))
# Design §4 public audit constants (deterministic on this public generator).
EXPECTED_DISTINCT_FRAMES = 3080
EXPECTED_FRAMES_PER_FAMILY = 385
EXPECTED_HISTORIES = 1600
EXPECTED_HISTORICAL_FRAME_OVERLAP = 2962


def family(x, y):
    """Reuse V7.1.6 public half-metre family generator on an explicit anchor."""
    yield from v716.family(x, y)


def paths_for(ids):
    return [p for i in ids for p in family(*ANCHORS[i])]


def validate_groups(groups):
    require(set(groups) == set(SIZES), "unexpected split names")
    for name, count in SIZES.items():
        require(isinstance(groups[name], list) and len(groups[name]) == count,
                f"wrong family count for {name}")
    ids = [i for group in groups.values() for i in group]
    require(all(type(i) is int and 0 <= i < len(ANCHORS) for i in ids)
            and sorted(ids) == list(range(len(ANCHORS))),
            "missing, repeated or invalid family")


def draw_groups():
    ids = SystemRandom().sample(range(len(ANCHORS)), len(ANCHORS))
    return dict(train=ids[:4], calibration=ids[4:5], evaluation=ids[5:])


def history_points(path):
    """Six-frame evaluation history ending at p[4]."""
    vx, vy = path[4][0]-path[3][0], path[4][1]-path[3][1]
    return ((path[4][0]-5*vx, path[4][1]-5*vy), *path[:5])


def hashes(paths):
    require(all(len(p) >= 14 for p in paths), "short path")
    return dict(
        parent=ordered_hash(paths),
        prefix=ordered_hash(p[:5] for p in paths),
        training=ordered_hash(p[:11] for p in paths),
        train_history=ordered_hash(p[:TRAIN_HISTORY] for p in paths),
        eval_history=ordered_hash(history_points(p) for p in paths),
        targets={str(h): ordered_hash((p[4+h],) for p in paths)
                 for h in range(1, HORIZON+1)},
    )


def checked(plan, split):
    require(split in SIZES, "unknown split")
    paths = paths_for(plan["groups"][split])
    require(hashes(paths) == plan["frame_sha256"][split],
            "split or renderer digest changed")
    return paths


def pairs_for(ids):
    """300 fast/slow opposite pairs (600 paths) from three whole evaluation families."""
    require(len(ids) == 3 and len(set(ids)) == 3, "need three whole families")
    out = []
    for index in ids:
        paths = list(family(*ANCHORS[index]))
        by = {(p[4], (p[4][0]-p[3][0], p[4][1]-p[3][1])): p for p in paths}
        for p4 in sorted({p[4] for p in paths}):
            for v1, v2 in PAIR_VELS:
                out.extend((by[(p4, v1)], by[(p4, v2)]))
    require(len(out) == 600 and len({tuple(p) for p in out}) == 600,
            "wrong pair inventory")
    return out


def _pairs_for_center(center):
    paths = list(family(*center))
    by = {(p[4], (p[4][0]-p[3][0], p[4][1]-p[3][1])): p for p in paths}
    out = []
    for p4 in sorted({p[4] for p in paths}):
        for v1, v2 in PAIR_VELS:
            out.extend((by[(p4, v1)], by[(p4, v2)]))
    require(len(out) == 200 and len({tuple(p) for p in out}) == 200,
            "wrong parity pair inventory")
    return out


def parity_paths():
    """Public center (32,32): 12 fast/slow pairs for batch 24 plus one disjoint tail pair."""
    ordered = _pairs_for_center(PARITY_CENTER)
    main = ordered[:2*PARITY_MAIN_PAIRS]
    tail = ordered[-2*PARITY_TAIL_PAIRS:]
    require(len(main) == 24 and len(tail) == 2
            and not ({tuple(p) for p in main} & {tuple(p) for p in tail}),
            "parity main/tail overlap")
    return dict(center=PARITY_CENTER, main=main, tail=tail,
                main_pairs=PARITY_MAIN_PAIRS, tail_pairs=PARITY_TAIL_PAIRS)


def motion_type(path):
    cx, cy = path[4]
    return tuple((x-cx, y-cy) for x, y in path)


def reference_centers():
    return (*v7.ANCHORS, *v716.ANCHORS, *REFERENCE_EXTRA_CENTERS)


def historical_reference():
    """Public history reference set from V7.0/V7.1.6 candidate centres and five extra centres.

    Frames are validated individually so a partially out-of-bounds reference
    path still contributes every valid frame, history, and sliding window.
    """
    train_histories, eval_histories, windows, frames = set(), set(), set(), set()
    valid_paths = 0
    partial_paths = 0
    skipped_invalid_paths = 0
    invalid_frames = 0
    for center in reference_centers():
        for path in v7.family(*center):
            hashed = []
            any_invalid = False
            for point in path:
                try:
                    hashed.append(frame_hash(point))
                except ValueError:
                    hashed.append(None)
                    any_invalid = True
                    invalid_frames += 1
            if any_invalid:
                skipped_invalid_paths += 1
            else:
                valid_paths += 1
            valid_frames = [h for h in hashed if h is not None]
            frames.update(valid_frames)
            if any_invalid and valid_frames:
                partial_paths += 1
            first = hashed[:TRAIN_HISTORY]
            if all(h is not None for h in first):
                train_histories.add(tuple(first))
            for i in range(len(hashed)-TRAIN_HISTORY+1):
                window = hashed[i:i+TRAIN_HISTORY]
                if all(h is not None for h in window):
                    windows.add(tuple(window))
            eval_hashed = []
            for point in history_points(path):
                try:
                    eval_hashed.append(frame_hash(point))
                except ValueError:
                    eval_hashed.append(None)
            if all(h is not None for h in eval_hashed):
                eval_histories.add(tuple(eval_hashed))
    require(valid_paths > 0 or partial_paths > 0, "empty historical reference")
    return dict(
        centers_m=[list(c) for c in reference_centers()],
        valid_paths=valid_paths, skipped_invalid_paths=skipped_invalid_paths,
        partial_invalid_paths=partial_paths, invalid_frames=invalid_frames,
        frames=frames, train_histories=train_histories,
        eval_histories=eval_histories, windows=windows,
    )


def _prior_frames_with_v716_mothers():
    frames = set(v716._historical_frames())
    added = 0
    for center in v716.ANCHORS:
        for path in v716.family(*center):
            for point in path:
                try:
                    digest = frame_hash(point)
                except ValueError:
                    continue
                if digest not in frames:
                    frames.add(digest)
                    added += 1
    return frames, added


def audit():
    """Public-only audit of frames, histories, old sliding windows and motion types."""
    reference = historical_reference()
    prior_frames, prior_added = _prior_frames_with_v716_mothers()
    seen_frames, seen_points = set(), set()
    train_histories, eval_histories = set(), set()
    train_history_union, eval_history_union = set(), set()
    motion_types = set()
    per_anchor = {}
    totals = {
        name: [0, 0] for name in
        ("all", "train_input", "eval_history", "train_future", "eval_future")
    }
    for anchor in ANCHORS:
        paths = list(family(*anchor))
        require(len(paths) == 200 and all(len(p) == 14 for p in paths),
                "wrong family size")
        points = {q for p in paths for q in p}
        require(len(points) == EXPECTED_FRAMES_PER_FAMILY
                and all(2 <= x <= 126 and 2 <= y <= 126 for x, y in points),
                "bounds or unique points")
        for left, right in zip(paths[::2], paths[1::2], strict=True):
            require(left[4] == right[4] and left[3] == right[5] and left[5] == right[3]
                    and left[3] != right[3], "opposite training pair mismatch")
        for path in paths:
            (x0, y0), (x1, y1) = path[:2]
            state = State(*(Fraction(v, 2) for v in (x0, y0, x1-x0, y1-y0)))
            for point in path[1:]:
                step = advance(state)
                state = step.state
                require(not step.events and (2*state.x, 2*state.y) == point,
                        "physics mismatch")
            # The padded first evaluation-history frame must obey the same
            # exact constant-velocity physics and bounds as the mother frames.
            padded = history_points(path)[0]
            require(2 <= padded[0] <= 126 and 2 <= padded[1] <= 126,
                    "padded first frame bounds")
            vx, vy = path[4][0]-path[3][0], path[4][1]-path[3][1]
            padded_state = State(Fraction(padded[0], 2), Fraction(padded[1], 2),
                                 Fraction(vx, 2), Fraction(vy, 2))
            padded_step = advance(padded_state)
            require(not padded_step.events
                    and (2*padded_step.state.x, 2*padded_step.state.y) == path[0],
                    "padded first frame physics")
        hash_by_point = {q: frame_hash(q) for q in points}
        frames = set(hash_by_point.values())
        require(len(frames) == len(points), "quantization collision")
        require(frames.isdisjoint(seen_frames) and points.isdisjoint(seen_points),
                "inter-family overlap")
        seen_frames.update(frames)
        seen_points.update(points)
        motion_types.update(motion_type(p) for p in paths)
        for path in paths:
            h = tuple(hash_by_point[q] for q in path)
            train_histories.add(h[:TRAIN_HISTORY])
            train_history_union.add(h[:TRAIN_HISTORY])
            eval_h = tuple(frame_hash(q) for q in history_points(path))
            eval_histories.add(eval_h)
            eval_history_union.add(eval_h)
        categories = {
            "all": points,
            "train_input": {q for p in paths for q in p[:TRAIN_HISTORY]},
            "eval_history": {q for p in paths for q in history_points(p)},
            "train_future": {q for p in paths for q in p[TRAIN_FUTURE]},
            "eval_future": {q for p in paths for q in p[EVAL_FUTURE]},
        }
        row = {}
        for name, set_points in categories.items():
            hashes_in = {hash_by_point[q] for q in set_points}
            hit = len(hashes_in & prior_frames)
            totals[name][0] += len(hashes_in)
            totals[name][1] += hit
            row[name] = dict(
                distinct=len(hashes_in), historical_overlap=hit,
                historical_overlap_ratio=hit/len(hashes_in) if hashes_in else 0.)
        per_anchor[f"{anchor[0]},{anchor[1]}"] = row
    require(len(seen_frames) == EXPECTED_DISTINCT_FRAMES, "wrong total distinct frames")
    require(len(train_histories) == EXPECTED_HISTORIES
            and len(eval_histories) == EXPECTED_HISTORIES, "wrong history inventory")
    require(not (train_history_union & reference["train_histories"]),
            "new train history overlaps historical train reference")
    require(not (eval_history_union & reference["eval_histories"]),
            "new eval history overlaps historical eval reference")
    require(not (train_history_union & reference["eval_histories"]),
            "new train history overlaps historical eval reference")
    require(not (eval_history_union & reference["train_histories"]),
            "new eval history overlaps historical train reference")
    historical_overlap = len(seen_frames & prior_frames)
    require(historical_overlap == EXPECTED_HISTORICAL_FRAME_OVERLAP,
            "historical frame overlap changed")
    old_window_overlap_train = len(train_history_union & reference["windows"])
    old_window_overlap_eval = len(eval_history_union & reference["windows"])
    old_window_overlap = len((train_history_union | eval_history_union)
                             & reference["windows"])
    require(len(motion_types) == 8, "unexpected motion type inventory")
    historical_types = {motion_type(p) for p in v7.family(*v7.ANCHORS[0])}
    require(historical_types == motion_types, "motion types changed")
    overlap = {
        name: dict(
            distinct=values[0], historical_overlap=values[1],
            historical_overlap_ratio=values[1]/values[0] if values[0] else 0.)
        for name, values in totals.items()
    }
    return dict(
        anchors_m=[list(a) for a in ANCHORS], families=len(ANCHORS),
        paths_per_family=200, unique_points_per_family=EXPECTED_FRAMES_PER_FAMILY,
        distinct_frames=len(seen_frames), inter_family_overlap=0,
        historical_public_frames=len(prior_frames),
        historical_public_frames_added_v716_mothers=prior_added,
        historical_single_frame_overlap=dict(
            distinct=len(seen_frames), overlap=historical_overlap,
            ratio=historical_overlap/len(seen_frames)),
        historical_reference=dict(
            centers_m=reference["centers_m"],
            valid_paths=reference["valid_paths"],
            skipped_invalid_paths=reference["skipped_invalid_paths"],
            partial_invalid_paths=reference["partial_invalid_paths"],
            invalid_frames=reference["invalid_frames"],
            train_histories=dict(
                distinct=len(train_histories),
                reference_distinct=len(reference["train_histories"]),
                overlap=len(train_history_union & reference["train_histories"]),
                overlap_old_eval=len(train_history_union & reference["eval_histories"])),
            eval_histories=dict(
                distinct=len(eval_histories),
                reference_distinct=len(reference["eval_histories"]),
                overlap=len(eval_history_union & reference["eval_histories"]),
                overlap_old_train=len(eval_history_union & reference["train_histories"])),
            train_eval_history_intersection=len(train_history_union & eval_history_union),
            old_full_windows=dict(
                reference_distinct=len(reference["windows"]),
                overlap_union=old_window_overlap,
                overlap_train=old_window_overlap_train,
                overlap_eval=old_window_overlap_eval),
        ),
        overlap=overlap, per_family=per_anchor,
        motion_types=dict(
            unique=len(motion_types), historical=len(historical_types),
            overlap=len(motion_types & historical_types), ratio=1.0,
            unavoidable=True,
            reason="each family is a translation of the same 200 public trajectories; 8 relative motion types"),
        pairing=dict(
            training="same-speed opposite-direction adjacent pairs; training noise shares within these pairs",
            evaluation="fast/slow opposite-direction pairs from PAIR_VELS; evaluation noise shares within these pairs",
            changed=False),
        parity=dict(
            center_m=list(PARITY_CENTER), main_paths=2*PARITY_MAIN_PAIRS,
            tail_paths=2*PARITY_TAIL_PAIRS,
            main_fast_slow_pairs=PARITY_MAIN_PAIRS,
            tail_fast_slow_pairs=PARITY_TAIL_PAIRS),
        unavoidable_historical_overlap=True,
        padded_first_frame_physics=True,
    )
