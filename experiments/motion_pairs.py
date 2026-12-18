# SPDX-FileCopyrightText: 2026 ljm-233
# SPDX-License-Identifier: AGPL-3.0-only
"""Two-frame free flight. Integer indices below count half-metres, never pixels."""
from fractions import Fraction as F
from functools import lru_cache
from hashlib import sha256
from itertools import product

from experiments.exact_zero_g import State, advance
from experiments.physical_frames import render_exact_frame, require_physical_frame


def centers(tiles):
    for tile in tiles:
        for x, y in product(range(14, 19), repeat=2):
            yield (32 * (tile % 4) + x, 32 * (tile // 4) + y)


def windows(tiles):
    # One family contains every window in a tile, including both signs and speeds.
    for x, y in centers(tiles):
        for v in (1, 2):
            for dx, dy in ((v, 0), (-v, 0), (0, v), (0, -v)):
                yield tuple((x + h*dx, y + h*dy) for h in range(-1, 6))


@lru_cache(maxsize=8192)
def frame(point):
    return require_physical_frame(render_exact_frame(*(F(i, 2) for i in point)))


def ambiguous_control():
    # Both histories are identical. Even the first target image is identical.
    def branch(sign):
        return [render_exact_frame(32 + h*F(sign, 32), 32).pixels for h in range(-1, 6)]
    left, right = branch(-1), branch(1)
    if left[:3] != right[:3] or left[-1] == right[-1]:
        raise ValueError("Recheck the subpixel alias control against this renderer")
    return {"identical_inputs": 2, "one_step_gap_m": 1/16, "five_step_gap_m": 5/16}


def audit(groups):
    # Hash the actual ordered gray8 bytes. FP32 division by 255 is injective here.
    owner, histories, pixels = {}, set(), {}
    counts = {}
    for split, tiles in groups.items():
        digest = sha256()
        count = 0
        for path in windows(tiles):
            a, b = path[:2]
            state = State(F(a[0], 2), F(a[1], 2), F(b[0]-a[0], 2), F(b[1]-a[1], 2))
            for x, y in path[1:]:
                step = advance(state, 1)
                state = step.state
                if step.events or (2*state.x, 2*state.y) != (x, y):
                    raise ValueError("trajectory disagrees with free flight")
            keys = []
            for point in path:
                if not all(2 < i < 126 for i in point):
                    raise ValueError("contact or out of bounds")
                key = sha256(frame(point)).digest()
                if owner.setdefault(key, split) != split:
                    raise ValueError("frame crosses splits")
                if pixels.setdefault(key, point) != point:
                    raise ValueError("quantization collision in main grid")
                keys.append(key)
                digest.update(key)
            history = tuple(keys[:2])
            if history in histories:
                raise ValueError("duplicate effective input")
            histories.add(history)
            count += 1
        counts[split] = {"windows": count, "ordered_frames_sha256": digest.hexdigest()}
    return {"splits": counts, "distinct_inputs": len(histories),
            "distinct_frames": len(owner), "alias_control": ambiguous_control()}
