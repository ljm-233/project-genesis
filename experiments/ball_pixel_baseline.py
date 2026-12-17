# SPDX-FileCopyrightText: 2026 ljm-233
# SPDX-License-Identifier: AGPL-3.0-only
"""No-learning, pixel-only constant-velocity baseline for the fixed ball renderer.

The rendered foreground is a known radius-2 disk. At a wall a clipped
disk's raw center of mass drifts inwards. Its opposite extreme is still
visible on a diameter, so the known radius recovers that coordinate
without any simulator state or fitted parameters. This observation
correction does NOT reflect, clamp or otherwise fix future predictions.
"""

from dataclasses import dataclass

from .ball import SIZE, Point
from .ball_frames import RADIUS, TEST_HORIZON, ModelInput, render_frame


class UnsupportedFrame(ValueError):
    """The image is outside the known single binary disk rendering contract."""


@dataclass(frozen=True, slots=True)
class DiskEstimate:
    raw_centroid: tuple[float, float]
    corrected_center: Point
    clipped_axes: tuple[bool, bool]


def estimate_disk(frame: bytes) -> DiskEstimate:
    """Read a row-major grayscale frame, or reject it without a fallback guess."""
    if type(frame) is not bytes or len(frame) != SIZE * SIZE:
        raise UnsupportedFrame("expected one 64x64 byte frame")
    if frame.count(0) + frame.count(255) != len(frame):
        raise UnsupportedFrame("expected binary foreground pixels")

    foreground = [(i % SIZE, i // SIZE) for i, value in enumerate(frame) if value]
    if not foreground or len(foreground) > (2 * RADIUS + 1) ** 2:
        raise UnsupportedFrame("expected exactly one rendered ball")
    xs, ys = zip(*foreground)
    guess = []
    for axis in (xs, ys):
        low, high = min(axis), max(axis)
        if low == 0:
            guess.append(high - RADIUS)
        elif high == SIZE - 1:
            guess.append(low + RADIUS)
        else:
            guess.append((low + high) // 2)
    center = guess[0], guess[1]
    # Verify the whole mask. Multiple objects, odd shapes and missing
    # pixels are unsupported, not zero-valued position samples.
    if not all(0 <= v < SIZE for v in center) or render_frame(center) != frame:
        raise UnsupportedFrame("expected exactly one rendered ball")

    n = len(foreground)
    return DiskEstimate(
        (sum(xs) / n, sum(ys) / n),
        center,
        tuple(v < RADIUS or v >= SIZE - RADIUS for v in center),
    )


def predict_constant_velocity(
    model_input: ModelInput, *, raw_centroid: bool = False
) -> tuple[tuple[float, float], ...]:
    """Roll out one observed displacement; use action sequence length only."""
    if not isinstance(model_input, ModelInput) or len(model_input.context_frames) != 2:
        raise ValueError("expected two context frames and a rollout length")
    horizon = len(model_input.actions)
    if not 1 <= horizon <= TEST_HORIZON:
        raise ValueError("unsupported rollout length")

    first, second = map(estimate_disk, model_input.context_frames)
    if raw_centroid:
        (px, py), (x, y) = first.raw_centroid, second.raw_centroid
    else:
        (px, py), (x, y) = first.corrected_center, second.corrected_center
    return tuple((x + t * (x - px), y + t * (y - py)) for t in range(1, horizon + 1))
