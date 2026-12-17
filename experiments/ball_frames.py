# SPDX-FileCopyrightText: 2026 ljm-233
# SPDX-License-Identifier: AGPL-3.0-only
"""Experiment 01 data only: CPU ball frames on the Experiment 00 cohorts."""

from collections.abc import Iterator
from dataclasses import dataclass
from random import Random

from .ball import HORIZONS, SIZE, Episode, Point, episode


DATA_VERSION = "exp01-ball-frames-v1"
DEFAULT_SEED = 42
TEST_HORIZON = max(HORIZONS)
RADIUS = 2
_DISK = tuple(
    (dx, dy)
    for dy in range(-RADIUS, RADIUS + 1)
    for dx in range(-RADIUS, RADIUS + 1)
    if dx * dx + dy * dy <= RADIUS * RADIUS
)


@dataclass(frozen=True, slots=True)
class ModelInput:
    """The predictor can receive only these two observed frames and planned actions."""

    context_frames: tuple[bytes, bytes]
    actions: tuple[Point, ...]


@dataclass(frozen=True, slots=True)
class RolloutWindow:
    """Pass model_input to the predictor; target_frames are for the objective only."""

    model_input: ModelInput
    target_frames: tuple[bytes, ...]


@dataclass(frozen=True, slots=True)
class VisualEpisode:
    """An entire source trajectory, rendered but not yet cut into model windows."""

    frames: tuple[bytes, ...]
    actions: tuple[Point, ...]

    def window(self, *, start: int, horizon: int) -> RolloutWindow:
        """Use the two frames ending at start; action[start] produces frame[start+1]."""
        if len(self.frames) != len(self.actions) + 1:
            raise ValueError("a visual episode needs one more frame than action")
        if (type(start) is not int or type(horizon) is not int
                or start < 1 or horizon < 1 or start + horizon > len(self.actions)):
            raise ValueError("rollout window must fit within one trajectory")
        end = start + horizon
        return RolloutWindow(
            ModelInput((self.frames[start - 1], self.frames[start]), self.actions[start:end]),
            self.frames[start + 1:end + 1],
        )


@dataclass(frozen=True, slots=True)
class EvaluationLabels:
    """Truth for the holdout evaluator, never part of a model input/window."""

    positions: tuple[Point, ...]
    hits: tuple[bool, ...]


def render_frame(center: Point) -> bytes:
    """Render one 64×64 single-channel frame as row-major bytes (row y, col x)."""
    x, y = center
    if type(x) is not int or type(y) is not int or not (0 <= x < SIZE and 0 <= y < SIZE):
        raise ValueError("ball center is outside the integer grid")
    pixels = bytearray(SIZE * SIZE)
    for dx, dy in _DISK:
        col, row = x + dx, y + dy
        if 0 <= col < SIZE and 0 <= row < SIZE:
            pixels[row * SIZE + col] = 255
    return bytes(pixels)


def render_episode(source: Episode) -> VisualEpisode:
    """Drop source centers after rendering and never read its hit labels."""
    if len(source.points) != len(source.actions) + 1:
        raise ValueError("a source episode needs one more point than action")
    actions = tuple((ax, ay) for ax, ay in source.actions)
    if any(type(axis) is not int or not -1 <= axis <= 1 for action in actions for axis in action):
        raise ValueError("impulses must be integer grid steps in [-1, 1]")
    return VisualEpisode(tuple(map(render_frame, source.points)), actions)


def _source_episodes(split: str, seed: int) -> Iterator[Episode]:
    if type(seed) is not int or seed < 0:
        raise ValueError("seed must be a non-negative integer")
    if split == "train":
        lane, count, steps = 0, 256, 64
    elif split == "test":
        lane, count, steps = 1, 100, TEST_HORIZON + 1
    else:
        raise ValueError("split must be train or test")
    rng = Random(2 * seed + lane)
    for _ in range(count):
        yield episode(rng, steps)


def iter_visual_episodes(split: str, *, seed: int = DEFAULT_SEED) -> Iterator[VisualEpisode]:
    """Yield complete episodes in simulator order, one at a time, before windowing."""
    for source in _source_episodes(split, seed):
        yield render_episode(source)


def iter_evaluation_labels(*, seed: int = DEFAULT_SEED) -> Iterator[EvaluationLabels]:
    """Yield test labels in the same order as iter_visual_episodes('test').

    Match only the canonical test window (start 1, horizon TEST_HORIZON).
    Label index 0 is the transition from the second observed frame to the
    first target. This iterator belongs to the held-out evaluator, not training.
    """
    for source in _source_episodes("test", seed):
        yield EvaluationLabels(tuple(source.points[2:]), tuple(source.hits[1:]))
