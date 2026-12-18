# SPDX-FileCopyrightText: 2026 ljm-233
# SPDX-License-Identifier: AGPL-3.0-only
"""Experiment 01 public TRAIN and DEV frames on the Experiment 00 cohorts."""

import argparse
from collections import defaultdict
from collections.abc import Iterable, Iterator
from dataclasses import asdict, dataclass
import json
from random import Random

from .ball import HORIZONS, SIZE, Episode, Point, episode


DATA_VERSION = "exp01-ball-frames-v1"
DEFAULT_SEED = 42
TEST_HORIZON = max(HORIZONS)
RADIUS = 2
TRAIN_WINDOW_STARTS = (1, 17, 33)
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
class SourceEpisode:
    """Generator-owned identity of an entire trajectory, never a model feature.

    All windows and derivative views of this source retain its family ID. The
    public generator has one trajectory per family and no scene augmentation.
    These IDs are provenance for a trusted generator, not a tamperproof seal.
    """
    source_id: str
    family_id: str
    cohort: str
    visual: VisualEpisode

    def window(self, *, start: int, horizon: int) -> RolloutWindow:
        return self.visual.window(start=start, horizon=horizon)


@dataclass(frozen=True, slots=True)
class OverlapExample:
    train_source_id: str
    train_start: int
    eval_source_id: str
    eval_start: int
    same_target: bool


@dataclass(frozen=True, slots=True)
class HorizonOverlap:
    horizon: int
    train_windows: int
    eval_windows: int
    eval_inputs_seen_in_train: int
    eval_inputs_with_same_target: int
    eval_inputs_with_conflicting_target: int
    first_overlap: OverlapExample | None


@dataclass(frozen=True, slots=True)
class SplitOverlap:
    shared_source_ids: tuple[str, ...]
    shared_family_ids: tuple[str, ...]
    by_horizon: tuple[HorizonOverlap, ...]

    @property
    def has_overlap(self) -> bool:
        return bool(self.shared_source_ids or self.shared_family_ids
                    or any(r.eval_inputs_seen_in_train for r in self.by_horizon))


@dataclass(frozen=True, slots=True)
class EvaluationLabels:
    """Public DEV truth, never part of a model input/window."""

    positions: tuple[Point, ...]
    hits: tuple[bool, ...]


@dataclass(frozen=True, slots=True)
class SourceEvaluationLabels:
    source_id: str
    family_id: str
    labels: EvaluationLabels


def _origin(seed: int, cohort: str, ordinal: int) -> str:
    lane = 0 if cohort == "train" else 1
    return f"{DATA_VERSION}:seed={seed}:lane={lane}:episode={ordinal}"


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
    elif split in ("dev", "test"):
        lane, count, steps = 1, 100, TEST_HORIZON + 1
    else:
        raise ValueError("split must be train or dev (test is a legacy alias)")
    rng = Random(2 * seed + lane)
    for _ in range(count):
        yield episode(rng, steps)


def iter_visual_source_episodes(split: str, *, seed: int = DEFAULT_SEED) -> Iterator[SourceEpisode]:
    """Assign provenance before windowing; legacy test and DEV are identical."""
    cohort = "dev" if split == "test" else split
    for ordinal, source in enumerate(_source_episodes(cohort, seed)):
        origin = _origin(seed, cohort, ordinal)
        yield SourceEpisode(origin, origin, cohort, render_episode(source))


def iter_visual_episodes(split: str, *, seed: int = DEFAULT_SEED) -> Iterator[VisualEpisode]:
    """Compatibility adapter for callers that do not need source metadata."""
    for source in iter_visual_source_episodes(split, seed=seed):
        yield source.visual


def iter_evaluation_source_labels(*, seed: int = DEFAULT_SEED) -> Iterator[SourceEvaluationLabels]:
    """Keyed public DEV labels for joining by source ID instead of position."""
    for ordinal, source in enumerate(_source_episodes("dev", seed)):
        origin = _origin(seed, "dev", ordinal)
        labels = EvaluationLabels(tuple(source.points[2:]), tuple(source.hits[1:]))
        yield SourceEvaluationLabels(origin, origin, labels)


def iter_evaluation_labels(*, seed: int = DEFAULT_SEED) -> Iterator[EvaluationLabels]:
    """Yield public DEV labels in matching iter_visual_episodes('dev') order.

    Match only the canonical DEV window (start 1, horizon TEST_HORIZON).
    Label index 0 is the transition from the second observed frame to the
    first target. This iterator belongs to the diagnostic evaluator, not training.
    """
    for record in iter_evaluation_source_labels(seed=seed):
        yield record.labels


def audit_split_overlap(
    train: Iterable[SourceEpisode],
    evaluation: Iterable[SourceEpisode],
    *,
    train_starts: tuple[int, ...],
    eval_starts: tuple[int, ...],
    horizons: tuple[int, ...],
) -> SplitOverlap:
    """Check whole-source/family identity and exact effective model inputs.

    At each horizon compare both context frames and precisely the action prefix
    available at that horizon; different future targets do not clear an input
    overlap. Counts use evaluation windows, not the number of matching pairs.
    This cannot prove geometric novelty or hidden-state identifiability.
    """
    train, evaluation = tuple(train), tuple(evaluation)
    if not train or not evaluation:
        raise ValueError("both cohorts must contain sources")
    for cohort in (train, evaluation):
        if len({item.source_id for item in cohort}) != len(cohort):
            raise ValueError("a source ID appears twice in one cohort")
    for values in (train_starts, eval_starts, horizons):
        if (not values or any(type(x) is not int or x < 1 for x in values)
                or len(set(values)) != len(values)):
            raise ValueError("provide distinct positive starts and horizons")

    shared_sources = {s.source_id for s in train} & {s.source_id for s in evaluation}
    shared_families = {s.family_id for s in train} & {s.family_id for s in evaluation}
    result = []
    for horizon in horizons:
        training = defaultdict(list)
        for src in train:
            for start in train_starts:
                window = src.window(start=start, horizon=horizon)
                training[window.model_input].append((src.source_id, start, window.target_frames))
        observed = same = conflicting = 0
        example = None
        for src in evaluation:
            for start in eval_starts:
                window = src.window(start=start, horizon=horizon)
                matches = training.get(window.model_input, ())
                if not matches:
                    continue
                observed += 1
                same += any(target == window.target_frames for _, _, target in matches)
                conflicting += any(target != window.target_frames for _, _, target in matches)
                if example is None:
                    source_id, train_start, target = matches[0]
                    example = OverlapExample(source_id, train_start, src.source_id, start,
                                             target == window.target_frames)
        result.append(HorizonOverlap(horizon, len(train) * len(train_starts),
                                    len(evaluation) * len(eval_starts), observed, same,
                                    conflicting, example))
    return SplitOverlap(tuple(sorted(shared_sources)), tuple(sorted(shared_families)), tuple(result))


def audit_public_overlap(
    *, seed: int = DEFAULT_SEED,
    train_starts: tuple[int, ...] = TRAIN_WINDOW_STARTS,
    eval_starts: tuple[int, ...] = (1,),
    horizons: tuple[int, ...] = (1, 5),
) -> SplitOverlap:
    """Audit the public five-step visual training setup against its DEV pool."""
    return audit_split_overlap(iter_visual_source_episodes("train", seed=seed),
                               iter_visual_source_episodes("dev", seed=seed),
                               train_starts=train_starts, eval_starts=eval_starts,
                               horizons=horizons)


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description="Read-only public TRAIN vs DEV overlap audit")
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED)
    parser.add_argument("--horizon", action="append", type=int,
                        help="metric horizon to check (repeatable; default: 1 and 5)")
    parser.add_argument("--fail-on-overlap", action="store_true",
                        help="exit 1 when source, family or exact input overlaps are found")
    args = parser.parse_args(argv)
    try:
        result = audit_public_overlap(seed=args.seed, horizons=tuple(args.horizon or (1, 5)))
    except ValueError as error:
        parser.error(str(error))
    print(json.dumps({"seed": args.seed, "role": "public-dev-only",
                      "has_overlap": result.has_overlap, **asdict(result)}, indent=2))
    return int(args.fail_on_overlap and result.has_overlap)


if __name__ == "__main__":
    raise SystemExit(main())
