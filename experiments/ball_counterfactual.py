# SPDX-FileCopyrightText: 2026 ljm-233
# SPDX-License-Identifier: AGPL-3.0-only
"""Public DEV-only fixed visual diagnostics, separate from the random cohort.

Each case has two experiments from one physically reached initial state.
Only the first planned impulse differs. Inputs and labels are produced by
separate iterators in the same fixed order; give only ModelInput to predictors.
The order and labels are evaluator bookkeeping, not model features.
"""

from collections.abc import Iterator
from dataclasses import dataclass
from math import dist, isfinite

from .ball import SIZE, Point, axis_step
from .ball_frames import ModelInput, render_frame


VERSION = "exp01-ball-counterfactual-v2"
SCORE_VERSION = "exp01-ball-counterfactual-score-v2"
HORIZONS = (1, 5)
ZERO = (0, 0)


@dataclass(frozen=True, slots=True)
class _State:
    center: Point
    velocity: Point


@dataclass(frozen=True, slots=True)
class _Case:
    case_id: str
    cohort: str
    axis: int
    previous: _State
    history_action: Point
    first_actions: tuple[Point, Point]


@dataclass(frozen=True, slots=True)
class BranchLabels:
    positions: tuple[Point, ...]
    bounce_axes: tuple[tuple[bool, bool], ...]
    edge_touch_axes: tuple[tuple[bool, bool], ...]


@dataclass(frozen=True, slots=True)
class PairLabels:
    case_id: str
    cohort: str
    action_axis: int
    initial_center: Point
    initial_velocity: Point
    branches: tuple[BranchLabels, BranchLabels]


@dataclass(frozen=True, slots=True)
class StratumScore:
    total_pairs: int
    eligible: int
    correct_direction: int
    reversed_direction: int
    tied_prediction: int
    direction_accuracy: float | None
    branch_error_count: int
    mean_position_error_cells: float | None
    excluded_speed_clip: int
    excluded_ambiguous: int
    excluded_equal_endpoint: int


@dataclass(frozen=True, slots=True)
class FixtureScore:
    horizon: int
    eligible: int
    correct_direction: int
    reversed_direction: int
    tied_prediction: int
    direction_accuracy: float | None
    mean_position_error_cells: float | None
    excluded_speed_clip: int
    excluded_ambiguous: int
    excluded_equal_endpoint: int
    wall: StratumScore
    interior: StratumScore


def _advance(state, action):
    x, y = state.center
    vx, vy = state.velocity
    ax, ay = action
    nx, nvx, hit_x = axis_step(x, vx, ax)
    ny, nvy, hit_y = axis_step(y, vy, ay)
    # Edge landing on the same axis is not a reflection, nor is standing still.
    touches = (not hit_x and nx != x and nx in (0, SIZE - 1),
               not hit_y and ny != y and ny in (0, SIZE - 1))
    return _State((nx, ny), (nvx, nvy)), (hit_x, hit_y), touches


def _cases():
    # Move from wall-distance 3 to 1 with inward speed 2, then compare
    # overshooting the next edge against landing exactly on it.
    for wall, axis, sign, lateral in (("left", 0, 1, 17), ("right", 0, -1, 23),
                                      ("top", 1, 1, 31), ("bottom", 1, -1, 41)):
        def along(normal, tangent):
            return (normal, tangent) if axis == 0 else (tangent, normal)

        anchor = 0 if sign == 1 else SIZE - 1
        yield _Case(wall, "action_effect", axis,
                    _State(along(anchor + 3 * sign, lateral), along(-2 * sign, 0)),
                    ZERO, (along(-sign, 0), along(sign, 0)))

    # Same impulses, lateral position and reached velocity as at the left wall.
    # The translated frames, not the action sequence, distinguish the contexts.
    yield _Case("interior_leftward", "action_effect", 0, _State((32, 17), (-2, 0)),
                ZERO, ((-1, 0), (1, 0)))

    # Visually equal after one step but different after five: one branch
    # reflected with positive velocity; the other stayed at rest.
    yield _Case("delayed", "action_effect", 0, _State((2, 28), (-1, 0)),
                ZERO, ((-1, 0), (1, 0)))
    # The impulses differ but both are clipped to the same physical speed.
    yield _Case("speed_clip", "speed_clip", 0, _State((10, 29), (-3, 0)),
                ZERO, ((-1, 0), ZERO))
    # Same two images and same planned actions across these two cases,
    # different hidden states. Each pair still always starts from ONE state.
    yield _Case("ambiguous_still", "ambiguous_observation", 0, _State((1, 37), ZERO),
                ZERO, (ZERO, (1, 0)))
    yield _Case("ambiguous_reflected", "ambiguous_observation", 0, _State((1, 37), (-2, 0)),
                ZERO, (ZERO, (1, 0)))


def _check_horizon(horizon):
    if type(horizon) is not int or horizon not in HORIZONS:
        raise ValueError("counterfactual horizon must be 1 or 5")


def _plans(case, horizon):
    return tuple((first,) + (ZERO,) * (horizon - 1) for first in case.first_actions)


def iter_pair_inputs(*, horizon=5) -> Iterator[tuple[ModelInput, ModelInput]]:
    """The predictor sees only the two observations and one candidate sequence."""
    _check_horizon(horizon)
    for case in _cases():
        current, _, _ = _advance(case.previous, case.history_action)
        frames = (render_frame(case.previous.center), render_frame(current.center))
        actions_a, actions_b = _plans(case, horizon)
        yield ModelInput(frames, actions_a), ModelInput(frames, actions_b)


def _branch_labels(current, actions):
    positions, bounce_axes, edge_touch_axes = [], [], []
    for action in actions:
        current, bounce, touch = _advance(current, action)
        positions.append(current.center)
        bounce_axes.append(bounce)
        edge_touch_axes.append(touch)
    return BranchLabels(tuple(positions), tuple(bounce_axes), tuple(edge_touch_axes))


def iter_pair_labels(*, horizon=5) -> Iterator[PairLabels]:
    """Public DEV truth: never pass this iterator or its objects to a model."""
    _check_horizon(horizon)
    for case in _cases():
        current, _, _ = _advance(case.previous, case.history_action)
        actions_a, actions_b = _plans(case, horizon)
        yield PairLabels(case.case_id, case.cohort, case.axis, current.center,
                         current.velocity, (_branch_labels(current, actions_a),
                                            _branch_labels(current, actions_b)))


def _forecast_endpoint(predictor, model_input, horizon):
    forecast = predictor(model_input)
    try:
        points = tuple(tuple(point) for point in forecast)
        if len(points) == horizon and all(
            len(point) == 2 and all(not isinstance(value, (bool, str, bytes))
                                    and isfinite(value) for value in point)
            for point in points
        ):
            return tuple(map(float, points[-1]))
    except (TypeError, OverflowError):
        pass
    raise ValueError("one finite (x, y) prediction is required for each planned step")


def score_forecasts(*, predictor_factory, horizon=5):
    """Score open-loop rollouts from a fresh, frozen predictor per branch.

    The zero-argument factory must reset transient state and may share only
    immutable weights/config. Each fresh callback is called once with its
    ModelInput: no labels, IDs, simulator state or other branch's inputs.
    Identity checks catch accidental callback reuse, not shared closures or
    global state. This is a contract for trusted evaluators, not a sandbox.

    Excluded fixtures are deliberately not scored as correct or zero error.
    Endpoints and direction are checked only at the requested horizon.
    Ties on eligible pairs count in the accuracy denominator, never as wins.
    Wall/interior describe the *reached starting center*: an x or y distance
    of at most one cell from an edge is wall. They are not collision labels.
    """
    _check_horizon(horizon)
    # Retain callbacks until scoring ends so Python cannot recycle their IDs.
    instances = {}

    def fresh_endpoint(model_input):
        predictor = predictor_factory()
        identity = id(predictor)
        if not callable(predictor) or identity in instances:
            raise ValueError("predictor_factory must return a fresh predictor per rollout")
        instances[identity] = predictor
        return _forecast_endpoint(predictor, model_input, horizon)

    def blank():
        return dict(eligible=0, correct_direction=0, reversed_direction=0, tied_prediction=0,
                    excluded_speed_clip=0, excluded_ambiguous=0, excluded_equal_endpoint=0)

    aggregate = blank()
    by_region = {"wall": blank(), "interior": blank()}
    errors = {"wall": [], "interior": []}
    for (input_a, input_b), labels in zip(iter_pair_inputs(horizon=horizon),
                                          iter_pair_labels(horizon=horizon), strict=True):
        region = ("wall" if any(v <= 1 or v >= SIZE - 2 for v in labels.initial_center)
                  else "interior")
        group = by_region[region]

        def increment(field):
            aggregate[field] += 1
            group[field] += 1

        if labels.cohort == "speed_clip":
            increment("excluded_speed_clip")
            continue
        if labels.cohort == "ambiguous_observation":
            increment("excluded_ambiguous")
            continue
        a, b = (branch.positions[-1] for branch in labels.branches)
        true_delta = a[labels.action_axis] - b[labels.action_axis]
        if true_delta == 0:
            increment("excluded_equal_endpoint")
            continue
        pa = fresh_endpoint(input_a)
        pb = fresh_endpoint(input_b)
        predicted_a, predicted_b = pa[labels.action_axis], pb[labels.action_axis]
        increment("eligible")
        if predicted_a == predicted_b:
            increment("tied_prediction")
        elif (predicted_a > predicted_b) == (true_delta > 0):
            increment("correct_direction")
        else:
            increment("reversed_direction")
        errors[region].extend((dist(pa, a), dist(pb, b)))

    def metrics(counts, values):
        if not all(map(isfinite, values)):
            raise ValueError("forecast distance is not finite")
        eligible = counts["eligible"]
        return dict(direction_accuracy=counts["correct_direction"] / eligible if eligible else None,
                    mean_position_error_cells=sum(v / len(values) for v in values) if values else None)

    def stratum(region):
        counts, values = by_region[region], errors[region]
        total = counts["eligible"] + sum(v for k, v in counts.items() if k.startswith("excluded_"))
        return StratumScore(total_pairs=total, branch_error_count=len(values),
                            **counts, **metrics(counts, values))

    return FixtureScore(
        horizon=horizon,
        **metrics(aggregate, errors["wall"] + errors["interior"]),
        **aggregate,
        wall=stratum("wall"),
        interior=stratum("interior"),
    )
