# SPDX-FileCopyrightText: 2026 ljm-233
# SPDX-License-Identifier: AGPL-3.0-only

from dataclasses import fields
from functools import partial
from itertools import repeat
import unittest
from unittest.mock import patch

from experiments import ball_counterfactual as fixture
from experiments.ball_frames import ModelInput, render_frame


class CounterfactualTests(unittest.TestCase):
    def cases(self, horizon):
        return {labels.case_id: (pair, labels) for pair, labels in zip(
            fixture.iter_pair_inputs(horizon=horizon),
            fixture.iter_pair_labels(horizon=horizon),
            strict=True,
        )}

    def test_same_context_bytes_and_only_first_action_differs(self):
        for horizon in (1, 5):
            cases = self.cases(horizon)
            self.assertEqual(len(cases), 9)
            for case_id, ((a, b), labels) in cases.items():
                with self.subTest(case_id=case_id, horizon=horizon):
                    self.assertEqual(a.context_frames, b.context_frames)
                    self.assertEqual(a.context_frames[-1], render_frame(labels.initial_center))
                    self.assertEqual(type(a), ModelInput)
                    self.assertEqual([f.name for f in fields(a)], ["context_frames", "actions"])
                    self.assertEqual(len(a.actions), horizon)
                    self.assertEqual(len(b.actions), horizon)
                    self.assertNotEqual(a.actions[0], b.actions[0])
                    self.assertEqual(a.actions[1:], b.actions[1:])
                    self.assertNotEqual(a.actions[0][labels.action_axis],
                                        b.actions[0][labels.action_axis])
                    self.assertEqual(a.actions[0][1 - labels.action_axis],
                                     b.actions[0][1 - labels.action_axis])

    def test_truth_construction_does_not_render_and_inputs_do_not_generate_future_labels(self):
        with patch.object(fixture, "render_frame", side_effect=AssertionError("no rendering")):
            self.assertEqual(len(tuple(fixture.iter_pair_labels())), 9)
        with patch.object(fixture, "_branch_labels", side_effect=AssertionError("no truth")):
            self.assertEqual(len(tuple(fixture.iter_pair_inputs())), 9)

    def test_both_branches_receive_the_same_reached_simulator_state(self):
        with patch.object(fixture, "_branch_labels", wraps=fixture._branch_labels) as compute:
            self.assertEqual(len(tuple(fixture.iter_pair_labels())), 9)
        calls = compute.call_args_list
        self.assertEqual(len(calls), 18)
        for a, b in zip(calls[::2], calls[1::2], strict=True):
            self.assertIs(a.args[0], b.args[0])
            self.assertNotEqual(a.args[1][0], b.args[1][0])

    def test_edge_touch_and_bounce_are_different_in_each_orientation(self):
        for name, axis, side, lateral in (("left", 0, 1, 17), ("right", 0, -1, 23),
                                          ("top", 1, 1, 31), ("bottom", 1, -1, 41)):
            with self.subTest(name=name):
                pair, label = self.cases(5)[name]
                a, b = label.branches
                previous = [lateral, lateral]
                previous[axis] = 3 if side == 1 else 60
                self.assertEqual(pair[0].context_frames[0], render_frame(tuple(previous)))
                self.assertEqual(label.initial_velocity[axis], -2 * side)
                self.assertEqual(a.positions[0][axis], 2 if side == 1 else 61)
                self.assertEqual(b.positions[0][axis], 0 if side == 1 else 63)
                self.assertTrue(a.bounce_axes[0][axis])
                self.assertFalse(a.edge_touch_axes[0][axis])
                self.assertFalse(b.bounce_axes[0][axis])
                self.assertTrue(b.edge_touch_axes[0][axis])
                self.assertTrue(b.bounce_axes[1][axis])
                self.assertFalse(b.edge_touch_axes[1][axis])
                self.assertEqual(a.positions[4][axis], 14 if side == 1 else 49)
                self.assertEqual(b.positions[4][axis], 4 if side == 1 else 59)
                self.assertEqual(a.positions[4][1 - axis], lateral)
                self.assertEqual(b.positions[4][1 - axis], lateral)

    def test_same_actions_have_opposite_direction_in_visible_interior_context(self):
        # h=1 and h=5 both give a non-tie and keep identical future action bytes.
        # Only the two observed frames distinguish these translated contexts.
        for horizon, expected in ((1, (2, -2)), (5, (10, -10))):
            with self.subTest(horizon=horizon):
                cases = self.cases(horizon)
                wall_pair, wall = cases["left"]
                inside_pair, inside = cases["interior_leftward"]
                self.assertEqual(tuple(i.actions for i in wall_pair),
                                 tuple(i.actions for i in inside_pair))
                self.assertEqual(wall.initial_velocity, inside.initial_velocity)
                self.assertEqual(wall.action_axis, inside.action_axis)
                self.assertEqual(wall.initial_center, (1, 17))
                self.assertEqual(inside.initial_center, (30, 17))
                self.assertEqual(inside_pair[0].context_frames,
                                 (render_frame((32, 17)), render_frame((30, 17))))
                self.assertNotEqual(wall_pair[0].context_frames, inside_pair[0].context_frames)

                def horizontal_delta(labels):
                    a, b = labels.branches
                    return a.positions[-1][0] - b.positions[-1][0]

                self.assertEqual(tuple(map(horizontal_delta, (wall, inside))), expected)
                for branch in inside.branches:
                    self.assertFalse(any(any(axes) for axes in branch.bounce_axes))
                    self.assertFalse(any(any(axes) for axes in branch.edge_touch_axes))

    def test_one_step_receipts_are_prefixes_and_delayed_fixture_diverges(self):
        for label_1, label_5 in zip(fixture.iter_pair_labels(horizon=1),
                                    fixture.iter_pair_labels(horizon=5), strict=True):
            self.assertEqual(label_1.case_id, label_5.case_id)
            for one, five in zip(label_1.branches, label_5.branches, strict=True):
                self.assertEqual(one.positions, five.positions[:1])
                self.assertEqual(one.bounce_axes, five.bounce_axes[:1])
                self.assertEqual(one.edge_touch_axes, five.edge_touch_axes[:1])
        _, labels = self.cases(5)["delayed"]
        bounce, rest = labels.branches
        self.assertEqual(bounce.positions[0], rest.positions[0])
        self.assertEqual((bounce.positions[-1], rest.positions[-1]), ((9, 28), (1, 28)))
        self.assertEqual((bounce.bounce_axes[0], rest.bounce_axes[0]),
                         ((True, False), (False, False)))

    def test_identical_visual_inputs_can_have_different_truth(self):
        cases = self.cases(5)
        still, still_truth = cases["ambiguous_still"]
        reflected, reflected_truth = cases["ambiguous_reflected"]
        self.assertEqual(still, reflected)  # Even their actions match across pairs.
        self.assertEqual(still_truth.initial_center, reflected_truth.initial_center)
        self.assertEqual(still_truth.initial_velocity, (0, 0))
        self.assertEqual(reflected_truth.initial_velocity, (2, 0))
        self.assertEqual(still_truth.branches[0].positions[0], (1, 37))
        self.assertEqual(reflected_truth.branches[0].positions[0], (3, 37))
        pair, labels = cases["speed_clip"]
        self.assertNotEqual(pair[0].actions, pair[1].actions)
        self.assertEqual(labels.branches[0], labels.branches[1])

    def test_exclusions_do_not_become_zero_error_or_count_as_correct(self):
        for horizon, eligible, equal in ((1, 5, 1), (5, 6, 0)):
            passed = []
            def blind(observed):
                passed.append(observed)
                self.assertEqual(type(observed), ModelInput)
                return list(repeat((32, 32), horizon))

            result = fixture.score_forecasts(predictor_factory=lambda: partial(blind),
                                             horizon=horizon)
            self.assertEqual(len(passed), eligible * 2)
            self.assertEqual((result.eligible, result.correct_direction, result.tied_prediction),
                             (eligible, 0, eligible))
            self.assertEqual((result.excluded_speed_clip, result.excluded_ambiguous,
                              result.excluded_equal_endpoint), (1, 2, equal))
            self.assertEqual(result.direction_accuracy, 0)
            self.assertGreater(result.mean_position_error_cells, 0)

    def test_fixture_score_accepts_known_orientation_and_penalizes_reversal(self):
        # Hand-written h=1 readout keyed only by input pixels and impulse.
        # This checks the scorers; it is not a learned model or evaluation result.
        expected = {
            ((3, 17), (1, 17)): {(-1, 0): (2, 17), (1, 0): (0, 17)},
            ((60, 23), (62, 23)): {(1, 0): (61, 23), (-1, 0): (63, 23)},
            ((31, 3), (31, 1)): {(0, -1): (31, 2), (0, 1): (31, 0)},
            ((41, 60), (41, 62)): {(0, 1): (41, 61), (0, -1): (41, 63)},
            ((32, 17), (30, 17)): {(-1, 0): (27, 17), (1, 0): (29, 17)},
        }
        lookups = {tuple(map(render_frame, context)): predictions
                   for context, predictions in expected.items()}

        def known(observed, *, reverse):
            ax, ay = observed.actions[0]
            key = (-ax, -ay) if reverse else (ax, ay)
            return [lookups[observed.context_frames][key]]

        positive = fixture.score_forecasts(predictor_factory=lambda: partial(known, reverse=False),
                                           horizon=1)
        negative = fixture.score_forecasts(predictor_factory=lambda: partial(known, reverse=True),
                                           horizon=1)
        self.assertEqual((positive.correct_direction, positive.mean_position_error_cells), (5, 0))
        self.assertEqual((negative.reversed_direction, negative.mean_position_error_cells), (5, 2))

    def test_action_only_shortcut_fails_both_horizons(self):
        # Deliberately ignores pixels, using the former wall-only shortcut.
        # This is a negative control, not a learned model or an acceptance gate.
        for horizon, expected in ((1, (5, 4, 1)), (5, (6, 5, 1))):
            with self.subTest(horizon=horizon):
                def make_action_only():
                    def forecast(observed):
                        ax, ay = observed.actions[0]
                        return [(32 - ax, 32 - ay)] * horizon
                    return forecast

                result = fixture.score_forecasts(predictor_factory=make_action_only,
                                                  horizon=horizon)
                self.assertEqual((result.eligible, result.correct_direction,
                                  result.reversed_direction), expected)
                self.assertEqual(result.tied_prediction, 0)
                self.assertLess(result.direction_accuracy, 1)
                self.assertGreater(result.mean_position_error_cells, 0)

    def test_wall_and_interior_denominators_and_exclusions_are_separate(self):
        def make_action_only():
            def forecast(observed):
                ax, ay = observed.actions[0]
                return [(32 - ax, 32 - ay)] * len(observed.actions)
            return forecast

        for horizon, wall_eligible, wall_equal in ((1, 4, 1), (5, 5, 0)):
            with self.subTest(horizon=horizon):
                score = fixture.score_forecasts(predictor_factory=make_action_only, horizon=horizon)
                wall, inside = score.wall, score.interior
                self.assertEqual((wall.total_pairs, wall.eligible, wall.excluded_ambiguous,
                                  wall.excluded_equal_endpoint), (7, wall_eligible, 2, wall_equal))
                self.assertEqual((inside.total_pairs, inside.eligible, inside.excluded_speed_clip),
                                 (2, 1, 1))
                self.assertEqual((wall.direction_accuracy, inside.direction_accuracy), (1, 0))
                self.assertEqual(wall.branch_error_count, wall_eligible * 2)
                self.assertEqual(inside.branch_error_count, 2)
                self.assertGreater(inside.mean_position_error_cells, 0)
                self.assertEqual(wall.eligible + inside.eligible, score.eligible)

    def test_fresh_predictor_per_rollout_receives_no_metadata(self):
        instances = []

        class SingleUse:
            def __init__(self):
                self.calls = 0
                instances.append(self)

            def __call__(self, observed, /):
                self.calls += 1
                assert self.calls == 1, "reused state across branches"
                self_test.assertEqual(type(observed), ModelInput)
                self_test.assertEqual([f.name for f in fields(observed)],
                                      ["context_frames", "actions"])
                self_test.assertEqual(len(observed.context_frames), 2)
                self_test.assertEqual(len(observed.actions), 5)
                return [(32, 32)] * 5

        self_test = self
        result = fixture.score_forecasts(predictor_factory=SingleUse, horizon=5)
        self.assertEqual(len(instances), 2 * result.eligible)
        self.assertTrue(all(model.calls == 1 for model in instances))

        def reused(_):
            return [(32, 32)] * 5

        with self.assertRaisesRegex(ValueError, "fresh predictor"):
            fixture.score_forecasts(predictor_factory=lambda: reused, horizon=5)

    def test_invalid_boundaries_and_forecasts_fail_closed(self):
        for horizon in (0, 2, 6, True, 5.0):
            with self.subTest(horizon=horizon), self.assertRaisesRegex(ValueError, "1 or 5"):
                next(fixture.iter_pair_inputs(horizon=horizon))
        for invalid in ([], [(float("nan"), 1)], [(1, float("inf"))], [(True, 1)],
                        [(1, 2, 3)], [(1, 2), (3, 4)]):
            with self.subTest(invalid=invalid), self.assertRaisesRegex(ValueError, "finite"):
                fixture.score_forecasts(predictor_factory=lambda: (lambda _: invalid), horizon=1)
        with self.assertRaisesRegex(ValueError, "distance is not finite"):
            fixture.score_forecasts(predictor_factory=lambda: (lambda _: [(1.7e308, 1.7e308)]),
                                    horizon=1)


if __name__ == "__main__":
    unittest.main()
