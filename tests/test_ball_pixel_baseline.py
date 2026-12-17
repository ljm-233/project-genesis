# SPDX-FileCopyrightText: 2026 ljm-233
# SPDX-License-Identifier: AGPL-3.0-only

from functools import partial
from math import dist, sqrt
import unittest

from experiments.ball_counterfactual import score_forecasts
from experiments.ball_frames import ModelInput, TEST_HORIZON, render_frame
from experiments.ball_pixel_baseline import (
    UnsupportedFrame, estimate_disk, predict_constant_velocity,
)


class PixelBaselineTests(unittest.TestCase):
    def test_exact_unclipped_centroid_and_center(self):
        center = (13, 47)
        got = estimate_disk(render_frame(center))
        self.assertEqual(got.raw_centroid, center)
        self.assertEqual(got.corrected_center, center)
        self.assertEqual(got.clipped_axes, (False, False))

    def test_clipped_disk_bias_and_geometry_recovery(self):
        for case in (
            ((0, 19), (5 / 9, 19), (True, False)),
            ((1, 19), (7 / 6, 19), (True, False)),
            ((62, 19), (63 - 7 / 6, 19), (True, False)),
            ((63, 19), (63 - 5 / 9, 19), (True, False)),
            ((0, 0), (2 / 3, 2 / 3), (True, True)),
            ((63, 63), (63 - 2 / 3, 63 - 2 / 3), (True, True)),
            ((2, 61), (2, 61), (False, False)),
        ):
            center, raw, clip = case
            with self.subTest(center=center):
                got = estimate_disk(render_frame(center))
                for measured, expected in zip(got.raw_centroid, raw, strict=True):
                    self.assertAlmostEqual(measured, expected)
                self.assertEqual(got.corrected_center, center)
                self.assertEqual(got.clipped_axes, clip)

    def test_bad_or_unknown_pixels_are_unsupported_not_silently_guessed(self):
        clean = render_frame((18, 32))
        damaged = bytearray(clean)
        damaged[32 * 64 + 18] = 0
        two_balls = bytes(a | b for a, b in zip(clean, render_frame((30, 32)), strict=True))
        for frame in (clean[:-1], bytearray(clean), bytes(64 * 64),
                      bytes(damaged), two_balls, clean[:-1] + b"\x07"):
            with self.subTest(length=len(frame)), self.assertRaises(UnsupportedFrame):
                estimate_disk(frame)

    def test_action_values_are_not_examined(self):
        class OnlyLength:
            def __len__(self):
                return 3

            def __iter__(self):
                raise AssertionError("baseline cannot read actions")

            def __getitem__(self, _):
                raise AssertionError("baseline cannot index actions")

        history = tuple(map(render_frame, ((12, 32), (14, 31))))
        self.assertEqual(predict_constant_velocity(ModelInput(history, OnlyLength())),
                         ((16, 30), (18, 29), (20, 28)))
        self.assertEqual(predict_constant_velocity(ModelInput(history, ((1, -1),) * 3)),
                         predict_constant_velocity(ModelInput(history, ((-1, 0),) * 3)))

    def test_future_out_of_grid_is_a_valid_unclipped_forecast(self):
        context = tuple(map(render_frame, ((3, 17), (1, 17))))
        model_input = ModelInput(context, ((0, 0),) * 5)
        prediction = predict_constant_velocity(model_input)
        self.assertEqual((prediction[0], prediction[-1]), ((-1, 17), (-9, 17)))
        raw_x, raw_y = predict_constant_velocity(model_input, raw_centroid=True)[0]
        self.assertAlmostEqual(raw_x, -2 / 3)
        self.assertEqual(raw_y, 17)

    def test_bad_rollout_shape_or_length_is_rejected(self):
        frame = render_frame((18, 32))
        for history, n in (((frame,), 1), ((frame, frame), 0),
                           ((frame, frame), TEST_HORIZON + 1)):
            with self.subTest(history_length=len(history), horizon=n):
                with self.assertRaises(ValueError):
                    predict_constant_velocity(ModelInput(history, ((0, 0),) * n))

    def test_same_counterfactual_denominators_for_both_estimators(self):
        for predictor in (predict_constant_velocity,
                          partial(predict_constant_velocity, raw_centroid=True)):
            for horizon, n, equal in ((1, 5, 1), (5, 6, 0)):
                with self.subTest(horizon=horizon, predictor=predictor):
                    profile = score_forecasts(predictor_factory=lambda: partial(predictor), horizon=horizon)
                    self.assertEqual(profile.eligible, n)
                    self.assertEqual(profile.tied_prediction, n)
                    self.assertEqual(profile.direction_accuracy, 0)
                    self.assertEqual((profile.excluded_speed_clip, profile.excluded_ambiguous,
                                      profile.excluded_equal_endpoint), (1, 2, equal))
                    self.assertGreater(profile.mean_position_error_cells, 0)

    def test_one_step_corrected_inertia_error_is_analytic(self):
        profile = score_forecasts(predictor_factory=lambda: partial(predict_constant_velocity), horizon=1)
        self.assertAlmostEqual(profile.mean_position_error_cells, 1.8)
        corner = estimate_disk(render_frame((0, 0)))
        self.assertAlmostEqual(dist(corner.raw_centroid, (0, 0)), sqrt(8) / 3)


if __name__ == "__main__":
    unittest.main()
