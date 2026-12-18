# SPDX-FileCopyrightText: 2026 ljm-233
# SPDX-License-Identifier: AGPL-3.0-only

from dataclasses import fields, replace
from hashlib import sha256
from itertools import islice
import json
from pathlib import Path
from random import Random
import unittest

from experiments.ball import HORIZONS, SIZE, Episode, axis_step, episode
from experiments.ball_frames import (
    TEST_HORIZON, VisualEpisode, SourceEpisode, audit_public_overlap, audit_split_overlap,
    iter_evaluation_labels, iter_evaluation_source_labels, iter_visual_episodes,
    iter_visual_source_episodes, render_episode, render_frame,
)


ROOT = Path(__file__).resolve().parents[1]


def lit_pixels(frame):
    return {(i % SIZE, i // SIZE) for i, value in enumerate(frame) if value}


def source_fixture():
    # Land on the wall at t=1, then overshoot with an asymmetric x/y action.
    points = [(62, 11)]
    velocity = (0, 1)
    actions = [(1, 0), (1, -1), (-1, 1)]
    hits = []
    for ax, ay in actions:
        x, y = points[-1]
        vx, vy = velocity
        x, vx, hx = axis_step(x, vx, ax)
        y, vy, hy = axis_step(y, vy, ay)
        points.append((x, y))
        velocity = vx, vy
        hits.append(hx or hy)
    return Episode(points, actions, hits)


class BallFrameTests(unittest.TestCase):
    def test_render_disk_orientation_bytes_and_clipped_edges(self):
        frame = render_frame((9, 21))
        self.assertIsInstance(frame, bytes)
        self.assertEqual(len(frame), 64 * 64)
        self.assertEqual(set(frame), {0, 255})
        expected = {(9 + dx, 21 + dy) for dx, dy in (
            (-2, 0), (-1, -1), (-1, 0), (-1, 1), (0, -2), (0, -1), (0, 0),
            (0, 1), (0, 2), (1, -1), (1, 0), (1, 1), (2, 0),
        )}
        self.assertEqual(lit_pixels(frame), expected)
        self.assertEqual(lit_pixels(render_frame((0, 63))),
                         {(0, 63), (1, 63), (2, 63), (0, 62), (1, 62), (0, 61)})
        self.assertEqual(lit_pixels(render_frame((63, 0))),
                         {(63, 0), (62, 0), (61, 0), (63, 1), (62, 1), (63, 2)})
        for center in ((64, 0), (0, -1), (0.0, 0), (False, 1)):
            with self.subTest(center=center), self.assertRaises(ValueError):
                render_frame(center)

    def test_window_aligns_asymmetric_actions_through_a_bounce(self):
        source = source_fixture()
        self.assertEqual(source.points, [(62, 11), (63, 12), (61, 12), (58, 13)])
        self.assertEqual(source.hits, [False, True, False])
        rendered = render_episode(source)
        window = rendered.window(start=1, horizon=2)
        self.assertEqual(window.model_input.context_frames,
                         (render_frame((62, 11)), render_frame((63, 12))))
        self.assertEqual(window.model_input.actions, ((1, -1), (-1, 1)))
        self.assertEqual(window.target_frames,
                         (render_frame((61, 12)), render_frame((58, 13))))
        self.assertEqual(rendered.window(start=2, horizon=1).model_input.actions, ((-1, 1),))
        self.assertNotEqual(window.model_input.actions, tuple(source.actions[:2]))

    def test_prediction_input_does_not_contain_targets_or_evaluator_labels(self):
        source = source_fixture()
        source.hits = None  # Sentinel: observation generation never reads hits.
        rendered = render_episode(source)
        window = rendered.window(start=1, horizon=2)
        self.assertEqual([field.name for field in fields(rendered)], ["frames", "actions"])
        self.assertEqual([field.name for field in fields(window)],
                         ["model_input", "target_frames"])
        self.assertEqual([field.name for field in fields(window.model_input)],
                         ["context_frames", "actions"])
        labels = next(iter_evaluation_labels())
        self.assertEqual([field.name for field in fields(labels)], ["positions", "hits"])
        source.points[-1] = (1, 1)
        other = render_episode(source).window(start=1, horizon=2)
        self.assertEqual(other.model_input, window.model_input)
        self.assertNotEqual(other.target_frames, window.target_frames)

    def test_bad_boundaries_or_split_are_rejected_without_creating_partial_windows(self):
        rendered = render_episode(source_fixture())
        for start, horizon in ((0, 1), (-1, 1), (1, 0), (1, -1), (2, 2), (3, 1),
                               (True, 1), (1, False), (1.0, 1)):
            with self.subTest(start=start, horizon=horizon), self.assertRaises(ValueError):
                rendered.window(start=start, horizon=horizon)
        with self.assertRaises(ValueError):
            VisualEpisode(rendered.frames[:-1], rendered.actions).window(start=1, horizon=2)
        with self.assertRaises(ValueError):
            render_episode(Episode([(0, 0)], [(1, 0)], [False]))
        for action in ((2, 0), (True, 0), (1, -2), (1.0, 0)):
            with self.subTest(action=action), self.assertRaises(ValueError):
                render_episode(Episode([(0, 0), (1, 0)], [action], [False]))
        for split, seed in (("eval", 42), ("train", -1), ("test", True), ("test", 42.0)):
            with self.subTest(split=split, seed=seed), self.assertRaises(ValueError):
                next(iter_visual_episodes(split, seed=seed))

    def test_train_episodes_use_original_stream_without_reseeding_between_trajectories(self):
        original = Random(84)
        count = 0
        for rendered in iter_visual_episodes("train"):
            expected = episode(original, 64)
            count += 1
            self.assertEqual((len(rendered.frames), len(rendered.actions)), (65, 64))
            self.assertEqual(rendered.actions, tuple(expected.actions))
            self.assertEqual(rendered.frames[0], render_frame(expected.points[0]))
            self.assertEqual(rendered.frames[-1], render_frame(expected.points[-1]))
        self.assertEqual(count, 256)

    def test_public_dev_frames_and_labels_match_published_simulator_cohort(self):
        archived = json.loads((ROOT / "results/baseline.json").read_text(encoding="utf-8"))
        original = Random(2 * archived["seed"] + 1)
        count = collisions = 0
        self.assertEqual(TEST_HORIZON, 30)
        self.assertEqual(HORIZONS, (1, 5, 15, 30))
        for rendered, labels in zip(iter_visual_episodes("test"), iter_evaluation_labels(),
                                    strict=True):
            expected = episode(original, 31)
            window = rendered.window(start=1, horizon=TEST_HORIZON)
            count += 1
            collisions += any(labels.hits)
            self.assertEqual((len(rendered.frames), len(rendered.actions)), (32, 31))
            self.assertEqual(window.model_input.actions, tuple(expected.actions[1:31]))
            self.assertEqual(window.model_input.context_frames,
                             tuple(map(render_frame, expected.points[:2])))
            self.assertEqual(labels.positions, tuple(expected.points[2:32]))
            self.assertEqual(labels.hits, tuple(expected.hits[1:31]))
            for horizon in HORIZONS:
                self.assertEqual(window.target_frames[horizon - 1],
                                 render_frame(expected.points[1 + horizon]))
        self.assertEqual(count, archived["test_episodes"])
        self.assertEqual(collisions, archived["collision_episodes"])

    def test_source_ids_and_labels_are_stable_and_not_model_features(self):
        first, = islice(iter_visual_source_episodes("dev", seed=4), 1)
        alias, = islice(iter_visual_source_episodes("test", seed=4), 1)
        tagged, = islice(iter_evaluation_source_labels(seed=4), 1)
        other, = islice(iter_visual_source_episodes("train", seed=4), 1)
        self.assertEqual(first, alias)
        self.assertEqual((first.source_id, first.family_id), (tagged.source_id, tagged.family_id))
        self.assertEqual(first.cohort, "dev")
        self.assertNotEqual(first.family_id, other.family_id)
        self.assertEqual([x.name for x in fields(first.window(start=1, horizon=1).model_input)],
                         ["context_frames", "actions"])

    def test_public_seed_4_effective_one_step_window_overlaps(self):
        result = audit_public_overlap(seed=4)
        one, five = result.by_horizon
        self.assertTrue(result.has_overlap)
        self.assertEqual(result.shared_family_ids, ())
        self.assertEqual(one.eval_inputs_seen_in_train, 1)
        self.assertEqual(one.eval_inputs_with_same_target, 1)
        self.assertEqual(one.eval_inputs_with_conflicting_target, 0)
        self.assertEqual((one.first_overlap.train_start, one.first_overlap.eval_start), (17, 1))
        self.assertIn("episode=147", one.first_overlap.train_source_id)
        self.assertIn("episode=88", one.first_overlap.eval_source_id)
        self.assertEqual(five.eval_inputs_seen_in_train, 0)

    def test_family_and_effective_input_checks_are_independent(self):
        original = render_episode(source_fixture())
        altered = replace(original, frames=original.frames[:2] + (render_frame((40, 41)),)
                          + original.frames[3:])
        train = SourceEpisode("t", "g", "train", original)
        same_family = SourceEpisode("d", "g", "dev", altered)
        result = audit_split_overlap([train], [same_family], train_starts=(1,),
                                     eval_starts=(1,), horizons=(1,))
        if not result.has_overlap:
            self.fail("overlap not flagged")
        self.assertEqual(result.shared_source_ids, ())
        self.assertEqual(result.shared_family_ids, ("g",))
        row, = result.by_horizon
        self.assertEqual((row.eval_inputs_seen_in_train, row.eval_inputs_with_same_target,
                          row.eval_inputs_with_conflicting_target), (1, 0, 1))
        with self.assertRaisesRegex(ValueError, "source ID appears twice"):
            audit_split_overlap([train, train], [same_family], train_starts=(1,),
                                eval_starts=(1,), horizons=(1,))
        for invalid in ((), (True,), (1, 1)):
            with self.subTest(invalid=invalid), self.assertRaises(ValueError):
                audit_split_overlap([train], [same_family], train_starts=(1,),
                                    eval_starts=(1,), horizons=invalid)

    def test_two_separate_runs_produce_the_same_pixel_and_action_digest(self):
        def digest(split):
            hasher = sha256()
            for rendered in islice(iter_visual_episodes(split), 2):
                for frame in rendered.frames:
                    hasher.update(frame)
                for ax, ay in rendered.actions:
                    hasher.update(bytes((ax + 1, ay + 1)))
            return hasher.digest()

        train, test = digest("train"), digest("test")
        self.assertEqual(train, digest("train"))
        self.assertEqual(test, digest("test"))
        self.assertNotEqual(train, test)


if __name__ == "__main__":
    unittest.main()
