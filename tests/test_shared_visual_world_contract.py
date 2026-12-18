# SPDX-FileCopyrightText: 2026 ljm-233
# SPDX-License-Identifier: AGPL-3.0-only
import inspect
import unittest

try:
    import torch
except ModuleNotFoundError as error:
    if error.name != "torch":
        raise
    raise unittest.SkipTest("optional PyTorch not installed") from error

from experiments.shared_visual_world_model import SpatialWorldModel


class WorldContract(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)

    def setUp(self):
        torch.manual_seed(8)
        self.model = SpatialWorldModel().eval()
        self.history = torch.rand(2, 3, 1, 64, 64)
        self.actions = torch.rand(2, 4, 2)

    @torch.no_grad()
    def test_spatial_encoder_retains_subcell_samples(self):
        x = torch.rand(2, 1, 64, 64)
        z = self.model.encode_frame(x)
        self.assertEqual(z.shape, (2, 16, 32, 32))
        torch.testing.assert_close(torch.nn.functional.pixel_shuffle(z[:, :4], 2),
                                   x, rtol=0, atol=0)

    @torch.no_grad()
    def test_shared_rollout_shape_prefix_and_missing_action(self):
        four = self.model(self.history, 4, self.actions)
        two = self.model(self.history, 2, self.actions[:, :2])
        self.assertEqual(four.shape, (2, 4, 16, 32, 32))
        torch.testing.assert_close(four[:, :2], two)
        torch.testing.assert_close(self.model(self.history, 1),
                                   self.model(self.history, 4)[:, :1])
        self.assertTrue(torch.isfinite(four).all())
        # Inspect learned graph wiring at random init; not evidence of physical behavior.
        unknown = self.model(self.history, 2)
        explicit_zero = self.model(self.history, 2, torch.zeros(2, 2, 2))
        self.assertFalse(torch.equal(unknown, explicit_zero))
        changed = self.actions.clone()
        changed[:, 2:] += 1
        alt = self.model(self.history, 4, changed)
        torch.testing.assert_close(four[:, :2], alt[:, :2], atol=0, rtol=0)
        self.assertFalse(torch.equal(four[:, 2:], alt[:, 2:]))

    @torch.no_grad()
    def test_inference_uses_only_the_provided_history_and_plan(self):
        signature = inspect.signature(self.model.forward)
        self.assertEqual(list(signature.parameters), ['history', 'horizon', 'actions'])
        encoded = []
        updates = []
        original_encode = self.model._encode
        original_update = self.model._update

        def capture_encoded(frames):
            encoded.append(frames.clone())
            return original_encode(frames)

        def capture_update(state, memory, action):
            updates.append((state.clone(), None if action is None else action.clone()))
            return original_update(state, memory, action)

        self.model._encode = capture_encoded
        self.model._update = capture_update
        forecast = self.model(self.history, 4, self.actions)
        self.assertEqual(len(encoded), 1)
        torch.testing.assert_close(encoded[0], self.history.reshape(6, 1, 64, 64),
                                   atol=0, rtol=0)
        self.assertEqual(len(updates), 2 + 4)
        for i in range(2):
            self.assertIsNone(updates[i][1])
        for step in range(4):
            state, action = updates[step + 2]
            torch.testing.assert_close(action, self.actions[:, step], atol=0, rtol=0)
            if step:
                torch.testing.assert_close(state, forecast[:, step - 1], atol=0, rtol=0)

    def test_rejects_wrong_or_nonfinite_inputs(self):
        nan_plan = self.actions.clone()
        nan_plan[0, 0, 0] = float('nan')
        calls = (
            (self.history[:, :1], 4, self.actions),
            (self.history, 4, self.actions[:, :2]),
            (self.history, 4, nan_plan),
            (self.history.double(), 4, self.actions),
            (self.history, 0, None),
            (self.history, 1000, None),
            (self.history + 3, 4, self.actions),
        )
        for history, horizon, actions in calls:
            with self.subTest(shape=history.shape, horizon=horizon):
                with self.assertRaises((ValueError, TypeError)):
                    self.model(history, horizon, actions)


if __name__ == "__main__":
    unittest.main()
