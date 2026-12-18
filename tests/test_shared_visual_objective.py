# SPDX-FileCopyrightText: 2026 ljm-233
# SPDX-License-Identifier: AGPL-3.0-only
import unittest

try:
    import torch
except ModuleNotFoundError as error:
    if error.name != "torch":
        raise
    raise unittest.SkipTest("optional PyTorch not installed") from error
from torch import nn

from experiments.shared_visual_objective import VisualObjective


class ToyModel(nn.Module):
    """Spy used only for tensor/gradient tests, not a physics simulation."""

    def __init__(self):
        super().__init__()
        self.scale = nn.Parameter(torch.tensor(2.0))
        self.transition = nn.Parameter(torch.tensor(0.75))
        self.register_buffer("counter", torch.tensor(0))
        self.last_inputs = None
        self.encoded_shapes = []

    def encode_frame(self, frames):
        self.encoded_shapes.append(tuple(frames.shape))
        return frames * self.scale

    def forward(self, history, horizon, actions=None):
        self.last_inputs = (history, horizon, actions)
        z = self.encode_frame(history[:, -1])
        states = []
        for _ in range(horizon):
            z = z * self.transition
            states.append(z)
        return torch.stack(states, dim=1)


class ObjectiveTests(unittest.TestCase):
    def test_only_past_enters_rollout_and_future_reaches_frozen_target(self):
        model = ToyModel()
        objective = VisualObjective(model, variance_weight=0.2)
        history = torch.linspace(0, 1, 8).reshape(1, 2, 1, 2, 2)
        future = torch.ones(1, 3, 1, 2, 2, requires_grad=True)
        actions = torch.zeros(1, 3, 2)
        stats = objective(model, history, future, actions)
        self.assertIs(model.last_inputs[0], history)
        self.assertEqual(model.last_inputs[1], 3)
        self.assertIs(model.last_inputs[2], actions)
        self.assertEqual(objective.target.encoded_shapes, [(3, 1, 2, 2)])
        self.assertIsNone(objective.target.last_inputs)
        self.assertEqual(stats["variance_population"], 2)
        self.assertEqual(tuple(stats["online_channel_std"].shape), (1,))
        self.assertFalse(stats["online_channel_std"].requires_grad)
        stats["loss"].backward()
        self.assertIsNone(future.grad)
        self.assertGreater(abs(model.scale.grad.item()), 0)
        self.assertGreater(abs(model.transition.grad.item()), 0)
        self.assertTrue(all(p.grad is None and not p.requires_grad for p in objective.target.parameters()))

    def test_ema_is_explicit_and_uses_correct_decay(self):
        model = ToyModel()
        objective = VisualObjective(model, ema_decay=0.75).train()
        self.assertFalse(objective.target.training)
        with torch.no_grad():
            model.scale.fill_(6)
            model.counter.fill_(12)
        x = torch.ones(1, 2, 1, 2, 2)
        objective(model, x, x)
        self.assertEqual(objective.target.scale.item(), 2)
        self.assertEqual(objective.target.counter.item(), 0)
        objective.update_target(model)
        self.assertEqual(objective.target.scale.item(), 3)
        self.assertEqual(objective.target.counter.item(), 12)
        self.assertEqual(model.scale.item(), 6)

    def test_static_spatial_pattern_does_not_count_as_observation_variance(self):
        model = ToyModel()
        objective = VisualObjective(model, variance_weight=0.5)
        x = torch.tensor([0., 1., 0.3, 0.9]).reshape(1, 1, 1, 2, 2).repeat(1, 2, 1, 1, 1)
        stats = objective(model, x, x)
        self.assertEqual(stats["online_channel_std"].item(), 0)
        self.assertGreater(stats["variance_loss"].item(), 0)

    def test_bad_shapes_and_target_alias_rejected(self):
        model = ToyModel()
        objective = VisualObjective(model)
        x = torch.ones(1, 2, 1, 2, 2)
        with self.assertRaises(ValueError):
            objective(model, x[:, :1], x)
        with self.assertRaises(ValueError):
            objective(model, x, x[..., :1])
        with self.assertRaises(ValueError):
            objective(model, x, x.double())
        with self.assertRaises(ValueError):
            objective.update_target(objective.target)
        with self.assertRaises(ValueError):
            objective.update_target(nn.Linear(2, 2))


if __name__ == "__main__":
    unittest.main()
