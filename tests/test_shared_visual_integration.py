# SPDX-FileCopyrightText: 2026 ljm-233
# SPDX-License-Identifier: AGPL-3.0-only
"""Synthetic interface checks, not a physics experiment or model fitting."""
import unittest

try:
    import torch
except ModuleNotFoundError as error:
    if error.name != "torch":
        raise
    raise unittest.SkipTest("optional PyTorch not installed") from error

from experiments.shared_visual_objective import VisualObjective
from experiments.shared_visual_world_model import SpatialWorldModel


class IntegrationContract(unittest.TestCase):
    def test_observation_gradient_and_future_target_remain_separate(self):
        torch.set_num_threads(1)
        torch.manual_seed(4)
        model = SpatialWorldModel()
        objective = VisualObjective(model)
        past = torch.rand(2, 3, 1, 64, 64)
        future = torch.rand(2, 2, 1, 64, 64, requires_grad=True)
        acts = torch.zeros(2, 2, 2)
        snapshots = []
        target_before = [p.detach().clone() for p in objective.target.parameters()]

        def record(_module, _args, output):
            snapshots.append(output.detach().clone())

        hook = model.register_forward_hook(record)
        try:
            first = objective(model, past, future, acts)
            second = objective(model, past, torch.zeros_like(future), acts)
        finally:
            hook.remove()
        self.assertEqual(len(snapshots), 2)
        torch.testing.assert_close(snapshots[0], snapshots[1], rtol=0, atol=0)
        self.assertNotEqual(first['prediction_loss'].item(), second['prediction_loss'].item())
        self.assertEqual(first['variance_population'], 6)
        self.assertEqual(first['online_channel_std'].shape, (16,))
        first['loss'].backward()
        self.assertIsNone(future.grad)
        self.assertTrue(all(p.grad is not None and torch.isfinite(p.grad).all()
                            for p in model.parameters()))
        for before, after in zip(target_before, objective.target.parameters()):
            self.assertIsNone(after.grad)
            torch.testing.assert_close(before, after, rtol=0, atol=0)
        self.assertEqual(sum(p.numel() for p in model.parameters()), 12_876)


if __name__ == '__main__':
    unittest.main()
