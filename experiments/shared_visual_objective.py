# SPDX-FileCopyrightText: 2026 ljm-233
# SPDX-License-Identifier: AGPL-3.0-only
"""Free-rollout latent prediction objective with a frozen EMA target.

Future observations appear only in the target encoder call; they never enter
the online rollout. Variability across observed batch and time is measured
at each spatial site. Nonzero variability alone is not evidence that a model
learned dynamics, uses action, or generalizes.
"""

from copy import deepcopy
import math

import torch
from torch import nn
from torch.nn import functional as F


class VisualObjective(nn.Module):
    """Call this on a train batch, then update_target after an optimizer step.

    The optimizer should receive only the online model's parameters. The
    target is a frozen copy; only its frame encoder is used to score futures.
    The objective deliberately does not own the online model or an optimizer.
    """

    def __init__(self, model: nn.Module, *, ema_decay: float = 0.99,
                 variance_weight: float = 0.0, variance_floor: float = 0.1):
        super().__init__()
        if not math.isfinite(ema_decay) or not 0 <= ema_decay < 1:
            raise ValueError("ema_decay must be finite and in [0, 1)")
        if not math.isfinite(variance_weight) or variance_weight < 0:
            raise ValueError("variance_weight must be finite and nonnegative")
        if not math.isfinite(variance_floor) or variance_floor <= 0:
            raise ValueError("variance_floor must be finite and positive")
        self.ema_decay = ema_decay
        self.variance_weight = variance_weight
        self.variance_floor = variance_floor
        self.target = deepcopy(model).requires_grad_(False).eval()

    def train(self, mode: bool = True):
        super().train(mode)
        self.target.eval()
        return self

    @torch.no_grad()
    def update_target(self, model: nn.Module):
        """Apply EMA to parameters explicitly; copy buffers from online."""
        if model is self.target:
            raise ValueError("online model cannot be the target")
        target_params = dict(self.target.named_parameters())
        online_params = dict(model.named_parameters())
        target_buffers = dict(self.target.named_buffers())
        online_buffers = dict(model.named_buffers())
        pairs = ((target_params, online_params), (target_buffers, online_buffers))
        for old, new in pairs:
            if old.keys() != new.keys() or any(
                (a.shape, a.device, a.dtype) != (new[k].shape, new[k].device, new[k].dtype)
                for k, a in old.items()
            ):
                raise ValueError("online and target tensors must match by name, shape, device and dtype")
        for name, param in target_params.items():
            param.lerp_(online_params[name], 1.0 - self.ema_decay)
        for name, buf in target_buffers.items():
            buf.copy_(online_buffers[name])

    @staticmethod
    def _observation_batch(history: torch.Tensor, future: torch.Tensor):
        if history.ndim != 5 or future.ndim != 5:
            raise ValueError("history and future_frames must each be [B,T,C,Y,X]")
        batch, past_steps, *shape = history.shape
        horizon = future.shape[1]
        if (batch < 1 or past_steps < 2 or horizon < 1 or
                future.shape[0] != batch or tuple(future.shape[2:]) != tuple(shape)):
            raise ValueError("valid nonempty batches with matching frame shapes are required")
        if history.device != future.device or history.dtype != future.dtype:
            raise ValueError("history and future_frames must share device and dtype")
        return batch, past_steps, horizon

    def forward(self, model: nn.Module, history: torch.Tensor, future_frames: torch.Tensor,
                actions: torch.Tensor | None = None):
        if model is self.target:
            raise ValueError("online model cannot be the target")
        b, t, h = self._observation_batch(history, future_frames)
        # Only already-observed frames, a step count, and planned controls here.
        predictions = model(history, horizon=h, actions=actions)
        with torch.no_grad():
            self.target.eval()
            z_target = self.target.encode_frame(future_frames.flatten(0, 1))
        if z_target.ndim != 4 or z_target.shape[0] != b * h:
            raise ValueError("frame encoder must return [B,C,Y,X]")
        z_target = z_target.unflatten(0, (b, h))
        if predictions.shape != z_target.shape or predictions.device != z_target.device:
            raise ValueError("rollout and target must match in shape and device")
        prediction_loss = F.mse_loss(predictions.float(), z_target.float())

        # Measure across B*T, not spatial sites, so a constant position pattern
        # shared by every observation cannot pass as varying across observations.
        # B=1 is valid because history supplies >=2 time steps.
        with torch.set_grad_enabled(torch.is_grad_enabled() and self.variance_weight > 0):
            online = model.encode_frame(history.flatten(0, 1)).float()
            if online.shape != (b * t, *z_target.shape[2:]) or online.device != predictions.device:
                raise ValueError("online frame encoder must match the latent layout and device")
            var = online.var(dim=0, unbiased=False)
            stable_std = (var + 1e-8).sqrt()
            variance_loss = F.relu(self.variance_floor - stable_std).mean()
        diagnostic = var.detach().sqrt().mean(dim=(1, 2))
        loss = prediction_loss + self.variance_weight * variance_loss
        return dict(loss=loss, prediction_loss=prediction_loss, variance_loss=variance_loss,
                    online_channel_std=diagnostic, variance_population=b * t)
