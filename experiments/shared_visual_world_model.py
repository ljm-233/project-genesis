# SPDX-FileCopyrightText: 2026 ljm-233
# SPDX-License-Identifier: AGPL-3.0-only
"""Small spatial latent-rollout model, separate from the supervised Q3 MLP."""

import torch
from torch import nn
from torch.nn import functional as F


class SpatialWorldModel(nn.Module):
    """Predict future feature maps from past frames and optional planned actions.

    Images are normalized float32 gray8 rasters of shape [B,T,1,64,64].
    Actions, when declared, are float32 [B,H,2] in caller-defined units:
    actions[:,k] describes the transition ending at future index k.
    A declared zero vector is not the same input as omitted actions.
    The main inference entry consumes no future observations or truth labels.
    """

    FRAME_SIDE = 64
    FEATURE_SIDE = 32
    MAX_HISTORY = 32
    MAX_HORIZON = 32
    POSITION_CHANNELS = 4

    def __init__(self, latent_channels: int = 16, hidden_channels: int = 16):
        super().__init__()
        self._validate_count(latent_channels, 5, 64, "latent_channels")
        self._validate_count(hidden_channels, 1, 64, "hidden_channels")
        self.latent_channels = latent_channels
        self.hidden_channels = hidden_channels

        self.learned_image = nn.Conv2d(
            self.POSITION_CHANNELS,
            latent_channels - self.POSITION_CHANNELS,
            kernel_size=3,
            padding=1,
            dtype=torch.float32,
        )
        self.transition = nn.Conv2d(
            latent_channels + hidden_channels + 3,
            2 * hidden_channels,
            kernel_size=3,
            padding=1,
            dtype=torch.float32,
        )
        self.predict_delta = nn.Conv2d(
            hidden_channels, latent_channels, kernel_size=3, padding=1, dtype=torch.float32
        )

    @staticmethod
    def _validate_count(value: int, low: int, high: int, name: str) -> None:
        if not isinstance(value, int) or isinstance(value, bool):
            raise TypeError(f"{name} must be an integer")
        if not low <= value <= high:
            raise ValueError(f"{name} must be in [{low}, {high}]")

    def _validate_tensor(self, value: torch.Tensor, name: str) -> None:
        if not isinstance(value, torch.Tensor):
            raise TypeError(f"{name} must be a torch.Tensor")
        if value.dtype != torch.float32 or self.learned_image.weight.dtype != torch.float32:
            raise TypeError(f"{name} and the model must be float32")
        if value.device != self.learned_image.weight.device:
            raise ValueError(f"{name} must be on the model's device")
        if not torch.isfinite(value).all().item():
            raise ValueError(f"{name} must contain only finite values")

    @staticmethod
    def _validate_range(image: torch.Tensor, name: str) -> None:
        low, high = torch.aminmax(image)
        if low.item() < 0.0 or high.item() > 1.0:
            raise ValueError(f"{name} pixels must be in [0, 1]")

    def _encode(self, frames: torch.Tensor) -> torch.Tensor:
        # Pure rearrangement: the four subpixel channels recover every input
        # pixel via pixel_shuffle. The learned channels add local features.
        raw_channels = F.pixel_unshuffle(frames, downscale_factor=2)
        learned = F.silu(self.learned_image(raw_channels))
        return torch.cat((raw_channels, learned), dim=1)

    def encode_frame(self, frame: torch.Tensor) -> torch.Tensor:
        """Encode a single batch of frames to [B,C,32,32]."""
        self._validate_tensor(frame, "frame")
        if frame.ndim != 4 or frame.shape[0] < 1 or frame.shape[1:] != (1, 64, 64):
            raise ValueError("frame must have shape [B,1,64,64], B >= 1")
        self._validate_range(frame, "frame")
        return self._encode(frame)

    @staticmethod
    def _action_map(
        latent: torch.Tensor, action: torch.Tensor | None
    ) -> torch.Tensor:
        if action is None:
            values = latent.new_zeros((latent.shape[0], 3))
        else:
            values = torch.cat((action, torch.ones_like(action[:, :1])), dim=1)
        return values[:, :, None, None].expand(-1, -1, latent.shape[-2], latent.shape[-1])

    def _update(
        self, latent: torch.Tensor, memory: torch.Tensor, action: torch.Tensor | None
    ) -> torch.Tensor:
        action_plane = self._action_map(latent, action)
        gate_logits, candidate_logits = self.transition(
            torch.cat((latent, memory, action_plane), dim=1)
        ).chunk(2, dim=1)
        gate = torch.sigmoid(gate_logits)
        return torch.lerp(memory, torch.tanh(candidate_logits), gate)

    def forward(
        self,
        history: torch.Tensor,
        horizon: int,
        actions: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Return [B,H,C,32,32]; rolled predictions feed the next transition."""
        self._validate_count(horizon, 1, self.MAX_HORIZON, "horizon")
        self._validate_tensor(history, "history")
        if history.ndim != 5 or history.shape[0] < 1 or history.shape[2:] != (1, 64, 64):
            raise ValueError("history must have shape [B,T,1,64,64], B >= 1")
        batch, steps = history.shape[:2]
        self._validate_count(steps, 2, self.MAX_HISTORY, "history length")
        self._validate_range(history, "history")
        if actions is not None:
            self._validate_tensor(actions, "actions")
            if actions.shape != (batch, horizon, 2):
                raise ValueError("actions must have shape [B,horizon,2]")

        observations = self._encode(history.reshape(batch * steps, 1, 64, 64))
        observations = observations.reshape(
            batch, steps, self.latent_channels, self.FEATURE_SIDE, self.FEATURE_SIDE
        )
        memory = history.new_zeros((batch, self.hidden_channels, self.FEATURE_SIDE, self.FEATURE_SIDE))
        # In this interface past actions are not provided. Each actual past
        # frame except the last updates memory with action marked unknown.
        for step in range(steps - 1):
            memory = self._update(observations[:, step], memory, None)

        current = observations[:, -1]
        predictions = []
        for step in range(horizon):
            action = None if actions is None else actions[:, step]
            memory = self._update(current, memory, action)
            current = current + self.predict_delta(memory)
            predictions.append(current)
        return torch.stack(predictions, dim=1)
