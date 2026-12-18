# SPDX-FileCopyrightText: 2026 ljm-233
# SPDX-License-Identifier: AGPL-3.0-only
"""Train legacy 8×8 latent predictors on public discrete-grid TRAIN trajectories."""

import argparse
from copy import deepcopy
import hashlib
import json
import math
import os
from pathlib import Path

from .ball_frames import DATA_VERSION, DEFAULT_SEED, iter_visual_episodes

HORIZON = 5
STARTS = (1, 17, 33)
TRAIN_WINDOWS = 768


def bounded_int(lo, hi):
    def parse(value):
        try:
            n = int(value)
        except ValueError:
            raise argparse.ArgumentTypeError("must be an integer") from None
        if not lo <= n <= hi:
            raise argparse.ArgumentTypeError(f"must be in [{lo}, {hi}]")
        return n
    return parse


def train_data(torch, seed):
    pixels, impulses = bytearray(), bytearray()
    for source in iter_visual_episodes("train", seed=seed):
        for start in STARTS:
            window = source.window(start=start, horizon=HORIZON)
            pixels.extend(b"".join((*window.model_input.context_frames, *window.target_frames)))
            impulses.extend(v + 1 for pair in window.model_input.actions for v in pair)
    digest = hashlib.sha256()
    digest.update(pixels)
    digest.update(impulses)
    return (
        torch.frombuffer(pixels, dtype=torch.uint8).reshape(TRAIN_WINDOWS, 7, 1, 64, 64),
        torch.frombuffer(impulses, dtype=torch.uint8).reshape(TRAIN_WINDOWS, HORIZON, 2),
        digest.hexdigest(),
    )


def build_models(torch, *, zero_action=False):
    """Build the online encoder and a head with explicit action policy."""
    nn = torch.nn
    encoder = nn.Sequential(
        nn.Conv2d(1, 8, 5, stride=2, padding=2), nn.GELU(),
        nn.Conv2d(8, 12, 3, stride=2, padding=1), nn.GELU(),
        nn.Conv2d(12, 16, 3, stride=2, padding=1), nn.GELU(),
    )
    context = nn.Conv2d(32, 16, 1)
    residual = nn.Sequential(nn.Conv2d(18, 16, 3, padding=1), nn.SiLU(),
                             nn.Conv2d(16, 16, 3, padding=1))
    # Exact current-map persistence at update 0 in both arms.
    with torch.no_grad():
        context.weight.zero_()
        context.weight[:, 16:, 0, 0].copy_(torch.eye(16))
        context.bias.zero_()
        residual[-1].weight.zero_()
        residual[-1].bias.zero_()
    class SpatialHead(nn.ModuleDict):
        def forward(self, observed, actions):
            plan = torch.zeros_like(actions) if self.zero_action else actions
            return rollout(torch, self, observed, plan)

    head = SpatialHead({"context": context, "residual": residual})
    head.zero_action = zero_action
    return encoder, head


def rollout(torch, head, observed, actions):
    state = head["context"](torch.cat((observed[:, 0], observed[:, 1]), dim=1))
    maps = []
    for action in actions.unbind(dim=1):
        planes = action[:, :, None, None].expand(-1, -1, 8, 8)
        state = state + head["residual"](torch.cat((state, planes), dim=1))
        maps.append(state)
    return torch.stack(maps, dim=1)


def fit(torch, args):
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    torch.manual_seed(args.seed)
    generator = torch.Generator(device="cpu").manual_seed(args.seed + 1)
    encoder, actor = build_models(torch)
    device = torch.device(args.device)
    encoders = {"action": encoder.to(device), "zero_action": deepcopy(encoder)}
    targets = {name: deepcopy(model).eval().requires_grad_(False)
               for name, model in encoders.items()}
    heads = {"action": actor.to(device), "zero_action": deepcopy(actor)}
    heads["zero_action"].zero_action = True
    params = {name: [*encoders[name].parameters(), *head.parameters()]
              for name, head in heads.items()}
    optimizers = {name: torch.optim.AdamW(group, lr=0.002)
                  for name, group in params.items()}
    pixels, impulses, digest = train_data(torch, args.seed)
    last = {}
    for _ in range(args.updates):
        indices = torch.randint(TRAIN_WINDOWS, (args.batch_size,), generator=generator)
        with torch.no_grad():
            frames = pixels[indices].to(device=device, dtype=torch.float32).div_(255)
            actions = impulses[indices].to(device=device, dtype=torch.float32).sub_(1)
        for name, head in heads.items():
            optimizer = optimizers[name]
            optimizer.zero_grad(set_to_none=True)
            observed = encoders[name](frames[:, :2].flatten(0, 1)).reshape(-1, 2, 16, 8, 8)
            with torch.no_grad():
                future = targets[name](frames[:, 2:].flatten(0, 1)).reshape(-1, 5, 16, 8, 8)
            prediction = head(observed, actions)
            prediction_loss = torch.nn.functional.smooth_l1_loss(prediction, future, beta=0.5)
            # Per-channel spread across observed frames and spatial positions only.
            spread = (observed.var(dim=(0, 1, 3, 4), unbiased=False) + 1e-6).sqrt()
            loss = prediction_loss + 0.1 * (0.05 - spread).relu().mean()
            last[name] = {"loss": loss.item(), "prediction_loss": prediction_loss.item(),
                          "minimum_feature_std": spread.min().item()}
            if not all(math.isfinite(value) for value in last[name].values()):
                raise RuntimeError(f"{name} produced a non-finite loss")
            loss.backward()
            torch.nn.utils.clip_grad_norm_(params[name], 5, error_if_nonfinite=True)
            optimizer.step()
            with torch.no_grad():
                for ema, online in zip(targets[name].parameters(), encoders[name].parameters()):
                    ema.lerp_(online, 0.01)
    weights = {name: {k: v.detach().cpu() for k, v in module.state_dict().items()}
               for name, module in {**heads,
                   **{f"{arm}_encoder": m for arm, m in encoders.items()},
                   **{f"{arm}_target_encoder": m for arm, m in targets.items()}}.items()}
    if not all(t.isfinite().all().item() for state in weights.values() for t in state.values()):
        raise RuntimeError("training produced non-finite weights")
    return weights, {
        "protocol": "ball-visual-train-v1", "role": "train", "data_version": DATA_VERSION,
        "architecture": "legacy-standalone-spatial-8x8",
        "physics_protocol": "exp00-integer-grid-clipped-impulses",
        "objective": "smooth-l1-frozen-ema", "holdout_evaluated": False,
        "shared_spatial_world_model": False,
        "training_window_sha256": digest, "training_windows": TRAIN_WINDOWS,
        "seed": args.seed, "batch_seed": args.seed + 1, "updates_per_arm": args.updates,
        "batch_size": args.batch_size, "horizon": HORIZON, "starts": STARTS,
        "device": args.device, "torch_version": str(torch.__version__),
        "encoder": "joint-spatial-convolution-with-ema-target", "ema_decay": 0.99,
        "variance_floor": 0.05, "variance_weight": 0.1, "last_training_step": last,
    }


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", required=True, type=Path, help="new output directory")
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    parser.add_argument("--updates", type=bounded_int(1, 100), default=100)
    parser.add_argument("--batch-size", type=bounded_int(1, 24), default=24)
    parser.add_argument("--seed", type=bounded_int(0, 2**31 - 2), default=DEFAULT_SEED)
    args = parser.parse_args(argv)
    if os.path.lexists(args.output):
        parser.error("--output must be a new directory")
    if args.device == "cuda":
        os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    try:
        import torch
    except ModuleNotFoundError as error:
        if error.name != "torch":
            raise
        parser.error("PyTorch is required; install the build for your device in a virtual environment")
    if args.device == "cuda" and not torch.cuda.is_available():
        parser.error("CUDA was requested but is unavailable; no CPU fallback")
    try:
        args.output.mkdir(mode=0o700)
    except OSError as error:
        parser.error(f"cannot create output directory: {error}")
    weights, receipt = fit(torch, args)
    checkpoint_tmp = args.output / "checkpoint.tmp"
    torch.save(weights, checkpoint_tmp)
    receipt["checkpoint_sha256"] = hashlib.sha256(checkpoint_tmp.read_bytes()).hexdigest()
    checkpoint_tmp.replace(args.output / "checkpoint.pt")
    receipt_tmp = args.output / "receipt.tmp"
    receipt_tmp.write_text(json.dumps(receipt, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    receipt_tmp.replace(args.output / "receipt.json")
    print(f"Training complete: {args.output / 'receipt.json'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
