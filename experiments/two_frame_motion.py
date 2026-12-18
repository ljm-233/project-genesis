# SPDX-FileCopyrightText: 2026 ljm-233
# SPDX-License-Identifier: AGPL-3.0-only
"""Explicit stages for a new, local-only, two-frame SI experiment."""
import argparse
from hashlib import sha256
import json
from pathlib import Path
from secrets import SystemRandom

import torch
from torch.nn import functional as F

from experiments import motion_pairs as data
from experiments.shared_visual_objective import VisualObjective
from experiments.shared_visual_world_model import SpatialWorldModel
from experiments.train_curriculum import configure_deterministic_cuda

SEEDS = range(1, 6)
BATCH, EPOCHS = 16, 20


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def save(path, obj):
    with path.open("x") as stream:
        json.dump(obj, stream, indent=2, allow_nan=False)
        stream.write("\n")


def source_hashes():
    modules = ("two_frame_motion", "motion_pairs", "physical_frames", "exact_zero_g",
               "shared_visual_objective", "shared_visual_world_model", "train_curriculum")
    return {name: digest(Path(__file__).with_name(name + ".py")) for name in modules}


def prepare(root):
    # Two training, one calibration, one evaluation tile per row and column.
    rng = SystemRandom()
    rows, cols = [rng.sample(range(4), 4) for _ in range(2)]
    rings = [[4*rows[i] + cols[(i+j) % 4] for i in range(4)] for j in range(4)]
    groups = dict(train=rings[0]+rings[1], calibration=rings[2], evaluation=rings[3])
    report = data.audit(groups)
    root.mkdir(mode=0o700)
    save(root/"plan.json", dict(groups=groups, audit=report, sources=source_hashes(),
                                torch=str(torch.__version__), epochs=EPOCHS, batch=BATCH))
    print(digest(root/"plan.json"))


def images(points):
    raw = bytearray().join(data.frame(p) for p in points)
    return torch.frombuffer(raw, dtype=torch.uint8).reshape(-1, 1, 64, 64).float().div_(255)


def train(tiles, seed, device, output):
    # Only the history and first future image reach the optimizer.
    clips = images(p for path in data.windows(tiles) for p in path[:3]).view(-1, 3, 1, 64, 64)
    torch.manual_seed(seed)
    model = SpatialWorldModel().to(device)
    objective = VisualObjective(model).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=.001, weight_decay=.01)
    order = torch.Generator().manual_seed(1000 + seed)
    steps = 0
    for _ in range(EPOCHS):
        for ids in torch.randperm(len(clips), generator=order).split(BATCH):
            x = clips[ids].to(device)
            optimizer.zero_grad(set_to_none=True)
            loss = objective(model, x[:, :2], x[:, 2:], actions=None)["loss"]
            if not torch.isfinite(loss):
                raise ValueError("nonfinite training loss")
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5, error_if_nonfinite=True)
            optimizer.step()
            objective.update_target(model)
            steps += 1
    if not all(torch.isfinite(p).all() for p in model.parameters()):
        raise ValueError("nonfinite weights")
    torch.save(model.cpu().state_dict(), output)
    return dict(seed=seed, steps=steps, sha256=digest(output), last_train_loss=loss.item())


@torch.no_grad()
def calibrate(model, tiles):
    # Single real frames only. Fit a mean 5x5 learned-feature template per subcell phase.
    points = list(data.centers(tiles))
    bg = model.encode_frame(torch.zeros(1, 1, 64, 64))[:, 4:]
    maps = model.encode_frame(images(points))[:, 4:] - bg
    bins = [[] for _ in range(16)]
    for z, (x, y) in zip(maps, points, strict=True):
        col, dx = divmod(x, 4)
        row, dy = divmod(128-y, 4)
        bins[dy*4+dx].append(z[:, row-2:row+3, col-2:col+3])
    return bg, torch.stack([torch.stack(bucket).mean(0) for bucket in bins])


def decode(z, probe):
    # Nearest translated single-disk template by squared distance. No history or time input.
    bg, bank = probe
    score = 2*F.conv2d(z[:, 4:]-bg, bank, padding=2) - bank.square().sum((1, 2, 3))[None, :, None, None]
    peak, index = score.flatten(1).max(1)
    phase, cell = index // 1024, index % 1024
    xy = torch.stack((2*(cell % 32) + (phase % 4)/2, 64 - 2*(cell // 32) - (phase // 4)/2), 1)
    unique = (score.flatten(1) == peak[:, None]).sum(1) == 1
    valid = (torch.isfinite(score.flatten(1)).all(1) & unique & (peak > 0)
             & ((xy >= 1) & (xy <= 63)).all(1))
    return xy.masked_fill(~valid[:, None], float("nan"))


def pixel_position(x):
    # Independent baseline only: midpoint of the illuminated pixel bounding box.
    axis = torch.arange(64)
    def midpoint(mask):
        return (axis.masked_fill(~mask, 64).amin(-1) + axis.masked_fill(~mask, -1).amax(-1) + 1)/2
    return torch.stack((midpoint(x[:, 0].amax(1) > 0), 64-midpoint(x[:, 0].amax(2) > 0)), 1)


def same_early_pairs(paths):
    # Hold the earlier image fixed instead. Pair opposite transitions if both are present.
    index = {path[:2]: i for i, path in enumerate(paths)}
    pairs = []
    for (a, b), i in index.items():
        j = index.get((a, (2*a[0]-b[0], 2*a[1]-b[1])))
        if j is not None and i < j:
            pairs.append((i, j))
    return torch.tensor(pairs)


def metrics(pred, truth, center, h, early_pairs):
    valid = torch.isfinite(pred).all(1)
    if not valid.all():
        return dict(n=len(pred), invalid=int((~valid).sum()))  # No selective scoring.
    delta = truth-center
    length = delta.norm(dim=1)
    unit = delta/length[:, None]
    disp = pred-center
    forward = (disp*unit).sum(1)
    side = (disp*unit.flip(1)).sum(1).abs()
    correct = forward > side
    error = (pred-truth).norm(dim=1)
    relative = error/length
    pairs = correct.view(-1, 2).all(1)
    early = correct[early_pairs].all(1)
    return dict(n=len(pred), invalid=0, same_early_n=len(early), same_early_correct=int(early.sum()),
                same_early_rate=early.double().mean().item(), mae_m=error.mean().item(), p95_m=error.quantile(.95).item(),
                normalized=relative.mean().item(), direction=correct.float().mean().item(),
                pairs=pairs.double().mean().item(), correct_pairs=int(pairs.sum()),
                per_speed={str(v): relative[length == h*v].mean().item() for v in (.5, 1.)})


def passes(row):
    if any(row[key]["invalid"] for key in ("model", "last_only", "swap", "real", "pixel_cv", "static")):
        return False
    model = row["model"]
    return (row["analytic_mae_m"] == 0 and row["real"]["mae_m"] == 0 and row["pixel_cv"]["mae_m"] == 0
            and min(model["pairs"], model["same_early_rate"]) >= .9
            and max(model["per_speed"].values()) <= .25
            and all(model["normalized"] + .25 <= row[key]["normalized"]
                    for key in ("static", "last_only", "swap")))


@torch.no_grad()
def evaluate(model, probe, tiles, horizon):
    paths = list(data.windows(tiles))
    early_pairs = same_early_pairs(paths)
    # Predict all arms before rendering any evaluation target.
    history = images(p for path in paths for p in path[:2]).view(-1, 2, 1, 64, 64)
    current = history[:, 1]
    opposite = history[:, 0].reshape(-1, 2, 1, 64, 64).flip(1).flatten(0, 1)
    arms = {"model": history, "last_only": torch.stack((current, current), 1),
            "swap": torch.stack((opposite, current), 1)}
    predictions = {}
    for name, x in arms.items():
        out = []
        for batch in x.split(32):
            latent = model(batch, horizon=horizon, actions=None)
            out.append(decode(latent.flatten(0, 1), probe).view(len(batch), horizon, 2))
        predictions[name] = torch.cat(out)
    center = torch.tensor([path[1] for path in paths])/2
    last = pixel_position(current)
    velocity = last - pixel_position(history[:, 0])
    report = []
    for h in range(1, horizon+1):
        points = [path[h+1] for path in paths]
        truth = torch.tensor(points)/2
        real = torch.cat([decode(model.encode_frame(x), probe) for x in images(points).split(32)])
        values = {k: p[:, h-1] for k, p in predictions.items()}
        values.update(real=real, static=last, pixel_cv=last+h*velocity)
        row = {k: metrics(v, truth, center, h, early_pairs) for k, v in values.items()}
        previous = torch.tensor([path[0] for path in paths])/2
        row["analytic_mae_m"] = (center + h*(center-previous) - truth).norm(dim=1).mean().item()
        row["step"] = h
        row["passed"] = passes(row)
        report.append(row)
    return report, predictions


def run(root, stage, pin, device):
    plan = root/"plan.json"
    if digest(plan) != pin:
        raise ValueError("plan SHA mismatch")
    spec = json.loads(plan.read_text())
    if spec["sources"] != source_hashes() or (spec["epochs"], spec["batch"]) != (EPOCHS, BATCH):
        raise ValueError("changed source or budget")
    if spec["torch"] != str(torch.__version__):
        raise ValueError("changed PyTorch version")
    groups = spec["groups"]
    dest = root/stage
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    if stage == "train":
        if device == "cuda":
            configure_deterministic_cuda()
            if not torch.cuda.is_available():
                raise ValueError("CUDA unavailable")
            torch.set_float32_matmul_precision("highest")
            torch.backends.cudnn.allow_tf32 = False
        dest.mkdir()
        receipts = []
        for seed in SEEDS:
            receipts.append(train(groups["train"], seed, device, dest/f"{seed}.pt"))
            print(receipts[-1], flush=True)
        save(dest/"complete.json", dict(pin=pin, device=device, runs=receipts))
        return
    trained = json.loads((root/"train/complete.json").read_text())
    if (trained["pin"] != pin or [r["seed"] for r in trained["runs"]] != list(SEEDS)
            or any(r["steps"] != EPOCHS * ((len(groups["train"])*200 + BATCH-1)//BATCH)
                   for r in trained["runs"])):
        raise ValueError("incomplete training")
    if stage == "five":
        first = json.loads((root/"one/report.json").read_text())
        if not first["passed"] or first["training"] != trained:
            raise ValueError("one-step gate not passed with these weights")
    dest.mkdir()
    results = []
    for r in trained["runs"]:
        name = str(r["seed"]) + ".pt"
        weights = root/"train"/name
        if digest(weights) != r["sha256"]:
            raise ValueError("changed weights")
        model = SpatialWorldModel()
        model.load_state_dict(torch.load(weights, weights_only=True, map_location="cpu"))
        model.eval().requires_grad_(False)
        probe_file = root/"one"/name
        if stage == "one":
            probe = calibrate(model, groups["calibration"])
            torch.save(probe, probe_file)
        else:
            if digest(probe_file) != first["results"][len(results)]["probe_sha256"]:
                raise ValueError("changed probe")
            probe = torch.load(probe_file, weights_only=True, map_location="cpu")
        rows, predictions = evaluate(model, probe, groups["evaluation"], 1 if stage == "one" else 5)
        if stage == "five":
            original = torch.load(root/"one"/("predictions-"+name), weights_only=True)
            for arm, values in predictions.items():
                if not torch.allclose(values[:, :1], original[arm], atol=0, rtol=0, equal_nan=True):
                    raise ValueError("five-step prefix changed")
        torch.save(predictions, dest/("predictions-"+name))
        results.append(dict(seed=r["seed"], probe_sha256=digest(probe_file), steps=rows))
    passed = all(row["passed"] for result in results for row in result["steps"])
    save(dest/"report.json", dict(training=trained, results=results, passed=passed))
    print(stage, "PASS" if passed else "STOP")
    return passed


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("prepare", "train", "one", "five"))
    parser.add_argument("--root", required=True, type=Path)
    parser.add_argument("--pin")
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    args = parser.parse_args()
    if args.stage == "prepare":
        prepare(args.root)
    else:
        if run(args.root, args.stage, args.pin, args.device) is False:
            raise SystemExit(1)
