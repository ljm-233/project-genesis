# SPDX-FileCopyrightText: 2026 ljm-233
# SPDX-License-Identifier: AGPL-3.0-only
"""Train the CPU lesson and verify a fresh process can reproduce its scores."""

import json
import math
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
OUTPUT = ROOT / "runs" / "ci"


def report(trained, replay):
    for field in ("seed", "test_episodes", "mean_position_error_grid_units"):
        if trained[field] != replay[field]:
            raise ValueError(f"Weight replay differs from training in {field}")

    scores = trained["mean_position_error_grid_units"]
    lines = [
        "## CPU 训练与权重复测 / CPU training and replay",
        "",
        f"Seed {trained['seed']} · {trained['test_episodes']} trajectories · "
        f"{trained['training']['iterations']} epochs",
        "",
        "| 步数 / Step | 神经网络 / MLP | 经验表 / Motion table |",
        "| ---: | ---: | ---: |",
    ]
    for step in ("1", "5", "15", "30"):
        mlp = scores["mlp"][step]
        table = scores["motion_table"][step]
        if not all(math.isfinite(x) and x >= 0 for x in (mlp, table)):
            raise ValueError(f"Invalid mean error at step {step}")
        lines.append(f"| {step} | {mlp:.4f} | {table:.4f} |")
    lines.extend(["", "平均位置误差（格），复测一致。 / Mean position error in cells. Replay matched."])
    return "\n".join(lines)


def main():
    train = OUTPUT / "train"
    replay = OUTPUT / "replay"
    command = [sys.executable, "first_model.py", "--lang", "en"]
    subprocess.run([*command, "--output", train], cwd=ROOT, check=True)
    subprocess.run([*command, "--weights", train / "weights.npz", "--output", replay],
                   cwd=ROOT, check=True)
    summary = report(json.loads((train / "metrics.json").read_text(encoding="utf-8")),
                     json.loads((replay / "evaluation.json").read_text(encoding="utf-8")))
    (OUTPUT / "summary.md").write_text(summary + "\n", encoding="utf-8")
    print(summary)


if __name__ == "__main__":
    main()
