# SPDX-FileCopyrightText: 2026 ljm-233
# SPDX-License-Identifier: AGPL-3.0-only
"""Train, replay, and compare the Genesis CPU lesson against its archived baseline."""

import argparse

import json
import math
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
OUTPUT = ROOT / "runs" / "ci"
BASELINE = ROOT / "results" / "first_model" / "metrics.json"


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


def run_script(name, *args):
    return subprocess.run([sys.executable, str(ROOT / "scripts" / name), *args],
                          cwd=ROOT, check=False).returncode


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=OUTPUT, help="New or empty results directory")
    args = parser.parse_args(argv)
    output = args.output.resolve()
    try:
        output.mkdir(parents=True, exist_ok=True)
        if any(output.iterdir()):
            parser.exit(2, "Choose a new or empty results directory.\n")
    except OSError:
        parser.exit(2, "Could not open the results directory.\n")

    train = output / "train"
    replay = output / "replay"
    train_resource = output / "train-resource.json"
    reload_resource = output / "reload-resource.json"
    regression = output / "regression.json"
    trained_path = train / "metrics.json"
    command = [sys.executable, str(ROOT / "first_model.py"), "--lang", "en"]

    def measure(phase, destination, *extra):
        return run_script("measure_training.py", "--phase", phase, "--output",
                          destination, "--", *command, *extra)

    result = measure("train", train_resource, "--output", train)
    if result:
        return result
    result = measure("reload", reload_resource, "--weights", train / "weights.npz",
                     "--output", replay)
    if result:
        return result
    try:
        summary = report(json.loads(trained_path.read_text(encoding="utf-8")),
                         json.loads((replay / "evaluation.json").read_text(encoding="utf-8")))
    except (OSError, ValueError, KeyError, TypeError):
        print("CPU training and weight replay could not be verified.", file=sys.stderr)
        return 1
    (output / "summary.md").write_text(summary + "\n", encoding="utf-8")
    print(summary)

    # Preserve the diagnostic reports even when the model regresses, but fail CI.
    result = run_script("model_regression.py", "--baseline", BASELINE,
                        "--candidate", trained_path, "--output", regression)
    reported = run_script("training_report.py", "--candidate", trained_path,
                          "--regression", regression, "--train", train_resource,
                          "--reload", reload_resource, "--output", output)
    return result or reported


if __name__ == "__main__":
    sys.exit(main())
