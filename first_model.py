# SPDX-FileCopyrightText: 2026 ljm-233
# SPDX-License-Identifier: AGPL-3.0-only
"""在 CPU 上训练小球位移分类器，或用 NumPy 载入已保存的权重。"""

import argparse
import csv
import json
from pathlib import Path
from random import Random
from time import perf_counter

import numpy as np

from experiments.ball import HORIZONS, SIZE, benchmark, episode, print_usage_notice


def features(prev, cur, action):
    # 横纵轴共享权重。每个样本只有位置、最近一次位移和即将执行的动作。
    return np.stack([cur / (SIZE - 1), (cur - prev) / 3, action], axis=-1)


def training_data(seed):
    rng = Random(2 * seed)
    train = [episode(rng, 64) for _ in range(256)]
    p = np.array([e.points for e in train])
    a = np.array([e.actions for e in train])
    x = features(p[:, :-2], p[:, 1:-1], a[:, 1:]).reshape(-1, 3)
    y = (p[:, 2:] - p[:, 1:-1]).ravel()
    return x, y


def train_model(seed, max_iter, output):
    from sklearn.neural_network import MLPClassifier
    from threadpoolctl import threadpool_limits

    x, y = training_data(seed)
    net = MLPClassifier(hidden_layer_sizes=(32, 32), batch_size=256,
                        learning_rate_init=0.005, max_iter=max_iter, random_state=seed)
    with threadpool_limits(limits=1):
        start = perf_counter()
        net.fit(x, y)
        elapsed = perf_counter() - start

    with (output / "loss.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f, lineterminator="\n")
        writer.writerow(["epoch", "training_loss"])
        writer.writerows(enumerate(net.loss_curve_, start=1))
    # 只保存数值数组，推理无需反序列化 Python 对象。
    np.savez_compressed(output / "weights.npz", classes=net.classes_,
                        **{f"w{i}": w for i, w in enumerate(net.coefs_)},
                        **{f"b{i}": b for i, b in enumerate(net.intercepts_)})
    return net.predict, {"fit_seconds": round(elapsed, 2), "iterations": net.n_iter_,
                         "max_iter": max_iter, "axis_samples": len(y)}


def load_predictor(path):
    with np.load(path, allow_pickle=False) as archive:
        layers = [(archive[f"w{i}"], archive[f"b{i}"]) for i in range(3)]
        classes = archive["classes"]

    def predict(x):
        for weight, bias in layers[:-1]:
            x = np.maximum(x @ weight + bias, 0)
        # softmax 不改变最大分数的类别。
        scores = x @ layers[-1][0] + layers[-1][1]
        return classes[scores.argmax(axis=1)]

    return predict


def evaluate(predict, seed):
    rng = Random(2 * seed + 1)
    test = [episode(rng, max(HORIZONS) + 1) for _ in range(100)]
    truth = np.array([e.points for e in test])
    actions = np.array([e.actions for e in test])
    # 只观察前两帧，之后用自己的预测继续推演。
    prev, cur = truth[:, 0], truth[:, 1]
    errors = {}
    for h in range(1, max(HORIZONS) + 1):
        inputs = features(prev, cur, actions[:, h]).reshape(-1, 3)
        delta = predict(inputs).reshape(cur.shape)
        prev, cur = cur, cur + delta
        if h in HORIZONS:
            error = np.linalg.norm(cur - truth[:, h+1], axis=1).mean()
            errors[str(h)] = round(float(error), 4)
    table = benchmark(seed)[0]["mean_position_error_grid_units"]["learned"]
    return {"seed": seed, "test_episodes": len(test),
            "mean_position_error_grid_units": {"mlp": errors, "motion_table": table}}


def main():
    parser = argparse.ArgumentParser(description=__doc__ + " Train on CPU or replay saved weights.")
    parser.add_argument("--lang", choices=("zh", "en"), default="zh",
                        help="终端输出语言 / Console language (default: zh)")
    parser.add_argument("--seed", type=int, default=42, help="随机种子 / Random seed")
    parser.add_argument("--max-iter", type=int, default=150, help="训练轮数上限 / Maximum epochs")
    parser.add_argument("--output", type=Path, default=Path("runs/first_model"),
                        help="输出目录 / Output directory")
    parser.add_argument("--weights", type=Path, help="只评测已有权重 / Evaluate saved weights only")
    args = parser.parse_args()
    print_usage_notice(args.lang)
    args.output.mkdir(parents=True, exist_ok=True)
    if args.weights:
        result = evaluate(load_predictor(args.weights), args.seed)
        filename = "evaluation.json"
    else:
        predict, training = train_model(args.seed, args.max_iter, args.output)
        if args.lang == "en":
            print("Fit time {fit_seconds:.2f} s, {iterations} epochs, "
                  "{axis_samples} single-axis samples".format(**training))
        else:
            print("训练用时 {fit_seconds:.2f} 秒，共 {iterations} 轮，单轴样本数 {axis_samples}".format(**training))
        result = evaluate(predict, args.seed)
        result["training"] = training
        filename = "metrics.json"

    scores = result["mean_position_error_grid_units"]
    for h, error in scores["mlp"].items():
        table = scores["motion_table"][h]
        if args.lang == "en":
            print(f"Step {int(h):2} mean error (cells)  MLP {error:.4f}  Motion table {table:.4f}")
        else:
            print(f"第 {int(h):2} 步平均位置误差（格）  神经网络 {error:.4f}  经验表 {table:.4f}")
    (args.output / filename).write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
