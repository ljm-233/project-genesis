# SPDX-FileCopyrightText: 2026 ljm-233
# SPDX-License-Identifier: AGPL-3.0-only
"""Experiment 00 coordinate baseline: distributions and two deterministic examples."""

import argparse
from collections import Counter
from html import escape
import json
from math import ceil, dist
from pathlib import Path
from random import Random
from statistics import mean, median

from .ball import SIZE, MotionTable, constant_velocity, episode, rollout


METHODS = ("inertia", "no_action", "action")
BIN_LABELS = ("0", "(0, 1]", "(1, 5]", "(5, 20]", "> 20")
PALETTE = ("#197969", "#75b8a2", "#dec680", "#dd895a", "#9d4235")
LABELS = {
    "zh": {
        "title": "实验 00：30 步预测，别只看一条轨迹",
        "setup": "种子 {seed} · 训练 {train} 条 · 测试 {test} 条（{hits} 条发生碰撞）",
        "distribution": "30 步终点误差分布（格）",
        "methods": ("匀速外推", "无动作经验表", "有动作经验表"),
        "stats": "均值 / 中位数 / 95 分位 / 最大值（格）",
        "exact": "有动作经验表：{path}/{total} 条整段完全对上；{end}/{total} 条终点对上。",
        "first": "单条示例 · 首条碰撞轨迹（第 {index} 条）",
        "worst": "单条示例 · 有动作经验表误差最大（第 {index} 条）",
        "ends": "终点误差 {error:.2f} 格{divergence}",
        "divergence": " · 第 {step} 步首次偏离",
        "match": " · 全程吻合",
        "truth": "模拟器参考",
        "action": "有动作预测",
        "unit": "各条形为该方法的 100% 样本；区间右端包含。越界预测不裁掉。",
        "scope": "参考来自离散模拟器，非实测。输入是坐标和动作，不是像素；样例按固定规则选出。",
    },
    "en": {
        "title": "Experiment 00: Beyond one 30-step rollout",
        "setup": "Seed {seed} · {train} training trajectories · {test} test trajectories ({hits} with collisions)",
        "distribution": "Distribution of 30-step endpoint error (cells)",
        "methods": ("Constant velocity", "Action-blind table", "Action-conditioned table"),
        "stats": "Mean / Median / 95th percentile / Maximum (cells)",
        "exact": "Action-conditioned table: {path}/{total} full paths matched; {end}/{total} endpoints matched.",
        "first": "Single example · First collision (test #{index})",
        "worst": "Single example · Largest action-table error (test #{index})",
        "ends": "Endpoint error {error:.2f} cells{divergence}",
        "divergence": " · First mismatch at step {step}",
        "match": " · All steps matched",
        "truth": "Sim. ref.",
        "action": "Action-conditioned prediction",
        "unit": "Each bar represents 100% of samples. Right bin endpoints are included. Predictions are not clipped.",
        "scope": "Reference paths come from the discrete simulator, not measurements. Inputs are coordinates and actions. Examples follow a fixed selection rule.",
    },
}


def _bin(error):
    return next((i for i, hi in enumerate((0, 1, 5, 20)) if error <= hi), 4)


def _stats(errors, path_exact, exits):
    ordered = sorted(errors)
    bins = Counter(map(_bin, errors))
    return {
        "mean": mean(errors), "median": median(errors),
        "p95": ordered[ceil(len(ordered) * .95) - 1], "max": ordered[-1],
        "endpoint_exact": bins[0], "path_exact": path_exact, "out_of_bounds": exits,
        "bins": [bins[i] for i in range(len(BIN_LABELS))],
    }


def evaluate(*, seed=42, train_count=256, test_count=1000):
    """Use the Experiment 00 protocol, retaining aggregate counts and two examples."""
    if (type(seed) is not int or seed < 0 or type(train_count) is not int
            or train_count < 1 or type(test_count) is not int or test_count < 1):
        raise ValueError("seed must be non-negative; trajectory counts must be positive integers")
    train_rng, test_rng = Random(2 * seed), Random(2 * seed + 1)
    full, blind = MotionTable(), MotionTable(use_actions=False)
    for _ in range(train_count):
        sample = episode(train_rng, 64)
        full.fit(sample.points, sample.actions)
        blind.fit(sample.points, sample.actions)
    predictors = dict(zip(METHODS, (constant_velocity, blind.predict, full.predict), strict=True))
    errors = {name: [] for name in METHODS}
    exact, exits = Counter(), Counter()
    first = worst = None
    collision_count = 0
    for index in range(1, test_count + 1):
        sample = episode(test_rng, 31)
        truth = sample.points[1:]
        hit = any(sample.hits[1:])
        collision_count += hit
        for name, fn in predictors.items():
            path = rollout(fn, *sample.points[:2], sample.actions[1:])
            error = dist(path[-1], truth[-1])
            errors[name].append(error)
            exact[name] += path == truth
            exits[name] += any(not (0 <= x < SIZE and 0 <= y < SIZE) for x, y in path)
            if name == "action" and ((first is None and hit) or worst is None or error > worst["error"]):
                mismatch = next((i for i, (a, b) in enumerate(zip(path, truth, strict=True)) if a != b), None)
                example = {"index": index, "truth": truth, "action": path,
                           "error": error, "first_mismatch": mismatch}
                if first is None and hit:
                    first = example
                if worst is None or error > worst["error"]:
                    worst = example
    return {
        "experiment": "00-coordinate-tables", "seed": seed, "train_count": train_count,
        "test_count": test_count, "horizon": 30, "collision_count": collision_count,
        "methods": {name: _stats(errors[name], exact[name], exits[name]) for name in METHODS},
        "examples": {"first_collision": first, "worst_action": worst},
    }


def draw(report, lang="zh"):
    label = LABELS[lang]
    svg = ['<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 920 805" role="img" '
           'aria-labelledby="title" font-family="system-ui,sans-serif" fill="#172e43">',
           f'<title id="title">{escape(label["title"])}</title>',
           '<rect width="920" height="805" rx="20" fill="#f0f5f8"/>']
    def txt(x, y, s, size=16, bold=False):
        weight = ' font-weight="700"' if bold else ''
        svg.append(f'<text x="{x}" y="{y}" font-size="{size}"{weight}>{escape(s)}</text>')

    n = report["test_count"]
    txt(28, 44, label["title"], 28, True)
    txt(28, 72, label["setup"].format(seed=report["seed"], train=report["train_count"],
                                     test=n, hits=report["collision_count"]))
    txt(28, 115, label["distribution"], 21, True)
    for i, (name, color) in enumerate(zip(BIN_LABELS, PALETTE, strict=True)):
        x = 28 + 107 * i
        svg.append(f'<rect x="{x}" y="132" width="15" height="15" rx="2" fill="{color}"/>')
        txt(x + 22, 145, name, 14)
    txt(640, 145, label["stats"], 13)
    for i, (method, name) in enumerate(zip(METHODS, label["methods"], strict=True)):
        m = report["methods"][method]
        y = 174 + 41 * i
        txt(28, y + 16, name, 15, True)
        x = 230.
        for count, color in zip(m["bins"], PALETTE, strict=True):
            width = 385 * count / n
            if count:
                svg.append(f'<rect x="{x:.3f}" y="{y}" width="{width:.3f}" height="21" fill="{color}"/>')
            x += width
        txt(640, y + 16, " / ".join(f"{m[k]:.2f}" for k in ("mean", "median", "p95", "max")), 15)
    act = report["methods"]["action"]
    txt(28, 304, label["unit"], 13)
    txt(28, 335, label["exact"].format(path=act["path_exact"], end=act["endpoint_exact"], total=n), 16, True)

    examples = [(key, report["examples"][key]) for key in ("first_collision", "worst_action")
                if report["examples"][key] is not None]
    coords = [v for _, item in examples for key in ("truth", "action") for point in item[key] for v in point]
    lo, hi = min([0, *coords]), max([SIZE - 1, *coords])
    scale = 278 / (hi - lo)
    for i, (key, item) in enumerate(examples):
        x = 28 + i * 450
        title = label["first" if key == "first_collision" else "worst"]
        txt(x, 392, title.format(index=item["index"]), 17, True)
        def xy(point):
            return (x + 66 + (point[0] - lo) * scale, 416 + (point[1] - lo) * scale)
        sx, sy = xy((0, 0))
        size = (SIZE - 1) * scale
        svg.append(f'<rect x="{sx:.3f}" y="{sy:.3f}" width="{size:.3f}" height="{size:.3f}" '
                   'fill="white" stroke="#8194a4" stroke-width="2"/>')
        for track, color, style in (("truth", "#147970", 'stroke-width="4"'),
                                    ("action", "#b54e25", 'stroke-width="3" stroke-dasharray="6 5"')):
            points = " ".join(f"{px:.2f},{py:.2f}" for px,py in map(xy, item[track]))
            svg.append(f'<polyline points="{points}" fill="none" stroke="{color}" {style}/>')
        txt(x, 725, label["ends"].format(error=item["error"],
            divergence=label["match"] if item["first_mismatch"] is None
            else label["divergence"].format(step=item["first_mismatch"])), 15)
    svg.extend(['<path d="M28 748h24" stroke="#147970" stroke-width="4"/>',
                '<path d="M217 748h24" stroke="#b54e25" stroke-width="3" stroke-dasharray="6 5"/>'])
    txt(59, 753, label["truth"], 14)
    txt(248, 753, label["action"], 14)
    txt(28, 785, label["scope"], 13)
    return "\n".join([*svg, "</svg>"]) + "\n"


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--test-count", type=int, default=1000)
    p.add_argument("--lang", choices=LABELS, default="zh")
    p.add_argument("--output", type=Path, required=True, help="New output directory")
    args = p.parse_args(argv)
    try:
        result = evaluate(seed=args.seed, test_count=args.test_count)
        args.output.mkdir(parents=True, exist_ok=False)
        (args.output / "distribution.svg").write_text(draw(result, args.lang), encoding="utf-8")
        (args.output / "distribution.json").write_text(
            json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    except (ValueError, OSError) as exc:
        p.exit(2, f"Could not create experiment report: {exc}\n")


if __name__ == "__main__":
    main()
