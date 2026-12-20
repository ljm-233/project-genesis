# SPDX-FileCopyrightText: 2026 ljm-233
# SPDX-License-Identifier: AGPL-3.0-only

"""Experiment 00. Learn a discrete motion table, then roll it out without feedback."""
import argparse
import sys
from collections import Counter, defaultdict
from dataclasses import dataclass
from math import dist
from pathlib import Path
from random import Random
import json

Point = tuple[int, int]
SIZE = 64
HORIZONS = (1, 5, 15, 30)


@dataclass
class Episode:
    points: list[Point]
    actions: list[Point]
    hits: list[bool]


def axis_step(position, velocity, impulse):
    speed = max(-3, min(3, velocity + impulse))
    target = position + speed
    if target < 0:
        return -target, -speed, True
    if target >= SIZE:
        return 2 * (SIZE - 1) - target, -speed, True
    return target, speed, False


def episode(rng, steps):
    """Keep velocity private. points[t+1] follows actions[t] at points[t]."""
    points = [(rng.randrange(SIZE), rng.randrange(SIZE))]
    velocity = (rng.randint(-3, 3), rng.randint(-3, 3))
    actions, hits = [], []
    for _ in range(steps):
        action = (rng.randint(-1, 1), rng.randint(-1, 1))
        x, vx, hx = axis_step(points[-1][0], velocity[0], action[0])
        y, vy, hy = axis_step(points[-1][1], velocity[1], action[1])
        points.append((x, y))
        velocity = (vx, vy)
        actions.append(action)
        hits.append(hx or hy)
    return Episode(points, actions, hits)


class MotionTable:
    """Predict the most frequent observed displacement for each local context."""

    def __init__(self, use_actions=True):
        self.use_actions = use_actions
        self.counts = defaultdict(Counter)

    def key(self, previous, current, action):
        return (current, current - previous, action if self.use_actions else None)

    def fit(self, points, actions):
        for t in range(1, len(actions)):
            for prev, cur, act, nxt in zip(points[t-1], points[t], actions[t], points[t+1]):
                self.counts[self.key(prev, cur, act)][nxt - cur] += 1

    def predict_axis(self, previous, current, action):
        counts = self.counts.get(self.key(previous, current, action))
        delta = counts.most_common(1)[0][0] if counts else current - previous
        return current + delta

    def predict(self, previous, current, action):
        return tuple(self.predict_axis(*axis) for axis in zip(previous, current, action))


def constant_velocity(previous, current, action):
    return tuple(2 * cur - prev for prev, cur in zip(previous, current))


def rollout(predict, previous, current, actions):
    path = [current]
    for action in actions:
        previous, current = current, predict(previous, current, action)
        path.append(current)
    return path


def benchmark(seed=42, train_count=256, test_count=100):
    train_rng, test_rng = Random(2 * seed), Random(2 * seed + 1)
    full, blind = MotionTable(), MotionTable(use_actions=False)
    for _ in range(train_count):
        sample = episode(train_rng, 64)
        for table in (full, blind):
            table.fit(sample.points, sample.actions)

    predictors = {"inertia": constant_velocity, "no_action": blind.predict, "learned": full.predict}
    sums = {name: Counter() for name in predictors}
    hit_sums = Counter()
    hit_count = 0
    example = None
    for _ in range(test_count):
        sample = episode(test_rng, max(HORIZONS) + 1)
        truth = sample.points[1:]
        paths = {name: rollout(fn, *sample.points[:2], sample.actions[1:])
                 for name, fn in predictors.items()}
        hit = any(sample.hits[1:])
        if hit:
            hit_count += 1
            if example is None:
                example = {"truth": truth, **paths}
        for name, path in paths.items():
            for h in HORIZONS:
                sums[name][h] += dist(path[h], truth[h])
            if hit:
                hit_sums[name] += dist(path[-1], truth[-1])

    result = {
        "seed": seed, "train_episodes": train_count, "test_episodes": test_count,
        "train_steps_per_episode": 64, "collision_episodes": hit_count,
        "mean_position_error_grid_units": {
            name: {str(h): round(totals[h] / test_count, 4) for h in HORIZONS}
            for name, totals in sums.items()
        },
        "collision_subset_error_at_30": {
            name: round(hit_sums[name] / hit_count, 4) if hit_count else None
            for name in predictors
        },
    }
    return result, example


CHART_TEXT = {
    "zh": {
        "title": "30 步滚动预测。青色实线为离散模拟器参考轨迹（非实测），橙色虚线为预测。",
        "heading": "实验 00　/　30 步预测",
        "truth": "模拟器参考", "prediction": "模型预测",
        "inertia": "匀速外推", "learned": "动作条件经验表",
        "error": "终点误差 {error:.2f} 格",
    },
    "en": {
        "title": "30-step rollout. Solid teal shows the discrete simulator reference, not measurements; dashed orange shows the prediction.",
        "heading": "Experiment 00 / 30-step rollout",
        "truth": "Sim. reference", "prediction": "Predicted",
        "inertia": "Constant velocity", "learned": "Action-conditioned table",
        "error": "Final error {error:.2f} cells",
    },
}


def chart(paths, lang="zh"):
    """Draw both panels in the same coordinate system, including out-of-bounds predictions."""
    labels = CHART_TEXT[lang]
    tracks = ("truth", "inertia", "learned")
    values = [v for name in tracks for point in paths[name] for v in point]
    lo, hi = min(0, min(values)), max(SIZE - 1, max(values))
    scale = 310 / (hi - lo)
    offset = 45 - lo * scale
    width = (SIZE - 1) * scale

    def xy(p):
        return tuple(offset + v * scale for v in p)

    svg = ['<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 840 486" '
           'font-family="system-ui, sans-serif" fill="#162d49">',
           f'<title>{labels["title"]}</title>',
           '<rect width="840" height="486" fill="#f2f6fa" rx="14"/>',
           f'<text x="30" y="38" font-size="20" font-weight="bold">{labels["heading"]}</text>',
           '<path d="M505 31h35" stroke="#087d78" stroke-width="4"/>',
           f'<text x="550" y="36" font-size="15">{labels["truth"]}</text>',
           '<path d="M660 31h35" stroke="#c44c12" stroke-width="3" stroke-dasharray="6 4"/>',
           f'<text x="705" y="36" font-size="15">{labels["prediction"]}</text>']
    for i, name in enumerate(("inertia", "learned")):
        label = labels[name]
        error = dist(paths[name][-1], paths["truth"][-1])
        error_label = labels["error"].format(error=error)
        svg.extend([f'<g transform="translate({10 + i*420} 75)">',
                    f'<text x="200" y="14" text-anchor="middle" font-size="17">{label}</text>',
                    f'<rect x="{offset:.2f}" y="{offset:.2f}" width="{width:.2f}" height="{width:.2f}" '
                    'fill="#fff" stroke="#8296b2" stroke-width="2"/>'])
        for track, color, style in [("truth", "#087d78", 'stroke-width="5"'),
                                    (name, "#c44c12", 'stroke-width="2.8" stroke-dasharray="6 4"')]:
            points = [xy(p) for p in paths[track]]
            coords = " ".join(f"{x:.2f},{y:.2f}" for x, y in points)
            svg.append(f'<polyline points="{coords}" stroke="{color}" fill="none" '
                       f'stroke-linejoin="round" {style}/>')
            x, y = points[-1]
            radius = 7 if track == "truth" else 4
            svg.append(f'<circle cx="{x:.2f}" cy="{y:.2f}" r="{radius}" fill="{color}"/>')
        x, y = xy(paths["truth"][0])
        svg.extend([f'<circle cx="{x:.2f}" cy="{y:.2f}" r="5" fill="#162d49"/>',
                    f'<text x="200" y="394" text-anchor="middle" font-size="15">{error_label}</text></g>'])
    return "\n".join(svg + ["</svg>"]) + "\n"


def print_usage_notice(lang):
    if lang == "zh":
        message = ("请阅读 LICENSE 和 NO-CLAUDE.md。使用代码请遵守 AGPL-3.0。"
                   "官方开发还须禁用 Claude 和 Claude Code，并披露 AI 工具。")
    else:
        message = ("Read LICENSE and NO-CLAUDE.md. Follow AGPL-3.0. "
                   "Official contributors must also avoid Claude and Claude Code "
                   "and disclose AI tools.")
    print(message, file=sys.stderr)


def main():
    parser = argparse.ArgumentParser(description="实验 00 · 小球轨迹预测 / " + __doc__)
    parser.add_argument("--lang", choices=CHART_TEXT, default="zh",
                        help="轨迹图语言 / Chart language (default: zh)")
    parser.add_argument("--output", type=Path, default=Path("runs/first"),
                        help="输出目录 / Output directory")
    parser.add_argument("--seed", type=int, default=42, help="随机种子 / Random seed")
    args = parser.parse_args()
    print_usage_notice(args.lang)
    metrics, example = benchmark(seed=args.seed)
    args.output.mkdir(parents=True, exist_ok=True)
    report = json.dumps(metrics, indent=2)
    (args.output / "baseline.json").write_text(report + "\n", encoding="utf-8")
    if example:
        (args.output / "trajectory.svg").write_text(chart(example, args.lang), encoding="utf-8")
    print(report)


if __name__ == "__main__":
    main()
