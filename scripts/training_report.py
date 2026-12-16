# SPDX-FileCopyrightText: 2026 ljm-233
# SPDX-License-Identifier: AGPL-3.0-only
"""Render bilingual reports from explicit Project Genesis CPU lesson evidence files."""

import argparse
import json
import math
from pathlib import Path
import sys
import tempfile


HORIZONS = (1, 5, 15, 30)
METRIC = "mean_position_error_grid_units"
MEASUREMENTS = ("wall_seconds", "cpu_user_seconds", "cpu_system_seconds", "peak_rss_bytes")
SYSTEM_MEMORY = ("available_ram_bytes", "free_swap_bytes")
MAX_JSON_BYTES = 1024 * 1024

LABELS = {
    "title": ("创世计划：训练报告", "Project Genesis: Training report"),
    "evaluation": ("评估（平均位置误差，格；越低越好）",
                   "Evaluation (mean position error in grid cells; lower is better)"),
    "step": ("步数", "Horizon"),
    "motion": ("动作条件经验表", "Action-conditioned motion table"),
    "training": ("训练记录", "Training record"),
    "seed": ("随机种子", "Seed"),
    "test_episodes": ("测试轨迹数", "Test trajectories"),
    "iterations": ("实际训练轮数", "Training epochs"),
    "max_iter": ("训练轮数上限", "Epoch limit"),
    "axis_samples": ("轴向样本数（合计）", "Axis samples (total)"),
    "fit_seconds": ("模型拟合耗时（秒）", "Model fit time (s)"),
    "regression": ("回归检查（同测试种子与轨迹数）",
                   "Regression check (matched test seed and trajectory count)"),
    "passed": ("通过", "Passed"),
    "regressed": ("退步", "Regressed"),
    "invalid": ("无有效证据", "No valid evidence"),
    "omitted": ("未提供", "Not provided"),
    "unmeasured": ("未测量", "Not measured"),
    "undefined": ("不可计算", "Not computable"),
    "limit": ("允许的相对误差增幅", "Allowed relative error increase"),
    "baseline": ("基线（格）", "Baseline (cells)"),
    "candidate": ("候选（格）", "Candidate (cells)"),
    "change": ("相对变化", "Relative change"),
    "verdict": ("结论", "Verdict"),
    "resources": ("资源记录：训练和载入复测分开统计",
                  "Resource records: training and reload evaluation are measured separately"),
    "measure": ("项目", "Measurement"),
    "train": ("训练", "Training"),
    "reload": ("载入复测", "Reload evaluation"),
    "exit_code": ("进程退出码", "Process exit code"),
    "wall_seconds": ("总经过时间（秒）", "Wall time (s)"),
    "cpu_user_seconds": ("用户态 CPU 时间（秒）", "User CPU time (s)"),
    "cpu_system_seconds": ("内核态 CPU 时间（秒）", "System CPU time (s)"),
    "peak_rss_bytes": ("被监测进程的峰值常驻内存（字节）", "Monitored process peak RSS (bytes)"),
    "before_available_ram_bytes": ("系统可用内存：开始（字节）", "System available RAM: start (bytes)"),
    "after_available_ram_bytes": ("系统可用内存：结束（字节）", "System available RAM: end (bytes)"),
    "before_free_swap_bytes": ("系统空闲交换空间：开始（字节）", "System free swap: start (bytes)"),
    "after_free_swap_bytes": ("系统空闲交换空间：结束（字节）", "System free swap: end (bytes)"),
    "gpu": ("GPU 峰值显存", "Peak GPU memory"),
    "scope": ("拟合耗时不是整次运行耗时；系统内存是时间点快照，不是进程峰值。"
              "资源数字仅描述各自运行，不用于跨主机性能比较，也不能推断 GPU 使用。",
              "Fit time is not whole-run time; system memory is a point-in-time snapshot, not a process peak. "
              "Resource figures describe only their own runs: they do not compare hosts or imply GPU use."),
}


def require(condition):
    if not condition:
        raise ValueError("Invalid report evidence")


def integer(value, minimum=0):
    return type(value) is int and minimum <= value <= 2**63 - 1


def number(value, minimum=0):
    return type(value) in (int, float) and math.isfinite(value) and value >= minimum


def unique_object(pairs):
    result = {}
    for key, value in pairs:
        require(key not in result)
        result[key] = value
    return result


def invalid_constant(_):
    raise ValueError("Non-finite JSON number")


def read_object(path):
    with path.open("rb") as source:
        payload = source.read(MAX_JSON_BYTES + 1)
    require(len(payload) <= MAX_JSON_BYTES)
    data = json.loads(payload.decode("utf-8"), object_pairs_hook=unique_object,
                      parse_constant=invalid_constant)
    require(type(data) is dict)
    return data


def checked_candidate(data):
    require(integer(data["seed"]) and integer(data["test_episodes"], 1))
    for method in ("mlp", "motion_table"):
        scores = data[METRIC][method]
        require(all(number(scores[str(horizon)]) for horizon in HORIZONS))
    training = data.get("training")
    if training is not None:
        require(type(training) is dict)
        for key in ("iterations", "max_iter", "axis_samples", "fit_seconds"):
            value = training.get(key)
            checker = number if key == "fit_seconds" else integer
            require(value is None or checker(value))
    return data


def checked_regression(data, candidate):
    require(type(data["schema_version"]) is int and data["schema_version"] == 1)
    status = data["status"]
    rows = data["horizons"]
    require(type(rows) is list)
    if status == "invalid":
        require(not rows)
        return data
    require(status in ("passed", "regressed") and data["metric"] == METRIC + ".mlp")
    for field in ("seed", "test_episodes"):
        require(integer(data[field]) and data[field] == candidate[field])
    limit = data["limit_relative_increase"]
    require(number(limit) and math.isfinite(limit * 100) and len(rows) == len(HORIZONS))
    seen = set()
    for row in rows:
        horizon = row["horizon"]
        require(type(horizon) is int and horizon in HORIZONS and horizon not in seen)
        seen.add(horizon)
        candidate_value = row["candidate_mean_error"]
        require(number(candidate_value) and number(row["baseline_mean_error"]))
        require(candidate_value == candidate[METRIC]["mlp"][str(horizon)])
        change = row["relative_change"]
        require(change is None or (number(change, -1) and math.isfinite(change * 100)))
        require(type(row["passed"]) is bool)
    require((status == "passed") == all(row["passed"] for row in rows))
    return data


def checked_resource(data, phase):
    require(type(data["schema_version"]) is int and data["schema_version"] == 1)
    require(data["phase"] == phase and integer(data["exit_code"]))
    require(data["process_usage_source"] in (None, "wait4"))
    for key in MEASUREMENTS:
        value = data[key]
        checker = integer if key == "peak_rss_bytes" else number
        require(value is None or checker(value))
        if key != "wall_seconds" and data["process_usage_source"] is None:
            require(value is None)
    system = data["system_memory"]
    require(system["source"] in (None, "linux_proc_meminfo"))
    for when in ("before", "after"):
        for key in SYSTEM_MEMORY:
            value = system[when][key]
            require(value is None or (system["source"] is not None and integer(value)))
    require(data["gpu"]["status"] == "not_measured" and data["gpu"]["peak_memory_bytes"] is None)
    return data


INPUT_ERRORS = (OSError, ValueError, KeyError, TypeError, OverflowError, RecursionError)


def optional(path, check, *args):
    if path is None:
        return "omitted", None
    try:
        return None, check(read_object(path), *args)
    except INPUT_ERRORS:
        return "invalid", None


def decimal(value, places=4, signed=False):
    # Keep a measured nonzero from displaying as a zero after rounding.
    if value != 0 and (abs(value) < 10**-places or abs(value) >= 10**8):
        return format(value, "+.4g" if signed else ".4g")
    return format(float(value) if value != 0 else 0.0, f"{'+' if signed else ''}.{places}f")


def render(candidate, regression, measurements, language):
    def label(key):
        return LABELS[key][language]

    def display(value, places=None):
        if value is None:
            return label("unmeasured")
        return str(value) if places is None else decimal(value, places)

    lines = [f"# {label('title')}", "", f"## {label('training')}", ""]
    for key in ("seed", "test_episodes", "iterations", "max_iter", "axis_samples", "fit_seconds"):
        value = candidate[key] if key in ("seed", "test_episodes") else (
            candidate.get("training") or {}).get(key)
        lines.append(f"- {label(key)}: {display(value, 2 if key == 'fit_seconds' else None)}")

    lines.extend(["", f"## {label('evaluation')}", "",
                  f"| {label('step')} | MLP | {label('motion')} |", "| ---: | ---: | ---: |"])
    for horizon in HORIZONS:
        scores = candidate[METRIC]
        mlp, table = (decimal(scores[method][str(horizon)]) for method in ("mlp", "motion_table"))
        lines.append(f"| {horizon} | {mlp} | {table} |")

    lines.extend(["", f"## {label('regression')}", ""])
    issue, check = regression
    lines.append(f"**{label(issue if issue else check['status'])}**")
    if check and check["status"] != "invalid":
        limit = decimal(check["limit_relative_increase"] * 100, 2)
        lines.extend([f"{label('limit')}: {limit}%", "",
                      f"| {label('step')} | {label('baseline')} | {label('candidate')} | "
                      f"{label('change')} | {label('verdict')} |",
                      "| ---: | ---: | ---: | ---: | --- |"])
        for row in sorted(check["horizons"], key=lambda item: item["horizon"]):
            baseline = decimal(row["baseline_mean_error"])
            current = decimal(row["candidate_mean_error"])
            change = row["relative_change"]
            difference = (label("undefined") if change is None
                          else f"{decimal(change * 100, 2, signed=True)}%")
            verdict = label("passed" if row["passed"] else "regressed")
            lines.append(f"| {row['horizon']} | {baseline} | {current} | {difference} | {verdict} |")

    lines.extend(["", f"## {label('resources')}", "",
                  f"| {label('measure')} | {label('train')} | {label('reload')} |",
                  "| --- | --- | --- |"])
    keys = ("exit_code", *MEASUREMENTS, *(
        f"{when}_{key}" for key in SYSTEM_MEMORY for when in ("before", "after")), "gpu")
    for key in keys:
        cells = []
        for phase in ("train", "reload"):
            issue, receipt = measurements[phase]
            if issue:
                cell = label(issue)
            elif key == "gpu":
                cell = label("unmeasured")
            elif key.startswith(("before_", "after_")):
                when, metric = key.split("_", 1)
                cell = display(receipt["system_memory"][when][metric])
            else:
                cell = display(receipt[key], 2 if key.endswith("_seconds") else None)
            cells.append(cell)
        lines.append(f"| {label(key)} | {' | '.join(cells)} |")
    lines.extend(["", label("scope"), ""])
    return "\n".join(lines)


def write_report(path, content):
    # Replace only the requested output entry; never follow an output-file symlink.
    pending = None
    try:
        with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as stream:
            pending = Path(stream.name)
            stream.write(content.encode("utf-8"))
        pending.replace(path)
    finally:
        if pending is not None:
            pending.unlink(missing_ok=True)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--candidate", type=Path, required=True, help="candidate metrics.json")
    parser.add_argument("--regression", type=Path, help="optional regression JSON")
    parser.add_argument("--train", type=Path, help="optional training resource JSON")
    parser.add_argument("--reload", type=Path, help="optional reload evaluation resource JSON")
    parser.add_argument("--output", type=Path, required=True, help="directory for report.zh.md and report.en.md")
    args = parser.parse_args(argv)

    try:
        candidate = checked_candidate(read_object(args.candidate))
    except INPUT_ERRORS:
        print("Invalid or unreadable candidate metrics.", file=sys.stderr)
        return 2
    regression = optional(args.regression, checked_regression, candidate)
    resources = {phase: optional(getattr(args, phase), checked_resource, phase)
                 for phase in ("train", "reload")}
    try:
        options = (args.candidate, args.regression, args.train, args.reload)
        inputs = {path.resolve() for path in options if path is not None}
        documents = {args.output / f"report.{key}.md": render(candidate, regression, resources, index)
                     for index, key in enumerate(("zh", "en"))}
        require(not any(path.resolve() in inputs for path in documents))
        args.output.mkdir(parents=True, exist_ok=True)
        for path, content in documents.items():
            write_report(path, content)
    except (OSError, RuntimeError, ValueError):
        print("Cannot write training reports to the requested output directory.", file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    sys.exit(main())
