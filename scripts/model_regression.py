# SPDX-FileCopyrightText: 2026 ljm-233
# SPDX-License-Identifier: AGPL-3.0-only
"""Check aggregate MLP position error on matching evaluation cohorts."""

import argparse
from decimal import Decimal, localcontext
import json
import math
import os
from pathlib import Path
import re
import stat
import sys
from tempfile import NamedTemporaryFile


METRIC_GROUP = "mean_position_error_grid_units"
METRIC = f"{METRIC_GROUP}.mlp"
LIMIT = Decimal("0.05")
MAX_BYTES = 1024 * 1024


def unique_fields(pairs):
    fields = {}
    for key, value in pairs:
        if key in fields:
            raise ValueError("duplicate JSON key")
        fields[key] = value
    return fields


def invalid_constant(_):
    raise ValueError("non-finite JSON constant")


def as_error(value):
    if type(value) not in (int, Decimal):
        raise ValueError("non-numeric mean error")
    number = Decimal(value)
    if not number.is_finite() or number < 0:
        raise ValueError("invalid mean error")
    # Keep the published JSON finite and prevent a nonzero score becoming zero.
    reported = float(number)
    if (not math.isfinite(reported) or (number != 0 and reported == 0)
            or len(number.as_tuple().digits) > 64):
        raise ValueError("mean error out of range")
    return number if number else Decimal(0)


def read_metrics(path):
    if not path.is_file():
        raise OSError("metrics input is not a regular file")
    with path.open("rb") as stream:
        raw = stream.read(MAX_BYTES + 1)
    if len(raw) > MAX_BYTES:
        raise ValueError("metrics input is too large")
    document = json.loads(raw.decode("utf-8"), parse_float=Decimal,
                          parse_constant=invalid_constant,
                          object_pairs_hook=unique_fields)
    seed, episodes = document["seed"], document["test_episodes"]
    if type(seed) is not int or type(episodes) is not int or episodes < 1:
        raise ValueError("invalid evaluation metadata")
    scores = document[METRIC_GROUP]["mlp"]
    if not isinstance(scores, dict) or not scores:
        raise ValueError("missing MLP horizons")
    horizons = {}
    for key, value in scores.items():
        if not re.fullmatch(r"[1-9][0-9]*", key):
            raise ValueError("invalid horizon")
        horizons[int(key)] = as_error(value)
    return seed, episodes, horizons


def compare(baseline, candidate):
    report = {
        "schema_version": 1,
        "metric": METRIC,
        "limit_relative_increase": float(LIMIT),
        "seed": None,
        "test_episodes": None,
        "status": "invalid",
        "error": None,
        "horizons": [],
    }
    inputs = []
    for role, path in (("baseline", baseline), ("candidate", candidate)):
        try:
            inputs.append(read_metrics(path))
        except OSError:
            report["error"] = f"{role}_unreadable"
            return report
        except (ArithmeticError, KeyError, TypeError, ValueError, RecursionError):
            report["error"] = f"{role}_invalid_metrics"
            return report

    (seed, count, reference), (other_seed, other_count, scores) = inputs
    if (seed, count) != (other_seed, other_count):
        report["error"] = "evaluation_mismatch"
        return report
    if reference.keys() != scores.keys():
        report["error"] = "horizons_mismatch"
        return report

    report["seed"] = seed
    report["test_episodes"] = count
    # Each score has at most 64 significant digits, making this multiplication exact.
    with localcontext() as context:
        context.prec = 80
        for horizon in sorted(reference):
            before, after = reference[horizon], scores[horizon]
            relative = float((after - before) / before) if before else None
            report["horizons"].append({
                "horizon": horizon,
                "baseline_mean_error": float(before),
                "candidate_mean_error": float(after),
                "relative_change": relative if relative is None or math.isfinite(relative) else None,
                "passed": after <= before * (1 + LIMIT),
            })
    report["status"] = "passed" if all(row["passed"] for row in report["horizons"]) else "regressed"
    return report


def write_report(output, report, inputs):
    # Do not overwrite a metric file through an alternate path, symlink or hard link.
    try:
        existing = output.lstat()
    except FileNotFoundError:
        existing = None
    if existing is not None and not stat.S_ISREG(existing.st_mode):
        raise ValueError("unsafe report destination")
    canonical = output.resolve()
    for path in inputs:
        if canonical == path.resolve():
            raise ValueError("report destination is a metrics input")
        if existing is not None:
            try:
                aliases_input = os.path.samestat(existing, path.stat())
            except FileNotFoundError:
                aliases_input = False
            if aliases_input:
                raise ValueError("report destination aliases a metrics input")

    pending = None
    try:
        with NamedTemporaryFile(mode="w", encoding="utf-8", newline="\n",
                                prefix=".regression-", suffix=".tmp",
                                dir=output.parent, delete=False) as stream:
            pending = Path(stream.name)
            json.dump(report, stream, indent=2, allow_nan=False)
            stream.write("\n")
        os.replace(pending, output)
        pending = None
    finally:
        if pending is not None:
            pending.unlink(missing_ok=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--baseline", required=True, type=Path)
    parser.add_argument("--candidate", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    report = compare(args.baseline, args.candidate)
    try:
        write_report(args.output, report, (args.baseline, args.candidate))
    except (OSError, RuntimeError, ValueError):
        print("Model regression: could not safely write report.", file=sys.stderr)
        return 2
    if report["error"] is not None:
        print(f"Model regression: invalid ({report['error']}).", file=sys.stderr)
        return 2
    print(f"Model regression: {report['status']} ({len(report['horizons'])} horizons).")
    return 0 if report["status"] == "passed" else 1


if __name__ == "__main__":
    sys.exit(main())
