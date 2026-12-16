# SPDX-FileCopyrightText: 2026 ljm-233
# SPDX-License-Identifier: AGPL-3.0-only
"""Write a privacy-minimal resource profile for a single training or reload run.

Wall time includes startup and waiting for the command. Where available,
wait4 provides CPU time and peak RSS for the child as accounted by the OS;
that can include descendants it waited for, not a concurrent process-tree RSS.
Linux system memory figures are /proc/meminfo snapshots, not the command's
allocation or container limits. Unsupported measurements are JSON null.
The command's standard streams pass through; they are not part of the profile.
"""

import argparse
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import time


MEMORY_FIELDS = {"MemAvailable:": "available_ram_bytes", "SwapFree:": "free_swap_bytes"}
RSS_BYTES_PER_UNIT = {"linux": 1024, "darwin": 1, "freebsd": 1024}


def _parse_meminfo(snapshot):
    result = dict.fromkeys(MEMORY_FIELDS.values())
    for line in snapshot.splitlines():
        fields = line.split()
        if len(fields) == 3 and fields[0] in MEMORY_FIELDS and fields[2] == "kB":
            if fields[1].isascii() and fields[1].isdecimal():
                result[MEMORY_FIELDS[fields[0]]] = int(fields[1]) * 1024
    return result


def _system_memory():
    if sys.platform == "linux":
        try:
            with open("/proc/meminfo", encoding="ascii") as source:
                return _parse_meminfo(source.read(16_384))
        except (OSError, ValueError):
            pass
    return _parse_meminfo("")


def _wait_for_child(child):
    wait4 = getattr(os, "wait4", None)
    if wait4 is not None:
        try:
            _, status, usage = wait4(child.pid, 0)
        except NotImplementedError:
            pass
        else:
            # wait4 has already reaped this exact PID; don't try to wait again.
            child.returncode = os.waitstatus_to_exitcode(status)
            return child.returncode, usage
    return child.wait(), None


def _usage_fields(usage, platform):
    scale = RSS_BYTES_PER_UNIT.get(platform)
    return {
        "process_usage_source": "wait4" if usage is not None else None,
        "cpu_user_seconds": usage.ru_utime if usage is not None else None,
        "cpu_system_seconds": usage.ru_stime if usage is not None else None,
        "peak_rss_bytes": usage.ru_maxrss * scale
        if usage is not None and usage.ru_maxrss > 0 and scale is not None
        else None,
    }


def _measure(command, phase):
    before = _system_memory()
    start = time.perf_counter()
    usage = None
    try:
        child = subprocess.Popen(command, shell=False)
    except FileNotFoundError:
        print("measure_training: command not found", file=sys.stderr)
        exit_code = 127
    except OSError:
        print("measure_training: could not start command", file=sys.stderr)
        exit_code = 126
    else:
        with child:
            try:
                exit_code, usage = _wait_for_child(child)
            except KeyboardInterrupt:
                child.kill()
                child.wait()
                exit_code = 130
        if exit_code < 0:  # POSIX signal termination; report the shell convention.
            exit_code = 128 - exit_code
    wall = time.perf_counter() - start
    after = _system_memory()
    measured_memory = any(value is not None for sample in (before, after)
                          for value in sample.values())
    return {
        "schema_version": 1,
        "phase": phase,
        "exit_code": exit_code,
        "wall_seconds": wall,
        **_usage_fields(usage, sys.platform),
        "system_memory": {
            "source": "linux_proc_meminfo" if measured_memory else None,
            "before": before,
            "after": after,
        },
        "gpu": {"status": "not_measured", "peak_memory_bytes": None},
    }


def main(argv=None):
    parser = argparse.ArgumentParser(usage="%(prog)s --output PROFILE.json "
                                     "--phase {train,reload} -- COMMAND [ARG ...]")
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--phase", required=True, choices=("train", "reload"))
    argv = list(sys.argv[1:] if argv is None else argv)
    if "--" not in argv:
        parser.parse_args(argv)  # Let --help remain usable without a command.
        parser.error("expected -- followed by the command")
    separator = argv.index("--")
    args = parser.parse_args(argv[:separator])
    command = argv[separator + 1:]
    if not command or not command[0]:
        parser.error("expected a command after --")

    # Check we can create a report file before starting; replace the final
    # destination only after closing a complete profile (also works on Windows).
    try:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        report = tempfile.NamedTemporaryFile(mode="w", encoding="utf-8", newline="\n",
                                             dir=args.output.parent, prefix=".training-profile-",
                                             suffix=".tmp", delete=False)
    except OSError:
        print("measure_training: cannot prepare profile output", file=sys.stderr)
        return 1
    temporary = Path(report.name)
    profile = None
    try:
        with report:
            profile = _measure(command, args.phase)
            json.dump(profile, report, indent=2, allow_nan=False)
            report.write("\n")
        temporary.replace(args.output)
    except OSError:
        print("measure_training: could not write resource profile", file=sys.stderr)
        return (profile and profile["exit_code"]) or 1
    finally:
        try:
            temporary.unlink(missing_ok=True)
        except OSError:
            pass
    return profile["exit_code"]


if __name__ == "__main__":
    sys.exit(main())
