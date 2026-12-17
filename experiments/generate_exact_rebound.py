"""Emit an evaluator-only rebound trace using the exact bounded solver."""
import argparse
from fractions import Fraction
from hashlib import sha256
import json
from pathlib import Path
import re

from experiments import exact_zero_g

PROTOCOL = "genesis-exact-zero-g-rebound-truth-v1"
MAX_STEPS = 32
_NUMBER = re.compile(r"[+-]?(?:[0-9]+(?:\.[0-9]+)?|[0-9]+/[0-9]+)", re.ASCII)


def _parse(raw: str) -> Fraction:
    if len(raw) > 48 or not _NUMBER.fullmatch(raw):
        raise ValueError("give a short exact integer, decimal, or fraction")
    try:
        return Fraction(raw)
    except ZeroDivisionError as exc:
        raise ValueError("zero denominator") from exc


def _state(state: exact_zero_g.State) -> dict:
    return {"position_m": list(map(str, (state.x, state.y))),
            "velocity_m_s": list(map(str, (state.vx, state.vy)))}


def build_trace(initial: exact_zero_g.State, durations: tuple) -> dict:
    """Generate truth only; no renderer, model inputs, or fallback solver."""
    if type(durations) is not tuple or not 1 <= len(durations) <= MAX_STEPS:
        raise ValueError("duration tuple must contain 1-32 explicit steps")
    if any(type(dt) not in (int, Fraction) or not 0 < dt <= 1 for dt in durations):
        raise ValueError("each duration must be exact with 0 < dt <= 1 s")
    steps = []
    state, now = initial, Fraction(0)
    for dt in durations:
        result = exact_zero_g.advance(state, dt)
        end = now + dt
        steps.append({
            "start_s": str(now), "end_s": str(end), "state": _state(result.state),
            "impacts": [
                {"time_s": str(now + event.t), "walls": list(event.walls),
                 "incoming_velocity_m_s": list(map(str, event.before)),
                 "outgoing_velocity_m_s": list(map(str, event.after))}
                for event in result.events
            ],
        })
        state, now = result.state, end
    return {
        "protocol": PROTOCOL, "role": "simulator_truth",
        "solver": "experiments.exact_zero_g",
        "solver_sha256": sha256(Path(exact_zero_g.__file__).read_bytes()).hexdigest(),
        "world": {"width_m": 64, "height_m": 64, "radius_m": 1,
                  "gravity_m_s2": [0, 0], "contact": "elastic", "actions": "none",
                  "axes": "x_right_y_up"},
        "initial": _state(initial), "steps": steps,
    }


def main(argv=None) -> None:
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("--state", nargs=4, required=True, metavar=("X", "Y", "VX", "VY"))
    parser.add_argument("--durations", nargs="+", required=True, metavar="SECONDS")
    args = parser.parse_args(argv)
    try:
        trace = build_trace(exact_zero_g.State(*map(_parse, args.state)),
                            tuple(map(_parse, args.durations)))
    except (TypeError, ValueError) as exc:
        parser.error(str(exc))
    print(json.dumps(trace, ensure_ascii=False, allow_nan=False, sort_keys=True))


if __name__ == "__main__":
    main()
