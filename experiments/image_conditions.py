"""Rule-only single-frame ball inference with explicit public conditions."""
import argparse
from decimal import Decimal, InvalidOperation
import json
from math import isfinite
from pathlib import Path

FRAME_BYTES = 4096
_FIELDS = {"horizon_s", "initial_velocity_m_s", "gravity_m_s2", "applied_force_n",
           "friction_enabled"}


def _unique(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError(f"duplicate condition key: {key}")
        result[key] = value
    return result


def _no_constant(_):
    raise ValueError("non-finite JSON constants are not supported")


def _number(x):
    return (type(x) is int or (type(x) is float and isfinite(x))
            or (type(x) is Decimal and x.is_finite()))


def _zero2(x):
    return type(x) is list and len(x) == 2 and all(_number(v) and v == 0 for v in x)


def evaluate(frame: bytes, conditions: dict) -> dict:
    """Only the observation and declared public conditions are consumed.

    Coordinates use a centered pixel calibration: x=column+0.5, y=63.5-row
    metres. This narrow path assumes one isolated disk, fixed walls.
    """
    if type(frame) is not bytes or len(frame) != FRAME_BYTES:
        raise ValueError("expected exactly 4096 raw grayscale bytes")
    if type(conditions) is not dict or set(conditions) != _FIELDS:
        raise ValueError("conditions must contain exactly the documented public fields")
    horizon = conditions["horizon_s"]
    if not _number(horizon) or not 0 < horizon <= 1:
        raise ValueError("horizon_s must be positive and no greater than 1")
    horizon_num = horizon if type(horizon) is int else float(horizon)
    if not 0 < horizon_num <= 1:
        raise ValueError("horizon_s is not representable as a positive output number")
    if not _zero2(conditions["gravity_m_s2"]) or not _zero2(conditions["applied_force_n"]):
        raise ValueError("this rule entry requires zero gravity and zero applied force")
    if conditions["friction_enabled"] is not False:
        raise ValueError("this rule entry requires friction disabled")
    v = conditions["initial_velocity_m_s"]
    if v is not None and not _zero2(v):
        raise ValueError("initial_velocity_m_s must be null (unknown) or [0,0] (declared rest)")
    total = sum(frame)
    if not total:
        raise ValueError("no visible foreground to estimate a center")
    position = [sum((k % 64 + 0.5) * w for k, w in enumerate(frame)) / total,
                sum((63.5 - k // 64) * w for k, w in enumerate(frame)) / total]
    if v is None:
        velocity = {"status": "unknown", "value": None, "source": "not_provided"}
        future = {"status": "unknown", "value": None, "reason": "initial_velocity_not_provided"}
    else:
        velocity = {"status": "known", "value": [0, 0], "source": "declared_condition"}
        future = {"status": "derived", "value": position[:],
                  "source": "declared_rest_in_static_force_free_scene_and_estimated_center"}
    return {
        "protocol": "genesis-image-conditions-rule-v1",
        "method": "rule_only",
        "observation_t_s": 0,
        "future_t_s": horizon_num,
        "current": {
            "position_m": {"status": "estimated", "value": position, "source": "pixel_centroid"},
            "velocity_m_s": velocity,
        },
        "future": {"position_m": future},
    }


def main(argv=None) -> None:
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("--image", type=Path, required=True, help="raw 64x64 gray8 raster")
    parser.add_argument("--conditions", type=Path, required=True, help="public JSON conditions")
    args = parser.parse_args(argv)
    try:
        with args.image.open("rb") as source:
            frame = source.read(FRAME_BYTES + 1)
        with args.conditions.open("rb") as source:
            raw = source.read(4097)
        if len(raw) > 4096:
            raise ValueError("conditions file exceeds 4096 bytes")
        conditions = json.loads(raw.decode("utf-8"), object_pairs_hook=_unique,
                                parse_constant=_no_constant, parse_float=Decimal)
        result = evaluate(frame, conditions)
    except (OSError, ValueError, RecursionError, InvalidOperation) as exc:
        parser.error(str(exc))
    print(json.dumps(result, allow_nan=False, sort_keys=True))


if __name__ == "__main__":
    main()
