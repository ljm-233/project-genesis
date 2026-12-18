"""Rule-only single-frame ball inference with explicit public conditions."""
import argparse
from decimal import Decimal, InvalidOperation
from fractions import Fraction
import json
from math import isfinite
from pathlib import Path

if __package__:
    from .physical_frames import FramedRaster, read_declared_physical_frame, require_physical_frame
else:
    from physical_frames import FramedRaster, read_declared_physical_frame, require_physical_frame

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


def _visible_velocity(v):
    if type(v) is not list or len(v) != 2 or not all(_number(x) and -6 <= x <= 6 for x in v):
        raise ValueError("give null or two finite velocity components within ±6 m/s")
    if any(x != 0 and float(x) == 0 for x in v):
        raise ValueError("velocity is too small for numeric output")
    return [x if type(x) is int else float(x) for x in v]


def _check_clearance(foreground, displacement):
    # Orthographic box: a translating bounding box needs clearance only at
    # the two endpoints; every intermediate translation is their interpolation.
    x = [k % 64 for k in foreground]
    y = [63 - k // 64 for k in foreground]
    for cells, delta in zip((x, y), displacement, strict=True):
        low, high = min(cells) - 1, max(cells) + 2  # pixel cells plus 1 px guard
        if min(low, low + delta) <= 0 or max(high, high + delta) >= 64:
            raise ValueError("cannot certify wall clearance from the guarded image footprint")


def evaluate(frame: bytes, conditions: dict) -> dict:
    """Only the observation and declared public conditions are consumed.

    Coordinates use a centered pixel calibration: x=column+0.5, y=63.5-row
    metres. This narrow path assumes one isolated disk, fixed walls.
    This compatibility entry point assumes trusted raw raster calibration;
    use evaluate_physical when crossing between frame-producing pipelines.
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
    v_out = None if v is None else _visible_velocity(v)
    foreground = [k for k, w in enumerate(frame) if w]
    total = sum(frame)
    if not total:
        raise ValueError("no visible foreground to estimate a center")
    center = [Fraction(sum((2 * (k % 64) + 1) * frame[k] for k in foreground), 2 * total),
              Fraction(sum((127 - 2 * (k // 64)) * frame[k] for k in foreground), 2 * total)]
    position = list(map(float, center))
    if v is None:
        velocity = {"status": "unknown", "value": None, "source": "not_provided"}
        future = {"status": "unknown", "value": None, "reason": "initial_velocity_not_provided"}
        future_velocity = velocity.copy()
    else:
        velocity = {"status": "known", "value": v_out, "source": "declared_condition"}
        displacement = [Fraction(x) * Fraction(horizon) for x in v]
        moving = any(displacement)
        if moving:
            _check_clearance(foreground, displacement)
        point = [float(p + d) for p, d in zip(center, displacement, strict=True)]
        if any(d and a == b for d, a, b in zip(displacement, point, position, strict=True)):
            raise ValueError("motion is too small to distinguish in numeric position output")
        future = {
            "status": "derived", "value": point,
            "source": ("declared_velocity_plus_force_free_rule_and_estimated_center" if moving
                       else "declared_rest_in_static_force_free_scene_and_estimated_center"),
        }
        future_velocity = {"status": "derived", "value": v_out,
                           "source": "declared_velocity_and_force_free_rule"}
    return {
        "protocol": "genesis-image-conditions-rule-v2",
        "method": "rule_only",
        "observation_t_s": 0,
        "future_t_s": horizon_num,
        "current": {
            "position_m": {"status": "estimated", "value": position, "source": "pixel_centroid"},
            "velocity_m_s": velocity,
        },
        "future": {"position_m": future, "velocity_m_s": future_velocity},
    }


def evaluate_physical(frame: FramedRaster, conditions: dict) -> dict:
    """Typed SI boundary: reject legacy or bare pixels without calibration."""
    return evaluate(require_physical_frame(frame), conditions)


def main(argv=None) -> None:
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("--image", type=Path, required=True, help="raw 64x64 gray8 raster")
    parser.add_argument("--frame-declaration", type=Path,
                        help="verify SI frame metadata and image SHA-256; omit only for trusted legacy-compatible input")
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
        if args.frame_declaration is None:
            result = evaluate(frame, conditions)
        else:
            with args.frame_declaration.open("rb") as source:
                frame_envelope = source.read(4097)
            if len(frame_envelope) > 4096:
                raise ValueError("frame declaration exceeds 4096 bytes")
            declared = json.loads(frame_envelope.decode("utf-8"), object_pairs_hook=_unique,
                                  parse_constant=_no_constant)
            result = evaluate_physical(read_declared_physical_frame(frame, declared), conditions)
    except (OSError, ValueError, RecursionError, InvalidOperation) as exc:
        parser.error(str(exc))
    print(json.dumps(result, allow_nan=False, sort_keys=True))


if __name__ == "__main__":
    main()
