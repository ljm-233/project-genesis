# SPDX-FileCopyrightText: 2026 ljm-233
# SPDX-License-Identifier: AGPL-3.0-only
"""Typed grayscale observations for the bounded, finite-radius SI world."""

from dataclasses import asdict, dataclass
from fractions import Fraction
from hashlib import sha256
from math import floor

if __package__:
    from .exact_zero_g import State, advance
else:
    from exact_zero_g import State, advance


@dataclass(frozen=True, slots=True)
class FrameProtocol:
    protocol_id: str
    shape: tuple[int, int]
    encoding: str
    box_width: int
    box_height: int
    disk_radius: int
    unit: str
    origin: str
    axes: str
    pixel_mapping: str


PHYSICAL_FRAME_V1 = FrameProtocol(
    "genesis-si-disk-gray8-v1", (64, 64), "raw-gray8-row-major",
    64, 64, 1, "m", "lower-left-wall-corner", "x-right-y-up",
    "x=column+0.5;y=63.5-row",
)
# Explicit diagnostic descriptor, not an implicit conversion contract.
LEGACY_GRID_FRAME_V1 = FrameProtocol(
    "genesis-legacy-grid-gray8-v1", (64, 64), "raw-gray8-row-major",
    64, 64, 2, "grid-index", "upper-left-grid-index", "x-right-y-down",
    "x=column;y=row",
)


@dataclass(frozen=True, slots=True)
class FramedRaster:
    pixels: bytes
    protocol: FrameProtocol


def require_physical_frame(frame: FramedRaster) -> bytes:
    """Accept only the typed SI contract; never infer calibration from bytes."""
    if type(frame) is not FramedRaster or frame.protocol is not PHYSICAL_FRAME_V1:
        raise ValueError("expected a framed observation with the SI disk protocol")
    if type(frame.pixels) is not bytes or len(frame.pixels) != 64 * 64:
        raise ValueError("expected exactly 4096 immutable gray8 bytes")
    return frame.pixels


def make_declaration(frame: FramedRaster) -> dict:
    """Build a JSON sidecar bound to one specific raw raster."""
    data = require_physical_frame(frame)
    protocol = asdict(frame.protocol)
    protocol["shape"] = list(protocol["shape"])
    return {"frame_protocol": protocol, "raster_sha256": sha256(data).hexdigest()}


def _same_json(left, right):
    if type(left) is not type(right):
        return False
    if type(left) is dict:
        return left.keys() == right.keys() and all(_same_json(left[k], right[k]) for k in left)
    if type(left) is list:
        return len(left) == len(right) and all(_same_json(x, y) for x, y in zip(left, right, strict=True))
    return left == right


def read_declared_physical_frame(data: bytes, declaration: dict) -> FramedRaster:
    """Check complete metadata and byte digest, not just a caller-chosen ID.

    Metadata describes a trusted producer's calibration; it is not a proof
    that a malicious producer labelled its source correctly.
    """
    frame = FramedRaster(data, PHYSICAL_FRAME_V1)
    if not _same_json(declaration, make_declaration(frame)):
        raise ValueError("frame declaration does not match SI calibration and raster SHA-256")
    return frame


def _exact_coordinate(value) -> Fraction:
    if type(value) not in (int, Fraction):
        raise ValueError("disk center must use int or exact Fraction")
    return Fraction(value)


def render_exact_frame(x: int | Fraction, y: int | Fraction) -> FramedRaster:
    """Render a fully visible 1 m disk at an exact SI position.

    Pixel coverage is approximated with a fixed 4×4 subpixel grid, while
    the geometry predicate is evaluated with exact rational arithmetic.
    """
    x, y = map(_exact_coordinate, (x, y))
    if not (1 <= x <= 63 and 1 <= y <= 63):
        raise ValueError("disk center outside [1,63] metres")
    raster = bytearray(64 * 64)
    # Test at most three columns and rows around the centre; local
    # subpixel comparisons avoid ad hoc axis flips for image rows.
    xbin, ybin = floor(x), floor(y)
    for cell_y in range(max(0, ybin - 1), min(63, ybin + 1) + 1):
        for col in range(max(0, xbin - 1), min(63, xbin + 1) + 1):
            xs = tuple((Fraction(col) + Fraction(off, 8) - x) ** 2 for off in (1, 3, 5, 7))
            ys = tuple((Fraction(cell_y) + Fraction(off, 8) - y) ** 2 for off in (1, 3, 5, 7))
            inside = sum(dx + dy <= 1 for dx in xs for dy in ys)
            raster[(63 - cell_y) * 64 + col] = (255 * inside + 8) // 16
    return FramedRaster(bytes(raster), PHYSICAL_FRAME_V1)


def exact_visual_frames(initial: State, durations: tuple[int | Fraction, ...]) -> tuple[FramedRaster, ...]:
    """Render bounded zero-g start/step-end frames; expose no states or impacts.

    This is an explicit optional adapter, not a replacement for the legacy
    visual origin, synthetic datasets, or the shared visual trainer.
    """
    if type(initial) is not State or type(durations) is not tuple or not 1 <= len(durations) <= 32:
        raise ValueError("provide an exact State and a sequence of 1–32 explicit durations")
    if any(type(dt) not in (int, Fraction) or not 0 < dt <= 1 for dt in durations):
        raise ValueError("durations must be exact with 0 < dt <= 1 seconds")
    state = initial
    raw = [render_exact_frame(state.x, state.y)]
    for dt in durations:
        state = advance(state, dt).state
        raw.append(render_exact_frame(state.x, state.y))
    return tuple(raw)
