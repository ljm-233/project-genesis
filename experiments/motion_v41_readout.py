# SPDX-FileCopyrightText: 2026 ljm-233
# SPDX-License-Identifier: AGPL-3.0-only
"""Model-specific public calibration on the 12 learned channels. No history or velocity."""
from fractions import Fraction
from itertools import product

import torch
from torch.nn import functional as F

from experiments import motion_v2_data as base
from experiments import motion_v4_data as geometry
from experiments import two_frame_motion as v1
from experiments.motion_v2_data import require
from experiments.physical_frames import render_exact_frame

# Independent positions at least 2 m away from the original candidate domain.
# One complete orbit of phases in a 2 m feature cell, on a 0.25 m grid.
CALIBRATION = (10, 48)
CONTROL = (10, 18)
MAX_CONTROL_ERROR_M = .125


def phase_set(anchor):
    x, y = anchor
    return [(4*x+i, 4*y-j) for j, i in product(range(8), repeat=2)]


def controls():
    # Shift by 1/8 metre on both axes so no phase occurs in the calibration bank.
    return [(Fraction(2*x+1, 2), Fraction(2*y-1, 2)) for x, y in phase_set(CONTROL)]


def raster(point):
    return render_exact_frame(*(Fraction(x, 4) for x in point)).pixels


def pictures(quarter_points):
    pixels = bytearray().join(map(raster, quarter_points))
    return torch.frombuffer(pixels, dtype=torch.uint8).view(-1, 1, 64, 64).float()/255


def public_set():
    # Only enumerate geometry for the eight public anchor boxes. Never materialize their images.
    paths = list(base.family(*geometry.FIXTURE))
    points = {p for path in paths for p in path}
    require(len(paths) == 200 and len(points) == 225 and
            len({tuple(map(base.frame_hash, p[:2])) for p in paths}) == 200, "fixture changed")
    require(all(max(abs(u/2-x), abs(v/2-y)) > 6 for u, v in points
                for x, y in geometry.ANCHORS), "fixture near V4 candidate")
    # The full V4 support starts at x=14 m. Both additional sets end below x=12 m.
    seen = {v1.data.frame(p) for p in points}
    require(len(seen) == len(points), "fixture alias")
    for q in (phase_set(CALIBRATION), controls()):
        images = set(map(raster, q))
        require(max(x/4 for x, y in q) < min(a[0]-6 for a in geometry.ANCHORS) and
                len(images) == 64 and seen.isdisjoint(images), "overlap or phase alias")
        seen.update(images)
    return paths


def norm(x):
    return torch.linalg.vector_norm(x.flatten(1), dim=1)


@torch.inference_mode()
def calibrate(model):
    """A unit-norm local template for each of 8x8 phases. Fits only real public frames."""
    q = phase_set(CALIBRATION)
    bg = model.encode_frame(torch.zeros(1, 1, 64, 64))[:, 4:]
    maps = model.encode_frame(pictures(q))[:, 4:]-bg
    col, row = CALIBRATION[0]//2, (64-CALIBRATION[1])//2
    bank = maps[:, :, row-2:row+3, col-2:col+3].contiguous()
    energy = norm(bank)
    require(energy.isfinite().all() and (energy > 0).all(), "empty calibration feature")
    torch.testing.assert_close(energy, norm(maps))
    return bg, bank/energy[:, None, None, None]


def refine(left, peak, right):
    """Offset from the unique maximum, in quarter-grid bins."""
    curvature = 2*peak-left-right
    return (.5*(right-left)/curvature.clamp_min(1e-12)).clamp(-.5, .5)


def continuous(z, calibration):
    """Cosine matching and local quadratic interpolation. Truth never enters the search."""
    bg, bank = calibration
    p = z[:, 4:]-bg
    size = norm(p)
    dots = F.conv2d(p, bank, padding=2)
    surface = F.pixel_shuffle(dots, 8).flatten(1)/size.clamp_min(1e-12)[:, None]
    peak, flat = surface.max(1)
    iy, ix = flat//256, flat % 256
    batch = torch.arange(len(z))

    def offset(stride):
        return refine(surface[batch, (flat-stride).clamp_min(0)], peak,
                      surface[batch, (flat+stride).clamp_max(65535)])

    xy = torch.stack(((ix+offset(1))/4, 64-(iy+offset(256))/4), 1).double()
    valid = (surface.isfinite().all(1) & size.isfinite() & (size > 1e-12) & (peak > 0)
             & ((surface == peak[:, None]).sum(1) == 1)
             & ((xy >= 1) & (xy <= 63)).all(1))
    return xy.masked_fill(~valid[:, None], float("nan")), peak


def half_grid(xy):
    """Quantize ONLY the auxiliary readout; ties go to even half-metre indices."""
    return (xy*2).round()/2


def original(z, probe):
    """V4 decoder is authoritative. Verify diagnostic rejection accounting against it."""
    xy = v1.decode(z, probe)
    bg, bank = probe
    scores = (2*F.conv2d(z[:, 4:]-bg, bank, padding=2)
              - bank.square().sum((1, 2, 3))[None, :, None, None]).flatten(1)
    top = scores.topk(2, dim=1).values
    peak, runner = top.unbind(1)
    finite = scores.isfinite().all(1)
    positive = finite & (peak > 0)
    tied = positive & (peak == runner)
    valid = xy.isfinite().all(1)
    require((~valid | (positive & ~tied)).all(), "decoder score mismatch")
    return xy.double(), dict(peak=peak, runner=runner, margin=peak-runner,
                             nonfinite=~finite, nonpositive=finite & (peak <= 0),
                             tie=tied, outside=positive & ~tied & ~valid)


def doubled(z, probe):
    """A fixed gain intervention only on the decoder input, never on the rollout."""
    bg, _ = probe
    scaled = z.clone()
    scaled[:, 4:] = bg+2*(z[:, 4:]-bg)
    return v1.decode(scaled, probe).double()


def feature_stats(z, real, bg):
    """Compare background-subtracted learned maps at identical spatial locations."""
    p, t = (x[:, 4:].double()-bg.double() for x in (z, real))
    pn, tn = norm(p), norm(t)
    require(tn.isfinite().all() and (tn > 0).all(), "degenerate reference")
    dot = (p*t).flatten(1).sum(1)
    return dict(pred_norm=pn, real_norm=tn, norm_ratio=pn/tn,
                relative_l2=norm(p-t)/tn, feature_rmse=(p-t).square().flatten(1).mean(1).sqrt(),
                cosine_to_truth=dot/(pn*tn), gain_on_truth=dot/tn.square(),
                latent_nonfinite=~z.isfinite().flatten(1).all(1))
