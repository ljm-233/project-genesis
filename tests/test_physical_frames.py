# SPDX-FileCopyrightText: 2026 ljm-233
# SPDX-License-Identifier: AGPL-3.0-only
import copy
import json
import subprocess
import sys
import tempfile
import unittest
from fractions import Fraction
from pathlib import Path

from experiments.ball_frames import render_frame as render_legacy
from experiments.exact_zero_g import State
from experiments.image_conditions import evaluate, evaluate_physical
from experiments.physical_frames import (
    FramedRaster, LEGACY_GRID_FRAME_V1, PHYSICAL_FRAME_V1, exact_visual_frames,
    make_declaration, read_declared_physical_frame, render_exact_frame,
)

KNOWN_REST = {"horizon_s": 1, "initial_velocity_m_s": [0, 0],
              "gravity_m_s2": [0, 0], "applied_force_n": [0, 0], "friction_enabled": False}


class PhysicalFrames(unittest.TestCase):
    def test_cross_pipeline_calibration_rejects_legacy_and_bare_bytes(self):
        legacy = render_legacy((20, 40))
        self.assertEqual(evaluate(legacy, KNOWN_REST)["current"]["position_m"]["value"], [20.5, 23.5])
        for unsafe in (legacy, FramedRaster(legacy, LEGACY_GRID_FRAME_V1)):
            with self.assertRaisesRegex(ValueError, "SI disk protocol"):
                evaluate_physical(unsafe, KNOWN_REST)
        si = render_exact_frame(20, 40)
        self.assertEqual(evaluate_physical(si, KNOWN_REST)["current"]["position_m"]["value"], [20, 40])

    def test_calibration_declaration_binds_frame_and_every_geometry_field(self):
        si = render_exact_frame(20, 40)
        card = json.loads(json.dumps(make_declaration(si)))
        self.assertEqual(read_declared_physical_frame(si.pixels, card), si)
        edits = {"protocol_id": "genesis-legacy-grid-gray8-v1", "axes": "x-right-y-down",
                 "origin": "upper-left-grid-index", "disk_radius": True, "unit": "grid-index",
                 "pixel_mapping": "x=column;y=row", "shape": [64, 63]}
        for key, value in edits.items():
            altered = copy.deepcopy(card)
            altered["frame_protocol"][key] = value
            with self.subTest(field=key), self.assertRaisesRegex(ValueError, "SI calibration"):
                read_declared_physical_frame(si.pixels, altered)
        with self.assertRaisesRegex(ValueError, "SHA-256"):
            read_declared_physical_frame(render_exact_frame(21, 40).pixels, card)

    def test_exact_adapter_uses_wall_event_endpoint_without_legacy_delay(self):
        start = State(2, 60, -2, 2)
        d = (Fraction(1, 2), Fraction(1, 2))
        frames = exact_visual_frames(start, d)
        # Manual oracle: t=0.5 touches the left wall at (1,61).
        # An elastic rebound reverses x velocity immediately, so t=1 -> (2,62).
        self.assertEqual(frames, tuple(render_exact_frame(x, y) for x, y in ((2,60),(1,61),(2,62))))
        self.assertTrue(all(f.protocol is PHYSICAL_FRAME_V1 for f in frames))
        self.assertEqual(evaluate_physical(frames[-1], KNOWN_REST)["current"]["position_m"]["value"], [2, 62])
        self.assertFalse(hasattr(frames[1], "velocity"))
        with self.assertRaises(ValueError):
            exact_visual_frames(State(2, 60, -7, 2), d)

    def test_fractional_raster_and_radius_guard(self):
        center = (Fraction(15, 2), Fraction(79, 2))
        frame = render_exact_frame(*center)
        self.assertEqual(evaluate_physical(frame, KNOWN_REST)["current"]["position_m"]["value"], [7.5, 39.5])
        for x in (0, 64, 7.5, True):
            with self.subTest(x=x), self.assertRaises(ValueError):
                render_exact_frame(x, 32)

    def test_cli_sidecar_rejects_swapped_frame_without_partial_output(self):
        with tempfile.TemporaryDirectory() as work:
            image, cond, meta = (Path(work) / name for name in ("frame.raw", "config.json", "protocol.json"))
            frame = render_exact_frame(20, 40)
            image.write_bytes(frame.pixels)
            cond.write_text(json.dumps(KNOWN_REST))
            meta.write_text(json.dumps(make_declaration(frame)))
            cmd = [sys.executable, "-B", "-m", "experiments.image_conditions", "--image", str(image),
                   "--conditions", str(cond), "--frame-declaration", str(meta)]
            result = subprocess.run(cmd, capture_output=True, text=True, check=True)
            self.assertEqual(json.loads(result.stdout)["current"]["position_m"]["value"], [20, 40])
            image.write_bytes(render_legacy((20, 40)))
            result = subprocess.run(cmd, capture_output=True, text=True)
            self.assertEqual(result.returncode, 2)
            self.assertEqual(result.stdout, "")
