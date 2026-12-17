"""Interface regressions on the already approved A/B condition pair."""
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

from experiments.image_conditions import evaluate


def same_frame():
    # Symmetric raster centered at the approved A/B coordinate; raw gray8.
    image = bytearray(4096)
    for row in (23, 24):
        for col in (19, 20):
            image[row * 64 + col] = 207
    return bytes(image)


def card(v):
    return {"horizon_s": 1, "initial_velocity_m_s": v,
            "gravity_m_s2": [0, 0], "applied_force_n": [0, 0],
            "friction_enabled": False}


class ImageConditionTest(unittest.TestCase):
    def test_A_and_B_share_visual_estimate_but_differ_in_motion_knowledge(self):
        frame = same_frame()
        a = evaluate(frame, card(None))
        b = evaluate(frame, card([0, 0]))
        self.assertEqual(a["current"]["position_m"], b["current"]["position_m"])
        self.assertEqual(a["current"]["position_m"]["source"], "pixel_centroid")
        self.assertEqual(a["current"]["velocity_m_s"]["status"], "unknown")
        self.assertIsNone(a["future"]["position_m"]["value"])
        self.assertEqual(b["current"]["velocity_m_s"]["source"], "declared_condition")
        self.assertEqual(b["current"]["velocity_m_s"]["value"], [0, 0])
        self.assertEqual(b["future"]["position_m"]["status"], "derived")
        self.assertEqual(b["future"]["position_m"]["value"], [20, 40])
        self.assertEqual(a["method"], b["method"])
        self.assertEqual(a["method"], "rule_only")
        self.assertEqual(b["protocol"], "genesis-image-conditions-rule-v2")

    def test_public_conditions_are_required_and_truth_is_rejected(self):
        bad = card(None)
        del bad["initial_velocity_m_s"]
        variants = (bad, card(None) | {"future_position_m": [20, 40]},
                    card(None) | {"hidden_velocity_m_s": [0, 0]},
                    card(None) | {"gravity_m_s2": [0, -9.81]},
                    card(None) | {"horizon_s": True}, card([False, 0]), card([7, 0]))
        for conditions in variants:
            with self.subTest(conditions=conditions), self.assertRaises(ValueError):
                evaluate(same_frame(), conditions)

    def test_approved_q2_positions_and_velocity(self):
        # Q2 uses the same center raster for all four conditions.
        image = bytearray(4096)
        for row in (31, 32):
            for col in (31, 32):
                image[row * 64 + col] = 207
        for v, anchor in (([-3, 0], [29, 32]), ([3, 0], [35, 32]),
                          ([0, 3], [32, 35]), ([0, -3], [32, 29])):
            with self.subTest(v=v):
                result = evaluate(bytes(image), card(v))
                self.assertEqual(result["current"]["position_m"]["value"], [32, 32])
                self.assertEqual(result["current"]["velocity_m_s"]["source"], "declared_condition")
                self.assertEqual(result["future"]["position_m"]["value"], anchor)
                self.assertEqual(result["future"]["velocity_m_s"]["value"], v)

    def test_guard_rejects_risky_or_exact_clearance_boundary(self):
        # Engineering guard check, not a physics benchmark item.
        image = bytearray(4096)
        image[32*64 + 4] = 207
        for velocity in ([-4, 0], [-3, 0]):
            with self.subTest(velocity=velocity), self.assertRaisesRegex(ValueError, "clearance"):
                evaluate(bytes(image), card(velocity))

    def test_no_implicit_frame_conversion_or_empty_observation(self):
        for frame in (b"", bytes(4096), bytes(4097), bytearray(same_frame())):
            with self.subTest(length=len(frame)), self.assertRaises(ValueError):
                evaluate(frame, card(None))

    def test_cli_stdout_and_fail_closed(self):
        with tempfile.TemporaryDirectory() as path:
            image, condition = Path(path) / "frame.raw", Path(path) / "condition.json"
            image.write_bytes(same_frame())
            command = [sys.executable, "-B", "-m", "experiments.image_conditions",
                       "--image", str(image), "--conditions", str(condition)]
            for value, expected in ((None, None), ([0, 0], [20, 40])):
                condition.write_text(json.dumps(card(value)))
                result = subprocess.run(command, text=True, capture_output=True, check=True)
                self.assertEqual(json.loads(result.stdout)["future"]["position_m"]["value"], expected)
            valid = json.dumps(card(None))
            for raw in (valid[:-1] + ', "initial_velocity_m_s":[0,0]}',
                        valid.replace('"horizon_s": 1', '"horizon_s": NaN'),
                        valid.replace('"horizon_s": 1', '"horizon_s": 1.00000000000000001'),
                        valid.replace('"horizon_s": 1', '"horizon_s": 1e-400'),
                        valid.replace('"initial_velocity_m_s": null',
                                      '"initial_velocity_m_s": [1e-400,0]'),
                        valid.replace('"initial_velocity_m_s": null',
                                      '"initial_velocity_m_s": [6.000000000000000000000000000001,0]'),
                        valid.replace('"applied_force_n": [0, 0]',
                                      '"applied_force_n": [1e-400,0]')):
                condition.write_text(raw)
                rejected = subprocess.run(command, text=True, capture_output=True)
                self.assertEqual(rejected.returncode, 2)
                self.assertEqual(rejected.stdout, "")
