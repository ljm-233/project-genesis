# SPDX-FileCopyrightText: 2026 ljm-233
# SPDX-License-Identifier: AGPL-3.0-only
import hashlib
import importlib.util
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

from experiments import train_ball_visual as trainer


def command(*args):
    return subprocess.run(
        [sys.executable, "-B", "-m", "experiments.train_ball_visual", *args],
        capture_output=True, text=True, timeout=90,
    )


class TrainerCLI(unittest.TestCase):
    def test_help_and_bound_validation_without_torch(self):
        result = command("--help")
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn("--output", result.stdout)
        with tempfile.TemporaryDirectory() as tmp:
            output = Path(tmp) / "invalid"
            result = command("--output", str(output), "--updates", "101")
            self.assertEqual(result.returncode, 2, result.stderr)
            self.assertFalse(output.exists())

    def test_existing_output_is_preserved(self):
        with tempfile.TemporaryDirectory() as tmp:
            sentinel = Path(tmp) / "keep"
            sentinel.write_text("unchanged", encoding="utf-8")
            result = command("--output", tmp)
            self.assertEqual(result.returncode, 2, result.stderr)
            self.assertIn("must be a new directory", result.stderr)
            self.assertEqual(sentinel.read_text(encoding="utf-8"), "unchanged")

    @unittest.skipUnless(importlib.util.find_spec("torch"), "optional PyTorch not installed")
    def test_cpu_end_to_end_and_same_seed(self):
        import torch

        torch.set_num_threads(1)
        torch.manual_seed(42)
        initial_encoder, initial_head = trainer.build_models(torch)
        with tempfile.TemporaryDirectory() as tmp:
            states, receipts = [], []
            for name in ("first", "second"):
                path = Path(tmp) / name
                result = command("--device", "cpu", "--updates", "2", "--batch-size", "2",
                                 "--output", str(path))
                self.assertEqual(result.returncode, 0, result.stderr)
                self.assertIn("Training complete:", result.stdout)
                receipt = json.loads((path / "receipt.json").read_text(encoding="utf-8"))
                self.assertEqual(receipt["role"], "train")
                self.assertEqual(receipt["architecture"], "legacy-standalone-spatial-8x8")
                self.assertEqual(receipt["physics_protocol"], "exp00-integer-grid-clipped-impulses")
                self.assertFalse(receipt["holdout_evaluated"])
                self.assertFalse(receipt["shared_spatial_world_model"])
                self.assertEqual(receipt["training_windows"], 768)
                self.assertEqual(receipt["updates_per_arm"], 2)
                self.assertEqual(receipt["device"], "cpu")
                checkpoint = path / "checkpoint.pt"
                self.assertEqual(receipt.pop("checkpoint_sha256"),
                                 hashlib.sha256(checkpoint.read_bytes()).hexdigest())
                receipts.append(receipt)
                states.append(torch.load(checkpoint, weights_only=True, map_location="cpu"))
                self.assertEqual(set(states[-1]), {
                    arm + suffix for arm in ("action", "zero_action")
                    for suffix in ("", "_encoder", "_target_encoder")
                })
                self.assertTrue(any(not torch.equal(value, states[-1]["action_target_encoder"][key])
                                    for key, value in states[-1]["action_encoder"].items()))
            self.assertEqual(receipts[0], receipts[1])
            predictions = {}
            for arm in ("action", "zero_action"):
                for suffix, initial in (("", initial_head), ("_encoder", initial_encoder),
                                        ("_target_encoder", initial_encoder)):
                    self.assertTrue(any(not torch.equal(value, initial.state_dict()[key])
                                        for key, value in states[0][arm + suffix].items()))
                for i, state in enumerate(states):
                    enc, head = trainer.build_models(torch, zero_action=(arm == "zero_action"))
                    enc.load_state_dict(state[arm + "_encoder"], strict=True)
                    head.load_state_dict(state[arm], strict=True)
                    with torch.no_grad():
                        frames = torch.zeros(2, 1, 64, 64)
                        frames[0, 0, 8, 9] = 1
                        frames[1, 0, 8, 10] = 1
                        obs = enc(frames).reshape(1, 2, 16, 8, 8)
                        actions = torch.ones(1, 5, 2)
                        predicted = head(obs, actions)
                        self.assertEqual(tuple(predicted.shape), (1, 5, 16, 8, 8))
                        self.assertTrue(predicted.isfinite().all())
                        if arm == "zero_action":
                            self.assertTrue(torch.equal(head(obs, -actions), predicted))
                        if i == 0:
                            predictions[arm] = predicted
                        else:
                            self.assertTrue(torch.equal(predictions[arm], predicted))
            for module in states[0]:
                for key, tensor in states[0][module].items():
                    self.assertTrue(tensor.isfinite().all())
                    self.assertTrue(torch.equal(tensor, states[1][module][key]))

    @unittest.skipUnless(importlib.util.find_spec("torch"), "optional PyTorch not installed")
    def test_cuda_unavailable_fails_before_writing(self):
        with tempfile.TemporaryDirectory() as tmp, patch("torch.cuda.is_available", return_value=False):
            output = Path(tmp) / "cuda"
            with self.assertRaises(SystemExit) as error:
                trainer.main(["--output", str(output), "--device", "cuda"])
            self.assertEqual(error.exception.code, 2)
            self.assertFalse(output.exists())


if __name__ == "__main__":
    unittest.main()
