# SPDX-FileCopyrightText: 2026 ljm-233
# SPDX-License-Identifier: AGPL-3.0-only
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

try:
    import torch
except ModuleNotFoundError as exc:
    if exc.name != "torch":
        raise
    raise unittest.SkipTest("optional PyTorch not installed") from exc

from experiments import two_frame_motion as m


class TwoFrameContracts(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)

    def test_tiles_and_alias(self):
        audit = m.data.audit({"a": [0], "b": [1], "c": [2]})
        self.assertEqual(audit["distinct_inputs"], 600)
        self.assertEqual(audit["distinct_frames"], 675)
        self.assertEqual(audit["alias_control"]["five_step_gap_m"], .3125)
        with self.assertRaisesRegex(ValueError, "crosses splits"):
            m.data.audit({"a": [0], "b": [0]})
        with self.assertRaisesRegex(ValueError, "duplicate effective input"):
            m.data.audit({"a": [1, 1]})

    def test_controls_and_gate(self):
        paths = list(m.data.windows([5]))
        a, b, y = [torch.tensor([p[i] for p in paths])/2 for i in (0, 1, 6)]
        early = m.same_early_pairs(paths)
        self.assertEqual(len(early), 40)
        self.assertTrue(torch.equal(a[early[:, 0]], a[early[:, 1]]))
        self.assertTrue(torch.equal(b[::2], b[1::2]))
        self.assertTrue(torch.equal(2*b-y, y.view(-1, 2, 2).flip(1).flatten(0, 1)))
        perfect, still, swapped = [m.metrics(p, y, b, 5, early) for p in (y, b, 2*b-y)]
        self.assertEqual([r["normalized"] for r in (perfect, still, swapped)], [0, 1, 2])
        row = dict(model=perfect, real=perfect, pixel_cv=perfect, analytic_mae_m=0,
                   static=still, last_only=still, swap=swapped)
        self.assertTrue(m.passes(row))
        same_speed = m.metrics(b + 5*(b-a).sign(), y, b, 5, early)
        self.assertEqual(same_speed["pairs"], 1)
        self.assertFalse(m.passes({**row, "model": same_speed}))
        for changes in (dict(model=still), dict(real=still), dict(last_only=perfect),
                        dict(model={"invalid": 1}), dict(model=dict(perfect, same_early_rate=.8))):
            self.assertFalse(m.passes({**row, **changes}))

    def test_readout_and_free_rollout(self):
        torch.manual_seed(6)
        model = m.SpatialWorldModel().eval().requires_grad_(False)
        probe = m.calibrate(model, [0])
        frame = m.images([(16, 16)])
        z = model.encode_frame(frame)
        z[:, :4] = float("nan")
        self.assertTrue(torch.equal(m.decode(z, probe), torch.tensor([[8., 8.]])))
        self.assertTrue(m.decode(model.encode_frame(torch.zeros_like(frame)), probe).isnan().all())
        # Untrained synthetic plumbing only. No assertion about network accuracy.
        rows, pred = m.evaluate(model, probe, [15], 5)
        for row in rows:
            self.assertEqual(row["real"]["mae_m"], 0)
            self.assertEqual(row["pixel_cv"]["mae_m"], 0)
            self.assertEqual(row["analytic_mae_m"], 0)
            self.assertEqual(row["static"]["normalized"], 1)
        self.assertEqual(tuple(pred["model"].shape), (200, 5, 2))
        torch.testing.assert_close(pred["last_only"][::2], pred["last_only"][1::2], equal_nan=True)
        torch.testing.assert_close(pred["swap"][::2], pred["model"][1::2], equal_nan=True)

    def test_fixture_run_cannot_advance_on_failed_gate(self):
        # A separate three-tile fixture and one optimizer update. Never prepare a formal split.
        with tempfile.TemporaryDirectory() as tmp, patch.object(m, "SEEDS", [1]), \
                patch.object(m, "BATCH", 200), patch.object(m, "EPOCHS", 1):
            root = Path(tmp)
            m.save(root/"plan.json", dict(sources=m.source_hashes(), epochs=1, batch=200,
                   torch=str(torch.__version__),
                   groups=dict(train=[0], calibration=[1], evaluation=[2])))
            pin = m.digest(root/"plan.json")
            with self.assertRaisesRegex(ValueError, "SHA mismatch"):
                m.run(root, "train", "bad", "cpu")
            m.run(root, "train", pin, "cpu")
            with patch.object(m, "passes", return_value=False):
                self.assertFalse(m.run(root, "one", pin, "cpu"))
            self.assertEqual(json.loads((root/"train/complete.json").read_text())["runs"][0]["steps"], 1)
            with self.assertRaisesRegex(ValueError, "one-step gate"):
                m.run(root, "five", pin, "cpu")
            self.assertFalse((root/"five").exists())
