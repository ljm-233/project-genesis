# SPDX-FileCopyrightText: 2026 ljm-233
# SPDX-License-Identifier: AGPL-3.0-only
import hashlib
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

try:
    import torch
except ModuleNotFoundError as exc:
    if exc.name!="torch":
        raise
    raise unittest.SkipTest("optional PyTorch not installed") from exc

class SharedTrainSmoke(unittest.TestCase):
    def test_only_explicit_smoke_writes_and_state_reloads(self):
        with tempfile.TemporaryDirectory() as tmp:
            out=Path(tmp)/"smoke"
            command=[sys.executable,"-B","-m","experiments.train_shared_visual","--output",str(out),
                     "--steps","1","--batch-size","1"]
            pre=subprocess.run(command,capture_output=True,text=True,check=True,timeout=30)
            self.assertEqual(json.loads(pre.stdout)["optimizer_updates"],0)
            self.assertFalse(out.exists())
            subprocess.run(command+["--execute-smoke"],capture_output=True,text=True,check=True,timeout=30)
            receipt=json.loads((out/"receipt.json").read_text())
            self.assertFalse(receipt["holdout_evaluated"])
            self.assertEqual(receipt["architecture"],"shared-spatial-latent-32x32")
            ckpt=out/"checkpoint.pt"
            self.assertEqual(hashlib.sha256(ckpt.read_bytes()).hexdigest(),receipt["checkpoint_sha256"])
            state=torch.load(ckpt,weights_only=True)
            self.assertEqual(state["online"].keys(),state["target"].keys())
            self.assertTrue(any(not torch.equal(v,state["target"][k]) for k,v in state["online"].items()))
