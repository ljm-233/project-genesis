# SPDX-FileCopyrightText: 2026 ljm-233
# SPDX-License-Identifier: AGPL-3.0-only
import contextlib
from fractions import Fraction as F
from io import StringIO
import hashlib
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

try:
    import torch
except ModuleNotFoundError as exc:
    if exc.name!="torch":
        raise
    raise unittest.SkipTest("optional PyTorch not installed") from exc

from experiments import train_curriculum as t
from experiments.curriculum_model import CurriculumModel

def fixture(directory):
    blobs={}
    example=(22,22)
    practice=[(15,22),(27,22),(22,15),(22,27)]
    def rows(topic_and_conditions):
        data=[];keys=[]
        for group,point,seconds,velocity in topic_and_conditions:
            identifier=f"{group}-{len(data)}"
            data.append(dict(case_id=identifier,render_xy_m=point,t_s=seconds,initial_v_mps=velocity,group=group))
            target=None if seconds is None or velocity is None else [str(F(p)+F(seconds)*v) for p,v in zip(point,velocity)]
            keys.append(dict(case_id=identifier,landing_xy_m=target))
        return data,keys
    sequence=[]
    for n,conditions in {
            1:[(None,None)],2:[("1",v) for v in [(-3,0),(3,0),(0,-3),(0,3)]],
            3:[("1",None),("1",(0,0))]}.items():
        for split,pts in (("example",[example]),("practice",practice)):
            sequence.extend((f"lesson{n}-{split}",pt,seconds,v) for pt in pts for seconds,v in conditions)
    qa,ka=rows(sequence)
    qb,kb=rows([(split,example,sec,(-3,0)) for split,times in (
        ("example",["1/2","1","2"]),("practice",["1/4","3/4","5/4","7/4"])) for sec in times])
    for i,pair in enumerate(((qa,ka),(qb,kb))):
        for k,value in zip(t.FILE_PAIRS[i],pair):
            raw=json.dumps(value).encode()
            (directory/k).write_bytes(raw)
            blobs[k]=hashlib.sha256(raw).hexdigest()
    # Trap: neither this invalid artifact nor its nonexistent counterpart may be read.
    (directory/"combined-key.json").write_bytes(b"not a valid exam package")
    blobs["combined-key.json"]="invalid"
    raw=json.dumps({"sha256":blobs}).encode()
    (directory/"manifest.json").write_bytes(raw)
    return hashlib.sha256(raw).hexdigest()

class CurriculumTrainerTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)

    def test_all_unknown_optimizes_only_gate_route(self):
        torch.manual_seed(1)
        model=CurriculumModel("small")
        opt=torch.optim.AdamW(model.parameters(),lr=.002,weight_decay=.01)
        empty=t.TrainItem((22,22),None,None,None)
        batch=t.make_batch([empty],"cpu")
        weights=[p.detach().clone() for p in model.delta.parameters()]
        result=t.fit(model,opt,batch,1)
        self.assertIsNone(result["position"])
        for prior,current in zip(weights,model.delta.parameters()):
            self.assertIsNone(current.grad)
            self.assertTrue(torch.equal(prior,current))

    def test_train_admits_exact_pins_and_ignores_exam(self):
        with tempfile.TemporaryDirectory() as d:
            root=Path(d)
            lock=fixture(root)
            stages,pins=t.load_train_package(root,lock)
            self.assertEqual(len(pins),4)
            self.assertEqual(len(t.stage_batch(stages,4,"practice")),11)
            with self.assertRaises(ValueError):
                t.load_train_package(root,"bad")
            p=root/"lesson4-train-key.json"
            p.write_bytes(b"[]")
            with self.assertRaisesRegex(ValueError,"training file SHA mismatch"):
                t.load_train_package(root,lock)

    def test_cli_preflight_and_explicit_tiny_fixture(self):
        with tempfile.TemporaryDirectory() as d:
            root=Path(d)
            lock=fixture(root)
            out=root/"toy"
            args=["train_curriculum","--package",str(root),"--manifest-sha256",lock,
                  "--output",str(out),"--steps-per-stage","1"]
            with patch("sys.argv",args),contextlib.redirect_stdout(StringIO()) as stream:
                self.assertEqual(t.main(),0)
            self.assertEqual(json.loads(stream.getvalue())["optimizer_updates"],0)
            self.assertFalse(out.exists())
            flags=["--through-lesson","4","--execute-training"]
            with patch("sys.argv",args+flags),contextlib.redirect_stdout(StringIO()):
                self.assertEqual(t.main(),0)
            receipt=json.loads((out/"receipt.json").read_text())
            self.assertFalse(receipt["exam_read"])
            self.assertEqual([s["steps"] for s in receipt["stages"]],[1]*8)
            for stage in receipt["stages"]:
                checkpoint=out/stage["path"]
                self.assertEqual(hashlib.sha256(checkpoint.read_bytes()).hexdigest(),stage["sha256"])
                self.assertIn("model",torch.load(checkpoint,weights_only=True))

if __name__=="__main__":
    unittest.main()
