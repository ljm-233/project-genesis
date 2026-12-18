# SPDX-FileCopyrightText: 2026 ljm-233
# SPDX-License-Identifier: AGPL-3.0-only
import contextlib
from fractions import Fraction as F
from io import StringIO
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

try:
    import torch
except ModuleNotFoundError as exc:
    if exc.name!="torch" or os.environ.get("GENESIS_TEST_DEVICE")=="cuda":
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

    def test_large_pool_matches_adaptive_values_and_gradients_on_cpu(self):
        torch.manual_seed(1)
        model = CurriculumModel("large")
        # Capture both ends of the actual reduction, before conditions enter the gate.
        features, inputs = [], []
        model.image.register_forward_hook(lambda module, args, f: features.append(f))
        model.gate.register_forward_pre_hook(lambda module, args: inputs.append(args[0]))
        with patch.object(torch.nn.functional, "adaptive_avg_pool2d",
                          side_effect=AssertionError("unsupported deterministic CUDA backward")):
            model(torch.rand(3, 1, 64, 64), torch.zeros(3, 5))
        f, z = features[0], inputs[0][:, :-2]
        self.assertEqual(tuple(f.shape), (3, 96, 8, 8))
        self.assertEqual(tuple(z.shape), (3, 384))
        expected = torch.nn.functional.adaptive_avg_pool2d(f, (2, 2)).flatten(1)
        torch.testing.assert_close(z, expected, rtol=1e-5, atol=1e-6)
        # Different upstream gradients catch swapped quadrants even for similar values.
        grad = torch.randn_like(z)
        actual_grad, = torch.autograd.grad(z, f, grad)
        expected_grad, = torch.autograd.grad(expected, f, grad)
        torch.testing.assert_close(actual_grad, expected_grad, rtol=0, atol=0)

    def test_deterministic_curriculum_replay(self):
        device = os.environ.get("GENESIS_TEST_DEVICE", "cpu")
        self.assertIn(device, ("cpu", "cuda"))
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            lock = fixture(root)
            for size, count in (("small", 849), ("large", 198507)):
                torch.manual_seed(1)
                initial = CurriculumModel(size)
                snapshots = []
                for repeat in range(2):
                    out = root / f"{size}-{repeat}"
                    # Start clean so that the trainer configures cuBLAS before CUDA initialization.
                    subprocess.run([
                        sys.executable, "-B", "-m", "experiments.train_curriculum",
                        "--package", str(root), "--manifest-sha256", lock,
                        "--output", str(out), "--size", size, "--seed", "1",
                        "--device", device, "--steps-per-stage", "1",
                        "--through-lesson", "4", "--execute-training",
                    ], cwd=Path(__file__).resolve().parents[1], check=True,
                       stdout=subprocess.DEVNULL)
                    receipt = json.loads((out / "receipt.json").read_text())
                    self.assertEqual(receipt["device"], device)
                    self.assertEqual(receipt["status"], "complete")
                    self.assertEqual(receipt["parameters"], count)
                    self.assertEqual(receipt["initialization_sha256"], t.initialization_sha(initial))
                    self.assertFalse(receipt["exam_read"])
                    if device == "cuda":
                        self.assertIn(receipt["cublas_workspace_config"], (":4096:8", ":16:8"))
                    stages = receipt["stages"]
                    self.assertEqual([(s["lesson"], s["split"]) for s in stages], list(t.STAGES))
                    self.assertEqual([s["steps"] for s in stages], [1] * 8)
                    states = []
                    for stage in stages:
                        path = out / stage["path"]
                        self.assertEqual(t.sha(path.read_bytes()), stage["sha256"])
                        weights = torch.load(path, map_location="cpu", weights_only=True)["model"]
                        self.assertTrue(all(torch.isfinite(w).all() for w in weights.values()))
                        states.append(weights)
                    # Lesson 1 has no position labels. Later stages must train both routes.
                    for prefix in ("image.", "gate.", "delta."):
                        self.assertTrue(any(not torch.equal(p, states[-1][key])
                                            for key, p in initial.state_dict().items()
                                            if key.startswith(prefix)), prefix)
                    snapshots.append(states)
                for left, right in zip(*snapshots, strict=True):
                    torch.testing.assert_close(left, right, rtol=0, atol=0)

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

    def test_deterministic_cuda_preconditions_do_not_query_device(self):
        with patch.dict(os.environ,{},clear=True), patch.object(torch.cuda,"is_initialized",return_value=False):
            self.assertEqual(t.configure_deterministic_cuda(),":4096:8")
            self.assertEqual(os.environ["CUBLAS_WORKSPACE_CONFIG"],":4096:8")
            os.environ["CUBLAS_WORKSPACE_CONFIG"]="invalid"
            with self.assertRaisesRegex(ValueError,"deterministic CUDA"):
                t.configure_deterministic_cuda()
        with patch.dict(os.environ,{},clear=True), patch.object(torch.cuda,"is_initialized",return_value=True):
            with self.assertRaisesRegex(ValueError,"before CUDA initialization"):
                t.configure_deterministic_cuda()

    def test_interruption_preserves_verified_stage_progress(self):
        with tempfile.TemporaryDirectory() as d:
            root=Path(d)
            lock=fixture(root)
            out=root/"interrupted"
            flags=["train_curriculum","--package",str(root),"--manifest-sha256",lock,
                   "--output",str(out),"--steps-per-stage","1","--execute-training"]
            run=t.fit
            calls=0
            def interrupt_second(*args):
                nonlocal calls
                calls+=1
                if calls==2:
                    raise RuntimeError("synthetic interruption")
                return run(*args)
            with (patch("sys.argv",flags),patch.object(t,"fit",side_effect=interrupt_second),
                  contextlib.redirect_stdout(StringIO()),contextlib.redirect_stderr(StringIO()),
                  self.assertRaises(SystemExit)):
                t.main()
            self.assertFalse((out/"receipt.json").exists())
            running=json.loads((out/"progress.json").read_text())
            [saved]=running["stages"]
            self.assertEqual(running["status"],"running")
            self.assertEqual(len(running["initialization_sha256"]),64)
            self.assertEqual(t.sha((out/saved["path"]).read_bytes()),saved["sha256"])

if __name__=="__main__":
    unittest.main()
