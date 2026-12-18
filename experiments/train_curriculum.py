# SPDX-FileCopyrightText: 2026 ljm-233
# SPDX-License-Identifier: AGPL-3.0-only
"""Train fresh curriculum models on an explicitly pinned, train-only package."""
import argparse
from dataclasses import dataclass
from fractions import Fraction
import hashlib
import json
import os
from pathlib import Path
from time import perf_counter

import torch
from torch import nn

from experiments.curriculum_model import CurriculumModel, render

STAGES = tuple((n, split) for n in range(1, 5) for split in ("example", "practice"))
FILE_PAIRS = (
    ("lesson123-train.json", "lesson123-train-key.json"),
    ("lesson4-train.json", "lesson4-train-key.json"),
)
MAX_FILE_BYTES = 1024 * 1024
COUNTS = {1:(1,4), 2:(4,16), 3:(2,8), 4:(3,4)}

def sha(raw):
    return hashlib.sha256(raw).hexdigest()

def read_raw(root, name):
    path = root / name
    if not path.is_file() or path.is_symlink():
        raise ValueError(f"expected a regular, non-symlink package file: {name}")
    with path.open("rb") as stream:
        data = stream.read(MAX_FILE_BYTES + 1)
    if len(data) > MAX_FILE_BYTES:
        raise ValueError(f"package file exceeds size bound: {name}")
    return data

def no_duplicate_keys(pairs):
    result = {}
    for k,v in pairs:
        if k in result:
            raise ValueError(f"duplicate JSON key: {k}")
        result[k] = v
    return result

def invalid_constant(_value):
    raise ValueError("non-finite JSON constant")

def parse(raw):
    return json.loads(raw, object_pairs_hook=no_duplicate_keys, parse_constant=invalid_constant)

@dataclass(frozen=True, slots=True)
class TrainItem:
    xy: tuple
    seconds: Fraction | None
    velocity: tuple | None
    landing: tuple | None

def fraction(value):
    if not isinstance(value, str) or len(value) > 24:
        raise ValueError("expected a bounded rational string")
    return Fraction(value)

def unique_rows(rows, keys):
    if not isinstance(rows,list):
        raise ValueError("expected a list of objects")
    result = {}
    for row in rows:
        if not isinstance(row, dict) or row.keys() != keys:
            raise ValueError("unexpected training schema")
        case = row["case_id"]
        if not isinstance(case, str) or not 1 <= len(case) <= 64 or case in result:
            raise ValueError("invalid or duplicate training case ID")
        result[case] = row
    return result

def item(row, answer):
    point = row["render_xy_m"]
    if (not isinstance(point,list) or len(point)!=2 or
            any(type(x) is not int or not 1 < x < 63 for x in point)):
        raise ValueError("expected a valid interior integer center")
    sec = row["t_s"]
    sec = None if sec is None else fraction(sec)
    if sec is not None and not 0 < sec <= 8:
        raise ValueError("out-of-range training horizon")
    v = row["initial_v_mps"]
    if v is not None:
        if not isinstance(v,list) or len(v)!=2 or any(type(x) is not int or not -3 <= x <= 3 for x in v):
            raise ValueError("invalid initial velocity")
        v = tuple(v)
    provided = answer["landing_xy_m"]
    expected = None if sec is None or v is None else tuple(Fraction(x)+sec*a for x,a in zip(point,v))
    if provided is not None:
        if not isinstance(provided,list) or len(provided)!=2:
            raise ValueError("invalid reference position")
        provided = tuple(map(fraction,provided))
    if provided != expected or (expected is not None and not all(1 < x < 63 for x in expected)):
        raise ValueError("train key disagrees with the no-contact analytic reference")
    return TrainItem(tuple(point),sec,v,expected)

def validate_stages(stages):
    for n,split in STAGES:
        items=stages[n,split]
        expected=COUNTS[n][int(split=="practice")]
        if len(items)!=expected or len(set(items))!=expected:
            raise ValueError(f"expected {expected} unique training questions in lesson {n} {split}")
        by_center={p:{(r.seconds,r.velocity) for r in items if r.xy==p} for p in {r.xy for r in items}}
        if n==4:
            if (len(by_center)!=1 or len({r.seconds for r in items})!=expected or
                    any(r.seconds is None or r.velocity!=(-3,0) for r in items)):
                raise ValueError("lesson 4 must vary only duration at one point")
        else:
            wish={1:{(None,None)},2:{(1,v) for v in [(-3,0),(3,0),(0,3),(0,-3)]},
                  3:{(1,None),(1,(0,0))}}[n]
            if any(s!=wish for s in by_center.values()):
                raise ValueError("training questions do not match their lesson")
    teaching_point=stages[1,"example"][0].xy
    practice_points={r.xy for r in stages[1,"practice"]}
    if teaching_point in practice_points:
        raise ValueError("duplicate teaching and practice center")
    for lesson in (2,3,4):
        if {r.xy for r in stages[lesson,"example"]}!={teaching_point}:
            raise ValueError("examples must use the common teaching center")
        if lesson<4 and {r.xy for r in stages[lesson,"practice"]}!=practice_points:
            raise ValueError("lesson 1–3 practice centers must match")
    if ({r.xy for r in stages[4,"practice"]}!={teaching_point} or
            {r.seconds for r in stages[4,"practice"]}&{r.seconds for r in stages[4,"example"]}):
        raise ValueError("lesson 4 practice must vary time only without repeating examples")

def load_train_package(root, manifest_sha):
    """Only opens fixed train names, never exam/DEV files named by the manifest."""
    raw=read_raw(root,"manifest.json")
    if sha(raw)!=manifest_sha:
        raise ValueError("train manifest SHA does not match the external lock")
    entries=parse(raw)["sha256"]
    stages={k:[] for k in STAGES}
    admitted_ids=set()
    hashes={}
    for idx,(input_name,key_name) in enumerate(FILE_PAIRS):
        blobs=[]
        for name in (input_name,key_name):
            raw=read_raw(root,name)
            if sha(raw)!=entries.get(name):
                raise ValueError(f"training file SHA mismatch: {name}")
            hashes[name]=sha(raw)
            blobs.append(parse(raw))
        rows=unique_rows(blobs[0],{"case_id","render_xy_m","t_s","initial_v_mps","group"})
        keys=unique_rows(blobs[1],{"case_id","landing_xy_m"})
        if rows.keys()!=keys.keys() or admitted_ids&rows.keys():
            raise ValueError("training input / key IDs must be unique and matched")
        admitted_ids.update(rows)
        permitted=({f"lesson{n}-{split}":(n,split) for n,split in STAGES if n<4} if idx==0
                   else {split:(4,split) for split in ("example","practice")})
        for case,row in rows.items():
            if row["group"] not in permitted:
                raise ValueError("only approved training groups may enter the trainer")
            stages[permitted[row["group"]]].append(item(row,keys[case]))
    validate_stages(stages)
    return stages,hashes

def make_batch(rows,device):
    images=[];conditions=[]; unknown=[];targets=[]
    for r in rows:
        images.append(render(*r.xy))
        conditions.append((float(r.velocity is not None),float(r.seconds is not None),
                           0. if r.velocity is None else r.velocity[0]/3,
                           0. if r.velocity is None else r.velocity[1]/3,
                           0. if r.seconds is None else float(r.seconds)))
        unknown.append(float(r.landing is None))
        targets.append((0.,0.) if r.landing is None else tuple(map(float,r.landing)))
    return (torch.stack(images).to(device),torch.tensor(conditions,device=device,dtype=torch.float32),
            torch.tensor(unknown,device=device,dtype=torch.float32),torch.tensor(targets,device=device,dtype=torch.float32))

def loss_terms(gate,position,unknown,target):
    missing=unknown==1
    known=unknown==0
    bce=nn.functional.binary_cross_entropy_with_logits(gate,unknown,reduction="none")
    groups=[bce[mask].mean() for mask in (missing,known) if bool(mask.any())]
    if not groups or not bool((missing|known).all()):
        raise ValueError("expected nonempty binary unknown flags")
    classification=torch.stack(groups).mean()
    if not bool(known.any()):
        # Displacement parameters receive no gradient (including AdamW decay).
        return classification,classification,None
    position_loss=((position[known]-target[known])/3).square().mean()
    return classification+position_loss,classification,position_loss

def stage_batch(stages,n,split):
    return stages[n,split]+[item for earlier in range(1,n) for item in stages[earlier,"example"]]

def fit(model,optimizer,batch,updates):
    if type(updates) is not int or not 1 <= updates <= 1000:
        raise ValueError('expected 1..1000 updates for one stage')
    image,condition,unknown,target=batch
    time0=perf_counter()
    for _ in range(updates):
        optimizer.zero_grad(set_to_none=True)
        logit,pred=model(image,condition)
        loss,classification,position=loss_terms(logit,pred,unknown,target)
        if not bool(torch.isfinite(loss)):
            raise RuntimeError("nonfinite training loss")
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(),5,error_if_nonfinite=True)
        optimizer.step()
    if image.is_cuda:torch.cuda.synchronize(image.device)
    return dict(loss=float(loss.detach()),classification=float(classification.detach()),
                position=None if position is None else float(position.detach()),elapsed_s=perf_counter()-time0)

def atomic_json(path,document):
    pending=path.with_suffix(".pending")
    pending.write_text(json.dumps(document,indent=2,allow_nan=False)+"\n")
    pending.replace(path)

def configure_deterministic_cuda():
    """Run before is_available() or touching the CUDA runtime."""
    valid={":4096:8",":16:8"}
    current=os.environ.get("CUBLAS_WORKSPACE_CONFIG")
    if current is None and not torch.cuda.is_initialized():
        current=":4096:8"
        os.environ["CUBLAS_WORKSPACE_CONFIG"]=current
    if current not in valid:
        raise ValueError("deterministic CUDA needs CUBLAS_WORKSPACE_CONFIG=:4096:8 or :16:8 before CUDA initialization")
    return current

def initialization_sha(model):
    digest=hashlib.sha256()
    for name,t in model.state_dict().items():
        tensor=t.detach().cpu().contiguous()
        descriptor=json.dumps((name,str(tensor.dtype),list(tensor.shape))).encode()
        digest.update(len(descriptor).to_bytes(4,"big"))
        digest.update(descriptor)
        digest.update(bytes(tensor.view(torch.uint8).flatten().tolist()))
    return digest.hexdigest()

def training_run(args,stages,hashes):
    if args.output is None:
        raise ValueError("--execute-training requires a new --output directory")
    workspace=None
    if args.device=="cuda":
        workspace=configure_deterministic_cuda()
        if not torch.cuda.is_available():
            raise ValueError("CUDA requested but unavailable; no CPU fallback")
        torch.set_float32_matmul_precision("highest")
        torch.backends.cudnn.allow_tf32=False
    torch.set_num_threads(args.cpu_threads)
    torch.use_deterministic_algorithms(True)
    torch.manual_seed(args.seed)
    # Build on CPU before moving so initial draws don't depend on device.
    model=CurriculumModel(args.size)
    init_sha=initialization_sha(model)
    model=model.to(args.device)
    optimizer=torch.optim.AdamW(model.parameters(),lr=.002,weight_decay=.01)
    args.output.mkdir(mode=0o700)
    receipt=dict(protocol="genesis-curriculum-train-v1",size=args.size,seed=args.seed,
                 device=args.device,cpu_threads=args.cpu_threads,torch=str(torch.__version__),
                 precision="fp32",finite_gradient_clip=5,learning_rate=.002,weight_decay=.01,
                 manifest_sha256=args.manifest_sha256,train_file_sha256=hashes,exam_read=False,
                 cublas_workspace_config=workspace,initialization_sha256=init_sha,status="running",
                 fresh_initialization=True,optimizer_start="new AdamW per seed/model run",
                 optimizer_preserved_across_stages=True,optimizer_in_checkpoint=False,
                 through_lesson=args.through_lesson,automatic_advancement_by_exam=False,
                 source_sha256={name:sha(Path(__file__).with_name(name).read_bytes()) for name in
                                ("train_curriculum.py","curriculum_model.py")},
                 parameters=sum(p.numel() for p in model.parameters()),stages=[])
    atomic_json(args.output/"progress.json",receipt)
    for lesson,split in STAGES:
        if lesson>args.through_lesson:break
        rows=stage_batch(stages,lesson,split)
        metrics=fit(model,optimizer,make_batch(rows,args.device),args.steps_per_stage)
        pathname=f"lesson-{lesson}-{split}.pt"
        tmp=args.output/f"{pathname}.pending"
        torch.save({"model":{k:v.detach().cpu() for k,v in model.state_dict().items()},
                    "size":args.size,"seed":args.seed,"lesson":lesson,"stage":split},tmp)
        digest=sha(tmp.read_bytes())
        tmp.replace(args.output/pathname)
        receipt["stages"].append(dict(lesson=lesson,split=split,path=pathname,sha256=digest,
            steps=args.steps_per_stage,batch_size=len(rows),**metrics))
        atomic_json(args.output/"progress.json",receipt)
        print(f"Saved {pathname}",flush=True)
    receipt["status"]="complete"
    atomic_json(args.output/"receipt.json",receipt)
    atomic_json(args.output/"progress.json",receipt)

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--package",type=Path,required=True)
    parser.add_argument("--manifest-sha256",required=True)
    parser.add_argument("--size",choices=("small","large"),default="small")
    parser.add_argument("--seed",type=int,choices=range(1,6),default=1)
    parser.add_argument("--device",choices=("cpu","cuda"),default="cpu")
    parser.add_argument("--cpu-threads",type=int,choices=(1,4),default=1)
    parser.add_argument("--steps-per-stage",type=int,choices=range(1,1001),metavar="1..1000",default=1000)
    parser.add_argument("--output",type=Path)
    parser.add_argument("--through-lesson",type=int,choices=range(1,5),default=1)
    parser.add_argument("--execute-training",action="store_true")
    args=parser.parse_args()
    try:
        stages,hashes=load_train_package(args.package,args.manifest_sha256)
        if not args.execute_training:
            print(json.dumps(dict(preflight=True,optimizer_updates=0,exam_read=False,
                stage_counts={f"lesson-{n}-{s}":len(stages[n,s]) for n,s in STAGES})))
            return 0
        training_run(args,stages,hashes)
        return 0
    except (OSError,RuntimeError,ValueError,KeyError,TypeError,ZeroDivisionError) as err:
        parser.exit(2,f"training aborted: {err}\n")

if __name__=="__main__":
    raise SystemExit(main())
