# SPDX-FileCopyrightText: 2026 ljm-233
# SPDX-License-Identifier: AGPL-3.0-only
"""Bounded CPU plumbing smoke for the shared latent predictor; no evaluation."""
import argparse
import hashlib
import json
from pathlib import Path
from random import Random

import torch

from experiments.curriculum_model import render
from experiments.exact_zero_g import State, advance
from experiments.shared_visual_objective import VisualObjective
from experiments.shared_visual_world_model import SpatialWorldModel

def inputs(seed,batch_size):
    """Small generated train-only integer samples of a 1 m disk with no contact."""
    rng=Random(seed)
    samples=[]
    for _ in range(batch_size):
        state=State(rng.randrange(15,50),rng.randrange(15,50),
                    rng.randrange(-2,3),rng.randrange(-2,3))
        frames=[]
        for index in range(4):
            if index:
                step=advance(state,1)
                if step.events:
                    raise RuntimeError("plumbing fixture must stay in free flight")
                state=step.state
            if int(state.x)!=state.x or int(state.y)!=state.y:
                raise RuntimeError("plumbing fixture must have integer centers")
            frames.append(render(int(state.x),int(state.y)))
        samples.append(torch.stack(frames))
    pixels=torch.stack(samples)
    checksum=hashlib.sha256(bytes(pixels.mul(255).round().to(torch.uint8).flatten().tolist())).hexdigest()
    return pixels[:,:2],pixels[:,2:],torch.zeros(batch_size,2,2),checksum

def run(seed,steps,batch_size,output):
    if output.exists() or output.is_symlink():
        raise ValueError("expected a new output directory")
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    torch.manual_seed(seed)
    history,future,zero_action,digest=inputs(seed,batch_size)
    model=SpatialWorldModel()
    objective=VisualObjective(model)
    optimizer=torch.optim.AdamW(model.parameters(),lr=.001)
    for _ in range(steps):
        optimizer.zero_grad(set_to_none=True)
        result=objective(model,history,future,actions=zero_action)
        loss=result["loss"]
        if not bool(torch.isfinite(loss)):
            raise RuntimeError("nonfinite plumbing loss")
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(),5,error_if_nonfinite=True)
        optimizer.step()
        objective.update_target(model)
    if not all(bool(torch.isfinite(p).all()) for p in model.parameters()):
        raise RuntimeError("nonfinite final model")
    output.mkdir(mode=0o700)
    temp=output/"checkpoint.pending"
    torch.save(dict(online=model.state_dict(),target=objective.target.state_dict()),temp)
    receipt=dict(protocol="shared-visual-cpu-plumbing-v1",architecture="shared-spatial-latent-32x32",
        objective="mse-frozen-ema",fixture="exact-0g-64m-radius1-integer-centers-no-contact",
        explicit_zero_actions=True,holdout_evaluated=False,positions_reported=False,
        role="engineering-smoke-only",torch=str(torch.__version__),device="cpu",threads=1,
        seed=seed,steps=steps,batch_size=batch_size,context_frames=2,horizon_frames=2,
        optimizer="AdamW new for this smoke",learning_rate=.001,ema_decay=.99,
        checkpoint_sha256=hashlib.sha256(temp.read_bytes()).hexdigest(),fixture_sha256=digest,
        last_training_loss=float(loss.detach()))
    temp.replace(output/"checkpoint.pt")
    pending=output/"receipt.pending"
    pending.write_text(json.dumps(receipt,indent=2,allow_nan=False)+"\n")
    pending.replace(output/"receipt.json")
    return receipt

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed",type=int,choices=range(1,6),default=1)
    parser.add_argument("--steps",type=int,choices=range(1,9),default=2)
    parser.add_argument("--batch-size",type=int,choices=range(1,5),default=2)
    parser.add_argument("--output",type=Path)
    parser.add_argument("--execute-smoke",action="store_true")
    args=parser.parse_args()
    if not args.execute_smoke:
        print(json.dumps(dict(preflight=True,optimizer_updates=0,scope="engineering-smoke-only")))
        return 0
    if args.output is None:
        parser.error("--execute-smoke requires a new --output directory")
    try:
        result=run(args.seed,args.steps,args.batch_size,args.output)
    except (ValueError,RuntimeError,OSError) as err:
        parser.exit(2,f"smoke aborted: {err}\n")
    print(json.dumps(result,allow_nan=False))
    return 0

if __name__=="__main__":
    raise SystemExit(main())
