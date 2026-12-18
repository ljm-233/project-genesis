# SPDX-FileCopyrightText: 2026 ljm-233
# SPDX-License-Identifier: AGPL-3.0-only
"""Timed copies only. Explicit --execute is required; never saves weights."""
import argparse
import hashlib
import json
import resource
import statistics
import subprocess
import threading
import time

import torch
from torch import nn
from experiments.curriculum_model import CurriculumModel, render

MODES={'cpu1':('cpu',1),'cpu4':('cpu',4),'gpu_resident':('cuda',4),'cpu_gpu':('cuda',4)}
WARMUP=30
STEPS=200
BATCH=16
seed=1218
def load_inputs():
    """A public synthetic, cached-CPU fixture, not a lesson or exam export."""
    specs = [
        (13 + 4 * (i % 6), 19 + 4 * (i // 6), 0.2 + 0.3 * (i % 4),
         i % 4 != 0, i % 4 != 1, (-3, 0, 3, 3)[i % 4])
        for i in range(BATCH)
    ]
    frames = [render(x, y) for x, y, *_ in specs]
    conditions, unknown, targets = [], [], []
    for x, y, duration, speed_given, time_given, speed in specs:
        missing = not (speed_given and time_given)
        conditions.append([float(speed_given), float(time_given),
            speed / 3 if speed_given else 0., 0., duration if time_given else 0.])
        unknown.append(float(missing))
        targets.append([0., 0.] if missing else [x + speed * duration, float(y)])

    def make():
        return torch.stack(frames), torch.tensor(conditions), torch.tensor(unknown), torch.tensor(targets)

    return make


def gpu_monitor(stop, rows, uid, errors):
    fields='utilization.gpu,utilization.memory,memory.used,memory.total,temperature.gpu,power.draw'
    while not stop.is_set():
        t=time.monotonic()
        try:
            v=subprocess.check_output(['nvidia-smi','-i',uid,'--query-gpu='+fields,'--format=csv,noheader,nounits'],
                text=True,timeout=3).strip().split(',')
            if len(v)!=6:raise ValueError('unexpected nvidia-smi columns')
            vals=[]
            for n in v:
                try: vals.append(float(n))
                except ValueError: vals.append(None)
            rows.append(dict(monotonic_s=t,gpu_pct=vals[0],memory_busy_pct=vals[1],used_mib=vals[2],
                             total_mib=vals[3],temperature_c=vals[4],power_w=vals[5]))
        except (OSError,ValueError,subprocess.SubprocessError) as err:
            errors.append(str(err))
        stop.wait(.25)

def run(mode, *, warmup=WARMUP, steps=STEPS):
    if warmup <= 0 or steps <= 0:
        raise ValueError("positive warmup and steps required")
    device,threads=MODES[mode]
    torch.manual_seed(seed)
    torch.set_num_threads(threads)
    torch.set_num_interop_threads(1)
    if device=='cuda':
        assert torch.cuda.is_available(), 'CUDA 不可用；不回落到 CPU'
        assert torch.cuda.device_count()==1, '先显式选定一张 GPU 再测'
        torch.set_float32_matmul_precision('highest')
        torch.backends.cudnn.allow_tf32=False
        torch.backends.cudnn.benchmark=False
    net=CurriculumModel('large').to(device)
    fingerprint=hashlib.sha256(b''.join(bytes(p.detach().cpu().contiguous().view(torch.uint8).flatten().tolist()) for p in net.parameters())).hexdigest()
    setup=time.perf_counter()
    make=load_inputs()
    batch=tuple(v.to(device) for v in make()) if mode!='cpu_gpu' else None
    if batch is not None:
        a,b,c,d=batch
        known=c==0
        equal_weights=torch.where(known,0.5/known.sum(),0.5/(~known).sum())
    else:
        yy=make()[2]
        counts={k:int((yy==k).sum()) for k in (0.,1.)}
    opt=torch.optim.AdamW(net.parameters(),lr=.002,weight_decay=.01)
    sync=torch.cuda.synchronize if device=='cuda' else lambda:None
    def step():
        if mode=='cpu_gpu':
            xx,cc,yy,tt=make()
            ww=torch.where(yy==0,0.5/counts[0.],0.5/counts[1.])
            xx,cc,yy,tt,ww=(v.to(device) for v in (xx,cc,yy,tt,ww))
        else:xx,cc,yy,tt,ww=a,b,c,d,equal_weights
        opt.zero_grad(set_to_none=True)
        flag,end=net(xx,cc)
        cls=(nn.functional.binary_cross_entropy_with_logits(flag,yy,reduction='none')*ww).sum()
        kk=1-yy
        pos=((((end-tt)/3).square().mean(1))*kk).sum()/kk.sum()
        loss=cls+pos
        loss.backward()
        nn.utils.clip_grad_norm_(net.parameters(),5)
        opt.step()
        return loss.detach()
    sync()
    setup_s=time.perf_counter()-setup
    before=[]
    errors=[]
    stop=threading.Event()
    if device=='cuda':
        uid=str(torch.cuda.get_device_properties(0).uuid)
        if not uid.startswith('GPU-'):uid='GPU-'+uid
        worker=threading.Thread(target=gpu_monitor,args=(stop,before,uid,errors),daemon=True)
        worker.start()
    try:
        for _ in range(warmup):step()
        sync()
        if device=='cuda':torch.cuda.reset_peak_memory_stats()
        begin=time.monotonic();cpu0=time.process_time();losses=[]
        for _ in range(steps):losses.append(step())
        sync()
        end=time.monotonic();cpu_s=time.process_time()-cpu0
    finally:
        stop.set()
        if device=='cuda':worker.join(timeout=4)
    loss=torch.stack(losses).cpu()
    assert bool(torch.isfinite(loss).all())
    during=[r for r in before if begin<=r['monotonic_s']<=end]
    def summary(key):
        arr=sorted(r[key] for r in during if r[key] is not None)
        if not arr:return None
        return dict(n=len(arr),min=min(arr),median=statistics.median(arr),
                    p95=arr[(95*len(arr)+99)//100-1],peak=max(arr))
    return dict(mode=mode,device=device,threads=threads,precision='fp32',seed=seed,state_sha256=fingerprint,
        batch=BATCH,warmup=warmup,steps=steps,first_loss=float(loss[0]),last_loss=float(loss[-1]),
        setup_s=setup_s,elapsed_s=end-begin,samples_per_s=BATCH*steps/(end-begin),
        cpu_process_percent_of_one_logical_cpu=100*cpu_s/(end-begin),
        cpu_peak_rss_mib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1024,
        cuda_peak_allocated_mib=torch.cuda.max_memory_allocated()/2**20 if device=='cuda' else None,
        cuda_peak_reserved_mib=torch.cuda.max_memory_reserved()/2**20 if device=='cuda' else None,
        gpu_sampling_target_s=.25 if device=='cuda' else None,
        gpu_sample_count=len(during),gpu_samples=during,gpu_sampling_errors=errors,
        gpu_summary={key:summary(key) for key in ('gpu_pct','memory_busy_pct','used_mib','temperature_c','power_w')},
        gpu_has_at_least_five_samples=len(during)>=5,torch=str(torch.__version__),cuda_build=torch.version.cuda,
        gpu_name=torch.cuda.get_device_name(0) if device=='cuda' else None,weights_saved=False)

def main():
    p=argparse.ArgumentParser()
    p.add_argument('mode',choices=MODES)
    p.add_argument('--execute',action='store_true')
    a=p.parse_args()
    if not a.execute:
        print(json.dumps(dict(mode=a.mode,prepared=True,updates=0,batch=BATCH,warmup=WARMUP,steps=STEPS)))
        return
    print(json.dumps(run(a.mode),allow_nan=False))

if __name__=='__main__':main()
