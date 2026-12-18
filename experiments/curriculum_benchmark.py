# SPDX-FileCopyrightText: 2026 ljm-233
# SPDX-License-Identifier: AGPL-3.0-only
"""Timed copies only. Explicit --execute is required; never saves weights."""
import argparse
import hashlib
import math
import os
import platform
import json
import resource
import statistics
import sys
import subprocess
import threading
import time

_MODULE_STARTED = time.monotonic()

import torch
from torch import nn
from experiments.curriculum_model import CurriculumModel, render
from scripts.measure_training import _usage_fields

MODES={'cpu1':('cpu',1),'cpu4':('cpu',4),'gpu_resident':('cuda',4),'cpu_gpu':('cuda',4)}
WARMUP=30
STEPS=200
BATCH=16
seed=1218
SAMPLE_WAIT_S=0.25
COVERAGE_MIN_POINTS=5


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


GPU_FIELDS = {
    'utilization.gpu': 'gpu_pct',
    'utilization.memory': 'memory_busy_pct',
    'memory.used': 'used_mib',
    'memory.total': 'total_mib',
    'temperature.gpu': 'temperature_c',
    'power.draw': 'power_w',
}


def _nvidia_smi(uid, fields):
    raw = subprocess.check_output(
        ['nvidia-smi', '-i', uid, '--query-gpu='+','.join(fields), '--format=csv,noheader,nounits'],
        text=True, timeout=3, stderr=subprocess.DEVNULL,
    ).strip()
    cells = [cell.strip() for cell in raw.split(',')]
    if len(cells) != len(fields):
        raise ValueError('unexpected nvidia-smi columns')
    return cells


def _optional_number(value):
    try:
        num = float(value)
    except (TypeError, ValueError):
        return None
    return num if math.isfinite(num) and num >= 0 else None


def gpu_monitor(stop, rows, uid, errors):
    while not stop.is_set():
        sample_start = time.monotonic()
        try:
            values = _nvidia_smi(uid, GPU_FIELDS)
            sample_end = time.monotonic()
            rows.append({'sample_start_s':sample_start, 'sample_end_s':sample_end,
                         **dict(zip(GPU_FIELDS.values(),map(_optional_number, values)))})
        except (OSError, ValueError, subprocess.SubprocessError) as err:
            # Do not put complete subprocess arguments (including device UUID) in reports.
            errors.append(type(err).__name__)
        stop.wait(SAMPLE_WAIT_S)


def _telemetry_summary(samples, elapsed_s, *, min_points=COVERAGE_MIN_POINTS):
    result={}
    for field in GPU_FIELDS.values():
        arr=sorted(v for r in samples if (v:=_optional_number(r.get(field))) is not None)
        result[field]=dict(valid_samples=len(arr), total_samples=len(samples),
            samples_per_second=len(arr)/elapsed_s if elapsed_s > 0 else None,
            enough_samples_for_descriptive_stats=len(arr)>=min_points,
            min=arr[0] if arr else None, median=statistics.median(arr) if arr else None,
            p95=arr[(95*len(arr)+99)//100-1] if arr else None,
            sampled_max=arr[-1] if arr else None)
    return result


def _peak_rss_mib(usage=None, system=None):
    if usage is None:
        usage=resource.getrusage(resource.RUSAGE_SELF)
    size=_usage_fields(usage, sys.platform if system is None else system)['peak_rss_bytes']
    return size / 2**20 if size is not None else None


def _host_hardware():
    cpu=platform.processor() or None
    if not cpu and sys.platform=='linux':
        try:
            with open('/proc/cpuinfo', encoding='utf-8') as handle:
                for line in handle:
                    key, _, value = line.partition(':')
                    if key.strip() == 'model name':
                        cpu=value.strip() or None
                        break
        except OSError:
            pass
    affinity=getattr(os,'sched_getaffinity',None)
    try:
        active=len(affinity(0)) if affinity else None
    except OSError:
        active=None
    return dict(os=platform.system(),machine=platform.machine(),cpu_model=cpu,
                system_logical_cpus=os.cpu_count(),affinity_logical_cpus=active,
                python=platform.python_version())


def _gpu_hardware(device):
    if device!='cuda':
        return None, None
    p=torch.cuda.get_device_properties(0)
    raw_uuid=getattr(p,'uuid',None)
    uid=str(raw_uuid) if raw_uuid else None
    if uid is not None and not uid.startswith('GPU-'):uid='GPU-'+uid
    meta=dict(name=p.name, compute_capability=[p.major,p.minor], multiprocessors=p.multi_processor_count,
              reported_total_vram_mib=p.total_memory/2**20, driver_version=None)
    return uid,meta


def _gpu_driver_version(uid):
    if uid is None:
        return None
    try:
        value, = _nvidia_smi(uid, ('driver_version',))
        return value if value and value not in ('N/A','[N/A]','[Not Supported]') else None
    except (OSError, ValueError, subprocess.SubprocessError):
        return None


def run(mode, *, warmup=WARMUP, steps=STEPS):
    if warmup <= 0 or steps <= 0:
        raise ValueError("positive warmup and steps required")
    started=time.monotonic()
    device,threads=MODES[mode]
    torch.manual_seed(seed)
    torch.set_num_threads(threads)
    torch.set_num_interop_threads(1)
    if device=='cuda':
        if not torch.cuda.is_available():
            raise RuntimeError('CUDA unavailable; no CPU fallback')
        if torch.cuda.device_count()!=1:
            raise RuntimeError('Select exactly one visible CUDA device before benchmarking')
        torch.set_float32_matmul_precision('highest')
        torch.backends.cudnn.allow_tf32=False
        torch.backends.cudnn.benchmark=False
    net=CurriculumModel('large')
    fingerprint=hashlib.sha256(b''.join(bytes(p.detach().cpu().contiguous().view(torch.uint8).flatten().tolist()) for p in net.parameters())).hexdigest()
    # Cold phases start before device and data setup; all CUDA timing boundaries synchronize.
    sync=torch.cuda.synchronize if device=='cuda' else lambda:None
    net=net.to(device)
    uid,gpu=_gpu_hardware(device)
    sync()
    model_ready=time.monotonic()
    make=load_inputs()
    rendered=time.monotonic()
    batch=tuple(v.to(device) for v in make()) if mode!='cpu_gpu' else None
    if batch is not None:
        a,b,c,d=batch
        known=c==0
        equal_weights=torch.where(known,0.5/known.sum(),0.5/(~known).sum())
    else:
        yy=make()[2]
        counts={k:int((yy==k).sum()) for k in (0.,1.)}
    sync()
    data_ready=time.monotonic()
    opt=torch.optim.AdamW(net.parameters(),lr=.002,weight_decay=.01)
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
    setup_done=time.monotonic()
    before=[]
    errors=[]
    stop=threading.Event()
    worker=None
    if uid is not None:
        worker=threading.Thread(target=gpu_monitor,args=(stop,before,uid,errors),daemon=True)
        worker.start()
    elif device=='cuda':
        errors.append('DeviceUuidUnavailable')
    try:
        warm_start=time.monotonic()
        for _ in range(warmup):step()
        sync()
        warm_done=time.monotonic()
        if device=='cuda':torch.cuda.reset_peak_memory_stats()
        begin=time.monotonic();cpu0=time.process_time();losses=[]
        for _ in range(steps):losses.append(step())
        sync()
        end=time.monotonic();cpu_s=time.process_time()-cpu0
        allocated=torch.cuda.max_memory_allocated()/2**20 if device=='cuda' else None
        reserved=torch.cuda.max_memory_reserved()/2**20 if device=='cuda' else None
    finally:
        stop.set()
        if worker is not None:worker.join(timeout=4)
    loss=torch.stack(losses).cpu()
    assert bool(torch.isfinite(loss).all())
    during = [r for r in before if begin <= r['sample_start_s'] <= r['sample_end_s'] <= end]
    elapsed=end-begin
    # Query driver metadata outside timed windows. Device-level NVML values include unrelated work.
    if gpu is not None:
        gpu['driver_version']=_gpu_driver_version(uid)
    hardware=dict(host=_host_hardware(),gpu=gpu)
    completed=time.monotonic()
    relative=[{'start_offset_s':r['sample_start_s']-begin,
               'end_offset_s':r['sample_end_s']-begin,
               **{k:r[k] for k in GPU_FIELDS.values()}} for r in during]
    return dict(report_schema=2, workload='public_synthetic_cached_batch', mode=mode, device=device,
        threads=threads,precision='fp32',seed=seed,state_sha256=fingerprint,hardware=hardware,
        batch=BATCH,warmup=warmup,steps=steps,first_loss=float(loss[0]),last_loss=float(loss[-1]),
        model_and_device_setup_s=model_ready-started, raster_generation_s=rendered-model_ready,
        initial_batch_and_transfer_s=data_ready-rendered, setup_s=setup_done-started,
        warmup_elapsed_s=warm_done-warm_start, elapsed_s=elapsed,
        run_wall_s=completed-started, samples_per_s=BATCH*steps/elapsed,
        cpu_process_percent_of_one_logical_cpu=100*cpu_s/elapsed,
        cpu_peak_rss_mib=_peak_rss_mib(),
        cuda_peak_allocated_mib=allocated,cuda_peak_reserved_mib=reserved,
        gpu_sample_wait_s=SAMPLE_WAIT_S if device=='cuda' else None,
        gpu_sample_count=len(during),gpu_samples=relative,gpu_sampling_errors=errors,
        gpu_device_sample_summary=_telemetry_summary(during,elapsed) if device=='cuda' else None,
        torch=str(torch.__version__),cuda_build=torch.version.cuda,
        gpu_name=gpu['name'] if gpu else None,weights_saved=False)


def main():
    p=argparse.ArgumentParser()
    p.add_argument('mode',choices=MODES)
    p.add_argument('--execute',action='store_true')
    a=p.parse_args()
    if not a.execute:
        print(json.dumps(dict(mode=a.mode,prepared=True,updates=0,batch=BATCH,warmup=WARMUP,steps=STEPS)))
        return
    try:
        result=run(a.mode)
    except RuntimeError as exc:
        p.exit(1, f'curriculum_benchmark: {exc}\n')
    result['cli_module_wall_s']=time.monotonic()-_MODULE_STARTED
    print(json.dumps(result,allow_nan=False))

if __name__=='__main__':main()
