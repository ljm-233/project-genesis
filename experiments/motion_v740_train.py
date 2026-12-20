# SPDX-FileCopyrightText: 2026 ljm-233
# SPDX-License-Identifier: AGPL-3.0-only
"""V7.4.0 three-arm training: warmup H1 then A/B/C eight-step supervision."""
from hashlib import sha256
import math
from time import perf_counter

import torch
from torch.nn import functional as F

from experiments import motion_v2_train as base_train
from experiments import motion_v3_train as v3
from experiments import motion_v61_train as f6
from experiments import motion_v740_data as data
from experiments import two_frame_motion as v1
from experiments.motion_v2_data import require, schedule, schedule_hash
from experiments.train_curriculum import initialization_sha

VERSION = data.VERSION
ARMS = ("A", "B", "C")
SEEDS = data.SEEDS
ORDERS = {
    1: ("A", "B", "C"),
    2: ("B", "C", "A"),
    3: ("C", "A", "B"),
    4: ("A", "C", "B"),
    5: ("C", "B", "A"),
}
BATCH = 16
WINDOWS = 800
EPOCHS = 40
WARMUP_EPOCHS = 20
MAIN_EPOCHS = 20
WARMUP_UPDATES = 1000
TOTAL_UPDATES = 2000
LR = 0.001
DECAY = 0.01
CLIP = 5.0
EMA = 0.99
F_WEIGHTS = (0.8, 0.05, 0.05, 0.05, 0.05)
TAIL_WEIGHT = 0.01
LOG_STEPS = (1001, 1501, 2000)
TARGET_FRAMES = {"A": 96000, "B": 144000, "C": 144000}


def runs():
    return [(seed, arm) for seed in SEEDS for arm in ORDERS[seed]]


def configure(device, cpu_threads=6):
    workspace = None
    if device == "cuda":
        from experiments.train_curriculum import configure_deterministic_cuda
        workspace = configure_deterministic_cuda()
        require(torch.cuda.is_available(), "CUDA unavailable; no CPU fallback")
        torch.set_float32_matmul_precision("highest")
        torch.backends.cudnn.allow_tf32 = False
        if hasattr(torch.backends.cuda.matmul, "allow_tf32"):
            torch.backends.cuda.matmul.allow_tf32 = False
    torch.set_num_threads(int(cpu_threads))
    torch.use_deterministic_algorithms(True)
    info = dict(
        device=device, torch=str(torch.__version__), precision="fp32",
        deterministic=True, tf32=False, amp=False,
        cpu_threads=int(cpu_threads), cublas=workspace,
    )
    if device == "cuda":
        try:
            import subprocess
            driver = subprocess.check_output(
                ["nvidia-smi", "--query-gpu=driver_version",
                 "--format=csv,noheader"],
                text=True, timeout=5).splitlines()[0]
        except (OSError, IndexError, subprocess.SubprocessError):
            driver = None
        info.update(gpu=torch.cuda.get_device_name(),
                    cuda=torch.version.cuda,
                    cudnn=torch.backends.cudnn.version(), driver=driver)
    return info


def set_cpu_reference():
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    return 1


def restore_cpu_threads(threads=6):
    torch.set_num_threads(int(threads))
    torch.use_deterministic_algorithms(True)
    require(torch.get_num_threads() == int(threads), "CPU thread restore failed")
    return torch.get_num_threads()


def fresh(seed):
    return base_train.fresh(seed)


def _zero_memory(model, reference):
    return reference.new_zeros((reference.shape[0], model.hidden_channels,
                                model.FEATURE_SIDE, model.FEATURE_SIDE))


def rollout(model, history, horizon=8, cut=None):
    """Native-equivalent rollout exposing lists; cut in {None,'both','z','memory'}."""
    require(history.ndim == 5 and history.shape[2:] == (1, 64, 64)
            and history.shape[1] == data.HISTORY, "rollout history shape")
    require(cut in (None, "both", "z", "memory"), "bad cut")
    require(1 <= horizon <= model.MAX_HORIZON, "rollout horizon")
    model._validate_tensor(history, "history")
    model._validate_range(history, "history")
    batch = history.shape[0]
    observations = model._encode(history.reshape(batch * history.shape[1], 1, 64, 64))
    observations = observations.reshape(batch, history.shape[1],
                                        model.latent_channels,
                                        model.FEATURE_SIDE, model.FEATURE_SIDE)
    memory = history.new_zeros((batch, model.hidden_channels,
                                model.FEATURE_SIDE, model.FEATURE_SIDE))
    for j in range(history.shape[1] - 1):
        memory = model._update(observations[:, j], memory, None)
    current = observations[:, -1]
    preds, deltas, states = [], [], []
    for h in range(1, horizon + 1):
        memory = model._update(current, memory, None)
        delta = model.predict_delta(memory)
        current = current + delta
        preds.append(current)
        deltas.append(delta)
        states.append(memory)
        if h == 5 and cut in ("both", "z", "memory"):
            if cut in ("both", "z"):
                current = current.detach()
            if cut in ("both", "memory"):
                memory = memory.detach()
    return dict(preds=preds, deltas=deltas, states=states)


def _prefix_parts(pred5, target5):
    require(pred5.shape == target5.shape and pred5.ndim == 5,
            "prefix target shape")
    return (pred5 - target5).square().mean((0, 2, 3, 4))


def _tail_parts(pred_tail, target_tail):
    require(len(pred_tail) == 3 and target_tail.shape[1] == 3,
            "tail target shape")
    parts = [((pred_tail[i] - target_tail[:, i]).square().mean())
             for i in range(3)]
    return torch.stack(parts, 0)


def loss_terms(model, obj, batch, arm, phase):
    """Return total/prefix/tail losses and per-step parts.

    batch has 14 frames: six history + H1..H8. H9/H10 never enter.
    Warmup uses motion_v61_train.loss_terms with k=6 and weights [1.].
    """
    require(arm in ARMS and phase in ("warmup", "main"), "bad arm/phase")
    require(batch.ndim == 5 and batch.shape[1] == data.TRAIN_FRAMES
            and batch.shape[2:] == (1, 64, 64), "training batch shape")
    require(obj.variance_weight == 0, "unexpected auxiliary loss")
    if phase == "warmup":
        total, parts, pred = f6.loss_terms(
            model, obj, batch[:, :11].contiguous(), 6, [1.0])
        return dict(loss=total, prefix_loss=total,
                    tail_loss=total.new_zeros(()), parts=parts, pred=pred,
                    prefix_pred=pred, tail_parts=parts.new_zeros((0,)))
    if arm == "A":
        total, parts, pred = f6.loss_terms(
            model, obj, batch[:, :11].contiguous(), 6, list(F_WEIGHTS))
        return dict(loss=total, prefix_loss=total,
                    tail_loss=total.new_zeros(()), parts=parts, pred=pred,
                    prefix_pred=pred, tail_parts=parts.new_zeros((0,)))
    with torch.no_grad():
        target5 = obj.target.encode_frame(
            batch[:, 6:11].contiguous().flatten(0, 1)).unflatten(
                0, (len(batch), 5))
        target3 = obj.target.encode_frame(
            batch[:, 11:14].contiguous().flatten(0, 1)).unflatten(
                0, (len(batch), 3))
    trace = rollout(model, batch[:, :6].contiguous(), horizon=8,
                    cut="both" if arm == "C" else None)
    preds = trace["preds"]
    pred5 = torch.stack(preds[:5], 1)
    parts5 = _prefix_parts(pred5, target5)
    prefix_loss = v3.combine(parts5, F_WEIGHTS)
    # Keep tail computation on original nodes, not a synthetic stack edge.
    tail_parts = torch.stack([
        (preds[j] - target3[:, j - 5]).square().mean()
        for j in (5, 6, 7)], 0)
    tail_loss = TAIL_WEIGHT * (tail_parts[0] + tail_parts[1] + tail_parts[2])
    total = prefix_loss + tail_loss
    parts = torch.cat((parts5.detach(), tail_parts.detach()), 0)
    return dict(loss=total, prefix_loss=prefix_loss, tail_loss=tail_loss,
                parts=parts, pred=pred5, prefix_pred=pred5,
                tail_parts=tail_parts, trace=trace)


def _hash_update(digest, obj):
    if torch.is_tensor(obj):
        t = obj.detach().cpu().contiguous()
        dtype = str(t.dtype).encode()
        import json
        shape = json.dumps(list(t.shape)).encode()
        digest.update(len(dtype).to_bytes(4, "big"))
        digest.update(dtype)
        digest.update(len(shape).to_bytes(4, "big"))
        digest.update(shape)
        digest.update(bytes(t.reshape(-1).view(torch.uint8).tolist()))
    elif isinstance(obj, dict):
        items = sorted((str(k), v) for k, v in obj.items())
        digest.update(len(items).to_bytes(4, "big"))
        for key, value in items:
            kb = key.encode()
            digest.update(len(kb).to_bytes(4, "big"))
            digest.update(kb)
            _hash_update(digest, value)
    elif isinstance(obj, (list, tuple)):
        digest.update(len(obj).to_bytes(4, "big"))
        for value in obj:
            _hash_update(digest, value)
    else:
        import json
        encoded = json.dumps(obj, sort_keys=True,
                             allow_nan=False).encode()
        digest.update(len(encoded).to_bytes(4, "big"))
        digest.update(encoded)


def optimizer_sha(optimizer):
    digest = sha256()
    _hash_update(digest, optimizer.state_dict())
    return digest.hexdigest()


def _grad_norm(grads):
    total = 0.0
    for g in grads:
        if g is not None:
            total += float(g.detach().double().square().sum())
    return math.sqrt(total)


def _grad_dot_cos(g1, g2, n1, n2):
    if n1 == 0.0 or n2 == 0.0:
        return None
    dot = 0.0
    for a, b in zip(g1, g2, strict=True):
        if a is not None and b is not None:
            dot += float((a.detach().double() * b.detach().double()).sum())
    if not math.isfinite(dot):
        raise ValueError("nonfinite gradient dot")
    return dot / (n1 * n2)


def gradient_log(model, out, step):
    """Use autograd.grad only; never writes .grad. Null ratio/cos counted."""
    require("tail_loss" in out and "prefix_loss" in out, "missing losses")
    if any(p.grad is not None for p in model.parameters()):
        raise ValueError("gradient log requires empty .grad")
    params = [p for p in model.parameters() if p.requires_grad]
    prefix = out["prefix_loss"]
    tail = out["tail_loss"]
    gp = torch.autograd.grad(prefix, params, retain_graph=True,
                             allow_unused=True)
    gt = torch.autograd.grad(tail, params, retain_graph=True,
                             allow_unused=True)
    npre = _grad_norm(gp)
    ntail = _grad_norm(gt)
    ratio = ntail / npre if npre != 0.0 else None
    cosine = _grad_dot_cos(gp, gt, npre, ntail)
    return dict(
        step=int(step),
        prefix_norm=npre, tail_norm=ntail,
        ratio=ratio, cosine=cosine,
        null_ratio=ratio is None, null_cos=cosine is None,
        prefix_loss=float(out["prefix_loss"].detach().item()),
        tail_loss=float(out["tail_loss"].detach().item()),
        parts=[float(v) for v in out["parts"].detach().cpu().tolist()],
    )


def train_step(model, obj, opt, batch, arm, phase, device, log=False,
               step=None):
    require(batch.ndim == 5 and batch.shape[1] == data.TRAIN_FRAMES,
            "train step batch")
    batch = batch.to(device)
    opt.zero_grad(set_to_none=True)
    out = loss_terms(model, obj, batch, arm, phase)
    loss = out["loss"]
    require(torch.isfinite(loss), "nonfinite training loss")
    entry = None
    if log:
        require(step is not None, "logging step required")
        entry = gradient_log(model, out, step)
    loss.backward()
    total_norm = float(torch.nn.utils.clip_grad_norm_(
        model.parameters(), CLIP, error_if_nonfinite=True).detach().item())
    clipped = total_norm > CLIP
    opt.step()
    obj.update_target(model)
    require(all(torch.isfinite(p).all() for p in model.parameters()),
            "nonfinite online weights")
    require(all(torch.isfinite(p).all() for p in obj.target.parameters()),
            "nonfinite EMA weights")
    return dict(loss=float(loss.detach().item()),
                out=out, log=entry, total_norm=total_norm,
                clipped=clipped)


def run_phase(model, obj, opt, x, epochs, arm, phase, device,
              start_step=0, gradient_logging=True):
    require(phase in ("warmup", "main"), "phase")
    if device == "cuda":
        start_event, end_event = (torch.cuda.Event(enable_timing=True)
                                  for _ in range(2))
        torch.cuda.synchronize()
        start_event.record()
    t0 = perf_counter()
    steps = 0
    clipped = 0
    logs = []
    null_ratio = 0
    null_cos = 0
    last_loss = None
    target_mult = 1 if phase == "warmup" else (5 if arm == "A" else 8)
    for epoch in epochs:
        for ids in epoch.split(BATCH):
            batch = x[ids].to(device)
            global_step = start_step + steps + 1
            record = (gradient_logging and phase == "main"
                      and arm in ("B", "C") and global_step in LOG_STEPS)
            result = train_step(model, obj, opt, batch, arm, phase,
                                device, log=record, step=global_step)
            if result["clipped"]:
                clipped += 1
            if result["log"] is not None:
                logs.append(result["log"])
                null_ratio += int(result["log"]["null_ratio"])
                null_cos += int(result["log"]["null_cos"])
            last_loss = result["loss"]
            steps += 1
    if device == "cuda":
        end_event.record()
        torch.cuda.synchronize()
    wall = perf_counter() - t0
    windows = steps * BATCH
    targets = windows * target_mult
    return dict(
        phase=phase, arm=arm, steps=steps, windows=windows,
        target_frames=targets, last_loss=last_loss,
        wall_s=wall,
        cuda_event_s=(start_event.elapsed_time(end_event) / 1000.0
                      if device == "cuda" else None),
        windows_per_s=windows / wall if wall > 0 else None,
        target_frames_per_s=targets / wall if wall > 0 else None,
        clip_count=clipped, clip_frequency=clipped / steps if steps else None,
        gradient_logs=logs,
        null_ratio_count=null_ratio, null_cos_count=null_cos,
    )


def fit(x, seed, arm, order, device, path, expected=None,
        gradient_logging=True):
    require(arm in ARMS and seed in SEEDS and order == ORDERS[seed],
            "wrong arm seed or order")
    require(x.ndim == 5 and x.shape[1:] == (data.TRAIN_FRAMES, 1, 64, 64)
            and len(x) == WINDOWS, "training window inventory")
    if device == "cuda":
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()
    t0 = perf_counter()
    model = fresh(seed)
    init = initialization_sha(model)
    seq_hash = schedule_hash(order_epochs := schedule(seed, WINDOWS, EPOCHS))
    require(len(order_epochs) == EPOCHS, "epoch schedule length")
    if expected is not None:
        require(expected.get("init") == init, "initialization hash mismatch")
        require(expected.get("order") == seq_hash, "schedule hash mismatch")
    model.to(device)
    obj = v1.VisualObjective(model, ema_decay=EMA).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=DECAY)
    warm = run_phase(model, obj, opt, x, order_epochs[:WARMUP_EPOCHS],
                     arm, "warmup", device, start_step=0,
                     gradient_logging=False)
    midpoint = dict(online=initialization_sha(model),
                    ema=initialization_sha(obj.target),
                    optimizer=optimizer_sha(opt))
    if expected is not None and expected.get("midpoint") is not None:
        require(midpoint == expected["midpoint"], "midpoint mismatch")
    require(warm["steps"] == WARMUP_UPDATES, "warmup update budget")
    main = run_phase(model, obj, opt, x, order_epochs[WARMUP_EPOCHS:],
                     arm, "main", device, start_step=WARMUP_UPDATES,
                     gradient_logging=gradient_logging)
    require(main["steps"] == TOTAL_UPDATES - WARMUP_UPDATES,
            "main update budget")
    require(warm["target_frames"] + main["target_frames"]
            == TARGET_FRAMES[arm], "target frame budget")
    require(all(torch.isfinite(p).all() for p in model.parameters()),
            "nonfinite final weights")
    with path.open("xb") as stream:
        torch.save(model.cpu().state_dict(), stream)
    peak_allocated = (int(torch.cuda.max_memory_allocated())
                      if device == "cuda" else None)
    peak_reserved = (int(torch.cuda.max_memory_reserved())
                     if device == "cuda" else None)
    return dict(
        seed=seed, arm=arm, init=init, order=seq_hash,
        order_schedule=list(order), midpoint=midpoint,
        weights=v1.digest(path), windows=warm["windows"] + main["windows"],
        steps=warm["steps"] + main["steps"],
        target_frames=warm["target_frames"] + main["target_frames"],
        phases={"warmup": warm, "main": main},
        gradient_logs=main["gradient_logs"],
        null_ratio_count=main["null_ratio_count"],
        null_cos_count=main["null_cos_count"],
        clip_count=warm["clip_count"] + main["clip_count"],
        clip_frequency=(warm["clip_count"] + main["clip_count"])
        / (warm["steps"] + main["steps"]),
        fit_wall_s=warm["wall_s"] + main["wall_s"],
        arm_wall_s=perf_counter() - t0,
        peak_allocated_bytes=peak_allocated,
        peak_reserved_bytes=peak_reserved,
    )


def _probe_once(model, obj, x, cut):
    goal = obj.target.encode_frame(x[:, 6:].flatten(0, 1)).unflatten(
        0, (len(x), 8)).detach()
    trace = rollout(model, x[:, :6], horizon=8, cut=cut)
    preds = trace["preds"]
    edge = (preds[4], trace["states"][4])
    tail = TAIL_WEIGHT * sum(
        (preds[j] - goal[:, j]).square().mean() for j in (5, 6, 7))
    grads = torch.autograd.grad(
        tail, (*edge, model.predict_delta.weight,
               model.transition.weight),
        allow_unused=True, retain_graph=True)
    predicted = torch.stack(preds, 1)
    return dict(pred=predicted, edge_grads=grads[:2],
                param_grads=grads[2:], tail=tail, trace=trace)


def _gradient_probe_device(device):
    paths = data.parity()[:16]
    x = v1.images(q for p in paths for q in p[:14]).view(16, 14, 1, 64, 64)
    x = x.to(device)
    model = fresh(1).to(device)
    obj = v1.VisualObjective(model, ema_decay=EMA).to(device)
    init_model = initialization_sha(model)
    init_ema = initialization_sha(obj.target)
    require(not any(p.requires_grad for p in obj.target.parameters()),
            "EMA target requires_grad")
    full = _probe_once(model, obj, x, None)
    cut = _probe_once(model, obj, x, "both")
    only_z = _probe_once(model, obj, x, "z")
    only_mem = _probe_once(model, obj, x, "memory")
    # Full and cut values identical; native forward and old F6 prefix match.
    require(torch.equal(full["pred"], cut["pred"]), "cut changed values")
    native = model(x[:, :6], 8, actions=None)
    require(torch.equal(full["pred"], native), "rollout differs from forward")
    old_total, old_parts, old_pred = f6.loss_terms(
        model, obj, x[:, :11], 6, list(F_WEIGHTS))
    require(torch.equal(full["pred"][:, :5], old_pred),
            "first five differ from F6 loss_terms")
    loss_out = loss_terms(model, obj, x, "B", "main")
    require(torch.equal(loss_out["prefix_pred"], old_pred),
            "B prefix prediction differs from A/F6")
    require(torch.equal(loss_out["prefix_loss"], old_total),
            "B prefix loss differs from A/F6")
    # Direct parameter gradients remain in both full and cut tail.
    for name, result in (("full", full), ("cut", cut)):
        for g in result["param_grads"]:
            require(g is not None and bool(torch.isfinite(g).all())
                    and float(g.abs().sum()) > 0,
                    f"{name} tail direct parameter gradient missing")
    for label, result, expect_present in (
            ("full", full, {"z", "memory"}),
            ("cut", cut, set()),
            ("only_z", only_z, {"memory"}),
            ("only_mem", only_mem, {"z", "memory"})):
        gz, gm = result["edge_grads"]
        for g, name in ((gz, "z"), (gm, "memory")):
            if name in expect_present:
                require(g is not None and bool(torch.isfinite(g).all())
                        and float(g.abs().sum()) > 0,
                        f"{label} expected {name} gradient")
            else:
                require(g is None, f"{label} must cut {name} gradient")
    require(only_z["edge_grads"][0] is None
            and only_z["edge_grads"][1] is not None,
            "only-z cut was not caught")
    require(only_mem["edge_grads"][0] is not None,
            "only-memory cut was not caught")
    # C prefix loss still backprops; C tail has no encoder path but direct
    # transition/predict_delta grads still exist.
    out_c = loss_terms(model, obj, x, "C", "main")
    gp = torch.autograd.grad(
        out_c["prefix_loss"], model.parameters(), allow_unused=True,
        retain_graph=True)
    require(any(g is not None and bool(torch.isfinite(g).all())
                and float(g.abs().sum()) > 0 for g in gp),
            "C prefix loss did not backprop")
    gt = torch.autograd.grad(
        out_c["tail_loss"], model.parameters(), allow_unused=True,
        retain_graph=True)
    require(all(g is None or float(g.abs().sum().detach().item()) == 0
                for g in gt[:2]),
            "C tail leaked into encoder parameters")
    require(all(g is not None and bool(torch.isfinite(g).all())
                and float(g.abs().sum()) > 0 for g in gt[2:]),
            "C tail lacks direct shared-parameter gradients")
    # Repeat gradients exactly.
    repeat = _probe_once(model, obj, x, "both")
    for a, b in zip(cut["edge_grads"] + cut["param_grads"],
                    repeat["edge_grads"] + repeat["param_grads"], strict=True):
        if a is None or b is None:
            require(a is None and b is None, "repeat gradient None mismatch")
        else:
            require(torch.equal(a, b), "repeat gradient mismatch")
    # EMA target has no gradient and weights/EMA are untouched by probing.
    require(all(p.grad is None for p in model.parameters()),
            "probe wrote online .grad")
    require(all(p.grad is None for p in obj.target.parameters()),
            "probe wrote EMA .grad")
    require(initialization_sha(model) == init_model
            and initialization_sha(obj.target) == init_ema,
            "probe changed weights or EMA")
    return dict(
        device=device, optimizer_updates=0,
        full_prefix_matches_f6=True, full_matches_native=True,
        cut_values_equal=True, cut_edge_grads_none=True,
        only_z_caught=True, only_memory_caught=True,
        tail_direct_parameter_grads=True,
        c_prefix_backprop=True, c_tail_no_encoder_leak=True,
        ema_no_grad=True, gradients_repeat=True,
        weights_and_ema_unchanged=True,
        parameter_count=sum(p.numel() for p in model.parameters()),
    )


def gradient_probe(device="cpu"):
    if device == "cpu":
        set_cpu_reference()
        return _gradient_probe_device("cpu")
    info = configure(device, cpu_threads=1)
    result = _gradient_probe_device(device)
    return result


def preflight(device="cpu"):
    if device == "cpu":
        set_cpu_reference()
        result = _gradient_probe_device("cpu")
        return dict(environment=configure("cpu", cpu_threads=1),
                    checks=result, cpu_cuda_checked=False,
                    cuda_result=None, optimizer_updates=0)
    configure("cuda", cpu_threads=6)
    set_cpu_reference()
    cpu = _gradient_probe_device("cpu")
    configure("cuda", cpu_threads=6)
    cuda = _gradient_probe_device("cuda")
    environment = configure("cuda", cpu_threads=6)
    return dict(environment=environment,
                checks=dict(cpu=cpu, cuda=cuda),
                cpu_cuda_checked=True,
                optimizer_updates=0)


__all__ = [
    "VERSION", "ARMS", "SEEDS", "ORDERS", "BATCH", "WINDOWS", "EPOCHS",
    "WARMUP_EPOCHS", "MAIN_EPOCHS", "WARMUP_UPDATES", "TOTAL_UPDATES",
    "LR", "DECAY", "CLIP", "EMA", "F_WEIGHTS", "TAIL_WEIGHT", "LOG_STEPS",
    "TARGET_FRAMES", "runs", "configure", "set_cpu_reference",
    "restore_cpu_threads", "fresh", "rollout", "loss_terms", "optimizer_sha",
    "gradient_log", "train_step", "run_phase", "fit", "gradient_probe",
    "preflight",
]
