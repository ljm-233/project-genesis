# SPDX-FileCopyrightText: 2026 ljm-233
# SPDX-License-Identifier: AGPL-3.0-only
"""V7.2.3 staged protocol. Public self-test is default; formal stages are opt-in."""
import argparse
from hashlib import sha256
import json
from pathlib import Path
import subprocess
import sys
from time import perf_counter

import torch

from experiments import motion_v2_data as base
from experiments import motion_v2_train as engine
from experiments import motion_v7164_fast as fast
from experiments import motion_v723_data as data
from experiments import motion_v723_score as score
from experiments import motion_v723_train as train
from experiments import two_frame_motion as v1
from experiments.motion_v2_data import BATCH, SEEDS, require, schedule_hash
from experiments.motion_v716_data import NOISE_SCALE

REPO = Path(__file__).resolve().parents[1]
VERSION = "genesis-motion-v7.2.3"
BASE = "0eaaba41996dfb8cee36d3084d28fa5ed32af170"
TARGET_BRANCH = "experiment/motion-v7-2-2"
V722_SUMMARY_SHA = "2032db62d49cf47a5955c0f00b1fad096b504b15c9bbe2256a8423256dfd81d5"
STAGE_SPLITS = dict(train="train", calibrate="calibration", score="evaluation")


def protocol():
    head = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=REPO,
                                   text=True).strip()
    status = subprocess.check_output(["git", "status", "--porcelain"], cwd=REPO,
                                     text=True)
    cfg = dict(
        version=VERSION,
        base=BASE,
        target_branch=TARGET_BRANCH,
        commit=head,
        worktree_clean=not status.strip(),
        v722_summary_sha256=V722_SUMMARY_SHA,
        sources={},
        epochs=train.EPOCHS,
        half_epochs=train.HALF_EPOCHS,
        batch=BATCH,
        seeds=list(train.SEEDS),
        arms=list(train.ARMS),
        arm_orders=list(train.ARM_ORDERS),
        horizon=data.HORIZON,
        history_frames=6,
        steps_per_arm=train.EPOCHS*(data.SIZES["train"]*200//BATCH),
        half_steps=train.HALF_EPOCHS*(data.SIZES["train"]*200//BATCH),
        budget={arm: train.budget(arm) for arm in train.ARMS},
        weights=train.WEIGHTS,
        learning_rate=engine.LR,
        weight_decay=engine.DECAY,
        gradient_clip=engine.CLIP,
        ema=engine.EMA,
        lambda_align=train.LAMBDA,
        diag_steps=list(train.DIAG_STEPS),
        noise_scale=NOISE_SCALE,
        noise_rule=("B/C/D receive one [0,0.06) positive last-frame noise per window "
                    "in each adjacent pair of second-half epochs; pair shared; A never noisy"),
        aux_rule=("C/D second half: 0.10 * masked mean MSE between online noisy H0 L "
                  "and stop-gradient EMA teacher H0 L; C teacher clean last frame, "
                  "D teacher same noisy last frame; fixed batch denominator 16"),
        anchors_m=[list(a) for a in data.ANCHORS],
        conditions=list(score.MAIN_CONDITIONS + score.EXPLORATORY_CONDITIONS),
        rules=score.RULES,
        checklist=list(score.CHECKLIST),
        readout="template_energy",
    )
    modules = (data, train, score, engine, train.f6, train.f6.v1, train.f6.v6,
               train.base716, train.f6.v1.SpatialWorldModel, v1, fast)
    for module in modules:
        cfg["sources"][getattr(module, "__name__", type(module).__name__)] = (
            v1.digest(Path(module.__file__)) if hasattr(module, "__file__") else
            v1.digest(REPO / (train.f6.v1.SpatialWorldModel.__module__.replace(".", "/")+".py")))
    cfg["sources"]["motion_v723_run"] = v1.digest(Path(__file__))
    closure = sorted(REPO.glob("experiments/*.py"))
    extra = REPO/"tests"/"test_shared_visual_v723.py"
    if extra.is_file():
        closure.append(extra)
    cfg["source_files"] = {
        path.relative_to(REPO).as_posix(): v1.digest(path)
        for path in closure}
    return json.loads(json.dumps(cfg, allow_nan=False))


def _tensor_digest_update(digest, tensor):
    raw = tensor.detach().cpu().contiguous().reshape(-1).view(torch.uint8).reshape(-1)
    step = 1 << 20
    for start in range(0, raw.numel(), step):
        digest.update(bytes(raw[start:start+step].tolist()))


def _tensor_sha256(tensor):
    digest = sha256()
    _tensor_digest_update(digest, tensor)
    return digest.hexdigest()


def _train_noisy_digest(paths, seed, device):
    """Digest the exact second-half noisy student frames on the training device."""
    x = train.bank(paths)
    digest = sha256()
    masks = train.noise_masks(seed, len(x))
    order = base.schedule(seed, len(x), train.EPOCHS)[train.HALF_EPOCHS:]
    for local_i, epoch in enumerate(order):
        epoch_noise = masks[local_i]
        bank_noise = train.noise_bank(seed, train.HALF_EPOCHS+local_i, len(x)//2)
        for ids in epoch.split(BATCH):
            selected = epoch_noise[ids]
            if not bool(selected.any()):
                continue
            clean = x[ids].to(device)
            selected_dev = selected.to(device)
            changed = torch.where(
                selected_dev[:, None, None, None],
                train.base716._camera(
                    clean[:, 5],
                    bank_noise[ids//2].to(device)*train.NOISE_SCALE),
                clean[:, 5])
            _tensor_digest_update(digest, changed[selected_dev])
    return digest.hexdigest()


def _train_variant_info(paths, device):
    per_seed = {str(seed): _train_noisy_digest(paths, seed, device)
                for seed in train.SEEDS}
    digest = sha256()
    digest.update(data.hashes(paths)["training"].encode())
    for seed in train.SEEDS:
        digest.update(per_seed[str(seed)].encode())
    return digest.hexdigest(), per_seed


def _train_variant_digest(paths, device):
    return _train_variant_info(paths, device)[0]


def _evaluation_variant_digest(eval_ids):
    pairs = data.pairs_for(eval_ids)
    base_case = score.make_base(pairs, score.RULES["main_noise_seed"])
    digest = sha256()
    digest.update(data.hashes(pairs)["eval_history"].encode())
    for kind, scale, seed in (
            ("clear", 0., None),
            ("positive", score.RULES["noise_scale"], base_case["noise_seed"]),
            ("constant", score.RULES["exploratory_constant"], None),
            ("positive", score.RULES["noise_scale"], score.RULES["exploratory_noise_seed"])):
        observed, _ = score.observed_history(base_case, kind, scale, seed)
        _tensor_digest_update(digest, observed[:, 5])
    return digest.hexdigest()


def variant_digest(split, paths, groups=None, device="cpu"):
    if split == "train":
        return _train_variant_digest(paths, device)
    if split == "calibration":
        return data.ordered_hash(p[3:10] for p in paths)
    if split == "evaluation":
        return _evaluation_variant_digest(groups["evaluation"])
    raise ValueError("unknown split")


def _write_lock(path, obj):
    v1.save(path, obj)
    path.chmod(0o400)
    return v1.digest(path)


def _read_lock(path, pin):
    require(path.is_file() and not path.is_symlink() and v1.digest(path) == pin,
            f"{path.name} SHA mismatch")
    return json.loads(path.read_text())


def _write_pin(path, digest):
    target = path.with_name(path.name.removesuffix(".sha256")+".json")
    with path.open("x") as handle:
        handle.write(f"{digest}  {target.name}\n")
    path.chmod(0o400)


def _claim(root, stage, plan_pin):
    locks = root/"locks"
    locks.mkdir(exist_ok=True)
    path = locks/f"{stage}.lock"
    payload = dict(stage=stage, plan_pin=plan_pin, one_time=True)
    with path.open("x") as handle:
        handle.write(json.dumps(payload, indent=2)+"\n")
    path.chmod(0o400)
    return path


def preflight(device):
    env = fast.configure_fast(device, cpu_threads=1, batch_size=BATCH)
    checks = train.preflight(device)
    boundaries = score.synthetic_boundary_checks()
    require(all(value for key, value in boundaries.items() if key != "checklist_count"),
            "public boundary checks failed")
    require(boundaries["checklist_count"] == 19, "checklist count")
    return dict(environment=env, checks=checks, synthetic_boundaries=boundaries,
                archive_reads=0, optimizer_updates=0)


def self_test():
    env = preflight("cpu")
    audit = data.audit()
    sample = list(data.family(*data.ANCHORS[0]))[:16]
    x = train.bank(sample)
    require(x.shape == (16, 11, 1, 64, 64), "sample training shape")
    base_case = score.make_base(data.parity_paths()["main"], score.RULES["main_noise_seed"])
    require(base_case["clean"].shape == (24, 6, 1, 64, 64), "sample eval shape")
    return dict(environment=env["environment"], checks=env["checks"],
                synthetic_boundaries=env["synthetic_boundaries"], audit=audit,
                synthetic_shapes=dict(train=list(x.shape),
                                      eval=list(base_case["clean"].shape)),
                archive_reads=0, optimizer_updates=0, formal_split_drawn=False)


def prepare(root, env):
    require(isinstance(root, Path) and not root.exists() and not root.is_symlink()
            and root.parent.is_dir() and not root.resolve().is_relative_to(REPO),
            "use a new private directory outside the repository")
    require(env["device"] in ("cpu", "cuda"), "bad device")
    # Create the fresh archive early so any later failure preserves the site
    # and prevents an automatic redraw or overwrite.
    root.mkdir(mode=0o700)
    (root/"locks").mkdir(mode=0o700)
    checks = preflight(env["device"])
    groups = data.draw_groups()
    data.validate_groups(groups)
    cfg = protocol()
    require(cfg.get("worktree_clean", True),
            "prepare requires a clean committed worktree")
    audit = data.audit()
    paths = {split: data.paths_for(ids) for split, ids in groups.items()}
    hashes = {split: data.hashes(items) for split, items in paths.items()}
    variants = {}
    train_noisy = {}
    for split, items in paths.items():
        if split == "train":
            variants[split], train_noisy = _train_variant_info(items, env["device"])
        else:
            variants[split] = variant_digest(split, items, groups, env["device"])
    plan = dict(
        protocol=cfg, environment=env, checks=checks,
        groups=groups, pairs=train.locks(), audit=audit,
        frame_sha256=hashes, variant_sha256=variants,
        train_noisy_sha256=train_noisy,
        split_locks={
            split: dict(
                families=groups[split], frame_sha256=hashes[split],
                history_sha256=dict(
                    train_history=hashes[split]["train_history"],
                    eval_history=hashes[split]["eval_history"]),
                variant_sha256=variants[split])
            for split in groups
        },
    )
    pin = _write_lock(root/"plan.json", plan)
    _write_pin(root/"plan.sha256", pin)
    return dict(plan_pin=pin, groups=groups, lock=str(root/"plan.sha256"))


PREPARED_AT = "c581de051b421d59fa80523d926574e7323b2114"
PREPARED_FILES = {
    "experiments/motion_v723_run.py": "97e94ac6f91ab9c7ab0540d503620ab8b3aa967dbe1bc1dc5dd4ae552a1bde52",
    "tests/test_shared_visual_v723.py": "6396f6f163c3acd6d0cb036c030bf7ed15a7c5e90ad306acbdeb4d39231ef7ae",
}


def _original_protocol(cfg):
    return dict(cfg, commit=PREPARED_AT,
                sources=dict(cfg["sources"], motion_v723_run=PREPARED_FILES[
                    "experiments/motion_v723_run.py"]),
                source_files={**cfg["source_files"], **PREPARED_FILES})


def _rebind(plan, cfg):
    require(cfg["worktree_clean"] and cfg["commit"] != PREPARED_AT
            and set(PREPARED_FILES) <= cfg["source_files"].keys()
            and plan["protocol"] == _original_protocol(cfg),
            "unapproved source or protocol change")
    return dict(plan, protocol=cfg)


def bind_existing(root, pin, commit):
    """Bridge only the untouched pre-training archive. Never draw a split."""
    require(root.is_dir() and not root.is_symlink()
            and (root/"locks").is_dir() and not (root/"locks").is_symlink()
            and not any((root/"locks").iterdir())
            and {p.name for p in root.iterdir()} == {"plan.json", "plan.sha256", "locks"},
            "expected an untouched prepare directory")
    original = _read_lock(root/"plan.json", pin)
    receipt = root/"plan.sha256"
    require(not receipt.is_symlink() and receipt.read_text() == f"{pin}  plan.json\n",
            "original receipt mismatch")
    cfg = protocol()
    ancestry = subprocess.check_output(
        ["git", "rev-list", "--parents", "-n", "1", "HEAD"], cwd=REPO, text=True)
    require(cfg["commit"] == commit and ancestry.split() == [commit, PREPARED_AT],
            "expected the audited single repair commit")
    plan = _rebind(original, cfg)
    _validate_plan(plan)
    require(plan["environment"] == fast.configure_fast("cuda", cpu_threads=1, batch_size=BATCH),
            "original CUDA environment required")
    link = dict(original_plan_pin=pin, protocol=cfg)
    digest = _write_lock(root/"binding.json", link)
    _write_pin(root/"binding.sha256", digest)
    require(read_plan(root, digest) == plan, "binding readback failed")
    return dict(original_plan_pin=pin, plan_pin=digest, commit=commit,
                optimizer_updates=0, formal_split_drawn=False)


def read_plan(root, pin):
    require(root.is_dir() and not root.is_symlink(), "invalid archive root")
    cfg = protocol()
    if (root/"binding.json").exists() or (root/"binding.sha256").exists():
        link = _read_lock(root/"binding.json", pin)
        require(link["protocol"] == cfg, "binding protocol changed")
        plan = _rebind(_read_lock(root/"plan.json", link["original_plan_pin"]), cfg)
    else:
        plan = _read_lock(root/"plan.json", pin)
        require(plan["protocol"] == cfg, "source, commit or protocol changed")
    return _validate_plan(plan)


def _expected_updates(plan):
    return sum(plan["protocol"]["budget"][arm]["steps"] for _, arm in train.runs())


def _validate_plan(plan):
    require(plan["environment"]["torch"] == str(torch.__version__), "PyTorch changed")
    data.validate_groups(plan["groups"])
    for split, lock in plan.get("split_locks", {}).items():
        require(lock["families"] == plan["groups"][split]
                and lock["frame_sha256"] == plan["frame_sha256"][split]
                and lock["variant_sha256"] == plan["variant_sha256"][split],
                "split lock mismatch")
    return plan


def validate_runs(runs, plan):
    require([(r["seed"], r["arm"]) for r in runs] == train.runs(),
            "missing or reordered run")
    midpoints = {}
    noisy_digests = {}
    for r in runs:
        seed, arm = r["seed"], r["arm"]
        lock = plan["pairs"][str(seed)]
        require(r["init"] == lock["init"] and r["order"] == lock["order"]
                and r["noise"] == lock["noise"], "unpaired run")
        require(r["midpoint"] == midpoints.setdefault(seed, r["midpoint"]),
                "arm midpoint mismatch")
        require(set(r["midpoint"]) == {"online", "ema", "optimizer"},
                "midpoint inventory")
        require([p["weights"] for p in r["phases"]] == train.WEIGHTS
                and all(p["steps"] == plan["protocol"]["half_steps"] for p in r["phases"]),
                "wrong stage budget")
        expected = plan["protocol"]["budget"][arm]
        require(r["steps"] == expected["steps"]
                and r["windows"] == expected["windows"]
                and r["noisy_windows"] == expected["noisy_windows"]
                and r["noise_pair_maps"] == expected["noise_pair_maps"],
                "wrong arm budget")
        require(r["phases"][0]["steps"] == plan["protocol"]["half_steps"]
                and r["phases"][1]["steps"] == plan["protocol"]["half_steps"]
                and r["phases"][0]["noise_windows"] == 0
                and r["phases"][1]["noise_windows"] == expected["noisy_windows"],
                "wrong phase budget")
        require(len(r["phases"][0]["main_loss_steps"]) == plan["protocol"]["half_steps"]
                and len(r["phases"][1]["main_loss_steps"]) == plan["protocol"]["half_steps"],
                "missing per-step main losses")
        require(r["phases"][1]["aux_online_images"] == expected["aux_online_images"]
                and r["phases"][1]["aux_teacher_images"] == expected["aux_teacher_images"]
                and r["phases"][1]["aux_weighted_images"] == expected["aux_weighted_images"]
                and r["phases"][0]["aux_online_images"] == 0
                and r["phases"][0]["aux_teacher_images"] == 0
                and r["phases"][0]["aux_weighted_images"] == 0,
                "wrong auxiliary budget")
        require(r["phases"][1]["noisy_student_input_rows"]
                == expected["noisy_windows"],
                "wrong noisy student input rows")
        for phase in r["phases"]:
            require(len(phase["gradient_diagnostics"])
                    == (0 if phase is r["phases"][0] else len(train.DIAG_STEPS)),
                    "diagnostic steps missing")
            if phase is r["phases"][1]:
                require([d["step"] for d in phase["gradient_diagnostics"]]
                        == list(train.DIAG_STEPS), "diagnostic step order")
                for diag in phase["gradient_diagnostics"]:
                    require(diag["aux_defined"] == (arm in ("C", "D")),
                            "aux diagnostic arm mismatch")
        if arm in ("B", "C", "D"):
            digest = r["noisy_student_input_sha256"]
            expected_digest = plan["train_noisy_sha256"][str(seed)]
            require(digest is not None and digest == expected_digest,
                    "student input digest does not match plan")
            require(digest == noisy_digests.setdefault(seed, digest),
                    "student input digest mismatch")
        else:
            require(r["noisy_student_input_sha256"] is None, "A got noisy input digest")


def train_all(root, pin, env, public_test=False):
    require(env["device"] == "cuda" or public_test,
            "formal training requires CUDA FP32")
    plan = read_plan(root, pin)
    require(plan["environment"] == env, "training environment changed")
    _claim(root, "train", pin)
    paths = data.checked(plan, "train")
    x = train.bank(paths)
    dest = root/"train"
    dest.mkdir()
    start = perf_counter()
    runs = []
    midpoints = {}
    for seed, arm in train.runs():
        path = dest/f"{seed}-{arm}.pt"
        order = base.schedule(seed, len(x), train.EPOCHS)
        r = train.fit(x, seed, arm, order, env["device"], path,
                      plan["pairs"][str(seed)],
                      paired_midpoint=midpoints.get(seed))
        midpoints[seed] = r["midpoint"]
        runs.append(r)
        v1.save(dest/f"{seed}-{arm}.json", r)
        print(f"{seed} {arm} complete: {r['steps']} updates", file=sys.stderr, flush=True)
    validate_runs(runs, plan)
    training_updates = sum(r["steps"] for r in runs)
    frozen = dict(plan_pin=pin, runs=runs, optimizer_updates=training_updates,
                  checkpoints={f"{r['seed']}-{r['arm']}.pt": r["weights"] for r in runs},
                  wall_s=perf_counter()-start)
    fpin = _write_lock(root/"frozen.json", frozen)
    _write_pin(root/"frozen.sha256", fpin)
    return dict(frozen_pin=fpin, runs=len(runs), wall_s=frozen["wall_s"])


def _model_from_file(path):
    model = train.f6.v1.SpatialWorldModel()
    state = torch.load(path, map_location="cpu", weights_only=True)
    model.load_state_dict(state)
    return model.eval().requires_grad_(False)


def _verify_weights_probes(root, frozen, calibration):
    require(set(frozen["checkpoints"]) == {f"{s}-{a}.pt" for s, a in train.runs()},
            "checkpoint inventory")
    require(set(calibration["probes"]) == set(frozen["checkpoints"]), "probe inventory")
    for name in sorted(frozen["checkpoints"]):
        wpath = root/"train"/name
        ppath = root/"probes"/name
        require(wpath.is_file() and not wpath.is_symlink()
                and v1.digest(wpath) == frozen["checkpoints"][name],
                "changed checkpoint "+name)
        require(ppath.is_file() and not ppath.is_symlink()
                and v1.digest(ppath) == calibration["probes"][name],
                "changed probe "+name)


def calibrate_all(root, pin, frozen_pin, public_test=False):
    env = fast.configure_fast("cpu", cpu_threads=1, batch_size=score.RULES["batch"])
    plan = read_plan(root, pin)
    frozen = _read_lock(root/"frozen.json", frozen_pin)
    require(frozen["plan_pin"] == pin, "frozen lock belongs to another plan")
    expected_updates = _expected_updates(plan)
    require(frozen["optimizer_updates"] == expected_updates,
            "wrong training update count")
    expected_names = {f"{s}-{a}.pt" for s, a in train.runs()}
    require(set(frozen["checkpoints"]) == expected_names, "checkpoint inventory")
    for name, digest in frozen["checkpoints"].items():
        path = root/"train"/name
        require(path.is_file() and not path.is_symlink()
                and v1.digest(path) == digest, "changed checkpoint "+name)
    _claim(root, "calibrate", pin)
    paths = data.checked(plan, "calibration")
    require(data.ordered_hash(p[3:10] for p in paths)
            == plan["variant_sha256"]["calibration"],
            "calibration variant digest changed")
    dest = root/"probes"
    dest.mkdir()
    probes = {}
    start = perf_counter()
    for seed, arm in train.runs():
        name = f"{seed}-{arm}.pt"
        model = _model_from_file(root/"train"/name)
        probe = score.calibrate(model, paths)
        probe_path = dest/name
        with probe_path.open("xb") as stream:
            torch.save(probe, stream)
        probes[name] = v1.digest(probe_path)
    calibration = dict(plan_pin=pin, frozen_pin=frozen_pin, probes=probes,
                       environment=env, calibration_optimizer_updates=0,
                       wall_s=perf_counter()-start)
    cpin = _write_lock(root/"calibration.json", calibration)
    _write_pin(root/"calibration.sha256", cpin)
    return dict(calibration_pin=cpin, probes=len(probes), wall_s=calibration["wall_s"])


def _load_model_probe(root, name, device):
    model = _model_from_file(root/"train"/name).to(device)
    probe = tuple(p.detach().to(device) for p in
                  torch.load(root/"probes"/name, map_location="cpu", weights_only=True))
    return model, probe


def _compare_arrays(cpu, cuda):
    xy_c = cpu["xy"]
    xy_g = cuda["xy"]
    valid_c = cpu["valid"]
    valid_g = cuda["valid"]
    discrete = (torch.equal(valid_c, valid_g)
                and torch.equal(cpu["hits"], cuda["hits"])
                and all(torch.equal(cpu["reject"][k], cuda["reject"][k])
                        for k in score.REJECT_KEYS))
    both = valid_c & valid_g
    if bool(both.any()):
        err = (xy_c[both]-xy_g[both]).abs().max().item()
    else:
        err = 0.
    require(bool(torch.isfinite(torch.tensor(err))), "nonfinite parity error")
    double_c = cpu["hits"][::2] & cpu["hits"][1::2]
    double_g = cuda["hits"][::2] & cuda["hits"][1::2]
    discrete = discrete and err == 0.0 and torch.equal(double_c, double_g)
    return dict(discrete_equal=bool(discrete), coord_equal=err == 0.0, coord_max_abs_error=float(err),
                valid_equal=bool(torch.equal(valid_c, valid_g)),
                hits_equal=bool(torch.equal(cpu["hits"], cuda["hits"])),
                double_equal=bool(torch.equal(double_c, double_g)),
                reject_equal=bool(all(torch.equal(cpu["reject"][k], cuda["reject"][k])
                                      for k in score.REJECT_KEYS)))


def _parity_summary(base_case, arrays):
    summary = score.summarize_condition(base_case, arrays)
    return summary


def parity_all(root, pin, frozen_pin, calibration_pin, device="cuda", public_test=False):
    plan = read_plan(root, pin)
    frozen = _read_lock(root/"frozen.json", frozen_pin)
    calibration = _read_lock(root/"calibration.json", calibration_pin)
    require(frozen["plan_pin"] == pin and calibration["plan_pin"] == pin
            and calibration["frozen_pin"] == frozen_pin, "lock chain broken")
    require(frozen["optimizer_updates"] == _expected_updates(plan), "wrong training update count")
    _verify_weights_probes(root, frozen, calibration)
    if device == "cpu":
        require(public_test, "CPU parity is allowed only in explicit public_test mode")
    else:
        require(device == "cuda", "bad parity device")
    _claim(root, "parity", pin)
    parity = data.parity_paths()
    bases = {
        "main": score.make_base(parity["main"], score.RULES["main_noise_seed"]),
        "tail": score.make_base(parity["tail"], score.RULES["main_noise_seed"]),
    }
    names = [f"{s}-{a}.pt" for s, a in train.runs()]
    cpu_env = fast.configure_fast("cpu", cpu_threads=1, batch_size=score.RULES["batch"])
    cpu_results = {}
    cpu_main_summaries = {}
    cpu_tail_summaries = {}
    cpu_start = perf_counter()
    for name in names:
        model, probe = _load_model_probe(root, name, "cpu")
        entry = {}
        for part, base_case in bases.items():
            batch_size = (score.RULES["parity_tail_batch"] if part == "tail"
                          else score.RULES["parity_batch"])
            entry[part] = score.evaluate_parity_fixture(
                model, probe, base_case["paths"], "cpu", batch_size)
        cpu_results[name] = entry
        cpu_main_summaries[name] = {
            condition: _parity_summary(bases["main"], entry["main"][condition])
            for condition in ("clear", "noisy")}
        cpu_tail_summaries[name] = {
            condition: _parity_summary(bases["tail"], entry["tail"][condition])
            for condition in ("clear", "noisy")}
        del model, probe
    cpu_wall = perf_counter()-cpu_start
    if device == "cuda":
        cuda_env = fast.configure_fast(device, cpu_threads=6,
                                       batch_size=score.RULES["parity_batch"])
    else:
        cuda_env = fast.configure_fast("cpu", cpu_threads=6,
                                       batch_size=score.RULES["parity_batch"])
    overall = dict(discrete_equal=True, cuda_repeat_equal=True,
                   protection_equal=True, max_coord_abs_error=0.,
                   models={}, synthetic_boundaries=score.synthetic_boundary_checks())
    require(all(value for key, value in overall["synthetic_boundaries"].items()
                if key != "checklist_count"), "synthetic boundary failed")
    cuda_main_summaries = {}
    cuda_tail_summaries = {}
    cuda_start = perf_counter()
    for name in names:
        model, probe = _load_model_probe(root, name, device)
        entry = {}
        main_pass1 = None
        tail_pass1 = None
        for part, base_case in bases.items():
            batch_size = (score.RULES["parity_tail_batch"] if part == "tail"
                          else score.RULES["parity_batch"])
            pass1 = score.evaluate_parity_fixture(
                model, probe, base_case["paths"], device, batch_size)
            pass2 = score.evaluate_parity_fixture(
                model, probe, base_case["paths"], device, batch_size)
            if part == "main":
                main_pass1 = pass1
            if part == "tail":
                tail_pass1 = pass1
            cpu = cpu_results[name][part]
            entry[part] = {}
            for condition in ("clear", "noisy"):
                compare = _compare_arrays(cpu[condition], pass1[condition])
                repeat = _compare_arrays(pass1[condition], pass2[condition])
                require(compare["discrete_equal"], "CPU/CUDA discrete mismatch")
                require(repeat["discrete_equal"] and repeat["coord_max_abs_error"] == 0.,
                        "CUDA repeat mismatch")
                overall["discrete_equal"] = overall["discrete_equal"] and compare["discrete_equal"]
                overall["cuda_repeat_equal"] = (overall["cuda_repeat_equal"]
                                                and repeat["discrete_equal"]
                                                and repeat["coord_max_abs_error"] == 0.)
                overall["max_coord_abs_error"] = max(
                    overall["max_coord_abs_error"], compare["coord_max_abs_error"])
                entry[part][condition] = dict(cpu_cuda=compare, cuda_repeat=repeat)
        cuda_main_summaries[name] = {
            condition: _parity_summary(bases["main"], main_pass1[condition])
            for condition in ("clear", "noisy")}
        cuda_tail_summaries[name] = {
            condition: _parity_summary(bases["tail"], tail_pass1[condition])
            for condition in ("clear", "noisy")}
        overall["models"][name] = entry
        del model, probe
    cuda_wall = perf_counter()-cuda_start
    # Compare the 19 C/A, B/A, D/A protection tables and C/B, C/D extra gates
    # computed from single-thread CPU versus CUDA fixture outputs before evaluation.
    groups = {}
    for seed in sorted({s for s, _ in train.runs()}):
        arms = [f"{seed}-{arm}.pt" for arm in train.ARMS]
        if not all(name in cpu_main_summaries and name in cuda_main_summaries
                   for name in arms):
            continue
        cpu_arms = {arm: cpu_main_summaries[f"{seed}-{arm}.pt"]
                    for arm in train.ARMS}
        cuda_arms = {arm: cuda_main_summaries[f"{seed}-{arm}.pt"]
                     for arm in train.ARMS}
        row = {}
        for candidate, reference in (("C", "A"), ("B", "A"), ("D", "A")):
            cpu_checks = score._protection_checks(cpu_arms[candidate], cpu_arms[reference])
            cuda_checks = score._protection_checks(cuda_arms[candidate], cuda_arms[reference])
            equal = cpu_checks == cuda_checks
            overall["protection_equal"] = overall["protection_equal"] and equal
            row[f"{candidate}_vs_{reference}"] = dict(equal=bool(equal),
                                                      cpu=cpu_checks, cuda=cuda_checks)
        for reference in ("B", "D"):
            cpu_extra = score._extra_gate(cpu_arms["C"], cpu_arms[reference])
            cuda_extra = score._extra_gate(cuda_arms["C"], cuda_arms[reference])
            equal = cpu_extra == cuda_extra
            overall["protection_equal"] = overall["protection_equal"] and equal
            row[f"C_vs_{reference}_extra"] = dict(equal=bool(equal),
                                                   cpu=cpu_extra, cuda=cuda_extra)
        groups[str(seed)] = row
    require(set(groups) == {str(s) for s in sorted({s for s, _ in train.runs()})},
            "parity seed inventory")
    overall["protection_groups"] = groups
    tail_groups = {}
    for seed in sorted({s for s, _ in train.runs()}):
        arms = [f"{seed}-{arm}.pt" for arm in train.ARMS]
        if not all(name in cpu_tail_summaries and name in cuda_tail_summaries
                   for name in arms):
            continue
        cpu_arms = {arm: cpu_tail_summaries[f"{seed}-{arm}.pt"]
                    for arm in train.ARMS}
        cuda_arms = {arm: cuda_tail_summaries[f"{seed}-{arm}.pt"]
                     for arm in train.ARMS}
        row = {}
        for candidate, reference in (("C", "A"), ("B", "A"), ("D", "A")):
            cpu_checks = score._protection_checks(cpu_arms[candidate], cpu_arms[reference])
            cuda_checks = score._protection_checks(cuda_arms[candidate], cuda_arms[reference])
            equal = cpu_checks == cuda_checks
            overall["protection_equal"] = overall["protection_equal"] and equal
            row[f"{candidate}_vs_{reference}"] = dict(equal=bool(equal),
                                                      cpu=cpu_checks, cuda=cuda_checks)
        for reference in ("B", "D"):
            cpu_extra = score._extra_gate(cpu_arms["C"], cpu_arms[reference])
            cuda_extra = score._extra_gate(cuda_arms["C"], cuda_arms[reference])
            equal = cpu_extra == cuda_extra
            overall["protection_equal"] = overall["protection_equal"] and equal
            row[f"C_vs_{reference}_extra"] = dict(equal=bool(equal),
                                                   cpu=cpu_extra, cuda=cuda_extra)
        tail_groups[str(seed)] = row
    require(set(tail_groups) == {str(s) for s in sorted({s for s, _ in train.runs()})},
            "parity tail seed inventory")
    overall["protection_tail_groups"] = tail_groups
    require(overall["discrete_equal"] and overall["cuda_repeat_equal"]
            and overall["protection_equal"], "parity failed")
    parity_doc = dict(
        plan_pin=pin, frozen_pin=frozen_pin, calibration_pin=calibration_pin,
        cpu_environment=cpu_env, device_environment=cuda_env,
        cpu_wall_s=cpu_wall, device_wall_s=cuda_wall,
        fixture=dict(center_m=list(parity["center"]), main_paths=len(parity["main"]),
                     tail_paths=len(parity["tail"]),
                     main_pairs=parity["main_pairs"], tail_pairs=parity["tail_pairs"]),
        overall=overall, ok=True,
    )
    ppin = _write_lock(root/"parity.json", parity_doc)
    _write_pin(root/"parity.sha256", ppin)
    return dict(parity_pin=ppin, ok=True,
                max_coord_abs_error=overall["max_coord_abs_error"],
                cpu_wall_s=cpu_wall, device_wall_s=cuda_wall)


def score_all(root, pin, frozen_pin, calibration_pin, parity_pin,
              device="cuda", public_test=False):
    require(device == "cuda" or (device == "cpu" and public_test),
            "formal scoring requires CUDA FP32")
    if device == "cuda":
        env = fast.configure_fast("cuda", cpu_threads=6, batch_size=score.RULES["batch"])
    else:
        env = fast.configure_fast("cpu", cpu_threads=6, batch_size=score.RULES["batch"])
    plan = read_plan(root, pin)
    frozen = _read_lock(root/"frozen.json", frozen_pin)
    calibration = _read_lock(root/"calibration.json", calibration_pin)
    parity = _read_lock(root/"parity.json", parity_pin)
    require(frozen["plan_pin"] == pin and calibration["plan_pin"] == pin
            and calibration["frozen_pin"] == frozen_pin
            and parity["plan_pin"] == pin and parity["frozen_pin"] == frozen_pin
            and parity["calibration_pin"] == calibration_pin,
            "lock chain broken")
    require(parity.get("ok") is True, "parity did not pass")
    _verify_weights_probes(root, frozen, calibration)
    require(frozen["optimizer_updates"] == _expected_updates(plan), "wrong training update count")
    _claim(root, "score", pin)
    evaluation_ids = plan["groups"]["evaluation"]
    paths = data.checked(plan, "evaluation")
    pairs = data.pairs_for(evaluation_ids)
    require(set(map(tuple, pairs)) == set(map(tuple, paths)),
            "evaluation pair inventory")
    require(_evaluation_variant_digest(evaluation_ids)
            == plan["variant_sha256"]["evaluation"],
            "evaluation variant digest changed")
    base_case = score.make_base(pairs, score.RULES["main_noise_seed"])
    runs = []
    start = perf_counter()
    for seed in SEEDS:
        arms = {}
        for arm in train.ARMS:
            name = f"{seed}-{arm}.pt"
            model, probe = _load_model_probe(root, name, device)
            arms[arm] = score.evaluate_model(
                model, probe, base_case, device, score.RULES["batch"],
                include_exploratory=True, include_mechanism=True,
                return_arrays=True)
            del model, probe
        transitions = score.relative_transitions(base_case, arms)
        comparison = score.compare_seed(seed, arms)
        comparison["hit_transitions"] = transitions
        shrinkage = score.shrinkage_report(arms)
        for arm in train.ARMS:
            arms[arm].pop("_arrays", None)
        runs.append(dict(seed=seed, arms=arms, comparison=comparison,
                         shrinkage=shrinkage))
        print(f"scored seed {seed}", file=sys.stderr, flush=True)
    ordered = sorted(runs, key=lambda r: r["seed"])
    verdict = score.verdict([r["comparison"] for r in ordered])
    checklist = dict(
        rules=score.RULES, items=list(score.CHECKLIST),
        per_seed={str(r["seed"]): dict(
            main_checks=r["comparison"]["main_checks"],
            protection_tables=r["comparison"]["protection_tables"],
            readout_ok=r["comparison"]["readout_ok"],
            supports=r["comparison"]["supports"],
            extra_gates=r["comparison"]["extra_gates"],
            clean_teacher_support=r["comparison"]["clean_teacher_support"],
            h8=r["comparison"]["h8"],
            hit_transitions=r["comparison"]["hit_transitions"],
            shrinkage=r["shrinkage"],
        ) for r in ordered},
        verdict=verdict,
        h8_separate_report=True,
    )
    training_cost = dict(
        total_wall_s=frozen["wall_s"],
        by_arm={arm: sum(r["fit_wall_s"] for r in frozen["runs"]
                         if r["arm"] == arm) for arm in train.ARMS},
        runs=[dict(seed=r["seed"], arm=r["arm"], steps=r["steps"],
                   windows=r["windows"], noisy_windows=r["noisy_windows"],
                   aux_online_images=r["aux_online_images"],
                   aux_teacher_images=r["aux_teacher_images"],
                   aux_weighted_images=r["aux_weighted_images"],
                   fit_wall_s=r["fit_wall_s"],
                   phase_wall_s=[p["wall_s"] for p in r["phases"]],
                   cuda_event_s=[p["cuda_event_s"] for p in r["phases"]],
                   windows_per_s=[p["windows_per_s"] for p in r["phases"]],
                   target_frames_per_s=[p["target_frames_per_s"] for p in r["phases"]],
                   main_loss_mean=[
                       sum(p["main_loss_steps"])/len(p["main_loss_steps"])
                       for p in r["phases"]],
                   aux_unweighted_mean=[p["aux_unweighted_mean"] for p in r["phases"]],
                   aux_weighted_mean=[p["aux_weighted_mean"] for p in r["phases"]],
                   peak_allocated_bytes=r["peak_allocated_bytes"],
                   peak_reserved_bytes=r["peak_reserved_bytes"])
              for r in frozen["runs"]],
    )
    dest = root/"score"
    dest.mkdir()
    summary = dict(
        version=VERSION, commit=plan["protocol"]["commit"], base=BASE,
        v722_summary_sha256=V722_SUMMARY_SHA,
        plan_pin=pin, frozen_pin=frozen_pin, calibration_pin=calibration_pin,
        parity_pin=parity_pin,
        rules=score.RULES, checks=plan["checks"], audit=plan["audit"],
        training_cost=training_cost,
        checkpoint_sha256=frozen["checkpoints"],
        probe_sha256=calibration["probes"],
        training_environment=plan["environment"],
        calibration_environment=calibration.get("environment"),
        parity_environment=parity.get("device_environment"),
        scoring_environment=env,
        training_optimizer_updates=frozen["optimizer_updates"],
        scoring_optimizer_updates=0,
        runs=ordered, comparison_checklist=checklist, verdict=verdict,
        score_wall_s=perf_counter()-start, exit_code=0,
    )
    summary_pin = _write_lock(dest/"summary.json", summary)
    checklist_pin = _write_lock(dest/"checklist.json", checklist)
    _write_pin(dest/"summary.sha256", summary_pin)
    _write_pin(dest/"checklist.sha256", checklist_pin)
    manifest = dict(plan_pin=pin, frozen_pin=frozen_pin,
                    calibration_pin=calibration_pin, parity_pin=parity_pin,
                    files={"summary.json": summary_pin,
                           "checklist.json": checklist_pin})
    manifest_pin = _write_lock(dest/"manifest.json", manifest)
    _write_pin(dest/"manifest.sha256", manifest_pin)
    return dict(summary_pin=summary_pin, checklist_pin=checklist_pin,
                manifest_pin=manifest_pin, verdict=verdict, exit_code=0)


def verify_all(root, pin, frozen_pin, calibration_pin, parity_pin, manifest_pin):
    plan = read_plan(root, pin)
    frozen = _read_lock(root/"frozen.json", frozen_pin)
    calibration = _read_lock(root/"calibration.json", calibration_pin)
    parity = _read_lock(root/"parity.json", parity_pin)
    manifest = _read_lock(root/"score"/"manifest.json", manifest_pin)
    require(frozen["plan_pin"] == pin and calibration["plan_pin"] == pin
            and calibration["frozen_pin"] == frozen_pin
            and parity["plan_pin"] == pin and parity["frozen_pin"] == frozen_pin
            and parity["calibration_pin"] == calibration_pin
            and parity.get("ok") is True
            and parity["overall"]["discrete_equal"]
            and parity["overall"]["cuda_repeat_equal"]
            and parity["overall"]["protection_equal"], "lock chain broken")
    require(manifest["plan_pin"] == pin and manifest["frozen_pin"] == frozen_pin
            and manifest["calibration_pin"] == calibration_pin
            and manifest["parity_pin"] == parity_pin, "manifest chain broken")
    expected_updates = _expected_updates(plan)
    require(frozen["optimizer_updates"] == expected_updates,
            "wrong training updates")
    _verify_weights_probes(root, frozen, calibration)
    summary_pin = manifest["files"]["summary.json"]
    checklist_pin = manifest["files"]["checklist.json"]
    summary = _read_lock(root/"score"/"summary.json", summary_pin)
    checklist = _read_lock(root/"score"/"checklist.json", checklist_pin)
    require(summary["plan_pin"] == pin and summary["frozen_pin"] == frozen_pin
            and summary["calibration_pin"] == calibration_pin
            and summary["parity_pin"] == parity_pin
            and summary["scoring_optimizer_updates"] == 0
            and summary["training_optimizer_updates"] == expected_updates
            and summary.get("checkpoint_sha256") == frozen["checkpoints"]
            and summary.get("probe_sha256") == calibration["probes"],
            "summary chain broken")
    require(summary["version"] == plan["protocol"].get("version", VERSION),
            "summary version mismatch")
    require(summary["base"] == plan["protocol"].get("base", BASE),
            "summary base mismatch")
    require(summary["commit"] == plan["protocol"]["commit"],
            "summary commit mismatch")
    rules_json = json.loads(json.dumps(score.RULES))
    items_json = json.loads(json.dumps(list(score.CHECKLIST)))
    require(summary["rules"] == rules_json and checklist["rules"] == rules_json,
            "rules mismatch")
    require(checklist["items"] == items_json, "checklist items mismatch")
    rows = summary["runs"]
    require([r["seed"] for r in rows] == list(SEEDS), "summary seed order")
    recomputed = []
    for row in rows:
        seed = row["seed"]
        require(set(row["arms"]) == set(("A", "B", "C", "D")),
                "summary arm inventory")
        checks = score.compare_seed(seed, row["arms"])
        stored = checklist["per_seed"][str(seed)]
        for key in ("main_checks", "protection_tables", "readout_ok",
                    "supports", "extra_gates", "clean_teacher_support", "h8"):
            require(stored[key] == checks[key], f"checklist {key} mismatch")
        require(row["comparison"]["hit_transitions"]
                == stored["hit_transitions"], "transition report mismatch")
        recomputed.append(checks)
    require(score.verdict(recomputed) == summary["verdict"]
            == checklist["verdict"], "verdict mismatch")
    _claim(root, "verify", pin)
    verification = dict(
        plan_pin=pin, frozen_pin=frozen_pin, calibration_pin=calibration_pin,
        parity_pin=parity_pin, manifest_pin=manifest_pin,
        summary_pin=summary_pin, checklist_pin=checklist_pin,
        verified=True, optimizer_updates=0, scoring_optimizer_updates=0,
        verdict=summary["verdict"],
    )
    vpin = _write_lock(root/"verification.json", verification)
    _write_pin(root/"verification.sha256", vpin)
    return dict(verification_pin=vpin, verified=True,
                verdict=summary["verdict"], optimizer_updates=0)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    stages = parser.add_subparsers(dest="stage")
    stages.add_parser("self-test")
    pre = stages.add_parser("preflight", allow_abbrev=False)
    pre.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    prep = stages.add_parser("prepare", allow_abbrev=False)
    prep.add_argument("--root", type=Path, required=True)
    prep.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    bind = stages.add_parser("bind", allow_abbrev=False)
    bind.add_argument("--root", type=Path, required=True)
    bind.add_argument("--pin", required=True)
    bind.add_argument("--commit", required=True)
    tr = stages.add_parser("train", allow_abbrev=False)
    tr.add_argument("--root", type=Path, required=True)
    tr.add_argument("--pin", required=True)
    tr.add_argument("--device", choices=("cuda",), default="cuda")
    tr.add_argument("--execute-training", required=True, action="store_true")
    cal = stages.add_parser("calibrate", allow_abbrev=False)
    cal.add_argument("--root", type=Path, required=True)
    cal.add_argument("--pin", required=True)
    cal.add_argument("--frozen-pin", required=True)
    cal.add_argument("--execute-calibration", required=True, action="store_true")
    par = stages.add_parser("parity", allow_abbrev=False)
    par.add_argument("--root", type=Path, required=True)
    par.add_argument("--pin", required=True)
    par.add_argument("--frozen-pin", required=True)
    par.add_argument("--calibration-pin", required=True)
    par.add_argument("--device", choices=("cuda",), default="cuda")
    par.add_argument("--execute-parity", required=True, action="store_true")
    sc = stages.add_parser("score", allow_abbrev=False)
    sc.add_argument("--root", type=Path, required=True)
    sc.add_argument("--pin", required=True)
    sc.add_argument("--frozen-pin", required=True)
    sc.add_argument("--calibration-pin", required=True)
    sc.add_argument("--parity-pin", required=True)
    sc.add_argument("--device", choices=("cuda",), default="cuda")
    sc.add_argument("--execute-evaluation", required=True, action="store_true")
    ver = stages.add_parser("verify", allow_abbrev=False)
    ver.add_argument("--root", type=Path, required=True)
    ver.add_argument("--pin", required=True)
    ver.add_argument("--frozen-pin", required=True)
    ver.add_argument("--calibration-pin", required=True)
    ver.add_argument("--parity-pin", required=True)
    ver.add_argument("--manifest-pin", required=True)
    args = parser.parse_args(argv)
    if args.stage == "preflight":
        print(json.dumps(preflight(args.device), allow_nan=False))
    elif args.stage == "prepare":
        env = fast.configure_fast(args.device, cpu_threads=1, batch_size=BATCH)
        print(json.dumps(prepare(args.root, env), allow_nan=False))
    elif args.stage == "bind":
        print(json.dumps(bind_existing(args.root, args.pin, args.commit), allow_nan=False))
    elif args.stage == "train":
        env = fast.configure_fast(args.device, cpu_threads=1, batch_size=BATCH)
        print(json.dumps(train_all(args.root, args.pin, env), allow_nan=False))
    elif args.stage == "calibrate":
        print(json.dumps(calibrate_all(args.root, args.pin, args.frozen_pin),
                         allow_nan=False))
    elif args.stage == "parity":
        require(args.execute_parity, "--execute-parity required")
        print(json.dumps(parity_all(args.root, args.pin, args.frozen_pin,
                                    args.calibration_pin, args.device,
                                    False), allow_nan=False))
    elif args.stage == "score":
        require(args.execute_evaluation, "--execute-evaluation required")
        print(json.dumps(score_all(args.root, args.pin, args.frozen_pin,
                                   args.calibration_pin, args.parity_pin,
                                   args.device, False), allow_nan=False))
    elif args.stage == "verify":
        print(json.dumps(verify_all(args.root, args.pin, args.frozen_pin,
                                    args.calibration_pin, args.parity_pin,
                                    args.manifest_pin), allow_nan=False))
    else:
        print(json.dumps(self_test(), allow_nan=False))


if __name__ == "__main__":
    main()
