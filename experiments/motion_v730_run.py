# SPDX-FileCopyrightText: 2026 ljm-233
# SPDX-License-Identifier: AGPL-3.0-only
"""V7.3.0 staged runner: self-test -> preflight -> lock -> diagnose -> verify."""
import argparse
from copy import deepcopy
from hashlib import sha256
import json
from pathlib import Path
import subprocess
from time import perf_counter

import torch

from experiments import motion_v7164_fast as fast
from experiments import motion_v723_data as d723
from experiments import motion_v723_score as old_score
from experiments import motion_v723_train as train723
from experiments import motion_v724 as v724
from experiments import motion_v724_run as v724_run
from experiments import motion_v730 as core
from experiments import two_frame_motion as v1
from experiments.motion_v2_data import require

REPO = Path(__file__).resolve().parents[1]
VERSION = core.VERSION
BASE = core.BASE
TARGET_BRANCH = core.TARGET_BRANCH
CHECKPOINT_NAMES = tuple(f"{seed}-{arm}.pt" for seed in core.SEEDS for arm in core.ARMS)


def _git(*args):
    return subprocess.check_output(["git", *args], cwd=REPO, text=True)


def protocol():
    head = _git("rev-parse", "HEAD").strip()
    status = _git("status", "--porcelain")
    base = core.make_base()
    observations = core.condition_observations(base)
    pair_s, pair_o = core.pairings()
    audit = core.fixture_audit()
    cfg = dict(
        version=VERSION,
        base=BASE,
        target_branch=TARGET_BRANCH,
        commit=head,
        worktree_clean=not status.strip(),
        old_v724=dict(
            version=core.V724_VERSION, commit=core.V724_COMMIT,
            base=core.V724_BASE, summary_sha256=core.V724_SUMMARY_SHA256,
            manifest_sha256=core.V724_MANIFEST_SHA256,
            verification_sha256=core.V724_VERIFICATION_SHA256,
            decision_label=core.V724_DECISION_LABEL,
        ),
        old_v723=dict(
            version=core.V723_VERSION,
        ),
        fixture=dict(
            audit=audit,
            pair_S=[list(p) for p in pair_s],
            pair_O=[list(p) for p in pair_o],
            noise={
                name: dict(stats=item["stats"])
                for name, item in observations.items() if name != "clear"
            },
        ),
        rules=core.RULES,
        seeds=list(core.SEEDS),
        arms=list(core.ARMS),
        conditions=list(core.CONDITIONS),
        branches=list(core.BRANCHES),
        batch=core.BATCH,
        new_tail_batch=core.NEW_TAIL_BATCH,
        old_batch=core.OLD_BATCH,
        old_tail_batch=core.OLD_TAIL_BATCH,
        readout="template_energy",
        sources={},
        source_files={},
    )
    import experiments.motion_v730 as mod_core
    import experiments.motion_v730_run as mod_run
    modules = (mod_core, mod_run, v724, v724_run, d723, old_score, train723, fast, v1)
    for module in modules:
        cfg["sources"][module.__name__] = v1.digest(Path(module.__file__))
    closure = sorted(REPO.glob("experiments/*.py"))
    extra = REPO / "tests" / "test_shared_visual_v730.py"
    if extra.is_file():
        closure.append(extra)
    cfg["source_files"] = {
        path.relative_to(REPO).as_posix(): v1.digest(path)
        for path in closure
    }
    return json.loads(json.dumps(cfg, allow_nan=False))


def _write_lock(path, obj):
    v1.save(path, obj)
    path.chmod(0o400)
    return v1.digest(path)


def _read_lock(path, pin):
    require(path.is_file() and not path.is_symlink() and v1.digest(path) == pin,
            f"{path.name} SHA mismatch")
    return json.loads(path.read_text())


def _write_pin(path, digest):
    target = path.with_name(path.name.removesuffix(".sha256") + ".json")
    with path.open("x") as handle:
        handle.write(f"{digest}  {target.name}\n")
    path.chmod(0o400)


def _claim(root, stage, pin):
    locks = root / "locks"
    require(locks.is_dir() and not locks.is_symlink(), "missing locks directory")
    path = locks / f"{stage}.lock"
    payload = dict(stage=stage, plan_pin=pin, one_time=True)
    try:
        with path.open("x") as handle:
            handle.write(json.dumps(payload, indent=2) + "\n")
    except FileExistsError as exc:
        raise ValueError(f"{stage} stage already claimed") from exc
    path.chmod(0o400)
    return path


def verify_sources(cfg, require_clean=False):
    if require_clean:
        require(cfg.get("worktree_clean") is True,
                "formal stage requires a clean committed worktree")
        require(_git("rev-parse", "HEAD").strip() == cfg["commit"],
                "HEAD changed since protocol lock")
        require(not _git("status", "--porcelain").strip(),
                "worktree is not clean")
    for rel, digest in cfg.get("source_files", {}).items():
        path = REPO / rel
        require(path.is_file() and not path.is_symlink()
                and v1.digest(path) == digest, f"source changed: {rel}")
    for name, digest in cfg.get("sources", {}).items():
        module = __import__(name, fromlist=["__file__"])
        require(v1.digest(Path(module.__file__)) == digest,
                f"module changed: {name}")


def _read_json(path):
    require(path.is_file() and not path.is_symlink(), f"missing {path.name}")
    return json.loads(path.read_text())


def verify_v724_output(root):
    require(isinstance(root, Path) and root.is_dir() and not root.is_symlink(),
            "invalid V7.2.4 output root")
    summary_path = root / "summary.json"
    manifest_path = root / "manifest.json"
    verification_path = root / "verification.json"
    protocol_path = root / "protocol.json"
    require(v1.digest(summary_path) == core.V724_SUMMARY_SHA256,
            "V7.2.4 summary SHA mismatch")
    require(v1.digest(manifest_path) == core.V724_MANIFEST_SHA256,
            "V7.2.4 manifest SHA mismatch")
    require(v1.digest(verification_path) == core.V724_VERIFICATION_SHA256,
            "V7.2.4 verification SHA mismatch")
    summary = _read_json(summary_path)
    manifest = _read_json(manifest_path)
    verification = _read_json(verification_path)
    protocol = _read_json(protocol_path)
    protocol_pin = v1.digest(protocol_path)
    require(manifest.get("version") == core.V724_VERSION
            and manifest.get("protocol_pin") == protocol_pin
            and manifest.get("files") == {
                "summary.json": core.V724_SUMMARY_SHA256,
                "protocol.json": protocol_pin},
            "V7.2.4 manifest chain mismatch")
    require(protocol.get("version") == core.V724_VERSION
            and protocol.get("base") == core.V724_BASE
            and protocol.get("commit") == core.V724_COMMIT,
            "V7.2.4 protocol identity changed")
    require(summary.get("version") == core.V724_VERSION
            and summary.get("base") == core.V724_BASE
            and summary.get("commit") == core.V724_COMMIT
            and summary.get("protocol_pin") == protocol_pin
            and summary.get("old_summary_sha256")
            == protocol.get("old", {}).get("summary_sha256")
            and summary.get("old_binding_pin")
            == protocol.get("old", {}).get("binding_pin")
            and summary.get("old_archive") == protocol.get("old_archive")
            and summary.get("environment") == protocol.get("environment"),
            "V7.2.4 summary/protocol mismatch")
    require(verification.get("version") == core.V724_VERSION
            and verification.get("protocol_pin") == protocol_pin
            and verification.get("manifest_pin") == core.V724_MANIFEST_SHA256
            and verification.get("summary_pin") == core.V724_SUMMARY_SHA256
            and verification.get("verified") is True
            and verification.get("optimizer_updates") == 0
            and verification.get("inference_repeated") is False
            and verification.get("old_archive_reads") == 0
            and verification.get("recomputed_decision") == summary.get("decision"),
            "V7.2.4 verification chain mismatch")
    require(isinstance(summary.get("decision"), dict)
            and summary["decision"].get("label") == core.V724_DECISION_LABEL,
            "V7.2.4 decision changed")
    require(isinstance(protocol.get("old_archive"), dict)
            and set(protocol["old_archive"].get("checkpoint_sha256", {}))
            == set(CHECKPOINT_NAMES)
            and set(protocol["old_archive"].get("probe_sha256", {}))
            == set(CHECKPOINT_NAMES),
            "V7.2.4 old archive digest maps missing")
    return dict(summary=summary, protocol=protocol, manifest=manifest,
                verification=verification, protocol_pin=protocol_pin,
                summary_sha256=core.V724_SUMMARY_SHA256,
                manifest_sha256=core.V724_MANIFEST_SHA256,
                verification_sha256=core.V724_VERIFICATION_SHA256)


def verify_v723_metadata(root, v724_ctx):
    require(isinstance(root, Path) and root.is_dir() and not root.is_symlink(),
            "invalid V7.2.3 archive root")
    protocol = v724_ctx["protocol"]
    olda = protocol["old_archive"]
    oldcfg = protocol["old"]
    summary_path = root / "score" / "summary.json"
    require(v1.digest(summary_path) == olda["summary_sha256"]
            == oldcfg["summary_sha256"], "V7.2.3 summary SHA mismatch")
    summary = _read_json(summary_path)
    binding_path = root / "binding.json"
    require(v1.digest(binding_path) == olda["binding_sha256"]
            == oldcfg["binding_pin"], "V7.2.3 binding SHA mismatch")
    binding = _read_json(binding_path)
    require(binding.get("original_plan_pin") == oldcfg["plan_pin"],
            "V7.2.3 original plan pin mismatch")
    bproto = binding.get("protocol", {})
    require(bproto.get("version") == oldcfg["version"]
            and bproto.get("commit") == oldcfg["commit"]
            and bproto.get("base") == oldcfg["base"],
            "V7.2.3 binding protocol mismatch")
    require(summary.get("plan_pin") == olda["binding_sha256"],
            "V7.2.3 plan/binding pin mismatch")
    require(summary.get("frozen_pin") == olda["frozen_sha256"]
            and summary.get("calibration_pin") == olda["calibration_sha256"],
            "V7.2.3 summary lock pins mismatch")
    frozen_path = root / "frozen.json"
    calibration_path = root / "calibration.json"
    require(v1.digest(frozen_path) == olda["frozen_sha256"],
            "V7.2.3 frozen SHA mismatch")
    require(v1.digest(calibration_path) == olda["calibration_sha256"],
            "V7.2.3 calibration SHA mismatch")
    frozen = _read_json(frozen_path)
    calibration = _read_json(calibration_path)
    require(frozen.get("plan_pin") == olda["binding_sha256"]
            and frozen.get("optimizer_updates") == 40000
            and frozen.get("checkpoints") == olda["checkpoint_sha256"]
            == summary.get("checkpoint_sha256"), "V7.2.3 frozen mismatch")
    require(calibration.get("plan_pin") == olda["binding_sha256"]
            and calibration.get("frozen_pin") == olda["frozen_sha256"]
            and calibration.get("calibration_optimizer_updates") == 0
            and calibration.get("probes") == olda["probe_sha256"]
            == summary.get("probe_sha256"), "V7.2.3 calibration mismatch")
    for name in sorted(CHECKPOINT_NAMES):
        for rel, digest in ((root / "train" / name, olda["checkpoint_sha256"][name]),
                            (root / "probes" / name, olda["probe_sha256"][name])):
            require(rel.is_file() and not rel.is_symlink()
                    and v1.digest(rel) == digest, f"V7.2.3 file changed: {rel}")
    analysis = v724.analyze_old_summary(summary)
    analysis_sha = v724._json_digest(analysis)
    require(analysis_sha == olda["analysis_sha256"],
            "V7.2.3 analysis hash mismatch")
    return dict(
        summary=summary, binding=binding, frozen=frozen, calibration=calibration,
        summary_sha256=olda["summary_sha256"],
        binding_sha256=olda["binding_sha256"],
        plan_pin=oldcfg["plan_pin"],
        frozen_sha256=olda["frozen_sha256"],
        calibration_sha256=olda["calibration_sha256"],
        analysis_sha256=analysis_sha,
        checkpoint_sha256=olda["checkpoint_sha256"],
        probe_sha256=olda["probe_sha256"],
    )


def _load_safe_state(path):
    state = torch.load(path, map_location="cpu", weights_only=True)
    require(isinstance(state, dict) and state, "checkpoint is not a state dict")
    require(all(torch.is_tensor(v) and (not v.is_floating_point()
                                       or bool(torch.isfinite(v).all()))
                for v in state.values()), "nonfinite checkpoint")
    return state


def _load_safe_probe(path):
    probe = torch.load(path, map_location="cpu", weights_only=True)
    require(isinstance(probe, (tuple, list)) and len(probe) == 2
            and all(torch.is_tensor(t) for t in probe), "probe shape changed")
    require(all(bool(torch.isfinite(t).all()) for t in probe), "nonfinite probe")
    return probe


def _load_model(root, name, expected_sha, device):
    path = root / "train" / name
    require(path.is_file() and not path.is_symlink()
            and v1.digest(path) == expected_sha, f"checkpoint changed {name}")
    state = _load_safe_state(path)
    model = train723.f6.v1.SpatialWorldModel()
    model.load_state_dict(state)
    model.eval().requires_grad_(False)
    require(all(bool(torch.isfinite(p).all()) for p in model.parameters()),
            "nonfinite model")
    return model.to(device)


def _load_probe(root, name, expected_sha, device):
    path = root / "probes" / name
    require(path.is_file() and not path.is_symlink()
            and v1.digest(path) == expected_sha, f"probe changed {name}")
    probe = _load_safe_probe(path)
    return tuple(t.to(device) for t in probe)


def _sync(device):
    if device == "cuda":
        torch.cuda.synchronize()


def _compare_raw(left, right, require_coord_equal=True):
    def cmp_arrays(a, b, label):
        require(torch.equal(a["valid"], b["valid"]), f"{label} valid mismatch")
        require(torch.equal(a["hits"], b["hits"]), f"{label} hits mismatch")
        require(all(torch.equal(a["reject"][k], b["reject"][k])
                    for k in old_score.REJECT_KEYS), f"{label} reject mismatch")
        both = a["valid"] & b["valid"]
        err = 0.0
        if bool(both.any()):
            err = float((a["xy"][both] - b["xy"][both]).abs().max())
        require(torch.isfinite(torch.tensor(err)), "nonfinite comparison error")
        if require_coord_equal:
            require(err == 0.0, f"{label} coordinate mismatch")
        return err

    max_err = 0.0
    for b in core.BRANCHES:
        max_err = max(max_err, cmp_arrays(left["branch_arrays"][b],
                                         right["branch_arrays"][b], f"branch {b}"))
    max_err = max(max_err, cmp_arrays(left["native_arrays"], right["native_arrays"],
                                     "native H1-H5"))
    return max_err


def _smoke_setup():
    paths = list(core.fixture_paths())[:40]
    base_case = core.make_base(paths)
    observations = core.condition_observations(base_case, check_reference=False)
    pair_s, pair_o = core.pairings(paths)
    return base_case, observations, pair_s, pair_o


def _smoke_run(model, probe, base_case, observations, pair_s, pair_o, device):
    true_enc = core.encode_true_all(model, base_case, device)
    out, checks = {}, {}
    for cond in core.CONDITIONS:
        ev = core.evaluate_condition_v730(
            model, probe, base_case, observations[cond]["observed"],
            true_enc, device, pair_s, pair_o, batch_size=core.BATCH,
            return_raw=True, check_explicit_111=True)
        require(all(v for k, v in ev["checks"].items()
                    if k in ("native_000_equal", "native_delta_equal",
                             "r_identity_ok", "raw4_negative_ok",
                             "continuous_identity_ok", "explicit_111_equal")),
                f"smoke check failed: {cond}")
        out[cond] = ev["raw"]
        checks[cond] = ev["checks"]
    real = core.real_readout_all(model, probe, base_case, true_enc, device)
    return out, real, checks


def preflight(device):
    require(device in ("cpu", "cuda"), "bad device")
    env = fast.configure_fast(device, cpu_threads=1, batch_size=core.BATCH)
    base_case, observations, pair_s, pair_o = _smoke_setup()
    cal_seen = {}
    for path in d723.family(*d723.ANCHORS[4]):
        cal_seen.setdefault(path[4], path)
    cal_paths = list(cal_seen.values())
    require(len(cal_paths) == 25, "calibration inventory")
    model_cpu = train723.engine.fresh(7).eval().requires_grad_(False)
    probe_cpu = old_score.calibrate(model_cpu, cal_paths)
    model_cpu.eval().requires_grad_(False)
    cpu_first, real_cpu, cpu_checks = _smoke_run(
        model_cpu, probe_cpu, base_case, observations, pair_s, pair_o, "cpu")
    cpu_second, real_cpu_second, _ = _smoke_run(
        model_cpu, probe_cpu, base_case, observations, pair_s, pair_o, "cpu")
    require(real_cpu == real_cpu_second, "CPU repeat readout mismatch")
    comparisons = {}
    for cond in core.CONDITIONS:
        err = _compare_raw(cpu_first[cond], cpu_second[cond], True)
        comparisons[f"cpu_repeat_{cond}"] = err
    # Full fixture reference digest check (public, no model/archive).
    full_base = core.make_base()
    full_obs = core.condition_observations(full_base, check_reference=False)
    ref_match = (
        full_obs["clear"]["stats"]["history_sha256"]
        == core.EXPECTED_CLEAR_HISTORY_DIGEST
        and full_obs["noise_73001"]["stats"]["history_sha256"]
        == core.EXPECTED_NOISE_HISTORY_DIGEST
    )
    synthetic = core.synthetic_checks()
    checks = dict(
        device=device, optimizer_updates=0, archive_reads=0,
        noise_reference_match=bool(ref_match),
        noise_group_pixel_identical=all(
            item["stats"]["group_pixel_identical"]
            for item in observations.values()),
        noise_history_unchanged=all(
            item["stats"]["history_unchanged"]
            for item in observations.values()),
        baseline_pixel_analytic_equal=True,
        baseline_static_zero=True,
        normal_kernel_checks=True,
        cpu_repeat_equal=True,
        cpu_cuda_checked=False, cpu_cuda_equal=None,
        cpu_cuda_coord_max_abs_error=None,
        cpu_repeat_readout_equal=True,
        explicit_111_equal=all(
            cpu_checks[cond]["explicit_111_equal"] for cond in core.CONDITIONS),
    )
    # Baseline check on the small sample.
    baseline = core.verify_condition_baselines(base_case, observations)
    checks["baseline_pixel_analytic_equal"] = all(
        v["pixel_analytic_equal"] for v in baseline.values())
    checks["baseline_static_zero"] = all(
        v["static_hits"] == 0 and v["static_double"] == 0
        for v in baseline.values())
    if device == "cuda":
        model_dev = deepcopy(model_cpu).to("cuda").eval().requires_grad_(False)
        probe_dev = tuple(t.to("cuda") for t in probe_cpu)
        dev_first, real_dev, _ = _smoke_run(
            model_dev, probe_dev, base_case, observations, pair_s, pair_o, "cuda")
        dev_second, real_dev_second, _ = _smoke_run(
            model_dev, probe_dev, base_case, observations, pair_s, pair_o, "cuda")
        require(real_dev == real_dev_second, "CUDA repeat readout mismatch")
        for cond in core.CONDITIONS:
            comparisons[f"cuda_repeat_{cond}"] = _compare_raw(
                dev_first[cond], dev_second[cond], True)
            comparisons[f"cpu_cuda_{cond}"] = _compare_raw(
                cpu_first[cond], dev_first[cond], True)
        require(real_cpu == real_dev, "readout CPU/CUDA mismatch")
        checks.update(
            cuda_repeat_equal=True,
            cpu_cuda_checked=True,
            cpu_cuda_equal=True,
            cpu_cuda_coord_max_abs_error=0.0,
        )
    return dict(
        environment=env, checks=checks, baseline=baseline,
        smoke_errors=comparisons, synthetic=synthetic,
        archive_reads=0, optimizer_updates=0,
    )


def self_test():
    pre = preflight("cpu")
    audit = core.fixture_audit()
    base = core.make_base()
    obs = core.condition_observations(base)
    baseline = core.verify_condition_baselines(base, obs)
    require(pre["checks"]["noise_reference_match"],
            "noise reference digest changed; review PyTorch version")
    return dict(
        environment=pre["environment"], checks=pre["checks"],
        fixture_audit=audit, full_baseline=baseline,
        synthetic=pre["synthetic"], smoke_errors=pre["smoke_errors"],
        archive_reads=0, optimizer_updates=0, formal_split_drawn=False,
    )


def _fixture_expected(cfg, base_case, observations):
    audit = core.fixture_audit()
    pair_s, pair_o = core.pairings()
    noise = {name: dict(stats=item["stats"])
             for name, item in observations.items() if name != "clear"}
    require(cfg["fixture"]["audit"] == audit, "fixture audit changed")
    require(cfg["fixture"]["pair_S"] == [list(p) for p in pair_s], "S pairings changed")
    require(cfg["fixture"]["pair_O"] == [list(p) for p in pair_o], "O pairings changed")
    require(cfg["fixture"]["noise"] == noise, "noise variant changed")
    return dict(audit=audit, pair_S=pair_s, pair_O=pair_o, noise=noise)


def lock(v724_root, v723_root, out_dir, device="cuda", public_test=False):
    require(isinstance(v724_root, Path) and isinstance(v723_root, Path)
            and isinstance(out_dir, Path), "paths required")
    require(device == "cuda" or (device == "cpu" and public_test),
            "formal lock requires CUDA FP32")
    require(not out_dir.exists() and not out_dir.is_symlink()
            and out_dir.parent.is_dir()
            and not out_dir.resolve().is_relative_to(REPO)
            and not out_dir.resolve().is_relative_to(v724_root.resolve())
            and not out_dir.resolve().is_relative_to(v723_root.resolve()),
            "use a new output directory outside the repository and both archives")
    env = fast.configure_fast(device, cpu_threads=6, batch_size=core.BATCH)
    v724_ctx = verify_v724_output(v724_root)
    v723_meta = verify_v723_metadata(v723_root, v724_ctx)
    cfg = protocol()
    verify_sources(cfg, require_clean=not public_test)
    cfg["environment"] = env
    cfg["old_v724"].update(
        protocol_pin=v724_ctx["protocol_pin"],
        summary_sha256=v724_ctx["summary_sha256"],
        manifest_sha256=v724_ctx["manifest_sha256"],
        verification_sha256=v724_ctx["verification_sha256"],
    )
    cfg["old_v723"].update(
        summary_sha256=v723_meta["summary_sha256"],
        binding_sha256=v723_meta["binding_sha256"],
        plan_pin=v723_meta["plan_pin"],
        frozen_sha256=v723_meta["frozen_sha256"],
        calibration_sha256=v723_meta["calibration_sha256"],
        analysis_sha256=v723_meta["analysis_sha256"],
        checkpoint_sha256=v723_meta["checkpoint_sha256"],
        probe_sha256=v723_meta["probe_sha256"],
    )
    out_dir.mkdir(mode=0o700)
    (out_dir / "locks").mkdir(mode=0o700)
    pin = _write_lock(out_dir / "protocol.json", cfg)
    _write_pin(out_dir / "protocol.sha256", pin)
    _claim(out_dir, "lock", pin)
    return dict(protocol_pin=pin, old_v724_protocol_pin=v724_ctx["protocol_pin"],
                old_v724_summary_sha256=v724_ctx["summary_sha256"],
                old_v723_summary_sha256=v723_meta["summary_sha256"],
                old_v723_binding_pin=v723_meta["binding_sha256"],
                environment=env, optimizer_updates=0)


def _env_matches(protocol_cfg, env):
    a, b = protocol_cfg.get("environment", {}), env
    return isinstance(a, dict) and set(a) == set(b) and all(
        a.get(k) == b.get(k) for k in set(a) | set(b))


def diagnose(v724_root, v723_root, out_dir, pin, device="cuda", public_test=False):
    require(device == "cuda" or (device == "cpu" and public_test),
            "formal diagnosis requires CUDA FP32")
    require(isinstance(v724_root, Path) and isinstance(v723_root, Path)
            and isinstance(out_dir, Path), "paths required")
    require(out_dir.is_dir() and not out_dir.is_symlink(), "missing output directory")
    cfg = _read_lock(out_dir / "protocol.json", pin)
    require(cfg.get("version") == VERSION and cfg.get("base") == BASE,
            "unexpected protocol version")
    verify_sources(cfg, require_clean=not public_test)
    env = fast.configure_fast(device, cpu_threads=6, batch_size=core.BATCH)
    require(_env_matches(cfg, env), "diagnosis environment changed")
    v724_ctx = verify_v724_output(v724_root)
    require(v724_ctx["protocol_pin"] == cfg["old_v724"]["protocol_pin"]
            and v724_ctx["summary_sha256"] == cfg["old_v724"]["summary_sha256"]
            and v724_ctx["manifest_sha256"] == cfg["old_v724"]["manifest_sha256"]
            and v724_ctx["verification_sha256"] == cfg["old_v724"]["verification_sha256"],
            "V7.2.4 pins changed")
    v723_meta = verify_v723_metadata(v723_root, v724_ctx)
    for key in ("summary_sha256", "binding_sha256", "plan_pin", "frozen_sha256",
                "calibration_sha256", "analysis_sha256",
                "checkpoint_sha256", "probe_sha256"):
        require(v723_meta[key] == cfg["old_v723"][key],
                f"V7.2.3 metadata changed: {key}")
    # Original V7.2.4 archive verification function, after hash checks.
    old_verified = v724_run.verify_old_archive(v723_root, expected=v724_ctx["protocol"])
    require(old_verified["checkpoint_sha256"] == cfg["old_v723"]["checkpoint_sha256"]
            and old_verified["probe_sha256"] == cfg["old_v723"]["probe_sha256"],
            "V7.2.3 weight/probe maps changed")
    start = perf_counter()
    fixture_start = perf_counter()
    base_case = core.make_base()
    observations = core.condition_observations(base_case)
    fixture_info = _fixture_expected(cfg, base_case, observations)
    baselines = core.verify_condition_baselines(base_case, observations)
    pair_s, pair_o = fixture_info["pair_S"], fixture_info["pair_O"]
    fixture_wall = perf_counter() - fixture_start
    _claim(out_dir, "diagnose", pin)
    sync_count = 0

    def sync():
        nonlocal sync_count
        sync_count += 1
        _sync(device)

    old_base = v724.make_base()
    old_observations = v724.condition_observations(old_base)
    old_observed = old_observations["clear"]["observed"]
    old_pair_s, old_pair_o = v724.pairings()
    old_rows = []
    old_start = perf_counter()
    sync()
    for seed in core.SEEDS:
        for arm in core.ARMS:
            name = f"{seed}-{arm}.pt"
            model = _load_model(v723_root, name, cfg["old_v723"]["checkpoint_sha256"][name], device)
            probe = _load_probe(v723_root, name, cfg["old_v723"]["probe_sha256"][name], device)
            true_old = v724.encode_true_frames(model, old_base, device)
            computed = core.old_domain_rollout(
                model, probe, old_base, old_observed, true_old,
                old_pair_s, old_pair_o, device, batch_size=core.OLD_BATCH)
            expected_cond = (v724_ctx["summary"]["per_seed"][str(seed)]
                             ["arms"][arm]["conditions"]["clear"])
            expected_branches = expected_cond["interventions"]["branches"]
            expected_masks = expected_cond["intervention_masks"]
            matched = 0
            for old_branch in core.OLD_BRANCHES:
                ok, which = core.compare_old_domain_block(
                    computed[old_branch], expected_branches[old_branch],
                    expected_masks[old_branch])
                require(ok, f"old domain mismatch seed={seed} arm={arm} "
                            f"branch={old_branch} field={which}")
                matched += 1
            require(matched == 4, "old endpoint block count")
            old_rows.append(dict(seed=seed, arm=arm, matched=matched,
                                 all_match=True))
            del model, probe, true_old, computed
            sync()
    old_wall = perf_counter() - old_start
    old_domain = dict(
        windows=core.OLD_WINDOWS, models=20, endpoints=80,
        blocks_match=sum(r["matched"] for r in old_rows),
        all_match=all(r["all_match"] for r in old_rows),
        rows=old_rows, wall_s=old_wall,
    )
    new_start = perf_counter()
    per_seed = {}
    for seed in core.SEEDS:
        seed_arms = {}
        for arm in core.ARMS:
            name = f"{seed}-{arm}.pt"
            arm_start = perf_counter()
            sync()
            model = _load_model(v723_root, name,
                                cfg["old_v723"]["checkpoint_sha256"][name], device)
            probe = _load_probe(v723_root, name,
                                cfg["old_v723"]["probe_sha256"][name], device)
            true_start = perf_counter()
            true_enc = core.encode_true_all(model, base_case, device)
            true_wall = perf_counter() - true_start
            real = core.real_readout_all(model, probe, base_case, true_enc, device)
            cond_results = {}
            eval_wall = 0.0
            for cond in core.CONDITIONS:
                cond_start = perf_counter()
                ev = core.evaluate_condition_v730(
                    model, probe, base_case, observations[cond]["observed"],
                    true_enc, device, pair_s, pair_o, batch_size=core.BATCH)
                eval_wall += perf_counter() - cond_start
                require(all(v for k, v in ev["checks"].items()
                            if k in ("native_000_equal", "native_delta_equal",
                                     "r_identity_ok", "raw4_negative_ok",
                                     "continuous_identity_ok")),
                        f"kernel check failed seed={seed} arm={arm} cond={cond}")
                cond_results[cond] = ev
            sync()
            seed_arms[arm] = dict(
                conditions=cond_results,
                real_readout=real,
                cost=dict(arm_wall_s=perf_counter() - arm_start,
                          true_encode_wall_s=true_wall,
                          eval_wall_s=eval_wall),
            )
            del model, probe, true_enc, real
        per_seed[str(seed)] = dict(seed=seed, arms=seed_arms)
    new_wall = perf_counter() - new_start
    decision = core.decide(per_seed)
    peak_allocated = int(torch.cuda.max_memory_allocated()) if device == "cuda" else None
    peak_reserved = int(torch.cuda.max_memory_reserved()) if device == "cuda" else None
    total_wall = perf_counter() - start
    summary = dict(
        version=VERSION, commit=cfg["commit"], base=BASE,
        protocol_pin=pin,
        old_v724=cfg["old_v724"],
        old_v723=cfg["old_v723"],
        rules=cfg["rules"], seeds=list(core.SEEDS), arms=list(core.ARMS),
        conditions=list(core.CONDITIONS), branches=list(core.BRANCHES),
        fixture=dict(cfg["fixture"]), baselines=baselines,
        environment=env,
        model_count=20, seed_count=5, new_windows=core.WINDOWS,
        condition_count=2, sequences=10240, branch_trajectories=81920,
        old_sequences=4000, old_endpoint_blocks=80,
        optimizer_updates=0, scoring_optimizer_updates=0,
        old_domain=old_domain,
        per_seed=per_seed, decision=decision,
        cost=dict(
            wall_s=total_wall, fixture_wall_s=fixture_wall,
            old_domain_wall_s=old_wall, new_domain_wall_s=new_wall,
            arm_wall_s=sum(a["cost"]["arm_wall_s"]
                           for s in per_seed.values() for a in s["arms"].values()),
            true_encode_wall_s=sum(
                a["cost"]["true_encode_wall_s"]
                for s in per_seed.values() for a in s["arms"].values()),
            eval_wall_s=sum(a["cost"]["eval_wall_s"]
                            for s in per_seed.values() for a in s["arms"].values()),
            cuda_sync_boundaries=sync_count,
            peak_allocated_bytes=peak_allocated,
            peak_reserved_bytes=peak_reserved,
            device=device, batch=core.BATCH, new_tail_batch=core.NEW_TAIL_BATCH,
            old_batch=core.OLD_BATCH, old_tail_batch=core.OLD_TAIL_BATCH),
    )
    json.dumps(summary, allow_nan=False)
    summary_pin = _write_lock(out_dir / "summary.json", summary)
    _write_pin(out_dir / "summary.sha256", summary_pin)
    manifest = dict(
        version=VERSION, protocol_pin=pin,
        old_v724_protocol_pin=v724_ctx["protocol_pin"],
        old_v724_summary_sha256=cfg["old_v724"]["summary_sha256"],
        old_v724_manifest_sha256=cfg["old_v724"]["manifest_sha256"],
        old_v724_verification_sha256=cfg["old_v724"]["verification_sha256"],
        old_v723_summary_sha256=cfg["old_v723"]["summary_sha256"],
        old_v723_binding_pin=cfg["old_v723"]["binding_sha256"],
        old_v723_analysis_sha256=cfg["old_v723"]["analysis_sha256"],
        files={"summary.json": summary_pin, "protocol.json": pin},
    )
    manifest_pin = _write_lock(out_dir / "manifest.json", manifest)
    _write_pin(out_dir / "manifest.sha256", manifest_pin)
    return dict(
        protocol_pin=pin, summary_pin=summary_pin, manifest_pin=manifest_pin,
        old_domain=dict(endpoints=80, blocks_match=old_domain["blocks_match"],
                        all_match=old_domain["all_match"]),
        decision=dict(primary_route=decision["primary_route"],
                      supported_labels=decision["primary_supported_labels"],
                      sustained_to_h8=decision["primary_sustained_to_h8"],
                      training_permission=False),
        cost=summary["cost"], optimizer_updates=0, scoring_optimizer_updates=0,
        sequences=10240, branch_trajectories=81920,
    )


def verify(out_dir, pin, manifest_pin):
    require(isinstance(out_dir, Path) and out_dir.is_dir() and not out_dir.is_symlink(),
            "missing output directory")
    cfg = _read_lock(out_dir / "protocol.json", pin)
    manifest = _read_lock(out_dir / "manifest.json", manifest_pin)
    require(manifest.get("version") == VERSION
            and manifest.get("protocol_pin") == pin
            and manifest.get("files", {}).get("protocol.json") == pin
            and manifest.get("old_v724_protocol_pin")
            == cfg["old_v724"]["protocol_pin"]
            and manifest.get("old_v724_summary_sha256")
            == cfg["old_v724"]["summary_sha256"]
            and manifest.get("old_v724_manifest_sha256")
            == cfg["old_v724"]["manifest_sha256"]
            and manifest.get("old_v724_verification_sha256")
            == cfg["old_v724"]["verification_sha256"]
            and manifest.get("old_v723_summary_sha256")
            == cfg["old_v723"]["summary_sha256"]
            and manifest.get("old_v723_binding_pin")
            == cfg["old_v723"]["binding_sha256"]
            and manifest.get("old_v723_analysis_sha256")
            == cfg["old_v723"]["analysis_sha256"],
            "manifest protocol chain mismatch")
    require(set(manifest.get("files", {})) == {"summary.json", "protocol.json"},
            "manifest file inventory changed")
    summary = _read_lock(out_dir / "summary.json",
                         manifest["files"]["summary.json"])
    require(summary.get("version") == VERSION
            and summary.get("commit") == cfg.get("commit")
            and summary.get("base") == BASE
            and summary.get("protocol_pin") == pin
            and summary.get("old_v724") == cfg["old_v724"]
            and summary.get("old_v723") == cfg["old_v723"]
            and summary.get("rules") == cfg["rules"]
            and summary.get("fixture") == cfg["fixture"]
            and summary.get("environment") == cfg.get("environment"),
            "summary lock chain mismatch")
    require(summary.get("model_count") == 20
            and summary.get("seed_count") == 5
            and summary.get("new_windows") == core.WINDOWS
            and summary.get("condition_count") == 2
            and summary.get("sequences") == 10240
            and summary.get("branch_trajectories") == 81920
            and summary.get("old_sequences") == 4000
            and summary.get("old_endpoint_blocks") == 80
            and summary.get("optimizer_updates") == 0
            and summary.get("scoring_optimizer_updates") == 0,
            "summary budget/inventory mismatch")
    old_domain = summary.get("old_domain", {})
    require(old_domain.get("all_match") is True
            and old_domain.get("blocks_match") == 80
            and old_domain.get("endpoints") == 80
            and len(old_domain.get("rows", [])) == 20
            and all(row.get("matched") == 4 and row.get("all_match") is True
                    for row in old_domain.get("rows", [])),
            "old domain anchor invalid")
    require(all(block.get("pixel_analytic_equal") is True
                and block.get("pixel_analytic_max_abs") == 0.0
                and block.get("static_hits") == 0
                and block.get("static_double") == 0
                for block in summary.get("baselines", {}).values())
            and set(summary.get("baselines", {})) == set(core.CONDITIONS),
            "summary baselines invalid")
    require(set(summary.get("per_seed", {})) == {str(s) for s in core.SEEDS},
            "summary seed table mismatch")
    for seed in core.SEEDS:
        row = summary["per_seed"][str(seed)]
        require(set(row["arms"]) == set(core.ARMS), "summary arm inventory")
        for arm in core.ARMS:
            entry = row["arms"][arm]
            require(set(entry["conditions"]) == set(core.CONDITIONS),
                    "summary condition inventory")
            real = entry.get("real_readout", {})
            require(all(step in real and all(key in real[step]
                                             for key in ("total", "valid", "hits"))
                        for step in ("5", "6", "8")),
                    "real readout missing")
            for cond in core.CONDITIONS:
                cblock = entry["conditions"][cond]
                for step in ("6", "8"):
                    for branch in core.BRANCHES:
                        require(branch in cblock["decision_masks"]
                                and step in cblock["decision_masks"][branch],
                                "decision masks missing")
                        for key in ("double", "valid"):
                            values = cblock["decision_masks"][branch][step][key]
                            require(len(values) == core.PAIRS
                                    and all(isinstance(x, bool) for x in values),
                                    "decision mask denominator mismatch")
    recomputed = core.decide(summary["per_seed"])
    require(recomputed == summary["decision"], "decision recomputation mismatch")
    json.dumps(summary, allow_nan=False)
    _claim(out_dir, "verify", pin)
    verification = dict(
        version=VERSION, protocol_pin=pin, manifest_pin=manifest_pin,
        summary_pin=manifest["files"]["summary.json"],
        verified=True, recomputed_decision=summary["decision"],
        optimizer_updates=0, inference_repeated=False,
        old_archive_reads=0,
    )
    verification_pin = _write_lock(out_dir / "verification.json", verification)
    _write_pin(out_dir / "verification.sha256", verification_pin)
    return dict(
        verified=True, verification_pin=verification_pin,
        protocol_pin=pin, manifest_pin=manifest_pin,
        summary_pin=manifest["files"]["summary.json"],
        decision=dict(
            primary_route=summary["decision"]["primary_route"],
            supported_labels=summary["decision"]["primary_supported_labels"],
            sustained_to_h8=summary["decision"]["primary_sustained_to_h8"],
            training_permission=False),
        optimizer_updates=0, inference_repeated=False,
    )


def main(argv=None):
    parser = argparse.ArgumentParser(prog="motion_v730_run")
    sub = parser.add_subparsers(dest="stage", required=True)
    sub.add_parser("self-test")
    p = sub.add_parser("preflight")
    p.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    p = sub.add_parser("lock")
    p.add_argument("--v724-root", type=Path, required=True)
    p.add_argument("--v723-root", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--device", choices=("cpu", "cuda"), default="cuda")
    p = sub.add_parser("diagnose")
    p.add_argument("--v724-root", type=Path, required=True)
    p.add_argument("--v723-root", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--pin", required=True)
    p.add_argument("--device", choices=("cpu", "cuda"), default="cuda")
    p = sub.add_parser("verify")
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--pin", required=True)
    p.add_argument("--manifest-pin", required=True)
    args = parser.parse_args(argv)
    if args.stage == "self-test":
        result = self_test()
    elif args.stage == "preflight":
        result = preflight(args.device)
    elif args.stage == "lock":
        result = lock(args.v724_root, args.v723_root, args.out, args.device)
    elif args.stage == "diagnose":
        result = diagnose(args.v724_root, args.v723_root, args.out,
                          args.pin, args.device)
    else:
        result = verify(args.out, args.pin, args.manifest_pin)
    print(json.dumps(result, allow_nan=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
