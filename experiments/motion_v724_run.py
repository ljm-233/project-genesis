# SPDX-FileCopyrightText: 2026 ljm-233
# SPDX-License-Identifier: AGPL-3.0-only
"""V7.2.4 staged one-shot runner: self-test -> preflight -> lock -> diagnose -> verify."""
import argparse
from copy import deepcopy
from hashlib import sha256
import json
from pathlib import Path
import subprocess
from time import perf_counter

import torch

from experiments import motion_v2_data as v2data
from experiments import motion_v7164_fast as fast
from experiments import motion_v723_data as d723
from experiments import motion_v723_score as old_score
from experiments import motion_v723_train as train723
from experiments import motion_v724 as core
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
    neighbors = core.neighbor_audit()
    neighbor_compact = {k: v for k, v in neighbors.items()
                        if k not in ("images", "point_hash_lists")}
    noise = {
        name: dict(stats=item["stats"])
        for name, item in observations.items()
        if name != "clear"
    }
    cfg = dict(
        version=VERSION,
        base=BASE,
        target_branch=TARGET_BRANCH,
        commit=head,
        worktree_clean=not status.strip(),
        old=dict(
            version=core.OLD_VERSION, commit=core.OLD_COMMIT,
            base=core.OLD_BASE, summary_sha256=core.OLD_SUMMARY_SHA256,
            plan_pin=core.OLD_PLAN_PIN, binding_pin=core.OLD_BINDING_PIN,
        ),
        fixture=dict(
            audit=audit,
            neighbors=neighbor_compact,
            pair_S=[list(p) for p in pair_s],
            pair_O=[list(p) for p in pair_o],
            noise=noise,
            center_half_ticks=list(core.CENTER_HALF_TICKS),
        ),
        rules=core.RULES,
        seeds=list(core.SEEDS),
        arms=list(core.ARMS),
        conditions=list(core.CONDITIONS),
        branches=list(core.BRANCHES),
        batch=24,
        tail_batch=8,
        readout="template_energy",
        sources={},
        source_files={},
    )
    import experiments.motion_v724 as mod_core
    import experiments.motion_v724_run as mod_run
    modules = (mod_core, mod_run, d723, old_score, train723, fast, v1, v2data)
    for module in modules:
        cfg["sources"][module.__name__] = v1.digest(Path(module.__file__))
    closure = sorted(REPO.glob("experiments/*.py"))
    extra = REPO / "tests" / "test_shared_visual_v724.py"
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


def _load_safe_state(path):
    state = torch.load(path, map_location="cpu", weights_only=True)
    require(isinstance(state, dict) and state, "checkpoint is not a state dict")
    require(all(torch.is_tensor(v) and (not v.is_floating_point()
                                       or bool(torch.isfinite(v).all()))
                for v in state.values()), "nonfinite checkpoint state")
    return state


def _load_safe_probe(path):
    probe = torch.load(path, map_location="cpu", weights_only=True)
    require(isinstance(probe, (tuple, list)) and len(probe) == 2
            and all(torch.is_tensor(t) for t in probe), "probe shape changed")
    require(all(bool(torch.isfinite(t).all()) for t in probe), "nonfinite probe")
    return probe


def _verify_weights_probes(root, checkpoint_sha256, probe_sha256):
    require(set(checkpoint_sha256) == set(CHECKPOINT_NAMES), "checkpoint inventory")
    require(set(probe_sha256) == set(CHECKPOINT_NAMES), "probe inventory")
    for name in sorted(CHECKPOINT_NAMES):
        wpath = root / "train" / name
        ppath = root / "probes" / name
        require(wpath.is_file() and not wpath.is_symlink()
                and v1.digest(wpath) == checkpoint_sha256[name],
                f"changed checkpoint {name}")
        require(ppath.is_file() and not ppath.is_symlink()
                and v1.digest(ppath) == probe_sha256[name],
                f"changed probe {name}")
        _load_safe_state(wpath)
        _load_safe_probe(ppath)


def verify_old_archive(root, expected=None):
    """Read only old aggregate + lock metadata + weights/probes; never plan.json."""
    require(isinstance(root, Path) and root.is_dir() and not root.is_symlink(),
            "invalid old archive root")
    summary_path = root / "score" / "summary.json"
    require(summary_path.is_file() and not summary_path.is_symlink(),
            "missing old score/summary.json")
    summary_sha = v1.digest(summary_path)
    require(summary_sha == core.OLD_SUMMARY_SHA256,
            "old summary first SHA-256 is not the trusted anchor")
    summary = _read_json(summary_path)
    binding_path = root / "binding.json"
    require(binding_path.is_file() and not binding_path.is_symlink(),
            "missing old binding.json")
    binding_sha = v1.digest(binding_path)
    require(binding_sha == core.OLD_BINDING_PIN,
            "old binding.json SHA-256 mismatch")
    binding = _read_json(binding_path)
    require(binding.get("original_plan_pin") == core.OLD_PLAN_PIN,
            "binding original_plan_pin changed")
    bproto = binding.get("protocol", {})
    require(bproto.get("version") == core.OLD_VERSION
            and bproto.get("commit") == core.OLD_COMMIT
            and bproto.get("base") == core.OLD_BASE,
            "old binding protocol identity changed")
    require(summary.get("plan_pin") == binding_sha, "old plan/binding pin mismatch")
    # Only binding.json is used for the original plan pin; plan.json is never opened.
    frozen_path = root / "frozen.json"
    require(frozen_path.is_file() and not frozen_path.is_symlink()
            and v1.digest(frozen_path) == summary.get("frozen_pin"),
            "old frozen.json digest mismatch")
    calibration_path = root / "calibration.json"
    require(calibration_path.is_file() and not calibration_path.is_symlink()
            and v1.digest(calibration_path) == summary.get("calibration_pin"),
            "old calibration.json digest mismatch")
    frozen_sha = v1.digest(frozen_path)
    calibration_sha = v1.digest(calibration_path)
    frozen = _read_json(frozen_path)
    calibration = _read_json(calibration_path)
    require(frozen.get("plan_pin") == binding_sha, "frozen plan pin mismatch")
    require(frozen.get("optimizer_updates") == 40000, "old training updates")
    require(calibration.get("plan_pin") == binding_sha, "calibration plan pin mismatch")
    require(calibration.get("frozen_pin") == summary.get("frozen_pin"),
            "calibration frozen reference mismatch")
    require(calibration.get("calibration_optimizer_updates") == 0,
            "old calibration updates")
    require(frozen.get("checkpoints") == summary.get("checkpoint_sha256"),
            "old checkpoint digest map mismatch")
    require(calibration.get("probes") == summary.get("probe_sha256"),
            "old probe digest map mismatch")
    checkpoint_sha256 = frozen["checkpoints"]
    probe_sha256 = calibration["probes"]
    _verify_weights_probes(root, checkpoint_sha256, probe_sha256)
    analysis = core.analyze_old_summary(summary)
    analysis_sha = core._json_digest(analysis)
    if expected is not None:
        oldm = expected.get("old_archive", expected.get("old", {}))
        require(expected.get("old", {}).get("summary_sha256", core.OLD_SUMMARY_SHA256)
                == summary_sha, "protocol old summary pin mismatch")
        require(expected.get("old", {}).get("binding_pin", core.OLD_BINDING_PIN)
                == binding_sha, "protocol old binding pin mismatch")
        require(expected.get("old", {}).get("version") == core.OLD_VERSION
                and expected.get("old", {}).get("commit") == core.OLD_COMMIT
                and expected.get("old", {}).get("base") == core.OLD_BASE
                and expected.get("old", {}).get("plan_pin") == core.OLD_PLAN_PIN,
                "protocol old identity mismatch")
        if "old_archive" in expected:
            require(expected["old_archive"]["frozen_sha256"] == frozen_sha
                    and expected["old_archive"]["calibration_sha256"] == calibration_sha,
                    "old frozen/calibration digest changed")
            require(expected["old_archive"]["checkpoint_sha256"] == checkpoint_sha256
                    and expected["old_archive"]["probe_sha256"] == probe_sha256,
                    "old weight/probe digest map changed")
            require(expected["old_archive"]["analysis_sha256"] == analysis_sha,
                    "old aggregate analysis changed")
    return dict(
        summary=summary, summary_sha256=summary_sha,
        binding_sha256=binding_sha, frozen_sha256=frozen_sha,
        calibration_sha256=calibration_sha,
        checkpoint_sha256=checkpoint_sha256, probe_sha256=probe_sha256,
        analysis=analysis, analysis_sha256=analysis_sha,
        binding=binding, frozen=frozen, calibration=calibration,
    )


def _compact_neighbors(neighbor):
    return {k: v for k, v in neighbor.items()
            if k not in ("images", "point_hash_lists")}


def _smoke_setup():
    paths = list(core.fixture_paths())[:16]
    base_case = core.make_base(paths)
    observations = core.condition_observations(base_case)
    pair_s, pair_o = core.pairings(paths)
    positions = [paths[i][4] for i in range(0, len(paths), 8)]
    offsets = ((1, 0), (0, 1), (-1, 0), (0, -1))
    points = [(cx + dx, cy + dy) for cx, cy in positions for dx, dy in offsets]
    neighbor_images = v1.images(points).view(len(positions), 4, 1, 64, 64)
    return base_case, observations, pair_s, pair_o, neighbor_images


def _smoke_run(model, probe, base_case, observations, pair_s, pair_o, device,
               cond_names=("clear", "noise_72401")):
    true_enc = core.encode_true_frames(model, base_case, device)
    out = {}
    for cond in cond_names:
        ev = core.evaluate_condition(
            model, probe, base_case, observations[cond]["observed"],
            pair_s, pair_o, true_enc, device, batch_size=8)
        out[cond] = ev
    return out


def _compare_eval(left, right, require_coord_equal=False, tol=None):
    xy_l, xy_r = left["arrays"]["xy"], right["arrays"]["xy"]
    valid_l, valid_r = left["arrays"]["valid"], right["arrays"]["valid"]
    both = valid_l & valid_r
    err = 0.0
    if bool(both.any()):
        err = float((xy_l[both] - xy_r[both]).abs().max())
    require(torch.isfinite(torch.tensor(err)), "nonfinite comparison error")
    discrete = (
        torch.equal(valid_l, valid_r)
        and torch.equal(left["arrays"]["hits"], right["arrays"]["hits"])
        and all(torch.equal(left["arrays"]["reject"][k], right["arrays"]["reject"][k])
                for k in core.s723.REJECT_KEYS)
    )
    for name in core.BRANCHES:
        a, b = left["interventions"][name], right["interventions"][name]
        discrete = discrete and torch.equal(a["valid"], b["valid"]) \
            and torch.equal(a["hits"], b["hits"]) \
            and all(torch.equal(a["reject"][k], b["reject"][k])
                    for k in core.s723.REJECT_KEYS)
        both_branch = a["valid"] & b["valid"]
        if bool(both_branch.any()):
            err = max(err, float((a["xy"][both_branch]
                                  - b["xy"][both_branch]).abs().max()))
    require(torch.isfinite(torch.tensor(err)), "nonfinite comparison error")
    require(discrete, "smoke behavior mismatch")
    if require_coord_equal:
        require(err == 0.0, "same-device smoke repeat coordinate mismatch")
    if tol is not None:
        require(err <= tol, "CPU/CUDA smoke coordinate difference too large")
    return dict(discrete_equal=True, coord_max_abs_error=err,
                pp_native_equal=bool(left["pp_native_equal"]
                                     and right["pp_native_equal"]),
                tt_loop_equal=bool(left["tt_loop_equal"]
                                   and right["tt_loop_equal"]))


def preflight(device):
    require(device in ("cpu", "cuda"), "bad device")
    env = fast.configure_fast(device, cpu_threads=1, batch_size=24)
    base_case, observations, pair_s, pair_o, neighbors = _smoke_setup()
    baseline = core.verify_condition_baselines(base_case, observations)
    cal_seen = {}
    for path in d723.family(*d723.ANCHORS[4]):
        cal_seen.setdefault(path[4], path)
    cal_paths = list(cal_seen.values())
    require(len(cal_paths) == 25, "calibration inventory")
    model_cpu = train723.engine.fresh(7).eval().requires_grad_(False)
    probe_cpu = old_score.calibrate(model_cpu, cal_paths)
    model_cpu.eval().requires_grad_(False)
    # two same-device repeats on CPU (or CUDA when requested) and CPU/CUDA check
    cpu_first = _smoke_run(model_cpu, probe_cpu, base_case, observations,
                           pair_s, pair_o, "cpu")
    cpu_second = _smoke_run(model_cpu, probe_cpu, base_case, observations,
                            pair_s, pair_o, "cpu")
    comparisons = {}
    for cond in cpu_first:
        comparisons[f"cpu_repeat_{cond}"] = _compare_eval(
            cpu_first[cond], cpu_second[cond], require_coord_equal=True)
    checks = dict(
        device=device, optimizer_updates=0, archive_reads=0,
        noise_group_pixel_identical=all(
            item["stats"]["group_pixel_identical"]
            for item in observations.values()),
        noise_history_unchanged=all(
            item["stats"]["history_unchanged"]
            for item in observations.values()),
        baseline_pixel_analytic_equal=all(
            v["pixel_analytic_equal"] for v in baseline.values()),
        baseline_static_zero=all(
            v["static_hits"] == 0 and v["static_double"] == 0
            for v in baseline.values()),
        pp_native_equal=all(ev["pp_native_equal"] for ev in cpu_first.values()),
        tt_loop_equal=all(ev["tt_loop_equal"] for ev in cpu_first.values()),
        cpu_repeat_equal=all(v["discrete_equal"] and v["coord_max_abs_error"] == 0.0
                             for v in comparisons.values()),
        cpu_cuda_checked=False, cpu_cuda_equal=None,
        cpu_cuda_coord_max_abs_error=None,
    )
    if device == "cuda":
        model_dev = deepcopy(model_cpu).to("cuda").eval().requires_grad_(False)
        probe_dev = tuple(t.to("cuda") for t in probe_cpu)
        dev_first = _smoke_run(model_dev, probe_dev, base_case, observations,
                               pair_s, pair_o, "cuda")
        dev_second = _smoke_run(model_dev, probe_dev, base_case, observations,
                                pair_s, pair_o, "cuda")
        for cond in dev_first:
            comparisons[f"cuda_repeat_{cond}"] = _compare_eval(
                dev_first[cond], dev_second[cond], require_coord_equal=True)
            comparisons[f"cpu_cuda_{cond}"] = _compare_eval(
                cpu_first[cond], dev_first[cond], require_coord_equal=True)
        checks.update(
            cuda_repeat_equal=all(
                comparisons[f"cuda_repeat_{cond}"]["discrete_equal"]
                and comparisons[f"cuda_repeat_{cond}"]["coord_max_abs_error"] == 0.0
                for cond in dev_first),
            cpu_cuda_checked=True,
            cpu_cuda_equal=all(
                comparisons[f"cpu_cuda_{cond}"]["discrete_equal"]
                for cond in dev_first),
            cpu_cuda_coord_max_abs_error=max(
                comparisons[f"cpu_cuda_{cond}"]["coord_max_abs_error"]
                for cond in dev_first),
        )
    return dict(
        environment=env, checks=checks, baseline=baseline,
        noise=dict(group_pixel_identical=checks["noise_group_pixel_identical"],
                   history_unchanged=checks["noise_history_unchanged"]),
        smoke_comparisons=comparisons, archive_reads=0, optimizer_updates=0,
    )


def self_test():
    pre = preflight("cpu")
    audit = core.fixture_audit()
    neighbors = _compact_neighbors(core.neighbor_audit())
    full_base = core.make_base()
    full_obs = core.condition_observations(full_base)
    baseline = core.verify_condition_baselines(full_base, full_obs)
    synthetic = core.synthetic_decision_checks()
    require(pre["checks"]["cpu_repeat_equal"], "CPU repeat failed")
    require(pre["checks"]["pp_native_equal"] and pre["checks"]["tt_loop_equal"],
            "intervention self-check failed")
    return dict(
        environment=pre["environment"], checks=pre["checks"],
        fixture_audit=audit, neighbor_audit=neighbors,
        full_baseline=baseline, synthetic=synthetic,
        smoke_comparisons=pre["smoke_comparisons"],
        archive_reads=0, optimizer_updates=0, formal_split_drawn=False,
    )


def _fixture_expected(cfg, base_case, observations):
    audit = core.fixture_audit()
    neighbors = _compact_neighbors(core.neighbor_audit())
    pair_s, pair_o = core.pairings()
    noise = {name: dict(stats=item["stats"])
             for name, item in observations.items() if name != "clear"}
    require(cfg["fixture"]["audit"] == audit, "fixture audit changed")
    require(cfg["fixture"]["neighbors"] == neighbors, "neighbor audit changed")
    require(cfg["fixture"]["pair_S"] == [list(p) for p in pair_s], "S pairing changed")
    require(cfg["fixture"]["pair_O"] == [list(p) for p in pair_o], "O pairing changed")
    require(cfg["fixture"]["noise"] == noise, "noise variant changed")
    return dict(audit=audit, neighbors=neighbors, pair_S=pair_s, pair_O=pair_o,
                noise=noise)


def lock(root, out_dir, device="cuda", public_test=False):
    require(isinstance(root, Path) and isinstance(out_dir, Path), "paths required")
    require(device == "cuda" or (device == "cpu" and public_test),
            "formal lock requires CUDA FP32")
    require(not out_dir.exists() and not out_dir.is_symlink()
            and out_dir.parent.is_dir()
            and not out_dir.resolve().is_relative_to(REPO),
            "use a new output directory outside the repository")
    require(not out_dir.resolve().is_relative_to(root.resolve()),
            "output must be outside the old archive")
    env = fast.configure_fast(device, cpu_threads=6, batch_size=24)
    old = verify_old_archive(root)
    cfg = protocol()
    verify_sources(cfg, require_clean=not public_test)
    cfg["environment"] = env
    cfg["old_archive"] = dict(
        summary_sha256=old["summary_sha256"],
        binding_sha256=old["binding_sha256"],
        frozen_sha256=old["frozen_sha256"],
        calibration_sha256=old["calibration_sha256"],
        plan_pin=core.OLD_PLAN_PIN,
        analysis_sha256=old["analysis_sha256"],
        checkpoint_sha256=old["checkpoint_sha256"],
        probe_sha256=old["probe_sha256"],
    )
    cfg["preflight_note"] = "preflight is a separate stage; no optimizer updates"
    require(cfg.get("old", {}).get("summary_sha256") == old["summary_sha256"],
            "old summary anchor mismatch")
    out_dir.mkdir(mode=0o700)
    (out_dir / "locks").mkdir(mode=0o700)
    pin = _write_lock(out_dir / "protocol.json", cfg)
    _write_pin(out_dir / "protocol.sha256", pin)
    _claim(out_dir, "lock", pin)
    return dict(protocol_pin=pin, old_summary_sha256=old["summary_sha256"],
                old_binding_pin=old["binding_sha256"],
                old_analysis_sha256=old["analysis_sha256"],
                environment=env, optimizer_updates=0)


def _load_model(root, name, expected_sha):
    path = root / "train" / name
    require(path.is_file() and not path.is_symlink()
            and v1.digest(path) == expected_sha, f"checkpoint changed {name}")
    state = _load_safe_state(path)
    model = train723.f6.v1.SpatialWorldModel()
    model.load_state_dict(state)
    model.eval().requires_grad_(False)
    require(all(bool(torch.isfinite(p).all()) for p in model.parameters()),
            "nonfinite model")
    return model


def _load_probe(root, name, expected_sha, device):
    path = root / "probes" / name
    require(path.is_file() and not path.is_symlink()
            and v1.digest(path) == expected_sha, f"probe changed {name}")
    probe = _load_safe_probe(path)
    return tuple(t.to(device) for t in probe)


def _env_matches(protocol_cfg, env):
    a, b = protocol_cfg.get("environment", {}), env
    if not isinstance(a, dict) or set(a) != set(b):
        return False
    return all(a.get(key) == b.get(key) for key in set(a) | set(b))


def diagnose(root, out_dir, pin, device="cuda", public_test=False):
    require(device == "cuda" or (device == "cpu" and public_test),
            "formal diagnosis requires CUDA FP32")
    require(isinstance(root, Path) and isinstance(out_dir, Path), "paths required")
    require(out_dir.is_dir() and not out_dir.is_symlink(), "missing output directory")
    protocol_path = out_dir / "protocol.json"
    cfg = _read_lock(protocol_path, pin)
    require(cfg.get("version") == VERSION and cfg.get("base") == BASE,
            "unexpected protocol version")
    verify_sources(cfg, require_clean=not public_test)
    env = fast.configure_fast(device, cpu_threads=6, batch_size=24)
    require(_env_matches(cfg, env), "diagnosis environment changed")
    old = verify_old_archive(root, expected=cfg)
    # The precomputed old analysis is compared to the fresh aggregate extraction.
    require(core._json_digest(old["analysis"]) == cfg["old_archive"]["analysis_sha256"],
            "old analysis hash changed")
    start = perf_counter()
    fixture_start = perf_counter()
    base_case = core.make_base()
    observations = core.condition_observations(base_case)
    audit_start = perf_counter()
    fixture_info = _fixture_expected(cfg, base_case, observations)
    audit_wall = perf_counter() - audit_start
    baselines = core.verify_condition_baselines(base_case, observations)
    neighbors = core.neighbor_images_by_position()
    fixture_wall = perf_counter() - fixture_start
    pair_s, pair_o = fixture_info["pair_S"], fixture_info["pair_O"]
    _claim(out_dir, "diagnose", pin)
    per_seed = {}
    for seed in core.SEEDS:
        seed_arms = {}
        raw_by_cond = {cond: {} for cond in core.CONDITIONS}
        for arm in core.ARMS:
            name = f"{seed}-{arm}.pt"
            model_start = perf_counter()
            model = _load_model(root, name, cfg["old_archive"]["checkpoint_sha256"][name]).to(device)
            probe = _load_probe(root, name, cfg["old_archive"]["probe_sha256"][name], device)
            true_start = perf_counter()
            true_enc = core.encode_true_frames(model, base_case, device)
            true_frame_wall = perf_counter() - true_start
            black_l, black_h = core.black_baseline(model, device)
            h0 = core.h0_metrics(model, probe, base_case, observations,
                                 neighbors, device, batch_size=24)
            real = core.real_readout(model, probe, base_case, device)
            cond_results = {}
            rollout_decode_wall = 0.0
            intervention_wall = 0.0
            for cond in core.CONDITIONS:
                ev = core.evaluate_condition(
                    model, probe, base_case, observations[cond]["observed"],
                    pair_s, pair_o, true_enc, device, batch_size=24)
                require(ev["pp_native_equal"] and ev["tt_loop_equal"],
                        f"{seed}-{arm}-{cond}: intervention sanity failed")
                timing = ev["timing"]
                rollout_decode_wall += timing["rollout_and_decode_wall_s"]
                intervention_wall += timing["intervention_wall_s"]
                arrays = ev["arrays"]
                motion = core.summarize_motion(base_case, arrays, pair_s, pair_o)
                motion_masks = core.motion_masks_from_arrays(
                    base_case, arrays, pair_s, pair_o, steps=(0, 5))
                internal = core.summarize_internal_state(
                    model, arrays["learned"], arrays["hidden"], black_l, black_h, pair_s)
                iv = dict(ev["interventions"])
                iv["pp_native_equal"] = ev["pp_native_equal"]
                iv["tt_loop_equal"] = ev["tt_loop_equal"]
                iv_summary = core.summarize_interventions(iv, base_case, pair_s, pair_o)
                iv_masks = (core.intervention_masks(ev["interventions"], base_case,
                                                     pair_s, pair_o)
                            if cond == "clear" else None)
                cond_results[cond] = dict(
                    h0=h0[cond], motion=motion, motion_masks=motion_masks,
                    internal_state=internal, interventions=iv_summary,
                )
                if iv_masks is not None:
                    cond_results[cond]["intervention_masks"] = iv_masks
                raw_by_cond[cond][arm] = dict(
                    xy=arrays["xy"].cpu(), valid=arrays["valid"].cpu(),
                    hits=arrays["hits"].cpu(),
                    reject={k: arrays["reject"][k].cpu() for k in core.s723.REJECT_KEYS},
                )
                # Drop large per-chunk internal tensors as soon as summaries are built.
                del ev, arrays
            seed_arms[arm] = dict(
                conditions=cond_results, real_readout=real,
                cost=dict(model_wall_s=perf_counter() - model_start,
                          true_frame_encode_wall_s=true_frame_wall,
                          rollout_and_decode_wall_s=rollout_decode_wall,
                          intervention_wall_s=intervention_wall),
            )
            del model, probe, true_enc, black_l, black_h, h0, real
        transitions = core.motion_transitions(base_case, raw_by_cond, pair_s, pair_o)
        arm_transitions = {}
        # split transitions by condition is already stored; attach seed-wide.
        seed_entry = dict(seed=seed, arms=seed_arms, transitions=transitions)
        per_seed[str(seed)] = seed_entry
    full_decision = core.decide(per_seed)
    criteria = full_decision.pop("per_seed_reports")
    decision = full_decision
    fixture_data = dict(cfg["fixture"])
    # cuda peaks
    peak_allocated = peak_reserved = None
    if device == "cuda":
        peak_allocated = int(torch.cuda.max_memory_allocated())
        peak_reserved = int(torch.cuda.max_memory_reserved())
    total_wall = perf_counter() - start
    summary = dict(
        version=VERSION, commit=cfg["commit"], base=BASE,
        protocol_pin=pin,
        old_summary_sha256=cfg["old"]["summary_sha256"],
        old_commit=cfg["old"]["commit"],
        old_plan_pin=cfg["old"]["plan_pin"],
        old_binding_pin=cfg["old"]["binding_pin"],
        old_archive=cfg["old_archive"],
        rules=cfg["rules"], seeds=list(core.SEEDS), arms=list(core.ARMS),
        conditions=list(core.CONDITIONS), branches=list(core.BRANCHES),
        fixture=fixture_data, baselines=baselines,
        environment=env,
        model_count=20, seed_count=5, window_count=200, condition_count=3,
        sequences=12000, optimizer_updates=0, scoring_optimizer_updates=0,
        old_analysis=old["analysis"],
        per_seed=per_seed, criteria=criteria, decision=decision,
        cost=dict(
            wall_s=total_wall, fixture_wall_s=fixture_wall,
            audit_wall_s=audit_wall,
            model_wall_s=sum(a["cost"]["model_wall_s"]
                             for s in per_seed.values()
                             for a in s["arms"].values()),
            true_frame_encode_wall_s=sum(
                a["cost"]["true_frame_encode_wall_s"]
                for s in per_seed.values() for a in s["arms"].values()),
            rollout_and_decode_wall_s=sum(
                a["cost"]["rollout_and_decode_wall_s"]
                for s in per_seed.values() for a in s["arms"].values()),
            intervention_wall_s=sum(
                a["cost"]["intervention_wall_s"]
                for s in per_seed.values() for a in s["arms"].values()),
            peak_allocated_bytes=peak_allocated,
            peak_reserved_bytes=peak_reserved,
            device=device, batch=24, tail_batch=8),
    )
    # Check JSON safety before writing any aggregate file.
    json.dumps(summary, allow_nan=False)
    summary_path = out_dir / "summary.json"
    summary_pin = _write_lock(summary_path, summary)
    _write_pin(out_dir / "summary.sha256", summary_pin)
    manifest = dict(
        version=VERSION, protocol_pin=pin,
        old_summary_sha256=cfg["old"]["summary_sha256"],
        old_binding_pin=cfg["old"]["binding_pin"],
        old_analysis_sha256=cfg["old_archive"]["analysis_sha256"],
        files={"summary.json": summary_pin, "protocol.json": pin},
    )
    manifest_pin = _write_lock(out_dir / "manifest.json", manifest)
    _write_pin(out_dir / "manifest.sha256", manifest_pin)
    return dict(
        protocol_pin=pin, summary_pin=summary_pin, manifest_pin=manifest_pin,
        old_summary_sha256=cfg["old"]["summary_sha256"],
        old_binding_pin=cfg["old"]["binding_pin"],
        decision=dict(label=decision["label"],
                      cross_supported_routes=decision["cross_supported_routes"],
                      references=decision["references"],
                      training_permission=False,
                      v725_new_training_recommendation=decision[
                          "v725_new_training_recommendation"]),
        cost=summary["cost"], optimizer_updates=0, scoring_optimizer_updates=0,
        sequences=12000,
    )


def verify(out_dir, pin, manifest_pin):
    require(isinstance(out_dir, Path) and out_dir.is_dir() and not out_dir.is_symlink(),
            "missing output directory")
    cfg = _read_lock(out_dir / "protocol.json", pin)
    manifest = _read_lock(out_dir / "manifest.json", manifest_pin)
    require(manifest.get("version") == VERSION
            and manifest.get("protocol_pin") == pin
            and manifest.get("files", {}).get("protocol.json") == pin
            and manifest.get("old_summary_sha256")
            == cfg["old"]["summary_sha256"]
            and manifest.get("old_binding_pin") == cfg["old"]["binding_pin"]
            and manifest.get("old_analysis_sha256")
            == cfg["old_archive"]["analysis_sha256"],
            "manifest protocol chain mismatch")
    require(set(manifest.get("files", {})) == {"summary.json", "protocol.json"},
            "manifest file inventory changed")
    summary = _read_lock(out_dir / "summary.json",
                         manifest["files"]["summary.json"])
    require(summary.get("version") == VERSION
            and summary.get("commit") == cfg.get("commit")
            and summary.get("base") == BASE
            and summary.get("protocol_pin") == pin
            and summary.get("old_summary_sha256") == manifest.get("old_summary_sha256")
            == cfg["old"]["summary_sha256"]
            and summary.get("old_binding_pin") == manifest.get("old_binding_pin")
            == cfg["old"]["binding_pin"]
            and summary.get("old_plan_pin") == cfg["old"]["plan_pin"]
            and summary.get("old_commit") == cfg["old"]["commit"]
            and summary.get("old_archive", {}).get("analysis_sha256")
            == manifest.get("old_analysis_sha256"),
            "summary lock chain mismatch")
    require(summary.get("optimizer_updates") == 0
            and summary.get("scoring_optimizer_updates") == 0
            and summary.get("model_count") == 20
            and summary.get("seed_count") == 5
            and summary.get("window_count") == 200
            and summary.get("condition_count") == 3
            and summary.get("sequences") == 12000,
            "summary budget/inventory mismatch")
    require(summary.get("rules") == cfg["rules"], "summary rules changed")
    require(summary.get("fixture") == cfg["fixture"], "summary fixture changed")
    require(summary.get("environment") == cfg.get("environment"),
            "summary environment changed")
    require(summary.get("old_archive") == cfg.get("old_archive"),
            "summary old archive metadata changed")
    require(all(block.get("pixel_analytic_equal") is True
                and block.get("pixel_analytic_max_abs") == 0.0
                and block.get("static_hits") == 0
                and block.get("static_double") == 0
                for block in summary.get("baselines", {}).values())
            and set(summary.get("baselines", {})) == set(core.CONDITIONS),
            "summary baselines invalid")
    require(core._json_digest(summary["old_analysis"])
            == cfg["old_archive"]["analysis_sha256"],
            "summary old analysis hash mismatch")
    require(set(summary.get("per_seed", {})) == {str(s) for s in core.SEEDS},
            "summary seed table mismatch")
    expected_pairs = int(cfg["fixture"]["audit"]["paths"]) // 2
    require(expected_pairs == core.RULES["pairs"]
            or int(cfg["fixture"]["audit"]["paths"]) < core.RULES["windows"],
            "unexpected fixture pair denominator")
    for seed in core.SEEDS:
        row = summary["per_seed"][str(seed)]
        require(set(row["arms"]) == set(core.ARMS), "summary arm inventory")
        for arm in core.ARMS:
            require(set(row["arms"][arm]["conditions"]) == set(core.CONDITIONS),
                    "summary condition inventory")
            require("real_readout" in row["arms"][arm], "real readout missing")
            for cond in core.CONDITIONS:
                cblock = row["arms"][arm]["conditions"][cond]
                for step in ("1", "6"):
                    for key in ("S_valid", "S_double", "S_sep",
                                "O_valid", "O_double", "O_sep"):
                        require(len(cblock["motion_masks"][step][key]) == expected_pairs,
                                "motion mask denominator mismatch")
                if cond == "clear":
                    for branch in core.BRANCHES:
                        for key in ("S_valid", "S_double", "S_sep",
                                    "O_valid", "O_double", "O_sep"):
                            require(len(cblock["intervention_masks"][branch][key])
                                    == expected_pairs,
                                    "intervention mask denominator mismatch")
    full = core.decide(summary["per_seed"])
    recomputed_criteria = full.pop("per_seed_reports")
    require(full == summary["decision"], "decision recomputation mismatch")
    require(recomputed_criteria == summary["criteria"], "criteria recomputation mismatch")
    json.dumps(summary, allow_nan=False)
    _claim(out_dir, "verify", pin)
    verification = dict(
        version=VERSION, protocol_pin=pin, manifest_pin=manifest_pin,
        summary_pin=manifest["files"]["summary.json"],
        verified=True, recomputed_decision=summary["decision"],
        optimizer_updates=0, inference_repeated=False,
        old_archive_reads=0,
    )
    out_path = out_dir / "verification.json"
    verification_pin = _write_lock(out_path, verification)
    _write_pin(out_dir / "verification.sha256", verification_pin)
    return dict(verified=True, verification_pin=verification_pin,
                protocol_pin=pin, manifest_pin=manifest_pin,
                summary_pin=manifest["files"]["summary.json"],
                decision=dict(label=summary["decision"]["label"],
                              cross_supported_routes=summary["decision"][
                                  "cross_supported_routes"],
                              references=summary["decision"]["references"],
                              training_permission=False,
                              v725_new_training_recommendation=summary["decision"][
                                  "v725_new_training_recommendation"]),
                optimizer_updates=0, inference_repeated=False)


def main(argv=None):
    parser = argparse.ArgumentParser(prog="motion_v724_run")
    sub = parser.add_subparsers(dest="stage", required=True)
    sub.add_parser("self-test")
    p = sub.add_parser("preflight")
    p.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    p = sub.add_parser("lock")
    p.add_argument("--root", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--device", choices=("cpu", "cuda"), default="cuda")
    p = sub.add_parser("diagnose")
    p.add_argument("--root", type=Path, required=True)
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
        result = lock(args.root, args.out, args.device)
    elif args.stage == "diagnose":
        result = diagnose(args.root, args.out, args.pin, args.device)
    else:
        result = verify(args.out, args.pin, args.manifest_pin)
    print(json.dumps(result, allow_nan=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
