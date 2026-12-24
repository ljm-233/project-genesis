# SPDX-FileCopyrightText: 2026 ljm-233
# SPDX-License-Identifier: AGPL-3.0-only
"""V7.4.1 frozen mechanism diagnostic: probes, latents and gradient conflict."""
from collections import Counter
from hashlib import sha256
from itertools import product
from math import exp, hypot, log
from time import perf_counter

import torch

from experiments import motion_v2_data as base_data
from experiments import motion_v61_score as readout
from experiments import motion_v710 as v710
from experiments import motion_v740_data as d740
from experiments import motion_v740_score as s740
from experiments import motion_v740_train as tr740
from experiments import two_frame_motion as v1
from experiments.motion_v2_data import require

VERSION = "genesis-motion-v7.4.1"
BASE_V740 = "3160110cc595143c1663b66e5ed1466f668c14d0"
NAV_BASE = "28d02e3b590b90f2b7beddabc1e9bc0691ed2ec0"
V740_AGGREGATE_SHA256 = (
    "4577b92eadbefa2dcff2cef18610c2ade3cb21f9620c7fcc95526e437dad6ea1")
ORIGINS_CAL = ((41, 55), (81, 70))
ORIGINS_EVAL = ((54, 84), (70, 44))
BLOCKS = ORIGINS_CAL + ORIGINS_EVAL
CAL_HASH = "a33a5d93ab0baac117e120b8d496feeac10e94750ec3902bf461f2820c85c186"
EVAL_HASH = "a7b6f5c1d0928b2ab34cf790e9839d64745dbb461d5f6dbae74ff32e2b905316"
SEEDS = (1, 2, 3, 4, 5)
ARMS = ("A", "B", "C", "I")
TRAINED_ARMS = ("A", "B", "C")
SOURCES = ("F", "R", "Z")
TIMES = tuple(range(10))
MAIN_TIME = 7
FEATURE_DIM = 152
CLASSES = 8
HISTORY = d740.HISTORY
HORIZON = d740.HORIZON
RIDGE_LAMBDA_FACTOR = 0.01
STANDARD_DEVIATION_FLOOR = 1e-10
RADIUS_M = s740.RADIUS_M
MODEL_BATCH = 16
MIN_W = 32
MIN_F0_R7 = 192
MAX_Z7 = 64
MIN_F7_ALL = 192
MIN_DIFFERENCE = 26
MIN_SEEDS = 4
MAIN_RULES = dict(
    min_w=MIN_W, min_f0_r7=MIN_F0_R7, max_z7=MAX_Z7,
    min_f7_all=MIN_F7_ALL, min_difference=MIN_DIFFERENCE,
    min_seeds=MIN_SEEDS, recoverable_fraction=[3, 4],
    transfer_fraction=[3, 4], transfer_gap_fraction=[1, 10],
    main_time=MAIN_TIME, training_authorized=False,
)

VELOCITIES = d740.VELOCITIES
_LABEL_SPEED, _LABEL_DIRECTION = [], []
for _u, _v in VELOCITIES:
    _norm = hypot(_u, _v)
    _LABEL_SPEED.append(0 if _norm / 2.0 == 0.5 else 1)
    if _u > 0:
        _LABEL_DIRECTION.append(0)
    elif _u < 0:
        _LABEL_DIRECTION.append(1)
    elif _v > 0:
        _LABEL_DIRECTION.append(2)
    else:
        _LABEL_DIRECTION.append(3)
LABEL_SPEED = tuple(_LABEL_SPEED)
LABEL_DIRECTION = tuple(_LABEL_DIRECTION)
SPEED_NAMES = ("slow", "fast")
DIRECTION_NAMES = ("+x", "-x", "+y", "-y")


def block(x, y):
    return [d740.path(x + i, y + j, u, v)
            for i, j in product(range(4), repeat=2)
            for u, v in VELOCITIES]


def cal_paths():
    return block(*ORIGINS_CAL[0]) + block(*ORIGINS_CAL[1])


def eval_paths():
    return block(*ORIGINS_EVAL[0]) + block(*ORIGINS_EVAL[1])


def pairs_for(paths):
    pairs = d740.pairs_for(len(paths))
    d740.verify_pairs(paths, pairs["S"], "S")
    d740.verify_pairs(paths, pairs["O"], "O")
    return pairs


_OLD_GEOMETRY = None


def geometry_audit():
    global _OLD_GEOMETRY
    groups = [block(*origin) for origin in BLOCKS]
    old_paths = d740.paths_for(range(8)) + d740.parity()
    old_six = {path[i:i + 6] for path in old_paths for i in range(11)}
    old_frames = {base_data.frame_hash(point)
                  for path in old_paths for point in path}
    seen = set()
    all_paths = []
    group_hashes = []
    for index, group in enumerate(groups):
        points = sorted({point for path in group for point in path})
        hashes = {base_data.frame_hash(point) for point in points}
        require(len(hashes) == len(points) and hashes.isdisjoint(seen),
                f"block {index} frame overlap or collision")
        seen |= hashes
        group_hashes.append(base_data.ordered_hash(group))
        require(torch.equal(
            v1.pixel_position(v1.images(points)),
            torch.tensor(points, dtype=torch.double) / 2.0),
            "pixel centre mismatch")
        require(not any(path[:6] in old_six for path in group),
                "old six-frame overlap")
        for j in range(16):
            phases = Counter((path[j][0] % 4, path[j][1] % 4, k % 8)
                             for k, path in enumerate(group))
            require(len(phases) == 128 and max(phases.values()) == 1,
                    "phase coverage mismatch")
        all_paths.extend(group)
    require(len(seen) == 1344, "unique frame count")
    require(len({path[:6] for path in all_paths}) == 512,
            "ordered prefix uniqueness")
    require(len(seen & old_frames) == 336, "old frame overlap count")
    require(base_data.ordered_hash(groups[0] + groups[1]) == CAL_HASH,
            "CAL ordered hash mismatch")
    require(base_data.ordered_hash(groups[2] + groups[3]) == EVAL_HASH,
            "EVAL ordered hash mismatch")
    # pairwise block disjointness was enforced while building seen.
    return dict(
        blocks=[list(x) for x in ORIGINS_CAL + ORIGINS_EVAL],
        cal_ordered_hash=CAL_HASH, eval_ordered_hash=EVAL_HASH,
        cal_rows=256, eval_rows=256, unique_frames=len(seen),
        old_frame_overlap=336, old_six_prefix_overlap=0,
        unique_prefixes=512, frame_side=64, history=HISTORY,
        horizon=HORIZON, phase_classes=8, phases=16,
        group_hashes=group_hashes, pixel_centres_ok=True,
        physics="eight fixed translations; no contacts",
    )


def velocity_index(path):
    value = d740.velocity_half(path)
    matches = [index for index, velocity in enumerate(VELOCITIES)
               if velocity == value]
    require(len(matches) == 1, "velocity not in fixed classes")
    return matches[0]


def labels_for(paths):
    return torch.tensor([velocity_index(path) for path in paths],
                        dtype=torch.long)


def one_hot(labels):
    require(labels.ndim == 1 and labels.dtype == torch.long,
            "labels shape")
    require(int(labels.min()) >= 0 and int(labels.max()) < CLASSES,
            "labels range")
    return torch.nn.functional.one_hot(labels, CLASSES).double()


def make_base(paths, strict_n=True):
    n = len(paths)
    if strict_n:
        require(n == 256, "expected 256 rows")
    else:
        require(n > 0 and n % 8 == 0, "public sample size")
    pairs = pairs_for(paths)
    clear = d740.history_images(paths)
    future = d740.future_images(paths, HORIZON)
    center = torch.tensor([p[5] for p in paths], dtype=torch.double) / 2.0
    velocity = torch.tensor(
        [(p[5][0] - p[4][0], p[5][1] - p[4][1]) for p in paths],
        dtype=torch.double) / 2.0
    speed = velocity.norm(dim=1)
    require(bool(((speed == 0.5) | (speed == 1.0)).all()),
            "unexpected speed")
    targets = torch.stack(
        [center + h * velocity for h in range(1, HORIZON + 1)], 1)
    truth = torch.tensor(
        [[paths[i][5 + h] for i in range(n)]
         for h in range(1, HORIZON + 1)], dtype=torch.double
    ).permute(1, 0, 2) / 2.0
    require(torch.equal(targets, truth), "analytic target mismatch")
    labels = labels_for(paths)
    return dict(
        paths=paths, n=n, pairs_S=pairs["S"], pairs_O=pairs["O"],
        clear=clear, future=future, center=center, velocity=velocity,
        speed=speed, slow=speed == 0.5, targets=targets,
        labels=labels,
    )


def baseline_checks(base):
    targets = base["targets"]
    analytic_valid = torch.isfinite(targets).all(-1)
    analytic_hits = analytic_valid & (
        (targets - targets).norm(dim=-1) <= RADIUS_M)
    hist = base["clear"]
    last = v1.pixel_position((hist[:, 5] > 0.5).float()).double()
    prev = v1.pixel_position((hist[:, 4] > 0.5).float()).double()
    velocity = last - prev
    pixel = torch.stack(
        [last + h * velocity for h in range(1, HORIZON + 1)], 1)
    pixel_valid = torch.isfinite(pixel).all(-1)
    pixel_hits = pixel_valid & (
        (pixel - targets).norm(dim=-1) <= RADIUS_M)
    static = last[:, None, :].expand(-1, HORIZON, -1)
    static_hits = (static - targets).norm(dim=-1) <= RADIUS_M
    total = base["n"] * HORIZON
    result = dict(
        ok=bool(analytic_valid.all() and analytic_hits.all()
                and pixel_valid.all() and pixel_hits.all()
                and not static_hits.any()),
        total=total, analytic_hits=int(analytic_hits.sum()),
        pixel_cv_hits=int(pixel_hits.sum()),
        static_hits=int(static_hits.sum()),
    )
    require(result["ok"], "public baseline anomaly")
    return result


def sketch(z):
    require(torch.is_tensor(z) and z.ndim == 4
            and z.shape[1] == 16 and z.shape[2:] == (32, 32),
            "state shape for sketch")
    x = z.detach().double().flatten(2)
    means = x.mean(2)
    products = x @ x.transpose(1, 2) / x.size(2)
    i, j = torch.triu_indices(x.size(1), x.size(1), device=x.device)
    out = torch.cat((means, products[:, i, j]), 1)
    require(out.ndim == 2 and out.shape[1] == FEATURE_DIM,
            "sketch dimension")
    require(bool(torch.isfinite(out).all()), "nonfinite sketch")
    return out


def _check_probe(probe):
    keys = {"version", "n", "feature_dim", "classes", "keep", "mean",
            "std", "columns", "target_mean", "weight", "ridge",
            "constant", "source"}
    require(isinstance(probe, dict) and set(probe) == keys,
            "probe fields")
    require(probe["version"] == VERSION and probe["feature_dim"] == 152
            and probe["classes"] == 8 and type(probe["n"]) is int
            and probe["n"] > 0 and probe["source"] in SOURCES,
            "probe metadata")
    keep = probe["keep"]
    mean = probe["mean"]
    std = probe["std"]
    target = probe["target_mean"]
    weight = probe["weight"]
    require(torch.is_tensor(keep) and keep.dtype == torch.bool
            and keep.shape == (152,), "probe keep mask")
    for tensor, shape, name in ((mean, (152,), "mean"),
                                (std, (152,), "std"),
                                (target, (8,), "target_mean")):
        require(torch.is_tensor(tensor) and tensor.dtype == torch.float64
                and tensor.shape == shape, f"probe {name}")
        require(bool(torch.isfinite(tensor).all()), f"probe {name} finite")
    columns = probe["columns"]
    require(isinstance(columns, list)
            and all(type(x) is int for x in columns)
            and columns == torch.nonzero(keep).flatten().tolist(),
            "probe columns")
    require(torch.is_tensor(weight) and weight.dtype == torch.float64
            and weight.shape == (len(columns), 8),
            "probe weight shape")
    require(bool(torch.isfinite(weight).all()), "probe weight finite")
    require(type(probe["constant"]) is bool
            and probe["constant"] == (len(columns) == 0),
            "probe constant flag")
    require(isinstance(probe["ridge"], float)
            and probe["ridge"] == 0.01 * probe["n"], "probe ridge")


def fit_ridge(x, y, source="F"):
    require(torch.is_tensor(x) and torch.is_tensor(y), "ridge tensors")
    require(x.device.type == "cpu" and y.device.type == "cpu"
            and x.dtype == torch.float64 and y.dtype == torch.float64,
            "ridge requires CPU float64")
    require(x.ndim == 2 and x.shape[1] == FEATURE_DIM and y.ndim == 2
            and y.shape == (len(x), 8), "ridge shapes")
    require(bool(torch.isfinite(x).all()) and bool(torch.isfinite(y).all()),
            "ridge nonfinite input")
    mean = x.mean(0)
    std = x.std(0, correction=0)
    keep = std > STANDARD_DEVIATION_FLOOR
    columns = torch.nonzero(keep).flatten().tolist()
    target_mean = y.mean(0)
    if columns:
        a = (x[:, keep] - mean[keep]) / std[keep]
        lhs = (a.T @ a
               + RIDGE_LAMBDA_FACTOR * len(x)
               * torch.eye(len(columns), dtype=torch.float64))
        rhs = a.T @ (y - target_mean)
        weight = torch.linalg.solve(lhs, rhs)
    else:
        weight = torch.zeros((0, 8), dtype=torch.float64)
    probe = dict(
        version=VERSION, n=len(x), feature_dim=FEATURE_DIM,
        classes=8, keep=keep.clone(), mean=mean.clone(),
        std=std.clone(), columns=columns,
        target_mean=target_mean.clone(), weight=weight.clone(),
        ridge=float(RIDGE_LAMBDA_FACTOR * len(x)),
        constant=not columns, source=source,
    )
    _check_probe(probe)
    return probe


def apply_ridge(probe, x):
    _check_probe(probe)
    require(torch.is_tensor(x) and x.device.type == "cpu"
            and x.dtype == torch.float64 and x.ndim == 2
            and x.shape[1] == FEATURE_DIM, "ridge eval shape")
    require(bool(torch.isfinite(x).all()), "ridge eval nonfinite")
    if probe["constant"]:
        scores = probe["target_mean"].unsqueeze(0).expand(len(x), 8)
    else:
        keep = probe["keep"]
        a = (x[:, keep] - probe["mean"][keep]) / probe["std"][keep]
        scores = a @ probe["weight"] + probe["target_mean"]
    require(bool(torch.isfinite(scores).all()), "ridge scores nonfinite")
    top = scores.max(1).values
    tie_mask = (scores == top[:, None]).sum(1) > 1
    tie_count = int(tie_mask.sum())
    ordered = scores.sort(dim=1, descending=True).values
    margins = ordered[:, 0] - ordered[:, 1]
    pred = (scores == top[:, None]).to(torch.long).argmax(1)
    return dict(scores=scores, pred=pred, tie_count=tie_count,
                margins=margins, tie_mask=tie_mask)


def metrics_from_confusion(confusion):
    require(isinstance(confusion, list) and len(confusion) == 8
            and all(isinstance(row, list) and len(row) == 8
                    and all(type(v) is int and v >= 0 for v in row)
                    for row in confusion), "confusion 8x8")
    total = sum(map(sum, confusion))
    hits = sum(confusion[i][i] for i in range(8))
    speed = sum(confusion[t][p] for t in range(8) for p in range(8)
                if LABEL_SPEED[t] == LABEL_SPEED[p])
    direction = sum(confusion[t][p] for t in range(8) for p in range(8)
                    if LABEL_DIRECTION[t] == LABEL_DIRECTION[p])
    return dict(n=total, hits=hits, speed_hits=speed,
                direction_hits=direction)


def probe_metrics(result, labels):
    pred = result["pred"]
    require(pred.shape == labels.shape and len(pred) == len(labels),
            "probe label shape")
    confusion = [[int(((labels == t) & (pred == p)).sum())
                  for p in range(8)] for t in range(8)]
    base = metrics_from_confusion(confusion)
    margins = result["margins"]
    return dict(
        **base, tie_count=int(result["tie_count"]),
        margin_min=float(margins.min()) if len(margins) else None,
        margin_mean=float(margins.mean()) if len(margins) else None,
        margin_max=float(margins.max()) if len(margins) else None,
        confusion=confusion,
    )


def evaluate_probe(probe, x, labels):
    result = apply_ridge(probe, x)
    metrics = probe_metrics(result, labels)
    return result["pred"], metrics


def _probe_sha(probe):
    digest = sha256()
    tr740._hash_update(digest, probe)
    return digest.hexdigest()


def validate_probe_slots(probes, labels=None):
    require(isinstance(probes, dict)
            and set(probes) == {str(t) for t in TIMES},
            "probe time slots")
    total = 0
    for t in TIMES:
        block = probes[str(t)]
        require(isinstance(block, dict) and set(block) == set(SOURCES),
                "probe source slots")
        for source in SOURCES:
            _check_probe(block[source])
            require(block[source]["source"] == source,
                    f"probe source mismatch {t}/{source}")
            total += 1
    require(total == 30, "probe slot count")
    return total


def save_probes(path, probes):
    validate_probe_slots(probes)
    with path.open("xb") as stream:
        torch.save(probes, stream)
    path.chmod(0o400)
    return v1.digest(path)


def load_probes(path, digest):
    require(path.is_file() and not path.is_symlink()
            and v1.digest(path) == digest, "probe file digest")
    probes = torch.load(path, map_location="cpu", weights_only=True)
    validate_probe_slots(probes)
    return probes


def _record(digest, name, tensor):
    digest.update(name.encode())
    digest.update(bytes(tensor.detach().cpu().contiguous()
                        .reshape(-1).view(torch.uint8).tolist()))


def _time_match_channel(pred, truth, last, indices):
    n = pred.shape[0]
    p = pred[:, :, indices].double().reshape(n, HORIZON, -1)
    t = truth[:, :, indices].double().reshape(n, HORIZON, -1)
    r = last[:, indices].double().reshape(n, 1, -1)
    d = p.shape[-1]
    pp = p.square().mean(-1)
    tt = t.square().mean(-1)
    gram = torch.bmm(p, t.transpose(1, 2))
    mse = (pp[:, :, None] + tt[:, None, :] - 2 * gram / d).clamp_min(0)
    min_value, nearest = mse.min(2)
    ties = (mse == min_value[:, :, None]).sum(2) > 1
    confusion = [[0] * HORIZON for _ in range(HORIZON)]
    offsets = Counter()
    tie_by_h = [0] * HORIZON
    for i in range(n):
        for h in range(HORIZON):
            if bool(ties[i, h]):
                tie_by_h[h] += 1
                continue
            k = int(nearest[i, h])
            confusion[h][k] += 1
            offsets[k - h] += 1
    correct = mse[:, torch.arange(HORIZON), torch.arange(HORIZON)]
    rr = (r - t).square().mean(-1)
    ratio = torch.where(rr > 0, correct / rr,
                        torch.full_like(correct, float("nan")))
    finite_ratio = ratio[torch.isfinite(ratio)]
    def med(tensor):
        return float(tensor.median()) if tensor.numel() else None
    return dict(
        n=n, feature_dim=d, confusion=confusion,
        tie_count=int(ties.sum()), tie_by_horizon=tie_by_h,
        offset_counts={str(k): int(v) for k, v in sorted(offsets.items())},
        offset_mean=(sum(k * v for k, v in offsets.items())
                     / sum(offsets.values()) if offsets else None),
        correct_mse_mean=float(correct.mean()),
        correct_mse_median=med(correct),
        repeat_mse_mean=float(rr.mean()),
        repeat_mse_median=med(rr),
        ratio_mean=(float(finite_ratio.mean())
                    if finite_ratio.numel() else None),
        ratio_median=(float(finite_ratio.median())
                      if finite_ratio.numel() else None),
        zero_repeat_count=int((rr == 0).sum()),
        correct_tied_count=int(((correct == mse.min(2).values)
                                & ties).sum()),
    )


def _nearest_control(pred, truth, indices):
    n = pred.shape[0]
    p = pred[:, :, indices].double().reshape(n, HORIZON, -1)
    t = truth[:, :, indices].double().reshape(n, HORIZON, -1)
    d = p.shape[-1]
    pp = p.square().mean(-1)
    tt = t.square().mean(-1)
    mse = (pp[:, :, None] + tt[:, None, :]
           - 2 * torch.bmm(p, t.transpose(1, 2)) / d).clamp_min(0)
    min_value, nearest = mse.min(2)
    ties = (mse == min_value[:, :, None]).sum(2) > 1
    confusion = [[0] * HORIZON for _ in range(HORIZON)]
    for i in range(n):
        for h in range(HORIZON):
            if not bool(ties[i, h]):
                confusion[h][int(nearest[i, h])] += 1
    correct = int(((nearest == torch.arange(HORIZON)[None, :])
                   & ~ties).sum())
    return dict(confusion=confusion, tie_count=int(ties.sum()),
                nearest_correct_count=correct)


def time_match_summary(pred, truth, last_z):
    """Compare H1-H10 predictions with H1-H10 true encodings."""
    n = pred.shape[0]
    require(pred.ndim == 5 and pred.shape[1] == HORIZON
            and pred.shape[2] == 16 and pred.shape[3:] == (32, 32)
            and truth.shape == pred.shape
            and last_z.shape == (n, 16, 32, 32), "time match shapes")
    raw = _time_match_channel(pred, truth, last_z, slice(0, 4))
    learned = _time_match_channel(pred, truth, last_z, slice(4, 16))
    controls = {}
    for name, indices in (("raw4", slice(0, 4)),
                          ("learned12", slice(4, 16))):
        t = truth[:, :, indices].double().reshape(n, HORIZON, -1)
        p = pred[:, :, indices].double().reshape(n, HORIZON, -1)
        l = last_z[:, indices].double().reshape(n, 1, -1).expand(
            -1, HORIZON, -1)
        zero = torch.zeros_like(p)
        controls[name] = dict(
            true_to_true=_nearest_control(t, t, slice(None)),
            constant_zero=_nearest_control(zero, t, slice(None)),
            repeat_last=_nearest_control(l, t, slice(None)),
        )
        ties = controls[name]["true_to_true"]["tie_count"]
        controls[name]["truth_indistinguishable"] = bool(ties > 0 or
                                                          int(t.square().mean()) == 0)
    return dict(raw4=raw, learned12=learned, controls=controls)


def dispersion(matrix, pairs_s):
    require(torch.is_tensor(matrix) and matrix.ndim == 2
            and matrix.device.type == "cpu" and matrix.dtype == torch.float64,
            "dispersion matrix")
    require(bool(torch.isfinite(matrix).all()) and len(matrix) == 256,
            "dispersion finite rows")
    n, d = matrix.shape
    centered = matrix - matrix.mean(0, keepdim=True)
    gram = centered @ centered.T / (n * d)
    eig = torch.linalg.eigvalsh(gram)
    max_eig = float(eig.max().item())
    tol = 1e-12 * max(1.0, max_eig)
    min_eig = float(eig.min().item())
    require(min_eig >= -tol, "negative eigenvalue beyond rounding")
    eig = eig.clamp_min(0)
    trace = float(eig.sum().item())
    constant = bool(trace <= 0.0)
    if constant:
        effective = None
    else:
        probs = eig[eig > 0] / trace
        effective = float(exp(-float((probs * probs.log()).sum())))
    if pairs_s:
        diffs = torch.stack([matrix[i] - matrix[j] for i, j in pairs_s])
        pair_mean = float(diffs.square().mean())
    else:
        pair_mean = None
    return dict(
        n=n, feature_dim=d, trace=trace, effective_rank=effective,
        constant=constant, min_eigen=min_eig, max_eigen=max_eig,
        rounding_tolerance=tol, negative_below_tolerance=0,
        s_pair_count=len(pairs_s), s_pair_mean_sq_diff=pair_mean,
    )


def contraction_summary(latents, pairs_s):
    n = latents["F_states"].shape[0]
    out = {}
    for source, key in (("F", "F_states"), ("R", "R_states"),
                        ("prediction", "preds"), ("truth", "true_enc")):
        states = latents[key]
        require(states.shape[:2] == (n, HORIZON), source)
        out[source] = {}
        for t in range(HORIZON):
            out[source][str(t)] = {}
            # Pixel-unshuffle channels exist only in visual latents.
            subsets = (("memory16", slice(None)),) if source in ("F", "R") else (
                ("raw4", slice(0, 4)), ("learned12", slice(4, 16)))
            for name, indices in subsets:
                matrix = states[:, t, indices].double().reshape(n, -1)
                out[source][str(t)][name] = dispersion(matrix, pairs_s)
    return out


def decode_latents(latents, probe, device):
    require(torch.is_tensor(latents), "latent forecast")
    probe_dev = s740._probe_on(probe, device)
    energy = readout.template_energy(probe_dev)
    z = latents.reshape(-1, *latents.shape[-3:])
    xy, valid, flags = s740._decode_prediction(z, probe_dev, energy)
    return (xy.reshape(len(latents), HORIZON, 2),
            valid.reshape(len(latents), HORIZON),
            {k: flags[k].reshape(len(latents), HORIZON)
             for k in s740.REJECT_KEYS})


def extract_model(model, base, device="cpu", batch_size=MODEL_BATCH,
                  readout_probe=None, collect=False):
    """Run F/R/Z streams and optional coordinate readout on one public base.

    F uses only history; R consumes true x_t in order up to t; Z encodes x_t.
    """
    require(not model.training and not any(p.requires_grad
                                           for p in model.parameters()),
            "model must be frozen eval")
    require(base["n"] % batch_size == 0, "batch division")
    n = base["n"]
    history = base["clear"]
    future = base["future"]
    features = {source: [[] for _ in range(HORIZON)]
                for source in ("F", "R", "Z")}
    coord = None if readout_probe is None else dict(
        xy=[], valid=[], hits=[],
        reject={k: [] for k in s740.REJECT_KEYS})
    true_readout = None
    if readout_probe is not None:
        true_readout = dict(total=n * HORIZON, valid=0, hits=0,
                            rejections={k: 0 for k in s740.REJECT_KEYS})
    latents = None
    if collect:
        latents = dict(
            F_states=[], R_states=[], preds=[], true_enc=[], last_z=[])
    probe_dev = (None if readout_probe is None
                 else s740._probe_on(readout_probe, device))
    energy = (None if probe_dev is None
              else readout.template_energy(probe_dev))
    with torch.inference_mode():
        for start in range(0, n, batch_size):
            end = min(start + batch_size, n)
            h = history[start:end].to(device)
            trace = tr740.rollout(model, h, horizon=HORIZON, cut=None)
            native = model(h, HORIZON, actions=None)
            require(torch.equal(torch.stack(trace["preds"], 1), native),
                    "rollout does not match native forward")
            f_states = trace["states"]
            z0 = model.encode_frame(h[:, -1])
            fut = future[start:end].to(device)
            fut_enc = model.encode_frame(fut.flatten(0, 1)).reshape(
                end - start, HORIZON, 16, 32, 32)
            true_enc = torch.cat((z0[:, None], fut_enc[:, :HORIZON - 1]), 1)
            r_states = [f_states[0]]
            require(torch.equal(f_states[0], r_states[0]), "m0 mismatch")
            for t in range(1, HORIZON):
                r_states.append(model._update(true_enc[:, t],
                                              r_states[-1], None))
            for t in range(HORIZON):
                features["F"][t].append(sketch(f_states[t]).cpu())
                features["R"][t].append(sketch(r_states[t]).cpu())
                features["Z"][t].append(sketch(true_enc[:, t]).cpu())
            preds = torch.stack(trace["preds"], 1).detach()
            if probe_dev is not None:
                flat_preds = preds.reshape(-1, 16, 32, 32)
                xy, valid, flags = s740._decode_prediction(
                    flat_preds, probe_dev, energy)
                xy = xy.reshape(end - start, HORIZON, 2)
                valid = valid.reshape(end - start, HORIZON)
                target = base["targets"][start:end].double()
                hits = valid & ((xy - target).norm(dim=-1) <= RADIUS_M)
                coord["xy"].append(xy)
                coord["valid"].append(valid)
                coord["hits"].append(hits)
                for key in s740.REJECT_KEYS:
                    coord["reject"][key].append(
                        flags[key].reshape(end - start, HORIZON))
                f_xy, f_valid, f_flags = s740._decode_prediction(
                    fut_enc.reshape(-1, 16, 32, 32), probe_dev, energy)
                f_xy = f_xy.reshape(end - start, HORIZON, 2)
                f_valid = f_valid.reshape(end - start, HORIZON)
                f_hits = f_valid & (
                    (f_xy - target).norm(dim=-1) <= RADIUS_M)
                true_readout["valid"] += int(f_valid.sum())
                true_readout["hits"] += int(f_hits.sum())
                for key in s740.REJECT_KEYS:
                    true_readout["rejections"][key] += int(
                        f_flags[key].sum())
            if collect:
                latents["F_states"].append(f_states_stack(f_states).cpu())
                latents["R_states"].append(
                    torch.stack(r_states, 1).detach().cpu())
                latents["preds"].append(preds.cpu())
                latents["true_enc"].append(fut_enc.detach().cpu())
                latents["last_z"].append(z0.detach().cpu())
    out = dict(features={source: [torch.cat(features[source][t], 0)
                                  for t in range(HORIZON)]
                         for source in ("F", "R", "Z")})
    if coord is not None:
        out["coord"] = dict(
            xy=torch.cat(coord["xy"], 0),
            valid=torch.cat(coord["valid"], 0),
            hits=torch.cat(coord["hits"], 0),
            reject={k: torch.cat(coord["reject"][k], 0)
                    for k in s740.REJECT_KEYS},
        )
        total = true_readout["total"]
        true_readout["all_valid"] = bool(true_readout["valid"] == total)
        true_readout["all_hit"] = bool(true_readout["hits"] == total)
        true_readout["ok"] = bool(true_readout["all_valid"]
                                  and true_readout["all_hit"])
        out["true_readout"] = true_readout
    if collect:
        out["latents"] = {
            key: torch.cat(value, 0) for key, value in latents.items()}
    out["m0_equal"] = True
    return out


def f_states_stack(states):
    return torch.stack(states, 1)


def state_codes(valid, hits):
    require(valid.dtype == torch.bool and hits.dtype == torch.bool
            and valid.shape == hits.shape, "state shape")
    require(not bool((hits & ~valid).any()),
            "hits outside valid rows")
    code = torch.full(valid.shape, 2, dtype=torch.long)
    code[valid] = 1
    code[hits] = 0
    return code


def _readout_ok(readout):
    return bool(
        isinstance(readout, dict)
        and readout.get("total") == 2560
        and type(readout.get("valid")) is int
        and type(readout.get("hits")) is int
        and 0 <= readout["valid"] <= 2560
        and 0 <= readout["hits"] <= readout["valid"]
        and readout.get("all_valid") == (readout["valid"] == 2560)
        and readout.get("all_hit") == (readout["hits"] == 2560)
        and readout.get("ok") == (readout.get("all_valid") is True
                                  and readout.get("all_hit") is True)
        and isinstance(readout.get("rejections"), dict)
        and set(readout["rejections"]) == set(s740.REJECT_KEYS)
        and all(type(v) is int and v >= 0
                for v in readout["rejections"].values()))



def _count_state(codes):
    return dict(hit=int((codes == 0).sum()),
                valid_miss=int((codes == 1).sum()),
                reject=int((codes == 2).sum()))


def coordinate_summary(coord, base):
    arrays = dict(xy=coord["xy"], valid=coord["valid"],
                  hits=coord["hits"], reject=coord["reject"])
    frozen = s740.summarize_condition(arrays, base)
    step = coord["hits"].shape[1]
    states = {}
    for i in range(step):
        codes = state_codes(coord["valid"][:, i], coord["hits"][:, i])
        states[str(i + 1)] = dict(
            overall=_count_state(codes),
            slow=_count_state(codes[base["slow"]]),
            fast=_count_state(codes[~base["slow"]]),
        )
    return dict(frozen=frozen, states=states)


def main_counts_from_B(coord, probes, base):
    """Integer cross tables for B, including W, probe and step-motion states."""
    valid = coord["valid"]
    hits = coord["hits"]
    h7_codes = state_codes(valid[:, 6], hits[:, 6])
    h8_codes = state_codes(valid[:, 7], hits[:, 7])
    W = h8_codes != 0
    w_size = int(W.sum())
    probe_hits = {name: probes[name] for name in
                  ("F0", "R7", "F7", "X7", "Z7")}
    F7 = probe_hits["F7"]
    X7 = probe_hits["X7"]
    F7_W = int(F7[W].sum())
    X7_W = int(X7[W].sum())
    tf = [[0, 0], [0, 0]]
    for f in (0, 1):
        for x in (0, 1):
            tf[f][x] = int((W & (F7 == bool(f))
                            & (X7 == bool(x))).sum())
    by_state_speed = {}
    for cap_state, code in (("hit", 0), ("valid_miss", 1), ("reject", 2)):
        for speed_index, speed_name in enumerate(SPEED_NAMES):
            mask_state = (h8_codes == code) & (
                base["slow"] if speed_index == 0 else ~base["slow"])
            by_state_speed[f"{cap_state}_{speed_name}"] = dict(
                n=int(mask_state.sum()),
                F7=int(F7[mask_state].sum()),
                X7=int(X7[mask_state].sum()),
            )
    step_state = torch.full((base["n"],), 2, dtype=torch.long)
    both = valid[:, 6] & valid[:, 7]
    pred_step = coord["xy"][:, 7] - coord["xy"][:, 6]
    step_err = (pred_step - base["velocity"]).norm(dim=-1)
    ok = both & (step_err <= RADIUS_M)
    step_state[both] = 1
    step_state[ok] = 0
    joint = Counter()
    for i in range(base["n"]):
        if not bool(W[i]):
            continue
        key = (int(h7_codes[i]), int(h8_codes[i]), int(step_state[i]),
               int(bool(F7[i])), int(bool(base["slow"][i])))
        joint[key] += 1
    joint_rows = [
        dict(h7_state=h7, h8_state=h8, step_state=step,
             f7_hit=bool(f7),
             speed="slow" if slow else "fast", count=count)
        for (h7, h8, step, f7, slow), count in sorted(joint.items())
    ]
    step_totals = _count_state(step_state[W])
    both_w = both[W]
    step_err_w = step_err[W]
    step_motion = dict(
        n=w_size, both_valid=int(both_w.sum()),
        correct=step_totals["hit"], wrong=step_totals["valid_miss"],
        missing=step_totals["reject"],
        missing_not_static=True, mae_m=None, p95_m=None,
        position_n=w_size, position_valid=int(valid[W, 7].sum()),
        position_mae_m=None, position_p95_m=None,
        stride_n=int(both_w.sum()), pred_stride_mean=None,
        true_stride_mean=None,
    )
    if w_size > 0 and int(both_w.sum()) == w_size:
        step_motion["mae_m"] = float(step_err_w.mean())
        step_motion["p95_m"] = float(step_err_w.quantile(0.95))
        step_motion["pred_stride_mean"] = float(
            pred_step[W].norm(dim=-1).mean())
        step_motion["true_stride_mean"] = float(
            base["velocity"][W].norm(dim=-1).mean())
    if ("targets" in base and w_size > 0
            and step_motion["position_valid"] == w_size):
        pos_err = (coord["xy"][W, 7]
                   - base["targets"][W, 7].double()).norm(dim=-1)
        step_motion["position_mae_m"] = float(pos_err.mean())
        step_motion["position_p95_m"] = float(pos_err.quantile(0.95))
    F0 = int(probe_hits["F0"].sum())
    R7 = int(probe_hits["R7"].sum())
    Z7 = int(probe_hits["Z7"].sum())
    readout = probes.get("_true_readout", {})
    control_ok = bool(_readout_ok(readout)
                      and F0 >= MIN_F0_R7 and R7 >= MIN_F0_R7
                      and Z7 <= MAX_Z7)
    return dict(
        true_readout=readout,
        F0=F0, R7=R7,
        F7=int(F7.sum()), X7=int(X7.sum()), Z7=Z7,
        W_size=w_size, W_states=_count_state(h8_codes),
        H7_states=_count_state(h7_codes),
        F7_W=F7_W, X7_W=X7_W, W_F7_X7=tf,
        by_state_speed=by_state_speed,
        step_states=step_totals, step_motion=step_motion,
        W_joint=joint_rows,
        transfer_ok=bool(control_ok and w_size >= MIN_W
                         and 4 * X7_W >= 3 * w_size),
        transfer_gap=bool(control_ok and w_size >= MIN_W
                          and 10 * (F7_W - X7_W) >= w_size),
    )


def seed_decision(counts):
    reasons = []
    tr = counts.get("true_readout", {})
    if not _readout_ok(tr):
        reasons.append("true_readout")
    if counts["F0"] < MIN_F0_R7:
        reasons.append("F0_lt_192")
    if counts["R7"] < MIN_F0_R7:
        reasons.append("R7_lt_192")
    if counts["Z7"] > MAX_Z7:
        reasons.append("Z7_gt_64")
    control_ok = not reasons
    w = counts["W_size"]
    f7w = counts["F7_W"]
    x7w = counts["X7_W"]
    rec = bool(control_ok and w >= MIN_W and counts["F7"] >= MIN_F7_ALL
               and 4 * f7w >= 3 * w)
    red = bool(control_ok and w >= MIN_W and counts["F7"] < MIN_F7_ALL
               and counts["F0"] - counts["F7"] >= MIN_DIFFERENCE
               and counts["R7"] - counts["F7"] >= MIN_DIFFERENCE
               and 4 * f7w < 3 * w)
    if not control_ok:
        label = "control_unresolved"
        reason = reasons
    elif rec:
        label = "recoverable_on_failures"
        reason = []
    elif red:
        label = "reduced_decodability"
        reason = []
    else:
        label = "unresolved"
        reason = ["small_W"] if w < MIN_W else ["mixed"]
    return dict(
        seed_label=label, control_ok=control_ok,
        control_reasons=reasons, reason=reason,
        recoverable_on_failures=rec, reduced_decodability=red,
        transfer_ok=bool(control_ok and w >= MIN_W
                         and 4 * x7w >= 3 * w),
        transfer_gap=bool(control_ok and w >= MIN_W
                          and 10 * (f7w - x7w) >= w),
    )


def decide_main(per_seed_counts):
    require(set(per_seed_counts) == {str(s) for s in SEEDS},
            "main seed inventory")
    per_seed = {}
    labels = []
    readout_bad = False
    for seed in SEEDS:
        counts = per_seed_counts[str(seed)]
        decision = seed_decision(counts)
        decision["counts"] = counts
        per_seed[str(seed)] = decision
        labels.append(decision["seed_label"])
        if not _readout_ok(counts.get("true_readout", {})):
            readout_bad = True
    rec_count = labels.count("recoverable_on_failures")
    red_count = labels.count("reduced_decodability")
    if readout_bad:
        total = "unresolved"
    elif rec_count >= MIN_SEEDS:
        total = "recoverable_on_failures"
    elif red_count >= MIN_SEEDS:
        total = "reduced_decodability"
    else:
        total = "unresolved"
    follow = {
        "recoverable_on_failures": "residual_prediction_and_position_accumulation",
        "reduced_decodability": "independent_representation_summary",
        "unresolved": "retain_disagreement",
    }[total]
    return dict(
        decision_label=total,
        recoverable_on_failures_supported=total == "recoverable_on_failures",
        reduced_decodability_supported=total == "reduced_decodability",
        supported=total in ("recoverable_on_failures",
                            "reduced_decodability"),
        readout_unresolved=bool(readout_bad),
        counts=dict(recoverable_on_failures=rec_count,
                    reduced_decodability=red_count,
                    control_unresolved=labels.count("control_unresolved"),
                    unresolved=labels.count("unresolved")),
        per_seed={k: dict(
            seed_label=v["seed_label"], control_ok=v["control_ok"],
            control_reasons=v["control_reasons"], reason=v["reason"],
            recoverable_on_failures=v["recoverable_on_failures"],
            reduced_decodability=v["reduced_decodability"],
            transfer_ok=v["transfer_ok"], transfer_gap=v["transfer_gap"],
        ) for k, v in per_seed.items()},
        diagnostic_follow_up=follow,
        training_authorized=False,
    )


def _history_losses(parts):
    """Replay V7.4.0 scalar operations in their original FP32 order."""
    p = torch.tensor(parts, dtype=torch.float32, device="cpu")
    prefix = tr740.v3.combine(p[:5], tr740.F_WEIGHTS)
    tail = tr740.TAIL_WEIGHT * (p[5] + p[6] + p[7])
    return float(prefix), float(tail)


def validate_history_logs(train_summary):
    receipts = train_summary.get("receipts")
    require(isinstance(receipts, list) and len(receipts) == 15,
            "V7.4 receipt inventory")
    by_key = {}
    for receipt in receipts:
        key = (receipt.get("seed"), receipt.get("arm"))
        require(key not in by_key and key[1] in TRAINED_ARMS,
                "receipt identity")
        by_key[key] = receipt
    expected = {(seed, arm) for seed in SEEDS for arm in TRAINED_ARMS}
    require(set(by_key) == expected, "receipt coverage")
    records = []
    for seed in SEEDS:
        for arm in TRAINED_ARMS:
            receipt = by_key[(seed, arm)]
            logs = receipt.get("gradient_logs")
            if arm == "A":
                require(logs == [], "A gradient logs must be empty")
                continue
            require(isinstance(logs, list) and len(logs) == 3,
                    "B/C log count")
            steps = [entry.get("step") for entry in logs]
            require(steps == [1001, 1501, 2000], "gradient log steps")
            for entry in logs:
                fields = {"step", "prefix_norm", "tail_norm", "ratio",
                          "cosine", "null_ratio", "null_cos",
                          "prefix_loss", "tail_loss", "parts"}
                require(set(entry) == fields, "gradient log fields")
                parts = entry["parts"]
                require(isinstance(parts, list) and len(parts) == 8
                        and all(isinstance(v, (int, float))
                                and torch.isfinite(torch.tensor(v))
                                for v in parts), "gradient parts")
                for key in ("prefix_norm", "tail_norm", "prefix_loss",
                            "tail_loss"):
                    value = entry[key]
                    require(isinstance(value, (int, float))
                            and torch.isfinite(torch.tensor(float(value))),
                            f"gradient {key}")
                require(entry["prefix_norm"] >= 0 and entry["tail_norm"] >= 0,
                        "negative gradient norm")
                expected_prefix, expected_tail = _history_losses(parts)
                require(entry["prefix_loss"] == expected_prefix,
                        "prefix loss parts mismatch")
                require(entry["tail_loss"] == expected_tail,
                        "tail loss parts mismatch")
                require(type(entry["null_ratio"]) is bool
                        and type(entry["null_cos"]) is bool,
                        "null flag type")
                require(entry["null_ratio"] == (entry["ratio"] is None),
                        "null ratio flag")
                require(entry["null_cos"] == (entry["cosine"] is None),
                        "null cos flag")
                if entry["prefix_norm"] == 0.0:
                    require(entry["ratio"] is None, "zero prefix ratio")
                else:
                    require(isinstance(entry["ratio"], (int, float))
                            and torch.isfinite(torch.tensor(entry["ratio"])),
                            "ratio finite")
                    require(abs(entry["ratio"]
                                - entry["tail_norm"]
                                / entry["prefix_norm"])
                            <= 1e-12 * max(1.0, entry["ratio"]),
                            "ratio mismatch")
                if entry["prefix_norm"] == 0.0 or entry["tail_norm"] == 0.0:
                    require(entry["cosine"] is None, "zero norm cosine")
                else:
                    require(isinstance(entry["cosine"], (int, float))
                            and -1.0 - 1e-12 <= entry["cosine"] <= 1.0 + 1e-12,
                            "cosine range")
                records.append(dict(
                    seed=seed, arm=arm, step=entry["step"],
                    prefix_norm=entry["prefix_norm"],
                    tail_norm=entry["tail_norm"], ratio=entry["ratio"],
                    cosine=entry["cosine"],
                    null_ratio=entry["null_ratio"],
                    null_cos=entry["null_cos"],
                    prefix_loss=entry["prefix_loss"],
                    tail_loss=entry["tail_loss"],
                    parts=list(parts),
                ))
    require(len(records) == 30, "historical gradient record count")
    return records


def _param_groups(model):
    names = [name for name, _ in model.named_parameters()]
    groups = {
        "all": list(range(len(names))),
        "learned_image": [i for i, n in enumerate(names)
                          if n.startswith("learned_image.")],
        "transition": [i for i, n in enumerate(names)
                       if n.startswith("transition.")],
        "predict_delta": [i for i, n in enumerate(names)
                          if n.startswith("predict_delta.")],
    }
    require(sum(len(v) for k, v in groups.items() if k != "all")
            == len(names), "parameter group partition")
    return groups


def _flat_grad(grads, indices):
    total = 0.0
    dot_parts = []
    missing = 0
    for i in indices:
        g = grads[i]
        if g is None:
            missing += 1
            continue
        t = g.detach().double().cpu().contiguous()
        require(bool(torch.isfinite(t).all()), "nonfinite gradient")
        total += float(t.square().sum())
        dot_parts.append(t)
    return total, missing, dot_parts


def _group_metrics(p, f, c, b, groups, indices, shapes):
    # Flatten vectors for exact inner products, None as structural zero
    # with the parameter's own shape so vector lengths stay aligned.
    def flat(grads):
        pieces = []
        for i in indices:
            g = grads[i]
            pieces.append(torch.zeros(shapes[i], dtype=torch.float64)
                          if g is None else g.detach().double().cpu().reshape(-1))
        return torch.cat(pieces)
    pv, fv, cv, bv = flat(p), flat(f), flat(c), flat(b)
    mp = sum(p[i] is None for i in indices)
    mf = sum(f[i] is None for i in indices)
    mc = sum(c[i] is None for i in indices)
    mb = sum(b[i] is None for i in indices)
    np = float(pv.norm())
    out = dict(p_norm=np, p_missing=mp, p_dot_p=float(pv @ pv))
    for name, gv, missing in (("f", fv, mf), ("c", cv, mc), ("b", bv, mb)):
        ng = float(gv.norm())
        dot = float(pv @ gv)
        ratio = float(ng / np) if np > 0 else None
        cosine = float(dot / (np * ng)) if np > 0 and ng > 0 else None
        alpha = float(-dot / (np * np)) if np > 0 else None
        out[name] = dict(norm=ng, missing=missing, ratio=ratio,
                         dot=dot, cosine=cosine, alpha=alpha)
    return out


def _median(values):
    values = [v for v in values if v is not None]
    if not values:
        return None
    return float(torch.tensor(values, dtype=torch.float64).median())


def gradient_for_batch(model, clip):
    """FULL/CUT local gradient scalars for one 16-row EVAL batch."""
    from types import SimpleNamespace
    require(clip.shape == (MODEL_BATCH, 14, 1, 64, 64), "gradient batch")
    params = list(model.parameters())
    require(all(p.requires_grad for p in params), "gradient params")
    require(all(p.grad is None for p in params), "gradient .grad must be empty")
    obj = SimpleNamespace(target=model, variance_weight=0)
    full = tr740.loss_terms(model, obj, clip, "B", "main")
    cut = tr740.loss_terms(model, obj, clip, "C", "main")
    require(torch.equal(torch.stack(full["trace"]["preds"], 1),
                        torch.stack(cut["trace"]["preds"], 1)),
            "FULL/CUT predictions differ")
    require(torch.equal(full["prefix_loss"], cut["prefix_loss"])
            and torch.equal(full["tail_loss"], cut["tail_loss"])
            and torch.equal(full["loss"], cut["loss"]),
            "FULL/CUT losses differ")
    p = torch.autograd.grad(full["prefix_loss"], params, retain_graph=True,
                            allow_unused=True)
    p_cut = torch.autograd.grad(cut["prefix_loss"], params, retain_graph=True,
                                allow_unused=True)
    require(all((a is None and b is None)
                or (a is not None and b is not None and torch.equal(a, b))
                for a, b in zip(p, p_cut)), "FULL/CUT prefix gradients differ")
    f = torch.autograd.grad(full["tail_loss"], params, retain_graph=True,
                            allow_unused=True)
    c = torch.autograd.grad(cut["tail_loss"], params, allow_unused=True)
    require(all(p.grad is None for p in params), "autograd wrote .grad")
    require(all(torch.isfinite(g).all() for g in p + f + c
                if g is not None), "nonfinite gradient")
    groups = _param_groups(model)
    require(all((g is None) == (i in groups["learned_image"])
                for i, g in enumerate(c)), "unexpected CUT tail gradient path")
    b = []
    for fg, cg in zip(f, c):
        if fg is None and cg is None:
            b.append(None)
        elif fg is None:
            b.append(-cg)
        elif cg is None:
            b.append(fg)
        else:
            b.append(fg - cg)
    shapes = [param.numel() for param in params]
    return dict(groups={name: _group_metrics(p, f, c, b, groups, idx, shapes)
                        for name, idx in groups.items()},
                missing=dict(
                    p=sum(1 for g in p if g is None),
                    f=sum(1 for g in f if g is None),
                    c=sum(1 for g in c if g is None),
                    b=sum(1 for g in b if g is None)),
                full_cut_equal=True)


def gradient_local_measure(model, clips, device="cpu"):
    """Run 16 fixed EVAL batches for one verified online model copy."""
    require(clips.shape == (256, 14, 1, 64, 64), "EVAL clips")
    from copy import deepcopy
    copied = deepcopy(model).to(device).eval()
    for p in copied.parameters():
        p.requires_grad_(True)
    before = tr740.initialization_sha(copied)
    zero_grad = all(p.grad is None for p in copied.parameters())
    batches = []
    group_names = list(_param_groups(copied))
    for batch_index, start in enumerate(range(0, 256, MODEL_BATCH)):
        clip = clips[start:start + MODEL_BATCH].to(device)
        result = gradient_for_batch(copied, clip)
        batches.append(dict(batch=batch_index, **result))
    after = tr740.initialization_sha(copied)
    require(before == after, "gradient measurement changed weights")
    require(zero_grad and all(p.grad is None for p in copied.parameters()),
            ".grad was written")
    aggregates = {}
    for group in group_names:
        aggregates[group] = {}
        for stat in ("p_norm", "p_dot_p", "p_missing"):
            values = []
            for item in batches:
                # p fields live at group level unless nested
                g = item["groups"][group]
                values.append(g.get(stat))
            aggregates[group][stat] = _median(values)
        for gname in ("f", "c", "b"):
            aggregates[group][gname] = {}
            for field in ("norm", "ratio", "dot", "cosine", "alpha"):
                values = [item["groups"][group][gname][field]
                          for item in batches]
                aggregates[group][gname][field] = _median(values)
            dots = [item["groups"][group][gname]["dot"]
                    for item in batches]
            aggregates[group][gname]["negative_dot_batches"] = sum(
                1 for v in dots if v is not None and v < 0)
            aggregates[group][gname]["nonnull_batches"] = sum(
                1 for v in dots if v is not None)
    return dict(
        before_sha=before, after_sha=after, weights_unchanged=True,
        grad_always_none=True, batch_count=len(batches),
        batches=batches, aggregate=aggregates,
        full_cut_equal=all(item["full_cut_equal"] for item in batches),
        surrogate="online_stopgrad_surrogate",
    )


def validate_gradient_entry(entry):
    require(entry["before_sha"] == entry["after_sha"]
            and entry["weights_unchanged"] is True
            and entry["grad_always_none"] is True
            and entry["full_cut_equal"] is True
            and entry["batch_count"] == 16
            and len(entry["batches"]) == 16, "gradient entry")
    groups = ("all", "learned_image", "transition", "predict_delta")
    for batch in entry["batches"]:
        require(set(batch["groups"]) == set(groups), "gradient groups")
        for group in groups:
            g = batch["groups"][group]
            for name in ("f", "c", "b"):
                vals = g[name]
                for key in ("norm", "dot"):
                    require(vals[key] is not None
                            and torch.isfinite(torch.tensor(vals[key])),
                            f"gradient {name}.{key}")
                if g["p_norm"] > 0:
                    require(vals["ratio"] is not None
                            and torch.isfinite(torch.tensor(vals["ratio"])),
                            "gradient ratio")
                else:
                    require(vals["ratio"] is None
                            and vals["cosine"] is None
                            and vals["alpha"] is None,
                            "zero norm nulls")
                if vals["norm"] == 0 or g["p_norm"] == 0:
                    require(vals["cosine"] is None, "zero cosine")
                else:
                    require(vals["cosine"] is not None
                            and -1 - 1e-12 <= vals["cosine"] <= 1 + 1e-12,
                            "cosine bounds")
        for gname in ("f", "c", "b"):
            all_dot = batch["groups"]["all"][gname]["dot"]
            sum_dot = sum(batch["groups"][g][gname]["dot"]
                          for g in groups[1:])
            require(abs(all_dot - sum_dot)
                    <= 1e-10 * max(1.0, abs(all_dot)),
                    f"gradient {gname} dot additivity")
        all_p = batch["groups"]["all"]["p_dot_p"]
        sum_p = sum(batch["groups"][g]["p_dot_p"] for g in groups[1:])
        require(abs(all_p - sum_p) <= 1e-10 * max(1.0, abs(all_p)),
                "gradient p dot additivity")
        all_missing = batch["groups"]["all"]["p_missing"]
        sum_missing = sum(batch["groups"][g]["p_missing"]
                          for g in groups[1:])
        require(all_missing == sum_missing,
                "gradient p missing additivity")
        for group in groups:
            g = batch["groups"][group]
            require(abs(g["p_dot_p"] - g["p_norm"] ** 2)
                    <= 1e-10 * max(1.0, abs(g["p_dot_p"])),
                    f"gradient p norm {group}")
    return True


__all__ = [name for name in globals()
           if name.isupper() or name in (
               "block", "cal_paths", "eval_paths", "pairs_for",
               "geometry_audit", "labels_for", "one_hot", "make_base",
               "baseline_checks", "sketch", "fit_ridge", "apply_ridge",
               "metrics_from_confusion", "probe_metrics", "evaluate_probe",
               "validate_probe_slots", "save_probes", "load_probes",
               "time_match_summary", "dispersion", "contraction_summary",
               "decode_latents", "extract_model", "state_codes",
               "coordinate_summary", "main_counts_from_B", "seed_decision",
               "decide_main", "validate_history_logs", "gradient_for_batch",
               "gradient_local_measure", "validate_gradient_entry")]
