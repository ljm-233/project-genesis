# Genesis V7.1.6.1 · CUDA scoring equivalence and performance validation

[Roadmap](genesis-memory-roadmap.en.md) · [V7.1.6 protocol](motion-v7-1-6.md) · [V7.1.6 findings](motion-v7-1-6-findings.md) · [简体中文](motion-v7-1-6-1.md)

**Status: public synthetic engineering validation implementation; pending Astra review.** Base commit `a7b48bcb55640857a1f32ad91935c8427513c7b7`, independent branch `experiment/motion-v7-1-6-1`. This branch does not read or re-score V7.1.6 formal splits, old sealed archives, private archives, old weights or per-question predictions, and does not authorize formal CUDA scoring. It leaves the CPU reference implementation in `motion_v716_score.py`, preregistered gates and original V7.1.6 commands unchanged.

## Device boundary

The first version moves only **encoding, recurrent updates, 8-step autonomous rollout and predictive increments** to CUDA. The CPU generates identical public inputs and noise, transfers them in fixed batches, and receives per-batch CPU tensors. The CPU still performs frozen template decoding, abstention, aggregation, perturbation-energy formula checks, all baseline aggregation, preregistered gates, the 19 per-seed checks and the final verdict. The result is therefore **CUDA rollout + CPU scoring**, not end-to-end CUDA scoring.

- Both sides use FP32; CPU is single-threaded; CUDA uses the existing deterministic configuration, sets `CUBLAS_WORKSPACE_CONFIG` before CUDA initialization, and disables TF32 and automatic mixed precision.
- Missing CUDA, unsupported deterministic operators or memory/runtime failures stop explicitly. There is no per-sample CPU fallback, no tolerance loosening and no gate change.
- Real future frames are still used only for reference and scoring inputs, never as autonomous rollout inputs.

## Public fixture and locks

`experiments/motion_v7161_bench.py` accepts only public synthetic fixtures bound to a raw-byte SHA-256:

- Public trajectories come from the public anchors and families in `motion_v7161_data`: training anchor `(12,12)`, calibration anchor `(38,42)` and evaluation families `(23,39) (41,25) (26,22)` (600 trajectories / 300 pairs).
- Five fixed public seeds × A/B give 10 small models and 10 independent CPU calibration probes. Fixture generation runs a fixed tiny synthetic training budget (one update per model; A clean, B noisy on its update; 10 optimizer updates total), while scoring performs zero optimizer updates. Weights are not selected by agreement or speed.
- `manifest.json` records raw-byte digests of weights, probes, public trajectory/target/diagonal hashes, source digests, commit and environment; `manifest.sha256` is the pinned digest. Loading rejects unexpected inventory, symlinks, digest mismatch, non-public fixtures and source/commit mismatch.
- Before running, `plan.json` locks the code SHA, source digests, public generator, fixture/input digests, noise seed/scale, pairing order, batch, precision, timing scope, numeric tolerances and acceptance rules. Digests are raw file SHA-256 values; both devices reference the same fixture files.
- Public-versus-formal independence is described by the public generator source; pixel-level disjointness from historical or formal data is not claimed.

## Correctness and acceptance

- Main clear and last-frame positive-noise conditions each have 600 questions / 300 pairs, five seeds × A/B, H1–H8, plus every exploratory condition and analytic/real-frame/pixel/static baseline.
- Raw records keep every question/step valid flag, rejection reason, hit, coordinate, pair double hit, speed group and missing pattern. Cross-device comparison rejects any difference; equal totals cannot hide a swap. Numeric tolerance `abs(diff) ≤ 1e-5 + 1e-4 × abs(CPU)` is allowed only for floating diagnostics. Hits, double hits, coverage counts, denominators, the 19 per-seed checks, thresholds and final verdict must match exactly; tolerance is never used for gates.
- Same-device repeats must match on discrete outcomes. Non-divisible tail batches, split pairs and shuffled-batch restoration are covered by tests; insufficient coverage keeps formal MAE/P95 as `null`.
- Boundary injections cover negative, zero, near-zero, tied, out-of-range and non-finite top template scores; both sides of the 0.25 m hit radius; 300-pair net gains 14/15/16, control losses 5/6/7, 600-question coverage 569/570/571 and drops 5/6/7; and the 3/5 and 4/5 critical verdicts. Deliberately swapping two questions with equal totals must be detected.
- Raw records are also re-aggregated and compared with the scorer's summaries. Public tests verify the recording path equals the untouched original aggregation in `motion_v716_score.py`.

## Performance and resources

The outer entry first performs a small warm-up for each backend and a public smoke comparison, then runs three independent process pairs alternating **CPU→GPU, GPU→CPU, CPU→GPU**. The parent times from before launching each child until the child has written its result and manifest and exited, covering loading, transfer, rollout, decoding, all baselines, exploration and aggregation.

- Records retain every round's raw value, medians, per-pair speedups, CUDA event times, stage times, PyTorch peak allocated/reserved GPU memory, host peak RSS and device/driver information.
- Engineering promotion suggestion (does not retroactively change scientific judgments): all correctness checks pass, all three rounds beat CPU, median speed-up is at least 1.5×, and peak reserved GPU memory is at most 70% of the real device memory.

## Entry points

Use only public fixtures; output directories must be new, outside the repository, and never overwrite or delete failed artefacts or read any old formal archive.

```fish
set py /home/link/trainvenv/bin/python
cd /home/link/project-genesis
$py -B -m unittest tests.test_shared_visual_v7161 -v
and $py -B -m experiments.motion_v7161_bench boundary-check
and $py -B -m experiments.motion_v7161_bench fixture --root "$fixture" > "$out/fixture.json"
and set fpin ($py -c 'import json,sys;print(json.load(open(sys.argv[1]))["fixture_pin"])' "$out/fixture.json")
and $py -B -m experiments.motion_v7161_bench run --fixture "$fixture" --pin "$fpin" --root "$bench" --profile public --execute-public
```

`fixture` writes `manifest.json`, `manifest.sha256`, `weights/` and `probes/`; `run` writes `plan.json`, `summary.json`, `checklist.json`, `manifest.json` and pinned `.sha256` files, and prints the full public summary JSON to stdout. The three full CPU rounds are expected to be near the old task's cost (roughly 52 minutes); GPU time and fixture generation are separate. This is an empirical estimate, not a promised number.

## Engineering constraints

- Do not re-evaluate V7.1.6 or read old sealed archives, formal splits, old weights, old calibrators or per-question predictions.
- Scoring performs zero optimizer updates; no per-sample CPU/GPU fallback or silent degradation.
- Do not change preregistered gates, V7.1.6 commands or historical reports; do not merge the PR yourself.
- Formal CUDA scoring requires a separate protocol review; this draft is public engineering validation only.
