# Genesis V7.1.6.1 · CUDA scoring equivalence and performance validation

[Roadmap](genesis-memory-roadmap.en.md) · [V7.1.6 protocol](motion-v7-1-6.md) · [V7.1.6 findings](motion-v7-1-6-findings.md) · [简体中文](motion-v7-1-6-1.md)

**Status: public synthetic engineering validation implementation; pending Astra review; see the [public smoke stop and peak audit](motion-v7-1-6-1-findings.md).** Base commit `a7b48bcb55640857a1f32ad91935c8427513c7b7`, independent branch `experiment/motion-v7-1-6-1`. This branch does not read or re-score V7.1.6 formal splits, old sealed archives, private archives, old weights or per-question predictions, and does not authorize formal CUDA scoring. It leaves the CPU reference implementation in `motion_v716_score.py`, preregistered gates and original V7.1.6 commands unchanged.

## Device boundary

The first version moves only **encoding, recurrent updates, 8-step autonomous rollout and predictive increments** to CUDA. The CPU generates identical public inputs and noise and transfers them in fixed batches. On each batch, CUDA keeps visual features and hidden states on the device through all eight autonomous steps and returns them in bulk, reducing per-operator CPU/GPU round trips and synchronization. The CPU still performs frozen template decoding, abstention, aggregation, perturbation-energy formula checks, all baseline aggregation, preregistered gates, the 19 per-seed checks and the final verdict. The result is therefore **CUDA rollout + CPU scoring**, not end-to-end CUDA scoring.

- Both sides use FP32; CPU is single-threaded; CUDA uses the existing deterministic configuration, sets `CUBLAS_WORKSPACE_CONFIG` before CUDA initialization, and disables TF32 and automatic mixed precision.
- Missing CUDA, unsupported deterministic operators or memory/runtime failures stop explicitly. There is no per-sample CPU fallback, no tolerance loosening and no gate change.
- Real future frames are still used only for reference and scoring inputs, never as autonomous rollout inputs.

## Public fixture and locks

`experiments/motion_v7161_bench.py` accepts only public synthetic fixtures bound to a raw-byte SHA-256:

- Public trajectories come from the public anchors and families in `motion_v7161_data`: training families `(12,12) (52,52) (18,52) (46,12)` (800 trajectories), calibration anchor `(38,42)` and evaluation families `(23,39) (41,25) (26,22)` (600 trajectories / 300 pairs).
- Five fixed public seeds × A/B give 10 public 8/8 small models and 10 independent CPU calibration probes; A/B share initialization and update schedules. Fixture generation locks 2,000 one-step supervised updates per model (20,000 optimizer updates total): A stays clean; B adds deterministic positive last-frame noise to about 50% of windows overall (pair-shared selection, not fixed per batch) during the final quarter of updates. Scoring performs zero optimizer updates; weights are not selected by agreement or speed. Fixture generation may use `--device cuda`; probe calibration stays on CPU.
- `manifest.json` records raw-byte digests of weights, probes, public trajectory/target/diagonal hashes, source digests, commit, model architecture, training budget, training device and environment; `manifest.sha256` is the pinned digest. Loading rejects unexpected inventory, symlinks, digest mismatch, non-public fixtures, model/source/commit mismatch; only a full official-budget fixture enters the `run` promotion path.
- Before running, `plan.json` locks the code SHA, source digests, public generator, fixture/input digests, noise seed/scale, pairing order, batch, precision, timing scope, numeric tolerances and acceptance rules. Digests are raw file SHA-256 values; both devices reference the same fixture files.
- Public-versus-formal independence is described by the public generator source; pixel-level disjointness from historical or formal data is not claimed.

## Correctness and acceptance

- Main clear and last-frame positive-noise conditions each have 600 questions / 300 pairs, five seeds × A/B, H1–H8, plus every exploratory condition and analytic/real-frame/pixel/static baseline.
- Raw records keep every question/step valid flag, rejection reason, hit, coordinate, pair double hit, speed group and missing pattern. Cross-device comparison rejects any difference; equal totals cannot hide a swap. Numeric tolerance `abs(diff) ≤ 1e-5 + 1e-4 × abs(CPU)` is allowed only for floating diagnostics. Hits, double hits, coverage counts, denominators, the 19 per-seed checks, thresholds and final verdict must match exactly; tolerance is never used for gates.
- Same-device repeats must match on discrete outcomes. Cross-device comparison pairs each CPU/GPU round by explicit round metadata, not list order. Non-divisible tail batches, split-pair batches, shuffled-batch order restoration and CUDA batched eight-step rollout are covered by regression tests; insufficient coverage keeps formal MAE/P95 as `null`.
- Verification adequacy requires natural public samples to contain hits, misses, pair double hits and rejections (checked separately for clear/noisy main conditions); any missing category makes the run inadequate and blocks promotion.
- Boundary injections cover negative, zero, near-zero, tied, out-of-range and non-finite top template scores; both sides of the 0.25 m hit radius; 300-pair net gains 14/15/16, control losses 5/6/7, 600-question coverage 569/570/571 and drops 5/6/7; and the 3/5 and 4/5 critical verdicts. Deliberately swapping two questions with equal totals must be detected.
- Raw records are also re-aggregated and compared with the scorer's summaries. Public tests verify the recording path equals the untouched original aggregation in `motion_v716_score.py`.

## Performance and resources

The outer entry first performs a small warm-up for each backend and a public smoke comparison, then runs three independent process pairs alternating **CPU→GPU, GPU→CPU, CPU→GPU**. The parent times from before launching each child until the child has written its result and manifest and exited, covering loading, transfer, rollout, decoding, all baselines, exploration and aggregation.

- Records retain every round's raw value, medians, per-pair speedups, CUDA event times, stage times, PyTorch peak allocated/reserved GPU memory, host peak RSS and device/driver information.
- Engineering promotion suggestion (does not retroactively change scientific judgments): **only a complete public 600-question, five-seed A/B, three-round alternating benchmark** enters the verdict. `eligible=true` means the complete public rounds, correctness, boundary and natural-sample adequacy prerequisites all hold (performance thresholds excluded); `suggested=true` additionally requires all three rounds faster than CPU, median speed-up at least 1.5× and peak reserved GPU memory at most 70% of device memory. Non-public, missing-round, smoke/warmup-skipped, correctness/boundary/adequacy failures are `eligible=false` / `suggested=false`.

## Entry points

Use only public fixtures; output directories must be new, outside the repository, and never overwrite or delete failed artefacts or read any old formal archive.

```fish
set py /home/link/trainvenv/bin/python
cd /home/link/project-genesis
$py -B -m unittest tests.test_shared_visual_v7161 -v
and $py -B -m experiments.motion_v7161_bench boundary-check
and $py -B -m experiments.motion_v7161_bench fixture --root "$fixture" --device cuda > "$out/fixture.json"
and set fpin ($py -c 'import json,sys;print(json.load(open(sys.argv[1]))["fixture_pin"])' "$out/fixture.json")
and $py -B -m experiments.motion_v7161_bench run --fixture "$fixture" --pin "$fpin" --root "$bench" --profile public --execute-public
```

`fixture` writes `manifest.json`, `manifest.sha256`, `weights/` and `probes/`; `run` writes `plan.json`, `summary.json`, `checklist.json`, `manifest.json` and pinned `.sha256` files, and prints the full public summary JSON to stdout. The three full CPU rounds are expected to be near the old task's cost (roughly 52 minutes); GPU time and fixture generation are separate. This is an empirical estimate, not a promised number.

## Engineering constraints

- Do not re-evaluate V7.1.6 or read old sealed archives, formal splits, old weights, old calibrators or per-question predictions.
- Scoring performs zero optimizer updates; no per-sample CPU/GPU fallback or silent degradation.
- Do not change preregistered gates, V7.1.6 commands or historical reports; do not merge the PR yourself.
- Formal CUDA scoring requires a separate protocol review; this draft is public engineering validation only.
