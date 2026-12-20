# Genesis V7.1.6.4 · High-performance computing refactor

[Roadmap](genesis-memory-roadmap.en.md) · [V7.1.6.4 findings](motion-v7-1-6-4-findings.en.md) · [V7.1.6.3 protocol](motion-v7-1-6-3.en.md) · [V7.1.6.2 findings](motion-v7-1-6-2-findings.en.md) · [简体中文](motion-v7-1-6-4.md)

**Status: implementation, small public-sample correctness regression and review fixes complete; pending Astra re-review.** Base `c0faa569cadcc3fe57fb838ce5b8237a20ef5596`, independent branch `experiment/motion-v7-1-6-4`. This branch only adds the high-performance execution path, small public regressions and documentation; it does not start a full performance experiment, change the old single-thread CPU reference, old protocols or failure records, or read private/sealed material.

## Reference and fast path

- **Old reference preserved unchanged:** `motion_v716_score.py`, `motion_v7161_bench.py`, `motion_v7162_numeric.py`, `motion_v7163_bench.py` and the old protocol/failure records are untouched. The old CPU single-thread reference still fixes one thread through `motion_v2_train.configure("cpu")`, with original tolerances, thresholds and output format.
- **New entry:** `experiments/motion_v7164_fast.py` provides the optional `FastScorer`, `configure_fast`, `fast_rollout_horizon`, `decode_fast`, `FastDiagAccumulator`, `fast_compare_condition_pair`, `fast_run_diagnostics` and `score_fixture_fast` CLI entry.

## CPU threads and device configuration

- The high-performance CPU path defaults to **6 compute threads**, configurable by CLI `--cpu-threads` (alias `--threads`) and `--batch-size`; `configure_fast` returns and verifies the actual thread count.
- The CUDA path sets `CUBLAS_WORKSPACE_CONFIG=:4096:8` before initialization, enables deterministic algorithms, disables TF32 (matmul and cuDNN), automatic mixed precision and cuDNN benchmark, and keeps inputs/weights/outputs FP32 without changing old protocol tolerances.
- Reference comparisons can restore the CPU reference to one thread through a context guard, so the fast path's 6-thread default cannot alter old reference semantics.

## GPU tensor computation, batching and residency

- Models, decoder probes, template energy, base inputs, future frames, encodings/hidden states, rollouts, decoding, second peak/decision gap, hit decisions, errors, layer-wise metrics, propagation statistics and numeric diagnostics are computed on the device.
- `FastScorer` caches each model's probe/template energy, base tensors and future-frame encodings; `_batched_rollout` and `_batched_encode` chunk on the device by `batch_size` and concatenate only on the device, avoiding per-step transfers/synchronization. `model._encode` avoids per-call `.item()` validation synchronization after the initial shape/precision setup.
- Decoding, template matching, hit/radius error, MAE/P95, direction/stride, rejection counts, baselines (including pixel bounding box), propagation energy formulas and statistics are all computed with GPU tensor operations; only compact scalar summaries are packed and moved to CPU at condition/aggregate boundaries.
- `FastDiagAccumulator` accumulates differences, max absolute/relative errors, RMS, non-finite and zero-valid counts, zero crossings and minima on the device, preserving fail-closed semantics for NaN/Inf/zero-valid elements/missing keys.

## Entry points and small-sample regression

```fish
set py /home/link/trainvenv/bin/python
cd /home/link/project-genesis
# Inspect/verify thread and precision configuration (default 6 threads)
$py -B -m experiments.motion_v7164_fast info --device cpu
$py -B -m experiments.motion_v7164_fast info --device cpu --cpu-threads 4
# Small public-fixture fast scoring (public test fixture only)
$py -B -m experiments.motion_v7164_fast score-fixture \
  --fixture "$tiny_fixture" --pin "$fpin" --profile test \
  --expected-commit "$commit" --allow-reduced --device cpu \
  --cpu-threads 6 --batch-size 64 --out "$new_dir"
# Small public correctness regressions
$py -B -m unittest tests.test_shared_visual_v7164 -v
```

Tests use only small public synthetic samples/fixtures and cover the CPU default and CLI override, unchanged old reference hashes, fast CPU/CUDA agreement with the old single-thread CPU reference on discrete behavior and original tolerances, CUDA repeat determinism, device residency/transfer counters, batch-size equivalence, fast numeric diagnostics and the fail-closed accumulator. Do not start a full performance experiment or read formal sealed archives, private archives, old weights or per-question predictions.
