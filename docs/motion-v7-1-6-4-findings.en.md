# Genesis V7.1.6.4 findings: high-performance path and reference boundary

[Roadmap](genesis-memory-roadmap.en.md) · [V7.1.6.4 protocol](motion-v7-1-6-4.en.md) · [简体中文](motion-v7-1-6-4-findings.md) · [V7.1.6.2 findings](motion-v7-1-6-2-findings.en.md)

**Status: implementation, small public-sample correctness regressions and review fixes are recorded, pending Astra review; no full performance experiment has been run, so there are no complete V7.1.6.4 performance-benefit numbers.** This page records engineering findings and small-sample validation boundaries only; the old CPU single-thread reference, old protocols, old failure records and numeric tolerances remain unchanged.

## The old reference and fast path coexist

V7.1.6.4 does not replace `motion_v716_score.py`, `motion_v7161_bench.py`, `motion_v7162_numeric.py` or `motion_v7163_bench.py`. The old CPU single-thread reference still fixes one thread; `experiments/motion_v7164_fast.py` is an opt-in high-performance implementation. The CPU fast path defaults to six compute threads and supports `--cpu-threads` (alias `--threads`) and `--batch-size` CLI controls. The CUDA path locks `CUBLAS_WORKSPACE_CONFIG=:4096:8` before initialization, enables deterministic algorithms, disables TF32, AMP and cuDNN benchmark, and keeps FP32 and the original tolerances.

## GPU boundaries, batching and residency

- The fast path moves models, probes, template energy, base inputs, future frames, encodings/hidden states, rollouts, decoding, hits and radius errors, MAE/P95, direction/stride, rejection statistics, baselines and propagation energy formulas to the device; `FastDiagAccumulator` accumulates diffs, non-finite/zero-valid counts, zero crossings and minima on the device.
- `FastScorer` caches base tensors and future-frame encodings on device; `_batched_rollout`/`_batched_encode` chunk by `batch_size` and concatenate on device; `model._encode` avoids per-call `.item()` validation synchronization. Raw outputs transfer back only at condition boundaries, reducing CPU/GPU round trips.
- Reference comparison puts template energy, encoding, rollout and decoding under the single-thread scope and restores fast-path threads afterward; the CPU fast path's six-thread default does not contaminate the old reference.

## Small public regressions and review fixes

On small-budget public fixtures, fast CPU and CUDA paths show zero raw discrete differences against the old single-thread reference and summary differences within the original `1e-5/1e-4` tolerance; CUDA repeats agree after treating NaN equality and timing/memory fields appropriately; batch-size changes stay within the original tolerance; fast GPU numeric diagnostics show zero behavior differences and pass fail-closed structural checks. Review closed three important boundaries:

- Coordinate differences must inspect any axis change (`~same.all(-1)`), with separate x-only and y-only regressions.
- Diagnostic double-pair counts keep original adjacent-row pairing across odd batches and tail batches instead of pairing locally per chunk.
- `FastScorer.prepare_base()` uses a bounded LRU cache holding the original object reference with identity checking; `_real_encodings` keeps only the current base's encoding cache and releases it on switch/eviction, avoiding id-reuse stale hits and unbounded memory growth.

## Unverified items and next boundaries

Only small public correctness regressions have been run; no full performance experiment, stable speed-up, peak VRAM or complete locked-rule validation conclusion is available. Any future performance experiment needs separate approval and must preserve the original protocol, tolerances and thresholds. Do not read formal sealed archives, private archives, old weights or per-question predictions.
