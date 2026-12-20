# Genesis V7.1.6.3 findings: isolation and scheduling of the locked-asset benchmark

[Roadmap](genesis-memory-roadmap.en.md) · [V7.1.6.3 protocol](motion-v7-1-6-3.en.md) · [简体中文](motion-v7-1-6-3-findings.md) · [V7.1.6.4 protocol](motion-v7-1-6-4.en.md)

**Status: implementation and review fixes are recorded, pending further review; the complete public performance benchmark has not been run, so there are no V7.1.6.3 end-to-end speed-up, VRAM or three-round performance numbers.** This page records engineering and protocol findings only; it does not rewrite old protocols or failure records or read formal sealed archives, private archives, old weights or per-question predictions.

## Reused locked assets need provenance verification

The V7.1.6.3 entry must reuse and verify three public assets together: the V7.1.6.1 public fixture, V7.1.6.2 locked numeric rules and the complete V7.1.6.2 validation result. Verification covers raw-byte digests, version and baseline commit, fixture evaluation/legacy-diagonal hashes and training budget, all 60 rule keys and protocol digest, and validation `summary.sha256`, `numeric_metrics_pin`, full scale, all conditions, five seeds A/B and all-true protocol checks. Any mismatch in digest, scale or protocol must stop before launch; recalibration, rule replacement and overwriting old assets are forbidden.

## Performance timing and verification must be separated

The timed child runs only the old scoring workload; the parent timing window remains from before child launch until exit with result/raw files written. Smoke and every formal timed round run strict behavior equivalence outside the timing window and verify all 60 numeric metrics with the locked V7.1.6.2 rules in a separate diagnostic subprocess. Behavior-comparison, diagnostic-child, rule-check and repeat-round wall times plus diagnostic peak VRAM are recorded separately and never enter performance timing or performance peak VRAM. A smoke verification failure blocks formal rounds; a formal-round failure makes the run invalid and preserves failure artifacts.

## Implementation risks exposed by review

- Device keys must use the real `cuda` key consistently in internal pairing and per-round verification; mixing `gpu` causes real scheduling failures.
- Missing environment information must stop explicitly before any warm-up, smoke or timed child starts: the snapshot must contain non-empty `platform`, `python`, `machine`, `torch`, `cuda_version` and `gpu`. Missing child GPU information sets `environment_ok=false` without crashing or silently continuing.
- Testing only preconstructed paired results is insufficient: a mocked full `benchmark()` regression must traverse warm-up, smoke, three alternating rounds, pair verification, repeat checks and final summary, including missing-environment early stop and failure-record writing.

## Preserved invariants and unverified items

The old CPU single-thread reference, V7.1.6.1 protocol and failure record, original tolerances, 4× safety factor, warm-up, 600 questions, five seeds A/B, three alternating rounds, every-CUDA-faster, median speed-up at least 1.5× and peak reserved GPU memory at most 70% remain unchanged. The complete benchmark has not been run, so no real performance-benefit conclusion is available; any future approved run must still pass asset provenance, all smoke/formal behavior equivalence and numeric verification.
