# Genesis V7.1.6.2 findings: cross-device behavior equivalence and locked numeric rules

[Roadmap](genesis-memory-roadmap.en.md) · [V7.1.6.2 protocol](motion-v7-1-6-2.en.md) · [简体中文](motion-v7-1-6-2-findings.md) · [V7.1.6.3 protocol](motion-v7-1-6-3.en.md)

**Status: V7.1.6.2 was accepted by Astra at commit `a3eed3862b04c04bf2f583c5e3b63371049b30b8`; this page records engineering findings without rewriting or re-scoring old experiments and without copying external full-validation numbers.** Full calibration/validation values live in the pinned public artifacts produced by Dot; V7.1.6.3 verifies their origin and digests rather than recalibrating.

## Boundary learned from the V7.1.6.1 smoke stop

V7.1.6.1 used 32 public paths for smoke. All behavior fields were exactly equal; only two exploratory peak differences exceeded the old tolerance `1e-5 + 1e-4×|CPU|`. The run stopped as designed and the complete three public rounds never started. The old failure record is preserved in [V7.1.6.1 findings](motion-v7-1-6-1-findings.md) and is not modified retroactively.

V7.1.6.2 separates behavior equivalence, numeric stability and performance benefit. Behavior equivalence must be strictly zero-difference, including valid coordinates. Performance benefit remains the separate V7.1.6.1 protocol: CPU reference, 600 questions, five seeds A/B, three alternating rounds, every CUDA round faster, median speed-up at least 1.5× and peak reserved GPU memory at most 70%.

## Isolation and diagnostics

- The independent public calibration set `(28,28)` (200 paths / 100 pairs) and fresh public validation set `(24,44) (44,24) (40,40)` (600 paths / 300 pairs) are disjoint. Each has its own independent diagonal family (32 paths each), disjoint from the regular sets, each other and the legacy diagonal set.
- The isolation audit covers all 11 actual conditions and checks zero point/frame overlap per condition. Behavior comparison uses the validation diagonal family in sync with validation, never the calibration diagonal trajectories.
- Diagnostics cover highest/second peaks, decision gap, zero crossings, H1–H8 error propagation and layer-wise numeric differences. The calibration zero-crossing count remains unmeasured until a real full calibration; it is never written as 0.

## Fail-closed numeric checks and complete promotion

- Any one-sided or both-sided NaN/Inf in numeric tensors, zero finite elements, missing metrics or non-finite values fail numeric stability; there is no zero filling. Coordinate NaN from a normal rejection is behavior-valid only when rejection flags and NaN patterns match on CPU and CUDA.
- Promotion requires full calibration and validation scale, five seeds A/B, all conditions, exactly 60 rule keys and the zero-crossing key set, the protocol digest, and zero behavior differences in calibration and validation diagnostics. Reduced tests can never promote.
- The old tolerance, 4× safety factor, absolute/relative floors and performance thresholds are preserved; V7.1.6.2 does not modify the V7.1.6.1 failure record.

## Direct constraint for V7.1.6.3

V7.1.6.3 reuses the public fixture, locked numeric rules and full validation result from `a3eed3862b04c04bf2f583c5e3b63371049b30b8`. Before running, it must verify versions, baseline commit, fixture/rules/validation digests, protocol digests and full validation checks. Recalibration, rule replacement, tolerance changes and counting extra diagnostic overhead inside performance timing are forbidden.
