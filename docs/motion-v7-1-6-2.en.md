# Genesis V7.1.6.2 · Cross-device numeric stability and behavior equivalence

[Roadmap](genesis-memory-roadmap.en.md) · [V7.1.6.1 protocol](motion-v7-1-6-1.md) · [V7.1.6.1 findings](motion-v7-1-6-1-findings.md) · [简体中文](motion-v7-1-6-2.md)

**Status: implementation and public validation protocol; pending Astra review.** Base `524e63695761828ada93998fff1193df60fd9df9`, independent branch `experiment/motion-v7-1-6-2`. This branch only adds the public synthetic numeric/behavior protocol, tests and bilingual docs; it does not read formal sealed materials, re-evaluate old experiments, start full validation, or merge the PR.

## Background and separated verdicts

V7.1.6.1 stopped at the public smoke stage because of the old peak tolerance: behavior differences were all zero, while two exploratory conditions exceeded `1e-5 + 1e-4×|CPU|` (see [V7.1.6.1 findings](motion-v7-1-6-1-findings.md)). V7.1.6.2 preserves the old thresholds and failure record without retroactive changes and separates three verdicts:

1. **Behavior equivalence (`behavior_equivalence`)**: strict zero differences, including exact valid coordinates, valid flags, every rejection reason, hits, per-pair double hits, missing positions, denominators, the 19 per-seed checks and the final verdict. Numeric tolerance is never used for behavior.
2. **Numeric stability (`numeric_stability`)**: rules fitted and locked on an independent public calibration set, then applied to a fresh public validation set; reports highest peak, second peak, decision gap, zero crossings, H1–H8 error propagation and layer-wise numeric differences.
3. **Performance benefit (`performance_benefit`)**: the unchanged V7.1.6.1 CPU reference, public 600-question, five-seed A/B, three-round thresholds (median at least 1.5×, peak reserved GPU memory at most 70% of device memory) remain a separate protocol; V7.1.6.2 reports `not_evaluated` and does not replace it.

Corrected V7.1.6.1 field semantics: `eligible` means the complete official profile, correctness, boundary and natural-sample adequacy prerequisites hold (performance thresholds excluded); `suggested` additionally means the three-round performance suggestion passed. Non-public, missing-round, smoke/warmup-skipped or prerequisite-failed runs are `eligible=false`.

## Independent public sets

New public anchors use the `motion_v716_data` public renderer. Calibration and validation point/frame sets are disjoint; translation overlap with the historical public domain is still possible by source construction and pixel-level independence from history is not claimed.

- **Numeric calibration set**: family `(28,28)`, 200 trajectories / 100 pairs; used only to fit and lock numeric rules.
- **Fresh public validation set**: families `(24,44) (44,24) (40,40)`, 600 trajectories / 300 pairs; opened only after the rules are locked, never used for tuning.
- Both contain public synthetic trajectories only. The fixture reuses V7.1.6.1 public 8/8 five-seed A/B models and 10 independent CPU calibration probes (2,000 one-step updates/model, 20,000 total, zero scoring updates; noise applies to about 50% of windows overall, not fixed per batch).

## Diagnostics and rules

- Highest peak `peak1`, second peak `peak2`, decision gap `peak1-peak2`, zero-crossing counts, minimum absolute peak and minimum decision gap per step.
- H1–H8 error propagation: maximum absolute error, relative error, RMS and H8/H1 growth for each peak/gap/layer diagnostic key.
- Layer-wise numeric differences: `encode`, `learned_image`, `initial_hidden`, `transition_initial`, `transition/h1..h8`, `predict_delta/h1..h8`, `forecast/h1..h8`, `hidden/h1..h8`, paired on identical public batches/conditions.
- Rules are fitted on the independent calibration set and locked: per key `atol=max(1e-7, 4×calibration max absolute error)`, `rtol=max(1e-5, 4×calibration max relative error)`; zero crossings must not exceed the calibration count (currently 0). `numeric_rules.json` is pinned by raw-byte SHA-256; validation reads but never edits it and rejects mismatch in rules, commit or source digests.
- Behavior equivalence compares the unchanged V7.1.6.1 CPU reference against CUDA bulk rollout per question on the validation set, covering main/exploratory conditions, baselines and summaries; any valid-coordinate or behavior difference fails and cannot be hidden by equal aggregates.

## Entry points

```fish
set py /home/link/trainvenv/bin/python
# Generate the official public fixture with the V7.1.6.1 entry (official budget; --device cuda optional)
$py -B -m experiments.motion_v7161_bench fixture --root "$fixture" --device cuda > "$fixture_output.json"
set fpin ($py -c 'import json,sys;print(json.load(open(sys.argv[1]))["fixture_pin"])' "$fixture_output.json")
# Fit and lock numeric rules on the public calibration set only
and $py -B -m experiments.motion_v7162_numeric audit
and $py -B -m experiments.motion_v7162_numeric calibrate --fixture "$fixture" --pin "$fpin" --root "$cal" --execute-calibration > "$cal.json"
and set rpin ($py -c 'import json,sys;print(json.load(open(sys.argv[1]))["rules_pin"])' "$cal.json")
# Open the fresh public validation set only after locking; rules are read-only
and $py -B -m experiments.motion_v7162_numeric validate --fixture "$fixture" --pin "$fpin" --rules "$cal/numeric_rules.json" --rules-pin "$rpin" --root "$val" --execute-validation > "$val.json"
```

The output records `decisions.behavior_equivalence`, `decisions.numeric_stability`, `decisions.performance_benefit` and `eligible_for_performance` (behavior and numeric prerequisites); `performance_benefit` remains `not_evaluated` and requires the separate unchanged V7.1.6.1 three-round public protocol. Do not start full validation, read old sealed archives, or re-evaluate old experiments.
