# Genesis V7.1.6.3 · Public performance benchmark on locked assets

[Roadmap](genesis-memory-roadmap.en.md) · [V7.1.6.3 findings](motion-v7-1-6-3-findings.en.md) · [V7.1.6.2 protocol](motion-v7-1-6-2.en.md) · [V7.1.6.2 findings](motion-v7-1-6-2-findings.en.md) · [V7.1.6.1 protocol](motion-v7-1-6-1.en.md) · [简体中文](motion-v7-1-6-3.md)

**Status: implementation and execution protocol; pending Astra review.** Base `a3eed3862b04c04bf2f583c5e3b63371049b30b8`, independent branch `experiment/motion-v7-1-6-3`. The new entry reuses the verified public fixture, locked numeric rules and complete validation result; it does not recalibrate, change tolerances, start a full benchmark, or merge the PR.

## New and old entry boundaries

- **Old entry preserved:** `experiments/motion_v7161_bench.py`, `experiments/motion_v7162_numeric.py` and `docs/motion-v7-1-6-1-findings.md` are unchanged; the old protocol, failure record and numeric gates remain intact. Engineering findings are in [V7.1.6.2 findings](motion-v7-1-6-2-findings.en.md).
- **New entry:** `experiments/motion_v7163_bench.py` adds `verify-assets` and `run`. Before timing, it verifies the three reused assets and their digests, then runs the old scoring workload for performance timing and executes strict behavior checks plus locked-rule numeric verification in separate phases.

## Reused assets and provenance verification

Before a run, all three assets must be supplied and verified:

1. Public fixture directory and `fixture_pin`: check inventory, raw-byte SHA-256 of `manifest.json`, `manifest.sha256`, public fixture version, baseline commit `a3eed3862b04c04bf2f583c5e3b63371049b30b8`, protocol source digests, training budget, public evaluation/diagonal hashes, weight/probe/state digests. A complete public fixture must have 2,000 updates/model (20,000 optimizer updates total, zero scoring optimizer updates, zero archive reads); reduced fixtures are rejected by the official entry.
2. Locked rules and `rules_pin`: verify the raw-byte SHA-256 of `numeric_rules.json`, V7.1.6.2 rule version, base `524e636...`, source commit `a3eed...`, source/protocol digests, fixture pin and full calibration checks (200 paths / 100 pairs, 32 calibration diagonal paths, all 11 conditions, five seeds A/B, all 60 rule keys, zero-crossing key set and zero calibration behavior differences). Recalibration and rule replacement are forbidden.
3. Complete validation result directory and `validation_pin`: verify `summary.json`, `summary.sha256` and `numeric_metrics.json`; require the validation pin file and summary digest to match, `numeric_metrics_pin` to match the metrics file, version/baseline/fixture pin/rules pin/protocol digest to match, full 600 paths / 300 pairs plus 32 validation diagonal paths, five seeds A/B, all conditions, all `protocol_checks` true, `eligible_for_performance=true`, strict zero behavior differences and locked rules passing on the pinned metrics.

Any mismatch in origin, digest, scale or protocol stops before launch; old assets are never repaired, overwritten or regenerated.

## Behavior equivalence, numeric verification and diagnostic isolation

- **Performance timing window:** each timed child runs only the V7.1.6.1 scoring workload (loading the verified fixture, main conditions, all exploratory conditions, baselines, summaries and the 19 per-seed checks). The parent times from before launch until the child exits and writes `result.json`/`raw.pt`, matching the old protocol.
- **Both smoke and formal timed rounds are verified:** after each smoke round and each formal CPU/CUDA pair exits, the parent first runs the V7.1.6.2 strict behavior comparison (valid coordinates, valid flags, rejection reasons, hits, pair double hits, missing patterns, denominators, 19 checks and final verdict) on that pair's `result.json` and `raw.pt`. It then runs V7.1.6.2 diagnostics in a separate diagnostic subprocess on the same profile paths and legacy fixture diagonal, requires all diagnostic behavior differences to be zero and applies the locked rules to all 60 metric keys. Any smoke failure stops before formal timing; any formal-round verification failure makes the run invalid (`valid=false`, `eligible=false`) and preserves all artifacts.
- **Extra diagnostic overhead is isolated:** behavior-comparison wall time, diagnostic-child wall time, rule-check wall time and repeat-round behavior time are recorded in `diagnostic_overhead` and each round's `verification.overhead`, never added to `cpu_wall_s`/`gpu_wall_s`/speed-up/median speed-up. Diagnostic child peak memory is also reported separately, never as performance peak VRAM. `plan.json` and `summary.json` state both timing and diagnostic scopes explicitly.
- **Environment preflight:** before launching any warm-up, smoke or formal timed child, verify the environment snapshot has non-empty `platform`, `python`, `machine`, `torch`, `cuda_version` and `gpu`. Missing information stops explicitly without writing a plan or starting a child. Missing child environment information or a GPU-name mismatch marks `environment_ok=false` and blocks promotion.
- **Old protocol invariants:** warm-up, 600 questions, five seeds A/B, three alternating `cpu->cuda`, `cuda->cpu`, `cpu->cuda` rounds, every round CUDA faster, median speed-up at least 1.5× and peak reserved GPU memory at most 70% remain unchanged; question count, seeds, rounds, warm-up, thresholds and tolerances are not changed.

## Entry points

```fish
set py /home/link/trainvenv/bin/python
cd /home/link/project-genesis
$py -B -m unittest tests.test_shared_visual_v7163 -v
$py -B -m experiments.motion_v7163_bench verify-assets \
  --fixture "$fixture" --pin "$fpin" \
  --rules "$rules/numeric_rules.json" --rules-pin "$rpin" \
  --validation "$validation" --validation-pin "$vpin"
# Run only after explicit Astra approval; do not start a full benchmark now:
# $py -B -m experiments.motion_v7163_bench run \
#   --fixture "$fixture" --pin "$fpin" \
#   --rules "$rules/numeric_rules.json" --rules-pin "$rpin" \
#   --validation "$validation" --validation-pin "$vpin" \
#   --root "$bench" --profile public --execute-public
```

`verify-assets` prints asset provenance and check results. `run` writes pinned `plan.json`, `summary.json`, `checklist.json`, `manifest.json` and `.sha256` files; a smoke failure writes locked `failure.json`/`failure.sha256`. A formal verification failure marks `status="invalid_formal_round"`, `valid=false` and blocks promotion while preserving the failure site. Do not read old sealed archives, formal splits, private archives, old weights or per-question predictions; do not recalibrate, change tolerances or start a full benchmark.
