# Genesis R-JEPA V7.4.1 · When H8 goes wrong, can the memory still read the right velocity?

[Roadmap](genesis-memory-roadmap.en.md) · [V7.4.0 findings](motion-v7-4-0-findings.en.md) · [V7.4.0 protocol](motion-v7-4-0.en.md) · [简体中文](motion-v7-4-1.md)

**Original submission status (see R1 below): protocol implementation, public regression, bilingual docs, CPU/CUDA zero-update preflight and synthetic chain smoke are complete and awaiting Astra review; no formal diagnostic, training, scoring or merge has run.** This round is a frozen mechanism diagnostic with one main question: on B's clear autonomous rollout, before H8 is generated, can a fixed low-capacity probe recover the right eight-class velocity from the hidden state on rows where H8 localization fails? New probes are supervised ridge probes for diagnosis only and are never fed back to the model. V7.4.0's verdict remains `unresolved`, `follow_up=false`. The implementation is based on PR #65 navigation commit `28d02e3b590b90f2b7beddabc1e9bc0691ed2ec0`, preserving PR #64 V7.4.0 source, tests, weight locks and history.

## 1　Baseline, version and boundaries

- Research baseline PR #64 commit `3160110cc595143c1663b66e5ed1466f668c14d0`; navigation baseline PR #65 commit `28d02e3b590b90f2b7beddabc1e9bc0691ed2ec0`; independent branch `experiment/motion-v7-4-1`, PR target `docs/genesis-navigation`. Old protocols, scorers, training code, weights and archives stay untouched.
- V7.4.0 aggregate SHA-256 is fixed at `4577b92eadbefa2dcff2cef18610c2ade3cb21f9620c7fcc95526e437dad6ea1`. Formal `lock` verifies `summary.json` against that pin, reads `train_pin`/`calibration_pin` and their `plan_pin` links without opening plan files, and calls `motion_v740_run.verify_all_scoring_assets_or_raise` once for all 15 online weights and 15 original readouts, consuming returned handles only in the same process.
- Scope adds only `experiments/motion_v741.py`, `experiments/motion_v741_run.py`, `tests/test_shared_visual_v741.py`, bilingual protocol pages and V7.4.0 findings pages, plus bilingual state/index/research-decision/roadmap entries. Infrastructure reuses existing pure functions and verification entries; no cross-version framework is added. A future second shared protocol needs its own extraction PR.
- NO CLAUDE is obeyed: local shell, Python/PyTorch, git/gh, fish and read-only cross-review subagents; no Claude. Public regressions use public/synthetic fixtures only; no private archive, per-question predictions, old exam or sealed split is read; no formal diagnostic, training, optimizer update, tuning or merge is started.

## 2　Public fixture and time definitions

Reuse `motion_v740_data` `path`, `VELOCITIES`, `pairs_for`, `verify_pairs` and `motion_v2_data.ordered_hash`. For each origin, iterate i=0..3, j=0..3, then the eight original velocities to build `path(x+i,y+j,u,v)`; coordinates are half-metre units, time −5…10, 64×64 single channel, clear frames only. This is a public mechanism diagnostic with no sealed split authority.

| Split | Two origins | Rows | S/O pairs |
|---|---|---:|---:|
| CAL fit | (41,55), (81,70) | 256 | 128 / 128 |
| EVAL diagnostic | (54,84), (70,44) | 256 | 128 / 128 |

- Each split has 32 rows per velocity class; per origin/time each velocity appears once in each of 16 phases `(x mod 4, y mod 4)`. S/O are different pairings of the same rows and do not add sample size; keep original row ids across batches.
- Public CPU ordered hashes: CAL=`a33a5d93ab0baac117e120b8d496feeac10e94750ec3902bf461f2820c85c186`, EVAL=`a7b6f5c1d0928b2ab34cf790e9839d64745dbb461d5f6dbae74ff32e2b905316`. Four blocks have pairwise-disjoint rendered hashes: 1,344 unique frames; 512 ordered prefixes unique; zero overlap with V7.4.0 public 8-family + parity continuous six-frame windows and 336 overlapping single frames; reconstructed from public geometry only.
- Seeds 1–5 use A, B, C and untrained I. I is reconstructed with `motion_v740_train.fresh(seed)` and checked against the three-arm receipt `init`; I has no formal coordinate readout and is used only as a same-seed probe contrast (B−I, A−I, C−I and B's W F₇/X₇ newly correct/lost).
- Streams: **F autonomous** sees only t=−5…0, native `forward(...,10)` matches `rollout(...,10,cut=None)` intermediates; reuse `motion_v740_score` template energy/decoding/rejections/hits. **R true history** continues from the same m₀, updates with true xₜ encodings to mₜ and never consumes xₜ₊₁. **Z** encodes only the current true frame without memory. F and R m₀ are bitwise equal.
- Time alignment: m₀ is after six history frames and before H1; `states[7]` is m₇ after consuming step seven and before predicting H8; `preds[7]` gives H8; never use a state updated after H8. Test t=0…9, main t=7, H9/H10 only beyond the training horizon.

## 3　Probe, main decision and cross tables

- Feature sketch is fixed 152 dimensions: 16 spatial channel means plus upper-triangle (including diagonal) pairwise product means, 136; input is mₜ or true-frame encoding only. Labels are true displacement between the last two history frames encoded 0…7 in original `VELOCITIES` order; no coordinates, time, row id, seed, pairing, arm or stream marker may enter.
- Fit per model/time from CAL F/R/Z on eight-class one-hot ridge: CPU float64 single thread, CAL mean/population std, drop columns with std ≤1e-10, centre target, ridge `0.01×256`, solve normal equations, intercept target mean; no columns → class prior; reject nonfinite; freeze mask/mean/std/target mean/weight/column order/source. EVAL transform only; transfer reuses all source-probe parameters. Max score chooses class; exact tie chooses smallest class id and counts; scores are not probabilities.
- Shortcuts: F₇(F₇→F₇), R₇(R₇→R₇), X₇(R₇→F₇), Z₇(Z₇→Z₇), F₀(F₀→F₀), output for all t; t=0 F/R/X outputs identical; Z₀ expected hits 32/256, speed 128/256, direction 64/256; report top1−top2 margin and tie count.
- Main decision is per-seed B only. For 256 rows, H8 coordinate readout gives hit / valid-miss / reject; W is the union of the latter two with fixed denominator and rejections retained. Report F₇/X₇ hits by H8 state and speed; W F₇/X₇ joint 2×2 table, H7 state, H8 state, step state, and F₇ hit/miss × step state × H7 state cross table.
- Pre-registered rules:
  1. **Control**: B true-frame readout all hits/no rejection; F₀,R₇ ≥192/256; Z₇ ≤64/256; else `control_unresolved` with reasons, never swap probes.
  2. **Recoverable on failures**: `|W|≥32`, F₇ ≥192/256, `4×F₇_W ≥ 3×|W|` → `recoverable_on_failures`; when control passes and `|W|≥32`, `4×X₇_W ≥ 3×|W|` → `transfer_ok`; `10×(F₇_W−X₇_W) ≥ |W|` → `transfer_gap`, independent flags.
  3. **Reduced decodability**: `|W|≥32`, F₇<192, `F₀−F₇ ≥26`, `R₇−F₇ ≥26`, W F₇ <75% → `reduced_decodability`; otherwise `unresolved` (small W vs mixed).
  4. **Total**: same main label on ≥4/5 seeds supports that direction; no pooling across seeds/arms/times; any B true-readout abnormal forces total `unresolved`. Output `diagnostic_follow_up` (recoverable→residual prediction and position accumulation; reduced→independent representation summary; else retain disagreement) and independent `training_authorized=false`.
- Step cross: all counts use only W as denominator (`|W|`, not 256); rows with valid H7 and H8 positions compare `predH8−predH7` with true step; Euclidean ≤0.25 m is correct; missing endpoint is not static; position error and stride report denominators, and MAE/P95/stride means are null unless every W row has complete endpoints/coordinates.

## 4　Two auxiliary diagnostics

### 4.1　Time, space and contraction

- Original frozen readout reports each arm's H1–H10 single, S/O double/valid/rejection counts and clear H6–H8 continuous S double; all tables give denominators and are not subtracted from old sealed 300 pairs.
- Within a trajectory, compare each prediction zₕ with all ten true-frame encodings by per-element MSE; output 10×10 nearest-time confusion, separate exact ties (not hits), signed offset nearest−h, correct-time distance and ratio to repeated last frame; compute raw-4 and learned-12 channels separately. Controls: true-to-true, constant zero, repeat-last; retain and mark indistinguishable learned truth.
- For F/R states mₜ use all 16 hidden channels jointly. For predicted and true visual latents use raw-4 and learned-12 separately. For each measurement: flatten 256 rows, column-centre, `G=XXᵀ/(256×dim)`, float64 trace and effective rank `exp(−Σp log p)`; only `|λ|≤1e-12×max(1,max eigen)` negative eigenvalues are rounding, more negative stops; zero trace → null rank + constant; zero denominator ratio null; also report S-pair mean squared difference. Report contraction signs only, no JEPA collapse claim.

### 4.2　Historical and frozen-local gradients

- Read `gradient_logs` from verified `train.json`: B/C × five seeds × updates 1001/1501/2000 exactly 30 entries, A empty; keep fields/finiteness/count/zero-denominator checks, weighted tail (no second 0.01), eight parts; replay prefix/tail losses bitwise in native V7.4.0 FP32 operation order; never retrain to fill.
- For 15 final online weights, run EVAL original order 16 batches × 16 rows, FULL(B) and CUT(C) on the same weights/batch, 480 graphs total, clips only −5…8; deep-copy verified model, eval, allow parameter grads; true target uses current online encoder no-grad output marked `online_stopgrad_surrogate`, `SimpleNamespace(target=model,variance_weight=0)`, reuse `loss_terms` B/C main; never build graph inside inference_mode.
- `P=0.8L1+0.05(L2+L3+L4+L5)`, `T=0.01(L6+L7+L8)`; `p=∇P`, `f=∇T_FULL`, `c=∇T_CUT`, `b=f−c`. Predictions, losses, p match bitwise; CUT tail cannot flow through encoder but shared transition/predict_delta still get direct grads. Keep structural None as zero only at same parameter-vector positions; use `autograd.grad` only, no optimizer/backward write/clip/EMA; before/after weight digest equal and `.grad` always None.
- Report all-parameter and `learned_image`/`transition`/`predict_delta` groups: p and f/c/b norms, ratio, dot, cosine, `−〈p,g〉/‖p‖²`, missing counts; CPU float64 aggregation; zero norm → null cosine, zero denominator → null ratio; 16-batch equal-weight medians, negative-dot batch counts, per-batch scalars; check dot/missing additivity. Negative dot describes first-order direction only, not actual AdamW update or training failure cause.

## R1 — Single recovery after the calibration timer failure

The original run at `04df7c60d281a3b4876bad5709e4beb4913d6c98` stopped after probe writes and before the calibration receipt. Its protocol digest is `7b592fa982785c36dd76b3edf501fae594897eeec796bed42688cdc1c955beff`. Preserve the failed directory, both locks and the logs. Record the failed 12.75 s wall time separately. Its CUDA timing and memory peaks remain unknown.

Use one direct child commit. The new public preflight exercises two CUDA event pairs around small calibration and diagnosis workloads. Both `cuda.timer_smoke_s` values must be finite nonnegative seconds. Intervals can include host waits. Two timer and recovery tests supplement the original 16. Repeat public CUDA acceptance on the repair.

After approval, keep the V7.4.0 asset root and aggregate pin as `--old-root` and `--old-pin`. Set `--recover-from` to the failed V7.4.1 directory. Only a new sibling with suffix `.r1` is allowed. Check the old protocol, environment, sources, two claims, absence of later receipts and 20 probe files. Bind the prior protocol and post-failure snapshot into the new protocol. Snapshot hashes cannot establish pre-failure integrity.

Refit CAL once in the new directory under the same rules. Do not reuse unsealed probes. Compare all 600 slot digests by model, time and source before the calibration receipt, before the diagnostic claim and at verification. Use the new first pins downstream. Stop on incomplete evidence, prior execution, discrepancy or failure. Never remove locks, reconstruct old receipts, change thresholds, train or repeat diagnosis.

## 5　Implementation, stages and verification

New files: `experiments/motion_v741.py`, `experiments/motion_v741_run.py`, `tests/test_shared_visual_v741.py`, bilingual `docs/motion-v7-4-1.md/.en.md` and `docs/motion-v7-4-0-findings.md/.en.md`; bilingual state/index/research-decision/roadmap entries updated. Old source, protocols, tests, CI, credentials and artifacts untouched.

Stages: `self-test → preflight → lock → calibrate → diagnose → verify`. Each stage prints one JSON stdout, failure non-zero (exit 1); formal locks are exclusive, written once and saved read-only with first digest; previous locks/pins are verified before claiming; existing/unknown output stops read-only first. Actual arguments:

```sh
PYTHONPATH=. python -B -m experiments.motion_v741_run self-test
PYTHONPATH=. python -B -m experiments.motion_v741_run preflight --device cuda
PYTHONPATH=. python -B -m experiments.motion_v741_run lock --old-root <old-root> --old-pin <aggregate-sha> --recover-from <failed-v741> --out <new-out> --device cuda
PYTHONPATH=. python -B -m experiments.motion_v741_run calibrate --old-root <old-root> --out <new-out> --pin <protocol-pin> --device cuda
PYTHONPATH=. python -B -m experiments.motion_v741_run diagnose --old-root <old-root> --out <new-out> --pin <protocol-pin> --calibration-pin <calibration-pin> --device cuda
PYTHONPATH=. python -B -m experiments.motion_v741_run verify --out <new-out> --pin <protocol-pin> --calibration-pin <calibration-pin> --manifest-pin <manifest-pin>
```

- `self-test`: CPU public geometry/baselines/synthetic boundary checks and a small synthetic lock chain (real temp pins/claims/tamper/duplicate refusal), zero old-archive reads; independent of CUDA and makes no skip claim.
- `preflight`: public CUDA zero-update, deterministic FP32, TF32/AMP off, no silent CPU fallback; batch 16, CPU auxiliary 6 threads, ridge CPU float64 single-thread then restored; small public native discrete coordinates/rejections/hits/pairs CPU/CUDA and same-device repeats, plus small FULL/CUT zero-update gradient and linear-algebra checks; report probe cross-device max score diff, near ties, class differences and tie jitter without treating numeric tie jitter as model change. Full validation is separate from formal run.
- `lock`: verify old aggregate pin, summary `unresolved`/`follow_up=false`, train/cal chain, all 30 assets and unchanged V7.4.0 baseline source before creating output/claiming lock; failure leaves no claimed formal lock.
- `calibrate`: CAL model outputs only; fit 20 models × 10 times × 3 sources = 600 logical probe slots from verified old weights and I reconstructions; save parameters/constants/dropped columns/counts/digests locally read-only; CPU single-thread fit then restore 6 threads; no EVAL read.
- `diagnose`: verify old assets, calibration pin/full probe list and parameters, claim once, run public EVAL once; save F/R/Z/I, time/dispersion, original readout and step cross, historical and frozen-local gradients; no EVAL fitting/re-normalisation/threshold search; zero optimizer updates.
- `verify`: recompute margins, denominators, thresholds, per-seed votes, dot/missing additivity and lock chain only from integer cross tables, confusion matrices, gradient scalars and history receipts without forward inference; verify manifest three JSON + `.sha256` sidecars; stop on any hash/identity/nonfinite/leak/equivalence/count/duplicate anomaly. New probes and per-question/model data stay local, not uploaded.

**Public regression and local results**: `tests/test_shared_visual_v741.py` has 18 tests covering time offset, future frame independence of F and its probe, R reads only to t, original S/O pairing, multi-batch extraction order, history-log failures, F₀/R₇/Z₇ and readout-total boundaries, opposite CUT branch, zero gradient, constant rank, exact tie, zero std, transfer source normalisation, calibration freeze, shuffle/thread restore, W=31/32/33, 191/192, 64/65, diff 25/26, 75% integer boundary, missing endpoints, 3/5 vs 4/5, cross-seed pooling, last weight/probe corruption zero lock, one-cell aggregate tamper, forged old pin, duplicate execution, isolated synthetic-repo source tamper, small lock-chain self-test, native V7.4.0 FP32 gradient-log roundtrip, I-model CUDA state/device, joint 16-channel contraction, CUDA two-event timer end-event rejection, and R1 snapshot/600-slot recovery-constraint tests, plus public CPU/CUDA preflight. Local run: 18/18 pass (CPU path with no CUDA-skip claim), `self-test` booleans all from actual measurement, `preflight --device cpu` and `preflight --device cuda` pass (native discrete diff 0, same-device repeat exact, probe max score diff ≈6.47e-4, near ties 100, class differences 0, non-tie jitter 0; CUDA two-segment `timer_smoke_s` calibration 1.454477783203125 s, diagnosis 0.046758655548095704 s), and synthetic old-asset `lock→calibrate→diagnose→verify` smoke passes (CPU; synthetic verdict has no scientific meaning, `verify` recomputation matches). Synthetic smoke/preflight are not formal results.

## 6　Clause mapping and unverified items

|Design clause|Implementation|Verification|Status|
|---|---|---|---|
|§2 baseline/version/locks|`motion_v741_run.py` lock/verify; constants in `motion_v741.py`|synthetic old root lock, corruption/forgery/tamper/duplicate tests|public pass; formal not run|
|§3 public geometry/streams/time|`geometry_audit`, `extract_model`, `baseline_checks`|1344/336/0/512, F/R causality, future independence, baselines|pass|
|§4.1 ridge probe/transfer|`sketch`, `fit_ridge`, `apply_ridge`, `evaluate_probe`|tie/zero std/source-normalisation/freeze/save, Z₀ invariants|pass|
|§4.3 main decision/step cross|`main_counts_from_B`, `seed_decision`, `decide_main`|all boundaries, missing endpoints, 3/5 & 4/5, pooling, readout failure|pass|
|§5.1 time/contraction|`time_match_summary`, `dispersion`, `contraction_summary`|time offset, constant rank, controls, structure checks|pass|
|§5.2 historical/local gradients|`validate_history_logs`, `gradient_for_batch`, `gradient_local_measure`|FULL/CUT branch, zero gradient, 16 batches zero update, additivity|pass|
|§6 stages/locks/regression|`motion_v741_run.py`, `test_shared_visual_v741.py`|18 public tests, CPU/CUDA preflight, synthetic full-chain smoke|pass; formal not run|

**Unverified**: one formal CUDA diagnostic (20-model EVAL, 15-weight local gradients, 600 probes, all T/R/X/Z/I tables), real GPU peaks/timing, formal main verdict and later public follow-up, CI status (not awaited), merge. Dot one-shot manual is `/home/link/genesis-motion-v741-handoff.md`.
