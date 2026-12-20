# Genesis V7.3.1 findings (frozen aggregate)

[Roadmap](genesis-memory-roadmap.en.md) · [V7.3.1 protocol](motion-v7-3-1.en.md) · [V7.3.0 findings](motion-v7-3-0-findings.en.md) · [V7.2.4 findings](motion-v7-2-4-findings.en.md) · [简体中文](motion-v7-3-1-findings.md)

**Data source: locked aggregate package `/home/link/Downloads/Genesis-V7.3.1-aggregate.zip` from V7.3.1 frozen-diagnostic commit `af34d6e495713f53190cb5842cbfcd9a15929d4f`. The four aggregate files and independent first SHA-256 values were checked: protocol `586e9593ee8ccdbd9bc88f43377d830d5a0a84a97c1b650c9d542babbbb24f67`, summary `dd810b59d8d2bd2817efd3c4e0c670af75a8e5e9a33256a0a48232a333c93751`, manifest `14395225478f26ec155fc961ab2cd282a0b12018a06c8fda576b55ae5e241260`, verification `575a6ddeb84b1b06816584f62f41408d6dfede77a18394837db3d9e15f79b0ba`; `verification.json` has `verified=true`, `recomputed_decision` identical to `summary.json` `decision`, `optimizer_updates=0`, `inference_repeated=false`, `old_archive_reads=0`.** This page only organises public data in that locked aggregate; it does not read weights, per-question predictions, old sealed splits or `plan.json`, and does not retrain, infer or rescore.

## Main result

The verdict is `decision_label=shorter_supported`: all five seeds support third-step slow-ball L6 better than L11 (4/5 threshold, actual 5/5). Reverse `longer_supported=false`; `readout_unresolved=false`, with true-frame frozen readout 768/768 valid and hit in every seed; `follow_up_reset=true` (5/5 seeds pass both main and protection lines); `training_permission=false`, and the suggested next step is `research_reset_strategy_without_truth_feed`.

| Seed | Step-3 slow L6 hits/valid | Step-3 slow L11 hits/valid | d=c=lower=upper | True-frame readout valid/hits |
|---|---:|---:|---:|---:|
| 1 | 122/128 | 38/128 | 84 | 768/768 |
| 2 | 118/128 | 64/128 | 54 | 768/768 |
| 3 | 118/128 | 41/128 | 77 | 768/768 |
| 4 | 128/128 | 114/128 | 14 | 768/768 |
| 5 | 116/128 | 73/128 | 43 | 768/768 |
| Total | 602/640 | 330/640 | 272 | 3,840/3,840 |

Both groups have zero missing rows in all five seeds, so d, c, conservative lower bound and upper bound coincide; every seed has d ≥13 and no reverse support, and the unresolved-reason lists are empty (no coverage failure, direction mix, amplitude shortfall or readout miss).

## Protection lines and follow-up reset

Seeds 1–5 pass the main line and every protection simultaneously (5/5), so `follow_up_reset=true`. S double-answer (`pair_valid`) is 128/128 for both groups in every seed and step, with double-answer difference 0; step-3 fast-ball validity reaches the threshold in both groups, and step-3 fast-ball plus steps 1/2/3 S double-hit comparisons all clear the pre-registered protection thresholds.

| Seed | Step-3 fast hits L6/L11 | S step-1 double L6/L11 | S step-2 double L6/L11 | S step-3 double L6/L11 | Continuous double L6/L11 |
|---|---:|---:|---:|---:|---:|
| 1 | 126/125 | 128/128 | 128/68 | 120/38 | 120/28 |
| 2 | 128/127 | 128/122 | 128/100 | 118/64 | 118/62 |
| 3 | 128/128 | 128/118 | 128/69 | 118/41 | 118/28 |
| 4 | 128/122 | 128/128 | 128/126 | 128/108 | 128/108 |
| 5 | 128/124 | 128/124 | 126/102 | 116/71 | 114/61 |

Protection passing only recommends next-round research on update/reset strategies without truth feed; it grants no training permission. L6 is compared only with L11 and does not establish six frames as optimal among all lengths.

## Length curve, HALF and state diagnostics

Five-seed totals (single-question per-group per-step maximum 640; S double-hit maximum 640):

| Group | Step-3 slow hits | Step-3 fast hits | Step-3 S double | Step-3 S continuous double |
|---|---:|---:|---:|---:|
| L2 | 0 | 48 | 0 | 0 |
| L4 | 95 | 166 | 26 | 2 |
| L6 | 602 | 638 | 600 | 598 |
| L8 | 469 | 633 | 466 | 434 |
| L11 | 330 | 626 | 322 | 287 |
| RESET | 602 | 638 | 600 | 598 |
| HALF | 518 | 636 | 514 | 498 |

- RESET matches L6 at every common-suffix checkpoint, in state-difference RMS (0), three deltas, predictions, coordinates and rejection reasons; `reset_equal_l6`, `reset_prefix_nonzero`, `half_executed`, `half_prefix_nonzero`, `half_decay_applied`, `first_step_identity_ok` and `state_checks` are true in all five seeds. RESET prediction MSE against true encodings is identical to L6.
- HALF step-3 slow-ball hits are 102/110/76/128/102 across seeds, each between same-seed L6 (122/118/118/128/116) and L11 (38/64/41/114/73); seed 4 has HALF=128 equal to L6 rather than strictly interior. This description does not change the main verdict.
- State-difference RMS against L6 (step-3 slow, range of five per-seed medians): L11 drops from 0.0243–0.0301 before reading −5 to 0.0037–0.0088 after consuming −5…0 and 0.0041–0.0072 after feeding back predictions +1/+2; `after_zero` cosine is 0.9645–0.9918. HALF drops from 0.0122–0.0150 to 0.0019–0.0045 with cosine 0.9902–0.9979. Their `before_minus5` cosine is null for all 128 slow and 128 fast rows because L6 state is zero; RESET `after_zero` cosine is 1. Smaller state difference is descriptive, not causal improvement.
- Step-3 slow-ball prediction MSE against true target encodings (median of five per-seed medians; raw-4/learned-12 channels, ×1e−5): L2 48.90/23.42, L4 13.86/6.78, L6 8.21/2.27, L8 13.12/2.73, L11 12.72/2.94, RESET 8.21/2.27, HALF 9.07/2.34; L6 is lowest among the five lengths and HALF lies between L6 and L11.
- Descriptive step-3 direction/quadrant differences show non-negative slow-ball L6−L11 differences in every direction and quadrant and small fast-ball differences; no subgroup wins are declared.

## Old-domain bridge

The bridge's 30 X/Z blocks across five seeds × three steps and 10 Z H6/H8 S-mask checks all matched (`blocks_match=30`, `masks_match=10`, `all_match=true`); all `X−Z=(X−Y)+(Y−Z)` decomposition identities hold (`decomposition_algebra_ok=true`). The old domain only checks implementation and explains old phenomena; it never votes in the new domain.

## Interpretation boundary

Conclusions are limited to V7.2.3 frozen clean A seeds 1–5, this public clean constant-velocity fixture and the locked aggregate. Six frames match the original training history length; training-length fit, observation span, spatial content, new networks, actions, collisions, new noise, external retrieval and velocity-label input were not tested. No hidden-state saturation, universally optimal length or occlusion memory is claimed, and training or deployment of truth-frame interventions is not authorised. The formal aggregate files and independent SHA values are locked; no private weights or per-question material were read.

## Evidence map

| Conclusion or number | Source | Verified |
|---|---|---:|
| Main verdict `shorter_supported` (5/5), reverse false, `readout_unresolved=false`, `follow_up_reset=true` (5/5), `training_permission=false` | `summary.json` `decision`, matching `verification.json.recomputed_decision` | yes |
| Step-3 slow 602/640 vs 330/640; per seed 122/38, 118/64, 118/41, 128/114, 116/73 (all valid 128) | `summary.json` `per_seed[*].groups.L6/L11` and `decision.per_seed` | yes |
| Step-3 fast, S steps 1/2/3 double-hit and continuous double protection results | `summary.json` `per_seed[*].groups` and `decision.per_seed[*].protection` | yes |
| True-frame readout 768/768 valid and hit in all five seeds; no readout miss | `summary.json` `per_seed[*].real_readout` | yes |
| Old bridge 30 blocks, 10 masks and decomposition identities all passed | `summary.json` `old_bridge` | yes |
| L2/L4/L6/L8/L11/RESET/HALF curves, HALF betweenness, state diagnostics and MSE | `summary.json` `per_seed[*].groups/descriptive/state_diagnostics` | yes |
| Four aggregate files match independent SHA-256; verification recomputed decision matches | `sha256sum` checks and `verification.json` | yes |

## Current state

The V7.3.1 frozen aggregate and verdict remain unchanged; this page only archives findings, with no new experiment, training or merge. Whether to design a next round for update/reset strategies without truth feed remains for Astra to decide from this page and the protocol.
