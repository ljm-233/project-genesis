# Genesis V7.2.0 findings

[Roadmap](genesis-memory-roadmap.en.md) · [V7.2 protocol](motion-v7-2.en.md) · [简体中文](motion-v7-2-findings.md)

**Data source: two aggregate attachments from PR #51 run commit `ed38e3aa75b9259e31f1a46e9163baaf4540eb39`.** `protocol(2).json` (SHA-256 `d403f6267fce1e03827dd8cdac1c317331bdbe320d7f5fcd44c66fa517061f13`) and `summary(20261220-045041).json` (SHA-256 `52508524db1b6c311d34235f2720df487080fa12d5a04cbee602c7e5aba8a18b`). The raw attachments are not committed to the repository; this branch did not read private archives, per-question predictions or weights, and did not train, infer or rescore. This page only organizes and independently recomputes the aggregate data; the original protocol, thresholds and failure records remain unchanged.

## Scope and binding

The `protocol_pin` in `summary(20261220-045041).json` equals the SHA-256 of `protocol(2).json`; its `commit` is `ed38e3aa75b9259e31f1a46e9163baaf4540eb39`. The `rules` in `protocol(2).json` match the pre-registered scope in the [V7.2 protocol](motion-v7-2.en.md): `history=6`, `horizon=8`, `batch=24`, `radius_m=0.25`, 300 pairs per condition per seed (1,500 pairs across five seeds), `noise_seed=715`, `last_positive=0.06`, `noisy_h6_gain=30`, `clean_h8_gain=15`, `max_pair_loss=6`, `max_speed_loss=9`, `max_valid_loss=3` and `min_seeds=4`. The protocol attachment records CUDA deterministic FP32, six CPU threads, batch size 24, true for `reference_match`, `lower_median_match`, `unchanged_first`, `repeatable` and `zero_probe_rejected`, and `archive_reads=0` and `optimizer_updates=0`; the protocol does not certify CPU/CUDA equivalence.

## ① B background correction

**Noisy H6 double-hit rate rose from 5.67% to 40.13%, but only 1/5 seeds passed the full exploratory gate.** Noisy H6 double-hit counts were 85/1,500 for A and 602/1,500 for B; paired changes were 526 gained pairs and 9 lost pairs (net +517 pairs). `exploratory_screen.B` records only 1/5 seeds passing with `follow_up=false`; the rate increase must not be written as effective or fixed.

- Calculation: 85 ÷ (5 × 300) × 100 = 5.6667% → 5.67%; 602 ÷ (5 × 300) × 100 = 40.1333% → 40.13%.
- Per-seed paired gains were `[88, 142, 49, 164, 83]` and losses were `[1, 0, 0, 0, 8]`; their sums are 526 and 9, and the net change is 526 − 9 = 517.
- The original exploratory verdict is preserved as reported: `checks.B.support` is true only for seed 4, giving `exploratory_screen.B.seeds=1`.

## ② C/D raw-channel hard clipping

**Clean H8 double hits fell from 336/1,500 to 22/1,500.** Clean H8 double-hit counts were 336/1,500 (22.4%) for A, 22/1,500 (1.4667%) for C, and 22/1,500 for D; clean D reuses clean C by protocol, so they are identical. `exploratory_screen.C.seeds=0` and `exploratory_screen.D.seeds=0`; neither passed the full exploratory gate.

Reduced out-of-range statistics did not mean more accurate prediction: for clean H8, the five-seed mean `raw_outside_fraction` fell from 0.552099 for A to 0.369327 for C/D and the mean `raw_excess_rms` fell from 0.004719 to 0.001951, while clean H8 double hits fell from 336/1,500 to 22/1,500. The raw-channel hard-clipping route is therefore paused; smaller perturbation or out-of-range magnitude cannot be treated as evidence of success.

## ③ Perfect-denoising counterfactual

This is a **post hoc counterfactual analysis**: per-seed clean-A aggregate scores are used as the reference `B*` representing “noisy input fully restored to clean input”; on noisy conditions, B's original acceptance criteria are reapplied relative to noisy A (noisy H6 double-hit gain ≥30, plus protection on both clean and noisy conditions at H1, H4, H6 and H8: pair loss ≤6, per-speed hit loss ≤9, valid-answer loss ≤3). It does not change the original V7.2.0 verdict and is not a theoretical upper bound for all denoising methods.

Independent per-seed recomputation gives **1/5, with only seed 4 passing**. Noisy H6 double-hit gains for the five seeds were 132, 184, 92, 243 and 80, all ≥30; every failure is in a protection check:

| Seed | Failed check | Observed | Threshold formula | Shortfall |
|---:|---|---:|---:|---:|
| 1 | `noisy_6_slow_hits` (noisy H6 slow-ball hits) | 170 | 208 − 9 = 199 | −29 |
| 1 | `noisy_8_slow_coverage` (noisy H8 slow-ball valid answers) | 252 | 300 − 3 = 297 | −45 |
| 1 | `noisy_8_slow_hits` (noisy H8 slow-ball hits) | 36 | 136 − 9 = 127 | −91 |
| 1 | `noisy_8_fast_coverage` (noisy H8 fast-ball valid answers) | 293 | 300 − 3 = 297 | −4 |
| 2 | `noisy_6_slow_hits` (noisy H6 slow-ball hits) | 247 | 268 − 9 = 259 | −12 |
| 3 | `noisy_8_slow_coverage` (noisy H8 slow-ball valid answers) | 149 | 187 − 3 = 184 | −35 |
| 4 | No failure; all checks pass (gain 243 − 0 = 243 ≥ 30) | — | — | — |
| 5 | `noisy_8_slow_coverage` (noisy H8 slow-ball valid answers) | 271 | 293 − 3 = 290 | −19 |
| 5 | `noisy_8_slow_hits` (noisy H8 slow-ball hits) | 111 | 123 − 9 = 114 | −3 |
| 5 | `noisy_8_fast_coverage` (noisy H8 fast-ball valid answers) | 278 | 299 − 3 = 296 | −18 |

All unlisted protection checks passed; clean conditions have zero difference because `B*` equals clean A, and the noisy-condition paired double-hit loss check did not fail. Seed 4 is the only seed passing every protection check and the gain threshold.

## ④ Unverified hypotheses

The following are **unverified hypotheses only**; this findings page does not test them or provide supporting conclusions:

- Out-of-range raw-channel values may carry auxiliary motion information.
- Some noise may accidentally compensate the model's own rollout bias.

## ⑤ Reserved V7.2.1 direction

Reserve **V7.2.1** for latent representation consistency and autonomous rollout drift mechanisms. The concrete experimental protocol is to be designed by Astra later; no protocol, threshold or conclusion is pre-written here.

## Recomputation map

| Number or conclusion in this document | Source file and field path | Formula | Independent recomputation |
|---|---|---|---:|
| Noisy H6 A: 85/1,500, 5.67% | `summary.runs[*].conditions.noisy.scores.A["6"].double` | `[2,12,8,0,63]` sums to 85; 85 ÷ 1,500 × 100 | 85; 5.6667% → 5.67% (match) |
| Noisy H6 B: 602/1,500, 40.13% | `summary.runs[*].conditions.noisy.scores.B["6"].double` | `[89,154,57,164,138]` sums to 602; 602 ÷ 1,500 × 100 | 602; 40.1333% → 40.13% (match) |
| B gained 526, lost 9, net +517 | `summary.runs[*].conditions.noisy.contrasts.input[5].gained/lost` | Sum gains `[88,142,49,164,83]`; sum losses `[1,0,0,0,8]`; 526 − 9 | 526; 9; 517 (match) |
| B full exploratory gate 1/5, not passed | `summary.exploratory_screen.B.seeds/follow_up`; `summary.runs[*].checks.B.support` | Count seeds with `support=true`; `follow_up=false` | 1/5 (seed 4 only, `follow_up=false`, match) |
| Clean H8 A: 336/1,500 (22.4%) | `summary.runs[*].conditions.clean.scores.A["8"].double` | `[8,90,17,165,56]` sums to 336; 336 ÷ 1,500 × 100 | 336; 22.4% (match) |
| Clean H8 C/D: 22/1,500 (1.4667%) | `summary.runs[*].conditions.clean.scores.C["8"].double`, `..D["8"].double` | `[0,10,2,0,10]` each sums to 22; 22 ÷ 1,500 × 100; clean D reuses C | 22; 1.4667% (match) |
| Clean H8 out-of-range means fell | `summary.runs[*].conditions.clean.scores.A/C["8"].raw_outside_fraction`, `raw_excess_rms` | Mean of five-seed field values: A/C 0.552099→0.369327 and 0.004719→0.001951 | Match; double hits nevertheless fell 336/1,500→22/1,500 |
| C/D full gate 0/5 | `summary.exploratory_screen.C.seeds/D.seeds` | Count per-seed `support` | C=0, D=0 (match) |
| Perfect-denoising counterfactual passes only seed 4 (1/5) | `summary.runs[*].conditions.clean.scores.A` as `B*`, compared per seed with `summary.runs[*].conditions.noisy.scores.A` using `protocol.rules` | For each seed check `B*` protection as `observed ≥ A − limit` and noisy H6 gain `≥30`; see table above | 1/5, seed 4 only (match) |
| Exact failure items and shortfalls for seeds 1/2/3/5 | `summary.runs[*].conditions.clean.scores.A.{6,8}.{slow,fast}.{hits,valid}` and `summary.runs[*].conditions.noisy.scores.A.{6,8}.{slow,fast}.{hits,valid}`; limits from `protocol(2).json.rules` | Compute `A − max_speed_loss(9)` or `A − max_valid_loss(3)` and compare with clean-A `B*` value | See table above; all match |
