# Genesis V7.2.2 findings

[Roadmap](genesis-memory-roadmap.en.md) · [V7.2.2 protocol](motion-v7-2-2.en.md) · [V7.2.1 findings](motion-v7-2-1-findings.en.md) · [V7.2.3 protocol](motion-v7-2-3.en.md) · [简体中文](motion-v7-2-2-findings.md)

**Data source: aggregate attachments from PR #53 frozen-diagnostic commit `0eaaba41996dfb8cee36d3084d28fa5ed32af170`.** Primary evidence is `protocol(4).json` (SHA-256 `7b22a411f1cec97f37cdf143bfe8eefa308c0611f6520fcfa19e04a3893b4d01`), `summary(20261220-070313).json` (SHA-256 `2032db62d49cf47a5955c0f00b1fad096b504b15c9bbe2256a8423256dfd81d5`) and `run(1).json` (SHA-256 `f9f451ab01ecc388c9296b794146e568899afae0492799c14a7200653fcac324`). Raw attachments are not committed; this page only recomputes aggregates and did not read private archives, old exams, per-question predictions or weights, nor train, infer, rescore or start a new experiment.

## Execution and preflight checks

- `protocol_pin` in `summary(20261220-070313).json` equals the SHA-256 of `protocol(4).json`; `protocol(4).json` records commit `0eaaba41996dfb8cee36d3084d28fa5ed32af170` and branch `experiment/motion-v7-2-2`; both `protocol_sha256` and `summary_sha256` in `run(1).json` match. The V7.2.1 aggregate SHA-256 is `9a4c8fcdf6a802ea42f19d0bb43cbe0b84997557195f5516a155a5e7d2e3cc40`.
- Environment: RTX 5060 Laptop GPU, deterministic CUDA FP32, TF32/AMP off, six CPU threads, batch size 24, CUDA 13.2, PyTorch 2.15.0+cu132. All 16 protocol `checks` are true (`reference_match`, `h1_match`, `h2_identity`, `fork_prefix`, `zero_perturbation`, `norm_and_invariants`, `random_key_isolation`, `non_mutating`, `brightness_recombination`, `spatial_region_conservation`, `histogram_interaction`, `rejection_and_stride`, `gate_boundaries`, `future_independent`, `tail_batch`, `mismatch_order`), with `archive_reads=0`, `optimizer_updates=0`, `anchors_verified=true` and `clear_pairs_verified=5`. Historical anchors matched: clean H6 A=`134/196/100/243/143`, N=`97/108/51/116/108`, brightness H6 Full=`0/5/6/0/52`, Rand=`2/12/8/0/63`; clean H8 A=`8/90/17/165/56`, N=`0/10/11/0/11`, brightness H8 Full=`0/0/0/0/5`, Rand=`0/0/0/0/6`.
- Compute: 21 paths per seed; five-seed totals `full_paths=40`, `h3_forks=65`, `paths=105`, `trajectories=3000`, `windows=63000`, `future_steps=387000`. Total wall time `stage_wall_s.total_s=15.8408085` s; CUDA peak `allocated=204,135,424` bytes (about 194.68 MiB), `reserved=402,653,184` bytes (384.00 MiB); exit code 0.

## Main experiment: negative-value arrangement forks (S/W/T/X) on one H3

Across five seeds and three permutations, all 36,000 per-sample/channel units had nonempty negative masks, zero zero-dose units, 20,017,044 negative cells and 19,963,793 moved cells (about 99.73% of negative cells moved). Weighted mean `α=0.67478`, maximum `α=0.70665`; maximum norm absolute error about `1.9166e-8` and maximum relative error about `1.1428e-7`; all histogram, energy and invariant checks passed. The three position-key digests match protocol, summary and per-run copies.

Clean H6 double hits (1,500 pairs per cell; A=816):

| Permutation | A | S | W | T | X | A−S raw/conservative | W−S raw/conservative | T−S raw/conservative | A−X raw/conservative |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 72201 | 816 | 771 | 772 | 851 | 733 | 45 / 42 | 1 / −2 | 80 / 77 | 83 / 80 |
| 72202 | 816 | 774 | 774 | 850 | 739 | 42 / 39 | 0 / −3 | 76 / 73 | 77 / 74 |
| 72203 | 816 | 774 | 772 | 849 | 741 | 42 / 39 | −2 / −5 | 75 / 72 | 75 / 72 |

Per-seed H6 double hits (A is identical on each row; each list is `72201 / 72202 / 72203` for S, W, T, X):

| Seed | A | S three permutations | W three permutations | T three permutations | X three permutations |
|---:|---:|---|---|---|---|
| 1 | 134 | 131 / 133 / 137 | 138 / 139 / 137 | 132 / 132 / 132 | 143 / 144 / 143 |
| 2 | 196 | 176 / 175 / 174 | 169 / 169 / 169 | 192 / 192 / 192 | 159 / 157 / 162 |
| 3 | 100 | 104 / 103 / 102 | 108 / 108 / 108 | 109 / 108 / 109 | 100 / 103 / 102 |
| 4 | 243 | 234 / 234 / 232 | 228 / 229 / 229 | 256 / 256 / 256 | 220 / 222 / 222 |
| 5 | 143 | 126 / 129 / 129 | 129 / 129 / 129 | 162 / 162 / 160 | 111 / 113 / 112 |

- The main rule requires all four differences `A−S, W−S, T−S, A−X` to be at least 15 within the same permutation. No seed×permutation passed (0/15), so `raw_votes=0`, `location_votes=0`, `supporting_seeds=[]` and `spatial_follow_up=false`. Counts of individual differences reaching 15 (raw/conservative) are `A−S=4/4`, `W−S=0/0`, `T−S=9/9`, `A−X=9/9`; differences are never combined across permutations.
- Seed 3 had three second-branch rejected pairs in all three permutations (`second_rejected_pairs=3`), so conservative differences subtract three; its coverage-sensitive list is empty because no permutation passed the raw four-way rule anyway. Seeds 1–2 and 4–5 had zero second rejected pairs. H8 is report-only: A=336; three-permutation S=`287/287/292`, W=`263/261/261`, T=`323/322/322`, X=`243/251/250`. Large one-sided W/T differences appear on some seeds/permutations, but they cannot substitute for the joint rule and do not establish arrangement or strength alone as the dominant factor.

## Auxiliary 1: one-shot/continuous negative deletion, interaction histograms and spatial regions

Clean H6/H8 double-hit totals (five-seed sums, 1,500 pairs per cell):

| Step | A | N | N3 | U− | P− | A−N | A−N3 | U−−A | P−−A | Interaction I |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| H6 | 816 | 480 | 741 | 525 | 661 | 336 | 75 | −291 | −155 | 110 |
| H8 | 336 | 32 | 228 | 59 | 198 | 304 | 108 | −277 | −138 | 111 |

- H6 single hits and coverage: A `fast=1178, slow=1076, valid=2997`; N `820/1013/2990`; N3 `1120/1060/2997`; U− `822/1049/2993`; P− `1101/954/2990`. H6 interaction `I=N−(U−)−(P−)+A` is `110/75/86/+4` for double hits, fast hits, slow hits and valid count; H8 is `111/131/−3/+7`. Stepwise double-hit interaction is 85 at H4, 74 at H5, 110 at H6, 88 at H7 and 111 at H8 (see `section3.contrasts`).
- 16-cell histograms (bit weights A=8, U−=4, P−=2, N=1): H6 five-seed counts `[548,0,31,3,35,60,0,7,141,0,226,26,27,28,12,356]`, `both_single_damaged=141`, `joint_recovery=0`; recomputed `I=110`, matching the score interaction. H8 counts `[1120,5,19,0,10,9,0,1,136,0,161,0,17,5,5,12]`, `both_single_damaged=136`, `joint_recovery=0`, recomputed `I=111`. All interaction checks matched.
- Signed interaction RMS (`N−(U−)−(P−)+A` per window, then RMS; five-seed weighted by n): H6 overall R/L/h mean = `0.005865/0.002140/0.003961`, P95 = `0.007563/0.002763/0.005094`; H8 mean = `0.007423/0.003037/0.005143`. These are descriptive only; N and N3 differ in timing and number of interventions, so the interaction is not a pure cumulative-effect estimate.
- Negative regions on clear A (5×5 dilation to 32×32 feature cells; n=3,000): H1 overall energy fractions `current/previous_exclusive/other = 0.6328/0.0338/0.3334`, negative RMS `0.02908/0.02039/0.00214`; H6 `0.4221/0.0554/0.5225`, RMS `0.02980/0.03031/0.00335`; H8 `0.3654/0.0607/0.5739`, RMS `0.02926/0.03358/0.00366`. H6 by speed: slow current/previous/other fractions `0.3738/0.0581/0.5681`, fast `0.4535/0.0553/0.4912`; current negative RMS slow/fast `0.02717/0.03169`, previous-exclusive `0.03427/0.02753`. Area and negative-cell conservation checks passed; regions are post hoc and never select pixels or affect predictions.

## Auxiliary 2: brightness visibility (Full / BG / FG / Rand)

Shared 600-question evaluation-set last-frame pixel statistics (2,457,600 pixels per condition; identical across the five seeds, not a five-seed sum):

| Input | Mask pixels | Changed / image fraction | Image mean / RMS diff | Mask mean / RMS diff | Changed mean / RMS diff | Quantized gray steps |
|---|---:|---:|---:|---:|---:|---|
| Full | 2,457,600 | 2,456,928 / 99.97% | 0.031364 / 0.031368 | same as image | 0.031373 / 0.031373 | one level, 8 steps |
| BG | 2,454,144 | 2,454,144 / 99.86% | 0.031328 / 0.031350 | 0.031373 / 0.031373 | same as mask | one level, 8 steps |
| FG | 3,456 | 2,784 / 0.11% | 0.0000355 / 0.001056 | 0.025272 / 0.028158 | 0.031373 / 0.031373 | one level, 8 steps |
| Rand | 2,457,600 | 2,376,240 / 96.69% | 0.029965 / 0.034645 | same as image | 0.030991 / 0.035233 | 15 levels, 1–15/255 |

- Recombining BG and FG reproduced Full pixel-by-pixel. Both Full and BG cover about 99.9% of the image, while FG covers 0.11%; their actual changed-pixel increment is 8/255 in all three, but mask area and energy differ greatly. This localizes the fixed brightness effect; it does not assign independent importance to individual pixels from area or loss magnitude.
- H6/H8 double-hit totals (1,500 pairs per cell): H6 A=816, Full=63, BG=102, FG=771, Rand=85; H8 A=336, Full=5, BG=4, FG=285, Rand=6. H6 contrasts relative to A (same-question counts): Full double `−753`, single hits `−1204` (slow `−196`, fast `−1008`), valid `−4`; BG `−714 / −1136 (slow −173, fast −963) / −13`; FG `−45 / −63 (slow +42, fast −105) / +3`; Rand `−731 / −1123 (slow −162, fast −961) / −3`. H6 `Full−BG−FG+A` interaction: double `+6`, hits `−5`, slow `−65`, fast `+60`, valid `+6`. H8 Full/BG/Rand have only 5/4/6 double hits while FG still has 285; H8 interaction is double `+52`, hits `+38`, valid `−59`.
- H6 fast single-hit counts by seed: A=`228/245/245/254/206`, Full=`0/5/78/0/87`, BG=`0/24/78/0/113`, FG=`199/204/258/208/204`, Rand=`2/13/95/0/107`; H6 slow A=`170/247/149/289/221`, Full=`209/260/59/171/181`. Full and BG fall below A on fast-ball H6 in all five seeds; slow-ball changes are mixed in direction. FG's aggregate double-hit loss (−45) is mainly fast-hit loss, while slow hits rise by +42.
- Paired valid-endpoint forward displacement differences (prediction minus A in metres; H6 slow/fast, n common valid endpoints): Full `−0.1035 / −0.1590` (n=`1493/1500`); BG `−0.0928 / −0.1617` (`1487/1497`); FG `−0.0087 / −0.0293` (`1497/1500`); Rand `−0.0906 / −0.1658` (`1495/1499`). H8 Full `−0.1109 / −0.2676` (`1258/1433`), BG `−0.1113 / −0.2593` (`1240/1431`), FG `−0.0043 / −0.0101` (`1272/1442`), Rand `−0.1031 / −0.2488` (`1256/1433`). Full/BG/Rand negative displacement differences align with the fast-hit collapse, suggesting shortened/undershooting rollouts; FG changes displacement little and keeps H8 close to A, so this brightness operation acts mainly through the much larger background region rather than small foreground changes.

## Conclusion boundaries and next steps

- The main decision is `spatial_follow_up=false` (0/5 seeds, 0 of 15 seed×permutation cells passing the four-way rule); S/W/T/X differences appear only in isolated seeds/permutations, and W−S reaches 15 pairs in none of 15 cells. This does not establish negative-value spatial arrangement at H3 as the dominant failure cause, nor justify selecting a branch from one-sided differences.
- Auxiliary 1 gives positive H6/H8 interactions (110/111) among continuous deletion N, one-shot deletion N3, update-input-only U− and residual-base-only P−, with zero joint recovery after both single paths damage the pair; timing and number of interventions differ, so this is only a joint-mechanism clue. Auxiliary 2 shows background/full brightening nearly destroys prediction while small foreground brightening matters much less, with strong H6 fast-ball undershoot; this remains localization for a fixed brightness operation, not a causal per-pixel weight.
- The next step is V7.2.3 noisy-observation and clean-teacher visual representation alignment: compare A/B/C/D clean and noisy H4/H6 double hits, coverage, slow/fast hits and H0–H8 representations, pending Astra review and one Dot run on the RTX 5060. This round only records findings and the roadmap; it does not train, merge or alter old thresholds or records.

## Recomputation and evidence map

| Conclusion or number | Source field | Formula | Verified |
|---|---|---|---:|
| Main S/W/T/X H6 three-permutation totals 771/772/851/733 etc. | `summary.runs[*].scores.clear.{S,W,T,X}_7220*["6"].double` | five-seed sum | yes |
| Main decision 0 votes, `spatial_follow_up=false` | `summary.main_screen`, `runs[*].main` | per-permutation four differences and 4/5 gate | yes |
| 36,000 units, 0 zero dose, 19,963,793 moved cells, α and norm errors | `summary.runs[*].fork_stats` | five seeds × three permutations sum/max | yes |
| Auxiliary 1 H6/H8 contrasts 336/75/−291/−155, interaction 110; H8 304/108/−277/−138, interaction 111 | `summary.runs[*].section3.contrasts` | five-seed sum; I=N−U−P+A | yes |
| H6/H8 16-cell histograms, both_single_damaged 141/136, joint_recovery 0/0 | `summary.runs[*].section3.histograms` | five-seed cell sums and independent I | yes |
| Negative-region energy fractions and RMS | `summary.runs[*].section3.negative_regions` | n-weighted five-seed aggregation | yes |
| Brightness pixel stats and H6/H8 double hits 816/63/102/771/85, 336/5/4/285/6 | `summary.runs[*].brightness.pixel_stats`, `scores.brightness` | five-seed sum | yes |
| Full/BG/FG/Rand contrasts and displacement differences | `summary.runs[*].brightness.contrasts`, `motion_forward_diff` | five-seed sum; paired valid endpoints weighted by n | yes |
| Historical anchors, 16 checks, 0 archive reads / 0 optimizer updates | `protocol(4).json.checks`, `summary.anchors_verified` | checked against protocol records | yes |
| Private archives, per-question predictions, out-of-distribution generalization | no private material supplied; aggregates only | — | **not verified** |
