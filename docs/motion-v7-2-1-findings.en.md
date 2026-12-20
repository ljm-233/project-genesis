# Genesis V7.2.1 findings

[Roadmap](genesis-memory-roadmap.en.md) · [V7.2.1 protocol](motion-v7-2-1.en.md) · [V7.2.0 findings](motion-v7-2-findings.en.md) · [简体中文](motion-v7-2-1-findings.md)

**Data source: aggregate attachments from PR #52 frozen-diagnostic commit `62d847e5e9bc310fdef8f7617f21c755535686f0`.** Primary evidence is `protocol(3).json` (SHA-256 `9b6f865e03cccbd4a23c765175c69718db28e0f9534760a4a108ebfc5d41a601`) and `summary(20261220-054930).json` (SHA-256 `9a4c8fcdf6a802ea42f19d0bb43cbe0b84997557195f5516a155a5e7d2e3cc40`), with `run.json` (SHA-256 `ccc680d09a1d46d3c27328a1a8261ad34f394e31317713aa6817430ba7197f0d`) used to check the initial digests. Raw attachments are not committed; this page only recomputes aggregates and did not read private archives, old exams, per-question predictions or weights, nor train, infer, rescore or start a new experiment.

## Execution and preflight checks

- `protocol_pin` in `summary(20261220-054930).json` equals the SHA-256 of `protocol(3).json`; `commit` in `protocol(3).json` is `62d847e5e9bc310fdef8f7617f21c755535686f0`; both digests in `run.json` match the files above, and `summary.sha256` matches the actual digest.
- Environment: RTX 5060 Laptop GPU, deterministic CUDA FP32, TF32/AMP off, six CPU threads, batch size 24, CUDA 13.2, PyTorch 2.15.0+cu132. Protocol `checks` are true for `reference_match`, `h1_match`, `h2_identity`, `p_first_h3`, `fork_prefix`, `non_mutating`, `future_independent`, `sign_separation`, `interaction_and_thresholds` and `mismatch_tail_rejections`; `archive_reads=0`, `optimizer_updates=0`, `clear_pairs_verified=5`.
- All five seeds match the protocol's main-group historical anchors: clean H6 A=`[134,196,100,243,143]`, C=`[97,104,44,116,108]`; clean H8 A=`[8,90,17,165,56]`, C=`[0,10,2,0,10]`; noisy H6 A=`[2,12,8,0,63]`, C=`[0,8,2,0,50]`.
- Total time `stage_wall_s.total_s=13.8075` s; CUDA peak `allocated=181,984,256` bytes (about 173.55 MiB), `reserved=276,824,064` bytes (264.00 MiB). Fixed budget: 18 paths/seed, at most 54,000 eight-step-window equivalents across five seeds.
- Public-fixture geometry confirms 15 fast trajectories reach the exact boundary at H8 (`targets[7]` coordinate equal to 1 or 63); H8 scores endpoint position only and does not infer post-impact motion. The H6 main decision does not involve that wall-contact endpoint.

## Main experiment: separating update input and residual base

Per-seed clean H6 double hits (`A/U/P/C`: native, update-input clipping only, residual-base clipping only, both; `U=((a−u)+(p−c))/2`, `P=((a−p)+(u−c))/2`, interaction `I=c−u−p+a`):

| Seed | A | U | P | C | a−u | p−c | a−p | u−c | U | P | I | Decision | Strong interaction |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|---|
| 1 | 134 | 104 | 109 | 97 | 30 | 12 | 25 | 7 | 21 | 16 | 18 | unresolved | yes |
| 2 | 196 | 95 | 191 | 104 | 101 | 87 | 5 | −9 | 94 | −2 | 14 | update | no |
| 3 | 100 | 82 | 42 | 44 | 18 | −2 | 58 | 38 | 8 | 48 | 20 | base | yes |
| 4 | 243 | 121 | 222 | 116 | 122 | 106 | 21 | 5 | 114 | 13 | 16 | update | yes |
| 5 | 143 | 120 | 104 | 108 | 23 | −4 | 39 | 12 | 9.5 | 25.5 | 27 | base | yes |

- Five-seed totals: A=816, U=522, P=668, C=469; aggregate simple differences are `a−u=294`, `p−c=199`, `a−p=148`, `u−c=53`, aggregate mean damages `U=246.5` and `P=100.5`, satisfying `U+P=a−c=347`; aggregate interaction `I=95`. Simple subtraction predicts `816−294−148=374` pairs for C, versus 469 observed, a +95 difference; C is still 347 pairs below A.
- At seed level, **2 seeds point to recurrent update (2, 4), 2 to residual base (3, 5), and 1 is unresolved (1)**; neither single path reaches the 4/5 follow-up threshold, so the main decision is `unresolved`. **Four seeds (1, 3, 4, 5) meet the strong-interaction threshold**, with `joint_follow_up=true`; seed 2 has `I=14`, below 15. Seed 2 has opposite signs in the residual-base simple differences, and seeds 3 and 5 have opposite signs in the recurrent-update simple differences, all marked as depending on the other switch. This does not justify claiming one path alone explains the phenomenon; joint study is the next step.
- In the loss breakdown for the four path comparisons, every lost double hit is a valid-answer miss, with zero rejection losses: `A−U` 401 pairs, `P−C` 292, `A−P` 189, `U−C` 78; no comparison is marked coverage-sensitive. The same single-hit interaction is positive for all five seeds, with aggregate overall +158, slow +89 and fast +69; it is explanatory only and does not vote.
- Other steps do not vote, but the same run records clean H4 A/U/P/C double hits 1292/1220/1229/1242 and H8 336/59/191/22; noisy H4 987/927/982/923, H6 85/58/94/60, H8 6/1/11/1. Clean H8 C has only 22 pairs and a floor effect.

## Sign localization N/G (clean only)

N removes negative values only; G removes only excess above 1; both act on update input and residual base. Clean H6 double hits by seed:

| Seed | A | N | G | C | A−N | A−G | C−N−G+A |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | 134 | 97 | 120 | 97 | 37 | 14 | 14 |
| 2 | 196 | 108 | 189 | 104 | 88 | 7 | 3 |
| 3 | 100 | 51 | 96 | 44 | 49 | 4 | −3 |
| 4 | 243 | 116 | 239 | 116 | 127 | 4 | 4 |
| 5 | 143 | 108 | 143 | 108 | 35 | 0 | 0 |

- Five-seed totals: A=816, N=480, G=787, C=469; `A−N=336`, `A−G=29`, interaction `C−N−G+A=18`. Clean H8 totals are A=336, N=32, G=323, C=22, with `A−N=304`, `A−G=13`, interaction 3.
- Negative-value removal causes much larger double-hit loss than removing upper excess, but the covered ranges differ enormously: native A in H1–H5 averages about 54.54% raw-channel elements below 0 and about 0.00142% above 1; at H6 the negative fraction is about 0.5570 and upper fraction about `7e−7`, while N/C trajectories have negative fraction about 0.3848 and G trajectories have negative fraction near A. Neither the fraction nor the loss magnitude reveals how much motion information an individual value carries; N/G localization does not vote in the main decision.

## Auxiliary probes: encoding consistency residual and true-future deviations

During observation the model satisfies `φ(R)=SiLU(learned_image(R))`; define residual `e=L−φ(R)`. At H0 (sixth-frame encoding), RMS is 0 for all five seeds and all A/U/P/C arms, and the encoding identity passes; the magnitude of e has no inherent good/bad meaning.

Five-seed average of per-question RMS means (full speed breakdown and P95 are in `summary.runs[*].aux`):

| Step | Clean A | Clean U | Clean P | Clean C | Noisy A | Noisy U | Noisy P | Noisy C |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| H0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| H1 | 0.002479 | 0.002479 | 0.002479 | 0.002479 | 0.004698 | 0.004698 | 0.004698 | 0.004698 |
| H4 | 0.004895 | 0.004933 | 0.005679 | 0.005503 | 0.011186 | 0.011221 | 0.011185 | 0.011185 |
| H6 | 0.005813 | 0.005999 | 0.006701 | 0.006616 | 0.015270 | 0.015395 | 0.015308 | 0.015362 |
| H8 | 0.006731 | 0.007148 | 0.007794 | 0.007851 | 0.019589 | 0.019888 | 0.019678 | 0.019876 |

- A's per-question RMS P95 at clean H1/H4/H6/H8 is 0.003172/0.005717/0.006883/0.008244, and noisy 0.005135/0.011676/0.015950/0.020795. e increases with autonomous rollout steps and is higher under noise; at clean H6/H8 P/C are slightly above A, while the four noisy arms are close to each other.
- RMS of predicted R and L relative to the true future encoding at the same time (five-seed means) for A at clean/noisy H1/H4/H6/H8: R `0.006900/0.010013/0.011946/0.014310` vs `0.034133/0.029739/0.029048/0.032868`; L `0.002952/0.005785/0.007336/0.009301` vs `0.025762/0.023491/0.024561/0.029036`. At clean H6/H8, U/P/C have higher R and L deviations than A (for example clean H8 R: A 0.014310, U 0.017188, P 0.015496, C 0.016252).
- Current-hit next-step groups at H6 (five-seed weighted sample size and current e mean); empty groups are null in the summary:

| Condition/arm | Continue hit n / e | Valid miss n / e | Rejection n / e |
|---|---|---|---|
| Clean A | 1573 / 0.005855 | 655 / 0.005659 | 26 / 0.005592 |
| Clean U | 1142 / 0.006270 | 693 / 0.005899 | 28 / 0.004997 |
| Clean P | 1333 / 0.006859 | 679 / 0.006588 | 41 / 0.005751 |
| Clean C | 1116 / 0.006973 | 682 / 0.006463 | 22 / 0.005134 |
| Noisy A | 665 / 0.015524 | 449 / 0.015460 | 17 / 0.012467 |
| Noisy U | 543 / 0.015832 | 518 / 0.015536 | 12 / 0.012355 |
| Noisy P | 609 / 0.015675 | 463 / 0.015463 | 23 / 0.012462 |
| Noisy C | 498 / 0.015844 | 521 / 0.015446 | 19 / 0.012429 |

The current-e means differ little across the three groups, and rejection groups have very small samples; these are descriptive only and e magnitude cannot be used to predict or control next-step outcomes.

## One-time H3 forks Q/J

Q replaces the H3→H4 update input L with `L−0.5e`, J with `L+0.5e`; from H4 onward rollout is completely native. Five-seed aggregate double hits (1,500 pairs per cell):

| Condition | Step | A | Q | J | Q−A | J−A | Q−J |
|---|---:|---:|---:|---:|---:|---:|---:|
| Clean | H4 | 1292 | 1272 | 1294 | −20 | +2 | −22 |
| Clean | H6 | 816 | 821 | 803 | +5 | −13 | +18 |
| Clean | H8 | 336 | 330 | 341 | −6 | +5 | −11 |
| Noisy | H4 | 987 | 984 | 988 | −3 | +1 | −4 |
| Noisy | H6 | 85 | 95 | 88 | +10 | +3 | +7 |
| Noisy | H8 | 6 | 5 | 7 | −1 | +1 | −2 |

- Per-seed clean H6 Q/A/J double hits: seed 1 `125/134/139` (Q−A=−9, J−A=+5), seed 2 `198/196/187` (+2, −9), seed 3 `100/100/100` (0, 0), seed 4 `245/243/239` (+2, −4), seed 5 `153/143/138` (+10, −5).
- Both forward and reverse pre-registered consistency gates are **0/5**: no seed has Q at least 15 pairs above A and J at least 15 below A, nor the reverse. Aggregate H6 Q−A is only +5 and J−A −13; H4/H6 slow/fast coverage differences are all 0, and H8 has only small coverage differences (five-seed sums: clean H8 Q−A slow −15, fast −5; J−A slow +1, fast +10; noisy H8 Q−A slow −2, fast −2; J−A slow +5, fast +1). This does not suggest starting a consistency-constraint round; Q changes only one state update and cannot rule out all consistency training.

## Small noise replication (native A)

Actual post-clipping/quantization last-frame difference mean/RMS: original 715 `0.029965/0.034645`; new seeds 72101/72102/72103 `0.029985/0.034660`, `0.029975/0.034646`, `0.029982/0.034648`; constant +0.03 control `0.031364/0.031368`; all conditions have 2,457,600 pixels. The constant control and random noise do not have equal RMS.

Five-seed aggregate H6/H8 same-question hit changes (G=gained, L=lost, N=net, V=valid change; relative to clean A):

| Condition | H6 overall G/L/N/V | H6 slow net | H6 fast net | H8 overall G/L/N/V | H8 slow net | H8 fast net |
|---|---:|---:|---:|---:|---:|---:|
| 72101 | 121/1259/−1138/−4 | −176 | −962 | 278/1034/−756/+131 | −130 | −626 |
| 72102 | 118/1248/−1130/−6 | −168 | −962 | 274/1020/−746/+127 | −123 | −623 |
| 72103 | 131/1249/−1118/−3 | −161 | −957 | 273/1023/−750/+129 | −134 | −616 |
| Constant +0.03 | 111/1315/−1204/−4 | −196 | −1008 | 293/1033/−740/+129 | −111 | −629 |
| Original 715 (historical reference) | 115/1238/−1123/−3 | −162 | −961 | 262/1025/−763/+129 | −136 | −627 |

- Per seed, summed net change over the three new noises (H6 slow/fast, H8 slow/fast): seed 1 `+123/−679/+323/−222`, seed 2 `+38/−684/−9/−432`, seed 3 `−245/−465/−36/−331`, seed 4 `−326/−762/−707/−525`, seed 5 `−95/−291/+42/−355`. Slow H6 is positive for seeds 1 and 2 and negative for the others; slow H8 is positive for seeds 1 and 5 and negative for seeds 2–4; fast H6/H8 are negative for every seed. Direction does not repeat across seeds, so a local positive single-noise effect cannot be interpreted as general noise enhancement.
- Hit-count histogram over the three new perturbations (five seeds, 3,000 trajectories; stratified by clean-A status; counts of trajectories with 0/1/2/3 hits): H6 clean hit `1099/162/135/858` (total 2,254), clean valid miss `579/46/30/88` (743), clean rejection `3/0/0/0` (3); H8 clean hit `969/63/44/186` (1,262), clean valid miss `1142/57/72/183` (1,454), clean rejection `246/11/17/10` (284). Noise breaks some clean hits and creates 3/3 hits on a few clean misses, but the overall net is still negative; per-speed histograms are in `summary.runs[*].noise_recheck.histograms`.

## Conclusion boundaries and next steps

- This is a mechanism screen on the public constant-velocity fixture; the five seeds reuse the same 300 pairs, so aggregate counts contain repeated scenes and are not independent samples. They do not generalize to new backgrounds, textured scenes, other models or post-training generalization.
- No single path reaches 4/5 in the main decision; 4/5 strong interaction requires joint study of the U/P paths, not a claim that one path explains clean H6 damage. N/G shows negative-value removal hurts much more than upper clipping, but their covered ranges differ enormously, so no per-value motion-information meaning can be assigned. The one-time H3 Q/J intervention does not recommend a consistency-training round and does not rule out all consistency forms. e and hit transitions are descriptive, not causal mechanisms. H8 scores endpoint only; the 15 fast wall-contact trajectories do not justify claims about post-impact dynamics.
- Next step: Astra should design a joint study/replication based on the 4/5 strong interaction; the V7.2.0 hypotheses that raw out-of-range values carry auxiliary motion information and that some noise compensates rollout bias remain unverified. This round only organizes findings and the roadmap; it does not start a new experiment, train or merge.

## Recomputation and evidence map

| Conclusion or number | Source field | Formula | Verified |
|---|---|---|---:|
| Main A/U/P/C H6 totals 816/522/668/469 | `summary.runs[*].scores.clean.{A,U,P,C}["6"].double` | Sum over five seeds | Yes |
| Simple differences 294/199/148/53, interaction total 95 | `summary.runs[*].main.simple/interaction` | Five-seed sums; C−U−P+A | Yes |
| Main decision 2/2/1, strong interaction 4/5, direction unresolved | `summary.main_screen`, `runs[*].main.strong_interaction/direction` | Count per-seed directions; count `|I|≥15` | Yes |
| All losses are valid misses, zero rejection losses | `summary.runs[*].main.loss_breakdown` | Sum four comparisons over seeds | Yes |
| Clean H6 N/G A/N/G/C=816/480/787/469; A−N=336, A−G=29, interaction 18 | `summary.runs[*].scores.clean.{N,G,C}...`, `sign.contrasts["6"]` | Five-seed sums; C−N−G+A | Yes |
| H1–H5 raw channels about 54.54% negative, 0.00142% above 1 | `summary.runs[*].sign.raw.A["1".."5"].overall.{lower_fraction,upper_fraction}` | Mean over five seeds and five steps | Yes |
| H0 encoding residual is zero | `summary.runs[*].aux.clean/noisy.{A,U,P,C}.e["0"]` | Five-seed mean and P95 both 0 | Yes |
| H6 e RMS and hit-transition means | `summary.runs[*].aux.*.e["6"]`, `hit_transitions["6"]` | Weighted by n / five-seed means | Yes |
| Q/J forward and reverse gates both 0/5 | `summary.qj_screen`, `runs[*].qj.forward/reverse` | Count per-seed gate booleans | Yes |
| Q/J H4/H6/H8 differences and coverage | `summary.runs[*].probes`, `scores.*.{Q,J,A}` | Five-seed sums/differences | Yes |
| Three new noises and constant all net negative; direction does not repeat | `summary.runs[*].noise_recheck.per_condition`, `historical_715_reference` | Five-seed sums; per-seed/speed comparison | Yes |
| New-noise 0/1/2/3 hit histogram | `summary.runs[*].noise_recheck.histograms` | Sum five seeds stratified by clean status | Yes |
| 15 fast H8 wall contacts | Public fixture `motion_v714.base()` H8 targets and speed groups | Count `(~slow)&((target==1)\|(target==63)).any(1)` | Yes (geometry check) |
| Per-question predictions, private archives, unpublished seeds and out-of-training generalization | No per-question or private data provided; only aggregate attachments read | — | **Not verified** (no raw data and no rerun) |
