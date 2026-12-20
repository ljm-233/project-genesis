# Genesis V7.3.0 · Error propagation in long rollouts: R/U/M forks and H8 persistence

[Roadmap](genesis-memory-roadmap.en.md) · [V7.2.4 protocol](motion-v7-2-4.en.md) · [V7.2.4 findings](motion-v7-2-4-findings.en.md) · [V7.2.3 findings](motion-v7-2-3-findings.en.md) · [简体中文](motion-v7-3-0.md)

**Status: implementation, public regression and bilingual documentation complete; pending Astra review; no private archive read, no formal diagnostic and no merge started.** The single main question: on A, which single H5→H6 replacement recovers localisation, and does recovery persist to H8? B is the plain noisy-training control and C/D serve as mechanism cross-checks; the four arms must not be counted as 20 independent seeds, and another arm must not make up for a missed A gate.

## 1　Baseline, old-archive constraints and boundaries

- Independent branch `experiment/motion-v7-3-0`, baseline PR #59 commit `498c0924b55624add216f4f5ed36e36956b92f7f`, PR target `experiment/motion-v7-2-4`. Old experiment code, scorer, locks, weights and records stay untouched.
- Keep A; freeze all 20 V7.2.3 model/probe pairs and the original readout with zero optimizer updates and zero recalibration. Public V7.2.4 diagnostic aggregate and locks may be read: `summary.json` SHA-256 `5629794291770ff36f3ff9089aec95e90e347608ba784bae4bf07a5ab90770c5`, `manifest.json` SHA-256 `311cc718fc8c80913a710d18686947a445f94d36d2179508021c9b414f5c4c0b`, `verification.json` SHA-256 `0805b5f19e67500d3724e21a4e95e950e4bc3d693f286a081fc10fc9cd837ac6`. Verify the protocol pin chain, old commit `498c092...`, old base `7a98d99...` and old decision `unresolved`.
- Obtain V7.2.3 weight/probe digest maps from V7.2.4 `old_archive`; V7.2.3 allows only the old aggregate, binding/frozen/calibration metadata and 20 weights plus 20 probes. Verify every digest before loading with `weights_only=True`; never access old `plan.json`, sealed exam or per-question predictions, and never redo prepare/bind, calibration or old evaluation. `lock` reads only old summaries and lock metadata; `diagnose` merges the one-time old-domain anchor check, run once. Old 95/100 common-answer thresholds belong only to V7.2.4 and are not recomputed here.
- The V7.2.4 frozen aggregate records clear H6 A PP/TP/PT/TT=`304/419/253/487` pairs and B=`101/346/133/421` pairs (500 pairs each), verdict `unresolved`. V7.2.4's TP changed both prediction base and update-state input; this round separates them and additionally controls prior hidden state. The old domain validates implementation only and does not vote; the new clear A domain votes alone.

## 2　R/U/M forks within one model

Let `y_t` be true encoding, `z_t` free prediction and `m_t` memory after consuming frame `t`; both `y` and `z` contain 4 raw channels and 12 learned channels. Every arm first runs unmodified `motion_v721.rollout(model,x,"A")` for H1–H8; set `z[:,4]=z5`, `h[:,4]=m4`, `h[:,0]=m0`. Feed true `y1…y4` starting from `m0` to get `mt4`, preserving the original H0 observation (including pressure noise), never resetting memory.

Fixed bit order is R, U, M; 0 is the free version, 1 the model's true reference at the same time/rollout:

| Bit | Changes only | 0 | 1 |
|---|---|---|---|
| R | Feature the predicted increment is added to | z5 | y5 |
| U | Feature fed into the memory update | z5 | y5 |
| M | Memory before update | m4 | mt4 |

Compute `h5 = _update(U, M, None)` and `z6 = R + predict_delta(h5)`; later steps feed back only that branch's own outputs, never true H6/H7. All branches keep native H1–H5 scores; only 000 is autonomous. Mixed inputs such as 010 and 100 are deliberate counterfactuals possibly off the training distribution; recovery is not the internal fault share.

| RUM | Meaning | Old endpoint |
|---|---|---|
| 000 | Native autonomous | PP |
| 100 | Prediction base only | new |
| 010 | Update input only | new |
| 001 | Prior memory only | PT |
| 110 | Prediction base + update input | TP |
| 101 | Prediction base + prior memory | new |
| 011 | Update input + prior memory | new |
| 111 | All three | TT |

Reference kernel `fork5` enumerates the eight branches by R/U/M and returns `(h5, delta, z6..z8)`; `000` must equal native H6–H8 exactly, and `111` is separately checked by an independent chronological −5…+5 loop. With U/M fixed, changing R must leave `m5` and `delta` identical and the H6 difference must equal `y5−z5` (FP32 addition rounding allowed); a raw-4-only R negative control must leave H6 learned channels and readout exactly unchanged (H7 onward may differ). Compute truth errors only after branch predictions; compare features only within a model.

## 3　New public fixture and old-domain anchor

**Old-domain reproduction**: reuse exactly the V7.2.4 original-order 200 windows, clear condition, 20 models; only the four old H6 endpoints PP/TP/PT/TT. The code recomputes every old summary block and intervention-mask category; the formal check confirms exact single/double-answer counts, S/O double hits, separation correctness, valid/hit counts, slow/fast hits and rejection categories, and every old mask category pair-by-pair. All 80 endpoint blocks must match; equal totals with swapped questions must stop. Reuse batch 24 (tail 8) and the exact `v724.encode_true_frames` flatten order; do not rerun the old scorer.

**New-domain main fixture**: 32 integer half-metre grid positions (8 per quadrant; each of the 16 `(x mod 4,y mod 4)` phases occurs twice), used directly with no factor of 2; eight velocity directions `(2,0),(-1,0),(-2,0),(1,0),(0,2),(0,-1),(0,-2),(0,1)`; 256 fourteen-frame mother trajectories. `p[4]` is the last visible position; consume −5…0, assess H1–H8; `p[13]` is a format placeholder only, never input or included in fixture digests. Use `motion_v723_score.make_base(paths)`; pass explicit paths to V7.2.4 `pairings`; pairing S is same-direction slow/fast and O is original-order opposite, 128 pairs each, sharing the same 256 trajectories and never added together; both aggregate by explicit pair indices without assuming adjacency.

- 256 unique six-frame inputs SHA-256 `f723fc833f77dba9b2f7659141ffe9f250f89be059a084e8028f8521bdc8c576`.
- 256 fourteen-frame sequences SHA-256 `7f1f521991e9d38c7c2d250c9971b9c34fab2b76522e8a4e260e22c0f041f2a1`.
- 1,084 unique clean images; zero overlap with V7.2.3's 3,080 images across eight families and with V7.2.4's 345 centre-fixture images. Reuse within the new domain is allowed; these remain one constant-velocity motion family and do not establish cross-physics generalisation.
- Main condition `clear`; pressure only `noise_73001`: reuse V7.2.4's actual camera function, CPU FP32 `[32,1,64,64]` uniform noise with separate seed 73001, repeated 8 times per position, scale 0.06, added only to H0; record observed mean/RMS and ordered digest. Clear/noisy history continuous-FP32 digests are `a7a0810105a795c1edb51cf1ce1a045b94e06783a671beeb92a7f1699b187511` and `0dcdf9398d81eb033989c11d7714abf7a63d71acd0f2318226682ee2f4717b26`; if PyTorch versions differ, disclose and review during public preflight, never overwrite the old references.
- Assert each group of eight H0 frames is pixel-identical and the first five frames unchanged; never feed true velocity, true position, noise labels or position IDs to the model. Analytic, thresholded pixel constant-velocity, static and original-probe true-frame readouts are retained; the first two must be fully correct and static double hits must be zero.

## 4　Measurements and two explanatory angles

Per seed, arm, condition and branch report H6–H8; 000 also reports H1–H5. Reuse frozen template and 0.25 m radius; S/O double hits, double answers and separation correctness use 128 pairs as denominator; single-question hits/coverage use 128 slow and 128 fast paths; rejection reasons, re-answer/new rejection and hit gains/losses are counted separately. Relative displacement error follows V7.2.4, with H6 using the true 3 m fast/slow spacing accumulated from H0; MAE/P95 only for complete coverage; never mix true-H5 and free-H5 starting points for stride, and H1–H5 keep the autonomous start. Report triple-consecutive double hits over H6–H8, H6 gains that persist to H8 (single and S/O pairs), H6 gains lost by H8, and H8 gains/losses versus 000; keep slow/fast groups and quadrants.

### 4.1 Behavioural angle

Let Y be the S double-hit boolean, retaining all eight branch booleans per example for pairing. Report net gains of the three single swaps versus 000; each bit's simple difference in the four backgrounds of the other two bits and its mean; three second-order interactions (e.g. `I_RU(M=0)=Y110−Y100−Y010+Y000`) and the third-order interaction (`M=1` minus `M=0` for that difference). Report O double hits, S/O separation correctness, S/O double-answer coverage and single-question hit/coverage for the same effects; positive interactions may be limited by floor/ceiling.

### 4.2 Continuous-feature angle

For autonomous H1–H8 record `e_t=z_t−y_t`, `q_t=delta_t−(y_t−y_{t−1})`; `z0` is the actual input encoding (noisy H0 under noise) and `y0` the clear H0 encoding. For 4 raw and 12 learned channels compute per-element MSE, cross term and cosine (per sample then aggregate; zero-norm cosine is null; positive cross term means same-direction accumulation, negative may be compensation), and verify `MSE(e_t)=MSE(e_{t−1})+MSE(q_t)+2 mean(e_{t−1}q_t)` in FP64 with fixed `atol=1e-6, rtol=1e-6`. Use the model's actual `predict_delta` output, never derive increments from errors. At H6 also report each UM's delta error (`delta−(y6−y5)`) and eight-branch output error (`z6−y6`), split into raw/learned channels.

## 5　Pre-registered decision

All voting uses only new-domain A, clear, S, H6 with fixed denominator 128 pairs; the old 95/100 line belongs only to V7.2.4 and is not recomputed.

- For any two branches X, Y report `d=Y_X−Y_Y`, common-double-answered hit difference `common_d`, `m_X=128−double_answered_X`, `m_Y=128−double_answered_Y`, and conservative range `[d−m_Y, d+m_X]`; bounds only isolate missing answers, are not confidence intervals and never impute official scores. Any “at least k more pairs” requires raw difference, common-difference and lower bound all ≥k; raw passing but conservative failing is flagged `coverage_sensitive`; thresholds are never relaxed.
- Evaluate each seed separately. Eligibility requires the true clear H5 and H6 encodings to be fully valid and hit under the original probe on the new domain; ineligible seeds stay in the five-seed denominator. An eligible single swap 100/010/001 must gain ≥13 pairs over 000 and ≥7 over each of the other two single swaps to record an R/U/M lead. Joint gain: 110 ≥13 over 000 and ≥7 over each of 100/010 records `RU_extra`; 111 ≥13 over 000 and ≥7 over each of 110/101/011 records `RUM_extra`. A weak single swap never votes from post-hoc best. If R leads, study residual-base correction without true frames; if U leads, study the distribution gap between fed-back input and true encoding; if M leads, study repairing recurrent state from autonomous history; if joint-only, study two-path consistency; if unresolved, inspect separation, abstention and error cross terms first.
- Every label needs support in at least 4/5 seeds. A supported single lead routes to that path; only joint benefit → `joint_only`; otherwise `unresolved`; several single leads output `multiple_single` and retain every label. B/C/D and noise are computed independently with the same rule and never merged. TP beating PT alone does not imply R>U.
- For each supported label, compare its branch with 000: in the same supporting seeds, at least 4 seeds must show H8 ≥+7 pairs over 000 (raw/common/lower) and fully correct H8 true-frame readout to claim “sustained to H8”; otherwise `not_confirmed`, separating coverage sensitivity, smaller net gain (H8 raw difference below H6) and sample swaps (both gains and losses at H8), with H6/H8 headroom. No automatic training permission; V7.3.1 is designed separately, and no truth intervention enters deployment scores.

## 6　Runner, environment and one-shot handoff

Add `experiments/motion_v730.py`, `experiments/motion_v730_run.py`, `tests/test_shared_visual_v730.py`, bilingual protocol and V7.2.4 findings, and update the roadmap. Old-version files, scorer and locks stay unchanged.

- Stages `self-test → preflight → lock → diagnose → verify`; the first two never read old archives. `lock` checks V7.2.4 aggregate/manifest/verification SHAs and protocol pin chain, old commit/decision, V7.2.3 metadata and 20+20 file digests, environment, source closure, public inputs and directories; output must be fresh, outside repo and outside both old archives. `diagnose` re-verifies every digest before reading models and loads with `weights_only=True`; old-domain 4,000-sequence reproduction runs once and stops on any of the 80 endpoint blocks mismatching.
- Deterministic CUDA FP32, TF32/AMP off, CPU 6 threads for assistance, batch 24, new tail 16; 20×256×2=10,240 native sequences and eight branches × H6–H8 per sequence = 81,920 three-step branches (including 000); record negative controls and old-domain 4,000 cost. Stream aggregates by model/batch; UM reuse must not silently change batch shape; record CUDA sync boundaries, wall time and peak allocated/reserved; no three-round benchmark.
- Write `protocol`, `summary`, `manifest`, `verification` with independent SHA-256 files; each stage emits one JSON to stdout, progress to stderr, exclusive locks and duplicate-claim refusal; only validity-affecting anomalies stop, and unmet research thresholds are still archived with the original decision preserved. `verify` recomputes decisions from per-seed mask counts without stored booleans, using only new aggregate/manifest, no models or old archives; non-finite latents, deltas, scores or illegal coordinates stop immediately, legal abstention double-NaN stays memory-only, JSON forbids NaN.
- Public regression covers fixture hashes/phase/velocity/bounds and noise reference digests; 000 all-three-step native equality, four old endpoint mappings, explicit 111 loop, fixed U/M keeping m5/delta, R difference identity, raw-4 negative control, future H6+ perturbation, S/O explicit non-adjacent indices, 24+16 tail batch, 128-pair denominator, missing-versus-wrong separation, 13/7/4 boundaries, lower-bound direction and coverage_sensitive, H8 persistence/swap/headroom, independent B/C/D and noise outputs, wrong lock/tamper/duplicate claim, non-finite rejection and JSON null; The public CPU path genuinely executes and covers all eight branches and the tail, with exact same-device CPU repeat; the local public small-sample CUDA preflight is recorded separately in the one-shot handoff (not the formal full run). Optional-torch skipping on CPU follows the repository rule, and is genuinely executed here in trainvenv.

**Unverified**: formal RTX 5060 five-seed 20-model × 256-window × 2-condition diagnostic (10,240 native sequences/81,920 branches), real old-archive weight loading and 80 old endpoint block checks, real VRAM/timing, final routing and H8 persistence, and CI status. The one-shot Dot manual is stored separately at `/home/link/genesis-motion-v730-handoff.md`.
