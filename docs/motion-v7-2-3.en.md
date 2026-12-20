# Genesis V7.2.3 · Visual representation alignment between noisy observations and a clean teacher

[Roadmap](genesis-memory-roadmap.en.md) · [V7.2.2 protocol](motion-v7-2-2.en.md) · [V7.2.2 findings](motion-v7-2-2-findings.en.md) · [V7.2.1 findings](motion-v7-2-1-findings.en.md) · [简体中文](motion-v7-2-3.md)

**Status: implementation, public regression and documentation complete; pending Astra review; no formal training, formal scoring, diagnostic or merge started.** The single main question: when a student sees a noisy last frame, can additional alignment of its H0 learned channels to a clean teacher preserve clean prediction and improve noisy prediction at the same time?

## 1. Basis, base and boundaries

- An independent worktree is based on PR #53 final commit `0eaaba41996dfb8cee36d3084d28fa5ed32af170`, branch `experiment/motion-v7-2-3`, with PR target `experiment/motion-v7-2-2`. Do not modify PR #53, old protocols, old scorers, old weights or old records.
- V7.2.2 aggregate results are archived in [V7.2.2 findings](motion-v7-2-2-findings.en.md): `summary(20261220-070313).json` SHA-256 is `2032db62d49cf47a5955c0f00b1fad096b504b15c9bbe2256a8423256dfd81d5`; the V7.2.2 main decision is `spatial_follow_up=false` (0/5 seeds), and brightness diagnostics showed Full/BG degradation on H6 much larger than FG, motivating V7.2.3.
- Preserve the V7.1.6/V7.0 shared model structure: 4 raw pixel rearrangement channels R, 12 learned channels L and 16 hidden channels; no BatchNorm or Dropout. The EMA teacher target is used only for additional H0 L alignment, with gradients stopped; the main future loss still covers all 16 channels. All public data come from the synthetic generator; no private archives, old exams, old per-question predictions or weights are read. No checkpoint selection on training, no early stopping selection.
- The 360°-JEPA evidence in the design supports only the research question of same-time, same-grid teacher-student feature alignment; do not transplant spherical projection, an extra prediction head, masking, prototypes, actions or external memory. Genesis changes only pixel values, so the registration map is identity; never move features across time using velocity truth.

## 2. Four arms and exact training objective

Each seed 1–5 trains four arms from the same initialization; fixed arm order per seed is `ABCD`, `BCDA`, `CDAB`, `DABC`, `ABCD` (record per-arm timings without claiming complete order balance). Each arm owns its EMA and never reads another arm.

| Arm | Student last frame in second half | Extra teacher target |
|---|---|---|
| A | Clean, no noise | None |
| B | Noisy by V7.1.6 schedule, pixel-identical to C/D | None |
| C | Same as B | Same sample's clean last frame (sole candidate) |
| D | Same as B | Same noisy last frame as the student (controls extra EMA regularization and compute) |

D−B is explanatory only for same-view constraint; it never substitutes for C−B or C−D. Do not select C/D from results or switch the candidate arm after the fact.

The exact objective (clean is unmodified `[16,11,1,64,64]`, x is the actual student batch, mask marks truly scheduled noisy rows):

```python
future, parts, pred = f6.loss_terms(model, obj, x, 6, weights)
loss = future
if second_half and arm in ("C", "D"):
    student = model.encode_frame(x[:, 5])[:, 4:]
    with torch.no_grad():
        view = clean[:, 5] if arm == "C" else x[:, 5]
        teacher = obj.target.encode_frame(view)[:, 4:]
    per_window = (student - teacher).square().mean(dim=(1, 2, 3))
    align = (per_window * mask.to(per_window)).mean()
    loss = future + 0.10 * align
```

- Fix λ=0.10; `align` uses a fixed denominator of the whole batch of 16; an all-clear batch has zero auxiliary loss and gradient, never normalized by the actual number of noisy rows. C/D both re-encode the whole batch at H0; do not change the shared forward. The teacher is the pre-update EMA with no gradient.
- One backward, full-model `clip_grad_norm_` (clip=5), one AdamW step (lr 0.001, weight_decay 0.01), then one EMA update (decay 0.99). Never update EMA without an optimizer step; validation and deployment never expose the teacher, clean copy or truth to the student.
- First 1,000 updates: all clear, H1-only loss. Second 1,000 updates: H1–H5 weights `0.8/0.05/0.05/0.05/0.05`; B/C/D add `[0,0.06)` uniform positive noise to the sixth frame once per window across each adjacent pair of epochs, clip to `[0,1]` and quantize with the original camera; adjacent original same-speed opposite-direction pairs share noise masks and maps; only the sixth frame changes, first five frames and future targets stay unchanged. A is never noisy.
- Each arm has its own AdamW, batch 16, 40 epochs, 2,000 updates: 32,000 windows and 96,000 future target frames; B/C/D have 8,000 noisy windows per arm; C/D have 16,000 online and 16,000 teacher H0 images in the second half, 8,000 counted in the weighted auxiliary loss. Twenty runs total 40,000 updates. Keep all seeds, no early stopping.
- At the 1,000-update midpoint of each seed, all four arms must have equal online hash, EMA hash and optimizer-state hash; same-seed B/C/D actual student-input digests must equal the device-generated locked variant digest, while A has no noisy digest. Compare equal update budgets only; arms are not called equal-compute because C/D perform extra H0 encoding. Synchronously record per-step main loss, unweighted and weighted auxiliary stage means, two-phase wall time, CUDA event time, throughput and peak VRAM; logs and diagnostics are report-only and never tune weights or select checkpoints online. Before updates 1001, 1251, 1501, 1751 and 2000, use `torch.autograd.grad` (retaining the main graph, never writing `.grad`) to record main and weighted auxiliary gradient L2 norms, ratios, cosine, and effective noisy rows for `learned_image.weight`/`.bias`; use null for undefined ratios or cosine when a norm is zero.
- Public training preflight checks: maximum difference between re-encoded L and forward same-frame L (allowing batch-shape FP32 rounding), repeated backward gradients equal, zero optimizer updates, zero old archive reads, B/C/D real noise and auxiliary branches, A clean, and D auxiliary loss zero at initialization.

## 3. New families, splits and data isolation

Eight candidate families in fixed order (metres, internal half-metre integer grid):

```text
(28,36) (52,24) (40,30) (24,12) (12,40) (40,52) (36,18) (21,24)
```

- Each family generates 200 14-frame mother trajectories using the same public `motion_v716_data.family` generator; verify physics, bounds, no collisions and rendering uniqueness. Draw one family split train 4 / calibration 1 / evaluation 3 once with `SystemRandom`, then cut windows and generate observation variants; all variants stay with their source family. Splits are drawn only once in `prepare`; locked archives refuse redraws or overwriting.
- Training uses `p[:6]` history and predicts `p[6:11]` five future frames. Evaluation pads one frame before `p[0]` using `history_points` then joins `p[:5]`, ending at `p[4]`, with H1–H8 targets `p[5:13]`. The padded first frame is included in physics and hash checks. Evaluation is ordered by `PAIR_VELS` into fast/slow opposite-direction pairs with the same last frame, 100 pairs per family, 600 trajectories / 300 pairs. Calibration uses only 25 deduplicated clear `p[4]` images from the independent family, fitting an independent template for every frozen model.
- Save ordered SHA-256 digests of clear frames, training/evaluation histories, futures/windows per split in `prepare`, and actual variant-input digests (five-seed B/C/D actual noisy batch digest for train; p[3:10] calibration views; four-condition actual last-frame digests for evaluation). `data.checked` verifies fixed digests before training, calibration or scoring.
- Public audit (`data.audit()`): eight families of 200 paths, 385 unique clear points per family, 3,080 distinct clear frames, zero inter-family overlap; each new history class has 1,600 unique entries disjoint from the specified old reference set (V7.0/V7.1.6 candidate centres plus `(32,32) (37,10) (10,27) (27,54) (54,37)` for `p[:6]` and `history_points`); after adding V7.1.6 eight-centre original 14-frame mother trajectories to V7.1.6 `_historical_frames()`, single-frame overlap is **2,962/3,080** (about 96.17%); old sliding-window overlap and eight relative motion types (8/8 unavoidable) are reported separately. The old sliding-window reference has 13,948 distinct windows and overlaps the union of new histories on 167 (train 104, evaluation 135); all eight relative motion types overlap the old reference 8/8 (translation-equivalent, expected by design). No fixed-window overlap does not imply all possible histories are disjoint; both new history classes are checked for zero intersection against both old train and old evaluation reference sets. Audit reads only the public generator, never old splits or private assets.
- Public centre `(32,32)` supplies 24 fast/slow paired windows (12 pairs, batch 24) and an independent 2-path tail (1 pair) for parity; main and tail are disjoint.

## 4. Frozen scoring, baselines and gates

For each seed/arm/condition, the independent scoring stage only reads frozen models and probes with zero optimizer updates and zero recalibration. Main conditions are `clear` and `noisy` (positive, fixed CPU seed 72301, pair-shared `[0,0.06)` noise, shared by all arms/models); exploratory conditions are full-image constant last-frame `+0.03` and same-distribution seed 72302; exploratory results never vote and never initialize a branch. First five frames stay clear in all conditions; six-frame history autonomously rolls out H1–H8, never H9. The same student's clear result is an offline statistical reference only; it is forbidden to initialize the noisy branch from it.

- Report per condition/step (H1–H8) overall and slow/fast 300-question single hits, valid, rejection reasons, coverage, direction, normalized stride, signed longitudinal error and absolute lateral error, with missing/valid endpoints listed separately, plus same-question gained/lost/net counts and valid↔reject transitions relative to A/B/D (overall/slow/fast single hits and double pairs) as aggregate counts; double hits and pair coverage use fixed 300-pair denominators; rejections stay in single and pair denominators; MAE/P95 only for full-coverage units with nulls preserved. Stop on non-finite prediction/state/score; legal frozen-readout rejection coordinates may be double NaN.
- Reuse V7.1.6/V7.2.2 readout and 0.25 m radius (inclusive). H1 starts at the last true center, later steps use previous prediction. Analytic and two-frame pixel baseline (binarize `>0.5`, then bounding-box centre) must be all valid/all hit; static must be zero hit; real clear-frame readout must be all valid/all hit on H1–H8, else list it as model or readout failure and the seed cannot support promotion; never drop and retrain.
- **Sole main decision C vs A, 19 integer protections.** Each seed must satisfy all: noisy H4/H6 C double hits at least A+15; clear H1/H4/H6 C double hits at least A−6; both conditions × both speeds × H4/H6 C single hits at least A−6; both conditions × H1/H4/H6 C valid at least 570/600 and at least A valid−6. At least 4/5 seeds → `task_pass=true`. B/A and D/A tables are explanatory only and never substitute for C; H8 is report-only.
- **Extra attribution gate.** For each Y∈{B,D}, let g_clear/g_noisy be H6 C−Y double hits; require `min(g_clear,g_noisy)≥−6` and `max≥15`, plus H6 both-condition coverage (C valid≥570 and ≥Y−6) and slow/fast hit protections (C≥Y−6). A seed votes for the clean teacher only if it passes both C/A main and C/B, C/D extra gates; at least 4/5 → `clean_teacher_benefit=true`. This supports recipe benefit, not an internal causal path; main pass without attribution reports recipe only.
- **Mechanism report, non-voting.** After freezing, use each arm's own online encoder to compare clear and noisy: H0 L and H1–H8 autonomous L separately; per sample compute noise-difference RMS, clear-signal RMS (clear feature minus same-model same-length all-black-history feature) and ratio, null if denominator≤1e-8 with counts, aggregate median and P95. Also report H0 true-ball and background response (V7.2.2 5×5 dilation then 2×2 max pooling to 32×32 feature cells), calibration template energy, real clear-frame readout and H6 fast-ball half-metre rate (`F05`/fast n). If bias drops while clear signal shrinks or real readout/localization worsens, flag `shrinkage_risk`; non-voting.

## 5. Runner, locks and environment

Add `experiments/motion_v723_{data,train,score,run}.py`, `tests/test_shared_visual_v723.py`, bilingual protocol/findings pages; reuse old pure functions only; do not modify old protocols, thresholds, results or tests.

- Recommended stage chain: `self-test → preflight → prepare → train → calibrate → parity → score → verify`. `prepare` requires a clean committed worktree; `protocol` source digests cover every Python file under `experiments/` plus this round's public test, and uncommitted changes or a commit/source mismatch refuse locking. Formal `train`, `parity` and `score` CLIs accept only CUDA devices (only internal `public_test` calls in public regression may run the micro chain on CPU). Each stage writes one valid JSON to stdout and progress to stderr; each writes fresh output directories and rejects overwriting, wrong locks and duplicate stage claims (`locks/<stage>.lock` created exclusively). `prepare` writes `plan.json` (protocol, environment, checks, groups, init/order/noise locks, audit, split/history/variant digests) and read-only `plan.sha256`; `train` writes `frozen.json` and 20 checkpoints; `calibrate` writes 20 probes and `calibration.json`; `parity` writes `parity.json`; `score` writes `summary.json`, `checklist.json`, `manifest.json`; `verify` writes `verification.json`. All initial digests are stored independently (`.sha256`); `protocol` records the full 40-character commit, relevant source-file SHA-256 digests, all thresholds/conditions/budget and the V7.2.2 aggregate SHA.
- Training on RTX 5060 Laptop uses deterministic CUDA FP32 with TF32/AMP off; calibration uses single-thread CPU; scoring uses CUDA FP32 as the sole formal device with CPU six threads for data/summary and batch 24. Formal `score` refuses CPU; only an explicit internal `public_test` path in public regression can run a micro chain on CPU and is not a formal result.
- **Parity must pass before reading evaluation splits.** For all 20 frozen models, clear and main noise, parity main 24 paths and independent tail 2 paths (batch 24/2), compare single-thread CPU vs CUDA per-question max coordinate absolute error, legal missing answers, rejection reasons, hits, double hits and protection booleans; repeat on the same CUDA device and require exact repeated values; also run 300-pair synthetic count boundary checks. Discrete differences must be zero and repeats equal, otherwise stop before reading evaluation without switching devices; this is only a small-sample release for this round, not a claim of old full-scale performance/numeric promotion.
- Before claiming the evaluation stage, `score` verifies plan/frozen/calibration/parity locks, all checkpoint/probe SHA-256 and parity `ok`; after reading evaluation it scores seed × arm and produces 19 main checks, extra attribution, B/A and D/A protection tables, H8 report and shrinkage warning. `verify` checks the whole lock chain, version/commit/rules/checklist, update counts (formal 40,000 training updates, 0 scoring updates), file existence and locks, recomputes the 19-item and extra gates plus verdict per seed from stored aggregates, then writes the verification report. Formal execution forbids reruns, automatic redraws, threshold/weight changes or overwriting output.

## 6. Public regression and unverified items

Public tests `tests/test_shared_visual_v723.py` (no private archives or weights) cover:

- Fixed audit numbers, zero overlap with old reference histories, old sliding-window/motion-type stats, fast/slow pairing and disjoint parity tail; hash tamper rejection.
- With λ=0, C and B agree value-for-value on main loss, prediction, gradients and one synthetic update (model/EMA/optimizer state); with λ=0.10, C auxiliary is nonzero; D auxiliary is zero at initialization and can become nonzero after online/EMA separation; auxiliary gradients land only on `learned_image.weight`/`.bias`; zero mask gives zero auxiliary.
- EMA is independent and gradient-free, updated only after the optimizer step, with formula check; no-noise, all-noise, mixed, out-of-order original IDs, pair-shared noise and global RNG isolation.
- Future-frame permutation never changes prediction; changing six-frame history order changes prediction; H5 backprop reaches transition and learned_image; fast/slow pairing and cross-batch tail; missing answers keep fixed denominators; 19 and extra gate boundaries; CPU/CUDA micro parity when CUDA exists; hash/repeat refusal.
- Preflight reaches real B/C/D noise and auxiliary backward, repeated gradients equal, zero optimizer updates, zero archive reads; tests also cover mechanism ratio denominator≤1e−8 → null and counts, 4/5 boundaries and all three verdict outcomes, real-frame readout failure disqualifying a seed, shrinkage risk, wrong-lock/tampered checkpoint or probe refusal; public micro full chain (single seed, four arms, small public subset, CPU `public_test` path) runs every stage and verifies the lock chain and summary digests.

Unverified: formal RTX 5060 five-seed 20-run training, real VRAM/timing and gradient ratios, formal CUDA parity and full 600-question frozen scoring, final `task_pass`/`clean_teacher_benefit` and old full CI. Implementation starts no formal training or diagnostic; after Astra review, Dot runs the locked-SHA one-shot manual.

## 7. Dot one-shot execution manual (entry point)

The independent manual with the full 40-character locked SHA is stored at `/home/link/genesis-motion-v723-handoff.md`; after Astra review approves, Dot runs once in a clean worktree:

```fish
# Set the full 40-character locked SHA and one-time work directory in the manual; stop on any non-zero exit and keep the site
/home/link/trainvenv/bin/python -B -m unittest discover -s tests -p 'test_shared_visual_v723.py' -v
/home/link/trainvenv/bin/python -B -m experiments.motion_v723_run self-test
/home/link/trainvenv/bin/python -B -m experiments.motion_v723_run preflight --device cuda
/home/link/trainvenv/bin/python -B -m experiments.motion_v723_run prepare --root "$work/archive" --device cuda
# pass plan_pin -> frozen_pin -> calibration_pin -> parity_pin -> manifest_pin in order
# train --execute-training; calibrate --execute-calibration; parity --device cuda --execute-parity
# score --device cuda --execute-evaluation; verify checks the full chain last
```

Formal stage output directories must be new; the chain never uses `--public-test`, never falls back to CPU, never reruns failed stages, never changes thresholds/weights or merges PRs. Allowed return items are aggregate summaries, per-seed checks, environment, resources, exit code and initial SHA-256 digests; never weights, raw attachments, per-question predictions or old exams.
