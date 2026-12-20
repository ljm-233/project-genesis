# Genesis V7.2.1 · Latent consistency and autonomous drift mechanisms

[Roadmap](genesis-memory-roadmap.en.md) · [V7.2.0 findings](motion-v7-2-findings.en.md) · [V7.2.0 protocol](motion-v7-2.en.md) · [简体中文](motion-v7-2-1.md)

**Status: implementation and public regression complete; pending Astra review; no formal diagnostic or training started.** Base: PR #51 documentation commit `9f0d3b8d80254d780352cf479417d8f7c85c002f`, independent branch `experiment/motion-v7-2-1`, PR targets `experiment/motion-v7-2-0`. This page documents the repository implementation of Astra's design; old protocols, old results, shared models and readouts remain unchanged.

## 1. Boundary and questions

Reuse the five frozen V7.0 Clear models and original probes from V7.2.0, the four old lock verifications, V7.1.4 public 300 pairs / 600 windows, seeds 1–5, batch size 24, six real frames, one-second spacing, and autonomous H1–H8. Each pair shares its last frame and has one slow and one fast ball. Use the original clear and last-frame positive-noise 0.06 conditions, reusing seed 715 paired noise and the original camera. All arms share examples, order and noise. GPU deterministic FP32, TF32 and AMP disabled, six CPU threads, no fallback. No training, recalibration of frozen probes or sealed evaluation. The diagnostic may load only the five designated Clear checkpoints, their probes and necessary locks and aggregates. Do not access sealed questions or individual predictions. Each rollout uses only observed pixels and its own state.

**Main question:** split V7.2.0 hard clipping into the recurrent-update input path and the residual-base path to locate clean H6 damage. Old A/C H6 double hits were 816/469 per 1,500 pairs, with paired differences 37, 92, 56, 127, 35; clean H8 C had only 22 pairs and had a floor effect. H6 was chosen using old results and cannot be called blind.

**Auxiliary question:** whether learned channels gradually drift from the encoding corresponding to raw channels, whether changing that deviation affects later rollout, and whether a few slow-ball noise gains replicate under new perturbations. Do not choose the best seed, intervention time or strength from results.

## 2. Main experiment: split the same clipping into two paths

First produce H1 from native six-frame updates. Save each step's unintervened prediction `z[t]=(R,L)` and the `h[t]` producing it. R is the first four reversible pixel channels; L is the last 12 learned channels. The readout sees L only. `T(z)` clamps only R to `[0,1]` and keeps L. For every autonomous branch step `t=1…7`, save and score first, then compute the next step; every intervention is non-in-place.

```python
u = T(z) if clamp_update else z
b = T(z) if clamp_base else z
h_next = model._update(u, h, None)
z_next = b + model.predict_delta(h_next)
```

| Arm | clamp_update | clamp_base | Purpose |
|---|---|---|---|
| A | Off | Off | Native autonomous rollout |
| U | On | Off | Change only recurrent-update input |
| P | Off | On | Change only residual-add base |
| C | On | On | Reproduce V7.2.0 clipping |

All four arms run on clean and original noisy inputs. U and P input combinations may be out of distribution; interpret comparisons as intervention effects of these two switches, not as evidence that the model encodes velocity.

**Additional localization, clean only.** N removes only negative values (`R.clamp_min(0)`); G removes only excess above 1 (`R.clamp_max(1)`); both act on both paths with the same timing as C. Record negative/upper out-of-range fractions and excess RMS by step (per-question RMS then averaged by speed/row), plus double hits `A−N`, `A−G`, `C−N−G+A`. Describe magnitude and task impact separately; a drop after removing one class of values must not be interpreted directly as those values carrying motion information.

## 3. Main decision: one vote per seed

Let `a,u,p,c` be the same-seed clean H6 double-hit counts. Report the four simple differences `a−u`, `p−c`, `a−p`, `u−c`, mean damages `U=((a−u)+(p−c))/2` and `P=((a−p)+(u−c))/2`, and check `U+P=a−c`. Interaction `I=c−u−p+a`. Report signs and raw counts; do not divide by a near-zero baseline. Keep same-pair gains and losses for every comparison.

- Vote “recurrent update more sensitive” iff `a−c ≥ 15`, both `a−u` and `p−c` are `≥ 0`, and `U−P ≥ 15` (equivalent to `p−u ≥ 15`).
- Vote “residual base more sensitive” iff `a−c ≥ 15`, both `a−p` and `u−c` are `≥ 0`, and `P−U ≥ 15`.
- Otherwise mark unresolved. `|I| ≥ 15` separately marks strong interaction; opposite-sign simple differences mark dependence on the other switch. Fifteen pairs is 5 percentage points, a pre-set engineering branch value, not a significance test.
- Follow a path only if the same direction occurs in at least 4/5 seeds. If at least 4/5 have strong interaction, separately mark joint study; do not claim one path explains the phenomenon. Keep uncertainty when no direction is clear. H4/H8, noise, sign splits and auxiliary probes do not vote and cannot supplement the main decision.
- For lost hits, separately list pairs where both sides are valid but lose hits, and pairs lost because at least one endpoint rejects. If rejection dominates, report coverage sensitivity rather than localization degradation.

## 4. Auxiliary probes: is representation consistency useful?

During observation the model satisfies `φ(R)=SiLU(model.learned_image(R))`, `L=φ(R)`. After prediction R can go out of bounds. Apply the same frozen convolution and SiLU directly to R; do not clip, quantize or re-render first. `φ` is a mathematical extension on out-of-range inputs. Define `e=L−φ(R)`, called only “encoding consistency residual”; the magnitude of e has no inherent good/bad meaning.

### 4.1 Encoding residual and true-future deviations

For A/U/P/C on clean and noisy conditions, at H0 (sixth-frame encoding) and H1–H8 save the per-question RMS mean and P95 of pre-intervention e. Verify the encoding identity at H0 using the same layout and precision; aggregate by speed in fixed row order. Also report RMS of predicted R and L relative to the true future encoding at the same time; true frames are used only after autonomous predictions for independent statistics. Among examples currently still hitting, report the current e mean and sample size for next-step continued hit, valid miss and rejection; empty groups are null. Never use next-step labels to control the model.

### 4.2 One-time H3 forks Q/J

For clean and original noisy conditions, fork once independently from A's H3 snapshot. Q moves toward the encoding relation and J the same distance away. Only in the H3→H4 recurrent-update input, replace L with `L−0.5e` and `L+0.5e` respectively; R, the original residual base z, h and readout remain unchanged. From H4 onward roll out completely natively with no further correction; zero strength must equal A exactly. The two interventions have equal norm and opposite directions; verify the new input residual is approximately `0.5e` and `1.5e`. Use FP32 absolute and relative 1e−6 algebraic self-checks; do not compute a ratio when the norm is zero.

Report H4/H6/H8 `Q−A`, `J−A` and `Q−J` double-hit differences and slow/fast coverage. Only if clean H6 same-seed Q exceeds A by ≥15 pairs and J falls below A by ≥15 pairs in at least 4/5 seeds should the next round study consistency constraints; report the reverse direction separately as well. Both worse may reflect that any deviation from the original path hurts prediction; Q changes only one state update and cannot rule out all consistency training.

## 5. Small noise replication, native A only

Keep original 715. Using the same V7.1.4 generation method, predefine three independent noise seeds `72101`, `72102`, `72103`; each pair shares its perturbation and all five models share the same perturbation set. Add a full-image constant `+0.03` last-frame control passed through the same camera. Do not choose noise per model. Record actual post-clipping/quantization difference mean and RMS for every condition.

For each model seed separately report H6/H8 slow/fast same-question hit gains, losses, net change and valid-count change relative to clean A. Report histograms of hits across the three new perturbations (0/1/2/3), stratified by clear hit, valid miss and rejection. Original 715 is historical reference only and is not merged into the three new perturbations. Seed 1 slow H8 is a known case; report all five seeds. The constant controls brightness only, not equal RMS. If direction does not replicate, stop interpreting one noise gain; if it replicates, it shows only sensitivity to this input perturbation, not general noise enhancement.

## 6. Implementation, validation and one-shot handoff

- Add `experiments/motion_v721.py`, `experiments/motion_v721_run.py`, `tests/test_shared_visual_v721.py` and the bilingual protocol pages; reuse V7.2.0 input construction, frozen-asset verification, original template decode, original pairing and safe writes. No B/D; do not rerun the whole V7.2.0 screen.
- Fixed budget: `2 conditions × (4 main arms + 2 one-time probes) + 2 clear sign groups + 4 A replications = 18 paths/seed`, upper bound 54,000 eight-step-window equivalents; reusing the H3 prefix can be less. No automatic budget expansion.
- Write thresholds and rules to pre-run `protocol.json`, recording code SHA, four old locks, configuration, branch, noise streams, environment and run budget. Use a fresh output directory; independently save and verify the initial digest. Archive only aggregates, per-stage wall time, GPU allocated/reserved peak, exit code and initial SHA-256; no old exams, private weights or per-question public data. Use batch residency and batched reductions; do not keep all branches' full states simultaneously in VRAM.
- Exactly 300 pairs for double hits; any rejection counts as a miss; 300 questions per speed. Euclidean error ≤0.25 m. Report double, single hits, coverage, rejection reasons and slow/fast groups by seed, condition, arm and H1–H8; MAE/P95 only for full-coverage units. Any non-finite prediction/state/score stops immediately except legal double-NaN rejection coordinates. Missing seed, condition, order, hash change, baseline mismatch or overwrite risk stops.
- Public self-tests and tests verify A/C match the original V7.2.0 rollout same-device bitwise, all four arms share H1, H2 A=P and U=C share hidden states and learned channels (raw channels may differ), corresponding readout/rejection agree, P can first affect readout at H3, H3 fork prefixes, raw tensors not mutated in place, future replacement does not change predictions, lower and upper bounds are distinct, interaction formulas, 14/15/16-pair and 3/5, 4/5 boundaries, mismatched/tail batches and rejection denominators. Public self-tests do not touch private archives.
- In the same CUDA run verify main-group historical anchors: clean H6 A=`[134,196,100,243,143]`, C=`[97,104,44,116,108]`; clean H8 A=`[8,90,17,165,56]`, C=`[0,10,2,0,10]`; noisy H6 A=`[2,12,8,0,63]`, C=`[0,8,2,0,50]` (seeds 1–5). Reuse computed main groups; do not launch a separate control run. These are historical anchor checks, not a claim that every per-question value reproduces.

### One-shot handoff command chain

Before opening the archive, independently reconstruct the public histories, targets and future frames in their specified order, and verify all four random noise streams row by row. Fifteen fast trajectories touch a wall exactly at H8. The exact solver agrees on all positions. Keep all examples and make no post-impact inference from H8.

Dot sets `expected` to the full 40-character locked commit SHA from the independent handoff manual in a clean worktree, then executes the only entry point; this chain contains the public targeted test, self-test, verification, diagnostic and archive. On CUDA unavailable, dirty worktree, commit mismatch or any verification failure, preserve the site and stop immediately; no device fallback, autoretry or overwriting.

```fish
set py /home/link/trainvenv/bin/python
set work (mktemp -d ~/genesis-v721.XXXXXXXX)
and test -n "$expected"
and test (git rev-parse HEAD) = "$expected"
and test -z "$(git status --porcelain)"
and $py -B -m unittest discover -s tests -p 'test_shared_visual_v721.py' -v
and $py -B -m experiments.motion_v721_run run --device cuda --commit "$expected" --root /home/link/genesis-motion-v7-private --pins /home/link/genesis-motion-v7-pins --out "$work/report" --execute-diagnostic
and begin
    cd "$work/report"
    and sha256sum --check protocol.sha256 summary.sha256
end
```

For a public archive-free check run `python -B -m experiments.motion_v721_run self-test`. The complete run needs RTX 5060, deterministic CUDA FP32, six CPU threads, batch size 24 and existing private archive/pin directories. The implementation phase does not start the frozen run or merge; after review release Dot runs the targeted tests, self-test, verification, diagnostic and archive once, pausing only for validity-affecting anomalies and delivering non-supporting results normally. This protocol does not authorize training or changes to the default model.
