# Genesis V7.2.2 · Negative-value arrangement, one-shot/continuous deletion and brightness visibility

[Roadmap](genesis-memory-roadmap.en.md) · [V7.2.1 protocol](motion-v7-2-1.en.md) · [V7.2.1 findings](motion-v7-2-1-findings.en.md) · [V7.2.0 findings](motion-v7-2-findings.en.md) · [简体中文](motion-v7-2-2.md)

**Status: implementation and public regression complete; pending Astra review; no formal diagnostic, training or merge started.** The single main question: on the same H3 prediction, is changing the spatial arrangement of negative values more damaging to H6 localization than equal-magnitude negative-strength changes?

## 1. Basis, base and boundaries

- The design baseline is PR #52 frozen-diagnostic commit `62d847e5e9bc310fdef8f7617f21c755535686f0`. The parent branch later added only four documentation files; `git diff --name-only 62d847e..ae904cb` contains only `docs/genesis-memory-roadmap.md`, `docs/genesis-memory-roadmap.en.md`, `docs/motion-v7-2-1-findings.md` and `docs/motion-v7-2-1-findings.en.md`. This worktree is based on documentation commit `ae904cb2843659aad9e53ba0aa649a0557ca4ecc`, branch `experiment/motion-v7-2-2`, with PR targeting `experiment/motion-v7-2-1`; both SHAs are recorded in protocol and summary.
- V7.2.1 aggregate results are retained in [V7.2.1 findings](motion-v7-2-1-findings.en.md): aggregate SHA-256 `9a4c8fcdf6a802ea42f19d0bb43cbe0b84997557195f5516a155a5e7d2e3cc40`. The V7.2.1 frozen-diagnostic commit is `62d847e5e9bc310fdef8f7617f21c755535686f0`, protocol SHA-256 `9b6f865e03cccbd4a23c765175c69718db28e0f9534760a4a108ebfc5d41a601`. Old protocols, results, shared models and readouts remain unchanged.
- Reuse the V7.1.4 public fixture, V7.2.1 input/order/noise checks, the five frozen V7.0 Clear seeds and original probes, the four old locks, 600 windows / 300 pairs, six real history frames one second apart, and autonomous H1–H8 with no H9. Each pair shares the last frame, with one slow and one fast ball in opposite directions. Examples are reused and H3/H6 were selected from historical results; the purpose is to choose a follow-up direction.
- Fixed batch size 24, six CPU threads, deterministic CUDA FP32, TF32/AMP off, no silent device fallback. Zero optimizer updates and zero recalibration; no new splits, sealed questions or old per-question predictions. Policy-like interventions see only currently visible pixels, the model's own predictions and precomputed random keys; identities, labels, coordinates, velocities, future frames and readout results do not enter interventions. All arms share the same weights and probes.

## 2. Main experiment: change different attributes with equal magnitude on one H3

Reuse `motion_v721.rollout`. Each seed's each ball computes clear A once. Write a prediction as `z=(R,L)`: the first four raw pixel channels `R` can be negative and the last twelve `L` are learned channels; the readout uses `L` only. Every intervention is non-in-place.

All one-shot forks reuse A's `z3`, `h3` and H1–H3 scores. Only at H3→H4 replace `R` on both paths; keep `L3` and `h3` fixed and roll out natively from H4 onward:

```python
z_star = torch.cat((R_star, z3[:, 4:]), dim=1)
h4 = model._update(z_star, h3, None)
z4 = z_star + model.predict_delta(h4)
```

### 2.1 Four forks

Flatten each sample and raw channel into 1,024 cells. Let `M=max(-R,0)` and permute values only within the `M>0` cells to obtain `Mπ`; all nonnegative cells stay value-for-value unchanged and the four pixel phases are never mixed. Per sample/channel norms are `d=0.5×‖M−Mπ‖₂` and `α=d/‖M‖₂` (`α=0` when the denominator is zero).

| Arm | R* | Purpose |
|---|---|---|
| S | `R + (M − Mπ)/2` | Mix negatives with a permuted copy, preserve total negative mass, change local arrangement and reduce some contrast |
| W | `R + αM` | Weaken negatives, preserve ratios |
| T | `R − αM` | Strengthen negatives, preserve ratios |
| X | Negative cells take `−Mπ`, nonnegative cells keep `R` | Fully rearrange negatives, preserve histogram and energy; necessary spatial check |

`M` and `Mπ` are nonnegative with equal norm, so `α≤1/√2`. S/W/T have disturbance norm `d` and unchanged negative support. X uses `where` to avoid cancellation error, has disturbance norm `2d`, is excluded from equal-magnitude ranking, but is still one of the four required gate comparisons. S losing alone may also reflect local smoothing and must be judged together with X. Construction and norm accounting use FP64, then cast to FP32 before writing to the model. Verify actual versus target norm per sample/channel with `atol=1e-6`, `rtol=1e-5`; record maximum absolute/relative error per branch, zero-dose count, `α` distributions (all units and negative units) and actual moved-cell fractions.

Zero dose (`M=0`, a single negative, all values equal, or no actual value movement) is kept unchanged and counted in the denominator; never resample keys. Verify S preserves total negative mass, X preserves sorted values, W/T preserve negative ratios, nonnegative cells and L are unchanged, and input tensors are not mutated. `fork_star` uses only `r_star` plus A's `z3`/`h3` and does not re-encode or re-observe.

### 2.2 Fixed random order, never borrow another trajectory

Permutation seeds `72201`, `72202`, `72203` each use an independent CPU `torch.Generator`. Iterate global pair index `0…299`, then channel `0…3`, generating `randperm(1024)` as the position key. Both rows of a pair use the same key, filtered by each row's own negative mask; all five models reuse the keys. Save three key digests in `protocol.json`, `summary.json` and every run.

Implement permutation via target order `argsort(index + 1024×nonnegative_mask)`, source order `argsort(key + 1024×nonnegative_mask)`, and the inverse target permutation with `gather`; integer keys have no ties. Regression tests compare with a naive per-row reference value for value, restore shuffled batches, and check same-pair sharing and cross-pair isolation. Never reset per batch, choose keys from results, or mix values across rows. The three permutations measure one model's sensitivity to sampling, not fifteen votes.

### 2.3 Sole main decision

Let `a,s,w,t,x` be the same model and same permutation's clear H6 double-hit counts (denominator fixed at 300 pairs). For every comparison also store same-question gained, lost, valid→reject and reject→valid transitions with fixed `first_to_second` orientation: for `first−second`, `gained` is first not hit and second hit, `lost` is first hit and second not hit, `valid_to_reject` is first valid and second rejected, and `reject_to_valid` is first rejected and second valid.

- A permutation passes raw only if all four `min(a−s, w−s, t−s, a−x) ≥ 15` come from that same permutation. Differences must never be combined across permutations.
- Coverage check: compute the raw double-hit difference `Y−Z` over all 300 pairs, then subtract one per pair with any Z rejection, even if Y also missed. All four conservative differences must be `≥15` for a location vote. Raw pass without conservative pass is listed separately as `coverage_sensitive` and is explanatory only; no predictions are filled in.
- A model votes only with at least 2/3 permutations obtaining location votes; at least 4/5 models must agree to set `spatial_follow_up=true`; otherwise record unresolved. Keep all permutation raw/conservative counts, coverage-sensitive flags and raw/model vote totals; no cross-seed mean or other step may substitute.
- If only W or T is repeatedly damaged, report a one-sided strength-sensitivity clue. If X is also stable while N is clearly damaged, prioritize checking continuous rewriting or negative support. A failed main gate cannot imply strength dominance; even a passing gate only shows sensitivity to these arrangement interventions in frozen models, not a velocity code or improved robustness.

## 3. Auxiliary 1: one-shot versus continuous rewriting

Add four arms on clear A; `R⁺=max(R,0)`, L unchanged, no upper bound. Continuous branches start from their own current prediction, score first, then intervene from H1→H2 through H7→H8:

| Arm | State-update input | Residual base | Timing |
|---|---|---|---|
| N | R⁺ | R⁺ | Continuous, reuse V7.2.1 N |
| U− | R⁺ | R | Continuous |
| P− | R | R⁺ | Continuous |
| N3 | R⁺ | R⁺ | H3→H4 only, same as main forks |

For H1–H8 report `A−N`, `A−N3`, `(U−)−A`, `(P−)−A` and `I=N−(U−)−(P−)+A` for double hits, fast hits, slow hits and valid counts. Build the 16-cell histogram of per-pair double-hit flags across A/U−/P−/N (bit weights A=8, U−=4, P−=2, N=1); recompute I independently from the histogram and check it against score interaction; list `both_single_damaged` (A=1, U−=0, P−=0, N any) and `joint_recovery` (A=1, U−=0, P−=0, N=1) counts.

For R, L and h separately compute per-window RMS of `(N − (U−) − (P−) + A)` after retaining signed tensors; report mean and P95 by step and speed as descriptive statistics only. Task thresholds, joint two-ball scoring and trajectory nonlinearity can all produce non-additivity; N and N3 change both intervention time and count, so they cannot be interpreted directly as a pure cumulative effect.

**Where the negatives are.** Only for A, after autonomous rollouts finish, recover the 64×64 grayscale arrangement with `pixel_shuffle(R,2)`. Dilate the true-frame `>0` mask by 2 pixels (5×5 max pooling with clipped borders) for the current-ball area; dilate the previous time the same way and subtract the current area for the previous-only area; the rest is other. For H1 the previous time is the sixth visible frame. Report per step and speed, for `current`, `previous_exclusive` and `other`: area, negative-cell count, sum of squared negative values, fraction of whole-image negative energy, and negative RMS over total region area; use `null` when the region is empty or total energy is zero. Verify area, negative-count and energy conservation. True frames are post-hoc partitioning only and never feed back to selection or prediction.

## 4. Auxiliary 2: which visible pixels does the brightness change affect?

Use native A, keep the first five frames unchanged. Let `x` be the last clear observation and `y=old.camera(x, .03)` (camera clips then 8-bit quantizes). Partition by observed `x==0` and `x>0`, never ball-center truth. Clear A is shared; run four alternate inputs:

| Input | Last frame |
|---|---|
| Full | `y` |
| BG | replace `y` only where `x==0` |
| FG | replace `y` only where `x>0` |
| Rand | V7.2.1 seed-715 paired positive-noise `noisy_last`, reused directly |

Verify pixel-for-pixel that BG and FG recombine to Full. Record changed area, mask pixel count, full-image/masked/actually-changed mean difference and RMS, sum of squared changes, and quantized actual gray increments (unique values and counts). Report per-seed, per-step, per-speed `Full−BG−FG+A` interaction and each group's net hit change, double hits and valid counts relative to A. BG and FG differ in area and total energy; this control localizes only the effect of this fixed brightness operation, and Rand is historical reference only.

**Do not call a score drop slowdown.** For every group H1–H8, project predicted displacement onto the true direction; H1 starts at the last true observed center and H2 onward uses the previous predicted coordinate. Use fixed per-speed denominators (300 each) with priority `MISS` (missing endpoint), `SIDE` (lateral nonzero), pure forward 0.5 m `F05`, pure forward 1 m `F10`, other positive `OTHER`, stationary `STOP`, backward `BACK` (directly reusing `motion_v4_score.categories` logic; its constant order is `MISS/SIDE/F05/F10/STOP/BACK/OTHER`). Report endpoint-valid counts, both-endpoint-valid counts, mean forward displacement, mean normalized stride, signed longitudinal error (prediction minus truth, positive ahead) and absolute lateral error; never zero-fill missing endpoints; split slow/fast. For Full/BG/FG/Rand versus A additionally report paired forward-displacement differences and sample counts on common valid linked endpoints. Hit losses may reflect overshoot, lateral motion or rejection; prioritize H6/H8 and never present a valid-subset-only result as the full group.

## 5. Verification, budget and delivery

### 5.1 Scoring and historical anchors

Scoring stays untouched: reuse V7.2.1 `summarize`, `_process_prediction`, rejection keys and the 0.25 m radius. For each seed/condition/group and H1–H8 report overall 600-question and slow/fast 300-question hits, valid, rejection reasons, coverage, pairs with two valid answers, paired coverage and double hits over 300 pairs; MAE/P95 only for full-coverage units with nulls preserved. Stop immediately on non-finite prediction/state/score, except legal double-NaN rejection coordinates from the frozen readout.

Verify these historical anchors in the same run (seeds 1–5, double counts):

| Group | H6 | H8 |
|---|---|---|
| A | 134 / 196 / 100 / 243 / 143 | 8 / 90 / 17 / 165 / 56 |
| N | 97 / 108 / 51 / 116 / 108 | 0 / 10 / 11 / 0 / 11 |
| Full | 0 / 5 / 6 / 0 / 52 | 0 / 0 / 0 / 0 / 5 |
| Rand | 2 / 12 / 8 / 0 / 63 | 0 / 0 / 0 / 0 / 6 |

Clean H6 fast single hits are A `228/245/245/254/206` and N `149/129/202/131/209`. Any anchor mismatch, lock mismatch, example/noise misorder, future leakage, strength/norm mismatch, missing seed or arm, or overwrite risk preserves the site and stops; scientific non-support is delivered normally.

### 5.2 Budget, compute accounting and files

- Per seed: one A, four continuous/one-shot controls (N, U−, P−, N3), 3×4 equal-magnitude/histogram forks, and four observation controls (Full, BG, FG, Rand) = 21 paths; five seeds at most 63,000 eight-step-window paths.
- Eight full paths (A, N, U−, P−, Full, BG, FG, Rand) × 8 steps plus thirteen H3 forks (N3 and 3×4) × 5 suffix steps = 129 future-step evaluations per window; five seeds total 387,000 future steps (encoding and public self-test excluded). The implementation's per-seed `compute` field records `full_paths=8`, `h3_forks=13`, `paths=21`, `windows=21×n` and `future_steps=129×n`; the runner aggregates and enforces both budgets.
- Aggregate in batches and release promptly; never keep all branch trajectories resident. The runner records synchronized stage wall time, per-seed wall time, GPU allocated/reserved peaks, exit code and initial SHA-256; no three-round benchmark. Protocol and summary go into a fresh directory; stdout is one valid JSON object and progress goes to stderr.
- Add `experiments/motion_v722.py`, `experiments/motion_v722_run.py`, `tests/test_shared_visual_v722.py` and bilingual protocol pages. Reuse V7.2.1 input/order checks, native A/N, readout, rejection and V7.0 archive verification; do not duplicate the scorer.

### 5.3 Public regression coverage

Public self-tests never touch private archives and cover: A/N same-device bitwise agreement with V7.2.1; all four continuous arms share H1; H2 A=P− and U−=N have equal hidden states, learned channels and readout; all one-shot forks share the first three steps with A; zero perturbation equals A on all steps; all-zero, single-negative, constant-negative, mixed-sign and above-upper-bound raw inputs; naive per-row key reference, same-pair sharing, cross-pair isolation, shuffled-batch restoration and fixed digests; non-mutation; equal norms and X sorted-histogram identity; BG/FG recombination to Full; conservation of area/cell count/energy across the three spatial regions; rejection denominators, stride and bins; 14/15/16 pairs, 1/3 and 2/3 permutations, 3/5 and 4/5 models, and the ban on mixing four differences across permutations; 16-cell histogram interaction; tail batches and misordering; replacing future true frames and targets changes only post-hoc statistics while original predictions (checked by an A prediction digest) and selection keys stay unchanged.

### 5.4 Implementation and handoff

- Recorded commits: design baseline `62d847e5e9bc310fdef8f7617f21c755535686f0`; documentation base `ae904cb2843659aad9e53ba0aa649a0557ca4ecc`; V7.2.1 aggregate `9a4c8fcdf6a802ea42f19d0bb43cbe0b84997557195f5516a155a5e7d2e3cc40`.
- The independent locked-SHA Dot one-shot manual supplies the full locked SHA (the chain's `sha`); in a clean worktree run the single chain after setting it. The chain checks the locked commit/worktree/dependencies/private paths, runs the targeted tests, then `motion_v722_run run --device cuda --commit "$sha" --root /home/link/genesis-motion-v7-private --pins /home/link/genesis-motion-v7-pins --out "$work/report" --execute-diagnostic`, and finally `sha256sum --check protocol.sha256 summary.sha256` for the initial digests. Any non-zero exit stops immediately and keeps `$work`; never rerun, alter thresholds, switch devices or overwrite output.
- The implementation phase starts no full CUDA diagnostic, no training and no merge. After Astra review, Dot runs targeted tests, CUDA self-test, asset verification, diagnostic and archive once continuously. Allowed return items: commit SHA, environment, exit code, aggregate protocol/summary and SHA-256 digests; never weights, raw attachments, per-question predictions or old exams.

### 5.5 One-shot handoff command chain

After obtaining the full 40-character `sha` from the independent locked-SHA manual, Dot runs this chain in a fresh worktree (assuming `sha` is set); any non-zero exit stops immediately, keeps `$work`, and never autoretrys, switches device or overwrites output:

```fish
set py /home/link/trainvenv/bin/python
set work (mktemp -d ~/genesis-v722.XXXXXXXX)
set log "$work/logs"
mkdir -p "$log"
cd /home/link/project-genesis
and string match -qr '^[0-9a-f]{40}$' -- "$sha"
and git fetch origin experiment/motion-v7-2-2
and git worktree add --detach "$work/wt" "$sha"
and cd "$work/wt"
and test (git rev-parse HEAD) = "$sha"
and test -z (git status --porcelain | string collect)
and git diff --quiet HEAD --
and test -x /home/link/trainvenv/bin/python
and test -d /home/link/genesis-motion-v7-private
and test -d /home/link/genesis-motion-v7-pins
and $py -B -m unittest discover -s tests -p 'test_shared_visual_v722.py' -v > "$log/tests.log" 2>&1
or begin; cat "$log/tests.log"; false; end
and cat "$log/tests.log"
and grep -qx 'OK' "$log/tests.log"
and $py -B -m experiments.motion_v722_run run --device cuda --commit "$sha" --root /home/link/genesis-motion-v7-private --pins /home/link/genesis-motion-v7-pins --out "$work/report" --execute-diagnostic > "$log/run.json" 2> "$log/run.stderr"
or begin; cat "$log/run.stderr"; false; end
and cat "$log/run.json"
and begin
    cd "$work/report"
    and sha256sum --check protocol.sha256 summary.sha256
end
```
