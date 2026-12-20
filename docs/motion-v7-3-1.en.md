# Genesis V7.3.1 · History length and hidden-state accumulation diagnostic

[Roadmap](genesis-memory-roadmap.en.md) · [V7.3.0 protocol](motion-v7-3-0.en.md) · [V7.3.0 findings](motion-v7-3-0-findings.en.md) · [V7.2.4 findings](motion-v7-2-4-findings.en.md) · [简体中文](motion-v7-3-1.md)

**Status: implementation, public regression, bilingual docs, V7.3.0 findings archive and Dot one-shot handoff complete; pending Astra review; no local old-archive read, no formal diagnostic and no merge started.** The single main question: for the same model, same clean trajectory, same last frame and same future, does keeping the recurrent state produced by five earlier frames make third-step slow-ball localisation worse? Compare the most recent six frames L6 with eleven consecutive frames L11.

## 1　Baseline, frozen scope and old-domain boundary

- Independent branch `experiment/motion-v7-3-1`, baseline PR #60 commit `323044805342856d046ae4749f13c9171ae91d8d`, PR target `experiment/motion-v7-3-0`; old experiments, scorer, thresholds and archives are untouched. Only the frozen V7.2.3 clean training arm A, seeds 1–5 and the matching original readout (`1-A.pt`…`5-A.pt`) are used, with zero updates and zero calibration; sealed splits, per-question predictions and `plan.json` are never read.
- The four V7.3.0 aggregate files are locked by independent first SHA-256 and the commit/manifest/protocol/decision chain is checked: `protocol.json` `0d752b1a…`, `summary.json` `c15d14f5…`, `manifest.json` `abe13dc1…`, `verification.json` `bbeca076…` (full values in code constants and handoff). The A checkpoint/probe digests come from the locked `summary.old_v723`; only those five weight/probe pairs are hashed before `weights_only=True` loading.
- V7.3.0's old free H8 score must not be mixed with its 111 result: 111 consumed old true H1–H5 frames, changing both start and observation span. The old-domain bridge explains old phenomena only and never votes; new-domain clean A is the sole voting domain.
- Six frames match the original training history length. Even if L6 wins, training-length fit, observation span and spatial content may still contribute; this does not claim hidden-state saturation, a universally optimal length or occlusion memory. This round is clean constant velocity only, with no actions, collisions, new noise, external retrieval, velocity-label input or new network.

## 2　Unified timeline and seven histories

The mother sequence is eleven true observations −10…0 plus three targets +1…+3. The model entry accepts only history tensors; target frames, velocities, groups, position IDs and true coordinates only enter scoring, true-frame readout or offline error analysis. With last visible time t=0:

| Group | Consumed true frames | Purpose |
|---|---|---|
| L2 | −1…0 | two-frame lower reference |
| L4 | −3…0 | short history |
| L6 | −5…0 | primary candidate, zero initial state |
| L8 | −7…0 | length curve |
| L11 | −10…0 | primary reference, zero initial state |
| RESET | −10…−6, real updates then clear, then −5…0 | must complete first five updates; suffix exactly equals L6; no vote |
| HALF | −10…−6, state ×0.5, then −5…0 | fixed one-time decay, descriptive only, never selects an optimal slot |

Use the same frame encodings for all histories within a model: each time slice is encoded once per fixed batch (24, tail 16), never cached across models; each trajectory starts from zero, t=0 is not updated twice, and shared tensors are not mutated in place. The kernel updates memory after consuming frames 11−L…10, then starts from the last feature and repeatedly computes `delta=predict_delta(m)`, `z=z+delta`, recording delta/state/prediction and feeding back its own predictions for the first two steps; true H+1/H+2 are never read. First-step L6/L11 predictions share the last feature, so their difference must equal the delta difference in FP64 with fixed `atol=rtol=1e-6`. RESET must match L6 at every common-suffix update, three deltas, predictions, decoded coordinates and rejection reasons; `prefix_state` must be nonzero to prove the first five updates ran. HALF changes both scale and content contribution and cannot prove forgetting by itself.

## 3　Old-domain bridge (implementation check only, no vote)

Take `motion_v730.fixture_sequences()` directly (256 rows, old times −5…+8 including the synthetic earliest frame); never slice the one-frame-shorter `fixture_paths`. Verify the V7.3.0 sequence hash first; a one-frame shift stops. Keep batch 24 (tail 16) and old S/O row indices without re-pairing:

| Group | History slice | Target slice | Old record |
|---|---|---|---|
| X | `[:6]` | `[6:9]` | native H1–H3 |
| Y | `[5:11]` | `[11:14]` | same-start six frames |
| Z | `[:11]` | `[11:14]` | 111 H6–H8 |

First check 30 X/Z blocks across 5 seeds × 3 steps: overall/slow/fast valid, hits, rejection counts and S/O double-answer (`pair_valid`) and double-hit (`double_count`) must match the V7.3.0 aggregate exactly; Z H6/H8 also checks archived S valid/double masks. Any mismatch stops. Compute Y only after all 30 blocks pass. For the same seed/speed/step verify `X−Z=(X−Y)+(Y−Z)` over all rows, reporting signed differences, common-answer counts, missing counts and rejections; this accounting is not a causal share.

## 4　New public domain and baselines

`DIRECTIONS=((1,0),(-1,0),(0,1),(0,-1))`; `CENTERS` fixes 32 ordered last-frame centres per direction; each centre yields slow k=1 then fast k=2 rows with `p(t)=center+t·k·d`, t=−10…+3. Total 256 trajectories, 128 S pairs `(2i,2i+1)` and 128 distinct last-frame centres; 32 pairs per direction, 8 per direction-quadrant, 16 phases twice per direction. Each pair has pixel-identical last frames, different penultimate frames, and target centre distances 0.5/1/1.5 m. Positions may repeat across trajectories; the statistical unit is the paired seed, not the row count.

Fixture audit constants (all in code and checked by self-test):

- Ordered history SHA-256: L2 `e78385ce…`, L4 `c10d76dc…`, L6 `4683a175…`, L8 `2a062ee5…`, L11 `94413d63…`; full 14 frames `38afc72e…`; targets `dff7bf69…`; contiguous FP32 `[256,14,1,64,64]` `5b69d79e…`. Every history has 256 distinct inputs; 1,993 distinct rendered frames; all coordinates in `[5,123]`.
- Frame-hash intersection with V7.2.3's 3,080 public candidate frames, V7.2.4's 345 fourteen-frame public frames and V7.3.0's 1,084 fourteen-frame public frames is zero (including the synthetic earliest frame); only that isolation scope is claimed.
- Clean pixel constant-velocity uses only the last two frames (indices 9, 10, `>0.5` and V7.2.3 `pixel_position`); analytic and pixel predictions must hit all three steps exactly and match targets exactly; static baseline has zero hits. True-frame frozen readout is reported separately.

## 5　Statistics, three-state tables and pre-registered decision

Keep the original template readout, rejection rules and 0.25 m Euclidean radius (inclusive). Per seed/group/step report slow and fast 128 rows and S 128 pairs: hits, valid, explicit missing, rejection reasons, double-answer, double-hit, three-step continuous hits and continuous double hits; group missing makes MAE/P95 null. Direction and normalised forward stride use the true last frame to step 1 and adjacent predictions afterwards, with valid endpoint counts. For L6 minus L11 save a full 3×3 three-state table per step (single: hit/valid-miss/reject; pair: double-hit/double-answered-not-double-hit/missing) plus gained, lost, miss-to-hit, reject-to-hit, hit-to-reject, hit-to-miss and bidirectional coverage changes (valid→reject, reject→valid). With d the all-denominator hit difference, c the common-answer hit difference, u6/u11 their missing counts, the conservative interval is `[d−u11, d+u6]`; reverse swaps rows/columns; all decisions use integers, never rounded percentages.

**Single main hypothesis**: new-domain clean A third-step slow ball L6 > L11. Each seed requires both groups valid ≥122/128 at that layer and d, c, d−u11 all ≥13; at least 4/5 seeds gives `shorter_supported`. The reverse line (L11 > L6) gives `longer_supported`; otherwise `unresolved`, listing coverage-failing seeds, direction signs, shortfall to 13 and upper bound. If true-frame frozen readout (targets +1…+3 all 256 rows valid and hit) is not perfect, archive unchanged and mark `readout_unresolved`; never drop or replace seeds.

**Reset follow-up**: only among the same main-supporting seeds, require all three per seed and at least 4/5 seeds passing both main and protections for `follow_up_reset=true`:

1. Step-3 fast ball both groups valid ≥122, d/c/lower ≥−6.
2. Steps 1–2 S double-answer both groups ≥122 per step, d/c/lower ≥−6 per step.
3. Step-3 S double-answer both groups ≥122, d/c/lower ≥7, and three-step continuous double hits L6 ≥ L11; report per-step L6/L11 double-answer counts and difference.

Main passes but protections fail supports only a slow-ball effect; reverse support pauses shortening history; unresolved distinguishes coverage, start and seed differences. Even passing protections only recommends next-round study of update strategies without truth feed; fixed `training_permission=false`, L6 compared only with L11, never claiming six frames are optimal among all lengths.

## 6　State diagnostics and curves

Align L6, L11, RESET and HALF on the common suffix with nine checkpoints: after clear/decay before reading −5, after each frame −5…0, and after feeding back predictions +1/+2. For L11/RESET/HALF against L6 by speed store median/P95/null count of state-difference RMS, both individual RMS and cosine (FP64 reduction, no cross-seed hidden-vector comparison), plus three delta-difference RMS values and prediction-vs-true-target MSE split into raw-4 and learned-12 channels. Record whether HALF third-step slow-ball score lies between L6 and L11, and report the L2/L4/L6/L8/L11 length curve (full per-step metrics remain in groups). State-difference reduction and behavioural improvement are interpreted separately; even if L6 recovers while HALF is not intermediate, the main decision stands. Direction/quadrant step-3 differences are descriptive only, with no subgroup wins.

## 7　Runner, lock chain and acceptance

Add `experiments/motion_v731.py`, `experiments/motion_v731_run.py`, `tests/test_shared_visual_v731.py`, bilingual protocol pages, V7.3.0 findings and roadmap updates; old experiment/scorer/locks/archives stay untouched.

- Stages are `self-test → preflight → lock → diagnose → verify`; first two use public synthetic fixtures only and never read old archives. `lock` checks V7.3.0 four-file first SHA and internal chain, obtains A digests from locked `summary.old_v723`, verifies V7.2.3 five weight/probe SHA values, environment, source closure and directories, and **claims the exclusive lock before writing** `protocol.json`/`protocol.sha256`; output must be new and outside repo and both old roots. `diagnose` rechecks protocol/source/environment/old digests, claims the diagnose lock, completes X/Z 30 blocks and 10 S-mask checks before computing Y, then runs new-domain five seeds × seven groups; old domain 5×256×3=3,840 three-step trajectories, new domain 5×256×7=8,960, total 12,800; validation and negative-control cost is recorded separately. Formal runs use deterministic CUDA FP32, TF32/AMP off, CPU 6 threads, batch 24, tail 16, recording sync boundaries, wall time, PyTorch allocated/reserved peaks, environment and source.
- `verify` depends only on new aggregate counts, three-state tables, comparisons and lock chain; it recomputes comparison fields from cross tables and calls independent `decide` for main/protection/unresolved reasons, without models or old archives and without reusing stored conclusion booleans. Each stage emits one stdout JSON, independent first SHA and exclusive lock/duplicate-claim refusal; legal abstention double-NaN coordinates stay in memory, other non-finite latent/delta/score/illegal coordinates stop immediately, JSON forbids NaN.
- Public regression covers fixture hashes/isolation/distribution/pair geometry and baselines; fixed-batch per-frame kernel vs independent native forward (feature `atol=rtol=1e-6`, zero discrete difference); RESET real prefix equal to L6, HALF executed, first-step identity; future-target perturbation, row permutation, 24+16 tail, cross-batch pairing; metrics/three-state tables/state diagnostics/cosine nulls/curves; 12/13/14, 6/7/8, −7/−6/−5, 121/122/123, 3/5 and 4/5, different-seed pooling, coverage-sensitive, reverse, readout-unresolved, follow-up reset; old-bridge one-frame slice guard, block/mask comparison and decomposition identity; synthetic V7.3.0/V7.2.3 chain, tamper and duplicate claims; the public CPU path genuinely executes and covers exact same-device repeat and JSON no NaN; the local public small-sample CUDA zero-update preflight is recorded separately in the one-shot handoff (not the formal full run) and is not claimed as an in-unittest CUDA test. Optional torch on CPU follows repository rules and is genuinely executed in trainvenv.

**Unverified**: formal five-seed five-A-model old archive reading and real 30-block/10-mask checks, full CUDA diagnostic of 7 groups × 8,960 new and 3,840 old trajectories, actual GPU peaks/timing, final main/protection decision and CI status. The one-shot Dot manual is stored separately at `/home/link/genesis-motion-v731-handoff.md`.
