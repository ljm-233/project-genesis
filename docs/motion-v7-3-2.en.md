# Genesis V7.3.2 · Can replaying predictions restore motion without new observations?

[Roadmap](genesis-memory-roadmap.en.md) · [V7.3.1 protocol](motion-v7-3-1.en.md) · [V7.3.1 findings](motion-v7-3-1-findings.en.md) · [V7.3.0 findings](motion-v7-3-0-findings.en.md) · [简体中文](motion-v7-3-2.md)

**Status: r1 implementation and frozen rules preserved; r2 revision, bilingual protocol, simulated archive/regression, public self-test and Dot handoff updated per Astra review; pending Astra review; no local old-archive read, no formal REPLAY result seen, no formal diagnostic and no merge started.** The single main question: after the camera closes at t=0 and the model autonomously rolls out five steps, only one of the last six moments is a real observation; can one replay of the six-entry self-generated buffer restore H8 slow-ball motion without truth feed while protecting fast-ball and short-term predictions?

## 1　Baseline, frozen scope and same-domain boundary

- Independent branch `experiment/motion-v7-3-2`, code baseline PR #61 commit `af34d6e495713f53190cb5842cbfcd9a15929d4f`, PR target `experiment/motion-v7-3-1`; no main governance commits, no changes to PR #61, old protocols, scorer, thresholds or archives. V7.3.1 findings pages and updated bilingual roadmap were copied from `c3245bb18e4865d0625f9f54345c84e4ae859225` as frozen records; V7.3.1 code baseline remains `af34d6e`.
- Only frozen V7.2.3 clean A seeds 1–5 and the original readout are used; five checkpoint/probe pairs are hashed against the V7.3.0 aggregate record before `weights_only=True` loading. Zero updates, zero calibration, no controller training; never open old sealed splits, old exam sheets, per-question predictions or `plan.json`.
- Reuse V7.3.1 `verify_v730_output` and `verify_v723_a_files`. V7.3.0 locked aggregate first SHA-256 values: protocol `0d752b1ab4504d3d4e4e109dad435f4d290e714d81f5a5f6b4525ade894b311f`, summary `c15d14f545d32b794f43f90c1afda7f6348f65ec09171d676b6fbf97e8264d4f`, manifest `abe13dc1f442c713d55ead66f7113d0817f164c9e1eeeb49c247099cf4c2fbc1`, verification `bbeca076124ceb03106b4fbacc813bfe94b78f957910251d1e8f1a4d4bd1ec71`. V7.3.1 summary `dd810b59d8d2bd2817efd3c4e0c670af75a8e5e9a33256a0a48232a333c93751` is a research record only and is not loaded.
- Reuse V7.3.0 public `fixture_sequences`, pairings S/O, order, rendering and clear condition: 256 fourteen-frame trajectories (times −5…+8, including the synthetic earliest frame), 128 pairs, same position/direction/different speed at t=0. Full/history ordered SHA-256 are `7f1f521991e9d38c7c2d250c9971b9c34fab2b76522e8a4e260e22c0f041f2a1` / `f723fc833f77dba9b2f7659141ffe9f250f89be059a084e8028f8521bdc8c576`; 1,084 distinct frames; S/O pairing hashes `8b4a367a…`/`bfdeaca6…`. **S and O always use explicit V7.3.0 old indices; never assume batch-adjacent rows.** This is same-domain exploration with existing results, not independent generalisation; do not pad the three-future-moment V7.3.1 mother trajectories to masquerade as five frames.

## 2　One fork and the fixed buffer

Let y be the real visual encoding, z the model's full 16-channel predicted latent, and m[t] the state after consuming t. Each batch starts from zero, consumes y[-5]…y[0], and saves m[-1] after y[-1]. From m[0] predict z1, then sequentially consume z1…z4 and predict through z5. All arms share the same prefix and never read y1…y8. Implement the prefix independently and compare with the V7.2.1/V7.3.0 native path; a V7.3.0 `rollout` already returns `h[:,0]=m[0]`, so it cannot stand for m[-1].

Fixed buffer `W = [y0, z1, z2, z3, z4, z5]`; source and time metadata are stored in `buffer` (times 0…5, only the first entry real, the other five predicted latents). Predictions stay temporary in memory, never in the real observation store. No decode-then-render, no re-encoding z, no truncation or normalisation; windows isolate by example and seed; invalid coordinates do not stop latent rolling.

| Arm | m5 used for H6 | Purpose |
|---|---|---|
| KEEP | consume z5 once from m4 | native baseline |
| REPLAY | consume W sequentially from zero | sole main candidate |
| HALF | consume W sequentially from 0.5×m[-1] | decay curve, descriptive only |
| RESTORE | consume W sequentially from m[-1] | programmatic control, must reproduce KEEP; no vote |
| DROP | consume z5 once from zero | separates clearing itself from replay |

All branches start from the same z5 plus `predict_delta(m5)` to get z6; then each consumes only its own z6 and z7 once to predict z7 and z8. Never consume z5 twice; fork once only, never rebuild at H6/H7. REPLAY/HALF cannot borrow KEEP's H6+ outputs; reset-type operations change memory only, with the same residual start. RESTORE must exactly reproduce KEEP in states, deltas, predictions, valid coordinates and rejection flags under the same batch shape; any mismatch stops and preserves the scene.

Per seed record H1–H5 common prefix and H6–H8 all arms: 1,280 prefixes and 6,400 three-step suffixes (19,200 suffix-step records) total; RESTORE does not vote. Target images enter offline scoring only, true-frame readout or prediction MSE. The V7.3.0 clean A 111 summary is cited as a true-observation reference in the aggregate with the note that it used extra observations (true y1…y5), changed residual start, state input and prior history; it is not a comparison threshold or theoretical upper bound.

## 3　Lock checks and old records

`lock` verifies V7.3.0's four aggregate first SHA values and commit/manifest/protocol/decision chain, reads A checkpoint/probe digests from `summary.old_v723` and verifies the five V7.2.3 files; never open `plan.json`, sealed splits or per-question files. `diagnose` compares KEEP with V7.3.0 clean A `native_000_h1_h5` (H1–H5) and `branch_metrics["000"]` (H6–H8) — 40 blocks total: overall/slow/fast valid, hits, rejection reasons and S/O `pair_valid`/`double_count` must all match; H6/H8 also check S per-pair valid and double masks, 10 blocks total. Use old indices and old pairings; any mismatch stops.

## 4　Statistics, three-state tables and r1 pre-registered decision (preserved)

This section and the legacy r1 `decision` fields are the original rules and are **never overwritten**; see §6 for the r2 exploratory verdict.

Keep the original template readout and 0.25 m Euclidean radius (inclusive). Fixed full denominators: per seed/step/speed 128 rows and S 128 pairs; rejections remain in the denominator, separately listed, never imputed; missing groups give null MAE/P95. Save complete 3×3 three-state tables for every intervention vs KEEP and REPLAY vs DROP (single hit/valid-miss/reject; pair double-hit/double-answered-not-double/missing); double-answer requires both rows valid; reuse V7.3.1 `compare_cross`. d is all-denominator hit difference, c common-answer hit difference, conservative lower bound b=d−reference missing; every comparison requires both groups valid ≥122 and d, c, b simultaneously reaching the line. Thresholds are this round's pre-registered engineering thresholds.

- **Main vote** looks only at REPLAY minus KEEP H8 slow ball: d, c, b all ≥+13 with both groups valid ≥122; at least four of five seeds same-direction gives `replay_supported`, otherwise `unresolved`. Reverse same-line (KEEP minus REPLAY) is reported separately as `reverse_supported` harm, without changing the main direction.
- **Follow-up protection** requires the same main-supporting seed to satisfy all: H8 fast ≥−6 hits; H6 and H7 S double hits each ≥−6 pairs; H8 S double hits ≥+7 pairs; H6–H8 continuous double hits REPLAY ≥ KEEP. At least four seeds passing main and all protections allows `follow_up_reset=true`; `training_permission` is always false.
- **Replay vs clearing** additionally reports whether REPLAY minus DROP H8 slow ball reaches +7 with the same coverage rule and at least four supporting seeds: `drop_comparison_status="replay_better"`; if DROP is missing too much and fewer than four seeds are comparable, `not_comparable`; otherwise `not_supported`. HALF is descriptive only and enters no threshold.
- If any seed's true-future-frame readout (all H1–H8 256 rows valid and hit) is not fully correct, mark `readout_unresolved`, keep raw counts and forbid follow-up. Missing group counts remain in the denominator; no imputation.
- Per arm/step report slow/fast single-step direction, normalised forward stride and valid endpoint counts; H6 direction/stride start from the common predicted z5 readout. Also report H5 hit / valid-miss / reject groups' transitions to H8; m5…m7 state-difference RMS, delta differences and prediction-vs-true-encoding MSE split into raw-4/learned-12 channels. Smaller state difference does not imply better localisation; no subgroup wins.

If REPLAY fails while 111 looks clearly better, that only indicates a gap between real observations and self-generated history; 111 changes residual start, state input and prior history together, so no single factor is attributable. If REPLAY passes, recheck on an independent public domain before considering trigger timing; never select steps, seeds or readout by score.

## 5　Runner, lock chain and public regression

Add `experiments/motion_v732.py`, `experiments/motion_v732_run.py`, `tests/test_shared_visual_v732.py`, bilingual protocol pages; keep copied V7.3.1 findings pages and update the bilingual roadmap; do not modify old version code, scorer, locks or archives.

- Stages are `self-test → preflight → lock → diagnose → verify`. First two use public synthetic fixtures only and never read old archives; `lock` verifies V7.3.0/V7.2.3 digests/directories, source closure and environment, and checks the §6 blocking 000 table against the locked V7.3.0 aggregate per seed before claiming/writing (mismatch stops immediately); `diagnose` rechecks environment/old digests/protocol, claims the diagnose lock, loads five A models/probes per seed, encodes all 14 frames with fixed batch 24 (tail 16), runs prefix, five-arm suffixes, 40 KEEP blocks and 10 S-mask checks, metrics and state diagnostics; `verify` recomputes both versions solely from new aggregate raw three-state tables, valid and continuous counts, margins/hashes and lock chain via `decide`/`decide_r2`, without re-running inference or reading models/old archives.
- Formal runs use deterministic CUDA FP32, TF32/AMP off, CPU 6 threads, batch 24, tail 16; record wall time, independent validation cost, GPU peaks, environment and input digests. Each stage prints one stdout JSON with independent first SHA, exclusive locks and duplicate-claim refusal; legal abstention double-NaN stays in memory, other non-finite latents/deltas/scores/illegal coordinates stop immediately, JSON forbids NaN. Non-finite values, hash errors or behaviour mismatch stop; scientific misses archive normally.
- Implementation uses synthetic data and simulated lock chains only. There are 16 public regression tests after r2: the original 13 cover future true-frame perturbation leaving every prefix/arm prediction unchanged; m[-1] offset and double-z5 negatives; RESTORE identity and zero RESTORE-relative state diagnostics; HALF start exactly 0.5×m[-1]; DROP one update and REPLAY six updates; branch order and sample isolation; explicit non-adjacent S pairings and cross-batch pairing; tail-16 standalone reproduction; three-state missingness and legal double-NaN rolling; 122/13/7/−6 and 4/5 boundaries, readout-unresolved blocking follow-up, DROP not-comparable; old block/mask comparison, synthetic V7.3.0/V7.2.3 chain, tamper and duplicate claims; CPU/CUDA public small tests with matching discrete results/valid coordinates and bitwise same-device repeats; three new r2 tests cover §6 public blocking table, ideal-candidate mathematical reachability, r2 coverage boundaries, independent harm reporting and dual-version tamper/consistency.
- Tool disclosure: local shell (commands and file operations), Python/PyTorch (implementation, tests, self-test/preflight), git/gh (branch and PR), fish (one-shot handoff script) and read-only subagents (cross-review only, no file changes); repository NO CLAUDE rule obeyed, no Claude or Claude subagent used. Old protocols, weights and aggregates were not read during implementation. Local public small-sample CPU/CUDA preflight and the CUDA public small test were executed on RTX 5060 with deterministic FP32 and TF32/AMP off; small-sample only, not formal full diagnosis.

## 6　r2 review revision (r1 preserved)

Per `/home/link/Downloads/genesis-v732-review.md`, the protocol has `revision=r2`; the code baseline remains the same branch at `f7322b2364ffa1bf6b2acc2137e140b226d9b9ba`. Only the REPLAY vs KEEP coverage eligibility changes; forward pass, fixture, history anchors, readout, old locks, sample denominators and benefit numbers are untouched. No formal REPLAY result has been seen. All r1 counts, booleans, decisions and fields stay unchanged (legacy `decision` is r1; `decisions.r1` keeps r1), and old results are never re-judged; old failures remain structurally undecidable.

**Locked blocking table (V7.3.0 clean A branch 000 = KEEP; denominator 128; cells valid/hits, S cells pair_valid/double_count)**

|Seed|H8 slow|H8 fast|H6 S|H7 S|H8 S|
|---|---|---|---|---|---|
|1|116/38|120/27|128/66|124/16|114/8|
|2|111/58|128/53|128/83|124/62|111/32|
|3|58/8|120/69|128/55|109/30|58/8|
|4|128/104|128/81|128/114|128/85|128/59|
|5|108/16|116/51|128/65|120/40|102/10|

`lock` and `diagnose` verify this table after old aggregate checks via `verify_v730_r2_table` and stop on mismatch; the table and SHA-256 constant `8c55bf50c97081a229dc4be64ca9260f9dfbb57382663d13bf2d506f9d6d8321` are embedded in protocol, summary and manifest and rechecked by verify.

**r2 coverage and decision**: each main/protection layer requires REPLAY valid ≥122 and ≥ KEEP valid (S layers use pair_valid); KEEP has no absolute floor. H8 slow ≥13, H8 fast ≥−6, H6/H7 S ≥−6, H8 S ≥7, non-decreasing continuous double hits and same-seed main+protection ≥4/5 are unchanged; d, c and lower=d−KEEP missing remain three simultaneous conditions and the common-answer denominator is still reported; true-future readout failure still blocks follow-up; `training_permission=false`. Even if REPLAY fills every rejection, saving only those questions cannot pass main because lower fails.

**Independent harm reporting**: H8 slow reports all-denominator d≤−13 seeds and d≥13 seeds with no coverage gate, calling it net hit change only (`net_hit_change_h8_slow`). Reverse conservative harm uses the transposed three-state table `d_rev/c_rev/lower_rev` all ≥13 with no coverage filter, at least 4/5, and explicit direction `KEEP_minus_REPLAY_transposed` (`reverse_harm_*`); r1 `reverse_supported` is preserved. DROP comparison retains its original r1 rule unchanged.

**Dual versions from one table**: `decide` and `decide_r2` compute separately from the same three-state tables plus valid and continuous counts; summary stores legacy `decision` (r1), `decision_r2`, and `decisions={r1,r2}`, independently named and displayed, with r1 never overwritten. verify recomputes both versions and rechecks every comparison field, table margin, readout summary, continuous-count bounds, fixture/old/protocol/table hashes and lock chain. Coverage improvement is not dynamical improvement; conclusions apply only to the reused public fixture.

**Mathematical reachability regression (public table data, not model scores)**: for KEEP valid v and hits h, the ideal all-answered all-correct candidate's first three-state row is `[h, v−h, 128−v]` with zero other rows; `d=128−h`, `c=lower=v−h`, slow-ball conservative upper limits are 78, 53, 50, 24, 92. Tests assert r1 has only seed 4 eligible and r2 ideal candidate passes main and protection for 5/5; public self-test reports both theoretical reachable seed counts (r1=1, r2=5). Coverage also includes 121/122/123, candidate below KEEP, filling rejections only, common-answer/conservative shortfall, reverse and rejection harm, cross-seed pooling, true readout failure and dual-version decision tampering. This is arithmetic reachability only and must not be written as a model result.

**Unverified**: formal five-seed A models vs V7.3.0 clean A real 40-block/10-mask checks, full CUDA diagnostic, actual GPU peaks/timing, final r1/r2 main/protection/follow-up/replay-vs-clearing outcome and CI status (not awaited). The Dot one-shot manual is stored separately at `/home/link/genesis-motion-v732-handoff.md`.
