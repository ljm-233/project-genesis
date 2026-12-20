# Genesis V7.3.2 findings · Can replaying predictions restore motion without new observations?

[Roadmap](genesis-memory-roadmap.en.md) · [V7.3.2 protocol](motion-v7-3-2.en.md) · [V7.3.1 findings](motion-v7-3-1-findings.en.md) · [简体中文](motion-v7-3-2-findings.md)

**Status: frozen aggregate findings archived; both r1 and r2 verdicts did not pass, `training_permission=false`; no re-evaluation, training or merge is started.** This page restates only locked aggregate numbers; it did not read sealed splits, per-question predictions or `plan.json`, and did not rerun inference. Aggregate `summary(20261220-171207).json` has first SHA-256 `6727d00c9f218c3317839a2c3e3ad713ed4a5e2ff5a2223037ea09704e7c158c`, `verification(1).json` has `3d88a329b5790fe244f454813703bbb10bcfa95cf96bef2df16abe722e06d904`, and the verified commit is `dacf7f8edb6846913206e33570009d6ed6a49b01`; `verification.json` records `verified=true`, `optimizer_updates=0`, `inference_repeated=false`, `old_archive_reads=0`. Protocol pin is `44762d429e4881cc4be362b2e32f9fad2e9f89256274d0abc8cb6ec34810522f`, manifest pin `f675233380a227deee0e86146173a672382c106ec243b16ed6d903ac15243a24`.

## 1　Question and fixed setup

The camera closes at t=0 and the model autonomously rolls out five steps. Among the last six moments only y0 is a real observation; the others are model-generated 16-channel predicted latents. Fixed buffer W=[y0,z1,z2,z3,z4,z5] stays unchanged, and KEEP/REPLAY/HALF/RESTORE/DROP fork exactly once at m5; RESTORE reproduces KEEP bit-for-bit and does not vote; HALF is descriptive; DROP is a control. Frozen V7.2.3 clean A seeds 1–5 and the original template readout are used with zero optimizer updates and zero recalibration; formal settings are CUDA FP32, TF32/AMP off, CPU 6 threads, batch 24 (tail 16).

The public fixture reuses V7.3.0's 256 fourteen-frame trajectories, 128 S pairs and 128 O pairs; this is same-domain exploration, not independent generalisation. Per seed, common H1–H5 prefix plus five-arm H6–H8 yields 1,280 prefixes and 6,400 three-step suffixes (19,200 suffix-step records). All five seeds pass the V7.3.0 clean A 40 KEEP-block and 10 S-mask checks; `checks.restore_equal_keep=true` and `restore_max_abs=0.0`, `prefix_complete=true`. True-frame readout is 2048/2048 valid and hit for every seed and split, `readout_unresolved=false`.

## 2　Per-seed H8 main table (denominator 256; slow/fast 128 each)

|Seed|KEEP slow/fast/all (valid)|REPLAY slow/fast/all (valid)|HALF slow/fast/all|F arm/hits|KEEP∪REPLAY|Lower headroom|
|---|---|---|---|---|---|---|
|1|38 / 27 / 65 (236)|72 / 45 / 117 (246)|64 / 44 / 108|REPLAY / 117|132|15|
|2|58 / 53 / 111 (239)|56 / 82 / 138 (246)|52 / 73 / 125|REPLAY / 138|162|24|
|3|8 / 69 / 77 (178)|28 / 75 / 103 (234)|21 / 73 / 94|REPLAY / 103|113|10|
|4|104 / 81 / 185 (256)|90 / 100 / 190 (256)|104 / 92 / 196|HALF / 196|218|22|
|5|16 / 51 / 67 (224)|60 / 58 / 118 (236)|46 / 55 / 101|REPLAY / 118|120|2|

Lower headroom is the KEEP∪REPLAY union margin over F. Seed 5 has only 2, so the three-arm ceiling has little room and HALF may add unique hits; the old table cannot bound the fifth seed's three-arm ceiling.

## 3　r1 and r2 verdicts (same aggregate, separately preserved)

- **r1 (original rules)**: `decision_label="unresolved"`, `replay_supported=false`, `reverse_supported=false`, `main_support_seeds=[]`, `reverse_support_seeds=[4]`, `follow_up_reset=false`, `drop_comparison_status="not_comparable"` (only seed 1 comparable, seed 1 supporting), `next_step="inspect_coverage_direction_and_gap"`. Main required REPLAY minus KEEP H8 slow d, c and conservative lower all at least +13 with both groups valid ≥122; seeds 1/3/5 had KEEP valid below 122, seed 2 failed direction and amplitude, seed 4 had negative direction. All r1 fields are preserved verbatim.
- **r2 (review revision, r1 never overwritten)**: `decision_label="unresolved_r2"`, `replay_supported=false`, `main_support_seeds=[1]`, `reverse_harm_supported=false`, `reverse_harm_seeds=[4]`, `follow_up_reset=false`, `drop_comparison_status="not_comparable"`, `next_step="inspect_coverage_direction_and_gap_r2"`. r2 changes only per-layer REPLAY vs KEEP coverage eligibility to REPLAY valid ≥122 and ≥ KEEP valid; thresholds, direction, denominators and all r1 fields remain.

|Seed|H8 slow REPLAY−KEEP d/c/lower/upper|Valid REPLAY/KEEP|r1 coverage|r2 slow coverage/main pass|r2 H8_S layer pass|r2 full protection pass|
|---|---|---|---|---|---|---|
|1|34 / 32 / 22 / 38|124 / 116|No (KEEP<122)|Yes / Yes|No (REPLAY 120 < 122)|No|
|2|-2 / -8 / -19 / 8|118 / 111|No|No / No|No|No|
|3|20 / 2 / -50 / 38|110 / 58|No|No / No|No|No|
|4|-14 / -14 / -14 / -14|128 / 128|Yes|Yes / No (direction)|No (lower 5 < 7)|No|
|5|44 / 32 / 24 / 52|120 / 108|No|No / No|No|No|

r2 `H8_fast` passes seeds 1/2/3/4 and fails seed 5 on coverage; `H6_S` passes all five; `H7_S` passes all five (seed 5 pair_valid 122 ≥122 and candidate ≥ KEEP). Full protection requires every layer, so every seed fails on `H8_S` or `H8_fast` and `followup_seeds=[]`.

## 4　Harm, coverage and failure reasons

- **Net hit change (all denominator, no coverage filter; net change only)**: H8 slow d≤−13 seeds are `[4]` (1 seed); d≥+13 seeds are `[1, 3, 5]` (3 seeds); `coverage_filtered=false`. Seeds 3 and 5 have positive d while r2 coverage still fails; this is not a causal harm claim.
- **Mixed direction**: slow-ball signs are seeds 1:+, 2:−, 3:+, 4:−, 5:+; `direction_mixed=true`. Amplitude shortfalls are seed 2 (32), seed 3 (63), seed 4 (27); seed 5 has enough amplitude but insufficient coverage.
- **Reverse conservative harm (transposed table, no coverage gate)**: seed 4 has `d_rev/c_rev/lower_rev=14/14/14` ≥13, so `reverse_harm_seeds=[4]`, but only 1/5 gives `reverse_harm_supported=false`. r1 `reverse_supported` stays false; seed 4 appears only in r1 `reverse_support_seeds`.
- **r2 coverage failures**: seed 1 fails `H8_S`; seed 2 fails `H8_slow` and `H8_S`; seed 3 fails `H8_slow` and `H8_S`; seed 5 fails `H8_slow`, `H8_fast` and `H8_S`. `direction_mixed=true`, `readout_unresolved_seeds=[]`.
- **DROP comparison**: `drop_comparison_status="not_comparable"`, only seed `[1]` comparable (supporting `[1]`); other seeds have too many DROP rejections, never imputed or treated as inactive.
- **Continuous double hits (S pairs, H6–H8)**: per-seed REPLAY/KEEP/HALF are 17/4/11, 20/12/18, 6/0/2, 61/45/62, 13/6/10. REPLAY is not below KEEP in any seed, but this is descriptive and changes no main/protection vote.
- **V7.3.0 111 reference**: 111 uses extra true observations y1…y5; slow-ball H8 is 330/640 across seeds while 000 is 224/521. They start five moments apart and 111 also changes residual start, state input and prior history, so it is not a gate, theoretical upper bound or single-factor attribution.

## 5　Public theoretical reachability and interpretation boundary

V7.3.2 r2's mathematical reachability regression is not a model score: for an ideal all-answered all-correct candidate, r1 has only seed 4 coverage-eligible (1/5) while r2 has all five (5/5), with slow-ball conservative upper limits 78, 53, 50, 24, 92. It shows the public rules are reachable, not what the model would score.

Three conclusions follow from the frozen aggregate. First, REPLAY is not a consistent improvement: slow-ball direction is mixed across seeds, and seed 4 has a 14-hit net loss meeting the reverse conservative line. Second, the r2 per-layer coverage rule expands main-vote candidates from zero to one (seed 1), but seed 1 still lacks H8 S pair double-answer/hit coverage, so same-seed protection cannot hold. Third, neither old nor new evidence supports retraining or a training permission. Conclusions are limited to frozen clean A, the public constant-velocity fixture and pre-registered thresholds; they do not generalise to a universal memory controller, and V7.3.3 exploration is not a re-judgment of this round.
