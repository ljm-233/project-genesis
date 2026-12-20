# Genesis V7.3.3 findings · H5 adaptive memory reconstruction

[Roadmap](genesis-memory-roadmap.en.md) · [V7.3.3 protocol](motion-v7-3-3.en.md) · [V7.3.2 findings](motion-v7-3-2-findings.en.md) · [简体中文](motion-v7-3-3-findings.md)

**Status: frozen aggregate findings archived; main 1/5, main plus protection 0/5, final `unresolved`, `follow_up=false`, `training_permission=false`; routing paused.** Numbers on this page come from the user-transferred execution report and the frozen aggregate; no per-question rows, sealed splits or old weights were read and no inference was rerun. Aggregate `summary(20261220-184423).json` first SHA-256 is `2618a5ae02e127507951b2f9e872e876d5f5c936bc1d35701e3fb5cb5536f5aa`; verification `verification(2).json` SHA-256 is `3c51a6515000f233f609c8f3a4bb1fb150dcb3acaadab88d1a4c3af82f35a099`, recording `verified=true`, `summary_pin` matching the aggregate, zero optimizer updates, no repeated inference and old-archive reads 0. Commit `8672d7c035212e5dfc7b39b2d276cfd3ef7ee6e7`, base `dacf7f8edb6846913206e33570009d6ed6a49b01`; protocol pin `90789d0a05b9da41c8c6f1a34760cbe37d515011102288ffd9ca1279fc894c1d`, calibration pin `51fa94a9cf41ba6f9b268cf1a42f17479a8a335247fcba0c1d77d7fbd26c2fbd`, action pin `1d3e2641ade8395cab4feabe0711981ad428cb431d59da65e0508de9b3536870`, manifest pin `cfd1e9dcf6d8faa27335f4aaade4a348a3d5649dc1f2ab49f970fff1a273a14e`.

## 1　Setup and question

After the camera closes at t=0, the model shares six clean observations and a five-step autonomous prefix; after H5 is generated and before consuming z5, it chooses KEEP/HALF/REPLAY using only six own signals. RESTORE reproduces KEEP bit-for-bit as a non-voting control; the fixed decision governs H6–H8. Five seeds use frozen clean A, the original readout and zero optimizer updates; CAL has 256 supervised calibration rows, EVAL 256 rows use history-only decisions before branches. CAL/EVAL have 128 pairs each, 32 pairs per direction and explicit translation-class isolation. All five seeds have 2048/2048 valid and hit true-frame readout in both CAL and EVAL, `readout_unresolved=false`; action replay, RESTORE and independent suffix checks pass (`action_replayed=true`, `restore_equal_keep=true`, `restore_max_abs=0.0`, `independent_suffix_equal=true`).

## 2　Per-seed H8 main table (denominator 256)

|Seed|F arm|F hits/valid|AUTO hits/valid|O|G|AUTO−F|Main d/c/lower/upper|Main pass|Protection all|Safety 1/2|
|---|---|---|---|---|---|---|---|---|---|---|
|1|REPLAY|104 / 228|84 / 225|114|10|-20|-20/-18/-48/11|No|No|No/No|
|2|REPLAY|137 / 250|145 / 250|163|26|+8|8/8/2/14|Yes|No|Yes/Yes|
|3|REPLAY|90 / 218|88 / 218|100|10|-2|-2/-2/-40/36|No|Yes|No/Yes|
|4|REPLAY|188 / 256|190 / 256|215|27|+2|2/2/2/2|No|No|Yes/Yes|
|5|REPLAY|111 / 237|100 / 237|122|11|-11|-11/-11/-30/8|No|No|No/Yes|

All five best fixed arms are REPLAY; H8 totals are F=`630/1280`, AUTO=`607/1280` (23 fewer). Every seed has `G≥5` (10/26/10/27/11), `headroom_ok=true`, `insufficient_headroom=false`. Only seed 3 passes full protection, but seed 3 fails main; the sole main-passing seed 2 fails protection and has `d=8,c=8,lower=2,upper=14` with `coverage_sensitive=true`, so same-seed main plus protection is 0/5.

## 3　Risk, loss source and safety

- **AUTO action counts**: seeds 1–5 REPLAY/KEEP/HALF are 147/56/53, 185/70/1, 244/12/0, 105/136/15, 181/68/7.
- **AUTO H8 hit masks** (0=all miss, 7=all hit): seed 1=`142/1/5/4/31/0/28/45`, seed 2=`93/9/0/17/18/0/19/100`, seed 3=`156/4/0/6/23/0/10/57`, seed 4=`41/19/3/5/13/0/28/147`, seed 5=`134/3/2/6/20/1/31/59`.
- **Slow-ball loss source**: KEEP-hit/REPLAY-miss totals and AUTO-kept counts are 5/0, 21/17, 8/0, 24/24 and 9/4 for seeds 1–5. Reverse REPLAY-hit/KEEP-miss totals and preserved gains are 41/29, 20/11, 15/15, 21/2 and 38/34.
- **Safety indicators**: seeds 2/4/5 satisfy both; seed 1 fails both; seed 3 only passes safety 2. `claim_seeds=[]`, `reduced_harm_and_net_utility=false`.
- **Harm flags**: `h8_loss_ge7_seeds=[1,5]` (≥7 hits net loss in any speed group vs REPLAY); `fixed_better_seeds=[1,5]`, only 2/5 so `fixed_better=false`.
- **H5 common-prefix hits**: seeds 1–5 are 184/224/207/246/204 (all 256 valid; slow 82/103/85/122/104, fast 102/121/122/124/100).

## 4　Final verdict and boundary

`decision_label="unresolved"`: `utility_supported=false` (main 1/5), `follow_up=false` (same-seed main+protection 0/5), `reduced_harm_and_net_utility=false`, `fixed_better=false`, `insufficient_headroom=false`, `readout_unresolved=false`, `training_permission=false`, `next_step="unresolved"`.

Conclusion: under frozen clean A, the public fixture and pre-registered thresholds, the H5 six-dimensional neighbour router did not beat the best fixed strategy REPLAY and did not pass protection on the same seed; all five best fixed arms are REPLAY, AUTO has 23 fewer H8 hits overall, and seeds 1/5 show ≥7-hit net loss in a speed group. This round does not treat single main-passing seed 2 as actionable, does not lower thresholds, retrain or switch to adaptive timing; V7.4.0 instead retrains three arms from scratch and does not reuse this router table or old scores.
