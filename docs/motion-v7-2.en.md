# Genesis V7.2 · Visual noise and long autonomous rollouts

[简体中文](motion-v7-2.md) · [Roadmap](genesis-memory-roadmap.en.md)

## V7.2.0 frozen screen

V7.1.5 achieved only 22.4% paired hits on clean H8. In a separate protocol, V7.1.6 noise training improved noisy H6 from 93 to 482 pairs out of 1,500 while clean H6 fell from 836 to 301. We test input correction and feedback separately.

Start at PR #50 commit `c02fdbe60fd6971bda8966b02be25e9567ee3922`. Use the five frozen V7.0 Clear models and their original probes on the V7.1.4 public fixture. Each seed sees 300 pairs of slow and fast balls under each condition. Observe six frames one second apart, then forecast eight steps autonomously. Compare clean observations with positive noise on the last frame only (scale 0.06, seed 715, shared within pairs, original clipping and quantization). No labels, clean twins or future frames enter prediction.

| Arm | Last-frame correction | Feedback constraint |
|---|---|---|
| A | Off | Off |
| B | On | Off |
| C | Off | On |
| D | On | On |

Subtract each last image's lower median and clip to [0,1] before encoding, without requantizing. Clean images must remain identical. Reuse A for clean B and C for clean D. This heuristic assumes sparse bright objects on a dark background. For feedback, save the forecast first. After H1–H7 clip only the first four raw channels to [0,1] for both the next recurrent update and residual addition. Keep the 12 learned channels and memory unchanged. Never encode the prediction again. H1 must match exactly. Clipping may disrupt consistency across channels.

## Exploratory decisions

Count hits within 0.25 m including the boundary. A pair requires both hits. Keep rejections in denominators and withhold MAE and P95 for any incomplete group. Report H1–H8 by seed, arm and condition, including speed-specific hits and coverage, paired gains and losses, and interaction D−B−C+A. Track pre-clipping out-of-range fraction and excess RMS, plus mean per-example raw, learned and memory RMS deviations from the corresponding clean rollout. Deviations alone cannot establish success.

Relative to A, B needs at least 30 extra noisy H6 pairs, C needs 15 extra clean H8 pairs, and D needs both with at most six fewer noisy H6 pairs than B. Each arm must also protect both conditions at H1, H4, H6 and H8 versus A. Maximum losses are six pairs overall, nine hits and three valid answers per speed, each out of 300. Each arm independently needs four of five seeds to pass every check. Inspect intermediate steps and absolute performance too. No pooling the best arms across seeds.

If only B helps, vary background and noise on fresh data and measure actual post-camera mean and RMS. If C or D qualifies, replicate separately before changing training. If none qualify, investigate consistency between raw and learned channels on clean rollouts without tuning on this fixture. Results apply to this public screen only.

## Execution

Use the [single command sequence in the Chinese protocol](motion-v7-2.md#一次性交接) on a clean checkout with the independently pinned new commit in `expected`. The run includes a same-device reference check, first-step identity, repeatability, and zero-template rejection. Use deterministic CUDA FP32, six CPU threads and batches of 24. The GPU runs encoding, recurrence, decoding and deviation metrics. The CPU builds public examples and aggregates results. Six distinct paths per seed give 18,000 windows total. This screen does not certify CPU/CUDA equivalence. An archive-free CPU check is available via `python -B -m experiments.motion_v720_run self-test`.

Return only the commit, environment, exit codes, aggregate protocol and summary, and independently saved initial hashes. Preserve failures. No training, sealed exams, per-item archives, threshold changes, reruns, device fallback, overwrites or merges.
