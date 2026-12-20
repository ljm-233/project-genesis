# Genesis · Observation and memory roadmap

[简体中文](genesis-memory-roadmap.md) · **English** · [Project design](vision.en.md) · [Detailed protocol in Chinese](motion-v6-series.md)

**Does a longer look improve prediction? Can a model use an earlier observation once its two most recent images no longer identify the answer?** These questions need different tests.

The [spatial world model](../experiments/shared_visual_world_model.py) processes up to 32 frames in order. Its recurrent state starts at zero on each call. A longer input is possible today. How much useful information survives that sequence remains an empirical question.

## A test that needs history

Two balls pass through the same position at the last visible instant, moving in opposite directions at 1 m/s. The camera is covered for one second. All positions below share the same vertical coordinate.

| Trial | Earlier | Last visible | Current frame | One second later |
|---|---:|---:|---|---:|
| Rightward | 19 m | 20 m | Covered | 22 m |
| Leftward | 21 m | 20 m | Covered | 18 m |

The last two images are identical. A deterministic predictor with access only to that pair can hit at most one target when the acceptance regions are disjoint. Count pairs with **both** answers correct. Check for leakage through trial identifiers, batch order, state and caches.

## Sequence of studies

**V6, supervised horizon.** Both arms observe two frames. Compare three and five supervised steps after a common one-step phase. Score stability and paired benefit separately. Dot reported 8/8 tests and a successful RTX 5060 zero-update preflight at [dc3fc508](https://github.com/ljm-233/project-genesis/commit/dc3fc508c85e15bfad055536526543f4b0cb826c). V6 has since completed. [V6.1](motion-v6-1.md) is complete. See the [V6.1.1 findings and proposed timing controls](motion-v6-1-1.md) and the [V6.2 frozen diagnostic](motion-v6-2.md). No F6 seed met the V6.2 screen. [V6.2.1](motion-v6-2-1.md) separates the residual base from the state update at the masked frame.

**V6.1, observation length.** Generate 11 frames from −5 to +5 seconds. Train F2, F4 and F6 on nested histories ending at 0 and identical targets at +1 through +5. Split whole families once before selecting suffixes. Each arm starts from scratch with the same five seeds, schedules and 2,000 updates. Use one-step supervision for 1,000 updates, then 80/5/5/5/5 percent. Input lengths differ from the start, so midpoint weights need not match. Record the additional compute. Earlier segments can overlap historical public trajectories. Report that overlap independently of within-study isolation.

F6 versus F2 is the sole primary comparison, using the V6 gates. F4 is descriptive. On this grid, the last two images already specify ideal constant motion. Any improvement could reflect extra recurrent updates. A null result cannot rule out memory.

**V6.2, use of earlier evidence.** Freeze all F6 seeds and their readouts. Use a separate public fixture with 100 opposing pairs. Compare intact state, a reset before the common two-image suffix, and a swap of paired states at that cut. Include an unobstructed reference. Replaying the donor must reproduce the state swap. A reset must yield identical paired outputs and zero double hits. Report both-answer coverage separately. A response change alone demonstrates sensitivity. Correct paired localization provides stronger evidence. The mask is unfamiliar to these models, so failure may reflect a distribution shift.

**[V7.0, retention over time](motion-v7.md).** The [V6.2.1 results](motion-v6-2-1.md#实机结果与下一步) show 380/500 F6 double hits when the gap was known externally. Train with single-mask examples and compare with ordinary training. Test gaps of 0, 1, 2, 4 and 8 frames on held-out families. Reserve 16 frames for future work. When the last visible frame is at zero, the first reappearance is at gap length plus one. Compare free prediction, masked updates and visible updates at that same target time. Include recent-only and reset controls. Keep the trajectories free of contact, including a second prediction if measuring velocity. Report pair success, coverage, position hits and complete-group errors by seed and speed. Distinguish familiar and unseen gap lengths. Similar degradation in free and masked rollouts leaves ordinary propagation error as an explanation.

**[V7.1.0, delayed state selection](motion-v7-1-0.md).** Following the [V7.0–V7.0.4 findings](motion-v7-findings.md), keep two histories through one ambiguous frame and use the next observation to choose one state. Test frozen Clear models only.

[V7.1.0 series findings](motion-v7-1-findings.md) · [V7.1.1 retrieval protocol](motion-v7-1-1.md) · [V7.1.1–V7.1.2 findings](motion-v7-1-1-findings.md)

**V7.1.1–V7.1.2, retrieval of observations.** Borrow the record separation, selective recall and isolation principles of [dsh-whale-memory](https://github.com/ljm-233/dsh-whale-memory). Keep software, chat data and assistant stores separate. Compare the latest two frames alone, empty retrieval slots, the two most recent older visible frames, and content-based retrieval of up to two older frames. Preserve time gaps. Include a recurrent-only reference. Match data, targets, retrieval budgets where applicable and paired seeds. Report prediction gains alongside latency and storage. Prefer simple lookback if it works equally well. V7.1.2 completed both experiments with 5/5 seeds supporting each; see the [aggregate findings](motion-v7-1-1-findings.md).

**[V7.1.3, memory necessity and object permanence](motion-v7-1-3.md).** Require paired trials whose recent K frames are pixel-identical, early observations differ, and correct H1/H2 targets differ by at least 4 m. Reuse the five frozen V7 Clear seeds with zero updates; K=2, 4, 6 known missing frames are rolled out autonomously without encoding gray images. R and E must have zero double hits; M6 is primary and must beat R, E and wrong-motion controls on H2. Coordinates, visit IDs, target frames and future frames never enter model inputs or retrieval ranking. See the [V7.1.3 findings](motion-v7-1-3-findings.md): clean 5/5, noise 1/5, `follow_up=false`.

**[V7.1.4, noise propagation and memory stability](motion-v7-1-4.md).** A mechanism diagnostic with the five frozen V7 Clear seeds and eight autonomous rollout steps. Experiment 1 perturbs frames 1, 3, 5, 6 or all six with one shared noise sample; experiment 2 scans last-frame noise from 0 to 0.12 with a zero-mean control; experiment 3 crosses clear/noisy visual latent with clear/noisy hidden state after the final observation update. Report learned-channel feature deviation, hidden-state deviation, coordinate error, direction, normalized stride, hits, double hits, coverage and slow/fast breakdown by seed. No new win/loss gate. See the [V7.1.4 findings](motion-v7-1-4-findings.md).

**[V7.1.5, latent-channel propagation](motion-v7-1-5.md).** Split the 16-channel visual latent into the first 4 raw pixel channels and 12 learned channels, and cross each with the 16-channel hidden state after the final update to form all eight 2^3 interventions with fixed original positive last-frame noise 0.06. Do not update the last observation again; roll out eight steps. Report propagation against the clear autonomous rollout and separately against real future encodings, cosine/inner products with the next predicted increment difference (explicitly missing on zero norm), clean autonomous-drift references, and three-factor main/interaction effects. Mixed interventions may create out-of-distribution internal states and are not a unique causal mechanism. See the [V7.1.5 findings](motion-v7-1-5-findings.md).

**[V7.1.6, robust visual prediction training](motion-v7-1-6.md).** Paired five-seed A/B training with 2,000 updates each: the first 1,000 updates are identical; in the second 1,000, arm B adds `[0,0.06)` positive noise to the last history frame exactly once per window across each adjacent pair of epochs, independently sampled per occurrence and shared within a pair, while future teacher targets stay clean. New family-isolated train/calibration/sealed-evaluation splits, one-time split locks, training freeze lock, scoring checklist, CUDA zero-update preflight and public synthetic tests. Main evaluation is clear and independent new-seed last-frame 0.06 noise, H1–H8 autonomous rollouts, with analytic/real-frame/pixel/static baselines and exploratory noise/diagonal conditions. Pre-registered gate: noisy H4/H6 double hits +5pp over A, clear H1/H4/H6 double hits within −2pp, slow/fast H4/H6 single hits within −2pp, coverage ≥95% and within −1pp; at least 4/5 seeds pass, H8 reported separately. Implementation only; no formal split or training is started pending review.

## Evidence boundaries

- Reset working memory for every trajectory. Freeze learned parameters during evaluation.
- Append only actual observations with time, visibility and provenance. Keep predictions and inferred facts separate, with links to their supporting records. New observations can correct a prediction without rewriting its history.
- Restrict candidates, indexes and caches by instance, partition, scene, trajectory and prediction time before retrieval. Exclude observations already in the input. IDs are access controls only. Return an explicit missing value when nothing qualifies.
- Inject similar observations in a different trajectory, future observations and confident wrong predictions. None may affect recall. Stop on any leak. A box-entry versus behind-the-box test needs verifiable earlier evidence and distinguishable outcomes.
- Register primary comparisons and stopping rules before evaluation. Share aggregates only. Never reuse a sealed exam to choose the next model.
