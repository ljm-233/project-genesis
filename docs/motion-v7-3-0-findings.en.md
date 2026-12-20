# Genesis V7.3.0 findings (frozen aggregate)

[Roadmap](genesis-memory-roadmap.en.md) · [V7.3.0 protocol](motion-v7-3-0.en.md) · [V7.3.1 protocol](motion-v7-3-1.en.md) · [简体中文](motion-v7-3-0-findings.md)

**Data source: the design/protocol record of V7.3.0 frozen-diagnostic commit `323044805342856d046ae4749f13c9171ae91d8d` aggregates/verdict, and the following independent first SHA-256 values written as code constants: protocol `0d752b1ab4504d3d4e4e109dad435f4d290e714d81f5a5f6b4525ade894b311f`, summary `c15d14f545d32b794f43f90c1afda7f6348f65ec09171d676b6fbf97e8264d4f`, manifest `abe13dc1f442c713d55ead66f7113d0817f164c9e1eeeb49c247099cf4c2fbc1`, verification `bbeca076124ceb03106b4fbacc813bfe94b78f957910251d1e8f1a4d4bd1ec71`.** This page only summarises frozen aggregates and verdicts recorded in the design; it does not read local archives, old exam sheets, per-question predictions or weights, and does not retrain, infer or rescore. Unlisted breakdowns are not invented.

## Main result

- V7.3.0 retained the joint-path verdict `joint_only`: RU (`RU_extra`) had 4/5 seed support at H6, while H8 had only 2 supporting seeds, below the 4/5 persistence threshold.
- On clean A, native six-frame slow-ball third step is 602/640; after 111 consuming eleven frames it is 330/640. The prediction starts are five seconds apart, so the raw difference 272 cannot be attributed directly to memory length.
- 111 consumed old true H1–H5 frames and is not an autonomous old-H8 score; the two scores must not be mixed, and no claim of hidden-state saturation, universally optimal length or occlusion memory follows.

## Next V7.3.1 question

V7.3.1 uses only V7.2.3 frozen clean A seeds 1–5 and the original readout, with zero updates. A unified timeline compares the most recent six frames L6 with eleven consecutive frames L11, both with prediction starts explicitly on the last true observation; RESET (real first-five updates then clear then last six frames, must equal L6 bit-for-bit, no vote) and HALF (one 0.5 decay, descriptive only) are added. The old-domain bridge only checks X/Z's 30 blocks and Z's H6/H8 S masks, then computes Y for the `X−Z=(X−Y)+(Y−Z)` accounting decomposition; old domain never votes. The new-domain pre-registered main hypothesis is third-step slow ball L6 > L11 (both groups valid ≥122/128, d/c/lower ≥13, at least 4/5 seeds); reverse is counter-evidence only. Protections passing sets `follow_up_reset=true` and only recommends next-round research on update strategies without truth feed.

## Evidence map

| Conclusion or number | Source | Verified |
|---|---|---:|
| V7.3.0 verdict `joint_only`; RU H6 support 4/5; H8 supporting seeds 2 | design record (locked aggregate not read here) | stated in design, not independently checked against archive |
| Clean A native six-frame slow-ball third step 602/640; 111 eleven-frame slow-ball third step 330/640; raw difference 272 not directly attributable | design record (locked aggregate not read here) | stated in design, not independently checked against archive |
| V7.3.0 four-file first SHA-256 and commit `3230448…` | design record and protocol/code constants | yes (constants match, archive not read) |
| V7.3.1 L6/L11/RESET/HALF new-domain results, real old-bridge checks, main verdict and follow-up reset | require formal V7.3.1 diagnostic; not read here | **not verified; produced by Dot via V7.3.1 manual** |

## Current state

V7.3.0 formal results and old thresholds remain unchanged. V7.3.1 implementation, public regression and bilingual docs are complete pending Astra review; formal diagnosis runs once by Dot after review using the one-shot lock manual, with no old-archive read or diagnostic started during implementation.
