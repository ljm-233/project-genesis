# Genesis V7.2.3 findings (frozen aggregate)

[Roadmap](genesis-memory-roadmap.en.md) · [V7.2.3 protocol](motion-v7-2-3.en.md) · [V7.2.4 protocol](motion-v7-2-4.en.md) · [简体中文](motion-v7-2-3-findings.md)

**Data source: aggregate record `score/summary.json` from V7.2.3 frozen-diagnostic commit `7a98d998750e3c723926f2dfec0212d7f0f77913`, first SHA-256 anchor `bd23a0a2d8c1e47cd7dd2e090d9ca64f5552df41d099741403b121eaf211296a`; original `plan.sha256` pin `8c463e7bbfbbdb1f3f2f62a1b4c69e4f169058d932c60f2622a995a33db5b24a`, `binding.json` pin `fda504238502e09f26d0c4be56c1a86c1b84a4382f3e93620eb7562658a83a4f`.** This page only summarises the frozen aggregate and verdict recorded in the design; it does not read private archives, old exam sheets, per-question predictions or weights, and does not retrain, infer or rescore. Per-seed raw booleans, mechanism quantiles and old-warning combinations will be listed during V7.2.4's read-only aggregate extraction; this page does not invent unlisted breakdown numbers.

## Main result

Five-seed H6 double-hit totals for clear and noisy conditions (fixed denominator 1,500 pairs per cell):

| Condition | A | B | C | D |
|---|---:|---:|---:|---:|
| Clear H6 | 910 | 280 | 209 | 269 |
| Noisy H6 | 117 | 426 | 330 | 432 |

- C's primary comparison is A. The C-versus-A main gate passes in none of the five seeds (0/5): although noisy improves, clear H6 double hits fall from A's 910 to C's 209 (701 fewer pairs), so clear and noisy cannot both satisfy the pre-registered protections.
- The clean-teacher extra-attribution gate (C versus B and C versus D extra benefit) is also 0/5. `clean_teacher_benefit=false` and the original verdict remains `task_pass=false`.
- A is the clear reference; B and C/D receive pixel-identical noisy student input. C and D differ only in teacher last frame: C additionally aligns H0 learned channels to a clean teacher, D uses the same noisy teacher with the same auxiliary form; both pay the same extra EMA regularisation and encoding compute. C's clear 209 is 60 pairs below D's 269 and noisy 330 is 102 below D's 432; B's clear 280 and noisy 426 are also near D and above C. This establishes only that the clean-teacher objective did not provide extra benefit this round and that there is a clear/noisy gap against the matched noisy-teacher control; it cannot be turned into a causal claim by subtracting channels or swapping states across models.
- Boundary: D−B measures only same-view extra EMA regularisation and compute; it never substitutes for C−B or C−D. The aggregate does not establish an internal cause; it identifies the next question: why the extra clean teacher harms clear capability.

## Old warning and next localisation question

The V7.2.3 shrinkage warning compares C with A/B/D as follows: noise difference and clear signal use steps 0 and 6, real-frame readout uses the global H1/H6 summary, and localisation always uses H6 (clear and noisy H6 double hits); the trigger is `bias_reduced and (signal_shrunk or real_readout_worse or positioning_worse)`, where `positioning_worse` means either clear or noisy localisation worsens. It is a non-voting report and mixes signal and motion-localisation components, so it cannot distinguish loss of spatial representational contrast, early speed discrimination, late rollout instability or H5 true-frame recovery on its own.

V7.2.4 therefore runs one frozen diagnostic, checking signal before motion, without starting new training:

1. From the read-only old aggregate, list per seed/reference/step raw booleans, same-row values and combination counts, cross-checking `runs[].shrinkage` and the embedded checklist; do not use old verification entry points or read old exam sheets.
2. On the same 200-window public synthetic fixture compare clear, last-frame positive noise 72401 and independent replication 72402, reporting H0 spatial signal `P`, full-image signal `S`, noise difference `N`, ratios and five-way classification, avoiding mislabelling proportional scale change as relative contrast loss.
3. Use same-last-frame same-direction slow/fast pairing S (primary) and original adjacent opposite-direction pairing O (reference) to check H1–H8 speed preservation and relative-displacement separation; H0 is the same image and cannot distinguish speed, so H0 only checks spatial discrimination.
4. Use H5 PP/TP/PT/TT swaps to check true-H5 prediction base and true-H1–H4 update-state contributions, reporting S double-hit interaction and common-answer controls; all checks are limited to these frozen models and the public fixture and grant no new-training permission.

## Evidence map

| Conclusion or number | Source | Verified |
|---|---|---:|
| Clear H6 A/B/C/D=`910/280/209/269`, noisy=`117/426/330/432`, 1,500 pairs each | Frozen `score/summary.json` aggregate and design record | yes |
| C/A main gate 0/5, extra clean-teacher attribution 0/5, `task_pass=false`, `clean_teacher_benefit=false` | Frozen `summary.json` verdict and checklist | yes |
| `summary.json` first SHA-256, commit, original plan/binding pins | Design lock record and first digest | yes |
| Per-seed raw booleans, H0–H8 quantiles, H6 fast half-metre rate, shrinkage combinations | Require V7.2.4 read-only extraction; this page does not open the archive | **not recomputed here; produced by V7.2.4 `lock`/`diagnose`** |
| Internal cause of clean-teacher harm, H5 recovery site, spatial contrast or late instability | V7.2.4 not yet run; no conclusion | **not verified** |

## Current state

V7.2.3's formal result and old thresholds remain unchanged. V7.2.4 implementation, public regression and bilingual docs are complete pending Astra review; formal diagnosis is run once by Dot after review using the one-shot lock manual, with no old archive read or diagnostic started during implementation.
