# Genesis V7.2.4 findings (frozen aggregate)

[Roadmap](genesis-memory-roadmap.en.md) · [V7.2.4 protocol](motion-v7-2-4.en.md) · [V7.3.0 protocol](motion-v7-3-0.en.md) · [V7.2.3 findings](motion-v7-2-3-findings.en.md) · [简体中文](motion-v7-2-4-findings.md)

**Data source: aggregate records `summary.json`/`manifest.json`/`verification.json` from V7.2.4 frozen-diagnostic commit `498c0924b55624add216f4f5ed36e36956b92f7f`; first SHA-256 `5629794291770ff36f3ff9089aec95e90e347608ba784bae4bf07a5ab90770c5`, `311cc718fc8c80913a710d18686947a445f94d36d2179508021c9b414f5c4c0b`, `0805b5f19e67500d3724e21a4e95e950e4bc3d693f286a081fc10fc9cd837ac6` respectively.** This page only summarises frozen results recorded in the design; it does not read private archives, old exam sheets, per-question predictions or weights, and does not retrain, infer or rescore. Unlisted breakdowns are not invented.

## Main result

On the V7.2.4 new public fixture, clear-condition five-seed H6 double-hit totals (old aggregate reports by endpoint; fixed denominator 500 pairs per arm/endpoint):

| Arm | PP | TP | PT | TT |
|---|---:|---:|---:|---:|
| A | 304 | 419 | 253 | 487 |
| B | 101 | 346 | 133 | 421 |

- A's H6 double hits recover from native PP 304 to TP 419 and TT 487, but PT alone, which only swaps prior memory, is 253, below native PP; the recovery site needs separation and cannot be attributed vaguely to true H5 or prior state.
- B shows the same direction at lower scores: PP 101, TP 346, PT 133, TT 421; B is a cross-check and never fills a missed A gate.
- The pre-registered localisation criteria did not yield a consistent routable conclusion: the old summary decision is `unresolved`, `training_permission=false`. This round was frozen diagnosis only; A remains the research baseline and V7.2.3's verdict/thresholds stay unchanged.
- V7.2.4's TP changed both prediction base and update input; PT changed prior memory but still fed free z5 into the H6 update. PP/TP/PT/TT therefore cannot separate R (residual base), U (update input) and M (prior memory), nor show whether recovery persists to H8.

## Next V7.3.0 fork questions

V7.3.0 splits actions on the same model/trajectory into three bits—R (residual base z5/y5), U (update input z5/y5), M (pre-update memory m4/mt4)—forming eight branches, and after H6 feeds back only each branch's own predictions to check:

1. On A clear H6 S double hits, which single swap (100/010/001) gains ≥13 pairs over 000 and ≥7 over each of the other two single swaps in at least 4/5 seeds.
2. Whether 110/111 adds joint extra benefit beyond single swaps in at least 4/5 seeds; joint and single leads may coexist.
3. Whether supported recovery persists at H8 by ≥+7 pairs with fully correct true-frame readout, separating coverage sensitivity, smaller net gain and sample swaps; no automatic training permission.

## Evidence map

| Conclusion or number | Source | Verified |
|---|---|---:|
| Clear H6 A PP/TP/PT/TT=`304/419/253/487`, B=`101/346/133/421` (500 pairs per endpoint) | Frozen V7.2.4 aggregate and design record | yes |
| Original decision `unresolved`, `training_permission=false`, old label retained | Frozen `summary.json`/`verification.json` digests and design record | yes |
| First SHA-256 of `summary.json`/`manifest.json`/`verification.json` and old commit `498c092...` | Public diagnostic locks and design record | yes |
| Other conditions, R/U/M single swaps, H8 persistence and final routing | Require formal V7.3.0 diagnostic; not read here | **not verified; produced by Dot via V7.3.0 manual** |

## Current state

V7.2.4 formal results and old thresholds remain unchanged. V7.3.0 implementation, public regression and bilingual docs are complete pending Astra review; formal diagnosis runs once by Dot after review using the one-shot lock manual, with no private archive read or diagnostic started during implementation.
