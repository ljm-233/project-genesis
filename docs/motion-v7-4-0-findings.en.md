# Genesis V7.4.0 findings · formal result of tail-three-step gradients

[Roadmap](genesis-memory-roadmap.en.md) · [V7.4.0 protocol](motion-v7-4-0.en.md) · [V7.4.1 protocol](motion-v7-4-1.en.md) · [简体中文](motion-v7-4-0-findings.md)

**Status: the formal V7.4.0 verdict is frozen: `unresolved`, `follow_up=false`, `training_permission=false`.** The original aggregate `summary.json` SHA-256 was provided by the maintainer as `4577b92eadbefa2dcff2cef18610c2ade3cb21f9620c7fcc95526e437dad6ea1`; the V7.4.1 implementation, public tests and public preflight did not open that private archive, did not rerun V7.4.0 scoring and read no per-question predictions. The formal verdict is anchored to those aggregate bytes; V7.4.1 changes none of V7.4.0's locks, thresholds or conclusions.

## 1　Formal result summary

- Clear H6–H8 continuous S double hits (1,500 pairs per arm): A=210, B=323, C=241. B exceeds C by 82 pairs, with seed 4 contributing 68.
- B vs A passes the gain line on 3/5 seeds, but no seed passes both main and protection; the total verdict therefore remains `unresolved` with `follow_up=false`.
- This result only concerns the frozen public synthetic mechanism and pre-registered rules; it is not a significance claim, a training-failure cause, or a generalisation claim to other dynamics.

## 2　Implication for V7.4.1

V7.4.1 asks only a mechanism diagnostic: on B's clear autonomous rollout, before H8 is generated, can a fixed low-capacity probe recover the correct eight-class velocity from the hidden state on rows where H8 localization fails? It adds true-history probe transfer, step-motion cross tables, time/dispersion reads and gradient-conflict diagnostics. New probes are supervised, separately named and never fed to the model; V7.4.1 starts no formal diagnostic, training or merge and awaits Astra review.

**Unverified/boundary**: this page records only the formal aggregate facts stated in the design and the maintainer-provided aggregate SHA-256; this round read no private weights, per-question files or old archive, so no unprovided per-seed table or extra statistic is invented here.
