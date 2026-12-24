# Genesis Research Decisions

[简体中文](RESEARCH_DECISIONS.md) · **English**

[Current state](GENESIS_STATE.en.md) · [Development guide](DEVELOPMENT.en.md) · [Agent rules](AGENTS.en.md)

This page records durable decisions; experimental details remain in their protocols and findings.

| Decision | Rule | Effect |
| --- | --- | --- |
| D-01 Tool boundary | Follow NO CLAUDE: no Claude, Claude Code or indirect calls through API, subagents or CI; disclose tools per contribution rules. | Verify the actual tool before delegating; do not delegate if unclear. |
| D-02 Frozen history | Completed protocols, source, tests, weights, findings and digest chains stay read-only; deduplication is only for new versions or new shared modules. | No in-place historical refactors or report rewrites. |
| D-03 Public/private boundary | Public regressions use only public/synthetic fixtures; private papers, answers, per-question predictions, weights and credentials never enter commits, logs or CI. | Do not read private archives or start training/formal scoring without explicit authorization. |
| D-04 Determinism first | Seeds, batches, threads, CUDA settings, tensor operation order, JSON bytes and pin/lock semantics must be reproducible. | Protocol changes require a new version and fresh locks; never silently change thresholds or serialization. |
| D-05 Behavior before compression | Freeze behavior verification first; measure with a fixed tokenizer; never invent savings ratios. | New shared infrastructure needs separate design and verification, outside this navigation change. |
| D-06 V7.4.0 status | Completed; formal verdict `unresolved`, `follow_up=false`, `training_permission=false`; aggregate `4577b92e…`. | Do not start follow-up training from this result; see [V7.4.0 findings](docs/motion-v7-4-0-findings.en.md) and [protocol](docs/motion-v7-4-0.en.md). |
| D-07 V7.4.1 stage | Implementation, public regression, zero-update preflight and synthetic chain smoke complete; awaiting Astra review. Public mechanism diagnostic only, no formal run. | Shared infrastructure extraction stays deferred; discuss separately when a second protocol needs it. |
| D-08 Low-context navigation | Read current state first and load only task-relevant docs; no unnecessary full scans, historical reloads, unrelated tests or CI polling. | Keep entry files short and link details on demand. |
