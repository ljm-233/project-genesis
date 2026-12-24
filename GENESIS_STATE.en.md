# Genesis Current State

[简体中文](GENESIS_STATE.md) · **English**

[Development guide](DEVELOPMENT.en.md) · [Architecture](ARCHITECTURE.en.md) · [Experiment index](EXPERIMENT_INDEX.en.md) · [Research decisions](RESEARCH_DECISIONS.en.md) · [Agent rules](AGENTS.en.md)

Last updated: 2026-12-24. This page holds current state only; historical details live in the linked protocols and roadmap.

## Current verdicts

- V7.4.0: completed; formal verdict `unresolved`, `follow_up=false`, `training_permission=false`; aggregate SHA-256 `4577b92e…`. See [V7.4.0 findings](docs/motion-v7-4-0-findings.en.md), [V7.4.0 protocol](docs/motion-v7-4-0.en.md) and [memory roadmap](docs/genesis-memory-roadmap.en.md).
- V7.4.1: protocol implementation, public regression, bilingual docs, CPU/CUDA zero-update preflight and synthetic chain smoke are complete and awaiting Astra review; no formal diagnostic, training, scoring or merge has run. See [V7.4.1 protocol](docs/motion-v7-4-1.en.md); shared infrastructure is deferred.
- V7.3.x and earlier: source, tests, protocols and findings are frozen historical versions; open only the files a task actually needs, without in-place deduplication or rewrites.

## Reading order

1. Read this page and [DEVELOPMENT.en.md](DEVELOPMENT.en.md) first to confirm scope, baseline and prohibitions.
2. Read [ARCHITECTURE.en.md](ARCHITECTURE.en.md), [EXPERIMENT_INDEX.en.md](EXPERIMENT_INDEX.en.md) or [RESEARCH_DECISIONS.en.md](RESEARCH_DECISIONS.en.md) as needed.
3. Open only task-relevant protocols, findings, source or tests; do not scan the whole repository, reload historical experiments or run unrelated tests by default.
