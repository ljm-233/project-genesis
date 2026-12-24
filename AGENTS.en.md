# Project Genesis · Agent guide

[简体中文](AGENTS.md) · [Contributing](CONTRIBUTING.en.md) · [Review](REVIEW.en.md)

These instructions apply to this repository. Read the task, the experiment protocol on the target branch and relevant directory instructions. Follow the requested baseline and scope. Document discrepancies between the protocol and implementation, including their impact. Preserve previous results.

## Low-context navigation (read first)

- Read [GENESIS_STATE.en.md](GENESIS_STATE.en.md) first; then read [DEVELOPMENT.en.md](DEVELOPMENT.en.md), [ARCHITECTURE.en.md](ARCHITECTURE.en.md), [EXPERIMENT_INDEX.en.md](EXPERIMENT_INDEX.en.md) or [RESEARCH_DECISIONS.en.md](RESEARCH_DECISIONS.en.md) as needed.
- Open only task-relevant protocols, findings, source and tests; do not scan the whole repository, reload historical experiments, rerun unrelated tests or poll/wait for CI by default.
- Follow NO CLAUDE: no Claude, Claude Code or indirect calls through API, subagents or CI.

## Before editing

1. Check `git status --short --branch` and `git rev-parse HEAD`. Preserve unrelated changes. Fetch a missing requested commit and use a separate worktree.
2. Start general documentation and governance changes from current main. For experiments depending on unmerged work, use the specified parent commit and target its branch in the PR. Check the actual research code and report its SHA.
3. Identify the assigned role in design, implementation, review or execution. If parallel work is authorized, divide file ownership and designate one integrator. Subtasks inherit the same permissions and data boundaries.

## Changes and execution

- Default to public synthetic fixtures. Check navigation and links for documentation changes. For code, run relevant regressions. Report commands, failures, skips and unverified environments. See [Contributing](CONTRIBUTING.en.md).
- Separate implementation, self-tests, formal training, sealed scoring and publication. Implementation alone does not authorize a formal run. Access private inputs, push, publish or merge only within the authorized scope. Preserve determinism, thresholds, original weights and reports.
- Follow the versioned runbook. Pin the commit, protocol, seeds, split and scoring rules. Verify independently recorded first digests at each relevant stage. A zero-update diagnostic must never step an optimizer.
- With end-to-end authorization, continue after successful checks. Pause the affected stage on digest mismatches, leaks, baseline changes, overwrite risk or uncertain completion. Preserve evidence and inspect logs and outputs read-only before deciding how to recover. A wrapper failure does not justify repeating a split or score. Deliver negative findings normally.
- Separate observations, predictions, truth and diagnostic references. Keep future data out of autonomous forecasts and scope recall to the instance, split, scene and trajectory. Keep private exams, answers, per-item predictions, weights and credentials out of commits, log attachments and public CI.

## One handoff

Give the target branch, full SHA, files, commands, environment, checks and limitations. For local validation, supply one runbook with inputs, outputs, budget, stop conditions and permitted aggregate results. When the same authorization and runbook apply, link them and state only what changed.
