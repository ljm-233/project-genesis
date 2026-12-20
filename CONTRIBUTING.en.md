# Contributing to Project Genesis

[简体中文](CONTRIBUTING.md) · [Conduct](CODE_OF_CONDUCT.en.md) · [Review](REVIEW.en.md) · [Agents](AGENTS.en.md) · [Licensing](COPYING.en.md)

We welcome small failing examples, replications, negative findings, patches, translations and textbook corrections. Documentation needs no GPU. A reproducible experiment is worth submitting even when its hypothesis fails.

## AI disclosure

The official repository rejects contributions generated wholly or partly by Claude, including code, tests, documentation and translations. This applies even after human editing or rewriting by another tool. See the [agent guide](AGENTS.en.md) and [project statement](NO-CLAUDE.md).

For each contribution, list the AI tools, known models and their roles, including subagents, in the PR description or the commit message for direct commits. If none were used, write “No AI used.”

> AI tools: Codex wrote tests. I verified the results manually.

Supply missing disclosures before merging. Disclosure does not waive the restriction.

## Start from the right version

Use current main for general fixes. Research branches may depend on an open parent PR. Verify the requested full SHA before creating a separate worktree at that commit. This example is for general documentation. Adjust the branch name and path.

```sh
git fetch origin main
git worktree add -b docs/example ../genesis-example origin/main
cd ../genesis-example
git rev-parse HEAD
git status --short --branch
```

## Validate the change

Run from the repository root. For documentation run the first and last commands. For code add focused regressions and the applicable full suite. See the [CPU workflow](.github/workflows/ci.yml), [requirements](lesson-requirements.txt) and [visual PyTorch workflow](.github/workflows/torch-visual-cpu.yml).

```sh
python -B -m unittest discover -s tests -p 'test_languages.py' -v
python -B -m unittest discover -s tests -v
git diff --check HEAD
```

Public tests may train small fixtures in temporary directories. Inspect skipped tests and identify missing dependencies. Formal runs require their own authorization and versioned runbook. Keep outputs outside the checkout.

## Make the research reproducible

- Define the question, visible inputs, units, time origin, controls, data isolation, seeds, budget and pass criteria before running. Distinguish exploration from formal decisions. See [experiment protocols](docs/experiments.en.md).
- Cover new behavior with a minimal regression. Report each seed, valid counts and full denominators. Identify incomparable pairs. Version changes to a locked protocol and preserve earlier conclusions and limitations.
- Inspect `git diff --cached` and `git status --short`. Submit public material only. Remove personal paths, credentials, private data and per-item records from reports. Document third-party sources, modifications and licensing.
- Give each PR one primary purpose. Include parent branch, baseline SHA, reproduction commands, results and remaining gaps. Check bilingual navigation. Distinguish implementation, review, hardware validation, experimental success and merge status.

## Visual CI

The PyTorch CPU check runs on PRs targeting any branch, including stacked experiments. With the CPU wheel specified in the workflow, run `OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 python -B -m scripts.visual_ci` from the root. Shared visual, training CLI and curriculum suites must run at least 10, 4 and 17 tests respectively. A short count, skip or failure fails the check. The Actions summary lists counts and timing per suite. See the log for individual cases. The general CPU workflow allows skips when PyTorch is absent, so its result alone cannot confirm visual coverage.
