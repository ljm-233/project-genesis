# Genesis Development Guide

[简体中文](DEVELOPMENT.md) · **English**

[Current state](GENESIS_STATE.en.md) · [Architecture](ARCHITECTURE.en.md) · [Experiment index](EXPERIMENT_INDEX.en.md) · [Research decisions](RESEARCH_DECISIONS.en.md) · [Contributing](CONTRIBUTING.en.md)

## Read on demand

1. Read [GENESIS_STATE.en.md](GENESIS_STATE.en.md) first for current stage, verdicts and prohibitions; check `git status --short --branch` and `git rev-parse HEAD`.
2. Open only task-relevant docs: [ARCHITECTURE.en.md](ARCHITECTURE.en.md) for layout, [EXPERIMENT_INDEX.en.md](EXPERIMENT_INDEX.en.md) to locate an experiment, [RESEARCH_DECISIONS.en.md](RESEARCH_DECISIONS.en.md) for constraints. Open the specific protocol, findings and directly relevant source only when needed.
3. Do not scan the whole repository by default, reload historical experiments, rerun unrelated tests or poll/wait for CI; report commands actually run, results and unverified items.
4. The current Miyu session uses the installed `nano-coding` skill: map blast radius, build requested scope only, reuse existing code and stdlib, keep exact semantics; correctness comes before compression.

## Boundaries and commands

- Do not modify frozen historical protocols, source, tests, weights, CI or digest chains; do not read private archives; do not start training, formal splits or scoring without explicit authorization. Follow NO CLAUDE: no Claude/Claude Code or indirect calls.
- For documentation-only changes run:
  ```sh
  python -B -m unittest discover -s tests -p 'test_languages.py' -v
  git diff --check
  ```
- For code tasks run only relevant targeted regressions; widen only when changes cross modules or acceptance requires it. Do not run the full visual suite or formal experiments merely to "be sure".
- In handoff state branch, full commit SHA, changed files, commands/environment, passed items and unverified items; report measured Qwen Token size for navigation docs, never invented session savings ratios.
