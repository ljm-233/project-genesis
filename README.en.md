# Project Genesis · 创世计划

[简体中文](README.md) · **English**

> [!IMPORTANT]
> **Before installing or running Genesis**, read both the [AGPL-3.0 license](LICENSE) and the [NO CLAUDE policy](NO-CLAUDE.md). Follow the license when using the code. The project opposes Anthropic’s use of Genesis and its use to train Claude. Official contributors must also avoid Claude and Claude Code and [disclose AI tools](CONTRIBUTING.en.md). The policy leaves AGPL rights unchanged.

[![CPU experiments](https://github.com/ljm-233/project-genesis/actions/workflows/ci.yml/badge.svg?branch=main)](https://github.com/ljm-233/project-genesis/actions/workflows/ci.yml) [![PyTorch visual CPU](https://github.com/ljm-233/project-genesis/actions/workflows/torch-visual-cpu.yml/badge.svg?branch=main)](https://github.com/ljm-233/project-genesis/actions/workflows/torch-visual-cpu.yml)

**Can a model use what it has seen to predict what will happen before it acts?** Genesis is a small world-model research project. The eventual goal is to compare the consequences of different actions. For now, the question is simpler: can a model see two frames and predict a ball's motion accurately through step five?

[Project showcase](https://ljm-233.github.io/project-genesis/) · [Documentation center](https://ljm-233.github.io/project-genesis/docs/) · [Repository docs](https://github.com/ljm-233/project-genesis/tree/main/docs) · [Design and roadmap](docs/vision.en.md) · [License](LICENSE)

## Where the project stands

**One-step prediction passed in a controlled experiment. Five-step open-loop prediction has not passed.** The V1–V4 visual experiments use 64×64 grayscale images one second apart. The ball travels at one of two preset speeds, without external forces, collisions or action inputs. The model predicts future visual features, not ball coordinates directly. A separate coordinate readout is calibrated on independent data after the model is frozen. Formal open-loop scoring supplies only the initial two frames, not the later true frames. Analytic motion, constant-velocity extrapolation from pixels and readout from true frames are references, not model results.

The table summarizes runs or diagnostics on separate branches. These branches **are not in `main`** and have not replaced its public baseline.

| Stage | Evidence |
| --- | --- |
| [V1 · One-step training from two frames](https://github.com/ljm-233/project-genesis/pull/14) | All five seeds passed step one, at about 0.001 m mean error. Open-loop error was 0.519 m at step two and 1.889 m at step five. |
| [V2 · One step vs. equally weighted two steps](https://github.com/ljm-233/project-genesis/pull/15) | Neither A nor B passed five steps. Frozen diagnostics found that A's fast-ball forward step size shrank to 0.327 m by step five, while about 55% of B's fast balls moved only half a meter at step one. |
| [V3 · Staged supervision](https://github.com/ljm-233/project-genesis/pull/18) | With full coverage at step two, staged arm C averaged about 0.100 m error versus 0.527 m for one-step arm A. Neither C nor B met the formal criteria. C had abstentions at step five, so error on the remaining cases does not represent the full group. |
| [V4 · Three-step supervision](https://github.com/ljm-233/project-genesis/pull/20) | Neither three-step arm D nor two-step arm C met the formal criteria. D switched fast-ball speed bands less often from step two to three, but abstained more on slow balls later. Its overall step-five coverage was 95.1%. |
| [V4.1 · Readout diagnostics](https://github.com/ljm-233/project-genesis/pull/21) · [V4.2 · State diagnostics](https://github.com/ljm-233/project-genesis/pull/22) | Public clips showed that half-meter rounding can amplify late jitter without explaining all of it. On slow balls in V4.2 arm D, the original readout was within 0.25 m at step five in 99/500 open-loop cases, versus 453/500 after replacing both current features and state with true-history counterparts. The latter uses extra observations and is a diagnostic, not an open-loop score. |
| [V5 · Hidden-state consistency](https://github.com/ljm-233/project-genesis/blob/08a5506e84cef8708ca179a46fe5056f8e80de89/docs/motion-v5.md) | **Draft protocol, not locked or run.** The proposed comparison is V4 three-step arm D versus E with an additional hidden-state alignment loss during training. The design is on the V4.2 branch ([#23](https://github.com/ljm-233/project-genesis/pull/23)), not an implementation in `main`. |

These results do not demonstrate learned visual rebound, general physics or planning. Action-conditioned visual rebound, autonomous exploration, goal planning, episodic memory and an interactive observation console remain roadmap items.

## Run a public baseline first

From the repository root, run this CPU experiment with Python 3.10+. It only needs the standard library, with no dataset download or GPU. Experiment 00 gives the model **ball coordinates and actions** in a discrete grid simulator. The reference trajectories are neither visual-model results nor physical measurements.

```sh
python3 experiments/ball.py --seed 42 --lang en --output runs/readme-baseline
python3 -B -m unittest discover -s tests -p 'test_ball.py' -v
```

Open `runs/readme-baseline/trajectory.svg` for one collision trajectory and compare `baseline.json` against the [archived metrics](results/baseline.json). Across 100 seed-42 test trajectories, the action-conditioned lookup table averaged **3.5956 cells** of error at step 30. The chart is not representative of the full test set. Run `python3 -m experiments.ball_report --output runs/ball-report --lang en` to see the error distribution over 1,000 trajectories.

## Reproduce or go deeper

- **CPU neural-network lesson.** The [local and Codespaces guide](START.en.md) shows how to train and reload the coordinate MLP. It uses the lesson dependencies, not PyTorch or CUDA. Its average error at step 30 on the same test was **4.0760 cells**. The [metrics](results/first_model/metrics.json) and [weights](results/first_model/weights.npz) are public.
- **Vision and continuous physics.** The [shared visual predictor](https://github.com/ljm-233/project-genesis/blob/main/docs/shared-visual-world-model.md), [visual training entry point](https://github.com/ljm-233/project-genesis/blob/main/docs/ball-visual-training.md), [analytic wall contact](https://github.com/ljm-233/project-genesis/blob/main/docs/exact-wall-contact.md) and [rebound fixtures](https://github.com/ljm-233/project-genesis/blob/main/docs/exact-rebound-entry.md) are separate tools. Visual tests require PyTorch; [CPU CI](.github/workflows/torch-visual-cpu.yml) pins Python 3.12 and CPU-only PyTorch 2.11.0. Public DEV and synthetic preflights are not blind-test scores. The [supervised curriculum preflight](https://github.com/ljm-233/project-genesis/blob/main/docs/curriculum-preflight.md) is also not a JEPA result.
- **Formal visual runs.** See the exact experimental branches and their runbooks above. The formal CUDA runs used deterministic FP32 on an RTX 5060 Laptop GPU. Official splits, frozen weights and per-case predictions are not released with the repository. You can rerun the public code and synthetic checks, but cannot exactly reproduce historical formal scores from this repository alone. Record versions, seeds, coverage and compute alongside error.

## Learn and contribute

[Prerequisites and self-checks](https://github.com/ljm-233/project-genesis/blob/main/docs/GENESIS_PREREQUISITES.md) · [Chinese textbook (12 chapters and an appendix)](https://github.com/ljm-233/project-genesis/blob/main/docs/GENESIS_TEXTBOOK.md) · [Offline HTML (download and open locally)](docs/GENESIS_TEXTBOOK.html) · [Practice workbook (Chinese, offline HTML)](docs/GENESIS_TEXTBOOK.html#genesis-练习册--一颗球的五秒钟)

Pick a falsifiable question from the [experiment protocols](docs/experiments.en.md). State what the model can see, the physics assumptions, the controls and the failure thresholds before fixing splits and seeds. Report where the first mistake occurs, where the model abstains and the conditions under which the finding holds.

[Contributing](CONTRIBUTING.en.md) · [Agents](AGENTS.en.md) · [Review](REVIEW.en.md) · [Conduct](CODE_OF_CONDUCT.en.md) · [Licensing](COPYING.en.md)

## Open source pledge

We believe everyone should be able to explore, understand and contribute to the study of intelligence.

Project Genesis aims to make AI research accessible to anyone with an ordinary computer. We want people to explore how intelligence develops, how machines represent their surroundings and how they learn to anticipate outcomes.

We welcome individuals, researchers and companies to use, modify, share and improve this project. We hope each advance built on open work helps others make the next one.

**May knowledge flow freely, may everyone have access to AI, and may open source stay open.**

## License

Copyright © 2026 ljm-233

Project Genesis uses the [GNU Affero General Public License version 3](LICENSE), version 3 only (`AGPL-3.0-only`).

You may use, study, modify and distribute this project, including commercially. Distribute covered modifications under the same terms. If you modify the program and users interact with your version remotely over a network, prominently offer them access to its corresponding source at no charge, as described in [section 13](https://www.gnu.org/licenses/agpl-3.0.html#section13).

The [initial release at `d3ab5c6`](https://github.com/ljm-233/project-genesis/tree/d3ab5c689fd2e0ac9625bf59932fadb6d6b13614) was published under the [MIT License](https://github.com/ljm-233/project-genesis/blob/d3ab5c689fd2e0ac9625bf59932fadb6d6b13614/LICENSE). The rights granted for that release remain in effect.
