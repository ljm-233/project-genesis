# Project Genesis · 创世计划

[简体中文](README.md) · **English**

[![CPU experiments](https://github.com/ljm-233/project-genesis/actions/workflows/ci.yml/badge.svg?branch=main)](https://github.com/ljm-233/project-genesis/actions/workflows/ci.yml)

**Can an agent learn the consequences of its actions by observing what happens next?**

Start with a ball approaching a wall. Give the agent two observations and a sequence of planned actions. Hide the next 30 frames and ask where the ball will go. Overlay its predictions on the simulator replay to see exactly when they diverge.

[Design and roadmap](docs/vision.en.md) · [Experiment protocols](docs/experiments.en.md) · [Baseline results](results/baseline.json) · [Open source pledge](#open-source-pledge) · [AGPL-3.0-only](LICENSE)

[Chinese textbook on visual world models (download the HTML file for offline reading)](docs/GENESIS_TEXTBOOK.html) · [Practice exercises in Chinese](docs/GENESIS_WORKBOOK.md)

## Run the experiments

[Open in GitHub Codespaces](https://codespaces.new/ljm-233/project-genesis) or clone the repository. The [Dev Container](.devcontainer/devcontainer.json) installs Python 3.12 and the CPU lesson dependencies. Once setup finishes, run `python first_model.py --lang en` in the terminal. See the [lesson](START.en.md) for local setup and Codespaces usage costs.

Run all commands from the repository root. Both scripts default to Chinese. Pass `--lang en` for English charts or console reports. The JSON keys and evaluation protocol stay the same.

### Predict a bounce with a lookup table

Experiment 00 generates trajectories, learns a motion table and evaluates predictions that feed back into the model. Python 3.10 or later is sufficient. The baseline uses the standard library and requires no dataset download or GPU.

```bash
python3 experiments/ball.py --lang en --output runs/first
python3 -m unittest discover -s tests -v
```

Open `runs/first/trajectory.svg` to compare predictions with the discrete simulator reference, not physical measurements. The chart shows the first test trajectory with a collision. The terminal and `runs/first/baseline.json` report mean errors across all test trajectories.

To see the distribution, action-blind comparison, and worst case over 1,000 test trajectories, run:

```bash
python3 -m experiments.ball_report --output runs/ball-report --lang en
```

Open `runs/ball-report/distribution.svg` or inspect `distribution.json`.

![A discrete simulator reference path compared with constant velocity and a learned motion table](results/trajectory.en.svg)

The table learns displacement from observed coordinates and handles each axis separately. This lets us check how observations, actions and evaluation steps line up. **Visual prediction has experimental tools but no published passing rebound result. Goal-directed planning, autonomous exploration and memory remain future work.**

### Train your first neural network on CPU

[Hands-on lesson](START.en.md) · [Training code](first_model.py) · [Results](results/first_model/metrics.json) · [Weights](results/first_model/weights.npz)

A multilayer perceptron (MLP) with two hidden layers learns from the same observations and actions. With seed 42, it averaged **4.0760 cells** of position error after 30 steps across 100 test trajectories. The action-conditioned table averaged **3.5956 cells**. The figure above shows the table experiment. The lesson includes instructions for replaying the MLP weights. To train from scratch with [uv](https://docs.astral.sh/uv/), run

```sh
uv run --no-project --python 3.12 --with-requirements lesson-requirements.txt python first_model.py --lang en
```

### Automated tests and training results

On pushes to `main` and pull requests, [GitHub Actions](https://github.com/ljm-233/project-genesis/actions/workflows/ci.yml) runs tests, trains the CPU model and replays its new weights. With the same seed and test-set size, CI fails if mean MLP error at any of 1, 5, 15 or 30 steps increases by more than 5% relative to the archived baseline. To run it locally, use `python scripts/check_training.py --output runs/my-check` from the repository root and choose a new or empty results directory.

Read the bilingual report under **Summary**, or download `genesis-cpu` under **Artifacts** for reports, metrics, per-epoch loss, resource measurements and weights. Downloads are retained for 7 days. Training and reloading are measured separately; process peaks are distinct from system memory snapshots, and unmeasured VRAM is not reported as zero.

### Current tools and limits

- The [bilingual showcase](https://ljm-233.github.io/project-genesis/) preserves the archived Experiment 00 errors from a discrete grid, not from physical measurements or the continuous contact solver below.
- The [zero-gravity contact solver](https://github.com/ljm-233/project-genesis/blob/main/docs/exact-wall-contact.md) and [rebound fixture generator](https://github.com/ljm-233/project-genesis/blob/main/docs/exact-rebound-entry.md) are independent finite-radius physics tools and do not replace Experiment 00 (guides in Chinese).
- The [vision training entry point](https://github.com/ljm-233/project-genesis/blob/main/docs/ball-visual-training.md) and [shared visual predictor](https://github.com/ljm-233/project-genesis/blob/main/docs/shared-visual-world-model.md) output future latent features, not calibrated ball centers. A separate coordinate readout remains to be implemented and validated publicly (shared predictor guide in Chinese).
- [Supervised curriculum and CPU/GPU preflight](https://github.com/ljm-233/project-genesis/blob/main/docs/curriculum-preflight.md) checks the interfaces of two model sizes. It is not JEPA and does not publish an exam, training result, or GPU speedup.

## Research questions

| Question | Experiment | Measure |
| --- | --- | --- |
| Can the model anticipate a bounce? | Train an action-conditioned predictor on 64×64 frames | Position errors before and after collisions at 1, 5, 15 and 30 steps |
| Does prediction improve decisions? | Compare direct control with planning from identical starting states | Goal completion, collisions and decision time |
| When is another attempt worth making? | Compare random exploration, prediction error and learning progress | Improvement in unseen scenes for a fixed interaction budget |

Our target platform for the visual experiments is a laptop with **8 GiB of VRAM and 16 GiB of RAM**. We generate data locally and plan to report resource peaks, raw results and failed configurations. Hardware targets still need validation.

## Contribute a question

- **Physics** — Start with [bounces and occlusion](docs/experiments.en.md).
- **Models** — Explore [how perception, prediction and control fit together](docs/vision.en.md).
- **Visualization** — Let a viewer switch between two action sequences from the same frame and compare the predicted paths.

Genesis is an independent project. See [research influences](docs/vision.en.md#research-influences) for the ideas we draw on and the claims we still need to test.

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
