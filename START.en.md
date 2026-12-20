# First training run · Where will the ball land?

[简体中文](START.md) · **English**

> [!IMPORTANT]
> **Before installing or running Genesis**, read both the [AGPL-3.0 license](LICENSE) and the [NO CLAUDE policy](NO-CLAUDE.md). Follow the license when using the code. The project opposes Anthropic’s use of Genesis and its use to train Claude. Official contributors must also avoid Claude and Claude Code and [disclose AI tools](CONTRIBUTING.en.md). The policy leaves AGPL rights unchanged.

[Home](README.en.md) · [Training script](first_model.py) · [Earlier runs](results/first_model/previous_runs.json) · [Replay metrics](results/first_model/metrics.json) · [Loss by epoch](results/first_model/loss.csv) · [Saved weights](results/first_model/weights.npz)

Push a ball to the right. How many cells will it move? What if it is already next to a wall? In this lesson a small multilayer perceptron (MLP) learns displacement from coordinates and actions. The simulator generates data locally and the experiment runs on CPU.

## Run it

Use `--lang en` for an English console report. The default is `--lang zh`. Language selection leaves the data, metrics and weight format unchanged.

### In your browser

[Create a Codespace](https://codespaces.new/ljm-233/project-genesis) and select the smallest available CPU machine. After setup, open a terminal at the repository root. The first command tests the archived model. The second trains a new one.

```sh
python first_model.py --lang en --weights results/first_model/weights.npz --output runs/replay
python first_model.py --lang en
```

Codespaces uses [compute and storage allowances](https://docs.github.com/en/billing/concepts/product-billing/github-codespaces). Check your quota and budget before creating one. Stop the Codespace when you finish. Storage still counts while stopped. Save your work before deleting the Codespace.

### On your computer

From the repository root, run this command with [uv](https://docs.astral.sh/uv/) to prepare Python 3.12 and the dependencies.

```sh
uv run --no-project --python 3.12 --with-requirements lesson-requirements.txt python first_model.py --lang en
```

In an existing Python 3.12 virtual environment, you can instead run `python3 -m pip install -r lesson-requirements.txt` followed by `python3 first_model.py --lang en`. The script saves metrics, loss by epoch and weights to `runs/first_model/`. Reusing the directory overwrites files with the same names.

To try the saved network, run the following command. It requires only NumPy. The script loads the weights, rebuilds the baseline table from simulated data and tests both on the same trajectories.

```sh
uv run --no-project --python 3.12 --with numpy==2.3.5 python first_model.py --lang en --weights results/first_model/weights.npz --output runs/replay
```

Compare `runs/replay/evaluation.json` with the matching fields in the [archived report](results/first_model/metrics.json). The weight file contains numeric arrays for layer weights, biases and class labels. Loading disables pickle.

### Verify newly saved weights

With the lesson dependencies installed, run `python scripts/check_training.py` from the repository root. It trains once, then loads the new weights in a separate Python process and compares mean errors on the same test set at steps 1, 5, 15 and 30. Invalid or mismatched errors fail the check. Read the results in `runs/ci/summary.md`.

### Optional: PyTorch preflight

The default dev container and `lesson-requirements.txt` install only the
coordinate lesson dependencies, not PyTorch. In a separate Python 3.12
virtual environment, install the CPU build used by the dedicated CI and
run the curriculum benchmark's dry-run entry point (no training):

```sh
python -m pip install --only-binary=:all: --index-url https://download.pytorch.org/whl/cpu torch==2.11.0
python -m experiments.curriculum_benchmark cpu1
```

For CUDA environments, select a compatible build using the
[official PyTorch instructions](https://pytorch.org/get-started/locally/).
The Arch CI job is a rolling userspace compatibility check, not a locked
reproduction environment; it records the image digest and package
versions. The dedicated PyTorch CI uses the CPU build, not a CUDA runner.

## Follow one example through the code

1. Find `axis_step` and `episode` in [experiments/ball.py](experiments/ball.py). The simulator keeps track of velocity. The model observes only the displacement between adjacent positions.
2. Open `features` in [first_model.py](first_model.py). The inputs are normalized position, recent displacement and the next action. Both axes share the network. Each output is one of seven displacements from −3 to 3.
3. Inspect `training_data`. Each of the 256 trajectories has 64 actions. The first produces the second observation, leaving 63 transitions. Splitting the axes gives 256 × 63 × 2 = 32,256 training samples.
4. In `evaluate`, the model sees two true positions and feeds its predictions back in for 30 steps. At each reporting horizon, the script computes the Euclidean position error and averages it over 100 independent test trajectories.

## Recorded CPU runs

The rerun used Python 3.12.14 and [pinned dependencies](lesson-requirements.txt). The MLP has two 32-unit ReLU hidden layers. It uses Adam, a batch size of 256, an initial learning rate of 0.005 and seed 42. Timing covers the single-threaded `fit` call only. Startup, data generation and evaluation are excluded. Times and numeric results may vary by machine.

| Run | Epoch limit | Epochs | Fit time (s) | Step 1 | Step 5 | Step 15 | Step 30 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Reached limit before convergence | 60 | 60 | 5.02 | 0.0700 | 0.6039 | 2.5503 | 5.7999 |
| Higher epoch limit | 150 | 69 | 5.45 | 0.1161 | 0.7994 | 2.3482 | 4.0760 |
| Rerun with exported weights | 150 | 69 | 5.66 | 0.1161 | 0.7994 | 2.3482 | 4.0760 |
| [Experiment 00 action-conditioned table](results/baseline.json) | — | — | — | 0.0100 | 0.4043 | 1.9072 | 3.5956 |

Errors are in grid cells. Lower is better. The first two records came from terminal output. Only the third run saved weights and a loss curve. All three used the same seed, so they tell us nothing about variation across seeds.

**Look at the two ends of the table.** At epoch 69 the one-step prediction was worse than at epoch 60, yet the 30-step prediction was better. A one-step metric alone would have missed that change. The motion table still leads on this discrete task. These runs measure coordinate prediction only. They do not test image encoders, JEPA or GPU memory use.

## Try three comparisons

Run these commands in your prepared environment. Each uses a separate output directory.

```sh
python3 first_model.py --lang en --max-iter 60 --output runs/limit60
python3 first_model.py --lang en --max-iter 150 --output runs/limit150
python3 first_model.py --lang en --seed 7 --output runs/seed7
```

- **Epoch limit** — The 60-epoch run may issue a convergence warning. Compare short and long horizons.
- **Random seed** — Changing the seed changes the data and network initialization. Use each run's own table as its baseline.
- **Action information** — Replace the third column, `action`, in `features` with `np.zeros_like(action)`. Retrain in a new directory and compare errors at steps 1 and 30. The baseline table still receives actions.

Why might displacement across a bounce differ from the current velocity? How would you test whether one more observation helps?
