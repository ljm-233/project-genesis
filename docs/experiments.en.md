# From trajectory baselines to visual prediction

[简体中文](experiments.md) · **English**

[Home](../README.en.md) · [Design and roadmap](vision.en.md)

## Experiment 00 · Do actions improve rollout accuracy?

**Run on CPU.** [Source code](../experiments/ball.py) · [Archived results](../results/baseline.json). Only the Python standard library is required.

### Reproduce the run

```bash
python3 experiments/ball.py --lang en --seed 42 --output runs/seed42
diff -u results/baseline.json runs/seed42/baseline.json
python3 -m unittest discover -s tests -v
```

Use this loop in Fish to try additional seeds.

```fish
for seed in 0 1 2 3 4
    python3 experiments/ball.py --lang en --seed $seed --output runs/seed$seed
end
```

Reusing an output directory replaces reports and charts with the same names. The seed lets you regenerate the trajectories.

### Physics and observation rules

1. The ball center moves on a 64×64 grid with coordinates 0 through 63. Initial velocities range from −3 to 3 cells per step on each axis. Each step adds an independent impulse of −1, 0 or 1 per axis and clips each velocity to [−3, 3]. Crossing a boundary reflects the overshoot and reverses that velocity. Landing exactly on the boundary does not count as crossing.
2. Training uses 256 trajectories with 64 actions each. Testing uses 100 trajectories with 31 actions each. For seed s, training and testing use independent random streams seeded with 2s and 2s+1. The table stays frozen during testing. The physics is identical across splits and local states can repeat.
3. The predictor observes the first two positions and predicts 30 steps from the second. Action t applies at position t. The predictor has no access to hidden velocity, future true positions or collision times.
4. **Constant velocity** repeats the last displacement. The **table without actions** selects the most common next displacement given position and previous displacement. The **action-conditioned table** adds the next action to that key. Both share counts across axes, break ties by first observation and fall back to constant velocity for unseen keys. Predictions may leave the grid, so errors can exceed the length of a side.
5. At each horizon, average the Euclidean distance between predicted and observed positions over test trajectories. The collision subset includes trajectories that cross a boundary at least once in the 30 predicted steps.

### Default results

With seed 42, errors are in grid cells. Lower is better. The final column includes the 89 trajectories with a bounce.

| Method | Step 1 | Step 5 | Step 15 | Step 30 | Step 30 with collisions |
| --- | ---: | ---: | ---: | ---: | ---: |
| Constant velocity | 1.14 | 8.00 | 34.20 | 81.64 | 83.49 |
| Table without actions | 1.23 | 7.60 | 27.17 | 35.43 | 35.86 |
| Action-conditioned table | 0.01 | 0.40 | 1.91 | 3.60 | 4.00 |

For seeds 0 through 4, the action-conditioned table averaged 4.5481, 6.7463, 6.2961, 4.9427 and 5.2903 cells of error at step 30. The homepage shows the first collision trajectory for seed 42. Its endpoint happens to be exact, an unusually good result.

Knowing the intended actions improves predictions in this environment. Near a bounce, the same two positions can correspond to different velocities. One wrong prediction can compound over time. The table exploits discrete coordinates and independent axes. These results leave transfer to new physics, visual perception and decision making untested.

## Experiment 01 · Can a model predict bounces from images?

**Planned.** Start with the same trajectories and seeds as Experiment 00 and render the ball on a grid. Add a block, occlusion or a different coefficient of restitution, changing one factor at a time.

The current CPU scaffold provides visual inputs and paired diagnostic fixtures, not a trained visual model. Reuse the Experiment 00 seeds and assign complete trajectories to train or public DEV before extracting windows. The predictor receives only two 64×64 grayscale frames and the planned actions. Future frames are training targets; true centers, hidden velocities and bounce labels belong to the evaluator. Archived coordinate-input scores are a reference, not visual-model results.

Fixed fixtures are for evaluation, not training or tuning. Each pair starts from the same state and frames and changes only the first impulse, with a fresh predictor for each branch. Report direction and endpoint error at steps 1 and 5. Count separately when clipping cancels the action difference, identical inputs have different outcomes, or endpoints coincide at that horizon. These cases are neither correct predictions nor zero errors. Touching the edge exactly is not a bounce. Wall and interior fixtures can share the same action plans but have opposite directions; an action-only shortcut still gets many wall cases right. These fixtures and the pixel-only constant-velocity baseline audit the evaluation, not generalization, training success or planning.

- Encode past frames, feed actions into a shared predictor and compare predicted features with encodings of future frames. Include a model without actions. Check feature variance and position decoding alongside training loss to detect collapse.
- Freeze the encoder and fit a position probe on a separate labeled split. Report probe errors on observed and predicted features separately. Keep coordinates and probe gradients out of visual training.
- Split by source/family before extracting windows, and audit exact effective inputs at each scoring horizon. Compare constant velocity, a model without actions, one-step training and multi-step training on the same scenes. Test transfer with held-out speeds or restitution values.
- If constant velocity still wins on the 15-step collision subset, check action alignment, collapse and accumulated error before expanding the environment.

The public `DEV` cohort (legacy API alias: `test`) and source-visible fixed fixtures are for diagnosis, not blind/final evaluation. Generator-owned source and family identifiers are assigned before windows; transfer them with derivative clips and keep them outside predictor inputs. The keyed DEV label iterator lets evaluators join by source ID. Different RNG lanes do not imply disjoint effective inputs: public seed 4 repeats one one-step input (and target) despite different source identities. Run:

```sh
python -B -m experiments.ball_frames --seed 4 --fail-on-overlap
```

This intentionally exits 1 at the default 1- and 5-step horizons for seed 4. It reports both context frames plus exactly the actions visible by each horizon; an equal input with a conflicting target is still an overlap. A zero count is not proof of distributional novelty. Keep calibration separate from both public DEV and a sealed final cohort. No sealed final data is included here. The fixed paired scorer reports eligible cases, exclusions, and endpoint error separately for interior and initially wall-adjacent cases; these few pairs are diagnostic and do not establish statistical acceptance.

## Experiment 02 · Does imagination improve control?

Fix initial conditions, goal images, step budgets and available actions. Compare direct control, random candidates and planning with proposals from an action head. The planner can only see model predictions. An independent simulator evaluator records success rate, collisions, path length, candidate count, median decision time and 95th percentile latency. Retain cases where highly rated plans failed.

## Resource measurements

For the visual model we aim for 1–5 million parameters, peak VRAM below 2 GiB and process-tree memory below 4 GiB. **These are targets. Experiment 00 measured no GPU usage.**

Record the commit, seed, device, driver, PyTorch version, precision, batch size, worker count and data size. Separate startup from steady state and training from inference. Try one batch before running 100. Record out-of-memory failures and the configurations that caused them.

| Measurement | Method |
| --- | --- |
| Framework VRAM | Reset peak statistics per stage, synchronize CUDA on completion and report max_memory_allocated and max_memory_reserved separately |
| Whole GPU | Record the pre-launch baseline, nvidia-smi peak and sampling interval. Short spikes may be missed |
| Host memory | Sample process-tree PSS, minimum MemAvailable and swap activity. Distinguish ZRAM from disk |
| Performance | Record samples per second, warmup steps, steady-state time and errors on the same test set |

Parameter counts alone cannot establish the training memory requirement. Check stability across multiple runs on real devices.
