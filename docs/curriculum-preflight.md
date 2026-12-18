# Curriculum preflight: constant-velocity motion

This is an experimental supervised model and benchmark. It is not a
trained visual JEPA, an exam result, or a measured GPU speedup.

## Inputs and scope

A 64×64 grayscale raster and five public condition fields: initial
velocity known, prediction time known, vx/3, vy/3, and actual time
in seconds. Zero in an omitted slot is separate from an explicitly
known zero. The renderer is for integer ball centers in a 64 m box
with a 1 m radius; x points right and y points up. The model infers
current position from the raster centroid, then predicts a displacement.
Coordinates used to render synthetic inputs and future labels do not
enter the learned model. The 849- and 198,507-parameter variants are
fresh initializations; the larger convolutional encoder and head change
together, so their comparison is a size/architecture comparison, not
an isolated parameter-count experiment.

The first three lessons cover missing conditions, declared initial
velocity at one second, and omitted versus explicit zero velocity.
Lesson 4 varies only time in no-force, no-contact straight-line motion.
Report in-range and out-of-range holdouts separately. Keep exam data,
keys, file pins, checkpoints and raw results outside Git and out of
training inputs. The [train-only runner](curriculum-training.md) is available.
The private exam runner, locked packages and results are not distributed.

## Scoring

Record refusals, invalid outputs and coordinates separately. Check
matched unknown/zero pairs for correct judgments; report coordinate
accuracy separately. A finite error strictly below 0.5 m clears the
coarse screen, but it does not rank precision. Missing or invalid
predictions are not counted in the position mean; report their
coverage, and compare error deltas only on the same valid question IDs.
An always-refuse control can pass a missing-information-only set;
include answerable questions and an analytic control using the same
public inputs. Use old exams for retention only, not tuning.

## Performance check

Install the [optional PyTorch environment](../START.en.md#optional-pytorch-preflight).
Use the same seed, FP32 model, synthetic batches and number of steps. The
public fixture is synthetic: it measures a cached in-memory workload, not
file decoding, the private exam, or the actual lesson training pipeline.
Run each mode in a fresh process and save the JSON outside Git:

```sh
python -m experiments.curriculum_benchmark cpu1
python -m experiments.curriculum_benchmark cpu4
python -m experiments.curriculum_benchmark gpu_resident
python -m experiments.curriculum_benchmark cpu_gpu
```

These commands are dry runs. Add `--execute` to run a separate benchmark
without saving weights. Both CUDA modes use four CPU threads, and CUDA
cannot silently fall back to CPU. The resident mode transfers the initial
batch during setup; the CPU+GPU mode assembles cached rasters on the CPU
and transfers the batch on every update. Neither mode repeats data
generation per batch. Compare the modes serially, with repeats and
alternating order. Verify identical initialization hashes across modes.

Keep these timings separate:

- `model_and_device_setup_s`: initialization, initial fingerprint,
  model setup and device startup within the run.
- `raster_generation_s`, `initial_batch_and_transfer_s`, `setup_s`:
  startup work excluded from steady-state throughput. The setup total
  also includes optimizer construction.
- `warmup_elapsed_s` versus `elapsed_s`: warmup and synchronized steady-state
  training. Only the latter is used for `samples_per_s`.
- `run_wall_s` includes setup, warmup, timed steps and post-run collection;
  `cli_module_wall_s` additionally includes PyTorch import and module
  startup. For an external, whole-process measurement (including
  interpreter startup), time the command from the caller. None of
  these values measures end-to-end private course execution.

CUDA reports include GPU model, compute capability, reported VRAM
capacity and driver version when available. Device-level telemetry
comes from NVIDIA's management interface, may include unrelated GPU
activity, and can have unsupported fields. A sampled maximum is **not**
a measured true peak. Each metric records its own valid sample count;
avoid using a metric to compare modes if it has insufficient samples.
PyTorch's allocated and reserved VRAM peaks are allocator values for
the synchronized timed interval, not total process or card VRAM. Host
RSS is the platform-normalized process lifetime peak where supported.
GPU sampling can itself affect small timing differences, so report its use
and confirm close calls without polling contention. CPU CI checks these
contracts, not speed.
