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
training inputs. A locked private exam package and the training pipeline
are not shipped in this PR.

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

Use the same seeds, full-precision model, synthetic batches and number
of steps. The public fixture is synthetic, not a protected lesson or exam.
It benchmarks a CPU-cached in-memory pipeline, not disk decoding.
Run each mode in a fresh process and save the JSON outside Git:

```sh
python -m experiments.curriculum_benchmark cpu1
python -m experiments.curriculum_benchmark cpu4
python -m experiments.curriculum_benchmark gpu_resident
python -m experiments.curriculum_benchmark cpu_gpu
```

The commands above are dry runs. Add `--execute` only to run the separate
benchmark (no model weights are saved). Both CUDA modes use four CPU
threads. The resident mode excludes initial transfer, and the hybrid mode
includes assembling cached rasters and copying the batch on every
update. Initial setup is reported separately. Run modes serially, repeat
and alternate order. Check that the initialization hashes match and
CUDA modes did not fall back to CPU. Device statistics include other
GPU work on the machine; short runs may have too few samples. CUDA
allocated/reserved peaks are for PyTorch in this process. CPU RSS covers
the process lifetime. The CPU CI checks contracts, not speed.
