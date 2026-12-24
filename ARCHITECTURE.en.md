# Genesis Architecture Guide

[简体中文](ARCHITECTURE.md) · **English**

[Current state](GENESIS_STATE.en.md) · [Experiment index](EXPERIMENT_INDEX.en.md) · [Research roadmap](docs/vision.en.md)

## Layers

- **Shared foundations**: `experiments/motion_v2_data.py` (`require`, deterministic schedules and hashes), `exact_zero_g.py`, `physical_frames.py`, `two_frame_motion.py`, `shared_visual_world_model.py`, `shared_visual_objective.py`, `train_curriculum.py`, `observation_memory.py`, and related helpers. They provide deterministic physics, frames, data, models and training utilities; check version locks before changing them.
- **Versioned experiments**: `experiments/motion_v<version>*.py` freeze data, training, scoring and runners per version. Thresholds, digest chains and findings belong to that version; historical versions are read-only.
- **Verification and tools**: `tests/` contains public regressions (including conditional CUDA contracts; never private archives); `scripts/` provides visual CI and training/report helpers; `results/` holds existing public outputs, not new-run storage.
- **Documentation**: `docs/` holds bilingual protocols, findings and the long roadmap. These navigation pages only provide entry points and reading paths.

## Data flow

Observed frames → visual encoder/world model → latent prediction → frozen template readout or scoring. Objectives, calibration and exam scoring stay separate. The V7.4 runner stages are `self-test → preflight → prepare → train → calibrate → parity → score → verify`; `verify` recomputes decisions from aggregate count tables without repeated inference. Determinism and digest rules are in [DEVELOPMENT.en.md](DEVELOPMENT.en.md).

## Detailed references

- [V7.4.0 protocol](docs/motion-v7-4-0.en.md) · [Memory research roadmap](docs/genesis-memory-roadmap.en.md) · [Early experiment protocols](docs/experiments.en.md)
