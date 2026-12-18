# Supervised curriculum trainer

This is a separate supervised coordinate task, not the latent visual
rollout experiment and not proof of physical generalization. Both
curriculum sizes see a 64×64 grayscale image and the same five public
condition fields. A deterministic pixel centroid supplies the current
coordinate; the learned network predicts displacement and whether enough
information was declared.

The default operation reads only the four train files whose names are
fixed in the implementation, and checks them against a manifest whose
SHA-256 must be supplied separately. Neither private exam inputs nor
their answer keys are loaded. Answerable responses in the training key
are checked against exact free-flight arithmetic and no-contact bounds.
Example and practice groups are checked separately.

```sh
python -m experiments.train_curriculum --package PATH_TO_PRIVATE_PREP   --manifest-sha256 PREVIOUSLY_LOCKED_SHA256
```

The command above is only a preflight and performs no updates. Use
`--execute-training --output NEW_IGNORED_RUN_PATH` only for an authorized
run. `--size small|large`, `--seed 1..5`, `--device cpu|cuda`, and
`--cpu-threads 1|4` select an arm. CUDA cannot silently fall back to CPU.
A run always initializes fresh model weights and a fresh AdamW optimizer.
It keeps that optimizer state between in-process example and practice
stages. Saved stage files are frozen prediction checkpoints, not
optimizer-resume bundles.

Execution defaults to **lesson 1 only**. An operator must explicitly
supply `--through-lesson N` to request uninterrupted progression after
lesson 1. This is a schedule selection, **not** a record of prerequisite
exam passes. If there is no approval to advance, stop and score frozen
weights externally; this runner never opens an exam or selects weights.
A phase has 1,000 full-batch updates by default, with a 1,000-update cap.
Earlier center example questions are replayed only in later lessons;
no future lesson or old exams are replayed. A batch without valid landing
answers trains only the judgment route. For mixed batches, BCE averages
over known and unknown groups equally; coordinate loss covers only
answerable items. The final receipt records data and code digests and
per-stage checkpoint hashes, elapsed time and last losses.

No numerical accuracy or GPU timing is established by the synthetic
contract tests. Run dedicated, frozen scoring before making results
claims; report judgment, position error and coverage separately.

For deterministic CUDA, the runner sets `CUBLAS_WORKSPACE_CONFIG=:4096:8`
before its first CUDA-runtime check if unset, or accepts an explicit
`:16:8` setting. An invalid setting is rejected. The receipt fingerprints
the original CPU initialization regardless of eventual training device.
`progress.json` is replaced atomically after each saved stage. If a run
stops before `receipt.json` is written, trust only checkpoints listed in
progress whose hashes independently match; an unlisted file is not a
verified stage, and no automatic optimizer resume is supported.

## Deterministic pooling regression

The large encoder maps 64×64 input to 32×32 by pixel unshuffle, then
to 16×16 and 8×8 by strided convolutions. Four disjoint 4×4 averages
give the same 2×2 bins and 384 features without the adaptive pooling
CUDA backward kernel. Recheck this equivalence if the geometry changes.
The CPU test compares features and gradients with adaptive pooling.

Run the synthetic checks from the repository root with PyTorch installed.
The second command requires an NVIDIA CUDA build and device.

```sh
python -B -m unittest discover -s tests -p 'test_curriculum*.py' -v
env GENESIS_TEST_DEVICE=cuda CUBLAS_WORKSPACE_CONFIG=:4096:8 python -B -m unittest discover -s tests -p 'test_curriculum_trainer.py' -k deterministic_curriculum_replay -v
```

Each replay runs both sizes twice in fresh processes using seed 1, one
update per stage through lesson 4, and a temporary synthetic package.
Check for an executed test with no skips. It compares all saved model
tensors exactly between repeats on the same device and software stack.
CPU success alone does not verify CUDA. These tests use no private data
and give no accuracy results.
