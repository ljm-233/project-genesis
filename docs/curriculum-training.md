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
