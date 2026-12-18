# Ball visual latent training / 小球视觉潜变量训练

Run from the repository root in an isolated Python environment with a PyTorch
build for your chosen device. The project does not install it automatically.
Existing coordinate-baseline commands and dependencies are unchanged.

在仓库根目录运行。请在独立 Python 环境中安装适合 CPU 或 CUDA 的
PyTorch；脚本不会自动安装或下载。原有坐标基线不受影响。

```sh
# CPU smoke test / CPU 冒烟测试
python -m experiments.train_ball_visual --device cpu --updates 2 --batch-size 2 --output runs/visual-smoke

# Bounded CPU fit / 有上限的 CPU 训练
python -m experiments.train_ball_visual --device cpu --output runs/visual-cpu

# Optional CUDA smoke test / 可选 CUDA 冒烟测试
env CUDA_VISIBLE_DEVICES=0 python -m experiments.train_ball_visual --device cuda --updates 2 --batch-size 2 --output runs/visual-cuda-smoke
```

CPU is the default. `--device cuda` never falls back to CPU; if it runs out
of device memory, retry with a smaller `--batch-size` and a new directory.
Defaults: seed 42, 100 updates **per arm**, batch size 24, five steps; CLI caps
updates at 100 and batch size at 24. Seeds and same-device deterministic
operations target reproducibility in an identical software/hardware
environment, not byte-identical CPU/GPU checkpoints across environments.

Success means exit code 0 and a new directory with `checkpoint.pt` (CPU
state dictionaries) and `receipt.json` (written last, with the checkpoint
SHA-256, ordered training-window hash, budget, and last minibatch losses).
Never reuse the output directory. On failure or interruption, keep any
partial directory for inspection and rerun with a fresh output path.

只生成公开模拟器的 TRAIN 轨迹；不读取 DEV、最终集、真值坐标或撞墙标签。
模型仅见两张观测图和动作；未来帧只用于训练目标，不作为滚动预测输入。
无动作对照使用相同初始权重、批次和独立优化器，输入固定为零。
退出码为 0 且目录中有 `receipt.json` 与 `checkpoint.pt` 才算训练完成；
中断后使用新目录重试，不覆盖旧产物。

Each arm jointly trains an online encoder and a latent predictor, with a
detached EMA encoder providing future-frame targets. A light feature-variance
penalty discourages flat features and the receipt reports feature spread;
this does not prove the absence of representation collapse. Initialization
is seeded and needs no donor checkpoint. The zero-action comparison shares
the initialization and minibatches, not trained parameters. Training loss
is neither a visual accuracy measurement nor evidence of rebound understanding. No held-out evaluation, speed benchmark, or weight upload is
performed.

## Reload / 重新加载

Load local trusted checkpoints with `torch.load(path, weights_only=True, map_location="cpu")`.
Use `build_models(torch, zero_action=(arm == "zero_action"))`, then
`encoder.load_state_dict(state[arm + "_encoder"], strict=True)` and
`head.load_state_dict(state[arm], strict=True)`, where `arm` is `action` or
`zero_action`. The zero-action head ignores supplied actions by construction;
state dictionaries store weights, not the constructor's action policy.
Normalize two observation frames to float32 in [0,1], encode and reshape to
`[B,2,16,8,8]`. The head expects that context and a `[B,5,2]` float32
plan, and returns `[B,5,16,8,8]` latent maps, not pixel coordinates.

## Provenance boundary

This runnable CLI is the legacy, standalone 8×8 latent grid model. Its
generated input traces use Exp00 discrete impulse and wall conventions,
not the continuous finite-radius solver. The receipt explicitly labels
the architecture and physics; it does not report held-out accuracy.
It is not the shared 32×32 predictor or a fourth-lesson curriculum model.
For a separate wiring-only command using the shared model, see
[shared model smoke](shared-visual-world-model.md#bounded-cpu-plumbing-smoke).
