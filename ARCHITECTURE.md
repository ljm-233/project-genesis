# Genesis 架构导航

**简体中文** · [English](ARCHITECTURE.en.md)

[当前状态](GENESIS_STATE.md) · [实验索引](EXPERIMENT_INDEX.md) · [研究路线图](docs/vision.md)

## 分层

- **共享基础层**：`experiments/motion_v2_data.py`（`require`、确定性调度与哈希）、`exact_zero_g.py`、`physical_frames.py`、`two_frame_motion.py`、`shared_visual_world_model.py`、`shared_visual_objective.py`、`train_curriculum.py`、`observation_memory.py` 等。它们提供确定性物理、帧、数据、模型和训练辅助；改动前先核对版本锁定。
- **版本实验层**：`experiments/motion_v<version>*.py` 按版本冻结数据、训练、评分和运行器；每个版本的协议、阈值、摘要锁和发现独立，旧版本保持只读。
- **验证与工具层**：`tests/` 是公开回归（含条件 CUDA 契约，不读私有归档）；`scripts/` 提供视觉 CI、训练检查与报告辅助；`results/` 是已有公开结果，不当作新运行输出。
- **文档层**：`docs/` 保存双语协议、发现和长路线图；本目录导航文件只给入口与阅读路径，不复述历史协议全文。

## 关键数据流

画面观察 → 视觉编码器/世界模型 → 潜变量预测 → 固定模板读出或评分；训练目标、校准读出与考试评分分离。V7.4 运行器固定阶段为 `self-test → preflight → prepare → train → calibrate → parity → score → verify`；`verify` 只从聚合计数表重算判定，不重复推理。确定性和摘要约束见 [DEVELOPMENT.md](DEVELOPMENT.md)。

## 详细资料索引

- [共享视觉世界模型](docs/shared-visual-world-model.md) · [物理量与坐标](docs/physics-quantities.md) · [精确墙面接触](docs/exact-wall-contact.md)
- [V7.4.0 协议](docs/motion-v7-4-0.md) · [记忆研究路线图](docs/genesis-memory-roadmap.md) · [早期实验协议](docs/experiments.md)
