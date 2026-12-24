# Genesis 当前状态

**简体中文** · [English](GENESIS_STATE.en.md)

[开发导航](DEVELOPMENT.md) · [架构](ARCHITECTURE.md) · [实验索引](EXPERIMENT_INDEX.md) · [研究决策](RESEARCH_DECISIONS.md) · [智能体规则](AGENTS.md)

最后更新：2026-12-24。本页只放当前状态；历史细节见对应协议和路线图。

## 当前结论

- V7.4.0：已完成；正式判定 `unresolved`、`follow_up=false`、`training_permission=false`；聚合 SHA-256 为 `4577b92e…`。见 [V7.4.0 发现](docs/motion-v7-4-0-findings.md)、[V7.4.0 协议](docs/motion-v7-4-0.md) 与 [genesis-memory-roadmap](docs/genesis-memory-roadmap.md)。
- V7.4.1：协议实现、公开回归、双语文档、CPU/CUDA 零更新预检与合成锁链 smoke 已完成，等待 Astra 复审；未启动正式诊断、训练、评分或合并。见 [V7.4.1 协议](docs/motion-v7-4-1.md)；共享基础设施暂不抽取。
- V7.3.x 及更早实验：源码、测试、协议和发现按历史版本冻结；只在任务需要时打开对应文件，不做原地去重或重写。

## 读取顺序

1. 先读本页和 [DEVELOPMENT.md](DEVELOPMENT.md)，确认任务边界、基线和禁止事项。
2. 按任务需要读 [ARCHITECTURE.md](ARCHITECTURE.md)、[EXPERIMENT_INDEX.md](EXPERIMENT_INDEX.md) 或 [RESEARCH_DECISIONS.md](RESEARCH_DECISIONS.md)。
3. 只打开与任务直接相关的协议、发现、源码或测试；不要默认全仓扫描、重复加载历史实验或运行无关测试。
