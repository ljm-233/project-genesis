# Project Genesis · 创世计划

**简体中文** · [English](README.en.md)

> [!IMPORTANT]
> **安装或运行前，请同时阅读 [AGPL-3.0 许可证](LICENSE) 和 [NO CLAUDE 项目声明](NO-CLAUDE.md)。** 使用代码请遵守许可证。项目反对 Anthropic 使用 Genesis，也反对使用项目材料训练 Claude。参与官方开发还须遵守禁用 Claude 和 Claude Code 的规则，并[披露 AI 工具](CONTRIBUTING.md)。项目声明不改变 AGPL 授予的权利。

[![CPU 实验](https://github.com/ljm-233/project-genesis/actions/workflows/ci.yml/badge.svg?branch=main)](https://github.com/ljm-233/project-genesis/actions/workflows/ci.yml) [![PyTorch 视觉 CPU](https://github.com/ljm-233/project-genesis/actions/workflows/torch-visual-cpu.yml/badge.svg?branch=main)](https://github.com/ljm-233/project-genesis/actions/workflows/torch-visual-cpu.yml)

**只观察过去，模型能不能在行动前推演将来？** Genesis 是一个小型世界模型研究项目。远一点的目标是比较不同动作可能带来的后果；眼下的问题更基础：模型只看两帧，能否把一颗匀速小球的位置和速度保持到第五步？

[项目展示](https://ljm-233.github.io/project-genesis/) · [文档中心](https://ljm-233.github.io/project-genesis/docs/) · [源码文档](https://github.com/ljm-233/project-genesis/tree/main/docs) · [设计路线图](docs/vision.md) · [许可证](LICENSE)

## 现在做到哪里了

**一步预测已在受控实验中通过，五步自主推演仍未通过。** 当前 V1–V4 的视觉实验用 64×64 灰度图，两帧相隔一秒。球以预先设定的两档速度运动，没有外力、碰撞或动作输入。模型预测的是未来画面的特征，不直接输出球心；冻结模型后，另用独立数据校准坐标读出器。正式自主评分只给最初两帧，后续不再喂真实画面。解析解、像素匀速外推和真实帧读出都是参照，不是模型成绩。

下表是独立分支上的运行或诊断摘要。它们**不在 `main`**，也没有用来替换 `main` 的公开基线。

| 阶段 | 实验结果 |
| --- | --- |
| [V1 · 两帧一步训练](https://github.com/ljm-233/project-genesis/pull/14) | 一步五个种子全部通过，平均误差约 0.001 m；自由推演第二步 0.519 m、第五步 1.889 m。 |
| [V2 · 一步与两步等权](https://github.com/ljm-233/project-genesis/pull/15) | A、B 都未通过五步。冻结诊断发现，A 的快球沿向步幅到第五步缩至 0.327 m；B 约 55% 的快球第一步只走了半米。 |
| [V3 · 分阶段监督](https://github.com/ljm-233/project-genesis/pull/18) | 全覆盖的第二步，分阶段组 C 平均误差约 0.100 m，一步组 A 约 0.527 m；C 与 B 均未通过正式门槛。C 第五步有缺答，不把有效子集误差当成全组结果。 |
| [V4 · 三步监督](https://github.com/ljm-233/project-genesis/pull/20) | 三步组 D 和两步组 C 均未通过正式门槛。D 的快球第二到第三步换档较少，但后期慢球拒答增加，第五步总体覆盖率为 95.1%。 |
| [V4.1 · 读出诊断](https://github.com/ljm-233/project-genesis/pull/21) · [V4.2 · 状态诊断](https://github.com/ljm-233/project-genesis/pull/22) | 公开样例显示，半米取整会放大部分末段抖动，却不是全部原因。V4.2 中 D 组慢球第五步，原读出在自主推演时命中 99/500；同时替换真实特征和真实历史状态后命中 453/500（距目标不超过 0.25 m）。后者用了额外观测，只是诊断，不是自主预测成绩。 |
| [V5 · 隐藏状态一致性](https://github.com/ljm-233/project-genesis/blob/08a5506e84cef8708ca179a46fe5056f8e80de89/docs/motion-v5.md) | **设计草案，未锁定、未运行。** 计划比较 V4 的三步组 D 与训练时额外对齐隐藏状态的 E。设计文档已进入 V4.2 分支（[#23](https://github.com/ljm-233/project-genesis/pull/23)），不是 `main` 上的实现。 |

这些结果不证明模型学会了反弹、通用物理或规划。带动作的视觉反弹、自主探索、目标规划、情景记忆和交互观察台仍是路线图上的工作。

## 先跑一个公开基线

在仓库根目录，用 Python 3.10+ 运行下面的 CPU 实验。只需标准库；不下载数据、不用 GPU。实验 00 直接给模型**球心坐标和动作**，用离散格点模拟器生成参考轨迹。它不是视觉模型，也不是物理实测。

```sh
python3 experiments/ball.py --seed 42 --output runs/readme-baseline
python3 -B -m unittest discover -s tests -p 'test_ball.py' -v
```

打开 `runs/readme-baseline/trajectory.svg` 看一条发生反弹的轨迹；用 `baseline.json` 对照[归档指标](results/baseline.json)。种子 42 的 100 条测试中，动作条件经验表第 30 步平均误差为 **3.5956 格**。示例图不代表总体表现。还可用 `python3 -m experiments.ball_report --output runs/ball-report` 查看 1,000 条轨迹的误差分布。

## 怎样深入或复现

- **CPU 神经网络入门。** [本机与 Codespaces 指南](START.md)讲解如何训练和复载坐标 MLP。它用课程依赖，不需要 PyTorch 或 CUDA；同一测试中第 30 步平均误差为 **4.0760 格**。这些[指标](results/first_model/metrics.json)和[权重](results/first_model/weights.npz)公开。
- **视觉和连续物理。** [共享视觉预测器](docs/shared-visual-world-model.md)、[视觉训练入口](docs/ball-visual-training.md)、[解析墙面接触](docs/exact-wall-contact.md)与[反弹合成样例](docs/exact-rebound-entry.md)可单独使用。视觉合同测试需要 PyTorch；[CPU CI](.github/workflows/torch-visual-cpu.yml) 固定 Python 3.12 和 CPU 版 PyTorch 2.11.0。公开 DEV 与合成预检不等于盲测成绩。[监督课程的性能预检](docs/curriculum-preflight.md)也不是 JEPA 成绩。
- **正式视觉跑分。** 从上表进入精确实验分支，再读其手册。RTX 5060 Laptop 上使用锁定的确定性 FP32 CUDA 环境；正式分卷、冻结权重和逐题预测不随仓库发布。因此可以复跑公开代码和合成检查，不能只靠仓库逐项重现历史正式成绩。版本、种子、覆盖率和运行成本比单个误差数更重要。

## 学习与参与

[基础知识清单与自测](docs/GENESIS_PREREQUISITES.md) · [中文教材（12 章及附录）](docs/GENESIS_TEXTBOOK.md) · [HTML 离线版（下载后打开）](docs/GENESIS_TEXTBOOK.html) · [配套练习册](docs/GENESIS_WORKBOOK.md)

可以从[实验协议](docs/experiments.md)挑一个可反驳的问题：先写清模型可见信息、物理假设、对照和失败门槛，再固定划分与种子。报告最好能说明第一次失误在哪一步，哪些题拒答，以及结果在什么条件下才成立。

[贡献指南](CONTRIBUTING.md) · [智能体协作](AGENTS.md) · [审查清单](REVIEW.md) · [行为准则](CODE_OF_CONDUCT.md) · [许可导读](COPYING.md)

## 开源宣言

我们相信，智能技术应当成为全人类可以共同探索、理解和发展的知识。

Project Genesis 致力于降低人工智能研究的门槛，让每一个拥有普通计算机的人，都有机会探索智能的形成、世界的表征以及机器学习与推演的能力。

我们欢迎个人、研究机构和企业使用、修改、传播并改进本项目。

我们希望每一次建立在开放成果之上的进步，都能继续为开放的未来创造价值。

**愿知识自由流动，愿智能人人可及，愿开源始终开源。**

## 许可证

Copyright © 2026 ljm-233

Project Genesis 采用 [GNU Affero General Public License 第 3 版](LICENSE)，仅适用第 3 版（`AGPL-3.0-only`）。

你可以使用、研究、修改和分发本项目，也可以商用。分发受许可约束的修改版本时，请遵守相同的许可条款。如果你修改了程序，并允许用户通过网络与修改版远程交互，请按照[第 13 条](https://www.gnu.org/licenses/agpl-3.0.html#section13)，在显著位置向这些用户提供免费获取该版本对应源码的途径。

[首版 `d3ab5c6`](https://github.com/ljm-233/project-genesis/tree/d3ab5c689fd2e0ac9625bf59932fadb6d6b13614) 已按 [MIT 许可证](https://github.com/ljm-233/project-genesis/blob/d3ab5c689fd2e0ac9625bf59932fadb6d6b13614/LICENSE) 发布。该版本已授予的权利保持有效。
