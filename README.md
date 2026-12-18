# Project Genesis · 创世计划

**简体中文** · [English](README.en.md)

[![CPU 实验](https://github.com/ljm-233/project-genesis/actions/workflows/ci.yml/badge.svg?branch=main)](https://github.com/ljm-233/project-genesis/actions/workflows/ci.yml)

**如果只给智能体看它自己做过的动作和动作之后的画面，它能学会在行动前预判后果吗？**

先从一个球、一面墙、一次反弹开始。让智能体看两帧画面，给它一串准备执行的动作，再让它在看不到未来画面的情况下预测球会落在哪里。把预测和物理引擎的结果叠在一起，第一次偏离发生在哪里，就是下一轮实验的起点。

[设计与路线图](docs/vision.md) · [实验协议](docs/experiments.md) · [基线结果](results/baseline.json) · [开源宣言](#开源宣言) · [AGPL-3.0-only](LICENSE)

[基础知识与自测](docs/GENESIS_PREREQUISITES.md) · [中文教材《从两张画面到五步推演》](docs/GENESIS_TEXTBOOK.md) · [配套练习册](docs/GENESIS_WORKBOOK.md) · [离线阅读版（下载后打开）](docs/GENESIS_TEXTBOOK.html)

## 现在可以跑什么

[在 GitHub Codespaces 中打开](https://codespaces.new/ljm-233/project-genesis)，或把仓库克隆到本机。[开发容器](.devcontainer/devcontainer.json)会自动准备 Python 3.12 和 CPU 练习依赖。环境就绪后，在终端运行 `python first_model.py` 即可训练。详见[本机安装和 Codespaces 用量说明](START.md)。

以下命令在仓库根目录执行。默认语言是中文。给两个脚本加上 `--lang en` 可切换轨迹图或终端报告的语言，JSON 字段和评测方法保持一致。

实验 00 用 Python 标准库跑通数据生成、学习、连续预测和评估。使用 Python 3.10 或更高版本运行，无需下载数据集或安装 CUDA。

```bash
python3 experiments/ball.py --output runs/first
python3 -m unittest discover -s tests -v
```

打开 `runs/first/trajectory.svg` 对比同一条轨迹的模拟器参考位置和预测位置（离散格点，非实测）。终端和 `runs/first/baseline.json` 会给出所有测试轨迹的平均误差。示例图使用固定测试集中的第一条发生碰撞的轨迹。

![小球碰撞后，离散模拟器参考轨迹与两种预测的对照](results/trajectory.svg)

上图只展示固定测试集里第一条发生碰撞的轨迹。要看 1000 条测试的误差分布、无动作对照和最差案例，运行：

```bash
python3 -m experiments.ball_report --output runs/ball-report
```

结果见 `runs/ball-report/distribution.svg` 与 `distribution.json`。

实验 00 用一个经验表从观测中学习位移。它已知球心坐标，并且分别处理横纵两个方向。这样可以先检验动作、时间步和评测是否对齐。**视觉预测已有实验入口，尚无公开通过的反弹验收；目标规划、自主探索和记忆仍是后续工作。**

### 用 CPU 训练第一个神经网络

[中文练习](START.md) · [训练代码](first_model.py) · [复测结果](results/first_model/metrics.json) · [模型权重](results/first_model/weights.npz)

用相同的球心坐标和动作训练一个有两个隐藏层的多层感知机。随机种子为 42 时，100 条测试轨迹的第 30 步平均位置误差为 **4.0760 格**，动作条件经验表为 **3.5956 格**。上图展示的是实验 00 的轨迹。练习中可以直接载入神经网络权重，也可以用以下命令重新训练。

```sh
uv run --no-project --python 3.12 --with-requirements lesson-requirements.txt python first_model.py
```

### 自动测试与训练结果

推送到 `main` 或提交拉取请求时，[GitHub Actions](https://github.com/ljm-233/project-genesis/actions/workflows/ci.yml) 会在 CPU 上运行测试、训练并复测新权重。同一种子和测试规模下，1、5、15、30 步任一项 MLP 平均误差比归档基线高出超过 5%，CI 就不通过。也可以在仓库根目录运行 `python scripts/check_training.py --output runs/my-check`，每次选新目录或空目录。

在 **Summary** 看双语报告，在 **Artifacts** 下载 `genesis-cpu`（报告、指标、逐轮损失、权重及测量结果，保留 7 天）。训练和重新加载分别测量。进程峰值与系统内存快照分开，未测的显存不记作零。

### 当前工具与边界

- [双语实验展示](https://ljm-233.github.io/project-genesis/)保留实验 00 的归档误差：离散网格模型不是实物测量，也不等于下面的连续接触求解器。
- [零重力解析接触](https://github.com/ljm-233/project-genesis/blob/main/docs/exact-wall-contact.md)与[反弹样例生成](https://github.com/ljm-233/project-genesis/blob/main/docs/exact-rebound-entry.md)是独立的有限半径物理工具，未替换实验 00。
- [视觉训练入口](https://github.com/ljm-233/project-genesis/blob/main/docs/ball-visual-training.md)与[共享视觉预测器](https://github.com/ljm-233/project-genesis/blob/main/docs/shared-visual-world-model.md)输出未来潜在特征，不输出已校准的球心；独立坐标读出仍待公开实现和验收。
- [监督课程与 CPU/GPU 性能预检](https://github.com/ljm-233/project-genesis/blob/main/docs/curriculum-preflight.md)可检查不同大小的模型接口。它不是 JEPA，也不公布正式考试、训练或 GPU 加速成绩。

## 接下来要回答的三个问题

| 问题 | 做法 | 判断依据 |
| --- | --- | --- |
| 能学会反弹吗？ | 用 64×64 连续画面训练带动作输入的预测器 | 碰撞前后分别统计 1、5、15、30 步的位置误差 |
| 预测能改善决策吗？ | 对同一起点比较直接行动和先推演再行动 | 到达率、碰撞次数、决策耗时 |
| 知道何时值得再试吗？ | 比较随机探索、追逐误差和追踪学习进步 | 同等交互次数下，在未见场景上的进步 |

第一版以 **8 GiB 显存、16 GiB 内存的单卡笔记本**为目标平台。训练数据由本地环境生成。后续将同时记录成功与失败的配置、资源峰值和原始结果。硬件目标仍待实机验证。

## 从一个问题开始贡献

- 想做物理实验，可以从[反弹与遮挡](docs/experiments.md)入手。
- 想做模型，可以看[感知、推演与行动怎样连接](docs/vision.md)。
- 想做可视化，可以先让观察者在同一时刻切换两条候选动作，查看模型分别预测了什么。

Genesis 是独立实验项目。设计参考和适用边界见[研究脉络](docs/vision.md#研究脉络)。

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
