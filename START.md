# 第一次训练 · 小球会落在哪里？

**简体中文** · [English](START.en.md)

> [!IMPORTANT]
> **安装或运行前，请同时阅读 [AGPL-3.0 许可证](LICENSE) 和 [NO CLAUDE 项目声明](NO-CLAUDE.md)。** 使用代码请遵守许可证。项目反对 Anthropic 使用 Genesis，也反对使用项目材料训练 Claude。参与官方开发还须遵守禁用 Claude 和 Claude Code 的规则，并[披露 AI 工具](CONTRIBUTING.md)。项目声明不改变 AGPL 授予的权利。

[项目首页](README.md) · [训练脚本](first_model.py) · [此前两次运行](results/first_model/previous_runs.json) · [复测指标](results/first_model/metrics.json) · [逐轮损失](results/first_model/loss.csv) · [复测权重](results/first_model/weights.npz)

给小球一个向右的推力，下一步它会向右走几格？如果它就在墙边呢？这个练习让一个小型多层感知机（MLP）从坐标和动作记录里学习位移。数据由本地模拟器生成，全程使用 CPU。

## 先跑一次

默认输出中文。可以在 `first_model.py` 后加 `--lang en` 查看英文报告，或用 `--lang zh` 显式选择中文。训练数据、评测指标和权重格式不受语言设置影响。

### 在浏览器里运行

[创建 Codespace](https://codespaces.new/ljm-233/project-genesis)，选可用的最小 CPU 机型。环境就绪后，在仓库根目录打开终端。第一条命令复测仓库里的模型，第二条从头训练一个新模型。

```sh
python first_model.py --weights results/first_model/weights.npz --output runs/replay
python first_model.py
```

Codespaces 会消耗[计算和存储额度](https://docs.github.com/zh/billing/concepts/product-billing/github-codespaces)。创建前先检查账户额度和预算。用完请停止实例，停止后仍占用存储。保存好需要的代码和结果后，可以删除实例释放空间。

### 在本机运行

在仓库根目录执行。已安装 [uv](https://docs.astral.sh/uv/) 时，下面的命令会为练习准备 Python 3.12 和依赖。

```sh
uv run --no-project --python 3.12 --with-requirements lesson-requirements.txt python first_model.py
```

已有合适的 Python 虚拟环境时，也可以用 `python3 -m pip install -r lesson-requirements.txt` 安装后运行 `python3 first_model.py`。训练默认把指标、每轮损失和权重写入 `runs/first_model/`。重复使用同一输出目录会覆盖其中的同名文件。

只想试试已有模型？下面的命令只需 NumPy。它跳过神经网络训练，直接加载复测权重，在相同测试轨迹上重新计算误差。对照用的经验表会从模拟数据重新构建。

```sh
uv run --no-project --python 3.12 --with numpy==2.3.5 python first_model.py --weights results/first_model/weights.npz --output runs/replay
```

查看 `runs/replay/evaluation.json`，与[复测指标](results/first_model/metrics.json)中的同名字段对照。权重文件只包含各层权重、偏置和类别数组，读取时禁用了 pickle。

### 确认新权重可以复现

装好练习依赖后，在仓库根目录运行 `python scripts/check_training.py`。它会训练一次，再用另一个 Python 进程读取新权重，比较同一测试集上第 1、5、15、30 步的平均误差。如果误差无效或前后不一致，命令会报错。打开 `runs/ci/summary.md` 查看结果。

### 可选：PyTorch 预检

默认开发容器和 `lesson-requirements.txt` 只安装坐标练习依赖，不含 PyTorch。
在 Python 3.12 独立虚拟环境里，下列命令安装与专项 CI 对齐的 CPU 版，并执行课程测速入口的预检（不训练）：

```sh
python -m pip install --only-binary=:all: --index-url https://download.pytorch.org/whl/cpu torch==2.11.0
python -m experiments.curriculum_benchmark cpu1
```

CUDA 环境请按 [PyTorch 官方安装说明](https://pytorch.org/get-started/locally/)另行选择适配的构建。
GitHub 的 Arch 检查使用持续更新的用户态镜像和软件包，每次记录镜像摘要与包版本；这验证滚动兼容性，不是固定环境重现。专门的 PyTorch CI 使用 CPU 构建，不证明 CUDA 能实际运行。

## 看懂训练过程

1. 打开 [experiments/ball.py](experiments/ball.py)，找到 `axis_step` 和 `episode`。模拟器知道球的真实速度，模型只能根据相邻两帧估计位移。
2. 在 [first_model.py](first_model.py) 里找到 `features`。三个输入分别是归一化位置、上一步位移和即将执行的动作。横纵轴共享同一网络，每轴的输出是 −3 到 3 的七种位移之一。
3. 查看 `training_data`。256 条轨迹各有 64 个动作，第一步用于得到第二帧。每条轨迹剩下 63 次可学习的转移，因此共有 256 × 63 × 2 = 32,256 个单轴样本。
4. 在 `evaluate` 里看球怎样走完 30 步。模型只看前两个真实位置，之后反复使用自己的预测。对 100 条独立测试轨迹分别计算指定步的欧氏距离，再求平均。

## 云端记录

复测使用 Python 3.12.14 和[固定版本的依赖](lesson-requirements.txt)。模型有两个 32 单元的 ReLU 隐藏层，使用 Adam，批量为 256，初始学习率为 0.005，随机种子为 42。耗时仅统计单线程限制下的 `fit` 调用，未计入启动、生成数据和评测。不同机器的耗时与数值可能不同。

| 运行 | 轮数上限 | 实际轮数 | 训练秒数 | 1 步 | 5 步 | 15 步 | 30 步 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 初试，达到上限时仍未收敛 | 60 | 60 | 5.02 | 0.0700 | 0.6039 | 2.5503 | 5.7999 |
| 提高轮数上限 | 150 | 69 | 5.45 | 0.1161 | 0.7994 | 2.3482 | 4.0760 |
| 复测并导出权重 | 150 | 69 | 5.66 | 0.1161 | 0.7994 | 2.3482 | 4.0760 |
| [实验 00 的动作条件经验表](results/baseline.json) | — | — | — | 0.0100 | 0.4043 | 1.9072 | 3.5956 |

误差单位为网格距离，越低越好。前两次的数字从终端输出整理，当时没有保存权重。本目录链接的权重和损失曲线来自第三次运行。三次均使用同一随机种子，不能用作跨种子稳定性证据。

**值得观察的现象**是训练到 69 轮后，单步误差比 60 轮时更大，30 步误差却更小。仅看单步指标会漏掉这个变化。经验表在这组离散数据上仍然领先。这项实验只检验坐标预测，没有测试图像编码、JEPA 或 GPU 显存占用。

## 动手做三个对照

在装好依赖的虚拟环境中运行以下命令，分别保存输出。

```sh
python3 first_model.py --max-iter 60 --output runs/limit60
python3 first_model.py --max-iter 150 --output runs/limit150
python3 first_model.py --seed 7 --output runs/seed7
```

- **比较训练轮数**。60 轮可能出现收敛警告，记录两组结果，看短期和长期误差如何变化。
- **比较随机种子**。切换种子会同时改变训练数据、测试数据和网络初始化。每次都用当次的经验表作对照。
- **移除动作信息**。把 `features` 中第三列的 `action` 换成 `np.zeros_like(action)`，重新训练到新目录。比较神经网络的第 1 和第 30 步误差。脚本中对照的经验表仍保留动作输入。

再想一想，球反弹后相邻两帧的位移为什么可能不同于当前速度？如果多给一帧历史，你会怎样验证它是否有用？
