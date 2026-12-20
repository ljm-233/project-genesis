# Genesis V6 · 训练时多看两步，能让自主预测更稳吗？

[观察与记忆研究路线](genesis-memory-roadmap.md) · [V6 系列后续设计](motion-v6-series.md) · [English roadmap](genesis-memory-roadmap.en.md)

> V6 已通过实机预检。继续使用原提交 `dc3fc508c85e15bfad055536526543f4b0cb826c` 的干净工作树。下一节点为手册第 2 节。后续设计不改变本轮训练或评分。

**English summary.** Compare D (three supervised steps) with F (five) after the same 1,000 one-step updates. Keep the first target at 80% and share the remaining 20% equally among later targets. Both arms see two real inputs only. Five paired seeds, 2,000 updates per run, equal windows but different compute. Freeze the independent readouts before the single CPU evaluation. Retain V5 gates and separately count recoveries and lost answers over all windows. This tests a training schedule on an in-horizon task, with no claim about longer rollouts.

[上轮空白响应诊断](motion-v5-2.md)没有达到跟进门槛。V6 从 D 重新出发，只改变后半程的监督安排。问题是，在固定首步权重和更新数时，将后续监督分配到 H2–H5，能否改善 H5，同时保住短期精度和慢球覆盖？

## 冻结的实验设计

| 组 | 更新 1–1,000 | 更新 1,001–2,000 的逐步 MSE 权重 | 每次目标帧 | 每次循环状态更新 |
|---|---|---|---:|---:|
| D | H1 全权重 | 80% / 10% / 10% | 64,000 | 96,000 |
| F | H1 全权重 | 80% / 5% / 5% / 5% / 5% | 96,000 | 128,000 |

- 每窗 7 帧，相隔 1 秒。原 SpatialWorldModel 只接收前两帧灰度图。之后一直用自己的特征和循环状态，梯度贯穿全部预测步。未来帧只送无梯度的 EMA 编码器。原 VisualObjective 的逐步特征 MSE 按表直接求加权和。无动作、外力、碰撞、坐标输入、状态对齐、空白扣除或外部记忆。
- 种子 1–5 各自从零初始化。奇数种子先 D，偶数先 F。两组同初始化、同批次顺序、同训练窗。中点在线模型和 EMA 的哈希必须逐对一致。中途保留优化器和 EMA。40 轮，批量 16，AdamW，学习率 0.001，权重衰减 0.01，梯度范数裁剪 5，EMA 0.99。GPU 确定性 FP32，串行 10 次，共 20,000 次更新。
- F 的目标帧总数多 50%。记录阶段墙时、CUDA 事件耗时、窗与目标帧吞吐、每次 PyTorch 峰值分配和保留量。F 同时降低 H2/H3 权重、增加 H4/H5 监督。结论只适用于这两套训练安排。即使通过，也需另测超出训练时长的推演。

### 数据与隔离

沿用半米格、64×64 渲染器。8 个新家族中心见 motion_v6_data.ANCHORS，单位米。每家族末帧中心为锚点附近 5×5 格，每格沿四个轴向以 0.5 或 1 m/s 运动。从 t=0 向前后生成 t=−1 至 5 的完整轨迹，每家族 200 窗。用精确物理求解器逐步核对。

一次随机抽取整家族，训练 4 家族 800 窗，读出校准 1 家族 200 窗，考试 3 家族 600 窗。每档速度 300 窗，共 300 对同末帧和 120 对同早帧。家族之间所有时刻像素零交集。按顺序汇总逐帧 SHA-256，阶段读取时复核。训练全部结束后，按每个冻结模型单独使用校准家族的 25 张不同末帧拟合原模板读出器。

公开预检遍历未分区的候选几何。1,600 个输入对唯一，与 V1–V5 旧候选域任意相邻有序对无重合。相对旧输入帧集合，新输入单帧零重合。扩大到旧域所有画面，新输入有 160/520 张重合，未来有 1,440/1,800 张重合。旧图像出现过，不能声称全像素新颖。旧计划、试卷和权重均不参与。

## 验收与停线

沿用 [V5 评分器](../experiments/motion_v5_score.py) 的绝对和配对规则，候选组改名 F。退出码 0 仅表示执行完成。

1. **五步稳定**。每组单独判定，5 个种子各步都须通过。每步主模型与对照完整，主模型潜变量有限，真实帧读出、像素匀速和解析误差为零。两类方向双对率均 ≥90%，慢快各档 R ≤0.25，整体 R 比静止、重复末帧和互换早帧各低至少 0.25。R 是逐题位置误差除以真实累计位移后取平均。ES 从真实历史重做第二步，只用于诊断。
2. **F 对 D 的配对收益**。全部种子各步对照齐全。每对 H1 都过线，F 平均误差最多增加 0.01 m，两类双对率均 ≥98% 且各最多下降 1 个百分点。H3 最多增加 0.025 m，D 达标时 F 也须达标。慢球每步有效数不得降低。H5 至少 4/5 对各少错 ≥0.05 m，且五种子平均误差相对 D 降低 ≥20%，要求 D 均值大于零。
3. **缺答和解释**。不在有效子集上重算 MAE/P95/R。H5 单列可比数，不可比不算输赢，缺任一对即不报正式平均降幅。另报各档五步步幅全对、首次错误、步幅向量误差和拒答。paired_counts 按种子、速度、H1–H5 对齐同一窗口，固定分母 300。位置命中为误差 ≤0.25 m。gained_hit 和 lost_hit 分开计，new_answer 是恢复作答，recovered_hit 是其中定位正确的数量。缺答不能算静止。诊断不改变正式判定。
4. **停止**。任何锁、预算、预检、基线异常都停下核查。两项正式结论分开报。若仅后段局部改善，保留 D 作对照，先查短期退步、覆盖和轨迹保持。若 F 仍不稳定，下一轮优先研究预测结构。不得依据本次成绩重抽、改阈值或换读出器。

## Dot 执行手册（Arch / fish）

每节独立执行，完成一节即暂停回报，等确认再继续。使用独立干净工作树和交接指定的完整提交。首次输出的摘要单独存为只读，复核文件后一律从独立记录取值。失败保留现场，禁止自动重跑或覆盖。分卷、预测、权重、读出器及清单留在本机。

### 1. 专项测试和 CUDA 零更新预检（已完成）

先核对 HEAD 和工作树。测试只用临时合成夹具，含缩小版更新。CUDA preflight 不创建优化器、不分卷、不读存档。无参数默认 CPU 预检。

```fish
set py /home/link/trainvenv/bin/python
git rev-parse HEAD
git status --short
$py -B -m unittest discover -s tests -p 'test_shared_visual_v6.py' -v
and $py -B -m experiments.motion_v6 preflight --device cuda
```

要求 8/8 无跳过，两个退出码为 0。共同前缀、重复梯度、第五步回传前四步、未来只作目标四项为 true。加权样例 2.0，optimizer_updates=0。核对上述像素审计和设备，回报完整预检 JSON。

### 2. 分卷一次

```fish
set root /home/link/genesis-motion-v6-private
$py -B -m experiments.motion_v6 prepare --root "$root" --device cuda --execute-prepare
```

要求新目录位于仓库外。保存 plan.json 首次摘要。核对家族数、帧摘要、预算后暂停。

### 3. 正式训练及读出校准一次

```fish
read -P 'Original plan.json SHA-256 > ' pin
$py -B -m experiments.motion_v6 train --root "$root" --device cuda --pin "$pin" --execute-train
```

保存 frozen.json 首次摘要。核对 10 次训练、5 对中点、10 个权重文件和 10 个读出器。回报阶段损失及资源后暂停。

### 4. 封存评分一次

```fish
read -P 'Original frozen.json SHA-256 > ' frozen
$py -B -m experiments.motion_v6 score --root "$root" --pin "$pin" --frozen-pin "$frozen" --execute-score
```

CPU 单线程。独立保存 score/handoff.json 与 score/manifest.json 的首次摘要。逐项核验清单中的汇总和 10 份预测。只回传聚合 handoff.json、提交、退出码、摘要和核验结果。停在此处，不合并。
