# Genesis V6.1 · 多帧观察实验执行手册

[PR #29 研究设计](motion-v6-series.md#v61) · [记忆路线](genesis-memory-roadmap.md) · [实现入口](../experiments/motion_v61.py)

**English summary.** F2, F4 and F6 see the last 2, 4 or 6 real observations of each matched trajectory. The only primary contrast is F6 versus F2. All arms learn the same five targets with the V6 F schedule. Different histories imply different recurrent costs and possibly different midpoints. All V6.1 arms use the same boundary correction for clipped templates. Use a new archive. Run only section 1 for the initial handoff. V6.2 is separate.

## 比较与审计

每条母轨迹共 11 帧，每秒一张。输入截止 t=0，F2 从 −1 开始，F4 从 −3 开始，F6 从 −5 开始。H1–H5 的正确未来完全相同。模型只接收真实历史图像。目标由独立的 EMA 编码器生成。无动作、无坐标、无额外记忆库。

每组从头训练种子 1–5，按 246、462、624、264、642 轮换组序。每次训练沿用 V6 的 AdamW、学习率 0.001、权重衰减 0.01、裁剪范数 5、EMA 0.99、批量 16、40 轮。前 1,000 次只监督首步，后 1,000 次权重为 80/5/5/5/5。训练窗口和目标数相同。按组记录计算量和耗时。

| 每种子 | 输入帧 | 目标帧 | 循环更新 | 去重历史相邻帧对 | 其中旧域相邻对 |
|---|---:|---:|---:|---:|---:|
| F2 | 64,000 | 96,000 | 128,000 | 1,600 | 0 |
| F4 | 128,000 | 96,000 | 192,000 | 2,560 | 360 |
| F6 | 192,000 | 96,000 | 256,000 | 3,520 | 840 |

每组有 1,600 条唯一历史，完整历史与旧域的重合为零。新历史单帧与旧域全部画面的重合分别为 120/520、600/1,160、1,080/1,800。未来目标帧重合为 1,080/1,800。F6 在全体题目中覆盖所有 1,800 个位置，单条轨迹始终只输入过去。家族之间所有时刻的图像无交集，与 V6.2 预留公开夹具也无交集。

### 分卷前的边缘读出修正

公开合成检查发现，旧读出器在随机初始化种子 1 上把右墙附近的 6 个真实位置从 x=62 m 读成 61.5 m。像素基线正确。旧分数的相关项只覆盖图内像素，但扣除了整块模板的平方和。例如一个边缘样例中，正确位置得分约 0.323，错误位置约 0.335。

V6.1 将读出规则锁为 `visible_template_energy`。在每个候选位置，分数为图内区域的两倍内积减去同一区域模板的平方和。将全 1 特征图与模板平方做零填充卷积，得到每一相位和位置的可见能量。完整落在图内的模板直接沿用原来的能量求和顺序。所有分支都采用同一公式，包括真实帧和消融。保持 25 张校准图、16 相位、半米网格和拒答条件。正式评分禁止根据结果切换读出器。

这项修正会影响边缘候选的排名，不能把本轮和旧轮的分数差直接归因于历史长度。只比较本轮各组。旧版代码和存档保持原样。预检使用随机模型，冻结模型仍需通过独立的真实帧读出零误差检查。

## Dot 执行顺序（Arch / fish）

沿用 RTX 5060 Laptop 和确定性 FP32 环境。在独立干净工作树核对交接指定的完整提交。每节执行后暂停，等确认再进入下一节。后续阶段必须保持同一提交。锁文件首次输出的 SHA-256 单独保存为只读并复核。缺锁、校验失败或异常退出时保留现场，禁止自动重跑和覆盖。全程不读旧存档，不合并 PR。

### 1. 当前只做专项测试与 CUDA 零更新预检

先执行版本检查，确认 HEAD 和工作树，再执行测试。

```fish
set py /home/link/trainvenv/bin/python
git rev-parse HEAD
git status --short
```

```fish
$py -B -m unittest discover -s tests -p 'test_shared_visual_v61.py' -v
and $py -B -m experiments.motion_v61 preflight --device cuda
```

专项测试要求 13/13 无跳过。仅测试会在临时目录执行缩小版合成训练，验证 F2 与原 F 的权重等价、中央夹具上的评分等价、5 个随机种子各 1,800 张公开真实帧的读出、阶段隔离和归档锁。预检只使用公开几何与随机初始化，不创建优化器，不分卷。无参数默认 CPU 预检。两项均应退出 0。

- 核对设备、版本、单线程与确定性设置。核对上表以及 8 个家族、1,600 窗、1,800 张不同图，家族交集、夹具交集、像素中心最大误差均为 0。
- checks 中 history_lengths 为 [2,4,6]，optimizer_updates 为 0。其余七项均为 true。F2 与旧版 F 的零更新预测、逐步损失和参数梯度逐项一致。三组均检查输入时序、反馈、批次重排、首步前缀、未来扰动、梯度复现和 H5 回传。
- 仅回传完整提交、测试结果、退出码和完整预检 JSON。暂停。

### 2. 单次分卷

```fish
set root /home/link/genesis-motion-v61-private
$py -B -m experiments.motion_v61 prepare --device cuda --root "$root" --execute-prepare
```

只使用仓库外的新目录。核对 4/1/3 家族分别对应训练 800、读出校准 200、封存考试 600 窗。所有版本使用同一分区、同一顺序。每个分区的 frame_sha256 含母轨迹 parent、三个 histories 后缀和 targets 五项摘要。逐帧先取 SHA-256 再按顺序汇总二进制摘要。保存首次 plan.json 摘要，核对预算后暂停。

### 3. 训练与校准

```fish
read -P 'Original plan.json SHA-256 > ' pin
$py -B -m experiments.motion_v61 train --device cuda --root "$root" --pin "$pin" --execute-train
```

核对 15 次训练共 30,000 次优化更新。同种子三组的初始化和样本顺序摘要必须一致。**中点在线与 EMA 摘要分组保存，不要求跨组相等**，从第一批开始三组观察就不同。全部训练结束后，逐模型用校准家族的 25 张不同 t=0 图拟合冻结读出器。保存首次 frozen.json 摘要，复核 15 份权重和 15 份探针。报告分阶段损失、墙时、CUDA 事件时间、吞吐和整次运行的 PyTorch 分配及保留峰值。暂停。

### 4. 只评分一次

```fish
read -P 'Original frozen.json SHA-256 > ' frozen
$py -B -m experiments.motion_v61 score --root "$root" --pin "$pin" --frozen-pin "$frozen" --execute-score
```

CPU 单线程。执行前先验锁和逐文件哈希。评分使用共同的末两帧定义 300 对同末帧和 120 对同早帧。重复末帧 K 次，交换反向伙伴的整段早期历史。仅 ES 诊断把 K 帧窗口滑到 +1 重做 H2，ES 不进入自主结果。真实帧读出、像素匀速或解析基线异常时停止判定。

- 仅 F6 对 F2 按 [V6 正式门槛](motion-v6.md) 比较配对收益，F4 用于观察中间趋势。各组独立报告五步稳定。不可比的 H5 不算胜负，缺一对不报正式五种子平均降幅。
- paired_counts 按种子列出 F6_vs_F2 和 F4_vs_F2，两档各 300 窗，H1–H5 依次排列。报告有效、命中、净增、丢失和恢复作答。命中容差 0.25 m。另看 trajectories 中的五步步幅全对、首次错误和缺失。不能从某一步的命中推断整条轨迹正确。
- 保存 score/handoff.json 和 score/manifest.json 的首次摘要。核验清单内 16 项，仅回传聚合 handoff.json、提交、退出码、摘要和核验结论。分卷、逐题预测、权重和探针留在本机。不启动 V6.2。
