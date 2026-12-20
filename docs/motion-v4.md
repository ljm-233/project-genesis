# 视觉运动 V4 · 把监督延伸到第三步

基于 [V3](motion-v3.md) 的 `74755ae2715678ccf7d679eb0a8e33871902a566`。V3.1 的快球在第 2→3 步有 1,299/1,500 次半米与一米互换。V4 检验从第二步挪出一半损失权重给第三步之后，能否提高正确步幅的连续保持率，同时保留首步精度。本页不含 V4 正式成绩。

**English summary.** All arms train one step for 1,000 updates. A stays there, C uses 80/20 and D uses 80/10/10 for the next 1,000 updates. D versus A retains the historical gates. D minus C tests the change in behavior descriptively. A lower switch rate alone can also mean stopping. Use only the public preflight until separate approval.

## 当前步骤 · 只预检设备

Dot 在指定提交的独立干净工作树根目录用 fish 执行。先核对提交、工作树和 V3 已验收的环境。任一不符就停。无参数时只做 CPU 预检。

```fish
set py /home/link/trainvenv/bin/python
git rev-parse HEAD
git status --short
env CUBLAS_WORKSPACE_CONFIG=:4096:8 $py -B -m experiments.motion_v4 preflight --device cuda
```

回传提交、退出码和 JSON。预期 RTX 5060 Laptop、确定性 FP32，8 个家族，1,600 个唯一输入，inter_family_overlap、historical_input_frames、optimizer_updates 均为 0。目标图重叠见下节。matched_prefix、gradients_repeat、third_to_both 均为 true，weighted_example 为 1.6。预检检查三种训练目标的共同预测前缀、同设备重复梯度、第三步损失到两个早期增量的梯度、目标分支无梯度。只读公开几何，不抽签、不读取私有文件。

开发用 CPU 回归与零更新设备检查分开。测试中的临时三家族合成样例每次只更新两步，分别在训练目标切换前后执行一次。

```sh
python -B -m experiments.motion_v4 preflight --device cpu
OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 python -B -m unittest discover -s tests -p 'test_shared_visual_v4.py' -v
```

## 数据和适用范围

使用与 V3 相同的无外力、无接触匀速球，四方向，两档速度 0.5 和 1 m/s，间隔 1 s，64×64 灰度。取 {20,36,52} × {12,28,44} 米，去掉预检点 (36,28)。每锚点横纵各取 −1 至 1 米的五个半米格偏移。每家族 25 个末帧位置，200 窗，t=−1…5。私下整家族抽签后再切窗。训练 4 家族 800 窗，校准 1 家族 200 窗取 25 张不同末帧，考试 3 家族 600 窗，含同末 300 对、同早 120 对。

候选域逐窗检查精确求解器、顺序帧哈希、配对、重复有序输入和不同家族之间所有时刻的帧重叠。两张输入图各自与 V1–V3 公开候选域全部时刻、V1 亚像素对照和 V2/V3 预检家族均无交集。五个目标时刻与历史域重合的不同图数依次为 0、160、480、800、800，跨时刻去重共 800/1,800。不要把逐步数量相加或解释为正式试卷重复率。锚点是 V3 锚点的转置，任务保留平移和对称模式，只考新位置上的历史，不能据此声称能外推到新速度。模型全部从零开始。

## 训练协议

| 组 | 第 1–1,000 次 | 第 1,001–2,000 次 | 每种子目标帧 | 含历史的状态更新 |
|---|---|---|---:|---:|
| A | L₁ | L₁ | 32,000 | 64,000 |
| C | L₁ | 0.8L₁ + 0.2L₂ | 48,000 | 80,000 |
| D | L₁ | 0.8L₁ + 0.1L₂ + 0.1L₃ | 64,000 | 96,000 |

三组读取同一份五帧剪辑，仅前两帧进入预测器。复用 V3 的 loss_terms 与 phase。Lₕ 是第 h 步单独的特征 MSE。取 L₁、L₂、L₃ 为 1、3、5 时，D 后半程损失为 1.6。未来帧只进入无梯度 EMA 目标编码器。自由回送预测特征和状态，无真实补帧、动作、速度或坐标监督。每个批次重新从两张图开始推演，批内各步梯度连通。

种子 1–5 按 ACD、CDA、DAC、ADC、DCA 串行执行。每个种子锁定同一初始化和洗牌序列（1000+种子）。各组独立 AdamW，学习率 0.001，权衰减 0.01，梯度裁剪 5，EMA 0.99。批量 16，40 轮，每轮 50 次更新，每批反向、优化和 EMA 各一次。切换时不重置优化器、在线模型或 EMA。校准前和评分前检查三组中点的在线参数和 EMA 哈希一致。总预算 15 次训练、30,000 次更新。分半程报损失、吞吐、墙时和 CUDA 事件，另报整次 PyTorch 显存峰值和耗时比。相同更新数不等同于相同算力。

## 如何判定

先冻结全部 15 个最终模型，各自在同一独立校准区拟合固定读出器。全部锁定后才进行一次单线程 CPU 评分。主路径从两张观测连续走五步，ES 重做第二步仅用于诊断。

1. **正式比较 D 对 A**，另列 C 对 A。复用 [V3 的正式判据](motion-v3.md)。共同前提包含五种子各步主模型和消融覆盖、有限潜变量、真实帧读出与像素匀速和解析参考零误差、首步过线。候选首步误差最多增加 0.01 m，两类双对率各 ≥98% 且最多下降 1 个百分点。
2. 第二步至少 4/5 对同时满足慢速 R ≤0.25 且比 A 下降 ≥0.10，快速 R ≤0.25 且最多增加 0.03。第五步至少 4/5 对平均误差降低且五种子均值至少下降 20%。全部满足才有 paired_benefit。stable 仍要求五种子逐步通过原线，含两速 R 各 ≤0.25、两类双对率各 ≥90%、总体 R 比静止、重复末帧、互换早帧各低至少 0.25，并满足覆盖和精确对照。报告首次失败步。
3. **直接比较 D 与 C**。看 exploratory_D_minus_C 的逐种子位置误差差、两档五步保持率差、完整数差、第三步速度混淆差、四个相邻步换档率差。第二个元素对应第 2→3 步。优先看快球该处换档是否减少，同时检查是否转为停留、侧移、后退、拒答或持续走错档。报告慢球及第 3、5 步的位置代价。D 对 A 过线也不能代替 D 对 C 的证据。监督时域、第二步权重和计算量同时改变，不能单独归因。
4. 单列 model_ok_without_ablations（保留主模型、静止与精确参考条件）、ablation_coverage_ok 和 history_margin_ok（与两种消融的 R 差，无法判断时为 null）。这些字段不改写正式门槛。缺答的组不报选择性误差，配对缺失不补均值。

## 时间诊断字典

每种子每组按速度输出 trajectories。以观测末帧为起点，后续步幅只用相邻预测之差。V3 的 motion 保留有符号沿向偏差、步幅和绝对侧向误差。四张稀疏转移矩阵依次为 1→2、2→3、3→4、4→5，键如 F05>F10，未出现的格子为 0。每张矩阵总计 300，包含缺失。优先分类 MISS（任一端点缺失）、SIDE（有侧移），再分纯前向 F05、F10、STOP、BACK、OTHER。switches 只合计两个方向的 F05↔F10。任一端点缺失时保留计数与 linked，但不报该组 switch_rate。

首个非正确步幅按最早出现的错误或缺失分别记录。此前无错但先缺失的轨迹归入不确定，之后恢复也不追认首错。correct_all_5 是连续五步全对的条数。confirmed_rate 用全组为分母，表示能够确认的比例，单列 complete 和缺失。它和原有稳定门槛是不同指标。

**量化敏感性**。固定精确起点，对每个坐标的相对位移 xₕ 检查所有区间 [(xₕ−ε)/h, (xₕ+ε)/h] 是否有公共速度，两轴都要有解。ε 取 0、0.25、0.5 米。0.25 对应最近半米舍入的最大单轴偏差，边界平局也算可能。每档报 compatible、incompatible 和共同的 unknown（有缺失）。此检验仅说明存在某个恒定二维速度与输出相容，速度可能是错的。模板读出未必服从最近舍入，不能据此认定内部速度或定位唯一根因。

## 后续阶段 · 每步另行授权

以下供后续本机操作。当前预检到此停止。私有目录位于仓库外，父目录已存在。所有阶段使用相同干净提交。首次打印的摘要各自独立保存，勿重算新锁替代，错误先停，勿覆盖、重抽或改阈值。

```fish
set root /home/link/genesis-motion-v4-private
env CUBLAS_WORKSPACE_CONFIG=:4096:8 $py -B -m experiments.motion_v4 prepare --device cuda --root "$root" --execute-prepare
```

```fish
read -P 'plan.json SHA-256 > ' pin
env CUBLAS_WORKSPACE_CONFIG=:4096:8 $py -B -m experiments.motion_v4 train --device cuda --root "$root" --pin "$pin" --execute-train
```

```fish
read -P 'frozen.json SHA-256 > ' frozen
$py -B -m experiments.motion_v4 score --root "$root" --pin "$pin" --frozen-pin "$frozen" --execute-score
```

保存 handoff.json 和 manifest.json 的原始哈希。清单覆盖汇总与 15 份预测。退出码 0 代表执行成功，结论查看 score/handoff.json 中 comparisons.D_vs_A.verdict。只回传聚合，所有私有材料留在本机。
