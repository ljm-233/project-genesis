# 视觉运动 V3 · 先练一步，再加入第二步监督

基于 [V2](motion-v2.md) 的 `55f771849916cd49f38e38a48921cedf0c5339da`。假设是先练一步，再把第二步的损失权重设为 20%，可能保住第一步辨速能力并改善后续步幅。本协议不包含 V3 正式成绩。

**English summary.** A and B reproduce the one- and two-step objectives on a new spatial split. C follows A for 1,000 updates, then weights the two individual losses 80/20 without resetting training state. The primary comparison is C against A. B is a replication control. Confusion rates are exploratory. Run only the public preflight before approval.

## 当前交接 · 只做 RTX 5060 预检

在锁定提交的干净独立工作树根目录使用 fish。先核对 HEAD 和工作树，错误就停，不回退到 CPU。

```fish
set py /home/link/trainvenv/bin/python
git rev-parse HEAD
git status --short
env CUBLAS_WORKSPACE_CONFIG=:4096:8 $py -B -m experiments.motion_v3 preflight --device cuda
```

回传提交、退出码和 JSON。应为指定 GPU、FP32、确定性开启、8 个家族和 1,600 个有序输入。交叉家族重叠、历史输入帧重叠、优化器更新均为 0。历史未来帧重复 800/1,800，见下文。前缀一致、梯度可复现、第二步有梯度回到第一步，权重算例 1.4。这里只用公开几何和额外的预检锚点。不做正式抽签、训练、评分或读取旧文件。无参数默认 CPU 预检。

开发回归单独运行。单元测试使用额外的临时合成样例，每次只更新两步，和设备零更新预检分开。

```sh
python -B -m experiments.motion_v3 preflight --device cpu
OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 python -B -m unittest discover -s tests -p 'test_shared_visual_v3.py' -v
```

## 隔离范围

- 继承 V2 的球、灰度渲染、半米网格、1 秒间隔、无接触和无动作。每个家族围绕锚点取横纵偏移 −1 至 1 米，间隔 0.5 米。四方向 × 两种速率（0.5、1 m/s）× 25 个末帧位置。窗口覆盖 t=−1…5。
- 候选锚点按米取 {12,28,44} × {20,36,52}，去掉预检点 (28,36)。按整家族私下抽签 4/1/3 后再切窗。训练 800，校准 200 取 25 张独特末帧，考试 600，含同末 300 对及同早 120 对。逐步检查精确物理、输入唯一性、帧字节跨家族互斥，并锁定逐帧 SHA-256 摘要的有序汇总。
- V3 各家族之间所有时刻的帧互斥。两张历史输入中的每张都与 V1/V2 公开候选域的所有时刻、V1 亚像素对照和 V2 预检家族互斥。**历史输出位置可以重合**。V3 公开候选域在第 1–5 步共有 1,800 张不同的目标图，其中 800 张在旧公开域中出现过。这个统计按不同帧计数，不是正式考试题数。V3 从零训练，旧存档不参与任何步骤。
- 本轮检验新位置上的运动历史。原有速度、方向和局部平移模式仍然存在，不能宣称学会了任意速度或从未见过的物理规律。

## 配对设计与预算

| 组 | 更新 1–1,000 | 更新 1,001–2,000 | 每种子目标帧 | 含历史状态更新次数 |
|---|---|---|---:|---:|
| A | L₁ | L₁ | 32,000 | 64,000 |
| B | (L₁+L₂)/2 | (L₁+L₂)/2 | 64,000 | 96,000 |
| C | L₁ | 0.8L₁+0.2L₂ | 48,000 | 80,000 |

L₂ 只对应第二步。L₁=1、L₂=3 时 C 后半段为 1.4。保留 V2 的 SpatialWorldModel 和 VisualObjective 的 EMA 目标编码器，辅助方差权重为零。V3 直接计算特征均方误差，省去 V2 的额外方差诊断。测试逐项对照 V2 A/B 损失和梯度。预测器只看两张历史图，第二步回送第一步预测和内部状态，梯度不断开。未来真图只供无梯度目标编码器使用。

种子 1–5，每组从零开始，按 ABC、BCA、CAB、ACB、CBA 串行运行。每个种子锁定同一初始化和洗牌序列（1000+种子），各臂独立 AdamW，学习率 0.001、权衰减 0.01、裁剪 5、EMA 0.99。批量 16，每轮 50 次，共 40 轮。每批更新优化器与 EMA 各一次。C 切换时不重置模型、EMA、优化器和样本顺序。校准前及评分前核对 A 和 C 的中点在线权重与 EMA 哈希。全部 15 次训练共 30,000 次优化更新。

每半程报告各步平均损失、末批损失、墙时、CUDA 事件耗时和吞吐。全程另报 PyTorch 峰值 allocated / reserved、各臂训练循环时间比和总墙时。中点哈希不计入循环计时。同更新数并非同算力，勿将耗时比当作 FLOPs 比。

## 判定和停止条件

主比较 **C 对 A**。另列 B 对 A 复核 V2 现象，B 的失败不会改变 C 的判定。两项对比独立复用 V2 判据，事后不得改选主比较。只对最终模型独立校准读出器，全部冻结后单线程 CPU 一次评分，主路径连续走五步，不补真帧。ES 以真实第 0、1 帧重做一步，只用于诊断。

1. 比较双方所有种子各步主模型与原消融完整覆盖、潜变量有限、真实帧读出与像素匀速和解析误差均为零。双方一步通过原线。候选组每种子第一步误差较 A 最多增加 0.01 m，两类方向双对率均至少 98%，下降不超过 1 个百分点。共同前提未过，禁止采用。
2. 第二步至少 4/5 对同时满足慢速 R ≤0.25 且较 A 下降 ≥0.10，快速 R ≤0.25 且较 A 最多增加 0.03。第五步至少 4/5 对平均欧氏误差降低，五种子均值相对 A 至少下降 20%。前提和两项都通过才有 paired_benefit。
3. stable 单独判定。每个种子的每一步都过原线，包括两档 R ≤0.25、两类双对率 ≥90%、总 R 分别比静止、重复末帧、互换早帧低至少 0.25，覆盖和精确对照满足要求。记录首次失败步。
4. 探索性指标沿用 V2.1。按真实方向投影相邻预测之差，第一步从观测位置量，ES 从真实第 1 步量。正向且无侧移的半米、一米和其他三档互斥。混淆率分母为该速度组全体，快球算成半米、慢球算成一米分别统计。按种子报告第一步和 ES 的 C 减 B，负值表示这类混淆减少，还须检查侧移、停留和总误差。缺答的组不算位置误差，缺少相邻端点不算步幅或混淆率。C 同时改变了时序和权重，不能从胜负单独推断原因。

## 后续阶段 · 另行授权后分段执行

每步在同一干净提交执行，私有目录放在仓库外，创建前必须不存在。独立保存每次首次打印的 SHA-256。不要重抽、重算锁替代原值、覆盖目录或上传私人存档。任一异常先停。当前只做上方 preflight。

```fish
set root /home/link/genesis-motion-v3-private
env CUBLAS_WORKSPACE_CONFIG=:4096:8 $py -B -m experiments.motion_v3 prepare --device cuda --root "$root" --execute-prepare
```

```fish
read -P 'plan.json SHA-256 > ' pin
env CUBLAS_WORKSPACE_CONFIG=:4096:8 $py -B -m experiments.motion_v3 train --device cuda --root "$root" --pin "$pin" --execute-train
```

```fish
read -P 'frozen.json SHA-256 > ' frozen
$py -B -m experiments.motion_v3 score --root "$root" --pin "$pin" --frozen-pin "$frozen" --execute-score
```

退出码 0 代表命令完成。正式结果查看 score/handoff.json 的 comparisons.C_vs_A.verdict。仅回传 handoff.json 聚合。独立保存评分时打印的 handoff.json 和 manifest.json 原始哈希。清单覆盖汇总及 15 份预测文件，留在本机。
