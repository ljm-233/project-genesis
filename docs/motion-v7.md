# Genesis V7.0 · 遮挡与记忆保持

[本轮及后续发现](motion-v7-findings.md) · [V7.1.0](motion-v7-1-0.md) · [研究路线](genesis-memory-roadmap.md) · [V6.2.1 实机结果](motion-v6-2-1.md#实机结果与下一步) · [执行入口](../experiments/motion_v7.py) · [评分代码](../experiments/motion_v7_score.py)

**问题**　模型见过一次缺帧后，能否只根据图像，在一秒遮挡后分清两条来向相反的轨迹，并预测正确落点？本轮只把单帧遮挡作为主要比较。更长遮挡测迁移，先不接外部检索。

**English summary.** Train two fresh, matched F6 models per seed. In the second half, replace only frame six with a uniform gray image on half the mixed arm presentations. Test both models on masked, uninterrupted and externally timed free rollouts. The primary endpoint is paired localization after one masked frame. Gaps of 2, 4 and 8 frames are unseen diagnostics. No private data or earlier checkpoints are required.

## 时间轴和隔离

每秒一帧。64 m 方场内半径 1 m 的球以 0.5 或 1 m/s 沿四个轴向匀速运动，无接触、外力、动作。14 帧母轨迹从 −4 到 +9 秒。最后共同可见时刻记作 0。每对的两个球此时位置和速率相同，运动方向相反。举例，两个球在 x=20 m 处分别向左、向右以 1 m/s 运动，遮住第 1 秒后，第 2 秒正确位置分别为 18、22 m。

| 遮挡帧数 k | 对应遮挡时刻 | 预测时刻 | 用途 |
|---:|---|---:|---|
| 0 | 无 | +1 s | 常规预测保护 |
| 1 | +1 | +2 s | 唯一主比较 |
| 2 | +1 到 +2 | +3 s | 未训练时长 |
| 4 | +1 到 +4 | +5 s | 未训练时长 |
| 8 | +1 到 +8 | +9 s | 未训练时长 |

[数据生成](../experiments/motion_v7_data.py)先按空间家族分卷。同源方向、遮挡时长、消融和训练变体始终归属同一区。每家族 25 个位置 × 2 档 × 4 向，共 200 窗。训练、独立读出校准、封存评测分别为 4/1/3 家族，即 800/200/600 窗。考试每速度 150 对，共 300 对。抽签只执行一次。分区哈希覆盖母轨迹、五帧前缀、训练所用 11 帧和五个目标时刻。

预检审计全部 1,600 段可见前缀唯一，3,080 张不同真实画面在家族之间零重叠，与公开中心夹具也零重叠。灰度 127 整屏遮挡为唯一共享输入常量，单独登记哈希。清零及近期对照刻意制造重复后缀。相对可从仓库重建的 V1–V6.1 公开候选域和中心夹具，有 2,112 张真实画面及 284 段五帧前缀重合。历史计数包含旧轨迹上的滑动片段，未覆盖本机 V6.1.1 全部采样表。新模型均从零开始。结论限于本次独立家族，不能声称全部画面从未出现。

## 训练与预算

[训练实现](../experiments/motion_v7_train.py)复用 V6.1 的 F6 网络、EMA 视觉目标和训练循环。每次输入 −4 到 +1 秒的六张图，预测从 +2 秒开始。模型只收图像。训练既不给真值坐标和速度，也不给遮挡标志。被遮住的 +1 秒真图不参与该样本的预测或损失。+2 至 +6 秒的目标仅送入停止梯度的 EMA 编码器。后续预测逐步接回自身特征。

| 组 | 前 1,000 次更新 | 后 1,000 次更新 | 每次训练被遮挡的窗口 |
|---|---|---|---:|
| clear | 全可见，单步监督 | 全可见，五步监督 | 0 |
| mixed | 同 clear | 半数窗口只把第六帧换为灰图，五步监督 | 8,000 |

种子 1–5，奇数先 clear，偶数先 mixed。两组初始化、底层轨迹、批顺序和目标一一对应。后半程每两轮按种子独立打乱配对，首轮抽一半对遮挡、次轮取补集。正反方向总是一起处理。每条轨迹在后半各看 10 次完整、10 次遮挡版本。计划锁定两种索引序列。中点在线与 EMA 摘要必须逐对相同。

沿用确定性 FP32、AdamW、学习率 0.001、权重衰减 0.01、梯度裁剪 5、EMA 0.99、批量 16、40 轮。后半损失权重为 80/5/5/5/5%。每次 2,000 更新、32,000 窗、192,000 个输入帧、96,000 个目标帧、256,000 次循环更新。合计 10 次训练、20,000 次优化更新。两组计算图相同，分别记录资源。每个冻结模型只用校准家族 t=0 的 25 张不同图构造原 V6.1 半米网格读出器。

## 同一落点的对照

两组各测下列路径。每条轨迹从零状态开始，所有分支都预测 t=k+1。任何分支都不能看目标帧。真实帧读出只作离线基线。

| 路径 | 证据和处理 |
|---|---|
| masked | 五张可见图后接 k 张灰图，再预测一步。clear 是原始遮挡，mixed 是遮挡训练。 |
| free | 从五张可见图直接自主推演 k+1 步。实验者已知缺帧区间，复用 V6.2.1 的 D 思路。 |
| visible | 接收真实观察直到 t=k，再预测一步。用于检查一般视觉能力。 |
| reset | k≥1 时从零重放 t=0 和全部灰图，移除更早的运动证据。 |
| recent | 只重放最后两张输入。k≥2 时两张都是灰图。 |

k=0 的 masked、visible、free 必须相同。k≥1 的 reset 和 recent 同对输出必须相同，双对数为零，否则停止。核对真实帧冻结读出、可见前缀末两图的像素匀速外推和解析解全命中，静止外推零命中。网格间距 0.5 m，命中半径 0.25 m，在本卷上命中就是位置精确相同。

## 事先锁定的判读

主指标是双对率，即同对两题均命中占全部配对的比例。拒答计入分母。下列阈值是本轮选择的工程验收线。每个种子必须同时满足全部条件，至少 4/5 个种子才判 primary_pass。

- k=1 时 mixed 的 masked 双对率至少 30%（90/300），双答覆盖至少 95%（285/300）。
- 相对 clear 的 masked，双对净增至少 10 个百分点（30 对），慢快各净增至少 6 个百分点（各 9 对）。
- 常规预测保护覆盖 k=0 的 visible、k=1 的 visible 和 free。每项两组都须全覆盖，mixed 双对率最多下降 5 个百分点（15 对）。

逐种子、逐速度列出真实分母、命中、双对、方向、双答、拒答和边缘次数。MAE 与 P95 仅在对应组全覆盖时报告。配对变化 training 为 mixed 减 clear 的 masked，bypass 为 mixed 的 masked 减 free，history 为 mixed 的 masked 减 reset。分列新增、丢失、恢复作答带来的命中及拒答造成的丢失。Handoff 中 k=0 无 history。不同种子复用同一试卷，勿当成独立新题。

长遮挡只画保持曲线，不用于选择种子或改写主结论。如果 free 也同样下降，先考虑一般推演误差。如果 visible 也差，先查视觉和读出。如果只有 masked 下降，优先检查连续遮挡的更新。固定灰图可能被学成特殊信号，成功也不证明能识别任意遮挡。16 帧、额外速度预测与检索留待后续，当前轨迹只保证到 +9 秒无接触。

## Dot 执行手册（Arch / fish）

用独立干净工作树，所有阶段都保持同一完整提交和 PyTorch 版本。首次交接只做第 1 节。每一节后暂停，收到下一阶段指令才继续。出现非零退出码、缺锁或摘要不符时立即保留现场，不覆盖、不自动重跑。只交接聚合、版本、资源与摘要。旧存档、权重与考试留在本机。

### 1. 专项测试与 CUDA 零更新预检

确认 HEAD 与交接一致，git status 无输出，再运行第二段。

```fish
set py /home/link/trainvenv/bin/python
git rev-parse HEAD
git status --short
```

```fish
$py -B -m unittest discover -s tests -p 'test_shared_visual_v7.py' -v
and $py -B -m experiments.motion_v7 preflight --device cuda
```

要求 10/10 无跳过，退出码均为 0。只有专项测试在临时目录做两个各 4 步的合成训练。预检本身不创建优化器、不分卷。核对 RTX 5060、单线程、确定性 FP32，上述公开审计数，optimizer_updates=0，masked_per_window=10，布尔检查全为 true。梯度检查在选定设备进行，评分路径的检查使用 CPU。交回完整提交、退出码与完整预检 JSON。**停在这里。**

### 2. 单次正式分卷

```fish
set root /home/link/genesis-motion-v7-private
$py -B -m experiments.motion_v7 prepare --device cuda --root "$root" --execute-prepare
```

仅用仓库外的全新目录。保存首次 plan.json SHA-256，独立设为只读并核对。复核各分区的母轨迹、前缀、训练片段和五个目标摘要（各 8 项）、4/1/3 家族、共同顺序与预算。暂停。

### 3. 正式训练与独立校准

```fish
read -P 'Original plan.json SHA-256 > ' pin
$py -B -m experiments.motion_v7 train --device cuda --root "$root" --pin "$pin" --execute-train
```

核对 10 次训练、5 对中点在线与 EMA 一致、10 份权重和 10 份读出器哈希。独立保存首次 frozen.json SHA-256 为只读并核对。报告分阶段损失、墙时、CUDA 事件耗时、吞吐、整次训练的 PyTorch 分配与保留峰值。暂停。

### 4. 单次封存评分

```fish
read -P 'Original frozen.json SHA-256 > ' frozen
$py -B -m experiments.motion_v7 score --root "$root" --pin "$pin" --frozen-pin "$frozen" --execute-score
```

评分固定 CPU 单线程，不指定 CUDA。独立保存首次 handoff.json 与 manifest.json SHA-256，复核 11 项清单（聚合与 10 份本机预测）。回传 handoff.json、摘要、版本与退出码。不得重评或合并。
