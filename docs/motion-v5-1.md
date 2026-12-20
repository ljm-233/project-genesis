# V5.1 · 隐藏状态增大时，还能分清小球的运动吗？

[冻结 V5](motion-v5.md) 的实测提交为 `6bdbc978d5818479a13404adf443b945fb70f2b2`。第五步公开慢球样例上，D 和 E 的自主状态 RMS 分别约为 0.0476 和 0.3802，等长真实历史下也有类似差距。本轮分开测量无球响应、成对运动差异、门控及每步更新。沿用原有结论。仅在公开合成样例上做新推理，所有分析均为事后诊断。

**English summary.** Replay frozen V5 on the public fixture and verify all 300 state aggregates. Compare each trained pair with its untrained initialization. Analyze blank inputs, state changes, gate extremes and motion contrasts at equal starting or final positions. No new split, optimization, exam replay or change to scores.

## Dot 操作顺序

独立干净工作树，核对交接指定的 V5.1 提交。使用原 V5 Python 环境，CPU 单线程、确定性 FP32。先执行以下 fish 命令。无参数只做 self-test。

```fish
set py /home/link/trainvenv/bin/python
git rev-parse HEAD
git status --short
$py -B -m unittest discover -s tests -p 'test_shared_visual_v51.py' -v
and $py -B -m experiments.motion_v51 self-test
```

要求工作树干净、7 项测试通过无跳过、自检退出码 0。自检仅用随机初始化模型与公开模板，200 窗、状态时刻 0–5，reference_match 和 t0_control 为 true，同终点慢/快反向各 50 对、同向异速 100 对，读取存档和优化更新均为 0。测试使用一次性模拟文件。

通过后执行一次 diagnose。按本机位置设置 root，四项 SHA-256 分别从首次独立留存的 V5 记录读取。任一异常立即停止并回报，不重新计算摘要来替换锁，不重跑 V5。

```fish
set root /home/link/genesis-motion-v5-private
read -P 'Original plan SHA-256 > ' plan
read -P 'Original frozen SHA-256 > ' frozen
read -P 'Original manifest SHA-256 > ' manifest
read -P 'Original handoff SHA-256 > ' handoff
set work (mktemp -d ~/genesis-v51.XXXXXXXX)
and $py -B -m experiments.motion_v51 diagnose --root "$root" --plan-pin "$plan" --frozen-pin "$frozen" --manifest-pin "$manifest" --handoff-pin "$handoff" --out "$work/summary.json" --execute-diagnostic
and echo "$work/summary.json"
```

核对退出码 0、verified_pairs=10、reference_match=true、optimizer_updates=0。runs 须有 5 组种子 × init/D/E 共 15 行。独立留存首次打印的新摘要并核对文件。只回传提交、退出码、聚合 summary.json 和新摘要。不上传旧材料，不合并。

### 文件与回放门禁

程序核对 V5 协议及源文件摘要、原摘要之间的绑定、训练顺序、初始化、洗牌和中点配对。只读取 frozen.json、score/manifest.json、score/handoff.json 及 10 份权重和 10 份读出器。全部校验后，直接从核对过的字节加载模型。只验证原计划摘要的绑定与预测文件在清单中的名称，不打开 plan.json、试卷或预测文件，也不声称重验了这些文件的内容。只在项目和存档外新建一个输出文件。

V5 曾在公开的 (36,28) 米家族记录 public_states。本次逐一复现 10 个模型 × 2 档速度 × 5 步 × 3 种 RMS，要求与首次 handoff 中的数值完全一致。比较失败不写报告。这一检查只覆盖聚合值。init 由各种子的原始初始化生成并检查参数摘要，另与 V5 的公开诊断函数交叉验证，不加载额外训练权重。

## 如何看报告

先看 D/E 慢球 H5，逐种子核对 H1–H4 和快速组。相同种子的 init 是未训练参照。每个时刻从单个样例的状态张量计算均方根，再按窗口等权平均。所有状态序列从 t=0 到 5，共六项。t=0 已处理最初两帧，t=5 是第五次预测回灌后的状态，不是生成第五次预测之前的状态。分析某次拒答时也要看前一个状态。

### 1. 空白和扣背景

| 字段 | 输入与含义 |
|---|---|
| blank.free | 前两帧全黑，之后自由推演。模型可能自行生成非空特征 |
| blank.teacher | 每一步都重新编码全黑画面，观察持续无球输入下的循环响应 |
| by_speed → free / teacher | 原 200 窗，按 0.5 和 1.0 m/s 各 100 窗。分别自主推演和等长真实历史重放 |
| state_rms / above_blank_rms | 原始幅值、同模型同路径同时刻减去无球状态后的幅值 |
| gaps.raw / gaps.above_blank | 自主与真实历史的状态距离、两边各自扣背景后的距离 |
| valid / within_025m | 原冻结读出器报出坐标的数量、距真值 ≤0.25 m 的数量。仅 D/E 有此字段，按 H1–H5 五项排列 |

先在张量上相减，再取 RMS。两个 RMS 标量相减无法得到这个量。空白输入属于训练分布以外的对照，扣除后的差值包括小球带来的非线性效应，不能解释为独立的球位置通道。

### 2. 方向和速度

每个位置有八种历史。opposite_slow 和 opposite_fast 各比较同速反向 50 对。same_direction_different_speed 比较同向异速 100 对。两种安排均由公开几何生成，不查询旧轨迹。对照的各坐标离公开锚点最多 7 米，与 V5 正式候选域分离。

- same_start 使用相同第 0 帧。t=0 能直接检查两种历史的状态差。更晚时刻小球已经分开，距离可能来自位置。
- same_endpoint 为每个 t 单独平移两条历史，让真实终点相同。例如向右每秒走 1 m 和 0.5 m 的球若第 4 秒都到 36 m，第 0 秒分别从 32 m 和 34 m 出发。自主路径仍只得到各自开头两帧，真实终点不输入模型。这六个时刻分别构造，不能串成一条预测轨迹。真实终点相同也不保证预测终点相同。

对每对样例，分别计算自主状态差 p 与真实重放状态差 q。报告两者的平均 RMS 和余弦。共同的固定偏置会在成对相减时抵消。aligned 和 reversed 计数对应余弦大于 1e−8 或小于 −1e−8，中间为近似正交。两差值的 RMS 乘积 ≤1e−24 记 degenerate，有退化对就不报该格余弦均值。t=0 两路历史相同，余弦接近 1 是校验。随机网络也能区分不同图像，aligned 不是速度分类准确率。

### 3. 门控和饱和

从原始 transition 输出读取门和候选值。模型按 m_new = m_old + g × (c − m_old) 更新。gate_mean 是 sigmoid 门均值。gate_low 和 gate_high 是 g ≤0.05 和 g ≥0.95 的元素比例。candidate_saturated 是 tanh 候选绝对值 ≥0.95 的比例，candidate_rms 为其幅值。update_rms 是本次状态减上次状态的 RMS。阈值只用于描述；门接近 1 表示更靠近候选，不能单独判断记忆好坏。全图平均可能掩盖小球附近的局部变化。

## 如何决定后续方向

1. 若两个无球分支也出现 E 幅值增长，而扣背景后 D/E 差距明显减小，优先研究共同背景和偏置。若主要发生在空白自由路径，优先检查预测回灌。
2. 若同起点差异大、同终点差异小，先排查位置贡献。若同终点异速对的自主差向量与参照偏离，而反向对保留，优先研究速度信息。要同时看相对 init 的变化。
3. 若门控极端比例和候选饱和伴随更新量降低，在多个种子重复出现，再考虑针对性干预。若证据分歧，保留多种解释。不得依据本次结果修改原成绩、挑选种子或替换读出器。
