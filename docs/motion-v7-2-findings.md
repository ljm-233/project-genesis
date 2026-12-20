# Genesis V7.2.0 研究发现

[研究路线](genesis-memory-roadmap.md) · [V7.2 协议](motion-v7-2.md) · [English](motion-v7-2-findings.en.md)

**数据来源：PR #51 运行提交 `ed38e3aa75b9259e31f1a46e9163baaf4540eb39` 的两份聚合附件。** `protocol(2).json`（SHA-256 `d403f6267fce1e03827dd8cdac1c317331bdbe320d7f5fcd44c66fa517061f13`）与 `summary(20261220-045041).json`（SHA-256 `52508524db1b6c311d34235f2720df487080fa12d5a04cbee602c7e5aba8a18b`）。原始附件未提交入库；本分支未读取私有归档、逐题预测或权重，未训练、推理或重新评分。以下只整理并独立复算聚合数据，原协议、门槛和失败记录保持原样。

## 口径与绑定

`summary(20261220-045041).json` 的 `protocol_pin` 等于 `protocol(2).json` 的 SHA-256；其 `commit` 为 `ed38e3aa75b9259e31f1a46e9163baaf4540eb39`。`protocol(2).json` 的 `rules` 与 [V7.2 协议](motion-v7-2.md) 的预注册口径一致：`history=6`、`horizon=8`、`batch=24`、`radius_m=0.25`、每个条件的每个种子 300 对（五种子合计 1,500 对）、`noise_seed=715`、`last_positive=0.06`、`noisy_h6_gain=30`、`clean_h8_gain=15`、`max_pair_loss=6`、`max_speed_loss=9`、`max_valid_loss=3`、`min_seeds=4`。协议附件记录 CUDA 确定性 FP32、6 个 CPU 线程、批量 24，以及 `reference_match`、`lower_median_match`、`unchanged_first`、`repeatable`、`zero_probe_rejected` 均为 true，`archive_reads=0`、`optimizer_updates=0`；协议明确不认证 CPU/CUDA 等价。

## ① B 背景校正

**带噪 H6 双对率从 5.67% 升到 40.13%，但完整探索门槛只有 1/5 通过。** 带噪 H6 的双对计数 A 为 85/1,500，B 为 602/1,500；对应配对变化为新增 526 对、丢失 9 对（净增 517 对）。`exploratory_screen.B` 只记录 1/5 个种子通过，`follow_up=false`，不能把率上升表述为有效或已修复。

- 计算公式：85 ÷ (5 × 300) × 100 = 5.6667% → 5.67%；602 ÷ (5 × 300) × 100 = 40.1333% → 40.13%。
- 配对变化逐种子为新增 `[88, 142, 49, 164, 83]`、丢失 `[1, 0, 0, 0, 8]`，五项求和分别为 526 和 9；净变化为 526 − 9 = 517。
- 原始探索判定只保留原汇总：B 的 `checks.B.support` 仅在种子 4 为 true，因此 `exploratory_screen.B.seeds=1`。

## ② C/D 原始通道硬截断

**清晰 H8 双对从 336/1,500 降到 22/1,500。** 清晰 H8 双对计数 A 为 336/1,500（22.4%），C 为 22/1,500（1.4667%），D 也为 22/1,500；清晰 D 按协议复用清晰 C，所以两者相同。`exploratory_screen.C.seeds=0`、`exploratory_screen.D.seeds=0`，均未通过完整探索门槛。

越界统计的下降并不代表预测更准确：清晰 H8 的 `raw_outside_fraction` 五种子均值从 A 的 0.552099 降到 C/D 的 0.369327，`raw_excess_rms` 均值从 0.004719 降到 0.001951，但清晰 H8 双对同时从 336/1,500 降到 22/1,500。因此暂停原始通道硬截断路线；不能把扰动或越界幅度变小当作成功证据。

## ③ 完美去噪反事实

这是一项**事后反事实分析**：把清晰 A 的逐种子聚合成绩作为“噪声输入被完全恢复为清晰输入”的参照 `B*`，在带噪条件中相对带噪 A 重新套用 B 的原始验收条件（带噪 H6 双对增益 ≥30，且 clean/noisy 两条件在 H1、H4、H6、H8 的配对损失 ≤6、每档速度命中损失 ≤9、有效作答损失 ≤3）。它不修改 V7.2.0 的原判定，也不代表所有去噪方法的理论上限。

独立逐种子复核结果为 **1/5，仅种子 4 通过**。五个种子的带噪 H6 双对增益依次为 132、184、92、243、80，均达到 ≥30；失败全部出现在保护条件：

| 种子 | 失败检查项 | 实测 | 门槛算式 | 未达标量 |
|---:|---|---:|---:|---:|
| 1 | `noisy_6_slow_hits`（带噪 H6 慢球命中） | 170 | 208 − 9 = 199 | −29 |
| 1 | `noisy_8_slow_coverage`（带噪 H8 慢球有效作答） | 252 | 300 − 3 = 297 | −45 |
| 1 | `noisy_8_slow_hits`（带噪 H8 慢球命中） | 36 | 136 − 9 = 127 | −91 |
| 1 | `noisy_8_fast_coverage`（带噪 H8 快球有效作答） | 293 | 300 − 3 = 297 | −4 |
| 2 | `noisy_6_slow_hits`（带噪 H6 慢球命中） | 247 | 268 − 9 = 259 | −12 |
| 3 | `noisy_8_slow_coverage`（带噪 H8 慢球有效作答） | 149 | 187 − 3 = 184 | −35 |
| 4 | 无失败，全部通过（增益 243 − 0 = 243 ≥ 30） | — | — | — |
| 5 | `noisy_8_slow_coverage`（带噪 H8 慢球有效作答） | 271 | 293 − 3 = 290 | −19 |
| 5 | `noisy_8_slow_hits`（带噪 H8 慢球命中） | 111 | 123 − 9 = 114 | −3 |
| 5 | `noisy_8_fast_coverage`（带噪 H8 快球有效作答） | 278 | 299 − 3 = 296 | −18 |

未列出的保护项均通过；清晰条件因 `B*` 与清晰 A 相同而差值为 0，带噪条件的配对双对损失检查也未触发失败。种子 4 是唯一全部保护项和增益门槛都通过的种子。

## ④ 未验证假设

以下只能列为**待验证假设**，本发现没有检验它们，也不提供支持性结论：

- 原始通道的越界值可能携带辅助运动信息。
- 部分噪声可能意外补偿模型自身的推演偏差。

## ⑤ V7.2.1 预留研究方向

为 **V7.2.1** 预留入口：潜变量表示一致性与自主漂移机制。具体实验协议由 Astra 后续设计，本页不预写协议、门槛或结论。

## 复算对应表

| 文档中的数字或结论 | 来源文件与字段路径 | 算式 | 独立复算结果 |
|---|---|---|---:|
| 带噪 H6 A：85/1,500，5.67% | `summary.runs[*].conditions.noisy.scores.A["6"].double` | `[2,12,8,0,63]` 求和 = 85；85 ÷ 1,500 × 100 | 85；5.6667% → 5.67%（一致） |
| 带噪 H6 B：602/1,500，40.13% | `summary.runs[*].conditions.noisy.scores.B["6"].double` | `[89,154,57,164,138]` 求和 = 602；602 ÷ 1,500 × 100 | 602；40.1333% → 40.13%（一致） |
| B 新增 526 对、丢失 9 对，净增 517 | `summary.runs[*].conditions.noisy.contrasts.input[5].gained/lost` | 新增 `[88,142,49,164,83]` 求和；丢失 `[1,0,0,0,8]` 求和；526 − 9 | 526；9；517（一致） |
| B 完整探索门槛 1/5，未通过 | `summary.exploratory_screen.B.seeds/follow_up`；`summary.runs[*].checks.B.support` | `support` 为 true 的种子计数；`follow_up=false` | 1/5（仅种子 4，`follow_up=false`，一致） |
| 清晰 H8 A：336/1,500（22.4%） | `summary.runs[*].conditions.clean.scores.A["8"].double` | `[8,90,17,165,56]` 求和 = 336；336 ÷ 1,500 × 100 | 336；22.4%（一致） |
| 清晰 H8 C/D：22/1,500（1.4667%） | `summary.runs[*].conditions.clean.scores.C["8"].double`、`..D["8"].double` | `[0,10,2,0,10]` 各自求和 = 22；22 ÷ 1,500 × 100；D 清晰复用 C | 22；1.4667%（一致） |
| 清晰 H8 越界统计均值下降 | `summary.runs[*].conditions.clean.scores.A/C["8"].raw_outside_fraction`、`raw_excess_rms` | 五种子字段值取均值；A/C 分别为 0.552099→0.369327、0.004719→0.001951 | 一致；但双对由 336/1,500 降至 22/1,500 |
| C/D 完整门槛 0/5 | `summary.exploratory_screen.C.seeds/D.seeds` | 逐种子 `support` 计数 | C=0，D=0（一致） |
| 完美去噪反事实仅种子 4 通过（1/5） | `summary.runs[*].conditions.clean.scores.A` 作为 `B*`，与 `summary.runs[*].conditions.noisy.scores.A` 逐种子套用 `protocol.rules` | 对每个种子检查 `B*` 保护项 `实测 ≥ A − 对应上限`，并检查带噪 H6 增益 `≥30`；结果见上表 | 1/5，仅种子 4 通过（一致） |
| 种子 1/2/3/5 的具体失败项与差额 | `summary.runs[*].conditions.clean.scores.A.{6,8}.{slow,fast}.{hits,valid}` 与 `summary.runs[*].conditions.noisy.scores.A.{6,8}.{slow,fast}.{hits,valid}`，门槛来自 `protocol(2).json.rules` | 逐项计算 `A − max_speed_loss(9)` 或 `A − max_valid_loss(3)`，与 `clean A` 的 `B*` 值比较 | 见上表，全部一致 |
