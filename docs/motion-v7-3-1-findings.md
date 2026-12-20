# Genesis V7.3.1 研究发现（冻结汇总）

[研究路线](genesis-memory-roadmap.md) · [V7.3.1 协议](motion-v7-3-1.md) · [V7.3.0 发现](motion-v7-3-0-findings.md) · [V7.2.4 发现](motion-v7-2-4-findings.md) · [English](motion-v7-3-1-findings.en.md)

**数据来源：V7.3.1 冻结诊断提交 `af34d6e495713f53190cb5842cbfcd9a15929d4f` 的锁定聚合包 `/home/link/Downloads/Genesis-V7.3.1-aggregate.zip`。四份聚合及独立首次 SHA-256 已逐一核对：protocol `586e9593ee8ccdbd9bc88f43377d830d5a0a84a97c1b650c9d542babbbb24f67`、summary `dd810b59d8d2bd2817efd3c4e0c670af75a8e5e9a33256a0a48232a333c93751`、manifest `14395225478f26ec155fc961ab2cd282a0b12018a06c8fda576b55ae5e241260`、verification `575a6ddeb84b1b06816584f62f41408d6dfede77a18394837db3d9e15f79b0ba`；`verification.json` 的 `verified=true`、`recomputed_decision` 与 `summary.json` 的 `decision` 完全相同、`optimizer_updates=0`、`inference_repeated=false`、`old_archive_reads=0`。** 本页仅整理该锁定聚合中的公开数据，不读取权重、逐题预测、旧封存卷或 `plan.json`，不重新训练、推理或评分。

## 主结果

主判定 `decision_label=shorter_supported`：五个种子全部支持第三步慢球 L6 优于 L11（4/5 门槛，实际 5/5）。反向 `longer_supported=false`；`readout_unresolved=false`，五个种子的真实帧冻结读出均为 768/768 有效且命中；`follow_up_reset=true`（5/5 同时通过主线与保护线）；`training_permission=false`，下一步建议为 `research_reset_strategy_without_truth_feed`。

| 种子 | 第三步慢球 L6 命中/有效 | 第三步慢球 L11 命中/有效 | d=c=下界=上界 | 真实帧读出有效/命中 |
|---|---:|---:|---:|---:|
| 1 | 122/128 | 38/128 | 84 | 768/768 |
| 2 | 118/128 | 64/128 | 54 | 768/768 |
| 3 | 118/128 | 41/128 | 77 | 768/768 |
| 4 | 128/128 | 114/128 | 14 | 768/768 |
| 5 | 116/128 | 73/128 | 43 | 768/768 |
| 合计 | 602/640 | 330/640 | 272 | 3,840/3,840 |

五种子的两组缺失数均为 0，所以 d、c、保守下界与上界相同；逐种子 d 均 ≥13 且无反向支持，未定原因列表为空（覆盖不足、方向不一、幅度不足、读出未满均未出现）。

## 保护线与跟随重置

同一种子同时通过主线与全部保护线的种子为 1–5（5/5），故 `follow_up_reset=true`。S 双答（pair_valid）两组在所有种子与步均为 128/128，双答差为 0；第三步快球两组有效均达到门槛，第三步快球与第 1/2/3 步 S 双对的比较结果均不低于预注册保护线。

| 种子 | 第三步快球 L6/L11 命中 | S 第1步双对 L6/L11 | S 第2步双对 L6/L11 | S 第3步双对 L6/L11 | 连续双对 L6/L11 |
|---|---:|---:|---:|---:|---:|
| 1 | 126/125 | 128/128 | 128/68 | 120/38 | 120/28 |
| 2 | 128/127 | 128/122 | 128/100 | 118/64 | 118/62 |
| 3 | 128/128 | 128/118 | 128/69 | 118/41 | 118/28 |
| 4 | 128/122 | 128/128 | 128/126 | 128/108 | 128/108 |
| 5 | 128/124 | 128/124 | 126/102 | 116/71 | 114/61 |

保护线通过只表示值得在下一轮研究无真帧补给时的更新/重置策略，不授权训练；L6 只与 L11 作主比较，不能据此宣称六帧是所有历史长度中的最优档。

## 长度曲线、HALF 与状态诊断

五种子合计（单题每组每步上限 640；S 每步双对上限 640）：

| 组 | 第三步慢球命中 | 第三步快球命中 | 第三步 S 双对 | 第三步 S 连续双对 |
|---|---:|---:|---:|---:|
| L2 | 0 | 48 | 0 | 0 |
| L4 | 95 | 166 | 26 | 2 |
| L6 | 602 | 638 | 600 | 598 |
| L8 | 469 | 633 | 466 | 434 |
| L11 | 330 | 626 | 322 | 287 |
| RESET | 602 | 638 | 600 | 598 |
| HALF | 518 | 636 | 514 | 498 |

- RESET 与 L6 在所有共同后缀检查点、状态差 RMS（0）、三步增量、预测、坐标与拒答理由上一致；`reset_equal_l6`、`reset_prefix_nonzero`、`half_executed`、`half_prefix_nonzero`、`half_decay_applied`、`first_step_identity_ok` 与 `state_checks` 五种种子全为 true。RESET 的预测相对真实编码 MSE 与 L6 完全相同。
- HALF 的第三步慢球命中在五个种子分别为 102/110/76/128/102，均落在同种子 L6（122/118/118/128/116）与 L11（38/64/41/114/73）之间；种子 4 的 HALF=128 与 L6 相同而非严格内点。该描述不改变主判定。
- 状态差（相对 L6，第三步慢球，五种子逐种子中位数范围）：L11 从读入 −5 前的 0.0243–0.0301 降到消费完 −5…0 后的 0.0037–0.0088，回灌预测 +1/+2 后为 0.0041–0.0072；`after_zero` 余弦 0.9645–0.9918。HALF 从 0.0122–0.0150 降到 0.0019–0.0045，余弦 0.9902–0.9979。两者在 `before_minus5` 的余弦因 L6 状态为零而全部记 null（每慢/快 128 条）；RESET 的 `after_zero` 余弦为 1。状态差缩小只是描述，不与行为改善混作因果。
- 第三步慢球预测相对真实编码的 MSE（五种子逐种子中位数的中位数，原始4/学习12 通道，×1e−5）：L2 48.90/23.42，L4 13.86/6.78，L6 8.21/2.27，L8 13.12/2.73，L11 12.72/2.94，RESET 8.21/2.27，HALF 9.07/2.34；L6 为五种历史中最低，HALF 位于 L6 与 L11 之间。
- 第三步按方向/象限的描述性差异中，慢球 L6−L11 差在各方向与象限均非负，快球差较小；仅作描述，不设子组胜场。

## 旧域桥接

旧域桥接在五种子 × 三步上核对的 X/Z 共 30 个块与 Z 的 H6/H8 S 掩码 10 项全部一致（`blocks_match=30`、`masks_match=10`、`all_match=true`），`X−Z=(X−Y)+(Y−Z)` 的分解恒等式全部成立（`decomposition_algebra_ok=true`）。旧域仅用于检验实现和解释旧现象，不参与新域投票。

## 解释边界

结论仅限 V7.2.3 冻结清晰 A 种子 1–5、本轮公开清晰匀速夹具和锁定聚合。六帧与原训练历史长度相符；训练长度适配、观测跨度、空间内容、新网络、动作、碰撞、新噪声、外部检索或速度标签输入均未测试。不能据此宣称隐藏状态饱和、通用最优长度或具备遮挡记忆，也不自动授权训练或部署真帧干预。正式聚合文件与独立 SHA 已锁定，未读取私有权重或逐题材料。

## 证据表

| 结论或数字 | 来源 | 是否已核实 |
|---|---|---:|
| 主判定 `shorter_supported`（5/5）、反向 false、`readout_unresolved=false`、`follow_up_reset=true`（5/5）、`training_permission=false` | `summary.json` 的 `decision`，且与 `verification.json.recomputed_decision` 相同 | 是 |
| 第三步慢球 602/640 对 330/640；逐种子 122/38、118/64、118/41、128/114、116/73（均有效 128） | `summary.json` 的 `per_seed[*].groups.L6/L11` 与 `decision.per_seed` | 是 |
| 第三步快球、S 第1/2/3步双对与连续双对保护结果 | `summary.json` 的 `per_seed[*].groups` 与 `decision.per_seed[*].protection` | 是 |
| 真实帧读出五种种子均 768/768 有效且命中；读出未满空 | `summary.json` 的 `per_seed[*].real_readout` | 是 |
| 旧域 30 块、10 掩码、分解恒等式全部通过 | `summary.json` 的 `old_bridge` | 是 |
| L2/L4/L6/L8/L11/RESET/HALF 曲线、HALF 居中、状态诊断与 MSE | `summary.json` 的 `per_seed[*].groups/descriptive/state_diagnostics` | 是 |
| 四份聚合与独立 SHA-256 一致；验证重算判定一致 | `sha256sum` 核对与 `verification.json` | 是 |

## 现行状态

V7.3.1 正式冻结聚合与判定保持原样；本页仅归档研究发现，不实施新实验、不训练、不合并。下一轮是否研究无真帧补给时的重置/更新策略，仍由 Astra 基于本页与协议另行设计。
