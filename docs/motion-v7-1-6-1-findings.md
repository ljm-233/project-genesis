# Genesis V7.1.6.1 公开工程验证记录：smoke 停机与峰值审计

[研究路线](genesis-memory-roadmap.md) · [V7.1.6.1 协议](motion-v7-1-6-1.md) · [V7.1.6.1 英文](motion-v7-1-6-1.en.md) · [V7.1.6.2 协议](motion-v7-1-6-2.md)

**数据来源：** Dot 交回的公开合成 smoke 停机摘要 `v7161-smoke-stop-summary.json`、补充清单 `v7161-smoke-stop-manifest.json` 与只读峰值审计脚本 `v7161_peak_audit.py`。本记录未读取正式封存卷、私有归档、旧权重或逐题预测，不重评任何旧实验。旧数值门槛、旧提交 `524e63695761828ada93998fff1193df60fd9df9` 与失败记录全部保持原样，不作追溯修改。

## 停机结论

V7.1.6.1 在 **smoke 等价性阶段**停止，完整 public 三轮 **0/3** 未开始；`benchmark_exit_code=1`，`stop_error="smoke equivalence failed; full run not started"`；未生成正式 benchmark manifest，`official_promotion_not_evaluated=true`，没有完整端到端计时、加速比或完整自然样例结论。夹具为公开合成 8/8 小模型，5 种子 A/B 共 10 个模型/读出器，夹具训练 20,000 次优化更新，评分优化更新为 0，未读取正式档案。

## 行为与汇总

smoke 使用 32 条公开路径；CPU/CUDA 的汇总比较通过（`summary_ok=true`，`summary_differences=[]`），逐种子检查与 checklist 完全一致，行为差异全部为 0：

| 行为字段 | 差异数 |
|---|---:|
| 有效标记 `valid_diff` | 0 |
| 命中 `hit_diff` | 0 |
| 配对双对 `pair_diff` | 0 |
| 拒答原因 `rejection_diff` | 0 |
| 缺失模式 `missing_pattern_diff` | 0 |
| 有效坐标 `coordinate_mismatch` | 0 |
| 非有限位置 `finite_mismatch` | 0 |

旧峰值字段按 `abs(diff) ≤ 1e-5 + 1e-4 × abs(CPU)` 比较时出现 **2** 个超差行（`peak_mismatch=2`，`program_total_mismatch_count=2`），因此旧 smoke 失败；最大绝对峰值差为 `4.1961669921875e-05`。这两行行为、坐标、命中、双对、拒答与汇总均未改变：

| 运行 | 条件 | 峰值超差行 | 最大绝对峰值差 | 最小有效绝对峰值 | 命中半径最小距离 |
|---|---|---:|---:|---:|---:|
| `2-A` | `exploratory/positive_0.01` | 1 | 2.3365020751953125e-05 | 0.002242565155029297 | 0.25 m |
| `5-A` | `exploratory/six_frame_independent_0.06` | 1 | 1.52587890625e-05 | 0.003997802734375 | 0.25 m |

旧阈值固定为 `atol=1e-5`、`rtol=1e-4`，对绝对值约 `0.002–0.004` 的峰值其允许误差约 `1.02e-5–1.04e-5`，上述两行因此超出；峰值差约为对应最小有效峰值的 0.4%–1.0%，但**不改变任何行为判定**。只读 `v7161_peak_audit.py` 对旧 raw 的峰值、第二峰值/决策裕量、跨零与超差行给出审计定义；V7.1.6.1 原始失败记录与旧 raw 本地保留，不覆盖、不修改。完整 public 三轮在 smoke 失败后按设计直接停止，因此没有可报告的性能晋级结论。

## 边界与限制

- 旧 smoke 只覆盖 32 条公开路径；不是完整 600 题或三轮性能结论。
- smoke 停机只说明旧峰值字段超过旧容差；行为严格等价的完整结论仍须在 V7.1.6.2 的新公开验证集上逐项确认。
- 原协议噪声比例的真实含义是 **整体约 50% 窗口（按配对窗口选择，不保证每批固定一半）**；文档已修正，旧运行记录不回改。
- V7.1.6.1 的 `eligible` 语义在 V7.1.6.2 基线中修正为“完整官方 profile、正确性、边界与自然样例充分性等前置资格满足，不含性能阈值”；`suggested` 才表示性能建议通过。
