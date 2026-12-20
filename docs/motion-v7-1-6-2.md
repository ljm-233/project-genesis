# Genesis V7.1.6.2 · 跨设备数值稳定性与行为等价性验证

[研究路线](genesis-memory-roadmap.md) · [V7.1.6.1 协议](motion-v7-1-6-1.md) · [V7.1.6.1 发现](motion-v7-1-6-1-findings.md) · [English](motion-v7-1-6-2.en.md)

**状态：已按 Astra 复审意见完成隔离、数值 fail-closed、晋级完整性和行为差异阻断修复，等待复审。** 基线 `524e63695761828ada93998fff1193df60fd9df9`，独立分支 `experiment/motion-v7-1-6-2`。本分支只新增公开合成数值/行为协议、测试与双语文档；不读取正式封存材料、不重评旧实验、不启动完整验证、不合并 PR。

## 背景与分离判定

V7.1.6.1 在公开 smoke 阶段因旧峰值容差停止：行为差异全为 0，但两个探索条件的峰值差超过旧 `1e-5 + 1e-4×|CPU|`，详见 [V7.1.6.1 发现](motion-v7-1-6-1-findings.md)。V7.1.6.2 保留旧数值门槛与失败记录，不作追溯修改，并把判定明确拆开：

1. **行为等价性**（`behavior_equivalence`）：严格零差异，包括有效坐标逐值相等、有效标记、每种拒答原因、命中、逐对双对、缺失位置、分母、19 项逐种子检查与最终判定；不把浮点容差用于行为。
2. **数值稳定性**（`numeric_stability`）：使用独立公开校准集拟合并锁定的数值误差规则，在另一份新公开验证集上检查；覆盖最高峰值、第二峰值、决策间距、跨零、H1–H8 误差传播及逐层数值差异。
3. **性能收益**（`performance_benefit`）：保留 V7.1.6.1 原 CPU 参考、三轮 public、600 题、五种子 A/B、至少 1.5 倍中位加速与峰值保留显存不超过实机 70% 的门槛；V7.1.6.2 数值验证本身不评估或替代该性能判定，输出为 `not_evaluated`，旧协议独立运行。

V7.1.6.1 修正后的字段语义：`eligible` 表示完整官方 profile、正确性、边界与自然样例充分性等前置资格满足（不含性能阈值）；`suggested` 才表示三轮性能建议通过。非 public、缺轮、未预热/smoke 或前置失败一律 `eligible=false`。

## 独立公开数据集

新公开锚点由 `motion_v716_data` 公共渲染器生成，校准集与验证集的点集/帧哈希严格不相交；与历史公开域仍可能有平移重叠，按公开生成器来源说明，不声称像素与历史完全独立：

- **数值校准集**：`(28,28)` 一个家族，200 条轨迹 / 100 对；另含独立校准斜向家族，中心 `(20,20) (22,20) (24,20) (26,20) (20,22) (22,22) (24,22) (26,22)`，32 条斜向轨迹；只用于产生并锁定数值规则。
- **新公开验证集**：`(24,44) (44,24) (40,40)` 三个家族，600 条轨迹 / 300 对；另含独立验证斜向家族，中心 `(102,104) (102,108) (104,102) (104,106) (104,108) (106,104) (106,108) (108,102)`，32 条斜向轨迹；在规则锁定后读取，不得根据验证结果反向调参。
- 隔离审计覆盖协议中全部 11 个实际条件（主条件、全部探索条件及两个斜向条件），逐条件核对校准/验证点集与帧哈希零重叠；两个斜向家族彼此、以及它们与常规公开集和旧斜向集均不重叠。
- 两套集合都只包含公开合成轨迹；夹具沿用 V7.1.6.1 的公开 8/8 五种子 A/B 小模型与 10 个独立 CPU 校准读出器（2,000 次单步更新/模型，总 20,000 次，评分零更新；噪声为整体约 50% 窗口，不保证每批固定一半）。

## 诊断与规则

- 最高峰值 `peak1`、第二峰值 `peak2`、决策间距 `peak1-peak2` 及跨零计数；记录每步最小绝对峰值/最小决策间距。
- H1–H8 误差传播：对每个峰值/决策间距/层输出按 H1 到 H8 报告最大绝对误差、相对误差、RMS 与 H8/H1 增长。
- 逐层数值差异：`encode`、`learned_image`、`initial_hidden`、`transition_initial`、`transition/h1..h8`、`predict_delta/h1..h8`、`forecast/h1..h8`、`hidden/h1..h8`；CPU 与 CUDA 在相同公开批次、相同条件下配对计算。
- 数值规则在独立校准集上由 `derive_numeric_rules` 生成并锁定：每个诊断键 `atol=max(1e-7, 4×校准最大绝对误差)`、`rtol=max(1e-5, 4×校准最大相对误差)`；跨零次数不得超过校准计数。**完整校准尚未实测，校准计数目前未实测，不得写成 0 或预设；由锁定规则文件如实记录。** 规则写入 `numeric_rules.json` 并以原始字节 SHA-256 固定，验证阶段只读校验，规则文件、提交、源码摘要、协议摘要或规则键集合不符即拒绝。
- 数值张量 fail closed：任一诊断键出现 NaN、Inf（单侧或双侧）、有限元素数为 0、指标缺失、指标值非有限、跨零键或最小值键缺失，均判数值稳定性失败；不允许用 0 填充。正常拒答产生的坐标 NaN 只在拒答标记与坐标 NaN 模式在 CPU/CUDA 两侧完全一致时视为合法行为；若有效坐标出现意外 NaN、非有限或两侧模式不一致，行为比较失败。
- 行为等价性在验证集上用未改动的 V7.1.6.1 CPU 参考路径与 CUDA 批量推演逐题比较，覆盖主条件、全部探索条件（含与验证集同步的验证斜向家族）、基线与汇总；任何有效坐标或行为差异即失败，不能用总体相等抵消。校准或验证诊断出现任何行为差异都会阻止晋级。
- 晋级检查强制核验：完整校准 200 条路径/100 对与校准斜向 32 条、完整验证 600 条路径/300 对与验证斜向 32 条、五种子 A/B、全部 11 个条件、恰好 60 个数值规则键及零跨零键集合、协议摘要、校准诊断行为差异全 0、验证诊断行为差异全 0、完整行为比较通过和数值稳定性通过。任何缩减路径、少种子、缺条件、缺键、摘要不符或缩减测试都永远不能晋级。

## 入口

```fish
set py /home/link/trainvenv/bin/python
# 夹具由 V7.1.6.1 公开入口生成（全量预算，--device cuda 可选）
$py -B -m experiments.motion_v7161_bench fixture --root "$fixture" --device cuda > "$fixture_output.json"
set fpin ($py -c 'import json,sys;print(json.load(open(sys.argv[1]))["fixture_pin"])' "$fixture_output.json")
# 仅使用公开校准集，锁定数值规则
and $py -B -m experiments.motion_v7162_numeric audit
and $py -B -m experiments.motion_v7162_numeric calibrate --fixture "$fixture" --pin "$fpin" --root "$cal" --execute-calibration > "$cal.json"
and set rpin ($py -c 'import json,sys;print(json.load(open(sys.argv[1]))["rules_pin"])' "$cal.json")
# 锁定后才读取新公开验证集；只读规则，不修改规则
and $py -B -m experiments.motion_v7162_numeric validate --fixture "$fixture" --pin "$fpin" --rules "$cal/numeric_rules.json" --rules-pin "$rpin" --root "$val" --execute-validation > "$val.json"
```

输出分别记录 `decisions.behavior_equivalence`、`decisions.numeric_stability`、`decisions.performance_benefit`，以及 `calibration`、`validation`、`protocol_digest`、`protocol_checks`、`promotion_reasons`、`protocol_complete` 和 `eligible_for_performance`；只有上述全部晋级检查通过时 `eligible_for_performance=true`，任一缩减规模或行为差异都会为 `false`。`performance_benefit` 保持 `not_evaluated`，需另行按未改动的 V7.1.6.1 三轮 public 协议判定。不启动完整运行、不读取旧封存、不重评旧实验。
