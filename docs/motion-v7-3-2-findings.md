# Genesis V7.3.2 发现 · 没有新观测时，重放预测能否恢复运动？

[研究路线](genesis-memory-roadmap.md) · [V7.3.2 协议](motion-v7-3-2.md) · [V7.3.1 发现](motion-v7-3-1-findings.md) · [English](motion-v7-3-2-findings.en.md)

**状态：冻结聚合发现已归档；r1 与 r2 双版判定均未通过，`training_permission=false`；不启动重评、训练或合并。** 本页只复述锁定聚合中的数字，没有读取封存卷、逐题预测或 `plan.json`，也没有重跑推理。聚合文件 `summary(20261220-171207).json` 的首次 SHA-256 为 `6727d00c9f218c3317839a2c3e3ad713ed4a5e2ff5a2223037ea09704e7c158c`，`verification(1).json` 为 `3d88a329b5790fe244f454813703bbb10bcfa95cf96bef2df16abe722e06d904`，核验提交为 `dacf7f8edb6846913206e33570009d6ed6a49b01`；`verification.json` 记录 `verified=true`、`optimizer_updates=0`、`inference_repeated=false`、`old_archive_reads=0`。协议 pin 为 `44762d429e4881cc4be362b2e32f9fad2e9f89256274d0abc8cb6ec34810522f`，manifest pin 为 `f675233380a227deee0e86146173a672382c106ec243b16ed6d903ac15243a24`。

## 1　问题与固定设置

相机在 t=0 关闭，模型先自主推演五步。最近六个时刻只有一个真实观测 y0，其余为模型生成的 16 通道预测潜变量。固定缓冲 W=[y0,z1,z2,z3,z4,z5] 保持不变，五条路径 KEEP/REPLAY/HALF/RESTORE/DROP 只在 m5 处分叉一次；RESTORE 逐值复现 KEEP，不投票；HALF 仅描述；DROP 只用于对照。使用冻结 V7.2.3 清晰 A 种子 1–5 与原模板读出器，零优化器更新、零再校准；正式设置 CUDA FP32、TF32/AMP 关闭、CPU 6 线程、batch 24（尾批 16）。

公开夹具沿用 V7.3.0 的 256 条 14 帧轨迹、128 对 S 与 128 对 O；同域探索，不宣称独立泛化。每种子 H1–H5 共同前缀与 H6–H8 五臂共 1,280 条前缀、6,400 条三步后缀（19,200 条后缀步记录）。五种子全部通过 V7.3.0 清晰 A 的 40 个 KEEP 块与 10 个 S 掩码核对；`checks.restore_equal_keep=true` 且 `restore_max_abs=0.0`，`prefix_complete=true`。真实帧读出在每种子每区均为 2048/2048 有效且命中，`readout_unresolved=false`。

## 2　逐种子 H8 主表（分母 256；慢快各 128）

|种子|KEEP 慢/快/总（有效）|REPLAY 慢/快/总（有效）|HALF 慢/快/总|F 臂/命中|KEEP∪REPLAY|余量下界|
|---|---|---|---|---|---|---|
|1|38 / 27 / 65（236）|72 / 45 / 117（246）|64 / 44 / 108|REPLAY / 117|132|15|
|2|58 / 53 / 111（239）|56 / 82 / 138（246）|52 / 73 / 125|REPLAY / 138|162|24|
|3|8 / 69 / 77（178）|28 / 75 / 103（234）|21 / 73 / 94|REPLAY / 103|113|10|
|4|104 / 81 / 185（256）|90 / 100 / 190（256）|104 / 92 / 196|HALF / 196|218|22|
|5|16 / 51 / 67（224）|60 / 58 / 118（236）|46 / 55 / 101|REPLAY / 118|120|2|

余量下界等于 KEEP∪REPLAY 相对 F 的命中并集余量；第五种子只有 2，说明三路上限的可用空间很小，且 HALF 可能另有独中，旧表不能断言其三路上限。

## 3　r1 与 r2 判定（同一份聚合，分别保留）

- **r1（原规则）**：`decision_label="unresolved"`，`replay_supported=false`，`reverse_supported=false`，`main_support_seeds=[]`，`reverse_support_seeds=[4]`，`follow_up_reset=false`，`drop_comparison_status="not_comparable"`（可比种子仅 1，支持种子 1），`next_step="inspect_coverage_direction_and_gap"`。主票要求 REPLAY 减 KEEP 的 H8 慢球 d、c、保守下界均至少 +13，且两组有效均至少 122；种子 1/3/5 的 KEEP 有效不足 122，种子 2 方向与幅度不足，种子 4 方向为负。r1 全部字段原样保留。
- **r2（复审修订，不覆盖 r1）**：`decision_label="unresolved_r2"`，`replay_supported=false`，`main_support_seeds=[1]`，`reverse_harm_supported=false`，`reverse_harm_seeds=[4]`，`follow_up_reset=false`，`drop_comparison_status="not_comparable"`，`next_step="inspect_coverage_direction_and_gap_r2"`。r2 仅把 REPLAY vs KEEP 逐层覆盖资格改为 REPLAY 有效 ≥122 且不少于 KEEP 有效数；阈值、方向、分母与 r1 全部保留。

|种子|H8 慢 REPLAY−KEEP d/c/lower/upper|有效 REPLAY/KEEP|r1 覆盖|r2 慢层覆盖/主线通过|r2 H8_S 层通过|r2 保护线全通过|
|---|---|---|---|---|---|---|
|1|34 / 32 / 22 / 38|124 / 116|否（KEEP<122）|是 / 是|否（REPLAY 120 < 122）|否|
|2|-2 / -8 / -19 / 8|118 / 111|否|否 / 否|否|否|
|3|20 / 2 / -50 / 38|110 / 58|否|否 / 否|否|否|
|4|-14 / -14 / -14 / -14|128 / 128|是|是 / 否（方向）|否（lower 5 < 7）|否|
|5|44 / 32 / 24 / 52|120 / 108|否|否 / 否|否|否|

r2 的 `H8_fast` 层在种子 1/2/3/4 通过、种子 5 因覆盖不足未通过；`H6_S` 五种子均通过；`H7_S` 五种子均通过（种子 5 的 pair_valid 122 ≥ 122 且候选不少于 KEEP）。但保护线要求同一层全部通过，所有种子均因 `H8_S` 或 `H8_fast` 失败而无完整保护，故 `followup_seeds=[]`。

## 4　伤害、覆盖与失败原因

- **净命中变化（全分母、不做覆盖筛选，仅称净命中变化）**：H8 慢球 d≤−13 的种子为 `[4]`（1 个）；d≥+13 的种子为 `[1, 3, 5]`（3 个）；`coverage_filtered=false`。种子 3、5 的 d 为正但 r2 覆盖仍不足；该指标不是伤害因果结论。
- **方向混合**：慢球方向符号为种子 1:+、2:−、3:+、4:−、5:+；`direction_mixed=true`。正向幅度不足种子为 2（差 32）、3（差 63）、4（差 27）；种子 5 幅度够但覆盖不足。
- **反向保守伤害（转置表，无覆盖门槛）**：种子 4 的 `d_rev/c_rev/lower_rev=14/14/14` 达到 ≥13，故 `reverse_harm_seeds=[4]`，但仅 1/5，`reverse_harm_supported=false`。r1 的 `reverse_supported` 保持 false，种子 4 仅列入 r1 `reverse_support_seeds`。
- **r2 覆盖失败层**：种子 1 失败 `H8_S`；种子 2 失败 `H8_slow` 与 `H8_S`；种子 3 失败 `H8_slow` 与 `H8_S`；种子 5 失败 `H8_slow`、`H8_fast` 与 `H8_S`。`direction_mixed=true`，`readout_unresolved_seeds=[]`。
- **DROP 对照**：`drop_comparison_status="not_comparable"`，可比种子仅 `[1]`（支持种子 `[1]`）；其余种子 DROP 缺答过多，不补值、不解释为无效。
- **连续双对（S 对，H6–H8）**：五种子 REPLAY/KEEP/HALF 分别为 17/4/11、20/12/18、6/0/2、61/45/62、13/6/10。REPLAY 在五种子均不低于 KEEP，但这只是描述，未改变任何主票或保护线判定。
- **V7.3.0 111 参照**：111 使用额外真实观测 y1…y5，慢球 H8 为 330/640（种子汇总），000 为 224/521；两者起点相隔五个时刻且 111 换了残差起点、状态输入和此前历史，不能作为门槛、理论上限或单一因素归因。

## 5　公开理论可达性与解释边界

V7.3.2 r2 的数学可达性回归不属于模型成绩：在理想全答全对候选中，r1 只有种子 4 有覆盖资格（1/5），r2 五种子均有覆盖资格（5/5），慢球保守上限依次为 78、53、50、24、92。它只说明规则在公开表上可达，不预测本域模型结果。

本次冻结结果支持三点：第一，REPLAY 不是一致改善，慢球方向在种子上混合，种子 4 出现 14 行净损失且达到反向保守线；第二，r2 的逐层覆盖规则把主票候选从 0 个扩到 1 个（种子 1），但种子 1 在 H8 S 双对/双答覆盖上仍不足，保护线无法同批成立；第三，旧域或新域都没有证据支持重训或训练许可。结论仅限冻结清晰 A、公开匀速夹具与预注册门槛，不推广为通用记忆策略，也不把 V7.3.3 的后续探索当成对本轮的重判。
