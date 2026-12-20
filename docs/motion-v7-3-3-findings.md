# Genesis V7.3.3 发现 · H5 自适应记忆重建可行性

[研究路线](genesis-memory-roadmap.md) · [V7.3.3 协议](motion-v7-3-3.md) · [V7.3.2 发现](motion-v7-3-2-findings.md) · [English](motion-v7-3-3-findings.en.md)

**状态：冻结聚合发现已归档；主线 1/5、主票加保护 0/5，最终 `unresolved`，`follow_up=false`、`training_permission=false`；暂停选路。** 本页数字来自用户转交的执行报告与冻结聚合文件；没有读取逐题、封存卷或旧权重，也没有重跑推理。聚合 `summary(20261220-184423).json` 首次 SHA-256 为 `2618a5ae02e127507951b2f9e872e876d5f5c936bc1d35701e3fb5cb5536f5aa`；核验 `verification(2).json` SHA-256 为 `3c51a6515000f233f609c8f3a4bb1fb150dcb3acaadab88d1a4c3af82f35a099`，记录 `verified=true`、`summary_pin` 与上述聚合一致、零优化更新、无重复推理、旧档读取 0。提交 `8672d7c035212e5dfc7b39b2d276cfd3ef7ee6e7`，基线 `dacf7f8edb6846913206e33570009d6ed6a49b01`；协议 pin `90789d0a05b9da41c8c6f1a34760cbe37d515011102288ffd9ca1279fc894c1d`，校准 pin `51fa94a9cf41ba6f9b268cf1a42f17479a8a335247fcba0c1d77d7fbd26c2fbd`，动作 pin `1d3e2641ade8395cab4feabe0711981ad428cb431d59da65e0508de9b3536870`，manifest pin `cfd1e9dcf6d8faa27335f4aaade4a348a3d5649dc1f2ab49f970fff1a273a14e`。

## 1　设置与问题

相机在 t=0 关闭，模型共享六帧清晰观测与五步自主前缀，在 H5 已生成、未消费 z5 前只看六维自身信号选择 KEEP/HALF/REPLAY；RESTORE 逐值等于 KEEP 作为程序对照，不投票；固定决策时刻一次管 H6–H8。五种子冻结清晰 A、原读出器与零优化更新；CAL 256 行有监督建近邻表，EVAL 256 行只读历史帧做动作，再评分支。CAL/EVAL 各 128 对、每方向 32 对、显式平移类隔离；所有五种子真实帧读出 CAL/EVAL 各 2048/2048 有效且命中，`readout_unresolved=false`；动作复算、RESTORE 与独立后缀验证均通过（`action_replayed=true`、`restore_equal_keep=true`、`restore_max_abs=0.0`、`independent_suffix_equal=true`）。

## 2　逐种子 H8 主表（分母 256）

|种子|F 臂|F 命中/有效|AUTO 命中/有效|O|G|AUTO−F|主线 d/c/lower/upper|主线通过|保护全通过|安全 1/2|
|---|---|---|---|---|---|---|---|---|---|---|
|1|REPLAY|104 / 228|84 / 225|114|10|-20|-20/-18/-48/11|否|否|否/否|
|2|REPLAY|137 / 250|145 / 250|163|26|+8|8/8/2/14|是|否|是/是|
|3|REPLAY|90 / 218|88 / 218|100|10|-2|-2/-2/-40/36|否|是|否/是|
|4|REPLAY|188 / 256|190 / 256|215|27|+2|2/2/2/2|否|否|是/是|
|5|REPLAY|111 / 237|100 / 237|122|11|-11|-11/-11/-30/8|否|否|否/是|

五个最佳固定臂全部为 REPLAY；H8 总计 F=`630/1280`，AUTO=`607/1280`（少 23）。全部种子 `G≥5`（10/26/10/27/11），`headroom_ok=true`，`insufficient_headroom=false`。保护线全部通过的仅种子 3，但种子 3 主线未过；主线唯一的种子 2 保护线未过，且 `d=8,c=8,lower=2,upper=14` 标记 `coverage_sensitive=true`，因此同种子兼过主票与保护为 0/5。

## 3　风险、损失来源与安全

- **AUTO 动作分布**：种子 1–5 的 REPLAY/KEEP/HALF 计数依次为 147/56/53、185/70/1、244/12/0、105/136/15、181/68/7。
- **AUTO H8 命中掩码八格**（0=三臂全失，7=三臂全中）：种子 1=`142/1/5/4/31/0/28/45`，种子 2=`93/9/0/17/18/0/19/100`，种子 3=`156/4/0/6/23/0/10/57`，种子 4=`41/19/3/5/13/0/28/147`，种子 5=`134/3/2/6/20/1/31/59`。
- **慢球损失来源**：种子 1 的 KEEP 中/REPLAY 未中 5 行被 AUTO 保住 0 行；种子 2 为 21/17；种子 3 为 8/0；种子 4 为 24/24；种子 5 为 9/4。反向收益保留量（REPLAY 中/KEEP 未中）依次为 41/29、20/11、15/15、21/2、38/34。
- **安全指标**：种子 2/4/5 同时满足两项安全；种子 1 两项皆否，种子 3 仅安全 2 成立。`claim_seeds=[]`，`reduced_harm_and_net_utility=false`。
- **伤害标记**：`h8_loss_ge7_seeds=[1,5]`（相对 REPLAY 任一速度组净损失 ≥7）；`fixed_better_seeds=[1,5]`，但只有 2/5，`fixed_better=false`。
- **H5 共同前缀命中**：种子 1–5 为 184/224/207/246/204（有效各 256；慢球 82/103/85/122/104，快球 102/121/122/124/100）。

## 4　最终判定与边界

`decision_label="unresolved"`：`utility_supported=false`（主线仅 1/5）、`follow_up=false`（同种子主线+保护 0/5）、`reduced_harm_and_net_utility=false`、`fixed_better=false`、`insufficient_headroom=false`、`readout_unresolved=false`、`training_permission=false`，`next_step="unresolved"`。

结论：在本轮冻结清晰 A、公开夹具与预注册门槛下，H5 六维近邻路由器没有超过最佳固定策略 REPLAY，也没有在同一种子上同时满足保护线；五个最佳固定臂全为 REPLAY，AUTO 总体少 23 个 H8 命中，且种子 1/5 出现 ≥7 行的速度组净损失。本轮不把 single-seed 主线种子 2 当作可跟进结果，不降低门槛、不重训、不切换到自适应时机；V7.4.0 改为从零训练三臂，且不沿用本轮路由表或旧成绩。
