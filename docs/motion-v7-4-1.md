# Genesis R-JEPA V7.4.1 · 第八步走错时，记忆里还能读出正确速度吗？

[研究路线](genesis-memory-roadmap.md) · [V7.4.0 发现](motion-v7-4-0-findings.md) · [V7.4.0 协议](motion-v7-4-0.md) · [English](motion-v7-4-1.en.md)

**原提交状态（R1 见下文）：协议实现、公开回归、双语文档、CPU/CUDA 零更新预检与合成锁链 smoke 已完成，等待 Astra 复审；未启动正式诊断、训练、评分或合并。** 本轮是冻结机制诊断，唯一主问题：在 B 的清晰自主推演中，生成 H8 之前，H8 定位失败的那些题是否仍能用固定低容量探针从当时的隐藏状态读出正确的八类速度向量？新探针是有监督拟合的岭回归，只用于诊断，不回灌模型；V7.4.0 判决保持 `unresolved`、`follow_up=false`。实现基于 PR #65 导航提交 `28d02e3b590b90f2b7beddabc1e9bc0691ed2ec0`，保留 PR #64 的 V7.4.0 源码、测试、权重锁链与全部历史。

## 1　基线、版本与边界

- 研究基线 PR #64 提交 `3160110cc595143c1663b66e5ed1466f668c14d0`；导航基线 PR #65 提交 `28d02e3b590b90f2b7beddabc1e9bc0691ed2ec0`；独立分支 `experiment/motion-v7-4-1`，PR 目标 `docs/genesis-navigation`。不修改旧协议、评分器、训练代码、权重或归档。
- V7.4.0 原聚合 SHA-256 固定为 `4577b92eadbefa2dcff2cef18610c2ade3cb21f9620c7fcc95526e437dad6ea1`；正式 lock 由旧聚合 pin 核验 `summary.json`，再取 `train_pin`、`calibration_pin` 与各自 `plan_pin` 关联，不打开 plan 文件。只用 `motion_v740_run.verify_all_scoring_assets_or_raise` 一次核验 15 份在线权重与 15 份原读出器，之后同进程消费返回句柄。
- 实现范围仅新增 `experiments/motion_v741.py`、`experiments/motion_v741_run.py`、`tests/test_shared_visual_v741.py`、双语协议与 V7.4.0 发现页，并更新状态/索引/研究决策/路线图双语条目。基础设施复用现有纯函数与核验入口，不新建跨版本框架；未来出现第二个共享协议再单独抽取。
- 遵守 NO CLAUDE：本机 shell、Python/PyTorch、git/gh、fish 与只读子代理交叉审查，不使用 Claude。公开回归只用公开/合成夹具；不读取私有归档、逐题预测、旧试卷或封存卷；不启动正式诊断、训练、优化器更新、调参或合并。

## 2　公开样例与时间定义

复用 `motion_v740_data` 的 `path`、`VELOCITIES`、`pairs_for`、`verify_pairs` 和 `motion_v2_data.ordered_hash`。每个原点按 i=0..3、j=0..3、再八种速度生成 `path(x+i,y+j,u,v)`，坐标单位半米，时刻 −5…10，64×64 单通道，清晰图；仅作公开机制诊断，无独立封存效力。

| 分区 | 两个原点 | 行数 | S/O 对数 |
|---|---|---:|---:|
| CAL 拟合 | (41,55), (81,70) | 256 | 128 / 128 |
| EVAL 诊断 | (54,84), (70,44) | 256 | 128 / 128 |

- 每区各速度类 32 行；每个原点每时刻每种速度在 `(x mod 4, y mod 4)` 的 16 种相位各出现 1 次；S/O 是同一批题的不同配对，不能累加样本量，保持原行号跨批汇总。
- 公开 CPU 核验有序哈希：CAL=`a33a5d93ab0baac117e120b8d496feeac10e94750ec3902bf461f2820c85c186`，EVAL=`a7b6f5c1d0928b2ab34cf790e9839d64745dbb461d5f6dbae74ff32e2b905316`。四区块渲染哈希两两不交共 1,344 张不同帧；512 个有序前缀唯一；与 V7.4.0 公开八家族加 parity 的连续六帧窗交集为 0，单帧重合 336 张；只用公开几何重建。
- 每个种子 1–5 使用 A、B、C 与未训练 I。I 由 `motion_v740_train.fresh(seed)` 重建并对照三臂回执 `init`；I 不配正式坐标读出器，只作同种子探针对照（B−I、A−I、C−I，及 B 的 W 上 F₇/X₇ 新增/丢失）。
- 三条流：**F 自主**只给 t=−5…0，原生 `forward(...,10)` 与 `rollout(...,10,cut=None)` 中间量逐值一致，沿用 `motion_v740_score` 模板能量/解码/拒答/命中；**R 真实历史**从同一 m₀ 继续，用真实 xₜ 的编码更新到 mₜ，绝不消费 xₜ₊₁；**Z** 单独编码当前真帧，不读记忆。R 与 F 的 m₀ 逐值相同。
- 时间对齐：m₀ 为读完六帧、预测 H1 前；`states[7]` 是读入第七步后、预测 H8 前的 m₇；`preds[7]` 给出 H8；不得使用生成 H8 后再更新的状态。测 t=0…9，主点固定 t=7，H9/H10 仅作训练时域外描述。

## 3　探针、主判定与交叉表

- 摘要固定 152 维：16 通道空间均值 + 通道两两乘积空间均值上三角（含对角，136 维）；输入只允许 mₜ 或真帧编码。标签是历史最后两帧真实位移，按原 `VELOCITIES` 顺序编码 0…7；禁止输入坐标、时刻、行号、种子、配对、臂、真假流标记。
- 每模型每时点从 CAL 的 F/R/Z 分别拟合八维 one-hot 岭回归：CPU float64 单线程，CAL 列均值和总体标准差标准化，删除标准差 ≤1e-10 列；目标中心化，岭系数 `0.01×256`，正规方程求解，截距为目标均值；无可用列返回类别先验；拒绝非有限值；冻结掩码、均值、标准差、目标均值、权重、列次序与来源。EVAL 只 transform，迁移沿用来源探针全部参数；最大分数取类，精确并列取最小类号并计数；分数不是概率。
- 简记：F₇(F₇→F₇)、R₇(R₇→R₇)、X₇(R₇→F₇)、Z₇(Z₇→Z₇)、F₀(F₀→F₀)，所有 t 同样输出；t=0 的 F/R/X 输出必须相同；Z₀ 应命中 32/256、速度 128/256、方向 64/256；报告最优与次优分差和并列数。
- 主判定只对 B 逐种子执行。对 256 行按 H8 原坐标读出区分命中、有效未命中、拒答三态；W 为后两态并集，分母固定且拒答保留。按 H8 三态和慢快分列 F₇/X₇；报告 W 内 F₇/X₇ 联合 2×2 表、H7 三态、H8 三态、当步三态、F₇ 对错 × 当步三态 × H7 状态交叉。
- 预注册规则：
  1. **可解释前提**：B 原真帧读出各步全部命中且零拒答；F₀、R₇ ≥192/256；Z₇ ≤64/256；否则 `control_unresolved`，单列原因，禁止换探针补考。
  2. **错误题中仍可读出**：`|W|≥32`、F₇ ≥192/256、且 `4×F₇_W ≥ 3×|W|` 记 `recoverable_on_failures`；在 control 通过且 `|W|≥32` 时，`4×X₇_W ≥ 3×|W|` 记 `transfer_ok`；`10×(F₇_W−X₇_W) ≥ |W|` 记 `transfer_gap`，两标志独立。
  3. **可读性减弱**：`|W|≥32`、F₇ <192、`F₀−F₇ ≥ 26`、`R₇−F₇ ≥ 26`、W 内 F₇ <75% 记 `reduced_decodability`；其余 `unresolved`（细分小 W 与混合）。
  4. **总判定**：同一主标签在 ≥4/5 种子满足才支持；不可跨种子/跨臂/跨时点拼票；任一 B 种子真帧读出异常时总判定 `unresolved`。输出 `diagnostic_follow_up`（`recoverable_on_failures`→残差预测与位置积累；`reduced_decodability`→独立表征摘要；其余→保留分歧）与独立字段 `training_authorized=false`。
- 当步交叉：仅以 W 为分母（`|W|`，不是 256）统计 H7/H8 两端都有坐标者，`predH8−predH7` 与真实单步向量欧氏差 ≤0.25 m 记当步正确；缺端点不当静止；位置误差与步幅均注明分母，仅当 W 内全部题目覆盖端点/坐标时才给出 MAE/P95/步幅均值，否则为 null。

## 4　两项辅诊断

### 4.1　时间、空间与收缩

- 原冻结读出器报告各臂 H1–H10 单题、S/O 双对、有效与分原因拒答，以及清晰 H6–H8 连续 S 双对；交叉表均给分母，不与旧封存 300 对直接相减。
- 同一轨迹内每个预测 zₕ 与同模型十个真帧编码逐一按每元素 MSE 比较，输出 10×10 最近时刻混淆表；精确并列单记且不算命中；报告最近时刻减 h 的有符号偏移、正确时刻距离、相对重复末帧的误差比；原始 4 通道和 12 学习通道分别计算。真对真矩阵、常量零、重复末帧作对照；真帧学习通道不可分保留并标记。
- 对 F/R 的 mₜ 联合计算 16 个隐藏通道的离散程度，预测与真值则分别计算原始 4 通道和学习 12 通道的离散程度：256 行展平，按列去样本均值，`G=XXᵀ/(256×特征维数)`，float64 计算迹与有效秩 `exp(−Σ p log p)`；仅 `|λ|≤1e-12×max(1,最大特征值)` 的负特征值视作舍入误差，更负则停止；零迹时有效秩 null 并记常量，零分母比值为 null；另报同中心同向 S 对平均平方差。只报告收缩迹象，不宣布 JEPA 坍缩。

### 4.2　历史梯度与冻结局部梯度

- 从已验哈希的 `train.json` 读取 `gradient_logs`：B/C×5 种子×更新 1001/1501/2000 恰好 30 条，A 为空；保留字段、有限性、计数、零分母检查与两步损失/八步 parts，tail 已加权不再乘 0.01；按 V7.4.0 原生 FP32 运算顺序逐值重放 prefix/tail 损失，不重训填补。
- 15 组最终在线权重，每组按 EVAL 原顺序 16 批×16 行，同一权重同一批分别跑 FULL(B) 与 CUT(C)，共 480 个图，只取 −5…8；单独复制已核验模型、eval、允许参数求导；真值使用当前在线编码器无梯度输出，标记 `online_stopgrad_surrogate`，`SimpleNamespace(target=model,variance_weight=0)`，复用 `loss_terms` B/C main；严禁 inference_mode 内建图。
- `P=0.8L1+0.05(L2+L3+L4+L5)`，`T=0.01(L6+L7+L8)`；`p=∇P`、`f=∇T_FULL`、`c=∇T_CUT`、`b=f−c`。两图预测、损失、p 逐值相同；CUT 后段不能沿观察编码器传回，但共享 transition/predict_delta 仍有直接梯度。保留结构性 None，仅按同序参数向量零处理；用 `autograd.grad`，禁止 optimizer、backward 写入、裁剪、EMA；前后权重摘要相同且 `.grad` 始终为空。
- 报告全部参数及 `learned_image`、`transition`、`predict_delta` 三组的 p 与 f/c/b 范数、比值、点积、余弦、`−〈p,g〉/‖p‖²` 与缺失数；CPU float64 汇总；零范数不填余弦，零分母不填比值；16 批等权中位数、负点积批数、逐批标量，并核对每组点积/缺失可加性。负点积只描述一阶方向，不倒推 AdamW 实际更新。

## R1　校准收尾中断后的唯一恢复

原提交 `04df7c60d281a3b4876bad5709e4beb4913d6c98` 已完成锁定。校准写完探针后，CUDA 计时缺少结束事件，未生成校准回执。原协议摘要为 `7b592fa982785c36dd76b3edf501fae594897eeec796bed42688cdc1c955beff`。保留旧目录、两把锁和原日志。先前墙时 12.75 秒仅计入失败尝试，CUDA 耗时与峰值留空。

修复须是该提交的单个直接子提交。公开预检用两对 CUDA 事件覆盖小批量校准和诊断，要求 `cuda.timer_smoke_s` 两项均为有限非负秒数。事件间隔可包含主机等待，不表示 GPU 忙时。历史 16 项测试另加计时和恢复两项。原实机验收记录不能代替修复后的 CUDA 验收。

放行后，`--old-root` 与 `--old-pin` 仍指 V7.4.0 资产与聚合摘要。`--recover-from` 指中断的 V7.4.1 目录。新输出只能为原目录同级追加 `.r1` 的全新目录。先核验旧协议、环境、源码、两把锁、无后续回执和 20 个探针文件。旧探针的摘要是事后快照。新协议绑定这份快照和原协议摘要，不能用它证明故障前的文件完整性。

新目录内仅允许同参数独立重建一次 CAL，禁止复用未封存探针。按模型、时间和来源比对 600 个槽位的结构与参数摘要。全部一致才写入校准回执，诊断领锁前及最终核验再次检查。后续阶段使用新目录的首次摘要。缺件、已执行、任何差异或失败都保留现场并停止。禁止删锁、补造旧回执、调门槛、训练或重复诊断。

## 5　实现、阶段链与验证

新增文件：`experiments/motion_v741.py`、`experiments/motion_v741_run.py`、`tests/test_shared_visual_v741.py`、双语 `docs/motion-v7-4-1.md/.en.md`、双语 `docs/motion-v7-4-0-findings.md/.en.md`；同步状态、索引、研究决策和路线图双语条目。旧源码、协议、测试、CI、凭据与旧产物保持不动。

阶段固定 `self-test → preflight → lock → calibrate → diagnose → verify`。每阶段 stdout 单 JSON、失败非零、退出码 1；正式锁独占创建、只读保存首次摘要；校验前序锁与 pin 后再领取；遇到输出已存在或状态不明先只读停下。真实参数：

```sh
PYTHONPATH=. python -B -m experiments.motion_v741_run self-test
PYTHONPATH=. python -B -m experiments.motion_v741_run preflight --device cuda
PYTHONPATH=. python -B -m experiments.motion_v741_run lock --old-root <old-root> --old-pin <aggregate-sha> --recover-from <failed-v741> --out <new-out> --device cuda
PYTHONPATH=. python -B -m experiments.motion_v741_run calibrate --old-root <old-root> --out <new-out> --pin <protocol-pin> --device cuda
PYTHONPATH=. python -B -m experiments.motion_v741_run diagnose --old-root <old-root> --out <new-out> --pin <protocol-pin> --calibration-pin <calibration-pin> --device cuda
PYTHONPATH=. python -B -m experiments.motion_v741_run verify --out <new-out> --pin <protocol-pin> --calibration-pin <calibration-pin> --manifest-pin <manifest-pin>
```

- `self-test`：CPU 公开几何/基线/合成边界与**小规模拟锁链**（临时目录真实 pin/claim/篡改/重复拒绝）小测，零旧档读取；不依赖 CUDA，也不做跳过项声明。
- `preflight`：公开 CUDA 零更新，确定性 FP32、TF32/AMP 关闭、无 CPU 静默回退；batch 16、CPU 辅助 6 线程、岭回归 CPU float64 单线程后恢复；小样本公开原生离散坐标/拒答/命中/双对 CPU/CUDA 对比与同设备重复，并做小样本 FULL/CUT 梯度零更新与线代检查；另报岭探针跨设备最大分差、近并列、分类差异和 tie 抖动，不把数值并列抖动误报成模型变化。完整验证与正式运行分离。
- `lock`：先核对旧聚合 pin、summary 的 `unresolved`/`follow_up=false`、train/cal 链、全部 30 资产和 V7.4.0 基线源码未被修改；协议/几何/基线核验完成后才创建输出目录并领取 lock；失败不留下已领取正式锁。
- `calibrate`：只接触 CAL 模型输出；用已验证旧权重和 I 重建 20 模型×10 时点×3 来源共 600 个探针逻辑槽位，保存全部参数/常量/重复列处理/计数/摘要到本地只读文件；CPU 单线程拟合后恢复 6 线程，不读 EVAL。
- `diagnose`：核对旧资产、校准 pin/完整探针清单与全部参数，领取唯一锁后只运行一次公开 EVAL；保存 F/R/Z/I 数据、时间匹配、收缩摘要、原读出器与当步交叉、历史梯度与冻结局部梯度；禁止 EVAL 拟合/重估/阈值搜索；优化更新为 0。
- `verify`：只从整型交叉表、混淆矩阵、梯度标量和历史回执重算边际、分母、门槛、同种子投票、点积/缺失可加性和锁链，不重跑前向；校验 manifest 所列三个 JSON 及 `.sha256` 边车；任何哈希、身份、非有限、泄漏、等价性、计数或重复执行异常均停止。新探针与逐题/模型留在本机，不上传。

**公开回归与本机结果**：`tests/test_shared_visual_v741.py` 共 18 项，覆盖时间偏一、未来帧不影响 F 及其探针、R 只读至 t、S/O 原行配对、多批提取顺序、历史日志故障、F₀/R₇/Z₇ 与读出总数边界、相反 CUT 分支、零梯度、常量秩、精确并列、零标准差、迁移复用来源归一化、校准冻结、乱序/线程恢复、W=31/32/33、191/192、64/65、差 25/26、75% 整数边界、缺端点、3/5 与 4/5、跨种子拼票、最后权重/探针损坏零锁、聚合一格篡改、伪造旧 pin、重复执行、孤立合成仓库源码篡改、小锁链自检、原生 V7.4.0 FP32 梯度日志往返、I 模型 CUDA 状态/设备、收缩联合 16 通道、CUDA 双事件计时异常结束拒绝，以及 R1 快照与 600 槽位恢复约束测试，另含公开 CPU/CUDA preflight。本机运行：专项 18/18 通过（含无 CUDA 跳过说明的 CPU 路径），`self-test` 全部布尔来自实际测量，`preflight --device cpu` 与 `preflight --device cuda` 通过（原生离散差异 0、同设备重复一致、探针最大分差约 6.47e-4、近并列 100、分类差异 0、非 tie 抖动 0，CUDA 双段 `timer_smoke_s` 为校准 1.454477783203125 秒、诊断 0.046758655548095704 秒），合成旧资产链的 `lock→calibrate→diagnose→verify` smoke 通过（CPU，合成数据判定无科学意义，`verify` 重算一致）。合成 smoke 与公开预检不是正式结果。

## 6　条款对照与未验证

|设计条款|实现位置|验证|状态|
|---|---|---|---|
|§2 基线/版本/锁链|`motion_v741_run.py` lock/verify；`motion_v741.py` 常量|合成旧根 lock、损坏/伪造/篡改/重复测试|公开通过；正式未跑|
|§3 公开几何/流/时间|`geometry_audit`、`extract_model`、`baseline_checks`|几何 1344/336/0/512、F/R 因果、未来独立性、基线|通过|
|§4.1 岭回归探针与迁移|`sketch`、`fit_ridge`、`apply_ridge`、`evaluate_probe`|tie/zero std/来源归一化/冻结保存、Z₀ 指标|通过|
|§4.3 主判定与当步交叉|`main_counts_from_B`、`seed_decision`、`decide_main`|全部边界、缺端点、3/5 与 4/5、拼票、读出失败|通过|
|§5.1 时间/收缩辅诊断|`time_match_summary`、`dispersion`、`contraction_summary`|时间偏一、常量秩、控制、结构校验|通过|
|§5.2 历史与局部梯度|`validate_history_logs`、`gradient_for_batch`、`gradient_local_measure`|FULL/CUT 分支、零梯度、16 批零更新、可加性|通过|
|§6 阶段/锁/回归|`motion_v741_run.py`、`test_shared_visual_v741.py`|18 项公开回归、CPU/CUDA preflight、合成全链 smoke|通过；正式未跑|

**未验证**：正式 CUDA 一次诊断（20 模型 EVAL、15 权重局部梯度、600 探针、全部 T/R/X/Z/I 表）、真实 GPU 峰值/耗时、正式主判定与后续公开复验、CI 状态（不等待）、合并。Dot 一次性交接手册位于 `/home/link/genesis-motion-v741-handoff.md`。
