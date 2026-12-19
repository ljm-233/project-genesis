# Genesis V7.1.6 鲁棒视觉预测训练实验

[研究路线](genesis-memory-roadmap.md) · [V7.1.5 协议](motion-v7-1-5.md) · [V7.1.5 发现](motion-v7-1-5-findings.md) · [V7.1.6 发现](motion-v7-1-6-findings.md)

**状态：正式实施协议，已执行；正式结论保持 0/5。** 基线提交 `8e02f7a870c96643ceda1e2a3ccf53234da944a1`，独立分支 `experiment/motion-v7-1-6`。原命令与阈值未改；公开汇总见 [V7.1.6 发现](motion-v7-1-6-findings.md)。本分支只包含实现、公开测试、协议与交接手册；不读取旧封存卷，不修改旧存档，不合并 PR。

## 训练协议

保留 V7 Clear 原始 `SpatialWorldModel`、EMA（0.99）、AdamW（学习率 0.001、权重衰减 0.01、梯度裁剪 5）、六帧历史、F6 两阶段及损失权重：前 1,000 步 `[1.]`，后 1,000 步 `[.8, .05, .05, .05, .05]`；A/B 五个配对种子，各 2,000 次更新，batch 16，共 40 轮、每轮 800 窗口。

- A 全程使用清晰末帧；B 前 1,000 步与 A 完全相同，后 1,000 步在每对相邻轮次中，对每个窗口恰好一次向六帧历史的最后一帧添加 `[0, 0.06)` 正噪声：
  - 选择按同对窗口共享，同对两成员在同一轮被选中；相邻两轮互为补集，逐窗口恰好一次。
  - 噪声用独立随机流生成，逐次（每个相邻轮次对）独立采样，同一对窗口共享同一噪声图；噪声只改输入末帧，未来教师目标始终清晰。
  - 噪声经过 `clamp(0,1)`、`round` 到 8 位像素，与既有 camera 量化一致。
  - 增广使用独立随机流，不消耗全局 PyTorch RNG，不影响模型初始化与训练窗口顺序。
  - 中点核验：每个种子 A/B 前 1,000 步后的在线模型与 EMA 状态哈希必须一致；否则停止。
- 计算预算：每臂 `steps=2000`、`windows=32000`、`target_frames=96000`、`state_updates=256000`；B `noisy_windows=8000`、`noise_pair_maps=4000`。

## 数据隔离与公开域重叠审计

新协议使用 8 个公开候选锚点 `(23,39) (41,25) (26,22) (38,42) (12,12) (52,52) (18,52) (46,12)`，在 `prepare` 阶段按整条轨迹家族随机分为 4 个训练家族、1 个校准家族、3 个封存评测家族；不读取或复用任何旧封存卷。每个家族 200 条轨迹、14 帧半米格自由飞行路径，任意两家族点集与帧哈希无交集。

`motion_v716_data.audit()` 明确报告与历史公开域的不可避免重叠：

- 历史公开域包含既有 V1–V7 公开锚点、V7.0 夹具与 V7.1 公开中心的有效渲染帧；
- 对全部/训练输入/评测历史/训练未来/评测未来分别报告 distinct 帧数和历史重叠数与比例；
- 平移等价运动类型为 8 种（4 方向 × 2 速度），8 个新家族全部复用，故运动类型重叠 8/8 为**不可避免**；
- 因像素半米格与历史公开锚点密集，历史帧重叠同样不为零，全部在 `audit.overlap` 与 `per_family` 中逐项报告，不声称数据帧完全独立。训练、校准、评测之间仍严格按家族隔离（跨家族帧重叠 0）。
- 训练窗口使用完整六帧输入 `p[:6]`（`TRAIN_HISTORY=6`），未来目标为 `p[6:11]`；评测历史为 `history_points` 的六帧并按有序帧摘要 `eval_history` 锁定。
- 配对语义明确区分且不改设计：训练使用同家族相邻的**同速反向**配对（共享 p[4]，末帧 p[5] 不同，速度相反且模长相同），训练噪声在这些配对内共享；评测使用 `PAIR_VELS` 的**快慢反向**配对（同一末帧，一快一慢、方向相反），评测噪声在这些配对内共享。两者统计与噪声共享口径不同，按各自协议执行。`audit.pairing` 如实记录。

## 评测与探索

主评测：新 3 个封存评测家族的 300 对 / 600 条轨迹，六帧历史 `t=-5..0`，自主推演 H1–H8。

- 主条件：清晰；以及使用独立新噪声种子（716）的末帧正噪声 `[0,0.06)`（同对共享，经 camera 量化）。
- 全部主指标沿用 V7.1.4 缺答协议：覆盖不足时正式 `mae_m`/`p95_m` 为 `null`，另报 `valid_only_mae_m`/`valid_only_p95_m`、有效相邻端点、方向/步幅分母；逐步报告命中率、双对率、覆盖率、方向、归一化步幅、学习特征 RMS、隐藏状态偏离（相对清晰自主状态）、拒答分类计数、快慢球分层；另报扰动传播统计：原始/学习/隐藏/预测增量 RMS、相对真实未来编码 RMS、视觉扰动余弦/内积（零范数缺失）、按原始 4/学习 12/全部 16 通道的 `ΔE=2⟨p,q⟩+‖q‖²`、公式匹配、放大/减弱比例及有效样本；并记录评分墙时。
- 保留基线：解析外推、真实帧读出、像素外推、静止基线。真实帧读出属于教师强制分支，方向/步幅以**该步真实起点**（`t=0` 中心或上一真实目标）计算，不再使用上一预测端点；其余自主分支仍以相邻预测端点计算。
- 探索组（不参与主判定）：不同正噪声强度（0、0.01、0.03、0.12）、零均值 0.06、六帧独立噪声 0.06、固定背景噪声 0.06（同一固定噪声图施加到所有六帧与样本）、未训练斜向运动（清晰与 0.06 正噪声）。固定背景与斜向仅作探索性诊断。

完整作答按各自统计组判断。某档缺答只影响该档及总组的正式 MAE 和 P95。方向按前向投影大于垂直投影绝对值判定。斜向探索的两个轴分量各为 ±1 m/s，速度为 √2 m/s，单列在 `by_speed.diagonal`。探索条件的状态偏离均相对同一批轨迹的清晰自主状态计算。

## 预注册验收

每个种子必须同时满足以下全部条件（B 为鲁棒训练臂，A 为清晰基线臂）：

1. 带噪 H4、H6 双对率相对 A 各提高至少 5 个百分点；
2. 清晰 H1、H4、H6 双对率各最多下降 2 个百分点；
3. 清晰及带噪条件下，快慢球 H4、H6 各自单题命中率最多下降 2 个百分点；
4. 各主判定步（H1、H4、H6，清晰及带噪）覆盖率至少 95%，且相对 A 最多下降 1 个百分点；
5. 至少 4/5 种子全部满足才通过；H8 单独报告，不参与判定；缺答沿用原协议，禁止事后更改阈值。

## 工程锁与分卷流程

- `prepare`：新建私有归档目录，随机抽取三组整家族，写入 `plan.json`、`plan.sha256`、公开审计、各分卷 `frame_sha256` 与 `split_locks`。
- `locks/train.lock`、`locks/calibration.lock`、`locks/evaluation.lock`：每个分卷首次使用时以独占创建的一次性锁锁定，重复执行直接拒绝；分卷失败也保留现场，不覆盖。
- `train`：读取训练分卷，训练 A/B 五种子各 2,000 步，核验中点在线/EMA 哈希一致，写 `frozen.json` 与 `frozen.sha256`（训练冻结锁，含全部权重摘要、中点与预算；`optimizer_updates` 为实际累计训练更新数 20,000）。
- `calibrate`：独立进程显式配置确定性 CPU、FP32、单线程，读取校准分卷，为十个冻结模型生成模板读出器，写 `calibration.json` 与 `calibration.sha256`（含实际环境和 `calibration_optimizer_updates=0`）。
- `score`：独立进程显式配置确定性 CPU、FP32、单线程；先完成全部十个权重与十个读出器的摘要核验，再领取 `evaluation.lock` 并读取封存评测分卷；写 `score/summary.json`、`score/checklist.json`（预注册评分清单、逐种子检查与 H8 单列报告）和 `score/manifest.json`。摘要区分 `training_optimizer_updates=20000` 与 `scoring_optimizer_updates=0`，并记录训练/校准/评分环境。
- `preflight --device cuda`：公开合成、零优化器更新的 CUDA 预检，核验 FP32/确定性/EMA 不变/noise stream 独立且逐窗口一次；`self-test` 不读私有分卷、不抽正式 split。

## 原分卷的 CUDA 修复流程（Arch / fish）

原提交 `b55983774d1d380410f6e6eae13c3b81f180516e` 在 1-B 首次加噪时中断。**本次不要再执行 prepare，也不要在旧目录继续训练。** 旧计划、锁、日志和 1-A 留在原处。单独记录失败尝试的资源消耗，不能把未完成的 1-B 当作一次完整训练。

第一阶段只运行公开回归和 CUDA 预检。使用修复提交的干净工作树，核对 HEAD 和批准的完整 SHA。保持原环境和确定性。检查实际退出码与零跳过，任何异常停止。

```fish
set py /home/link/trainvenv/bin/python
$py -B -m unittest discover -s tests -p 'test_shared_visual_v716.py' -v
and $py -B -m experiments.motion_v716_run preflight --device cuda
```

预检对干净批次和带噪批次分别执行五步损失和反向传播。要求 `noisy_backward=true`、`noisy_batch_device` 为 CUDA、`noisy_batch_windows=8`、`targets_unchanged=true`、在线与 EMA 均不变、优化更新为零。此时停下回报，等待恢复授权。

**以下只在另行批准整轮恢复后执行。** 使用已核准的修复提交，不切换代码。将 `failed` 设为原私有归档绝对路径，`parent_pin` 取自首次独立保存的计划摘要，`sha` 为批准的修复提交。另建全新日志目录，勿覆盖旧日志。需要本地 Git 包含原提交。核对原目录只有原计划及其摘要、训练锁、1-A 权重和回执，任何差异先停止调查。不要为了让检查通过移动原文件。

```fish
set log (mktemp -d ~/genesis-v716-recovery-logs.XXXXXXXX)
and test (git rev-parse HEAD) = "$sha"
and $py -B -m experiments.motion_v716_recovery --failed-root "$failed" --parent-pin "$parent_pin" --approved-commit "$sha" > "$log/recovery.json"
and set archive "$failed.cuda-fix-1"
and set pin ($py -c 'import json,sys;print(json.load(open(sys.argv[1]))["plan_pin"])' "$log/recovery.json")
and sha256sum "$archive/plan.json"
```

新计划沿用原家族、分区摘要、初始化、批次及噪声排程，记录原计划摘要和失败尝试来源。恢复命令不训练、不抽题、不生成评测样例。新目录只能创建一次。复核新摘要与 `pin` 一致，独立只读保存。确认新旧计划除 protocol、checks、recovery 外完全一致，protocol 仅训练源码摘要和提交变化。随后按下方手册**仅从 train 行开始**执行，使用新目录和新摘要，不重建工作树。全部五对从初始化开始，禁止加载旧权重。新尝试仍为 20,000 次更新，独立记录原失败尝试的额外开销。核验首次摘要和清单，阶段失败后保留现场。

## Dot 一次性执行手册（仅限首次运行，原分卷恢复禁止从头执行）

预检和测试无私有数据；正式阶段使用全新的私有归档目录，绝不读取旧封存卷。每个阶段只运行一次，若失败保留现场，不删除锁重跑。

```fish
set py /home/link/trainvenv/bin/python
# 执行前将本轮审核通过的完整 40 位提交写入 fish 变量 GENESIS_V716_SHA
set sha "$GENESIS_V716_SHA"
set out (mktemp -d ~/genesis-v716.XXXXXXXX)
set archive "$out/private"
set log "$out/logs"
mkdir -p "$log"
cd /home/link/project-genesis
and string match -qr '^[0-9a-f]{40}$' -- "$sha"
and git fetch origin experiment/motion-v7-1-6
and git worktree add --detach "$out/wt" "$sha"
and cd "$out/wt"
and test (git rev-parse HEAD) = "$sha"
and test -z (git status --porcelain | string collect)
and git diff --quiet HEAD --
# Do not use tee for checks: it can hide a failing upstream exit status.
and $py -B -m unittest discover -s tests -p 'test_shared_visual_v71*.py' -v > "$log/tests.log" 2>&1
or begin; cat "$log/tests.log"; false; end
and cat "$log/tests.log"
and grep -qx 'OK' "$log/tests.log"
and $py -B -m experiments.motion_v716_run preflight --device cuda > "$log/preflight.json"
or begin; cat "$log/preflight.json"; false; end
and cat "$log/preflight.json"
and $py -B -m experiments.motion_v716_run prepare --root "$archive" --device cuda > "$log/prepare.json"
and set pin (python3 -c 'import json,sys;print(json.load(open(sys.argv[1]))["plan_pin"])' "$log/prepare.json")
and $py -B -m experiments.motion_v716_run train --root "$archive" --pin "$pin" --device cuda --execute-training > "$log/train.json" 2> "$log/train.err"
and set fpin (python3 -c 'import json,sys;print(json.load(open(sys.argv[1]))["frozen_pin"])' "$log/train.json")
and $py -B -m experiments.motion_v716_run calibrate --root "$archive" --pin "$pin" --frozen-pin "$fpin" --execute-calibration > "$log/calibration.json"
and set cpin (python3 -c 'import json,sys;print(json.load(open(sys.argv[1]))["calibration_pin"])' "$log/calibration.json")
and $py -B -m experiments.motion_v716_run score --root "$archive" --pin "$pin" --frozen-pin "$fpin" --calibration-pin "$cpin" --execute-evaluation > "$log/score.json" 2> "$log/score.err"
and sha256sum "$archive/plan.json" "$archive/frozen.json" "$archive/calibration.json" "$archive/score/summary.json" "$archive/score/checklist.json"
and cat "$archive/plan.sha256" "$archive/frozen.sha256" "$archive/calibration.sha256" "$archive/score/manifest.sha256"
```

验收要点：专项测试无跳过；preflight `optimizer_updates=0`、`online_unchanged=true`、`ema_unchanged=true`、`noise_once_per_window=true`、`noise_independent_stream=true`；`prepare` 审计明确列出历史公开域与平移等价运动类型的不可避免重叠和训练/评测配对差异；train 的 A/B 中点在线/EMA 哈希逐种子相等、预算 2000/1000、B `noisy_windows=8000`、`frozen.optimizer_updates=20000`；`frozen`/`calibration`/`score` 摘要链完整，校准与评分实际环境记录为确定性 CPU FP32 单线程，评分摘要 `scoring_optimizer_updates=0`；score 清单逐种子输出全部预注册条件、至少 4/5 种子通过才 passed、H8 单列。各阶段 stdout 均为可 `json.load` 的单个 JSON；训练/评分进度只在 stderr。只回传提交、环境、退出码、核验、逐种子聚合指标、评分清单与摘要；不读取或上传旧封存卷、逐题预测、权重，不训练重跑、不调阈值、不覆盖、不合并 PR。
