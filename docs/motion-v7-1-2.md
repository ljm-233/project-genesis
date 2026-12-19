# Genesis V7.1.2　连续事件记忆与内容检索

[研究路线](genesis-memory-roadmap.md) · [V7.1.1 协议](motion-v7-1-1.md) · [V7.1.1–V7.1.2 发现](motion-v7-1-1-findings.md) · [V7.1.3 设计草案](motion-v7-1-3.md) · [记录库](../experiments/observation_memory.py) · [实验](../experiments/motion_v712.py) · [入口](../experiments/motion_v712_run.py)

**English summary.** Recall 2/4/6 consecutive frames from a single past visit with explicit max-age, visit, visibility, time-continuity and scope checks. Compare reconstructed history, repeated two-frame controls, reordered six frames and a simulator six-frame reference. Separately compare fixed-latest, end-frame SSE and visible-sequence matching on identifiable distractor sets; report strict-ambiguity ceilings without including them in the gates.

## 基线

本实验基于 PR #35、分支 `experiment/motion-v7-1-1` 的锁定提交
`cd71d48c20f273f6b2648a9b4cf4666bb81bc6fd`，在其上建立独立工作树与分支
`experiment/motion-v7-1-2`。不修改旧实验、模型、读出器或验收阈值；旧接口保持兼容。

## 观察记录与 `recall_window`

`Ledger` 保持原有 `append`、`clear`、`recall` 语义，并新增 `recall_window(scope, now, length, mode="content", max_age=None, sequence_frames=2)`：

- 只支持 `length` 为 2、4、6；只返回同一 `Scope`（实例、分区、场景、轨迹四字段）内的记录。
- `now` 对应的当前帧为缺帧（`visible=False`），且 `now-1` 可见且与缺帧同 `visit` 时触发；不满足或空结果返回 `None`。
- 候选窗口必须占据连续整数时间戳、全部可见、全部属于同一次 `visit`、该 `visit` 不等于当前 `visit`、所有帧 `received <= now` 且 `time < 当前可见帧时间`。
- `max_age` 限制最老帧距今（`now - oldest.time`）；不设置时不做年龄截断。
- `mode`：`latest` 取最新窗口；`content` 按当前帧与候选末帧的像素平方差排序；`sequence` 按当前可见连续后缀与候选同长度后缀的像素平方差排序，只使用 `received <= now`、可见且同当前 `visit` 的当前画面；同分取较晚窗口。
- 返回按时间升序的 `Observation` 元组，保留原始 `time`、`received`、`visit` 和像素字节；`Forecast` 只在 `_predictions`，不进入观察索引，不会被召回。

## 实验一：记忆重建

公共几何沿用 V7.1.1 的三个公开中心 `(37,10)`、`(10,27)`、`(27,54)`，每个中心 200 条轨迹、共 600 条（300 对反向双题）；六帧历史由公开 V7.0 轨迹向前补一帧得到，审计与 V7.0 干净候选帧零交集。旧片段为连续六帧 `f0..f5`（历史上依次出现），当前真实帧 `q` 替代旧片段末帧 `f5`，避免重复编码；所有组共享重访相位，最后两帧均为 `f4, q`。目标为 H1、H2 两个未来落点。

| 组 | 模型输入（最后一帧为当前真实帧 `q`） |
|---|---|
| A | `f4, q`（两帧召回） |
| B | `f2, f3, f4, q`（四帧召回） |
| C | `f0, f1, f2, f3, f4, q`（六帧召回） |
| D | `f4, f5, f4, f5, f4, q`（两帧原顺序重复三次，末帧替换） |
| E | `f0, f1, f2, f3, f4, q`（模拟器连续六帧参考） |
| F | `f3, f2, f1, f0, f4, q`（六帧召回前四帧逆序，最后两帧不变） |

正确召回且输入逐值相同时，C 与 E 的 H1/H2 预测及隐藏状态逐值一致，作为工程验收写入自检与测试。D 只检查重复更新，F 只检查顺序，二者不纳入硬门槛，解释时按分布外处理。

## 实验二：内容检索

每个实例的观察记录中有五个访问片段：

1. 正确连续运动片段；
2. 同一当前落点、方向垂直的相近片段；
3. 同一当前落点、速度不同（0.5 与 1 m/s 互换）的相近片段；
4. 较新但位置无关的片段；
5. 已过期（超出 `max_age=50`）的高相似片段。

四种有效候选的结束时间块为 `-14/-26/-38` 与最新无关片段 `-2`；正确片段按轨迹对平衡，`rank=(i//2)%3`（每对共享同一排名；完整 300 对时三个排名各 100 对、各行各 200 条），候选插入顺序按五槽轮转，并审计 `slot_order_balance` 中每种候选类型与五个插入位置的交叉计数（完整数据每格 120 次）。当前可见后缀为 `[f4, q]`（前一可见帧与当前帧）。比较 `latest`（固定最近）、`sse`（末帧像素 SSE）和 `sequence`（可见连续后缀序列匹配，2 帧）。另加 `pixel_cv` 参考：只用当前两张可见画面 `[f4, q]` 的像素定位做匀速外推 H1/H2，不参与原门槛。过期片段必须被 `max_age` 排除；候选顺序和时间位置做平衡。

严格歧义组单独构造：当前只有一帧 `q` 可见，同对的两个候选具有完全相同的候选内容、时间、插入顺序和当前输入；候选末帧逐值相同、之前历史相反，较晚候选按轨迹对奇偶交替轮转，逐对验证记录一致。报告理论上限（召回 0.5，H2 双对 0），单独计分，不进入判定门槛；正式运行断言各策略召回率不超过 50%、H2 双对为零。

## 探索性验收

五个 V7 Clear 冻结种子，CPU 单线程、确定性 FP32、零优化更新；清晰与噪声条件分别评估。每个种子须清晰和噪声都通过；至少 4/5 种子满足才令对应 `follow_up` 为真。两项实验独立判定，不互相替代。

实验一（仅 C 进入主门槛，F 单列）：
- C 的 H2 双对率 ≥ 90%；
- C 相对 A、D 的 H2 双对率各提高 ≥ 20 个百分点；
- C 的 H2 作答覆盖率 ≥ 99%。

实验二（可辨识组）：
- `sequence` 召回正确率 ≥ 90%；
- `sequence` 的 H2 双对率相对 `latest`、`sse` 各提高 ≥ 5 个百分点；
- `sequence` 的 H2 作答覆盖率 ≥ 95%。

输出逐种子、清晰/噪声、快慢球（0.5/1 m/s）的召回正确率、覆盖率、H1/H2 命中与双对、累计方向与步幅（相对当前中心），以及 H2 相对预测 H1 的单步指标：`step_valid_endpoints`（H1/H2 均有效的端点数）、`step_direction`（在有效端点上的单步方向正确率）、`step_stride`（单步预测步幅/真实步幅）；另报相对参考状态的偏离、检索耗时、原始像素存储字节，并单列“召回正确但 H2 未命中”数量。`pixel_cv` 参考按同一指标字段报告，不进入验收门槛。

## Dot 一次性交接（Arch / fish）

先以交付提交建独立干净工作树；下列步骤一次跑到底。只有影响有效性的异常才暂停并保留现场。`run` 会读取 V7.0 私有归档；`self-test` 不读取归档。

```fish
set py /home/link/trainvenv/bin/python
set root /home/link/genesis-motion-v7-private
set pins /home/link/genesis-motion-v7-pins
set work (mktemp -d ~/genesis-v712.XXXXXXXX)
and test -n "$pins"
and git diff --quiet HEAD --
and $py -B -m unittest discover -s tests -p 'test_shared_visual_v71*.py' -v
and $py -B -m experiments.motion_v712_run self-test
and $py -B -m experiments.motion_v712_run run --root "$root" --pins "$pins" --out "$work/report" --execute-diagnostic
and sha256sum "$work/report/protocol.json" "$work/report/summary.json"
and cat "$work/report/protocol.sha256" "$work/report/summary.sha256"
```

确认专项无跳过、自检 `native_match=true` 且 `archive_reads=0`、协议与摘要哈希与首次输出一致。复核两个摘要与 `summary.json` 中的 `exp1_screen` / `exp2_screen`、五种子与零更新；只回传提交、环境、退出码、核验、逐种子聚合指标、两条判定和摘要。不读取或上传封存卷、逐题预测、权重，不训练、不调阈值、不覆盖、不重复评分、不合并 PR。
