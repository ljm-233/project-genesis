# V6.2 · 两张相同的近照之前，模型记住了什么？

[预定研究设计](motion-v6-series.md#v62) · [V6.1.1 的发现和时间尺度提议](motion-v6-1-1.md) · [诊断代码](../experiments/motion_v62_state.py)

**English summary.** Frozen V6.1 checkpoints only. Pair opposite motions with the same last visible frame and mask. Compare intact, reset and swapped states against a visible reference. No training, private exam, per-window predictions or V6.1.1 weights are needed.

## Dot 手册（Arch / fish）

使用本轮交接指定的独立干净工作树。保持 V6.1 的 Python 环境，CPU 单线程、确定性 FP32。只用 **PR #30 的原 V6.1** 存档，基线 `50a130b8d196a51a4ccf2bf15a1ecfa6df78a9c0`。禁止使用后来的 32 帧实验存档。

### 1. 无存档自检

先核对 HEAD 和工作树。无参数默认 self-test。仅对随机模型用公开画面生成临时测试探针。

```fish
set py /home/link/trainvenv/bin/python
git rev-parse HEAD
git status --short
$py -B -m unittest discover -s tests -p 'test_shared_visual_v62.py' -v
and $py -B -m experiments.motion_v62 self-test
```

要求 6/6 无跳过，退出码均为 0。200 窗、100 对、历史长度 2/4/6，四项布尔检查为 true，archive_reads 与 optimizer_updates 为 0。任何异常都暂停。

### 2. 自检通过后仅执行一次公开诊断

从独立留存的首次记录输入 V6.1 四个摘要。脚本只读取 frozen.json、score 中的 manifest.json 与 handoff.json、train 和 probes 内指定的 15 组文件。核对计划摘要的绑定，不打开计划正文。先验完全部文件再推理。清单中逐题文件只核对名称集合，不重新读取其内容。

```fish
set root /home/link/genesis-motion-v61-private
read -P 'V6.1 original plan SHA-256 > ' plan
read -P 'V6.1 original frozen SHA-256 > ' frozen
read -P 'V6.1 original manifest SHA-256 > ' manifest
read -P 'V6.1 original handoff SHA-256 > ' handoff
set work (mktemp -d ~/genesis-v62.XXXXXXXX)
and $py -B -m experiments.motion_v62 diagnose --root "$root" --out "$work/summary.json" --plan-pin "$plan" --frozen-pin "$frozen" --manifest-pin "$manifest" --handoff-pin "$handoff" --execute-diagnostic
and echo "$work/summary.json"
```

应有 verified_pairs=15、optimizer_updates=0、15 条聚合。独立保存并复核首次 SHA-256。仅回传提交、退出码、核验结果、摘要及聚合 summary.json。出错保留现场。停在此处，不重训、重评、修改存档或合并。

## 如何判读

公开中心 (32,32) m。最后可见 t=−1 的位置相同、来向相反，t=0 统一为灰度 127，目标在 +1，距最后可见两秒。只在 visible 参考分支使用真实 t=0。每条轨迹独立从零开始。F2 没有额外前缀，其保留与清零输出必须一致。F4 只作参照。

- keep 保留状态。reset 在 t=−2 后清零，必须复现仅看最近两帧的输出，同对两题输出一致且双对数为零。
- swap 交换 t=−2 后的状态。对照直接重放搭档前缀，报告相对原题及供体的命中。交换检查验证切点，不能单独证明记忆有效。
- 每档 50 对。both_valid 为两题均作答，both_hit 为两题均在 0.25 m 内。方向使用最后可见点到预测点的位移，正向分量须大于侧向绝对值。changed_xy 只计双方有效的坐标变化，另列作答状态变化。无效不算静止。
- F6 同一种子须同时满足净增 ≥10/100 对、两档各 ≥3/50 对、整体双答覆盖不降。至少 4/5 个种子支持才令 follow_up 为真。分别看双方均双答的对数、其中新增双对和恢复作答带来的双对。若全靠恢复作答，仅报告覆盖和命中变化。若 visible 也差，先查一般预测能力。遮挡图属于分布外输入，阴性结果无法单独证明遗忘。此筛选不改变 V6.1 正式判定。
