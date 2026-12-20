# V6.2.1 · 灰色遮挡图在哪一步影响了定位？

[记忆路线](genesis-memory-roadmap.md) · [V6.2 原诊断](motion-v6-2.md) · [四组实现](../experiments/motion_v621_cross.py) · [运行入口](../experiments/motion_v621.py)

**English summary.** Cross the residual base and the memory update at a single missing frame. Reproduce the V6.2 masked branch, compare it with a native two-step rollout, then change one input at a time. Use frozen V6.1 weights and the public fixture only. F6 is primary. Success would show the effect of bypassing this mask under specific conditions. It would not establish a general memory duration.

## 起点与边界

V6.2 的原始聚合来自提交 `cebeb5a9f10c4b87cb532b5e4a325138a19bf2e5`，SHA-256 为 `3531b49830f6fb8be6930307845a49590281350ffb8d3d5938da37ee764279b4`。全部 15 组保留、清零、交换状态时都答满 200 题，各自落点命中均为 0。F6 五个种子在无遮挡时全部双对。保留状态时种子 2、3 的方向双对分别为 26 和 20 对，全来自快球。种子 5 的 200 个坐标都因清零而改变，方向双对仍为零。原探索结论保留为 0/5。

复用 V6.2 的公开 100 对题。最后可见时刻为 −1 秒，灰图在 0 秒，目标为 +1 秒。F6、F4、F2 分别只有 5、3、1 张真实可见图。遮挡前的历史固定。所有分支都无法读取真实第 0 秒图、未来图、位置或速度。公开夹具原有的无遮挡参考图在进入诊断前丢弃。位置只供离线评价。

## 一次只换一个输入

模型先把最后可见图写进状态 h。用最后可见特征加上模型自己预测的变化得到第 0 秒的特征 P。另将灰度 127 的遮挡图编码成 M。从同一 h 出发，分别用 M 或 P 更新一次状态。第 +1 秒的预测等于表中的起点特征加上由更新后状态生成的变化量。四组都没有外部动作。

| 组 | 残差相加的起点 | 更新状态用的输入 | 校验 |
|---|---|---|---|
| A | M | M | 逐元素等于原遮挡前向，汇总复现 V6.2 keep |
| B | P | M | 与 A 使用同一变化量 |
| C | M | P | 与 D 使用同一变化量 |
| D | P | P | F4/F6 逐元素等于从最后可见帧自主推演两步的第二步 |

P0 单独检查第一步，真值是最后可见位置与目标位置的中点。F4/F6 的 P0 必须与原生两步推演第一步逐元素相同。F2 可见前缀短于接口下限，沿用同一更新方程，检查所有分支同对输出完全一致。它只作阴性对照。B/C 是人为组合，可能偏离训练分布。D 相当于知道何时跳过遮挡图，不能据此认定模型能自行识别遮挡。

## 预先约定的判读方法

1. 以 F6 的全部五个种子为主，先看 P0 和 D。若自主两步本身也很弱，优先检查可见前缀和自由推演。F4 只作参照。原 V6.2 的无遮挡结果不能代替 D，因为无遮挡分支多看了一张真图。
2. 对每个种子统计双对数（同对两题各自误差 ≤0.25 m），整体分母 100 对，慢快各 50 对。BA 表示 B 减 A，CA 表示 C 减 A。两者分别测只换起点、只换状态更新输入带来的变化。DC、DB 在另一输入已换为 P 时重复比较。DA 给出两者都换的总差。交互量为 DC−BA，单位为对。解码和命中判定均会引入非线性，交互量不能直接解释为内部机制。
3. 每项沿用 V6.2 的探索线。一个种子须同时满足净增至少 10 对、慢快各净增至少 3 对、整体双答覆盖不降。至少 4/5 种子满足才标 supported。五项均为描述性筛选。若只有 DA 明显改善，保留两者共同作用的解释。若 BA、DC 均支持，优先复查起点。若 CA、DB 均支持，优先复查状态更新。若两类均支持则同时报告。不得选择种子或改动旧结论。
4. changes 区分共同双答上的新增与丢失，以及由恢复作答或拒答造成的变化。拒答保留在总分母，组内有拒答则该组 MAE、P95 为 null。location 单列停在最后可见位置、落在真实中点、与 P0 解码坐标相同、距 64 m 场地边界不超过 3 m 的次数。坐标相等只比较有效读出。边缘次数用于排查灰图下的空间偏差。P0 自身的 same_as_p0 就是有效数。方向按 V6.2 定义。任何改善只适用于这个公开夹具和冻结读出器。

## Dot 执行手册（Arch / fish）

使用交接指定提交的独立干净工作树和原 V6.1 Python 环境。只用 CPU 单线程确定性 FP32。任何一步不满足条件都暂停并保留现场。

### 1. 先自检

核对 HEAD 与交接提交完全一致且 git status 无输出，再执行测试。

```fish
git rev-parse HEAD
git status --short
set py /home/link/trainvenv/bin/python
$py -B -m unittest discover -s tests -p 'test_shared_visual_v621.py' -v
and $py -B -m experiments.motion_v621 self-test
```

要求 7/7 无跳过，两次退出码均为 0。自检应有 200 窗、100 对、可见帧数 1/3/5，masked_forward_match 与 f2_symmetry 为 true，native_free_match 包含 F4 和 F6。archive_reads 和 optimizer_updates 均为 0。

### 2. 通过后仅执行一次冻结诊断

root 指向 PR #30 原 V6.1 私有目录，按实际位置填写。prior 输入 PR #31 的 V6.2 原始 summary.json 绝对路径。四个摘要取自 V6.1 独立留存的首次记录。不要使用 V6.1.1。脚本先核验 V6.2 聚合及 V6.1 原锁、15 组权重和读出器。沿用原白名单，不读计划正文、封存考试或逐题预测。输出到独立新目录。

```fish
set root /home/link/genesis-motion-v61-private
read -P 'V6.2 summary.json absolute path > ' prior
read -P 'V6.1 original plan SHA-256 > ' plan
read -P 'V6.1 original frozen SHA-256 > ' frozen
read -P 'V6.1 original manifest SHA-256 > ' manifest
read -P 'V6.1 original handoff SHA-256 > ' handoff
set work (mktemp -d ~/genesis-v621.XXXXXXXX)
and $py -B -m experiments.motion_v621 diagnose --root "$root" --prior-summary "$prior" --out "$work/summary.json" --plan-pin "$plan" --frozen-pin "$frozen" --manifest-pin "$manifest" --handoff-pin "$handoff" --execute-diagnostic
and echo "$work/summary.json"
```

要求退出码 0、verified_pairs=15、matched_replay_groups=45（整体与两档速度各 15 组）、optimizer_updates=0、runs 共 15 条。复现的是 V6.2 已保存的 keep 聚合，旧文件没有逐题坐标供比对。任一不符即停，不重跑。独立保存并复核首次 SHA-256，只交回提交、环境、退出码、核验结果、摘要和新聚合 summary.json。不得训练、重评、改动旧存档或合并。
