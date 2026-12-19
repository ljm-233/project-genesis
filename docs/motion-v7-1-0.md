# Genesis V7.1.0 · 先保留两种解释，再更新记忆

[系列研究发现](motion-v7-1-findings.md) · [下一轮外部观察记忆](motion-v7-1-1.md)

[前五轮发现](motion-v7-findings.md) · [完整路线](genesis-memory-roadmap.md) · [实现](../experiments/motion_v710.py) · [运行入口](../experiments/motion_v710_run.py)

**English summary.** At a specified suspect frame, fork two frozen visual histories. One rolls past the suspect observation, the other rebuilds from the last reliable frame and the suspect one. Compare forecasts with the next reliable observation in feature space. Select one recurrent state before forecasting again. This is a single delayed decision with a known decision window. No learned detector, retrieval or parameter updates are involved.

## 实验边界

使用 V7.0 的五个 Clear 种子及各自原读出器。单线程确定性 CPU、FP32。只用新公开合成场景，不使用正式试卷、逐题预测、Mixed、检索库或外部动作。固定 +1 秒为可疑时刻，+2 秒保证看见真球。是否能自动发现变化时刻、持续干扰下能否保持多条历史，留待后续验证。

举例，球在第 0 秒到达 20 m，原速向右 0.5 m/s。第 1 秒看到 21 m 的球。它可能已加速，也可能是亮斑。两种解释分别在第 2 秒预期 22 m 和 21 m。收到第 2 秒的图像后才允许选路径，预测第 3 秒。算法只看图像，示例中的坐标用于解释。

## 冻结策略

1. 观察 −4 到 0 秒共五张真图。第 1 秒只分叉一次。skip 用预测的第 1 秒潜变量继续更新旧状态。restart 从零重放第 0 秒和第 1 秒的画面。两者分别保存第 1 秒末的隐藏状态和第 2 秒预测。observe 是连续采纳所有图像的独立对照。
2. 真、假两世界共享上述计算。每个单一预测在揭晓前都不能同时命中两题。t2_either 是两个候选至少一个命中的计数，只描述候选覆盖。不得与单答案成绩混用。
3. 将第 2 秒新图编码。投影仅取 12 个学习通道，各通道减去空间均值，展平后算余弦。margin 为 restart 相似度减 skip 相似度。大于零选择 restart，否则保留 skip，平局单列。这个差值没有概率含义。决策看不到坐标、标签、未来或解码分数。
4. delayed 只取获选状态，再读一次第 2 秒真图，更新后输出唯一的第 3 秒落点。reuse_full 用同一个选择，但把 restart 状态换成一直采纳画面的完整历史，用于隔离重置的贡献。固定 skip、restart、observe 各自也接收第 2 秒真图。source_reference 由真实来源选择状态，仅作额外信息参照。pixel 根据第 0 与第 2 秒的图像定位做两秒差分外推，不使用来源标签。已知两张可靠图且运动从第 0 秒起恒定，这个简单基线足以解题。

## 题目和验收

- 两块公开区域中心为 (37,10) 和 (10,27) m，另用 (54,37) m 自检。真实图像与 V7.0 候选域、原中心夹具、各区域之间按像素哈希隔离。没有声称隔离所有历次探索。每区 25 个起点、四向、两档，共 200 段前缀。
- 清晰和噪声两档，噪声为 +1、+2 时刻各自独立的 [0,0.06) 均匀正噪声，截断并量化至 8 位，同对共享噪声。speed 互换 0.5 和 1 m/s，left 和 right 分别旋转 90°。真变化沿新速度走，假球世界沿旧速度走。两者的 +1 图完全相同。+2 真实落点至少相隔 1 m。另设正常运动对照。所有预定规则固定在代码，未对评测样例拟合。
- 每种子 2,400 对严格歧义题，另有 800 道正常题。主指标是 +3 秒真假世界均命中（欧氏误差 ≤0.25 m）的对数。对内配的是两种世界，与早期反方向配对不同。按场景和初速分层。缺答保留分母，组内缺答则 MAE 为空。额外报告来源选择、选对仍未命中、选错却命中、成对新增和损失。按种子分别看，重复轨迹不视为独立试验。
- 探索线按同一种子判定。delayed 对 observe、skip、restart 三组分别至少多 5 个百分点双对（各 120 对）。清晰及噪声正常题命中率相对 observe 各最多降 5 个百分点。每种条件和世界的最终作答率均至少 95%。至少 4/5 种子支持才令 follow_up 为真。reuse_full、来源和像素对照不参与筛选。若 reuse_full 更好，单列重置代价。若选择正确却定位失败，优先查候选状态。未通过同样正常交付，不能看结果改阈值。

## Dot 一次性交接（Arch / fish）

独立干净工作树，使用交接给出的准确 HEAD。使用原 V7.0 的 Python 环境、私有根目录和独立只读摘要目录。先确认版本与工作树。目录位置按本机实际填写，pins 下为 plan.sha256、frozen.sha256、handoff.sha256、manifest.sha256 四份原始只读记录。程序核对预先登记的四个摘要，通过冻结清单绑定计划，不打开 plan.json 正文。只读取聚合、清单、五份 Clear 权重和五份读出器。

```fish
git rev-parse HEAD
git status --short
set py /home/link/trainvenv/bin/python
set root /home/link/genesis-motion-v7-private
read -P 'Original V7.0 read-only pins directory > ' pins
set work (mktemp -d ~/genesis-v710.XXXXXXXX)
and $py -B -m unittest discover -s tests -p 'test_shared_visual_v710.py' -v
and $py -B -m experiments.motion_v710_run run --root "$root" --pins "$pins" --out "$work/report" --execute-diagnostic
and sha256sum "$work/report/protocol.json" "$work/report/summary.json"
```

仅需一次交接。9/9 专项通过后，run 自动完成公开自检、验锁、记录协议、冻结诊断和聚合，不需要中途确认。无参数默认只做 self-test。检查原生前向一致、各区零交集、5 组核验、每种子 2,400 对、零更新。独立保存并复核首次两个 SHA-256。只回传提交、环境、退出码、核验摘要、逐种子关键结果和 summary.json，保留本机原件。路径和工作目录等常规问题自行处理。只有影响有效性的异常才暂停并保留现场，不覆盖输出、不重训、不重评旧卷、不改门槛或合并。
