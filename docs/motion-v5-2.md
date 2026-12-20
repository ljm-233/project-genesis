# V5.2 · 空白响应会干扰下一步预测吗？

[上一轮](motion-v5-1.md) 的公开慢球窗口上，E 在 t=5 的自主状态 RMS 为 0.38018，空白自主状态 RMS 为 0.37988。预测头可能把大部分共同响应抵消掉。本轮直接干预预测增量，检查定位、运动与拒答。沿用 [V5](motion-v5.md) 的 D/E 冻结模型和原读出器，模型参数和正式成绩保持不变。

**English summary.** Use the frozen V5 public fixture only. Compare isolated cuts and closed-loop feedback, with matched blank-state subtraction, blank-increment subtraction, bias removal and four balanced time permutations. Keep the recurrent memory intact. No optimization, official exam, or rescoring.

## Dot 执行手册

独立干净工作树，核对交接指定的完整提交。用 V5.1 原环境，CPU 单线程、确定性 FP32。以下命令用 fish。先做专项测试和自检。

```fish
set py /home/link/trainvenv/bin/python
git rev-parse HEAD
git status --short
$py -B -m unittest discover -s tests -p 'test_shared_visual_v52.py' -v
and $py -B -m experiments.motion_v52 self-test
```

要求 8 项测试通过且无跳过，退出码 0。自检使用随机模型，公开域 200 窗，取 16 窗，replay_match 和 common_first_step 为 true，affine_max_error ≤ 0.00002，wrong_orders=4，archive_reads 和 optimizer_updates 都为 0。无参数默认只自检。

通过后只执行一次 diagnose。root 填 V5 原始存档根目录。reference 指向 V5.1 首次生成、单独保存在 V5 存档外的 summary.json。五项摘要全部从独立留存的首次记录读取。禁止用现算摘要替换。任一门禁失败就暂停并回报。

```fish
set root /home/link/genesis-motion-v5-private
read -P 'Original V5.1 summary.json path > ' reference
read -P 'V5 plan SHA-256 > ' plan
read -P 'V5 frozen SHA-256 > ' frozen
read -P 'V5 manifest SHA-256 > ' manifest
read -P 'V5 handoff SHA-256 > ' handoff
read -P 'V5.1 summary SHA-256 > ' refpin
set work (mktemp -d ~/genesis-v52.XXXXXXXX)
and $py -B -m experiments.motion_v52 diagnose --root "$root" --reference "$reference" --reference-pin "$refpin" --plan-pin "$plan" --frozen-pin "$frozen" --manifest-pin "$manifest" --handoff-pin "$handoff" --out "$work/summary.json" --execute-diagnostic
and echo "$work/summary.json"
```

要求退出码 0，verified_pairs=10，reference_match=true，optimizer_updates=0。应有 10 行，每行两档速度，每档 100 窗、五步。独立保存首次输出的新摘要并复核。只回传诊断提交、退出码、聚合 summary.json 和新摘要。停止，不训练、不重新评分、不合并。

沿用 V5.1 的读取白名单和锁校验，另读经哈希验证的 V5.1 汇总。核对 V5 原 300 项公开状态 RMS、V5.1 的 50 项空白 RMS 和每种子每臂每速度每步的覆盖与命中计数。核对的是聚合，无法据此证明逐题完全相同。程序不读计划正文、封存考试或逐题预测，不改变旧文件。输出必须是项目和 V5 存档之外的新文件。

## 两种干预只差什么

用同一冻结模型从两张全黑图起步，之后只接自己的预测。记这条原始路径的空白状态为 b，普通路径当前状态为 h，预测头 P(h)=Wh+c，其中 W 表示卷积，c 是按通道广播的偏置。所有干预只改变加入当前特征的增量，作用于全部 16 个通道。保留进入下一次更新的原循环状态 h。

| 分支 | 增量 | 用途 |
|---|---|---|
| original | P(h) | 自主基准 |
| hidden | P(h−b) | 在预测头入口减空白状态，保留 c |
| delta | P(h)−P(b) | 扣除整个空白预测增量，含 c |
| bias_only | P(h)−c | 只去偏置，检验偏置本身的作用 |

同样的 h 和 b 下，hidden 减 delta 等于 c。程序在每个原始切点检验这条恒等式。若单步两种方法差很多，先看偏置与离散读出边界。连续干预从第二步起可能面对不同输入和状态，不能继续将分支输出相减解释为偏置。scales 分别列出空白状态全通道 RMS，及 P(b)、Wb、c 在后 12 个学习通道上的 RMS。各项先逐窗取 RMS 再平均，不直接相减这些标量。

## 时间轴和错配

- H1 到 H5 分别使用 b₀ 到 b₄。b₀ 已处理完两张空白输入。b₅ 在预测第五帧之后才形成，不能用来修正第五步。
- single 在每一步从原自主前缀独立分叉一次，步幅从原路径的上一读出点算起。continuous 从 H1 开始每步干预并回灌本分支预测，步幅从本分支上一读出点算起。H1 起点均为最后一张真实输入的球心，仅作测量。所有分支 H1 的两种执行方式须逐项相等。关闭干预的两种执行方式均须逐项复现原 forward。
- hidden 和 delta 各加四套错配。固定随机种子 52 抽出循环顺序 (2,0,4,1,3)，按此循环前进 1、2、3、4 位，锁定每列四个不同的非匹配时刻。每条序列各用五个空白状态一次。只取预先生成的空白路径，不取小球未来观测。单步覆盖所有错误时刻，连续只覆盖四种错排。错配同时改变了状态内容和幅值。

## 判读顺序

先看 E 慢球 H5 的 single.delta，再看 continuous.delta。每格 hits 为位置误差 ≤0.25 m 的数量，分母固定 100。用 vs_original 区分新增回答、恢复正确定位、原命中丢失和净变化。只要缺答就不计算整格 MAE、P95 或不完整配对的 MAE 降幅。motion 要两端均有效，向量误差 ≤0.125 m 才计入 within_tol。wrong_time 列出四套错配的命中和覆盖，另列匹配相对错配均值与最高命中数的增量。

exploratory_screen 按模式自动列出逐种子结果和支持数。若至少 4/5 个配对种子在同一种模式下同时满足下列三条，再把该模式列为值得跟进的线索。

1. 匹配 delta 相对 original 多命中至少 5/100，且有效回答数不下降。
2. 匹配 delta 的命中数高于 bias_only 和四个错配的均值。
3. 同组 H1 的命中数相对 original 最多下降 1/100。

若仅单步改善，检查滚动反馈为何抵消收益。若连续也改善，结合快球、D 组、hidden 及步幅向量误差决定是否设计新训练。若只去偏置也有相似收益，先研究预测头。若均无改善，大状态幅值本身不足以解释失误。空白样例属于分布外输入，干预也可能移除有用信号，阴性结果不能排除背景影响。上述规则仅用于选择后续实验。
