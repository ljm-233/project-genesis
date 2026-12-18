# V4.2 · 为什么慢球到第五步会减速？

基于 [V4.1](motion-v4-1.md) 的 `61a9bd35714d7f6ac82a95fff1060e91d277be24`。冻结 V4 的 A/C/D 各五个种子，使用相同的 200 个公开窗口。主看 D 慢球 H5，回看 H3、H4 找偏差出现的时刻。快球 H3 和 A/C 各步作对照。每个种子、每档速度各 100 窗。所有结果仅用于解释，V4 判定保持原样。

**English summary.** Cross the current latent (predicted or observed) with the incoming recurrent state (free or replayed from equally long real history). Compare with a two-frame reset. Each intervention branches once from the original rollout. Only PL is autonomous. Use the original pinned V4.1 aggregate to verify PL before reporting any diagnostics. Share only the new aggregate.

## Dot 执行

在独立干净工作树核对交接指定的完整提交。使用原 V4.1 的 Python 和 PyTorch，CPU 单线程，保持确定性。以下命令用 fish。每段只有在上一段全部通过后才执行。任何错误立即停止并保留报错，不重跑旧实验，不改锁或容差。

```fish
set py /home/link/trainvenv/bin/python
git rev-parse HEAD
git status --short
$py -B -m unittest discover -s tests -p 'test_shared_visual_v42.py' -v
and $py -B -m experiments.motion_v42 self-test
```

要求工作树干净、6 项测试通过且无跳过、自检退出码 0。自检用临时模型，16 窗，64 张网格间对照最大误差 ≤0.125 m，三条路径逐项一致，pl_reference_match 为 true，存档读取和优化更新均为 0。此时没有检查本机训练权重。

随后只执行一次 diagnose。root 按本机实际路径填写。reference 是 V4.1 本机首次输出的原始公开 summary.json，位于 V4 存档之外。三个 SHA-256 均取自各次独立留存的首次记录。不要用现算的摘要替代，也不要把本机目录或旧存档发到 GitHub。

```fish
set root /home/link/genesis-motion-v4-private
read -P 'Original V4.1 summary.json path > ' reference
read -P 'V4 plan SHA-256 > ' pin
read -P 'V4 frozen SHA-256 > ' frozen
read -P 'V4.1 summary SHA-256 > ' refpin
set work (mktemp -d ~/genesis-v42.XXXXXXXX)
and $py -B -m experiments.motion_v42 diagnose --root "$root" --plan-pin "$pin" --frozen-pin "$frozen" --reference "$reference" --reference-pin "$refpin" --out "$work/summary.json" --execute-diagnostic
and echo "$work/summary.json"
```

先验证 V4 协议、V4.1 汇总摘要、版本及运行顺序。沿用 V4.1 的读取白名单，检查 frozen.json 与原 plan 摘要的绑定及全部 30 个文件哈希，再从同一份内存加载。程序不读 plan.json 本身、考试、旧评分或逐题结果。只在项目和 V4 存档外创建一个新文件。无训练、重评或替换读出器的入口。

要求退出码 0、verified_pairs=15、public_windows=200、pl_reference_match=true，15 × 2 × 3 共 90 格，每格五分支、每分支 100 窗。记录首次输出 SHA-256，回传提交、退出码、新摘要和新聚合文件即可。缺答是诊断结果，不要补值。遇门禁失败只回报失败位置。

## 在哪一步干预

预测 Hh，h 取 3、4、5。每次从原自由推演独立分叉一次。进入循环单元之前，记忆只处理到 h−2，当前特征来自 h−1。以 H5 为例，先处理到第 3 帧，再让第 4 帧进入一次更新，第 5 帧仅用于测量。

| 分支 | 当前特征 | 更新前的记忆 |
|---|---|---|
| PL | 自由预测 | 从 −1、0 两帧出发，之后使用自由预测特征 |
| EL | 真实编码 | 同 PL |
| PS | 自由预测 | 从 −1 到 h−2 全部使用真实编码，更新次数与 PL 相同 |
| ES | 真实编码 | 同 PS |
| Reset | 真实编码 | 从零开始只处理真实 h−2 帧 |

这里的 ES 是等长真实历史。早期实验中称为 ES 的两帧重做在本报告叫 Reset。替换特征时一起换 4 个像素通道和 12 个学习通道，读出仍然只看学习通道。EL、PS、ES、Reset 都使用额外真实信息，不能计入自主成绩。

每批要求 PL 与原始五步 forward、ES 与完整真实前缀的一步 forward、Reset 与最近两帧的一步 forward 在潜变量层逐项相等。另将 PL 两种读出的覆盖、位置和步幅统计与锁定的 V4.1 汇总逐格精确比对。该项只验证可用聚合，不能证明逐题输出相同。真实帧原读出和连续后取整须精确，连续误差上限仍为 0.125 m。

## 先看位置，再看步幅

- 首先看 original 的 within_025m 和有效数，再看 continuous 同方向的证据。每个分支的落点都与同一真实目标比较。effects 中 PL_EL 衡量只换当前特征，PL_PS 衡量只换记忆，PL_ES 衡量一起换，ES_Reset 衡量缩短真实历史。EL_ES、PS_ES 复核另一条件下的效果。
- 对每对分支分别数新增和丢失的有效回答、进入和离开 0.25 m 范围的样例。new_answer_within_025m 专数先前拒答且现在定位正确的样例。未答没有确认命中，不能当作静止。任一端缺答时不计算该格配对平均降幅。完整时 mae_reduction_m 为前减后，正数表示改善。interaction_m 为四格位置 MAE 的 PL−EL−PS+ES。
- 步幅从本次实际输入特征的同一读出起算。PL/PS 从自由预测点起算，EL/ES/Reset 从真实帧读出点起算。任一端缺答就不报整格平均步幅。不同干预之间不可跨步相减。换真实输入同时纠正了起点，落点改善可能只反映起点修正，需核对步幅向量误差和沿向分量。
- inputs 给出自由与等长真实记忆的 RMS 差、真实记忆 RMS，以及输入像素和学习通道各自的 RMS 差。features 给出输出学习特征相对误差、余弦、幅值比和原读出拒答计数。仅凭特征距离不能判断模型内部是否保存速度。

## 下一轮怎么选

先逐种子列出 D 慢球 H5 的成对命中净变化和覆盖，再核对连续读出及 H3、H4。若至少 4/5 种子原读出净命中增加且覆盖不降，连续读出也支持同方向，再将对应干预列为优先研究方向。若只换当前特征有效，查输入特征漂移。若只换记忆有效，查状态传递。若二者一起才有效，查耦合。若 ES 仍差而 Reset 改善，查历史长度。若多种干预都有效、种子分歧或读出相互矛盾，保留多种解释。这个规则只用于选择下一项实验。交叉组合可能脱离训练分布，公开样例也有平移重复结构，不能据此认定唯一根因或宣布 V4 通过。
