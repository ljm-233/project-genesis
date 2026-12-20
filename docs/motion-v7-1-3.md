# Genesis V7.1.3 记忆必要性与物体恒存性

[研究路线](genesis-memory-roadmap.md) · [V7.1.2 设计](motion-v7-1-2.md) · [V7.1.1–V7.1.2 发现](motion-v7-1-1-findings.md) · [V7.1.3 发现](motion-v7-1-3-findings.md) · [V7.1.4 协议](motion-v7-1-4.md)

**状态：正式协议。** 基于提交 `569230f5a349644a9e8263996e2f594a13e9add3` 建立独立工作树与分支 `experiment/motion-v7-1-3`。本协议复用冻结 V7 Clear 五种子，零优化更新；不读取私有存档、不执行正式诊断、不合并 PR。Dot 按本页一次性执行手册运行。

## 问题与场景

**记忆是否必要**：同对两题的最近 K 帧逐像素完全相同，早期运动不同，重新出现后的正确答案不同。只看最近画面的确定性预测器必须对两题给出同一输出，双对率上界为 0；能双对才说明模型使用了更早的证据。

时间轴：早期连续可见帧在 `t=-5..0`，最后可见帧为 `t=0`；遮挡长度为 K=2、4、6，缺失帧在 `t=1..K`（记为 `visible=False` 的已知缺帧，绝不编码为灰图输入）；目标为遮挡结束后的 H1 `t=K+1` 与 H2 `t=K+2`。模型从最后可见帧出发自主推演 K+2 步，不补充任何重新出现的真实画面，不把缺失灰帧送入模型。

公共几何沿用 V7.1.1/V7.1.2 的三个公开中心 `(37,10)`、`(10,27)`、`(27,54)`，每个中心 25 个最后可见位置、每个位置四个快慢反向配对，共 300 对、600 条轨迹。同对两题在 `t=0` 的最后一帧相同、早期六帧不同；目标距离在 K=2/4/6 时最小为 4.5、7.5、10.5 米，均不小于 4 米。输入早期帧与 V7.0 干净候选帧零交集；目标帧只用于参考答案，不进入模型输入或观察记录。

轻噪声条件只对最后可见帧 `t=0` 加每对共享的同一噪声图（幅度 0.06），同对最近 K 帧（缺失帧）仍逐像素相同；早期记录按实际观察落入 Ledger。清晰条件无噪声。`O` 始终使用模拟器连续六帧干净参考。

## 检索接口

`Ledger` 新增 `recall_visible_before_gap(scope, now, gap, length, max_age=None)`：

- 要求 `now-gap+1..now` 这 gap 帧都存在、不可见、`received <= now`、同一 `visit`；`now-gap` 为最后可见帧。
- 返回 `now-gap-length+1..now-gap` 的连续可见窗口，要求同 `visit`、全部可见、`received <= now`；不满足、超龄或缺失显式返回 `None`。
- 严格按 `Scope`（实例、分区、场景、轨迹）隔离；不按坐标、标签或真值选择，只按时间和访问范围回查。跨轨迹、未来和过期记录只出现在隔离测试中，实际运行不得越权读取。
- `length` 仅支持 2、4、6；`max_age=50` 用于本轮；观察记录与预测记录继续保持分离。

## 比较组

| 组 | 输入与状态 | 说明 |
|---|---|---|
| R | 无早期可见输入；零 latent/记忆自主推演 | 已知缺帧不编码灰图；同对给同一答案 |
| S | 连续接收六帧早期观察，保留循环状态自主推演 | 流式状态基线 |
| M2/M4/M6 | 清空状态，从 Ledger 回查最后 2/4/6 张可见帧，重建状态后自主推演 | 记忆必要性主条件；M6 为主 |
| O | 模拟器连续六帧干净参考，自主推演 | 同时间跨度连续历史自由推演参考；用于区分读取失败与长时推演失败 |
| E | 空召回，零状态自主推演 | 与 R 一样必须双对为零 |
| W_wrong | 同对伙伴的同场景错误运动早期六帧 | 错误运动对照 |
| W_reverse | 正确早期六帧逆序 | 时间顺序对照 |
| X_static | 最后可见位置 | 坐标捷径参考 |
| X_cv | 最后两帧可见画面的像素定位匀速外推 | 像素捷径参考 |
| X_analytic | 由模拟器初始状态和解析运动方程独立计算的目标位置 | 参考上界，不直接复制 target1/target2，不参与模型评分 |

清晰条件下 M6、S、O 输入逐值相同时，预测和状态更新必须逐值一致（工程验收）；噪声条件下 M6 与 S 同样必须一致，O 为干净参考。三者不能计为三份独立研究证据。

## 预注册探索门槛

- **K=2 为主考**；K=4、6 只报告保持曲线，不参与判定。
- M6 的 H1 双对率 ≥80%，H2 双对率 ≥70%；H1、H2 作答覆盖率均 ≥95%。
- M6 的 H2 双对率相对 R、E、W_wrong 分别至少增加 30 个百分点；W_reverse 保留为诊断指标，不进入 `supports` 判定。
- R、E 的 H1/H2 双对必须均为零；任何越权召回立即停止验收。
- 清晰与噪声条件分别满足，至少 4/5 个种子通过才令 `follow_up` 为真。
- 若 O 在同一时间跨度也失败，报告为长时自主推演失败，不能归因于记忆读取；若 O 通过而 M6 失败，再查召回与状态重建。

## 输出与 Dot 一次性手册

逐种子、K、清晰/噪声报告：各组 H1/H2 命中与双对、双对率、两步覆盖率、累计方向与步幅、召回正确率、召回正确但 H1/H2 未命中数量、检索耗时、原始像素存储字节；单列 O 与 M6 的差异。`m6_vs_reverse` 写入 `diagnostics`，不进入 `supports`。K=4、6 只作曲线报告。

```fish
set py /home/link/trainvenv/bin/python
set root /home/link/genesis-motion-v7-private
set pins /home/link/genesis-motion-v7-pins
set work (mktemp -d ~/genesis-v713.XXXXXXXX)
and test -n "$pins"
and git diff --quiet HEAD --
and $py -B -m unittest discover -s tests -p 'test_shared_visual_v71*.py' -v
and $py -B -m experiments.motion_v713_run self-test
and $py -B -m experiments.motion_v713_run run --root "$root" --pins "$pins" --out "$work/report" --execute-diagnostic
and sha256sum "$work/report/protocol.json" "$work/report/summary.json"
and cat "$work/report/protocol.sha256" "$work/report/summary.sha256"
```

确认专项无跳过、自检 `native_match=true`、`m6_s_o_state_match=true`、`noisy_m6_s_match=true`、`archive_reads=0`、`optimizer_updates=0`；复核协议与摘要哈希、五种子、零更新和 `exploratory_screen`。只回传提交、环境、退出码、核验、逐种子聚合指标和判定；不读取或上传封存卷、逐题预测、权重，不训练、不调阈值、不覆盖、不重复评分、不合并 PR。
