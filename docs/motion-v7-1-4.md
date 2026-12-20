# Genesis V7.1.4 噪声传播与记忆稳定性诊断

[研究路线](genesis-memory-roadmap.md) · [V7.1.3 协议](motion-v7-1-3.md) · [V7.1.3 发现](motion-v7-1-3-findings.md) · [V7.1.4 发现](motion-v7-1-4-findings.md) · [V7.1.5 协议](motion-v7-1-5.md)

**状态：正式诊断协议。** 基线为提交 `47fe5cdd95e3abcf27839f5bc7f7b38a291ebc8b`，建立独立分支 `experiment/motion-v7-1-4`。复用冻结 V7 Clear 五种子、原读出器及 V7.1.3 公开夹具；CPU 单线程确定性 FP32、零优化更新；不读取私有存档、不训练、不设新的模型胜负门槛、不合并 PR。

## 夹具与统一推演

- 公开夹具沿用 V7.1.3 的 300 对 / 600 条轨迹，六个连续可见早期帧在 `t=-5..0`，最后可见帧为 `t=0`。历史画面只来自公开夹具，不包含缺失灰帧或未来画面。
- 从 `t=0` 起统一自主推演 8 步，逐步评估 `t=1..8`。目标坐标为模拟器路径上的对应位置；真实未来画面只用于计算冻结模型的学习通道特征偏离，不进入自回归输入。
- 原噪声条件复现：与 V7.1.3 相同的 `torch.rand` 正噪声生成方式和 `old.camera` 量化，噪声施加在最后可见帧；清晰条件不施加噪声。
- 固定噪声样本：主诊断统一使用同一对共享噪声图（种子 715，同对两题共享），随后按条件缩放或平移；六帧历史、当前输入和推演步使用同一历史和同一噪声实现，避免把不同噪声样本误认为时间累积效应。V7.1.3 原噪声条件按 K=2、4、6 分别复现其原噪声样本，作为前置核验。

## 实验一：扰动时间位置

六帧历史第 1、3、5、6 帧以及全部六帧分别施加噪声（幅度 0.06），同一噪声样本在同一例的所有扰动条件间共享：

| 条件 | 施加位置（1-based） |
|---|---|
| clean | 无 |
| frame1 | 1 |
| frame3 | 3 |
| frame5 | 5 |
| frame6 | 6 |
| all6 | 1,2,3,4,5,6 |

同对两题共享同一噪声图；比较逐帧、逐步的预测偏离与命中变化。`frame6` 同时对应原噪声条件。

## 实验二：噪声强度与零均值对照

最后一帧（第 6 帧）的噪声强度设为 `0、0.01、0.03、0.06、0.12`：

- `positive`：沿用原生成方式 `u * sigma`，`u` 为 `[0,1)` 均匀噪声；
- `zero_mean`：使用同一 `u` 构造 `(u - 0.5) * sigma`，保持随机扰动方差量级、去掉整体正向亮度偏移；
- `sigma=0` 两组都等价于 clean；`positive_0.06` 复现原噪声条件。两层噪声均经 `old.camera` 裁剪并量化。
- 每个噪声条件在 `summary.json` 的 `noise_stats` 中记录**截断、量化后**的实际像素扰动（相对清晰帧的差值）`mean`、`rms` 和像素数 `pixels`；不改变原噪声生成规则，只统计实际落入画面的扰动。

## 实验三：潜变量／隐藏状态交叉干预

在最后一次观测更新后，分别用清晰和原噪声（0.06）六帧历史得到：

- 视觉潜变量 `z_clear`、`z_noisy`；
- 最后观测更新后的隐藏状态 `h_clear`、`h_noisy`（前五帧相同，第六帧分别用清晰和噪声帧更新）。

交叉组成四组冻结干预，再从该状态自主推演 8 步：

| 组 | 视觉潜变量 | 隐藏状态 |
|---|---|---|
| `z_clear_h_clear` | 清晰 | 清晰 |
| `z_clear_h_noisy` | 清晰 | 噪声 |
| `z_noisy_h_clear` | 噪声 | 清晰 |
| `z_noisy_h_noisy` | 噪声 | 噪声 |

`z_clear_h_clear` 必须与实验一 clean 逐值一致，`z_noisy_h_noisy` 必须与实验一 frame6 逐值一致；该工程校验不通过即停止。比较恢复视觉潜变量或恢复隐藏状态对预测的挽救程度。

## 逐步报告指标

每个实验、赛道、种子、步数 `1..8` 报告：

- **学习通道特征偏离** `feature_rmse`：预测潜变量第 4 通道以后的学习特征图，与真实未来帧编码同通道的逐元素 RMS；
- **隐藏状态偏离** `state_deviation`：当前推演隐藏状态与同种子、同一步清晰基线隐藏状态的 RMS；
- **坐标误差** `mae_m` 与 `p95_m`：预测球心到真实目标中心的平均欧氏误差与 95 分位；**覆盖不足（该分组并非全部有效）时正式字段返回 `null`**，有效子集统计另存为 `valid_only_mae_m` 与 `valid_only_p95_m`；
- **有效相邻端点** `valid_adjacent_endpoints`：当前步与上一步（首步为最后可见中心）均有效的端点对数量；
- **方向** `direction`：单步预测位移在真实方向投影大于垂直分量绝对值的比例，分母为 `valid_adjacent_endpoints`（同时写入 `direction_denominator`）；
- **归一化步幅** `stride`：单步预测位移在真实方向上的投影除以真实单步位移长度，分母同样为有效相邻端点（同时写入 `stride_denominator`）；
- **命中率** `hit_rate`：命中半径 0.25 m 的单题比例；
- **双对率** `double_rate`：同对两题均命中的比例（仅总体；本夹具每对含一快一慢，快慢分组报告单题指标）；
- **覆盖率** `coverage`：有效坐标比例。

按种子汇总，并分慢球（0.5 m/s）与快球（1 m/s）单题统计；双对率按同对分母报告。K=2、4、6 对应的 V7.1.3 目标步数（3/4、5/6、7/8）必须与前置复现一致。

## 前置复现

`check_reproduction` 在每次模型加载后比较本实现的 8 步 rollout 与 V7.1.3 的 `motion_v713.rollout_sequence`：

- 清晰条件 K=2、4、6 的对应 H1/H2 预测；
- 原噪声条件 K=2、4、6 的对应 H1/H2 预测（各自使用 V7.1.3 原噪声样本）。

全部复现标志必须为真；实验一/三的 clean 与 frame6 工程校验也必须为真，否则停止。

## Dot 一次性执行手册

```fish
set py /home/link/trainvenv/bin/python
set root /home/link/genesis-motion-v7-private
set pins /home/link/genesis-motion-v7-pins
set work (mktemp -d ~/genesis-v714.XXXXXXXX)
and test -n "$pins"
and git diff --quiet HEAD --
and $py -B -m unittest discover -s tests -p 'test_shared_visual_v71*.py' -v
and $py -B -m experiments.motion_v714_run self-test
and $py -B -m experiments.motion_v714_run run --root "$root" --pins "$pins" --out "$work/report" --execute-diagnostic
and sha256sum "$work/report/protocol.json" "$work/report/summary.json"
and cat "$work/report/protocol.sha256" "$work/report/summary.sha256"
```

确认专项无跳过、自检 `reproduction` 全部标志（clean/noise × K=2/4/6）为 true、`intervention_match=true`、`archive_reads=0`、`optimizer_updates=0`；复核协议与摘要哈希、五种子、零更新及逐种子逐步指标。只回传提交、环境、退出码、核验、聚合指标和摘要；不读取或上传封存卷、逐题预测、权重，不训练、不调阈值、不覆盖、不重复评分、不合并 PR。
