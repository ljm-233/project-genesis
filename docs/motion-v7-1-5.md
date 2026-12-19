# Genesis V7.1.5 潜变量通道传播诊断

[研究路线](genesis-memory-roadmap.md) · [V7.1.4 协议](motion-v7-1-4.md) · [V7.1.4 发现](motion-v7-1-4-findings.md) · [V7.1.5 发现](motion-v7-1-5-findings.md) · [V7.1.6 协议](motion-v7-1-6.md)

**状态：正式诊断协议。** 基线为提交 `761c4d441d9059204259b2945ae14a03299de4f6`，建立独立分支 `experiment/motion-v7-1-5`。复用 V7.1.4 的五个冻结 Clear 模型、原读出器和公开夹具；零训练更新、CPU 单线程确定性 FP32；不读取私有存档、不修改旧存档、不合并 PR。

## 固定条件

- 公开夹具沿用 V7.1.4（V7.1.3 的 300 对 / 600 条轨迹，六帧历史 `t=-5..0`），清晰六帧历史为基线；固定末帧原始正噪声 0.06（与 V7.1.4 相同的噪声样本、配对共享、`old.camera` 裁剪与量化）。
- 视觉潜变量 `z` 共 16 通道：前 4 通道为原始像素通道（`z[:, :4]`），后 12 通道为学习通道（`z[:, 4:]`）；隐藏状态 `h` 为最后一次观测更新后的 16 通道循环状态。
- 所有干预都在最后一次观测更新后开始，**不再重复更新最后一次观察**；从干预状态自由推演 8 步，逐 step 报告 H1–H8。

## 实验一：三因素完整交叉干预

三个二水平因素：原始通道 R、学习通道 L、最后更新后隐藏状态 H，各自取清晰或噪声版本，组成全部 8 种组合：

`r_<R>_l_<L>_h_<H>`，其中每项为 `clear` 或 `noisy`；例如 `r_clear_l_noisy_h_clear` 表示取清晰原始通道、噪声学习通道、清晰隐藏状态。

- 视觉潜变量按 `concat(R_通道, L_通道)` 重组，隐藏状态独立取 H 版本；不再次编码末帧、不重复 `_update`。
- 四个端点必须复现 V7.1.4 原交叉干预结果（预测与状态逐值一致）：
  - `r_clear_l_clear_h_clear` ↔ `z_clear_h_clear`
  - `r_clear_l_clear_h_noisy` ↔ `z_clear_h_noisy`
  - `r_noisy_l_noisy_h_clear` ↔ `z_noisy_h_clear`
  - `r_noisy_l_noisy_h_noisy` ↔ `z_noisy_h_noisy`
- 任一端点复现失败即停止运行。

## 实验二：扰动传播

对实验一的 8 种组合，逐步记录与清晰自主推演、真实未来编码分开的偏离：

- **相对清晰自主推演**：原始通道、学习通道、隐藏状态、预测增量的 RMS 偏离。预测增量取 `model.predict_delta(state)` 在该步的增量。
- **相对真实未来编码**：预测潜变量的原始通道/学习通道与真实未来帧编码对应通道的 RMS 偏离，以及预测增量与真实编码增量（未来步编码减去上一步编码）的 RMS 偏离；隐藏状态没有对应的真实未来编码，记为 `null`。
- **视觉潜变量扰动方向与能量变化**：记录当前视觉潜变量扰动向量 `p = z_noisy - z_clear` 与**下一步预测增量差** `q`（下一步 `predict_delta` 之差）的余弦和内积；若任一侧范数为零则明确缺失（`null`），并记录有效行数与零范数行数。隐藏状态只报告 RMS 偏离，不再计算隐藏状态与视觉预测增量差的余弦/内积。
- **能量变化 ΔE**：对原始 4 通道、学习 12 通道及全部 16 通道分别计算 `ΔE = 2⟨p,q⟩ + ‖q‖²`；同时用下一步实际扰动能量减去当前扰动能量（`‖p_next‖² - ‖p‖²`）校验公式，在合理浮点误差（绝对/相对 `1e-4`）内记录公式匹配标志与最大绝对误差。报告各通道组的平均 ΔE、公式值、放大比例（ΔE>0）、减弱比例（ΔE<0）、不变比例及有效样本数；第 8 步没有下一步，相关字段缺失且有效样本数为 0。
- RMS 统计沿用逐行 RMS 再对行取均值；每个指标同时给出慢球/快球子集。

## 实验三：无噪声自主漂移

仅清晰条件，比较三组，后两组只作诊断参考，禁止计入自主成绩：

1. `autonomous`：从六帧清晰历史出发的自主 8 步推演，与实验一清晰端点一致；
2. `true_visual_features`：每步提供真实未来帧的编码视觉特征作为当前视觉潜变量，仍由模型更新隐藏状态并产生下一步预测（teacher forcing 视觉特征）；
3. `history_reset`：对每个目标步，清空状态，用截至上一步的最近六张真实历史帧重建循环状态，再预测该目标步（滑窗六帧参考）。

## 统一报告与三因素效应

- 所有实验逐种子、快慢球（0.5/1 m/s）、H1–H8 报告：命中率、双对率、覆盖率、坐标误差、方向、归一化步幅；缺答统计沿用 V7.1.4 协议（覆盖不足时正式 `mae_m`/`p95_m` 为 `null`，保留 `valid_only_mae_m`/`valid_only_p95_m`、`valid_adjacent_endpoints` 及方向/步幅分母）。实验三的诊断参考同样按此格式报告，但标记为参考。
- 三因素主效应、两因素交互与三因素交互单列在 `factorial_effects`。采用 ±1 效应编码（noisy=+1，clear=-1），每个效应项为 `(1/4) * Σ sign_product * Y`，分别对 H1–H8 和命中率、双对率、覆盖率、坐标误差、方向、归一化步幅计算；不可计算的指标（如分组不存在的双对率或覆盖不足的正式误差）返回 `null`。
- **解释边界**：交叉或混合通道/隐藏状态可能产生训练分布外的内部状态；三因素效应是描述性诊断，不将某一通道或交互项直接解释为唯一因果机制。

## Dot 一次性执行手册

```fish
set py /home/link/trainvenv/bin/python
set root /home/link/genesis-motion-v7-private
set pins /home/link/genesis-motion-v7-pins
set work (mktemp -d ~/genesis-v715.XXXXXXXX)
and test -n "$pins"
and git diff --quiet HEAD --
and $py -B -m unittest discover -s tests -p 'test_shared_visual_v71*.py' -v
and $py -B -m experiments.motion_v715_run self-test
and $py -B -m experiments.motion_v715_run run --root "$root" --pins "$pins" --out "$work/report" --execute-diagnostic
and sha256sum "$work/report/protocol.json" "$work/report/summary.json"
and cat "$work/report/protocol.sha256" "$work/report/summary.sha256"
```

确认专项无跳过、自检四个端点 `endpoint_reproduction` 全为 true、`intervention_match=true`、`archive_reads=0`、`optimizer_updates=0`；复核协议与摘要哈希、五种子、零更新、8 步指标、传播统计和 `factorial_effects`。只回传提交、环境、退出码、核验、聚合结果和摘要；不读取或上传封存卷、逐题预测、权重，不训练、不调阈值、不覆盖、不重复评分、不合并 PR。
