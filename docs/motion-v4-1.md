# V4.1 · 预测特征还保留了多少位置和运动信息？

基于 [V4](motion-v4.md) 的 `d18dc2b64a41b90a40dc74ea49b23c7a0d9b1a22`。这次是事后诊断。只在公开合成轨迹上执行新推理，不重开 V4 考试，不改变 V4 成绩、权重、读出器或训练代码。没有正式训练入口。

**English summary.** Compare four readouts of each frozen five-step prediction on 200 public clips. A separate bank of real features supports continuous localization. Rounding that same estimate isolates grid effects within this alternative. Doubling the original feature residual tests gain sensitivity. All results are exploratory. Only share the aggregate JSON.

## Dot 执行顺序

在独立干净工作树里核对诊断 PR 的精确提交，用原 V4 Python 环境。CPU 单线程，确定性开启。以下为 fish 命令。首先只做自检。

```fish
set py /home/link/trainvenv/bin/python
git rev-parse HEAD
git status --short
$py -B -m experiments.motion_v41 self-test
```

要求退出码 0，公开域 200 窗，自检 16 窗，校准 64 张，另有 64 张网格间对照，最大误差 ≤0.125 m，优化器更新与存档读取均为 0。无参数与 self-test 等价。自检通过后，在同一工作树执行以下独立命令。用 V4 当时单独保存的原始 SHA-256，不要从现有存档重算后替代。若路径不同，改为本机实际 V4 根目录。

```fish
set root /home/link/genesis-motion-v4-private
read -P 'V4 original plan SHA-256 > ' pin
read -P 'V4 original frozen SHA-256 > ' frozen
set work (mktemp -d ~/genesis-v41.XXXXXXXX)
$py -B -m experiments.motion_v41 diagnose --root "$root" --plan-pin "$pin" --frozen-pin "$frozen" --out "$work/summary.json" --execute-diagnostic
and echo "$work/summary.json"
```

只允许在受信任的本机存档上运行。预先核对基线协议和代码摘要、frozen.json 原始哈希及其中的 plan_pin、15 次运行的配对与中点记录、15 份权重及 15 份原读出器哈希。对验过的内容直接从内存反序列化。不会读取 plan.json、score 目录、考试分区或任何旧逐题结果。校验的是冻结清单与原计划摘要的绑定，未验证磁盘上的计划文件本身。程序不写 V4 根目录。输出须是项目与 V4 存档之外的新文件。

任一异常停止并回报，不改读出阈值，不补跑正式考试。只回传退出码、诊断提交和新 summary.json 聚合，可附首次输出的新摘要。无须传旧哈希、文件路径、原始图片、坐标序列、潜变量、探针或模型。

## 一次推演，四种测量

所有 A/C/D × 种子 1–5 都跑同一套样例。使用 V4 明确排除的预检家族 (36,28) 米，25 个末帧位置 × 4 个方向 × 2 档速度，共 200 窗，速度组各 100。覆盖 t=−1 到 5 秒。只用几何范围验证与正式候选区分离。它有意保留原实验的平移结构，可能与更早实验出现相似画面，不能当成新的独立考试。

模型只看前两帧。每窗只计算一次五步自由推演，预测结束后才生成对应的未来真实帧作参照。所有读出只用后 12 个学习通道，不看原始像素通道、历史速度、时间或真值。任何读出都不反馈给模型。

| 字段 | 计算方法 | 诊断作用 |
|---|---|---|
| original | 原冻结 V4 模板和拒答规则 | 与历史算法一致的基准 |
| continuous | 独立校准、余弦匹配、局部二次插值 | 检查能否从同一份特征读出更细位置 |
| rounded | 仅将 continuous 的结果取到最近半米，平局取偶数格 | 在相同读出算法内隔离取整影响 |
| doubled | 保持 V4 原模板，只把背景以上的有符号特征残差乘 2 | 检查拒答对整体幅值的敏感性 |
| real_continuous | 连续读出真实未来帧的编码 | 测量读出本身的误差底线 |

每个模型独立使用 (10,48) 附近 64 张公开真实渲染帧，在一个 2 m 特征格中每隔 0.25 m 建立 8×8 个背景扣除、单位范数的局部模板。对预测特征图全局搜索余弦峰，再分别用两轴相邻分数拟合抛物线，最多偏移半个细格。非有限值、零范数、非正峰、并列峰和越界不报坐标。没有时间平滑、试卷拟合、梯度优化或针对个别种子选择参数。

另取 (10,18) 附近 64 张真实渲染帧，两轴错开 0.125 m，控制位置和采样相位均与校准不同。控制图与运动真帧的连续读出最大欧氏误差须 ≤0.125 m。原读出和取整后的连续读出必须精确恢复全部运动真帧。任何一项失败就停止，不将不合格的尺子用于解释模型。

## 如何阅读报告

先看 comparison 的 15 行，重点比较 D 的种子 1 和 3，再复核五个配对种子及 A/C。完整数据在 runs 的 by_speed，分 0.5 和 1.0 两档。每格的 n 是本次公开样例数，不与旧卷分母混用。

- **快球**。看 fast_h3_original_half 和 fast_h3_continuous_on_half。后者仅描述原第三步恰走半米且无侧移的样例。检查实际前向步幅、侧移和相对于正确步幅的向量误差。再看 fast_h2_to_h3 的 mean_change_m，即两次相邻步幅向量之差的平均长度。只有离散读出才计算 0.5↔1 米的换档率。连续读出若步幅平滑但只有 0.75 m，仍然低估速度。
- **慢球**。看 slow_h5_on_original_rejects 和 slow_h5_rejected_features。针对原读出拒答样例，分别报告各替代方法的覆盖和能确认在 0.25 m 内的数量。容差仅用于描述。幅值加倍若减少拒答但坐标仍错，不能称为恢复定位。拒答组与原本能答的组分开比较。
- **逐步特征**。p 为预测特征减背景，t 为真实图像编码减背景。norm_ratio 为 ‖p‖/‖t‖，relative_l2 为 ‖p−t‖/‖t‖，cosine_to_truth 为夹角余弦，gain_on_truth 为 (p·t)/‖t‖²。另报两种范数、RMSE、原模板最高和次高分及差距、独立模板最高余弦。原始分数随模型尺度变化，优先在同一模型内部跨步比较。余弦低也可能由球心错位导致，不能单独证明表征消失。
- **覆盖**。缺答时保留计数，不删掉失败样例后计算组均值。位置缺失会影响前后两个相邻步幅。five_steps.confirmed 要求每一步与真实位移向量的距离 ≤0.125 m，分母是全部轨迹，同时列出 complete。对半米网格这等价于每步精确正确。各项统计中 null 或省略字段表示无法计算。只对预定义的原拒答、原半米步幅等子组另作描述，不拼接成总成绩。

仅凭 original 与 continuous 的差异不能归因于舍入，二者的模板、归一化和拒答机制也不同。若 continuous 比 rounded 更稳定且更接近真实步幅，优先研究测量精度。若 doubled 对慢球有用，再查特征幅值漂移。若多种读出均偏慢且发生明显特征偏离，下一轮优先检查状态传递。以上均为线索，不能证明模型内部存在显式速度。

开发者可另行运行 CPU 测试。测试只用公开样例和临时模拟存档。

```sh
python -B -m unittest discover -s tests -p 'test_shared_visual_v41.py' -v
```
