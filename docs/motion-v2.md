# 两帧运动 V2 · Paired rollout experiment

基于 [V1](two-frame-motion.md) 的 `36de8eb0f424f61471067459242e0b37c2212de5`。只验证一件事：保持原有状态传递，用自由滚动两步的损失训练，能否改善第二步慢速预测，并把收益保持到第五步？本页规定实验，未报告成绩。滑动重建、真实补帧、第三步训练都不进入主模型。

**English summary.** Compare one-step (A) and two-step (B) latent supervision at equal optimizer steps, with paired initialization and data order. Both roll forward from two images without teacher forcing. Use the public preflight first. A paired gain and a stable five-step rollout have separate gates. Keep splits, checkpoints, readouts and individual answers local.

## 现在只做设备验收 / Preflight only

在指定提交的干净工作树中，从项目根目录用 fish 执行。沿用已锁定的 cuBLAS 设置，若原值为 `:16:8` 则保留它。

```fish
set py /home/link/trainvenv/bin/python
git rev-parse HEAD
git status --short
env CUBLAS_WORKSPACE_CONFIG=:4096:8 $py -B -m experiments.motion_v2 preflight --device cuda
```

回传提交、退出码和 JSON。要求 GPU 型号正确、FP32、确定性开启、8 个家族、1,600 个不同有序输入、两项重叠均为 0、`matched_prefix` 和 `gradients_repeat` 均为 true、`optimizer_updates` 为 0。另在内部断言两步损失等权、第二步梯度能回传、目标端无梯度。任一失败就停，保留报错。默认无参数只执行 CPU 预检。预检不抽签、不读存档、不更新。

开发者可单独运行 CPU 回归。其临时合成样例包含每组两次优化更新，使用另外三个锚点，和上述零更新验收分开。

```sh
OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 python -B -m unittest discover -s tests -p 'test_shared_visual*.py' -v
```

## 数据和训练 / Protocol

- `motion_v2_data.py` 将 V1 的 (8,8) 米家族平移至 {16,32,48}² 去掉 (32,32)。每家族 25 个末帧中心，横纵各从锚点 −1 到 +1 米，间隔 0.5 米。每中心四个轴向、速度 0.5 或 1 m/s。按 p(t)=p(0)+tv 生成 t=−1…5 秒的 64×64 灰度帧，精确求解器逐步核对无接触。无动作、外力或坐标输入。
- 整个家族含正反向、快慢和相邻窗口一起分配。先私下抽签 4/1/3 家族，再切出训练 800、读出校准 200、评测 600 窗。评测有同末 300 对、同早 120 对。逐帧检查跨家族及 V1 像素无交集，有序输入不重复。顺序摘要依次汇总每帧的 SHA-256 二进制摘要。留出检验绝对位置迁移，平移等价模式仍可复用，不推断亚像素辨速或任意速度泛化。
- `motion_v2_train.py` 沿用 SpatialWorldModel 和 VisualObjective。两臂都搬运四帧，仅前两帧进入预测器。A 预测一步，B 自由预测两步，直接回送特征和状态，梯度不断开。未来帧只进入无梯度 EMA 目标编码器。A 用 L₁，B 用 (L₁+L₂)/2。每批反向、优化和 EMA 更新各一次。
- 种子 1–5，奇数先 A，偶数先 B，串行。逐对锁定从零初始化的哈希及洗牌序列哈希（1000+种子），优化器和 EMA 各自新建。确定性 FP32，AdamW，学习率 0.001，权衰减 0.01，裁剪 5，EMA 0.99。批量 16，40 轮 × 50 次，每臂每种子 2,000 次更新。只用最终权重。
- 每次运行 32,000 窗。A/B 的预测和目标各 32,000/64,000 帧，含历史的状态更新 64,000/96,000 次。等更新预算，算力不同。首轮 50 步与后续 1,950 步分列墙时、CUDA 事件耗时及吞吐，另记从初始化到存档的墙时、PyTorch 峰值 allocated/reserved 字节、总墙时和 B/A 时间比。事件耗时不能直接换算 FLOPs。
- 全部十次训练完成后，各自用同一独立校准区的 25 张不同真实末帧拟合 V1 读出器，只读 12 个学习通道。锁定十套权重和读出器后，CPU 单线程一次评测第 1–5 步。各步共用同一条自由推演，第二步另列 ES，单独用真实第 0、1 帧重做一步。

## 评分与停线 / Decision rules

`motion_v2_score.py` 按种子和速度报告有效数、覆盖率、平均欧氏距离、P95、半米网格精确命中率及 R（误差除以从第 0 帧起的真实位移，ES 同分母）。单列真实帧读出。逐组缺答时取消该组误差，检查潜变量、模板分数是否有限，以及峰值非正、并列、越界等拒答计数。学习通道 RMSE 和峰值中位数只作诊断。

1. 两臂各步要求完整覆盖，主模型潜变量有限，真实帧读出、像素匀速和解析三项误差为零。两臂每个种子的第一步都须通过 V1。B 的第一步平均误差最多增加 0.01 米，同末与同早双对率各 ≥98%，各最多下降 1 个百分点。前提失败时停止采用 B，后续数据仅供诊断。
2. 至少 4/5 对同时满足第二步 B 慢速 R ≤0.25 且比 A 降 ≥0.10，快速 R ≤0.25 且比 A 最多升 0.03。第五步另需 ≥4/5 对 B 平均欧氏误差更小，五种子均值下降 ≥20%。两道都过才给出 `paired_benefit`。仅第二步过只记录短程改善。
3. 每臂独立判定 `stable`。全部五个种子的每一步都须通过 V1，含上述覆盖和零误差对照、两档 R 各 ≤0.25、两类双对率各 ≥90%、总体 R 比静止、重复末帧、互换早帧各低至少 0.25。列出首次失败步。若 A 已稳定且 B 无实质收益，保留 A。若要另试三步，另备评估，不用本卷选超参数。

## 后续正式阶段 / Only after separate authorization

下列命令供后续分阶段执行。当前设备验收在上方结束。仅在同一干净提交和环境下，使用仓库外全新私有目录。计划和冻结清单的 SHA-256 分别在首次打印时独立保存，输入原值。禁止从变更过的文件重算替代。任意报错先停，不覆盖、不重新抽签。

```fish
set root /home/link/genesis-motion-v2-private
env CUBLAS_WORKSPACE_CONFIG=:4096:8 $py -B -m experiments.motion_v2 prepare --device cuda --root "$root"
```

```fish
read -P 'plan.json SHA-256 > ' pin
env CUBLAS_WORKSPACE_CONFIG=:4096:8 $py -B -m experiments.motion_v2 train --device cuda --root "$root" --pin "$pin" --execute-training
```

```fish
read -P 'frozen.json SHA-256 > ' frozen
$py -B -m experiments.motion_v2 score --root "$root" --pin "$pin" --frozen-pin "$frozen" --execute-scoring
```

`score` 退出码 0 表示评分完成。结论看 `score/report.json` 的 verdict。只回传 `score/handoff.json` 中的逐种子聚合、成本和判定。计划、锁、逐题结果、权重及探针留在本机。摘要可检测意外变化，能读计划的人仍可重建试题。
