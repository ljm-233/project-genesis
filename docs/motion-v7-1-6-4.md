# Genesis V7.1.6.4 · 高性能计算改造

[研究路线](genesis-memory-roadmap.md) · [V7.1.6.4 发现](motion-v7-1-6-4-findings.md) · [V7.1.6.3 协议](motion-v7-1-6-3.md) · [V7.1.6.2 发现](motion-v7-1-6-2-findings.md) · [English](motion-v7-1-6-4.en.md)

**状态：实现、公开小样本正确性回归与复审修复完成，等待 Astra 复审。** 基线 `c0faa569cadcc3fe57fb838ce5b8237a20ef5596`，独立分支 `experiment/motion-v7-1-6-4`。本分支只新增高性能执行路径、公开小样本回归与文档；不启动完整性能实验，不修改旧 CPU 单线程参考、旧协议或失败记录，不读取私有或封存材料。

## 旧参考与高性能路径

- **旧参考原样保留**：`motion_v716_score.py`、`motion_v7161_bench.py`、`motion_v7162_numeric.py`、`motion_v7163_bench.py` 与旧协议/失败记录不改动；旧 CPU 单线程参考仍通过 `motion_v2_train.configure("cpu")` 固定 1 线程，原容差、阈值和输出格式不变。
- **新入口**：`experiments/motion_v7164_fast.py` 提供可选的 `FastScorer`、`configure_fast`、`fast_rollout_horizon`、`decode_fast`、`FastDiagAccumulator`、`fast_compare_condition_pair`、`fast_run_diagnostics` 与 `score_fixture_fast` 命令行入口。

## CPU 线程与设备配置

- CPU 高性能路径默认启用 **6 个计算线程**，可通过命令行 `--cpu-threads`（别名 `--threads`）和 `--batch-size` 配置；`configure_fast` 返回并核验实际线程数。
- CUDA 路径初始化前设置 `CUBLAS_WORKSPACE_CONFIG=:4096:8`，启用确定性算法，关闭 TF32（matmul 与 cuDNN）、自动混合精度与 cuDNN benchmark；输入/权重/输出保持 FP32，不改变旧协议或旧数值容差。
- 参考比较路径需要时通过上下文把 CPU 参考计算恢复到单线程，避免新路径的 6 线程默认污染旧参考语义。

## GPU 张量计算与批处理驻留

- 模型、读出器 probe、模板能量、基底输入、未来帧、编码器/隐藏状态、推演结果、解码、第二峰值/决策间距、命中判定、误差、逐层指标、传播统计和数值诊断均在设备上计算。
- `FastScorer` 每个模型的 probe/template energy、基底张量、未来帧编码缓存驻留；`_batched_rollout` 和 `_batched_encode` 按 `batch_size` 在设备内分块并只在设备内拼接，避免逐步回传或每步同步；`model._encode` 直接执行已校验张量路径，不触发逐次 `.item()` 同步。
- 解码、模板匹配、命中/半径误差、MAE/P95、方向/步长、拒答计数、基线（含像素边界盒）、传播能量公式与统计全部由 GPU 张量运算完成；仅在条件/汇总结束时批量打包标量回 CPU。
- 数值诊断 `FastDiagAccumulator` 在设备上累积差值、最大绝对/相对误差、RMS、非有限值与零有效计数、跨零和最小值，并保持 NaN/Inf/零有效元素/缺失键的 fail-closed 语义。

## 运行入口与小样本回归

```fish
set py /home/link/trainvenv/bin/python
cd /home/link/project-genesis
# 查看/核验线程与精度配置（默认 6 线程）
$py -B -m experiments.motion_v7164_fast info --device cpu
$py -B -m experiments.motion_v7164_fast info --device cpu --cpu-threads 4
# 小样本公开夹具快速评分（仅公开测试夹具）
$py -B -m experiments.motion_v7164_fast score-fixture \
  --fixture "$tiny_fixture" --pin "$fpin" --profile test \
  --expected-commit "$commit" --allow-reduced --device cpu \
  --cpu-threads 6 --batch-size 64 --out "$new_dir"
# 公开小样本正确性回归
$py -B -m unittest tests.test_shared_visual_v7164 -v
```

测试只使用公开合成小样本/夹具，覆盖 CPU 默认线程与 CLI 覆盖、旧参考文件摘要不变、快速 CPU/CUDA 与旧 CPU 单线程参考的离散行为/原容差一致、CUDA 重复运行确定性、设备驻留与传输计数、批次大小等价性、快速数值诊断及 fail-closed 累积器。禁止启动完整性能实验或读取正式封存、私有归档、旧权重或逐题预测。
