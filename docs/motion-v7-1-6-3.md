# Genesis V7.1.6.3 · 基于锁定资产的公开性能基准

[研究路线](genesis-memory-roadmap.md) · [V7.1.6.3 发现](motion-v7-1-6-3-findings.md) · [V7.1.6.2 协议](motion-v7-1-6-2.md) · [V7.1.6.2 发现](motion-v7-1-6-2-findings.md) · [V7.1.6.1 协议](motion-v7-1-6-1.md) · [English](motion-v7-1-6-3.en.md)

**状态：实现与执行协议，等待 Astra 审查。** 基线 `a3eed3862b04c04bf2f583c5e3b63371049b30b8`，独立分支 `experiment/motion-v7-1-6-3`。新入口只复用已验证的公开夹具、锁定数值规则和完整验证结果，不重新校准、不修改容差、不启动完整基准、不合并 PR。

## 新旧入口边界

- **旧入口原样保留**：`experiments/motion_v7161_bench.py`、`experiments/motion_v7162_numeric.py` 与 `docs/motion-v7-1-6-1-findings.md` 不改动；旧协议、旧失败记录和旧数值门槛保持原样。V7.1.6.2 研究发现的工程结论见 [V7.1.6.2 发现](motion-v7-1-6-2-findings.md)。
- **新入口**：`experiments/motion_v7163_bench.py` 增加 `verify-assets` 与 `run`，在运行前核验三个复用资产及其摘要，然后执行旧评分工作量作为性能计时，再在独立阶段执行严格行为检查和锁定数值规则核验。

## 复用资产与来源核验

运行前必须提供并核验：

1. 公开夹具目录及 `fixture_pin`：核验目录清单、`manifest.json` 原始字节 SHA-256、`manifest.sha256`、公开夹具版本、基线提交 `a3eed3862b04c04bf2f583c5e3b63371049b30b8`、协议来源摘要、训练预算、公开评测路径哈希与旧斜向哈希、权重/读出器摘要与初始化摘要。夹具预期为完整公开 2,000 次更新/模型预算（总 20,000 次优化更新，评分优化更新 0，档案读取 0）；缩减夹具不得通过正式入口。
2. 锁定规则及 `rules_pin`：核验 `numeric_rules.json` 原始字节 SHA-256，规则版本 V7.1.6.2、基线 `524e636...`、来源提交 `a3eed...`、来源摘要、协议摘要、夹具 pin 及完整校准检查（200 条路径 / 100 对、32 条校准斜向、全部 11 个条件、五种子 A/B、60 个规则键、跨零键集合与校准行为差异全 0）。禁止重新校准或替换规则。
3. 完整验证结果目录及 `validation_pin`：核验 `summary.json`、`summary.sha256`、`numeric_metrics.json`；要求验证摘要与 `summary.sha256` 一致、`numeric_metrics_pin` 与指标文件一致、版本/基线/夹具 pin/规则 pin/协议摘要一致、完整验证规模 600 条路径/300 对及 32 条验证斜向、五种子 A/B、全部条件、`protocol_checks` 全 true、`eligible_for_performance=true`、行为严格零差异且数值规则对锁定指标通过。

任何一项来源、摘要、规模或协议不符时立即拒绝启动，不修复、不覆盖、不重新生成旧资产。

## 行为等价、数值核验与诊断隔离

- **性能计时窗口**：每个计时子进程只运行 V7.1.6.1 原评分工作量（加载已核验夹具、主条件、全部探索条件、基线、汇总与 19 项逐种子检查）。父进程计时范围为“启动计分子进程前到子进程退出并写出 `result.json`/`raw.pt`”，与旧协议一致。
- **smoke 与正式计时轮均核验**：每个 smoke 轮和每个正式 CPU/CUDA 配对轮在计时子进程退出后，先在父进程用 V7.1.6.2 严格行为比较（含有效坐标、有效标记、拒答原因、命中、配对双对、缺失模式、分母、19 项检查与最终判定）比较该轮 CPU/CUDA 的 `result.json` 与 `raw.pt`；再在独立诊断子进程中对同一 profile 路径和夹具旧斜向条件运行 V7.1.6.2 诊断，要求诊断行为差异全为 0，并用锁定的数值规则核验全部 60 个指标键。smoke 任一失败立即停止，不进入正式计时；正式计时任一轮验证失败则整轮无效、`valid=false`、`eligible=false` 并保留产物。
- **额外诊断开销单独记录**：行为比较墙钟、诊断子进程墙钟、规则核验墙钟和重复轮行为比较墙钟全部写入 `diagnostic_overhead` 及每轮 `verification.overhead`，不加入 `cpu_wall_s`/`gpu_wall_s`/加速比/中位加速；诊断子进程峰值显存也单独记录，不进入性能峰值显存。`plan.json` 与 `summary.json` 都明确写出计时与诊断范围。
- **环境前检**：在启动任何 warmup、smoke 或正式计时子进程前，核验环境快照包含非空的 `platform`、`python`、`machine`、`torch`、`cuda_version` 与 `gpu`；任一项缺失立即明确停止，不写计划、不启动子进程。子进程返回的环境信息缺失或 GPU 名称不符按 `environment_ok=false` 记录并阻止晋级。
- **旧协议不变量**：保留预热、600 题、五种子 A/B、三轮 `cpu->cuda`、`cuda->cpu`、`cpu->cuda` 交替、每轮 CUDA 更快、中位加速至少 1.5 倍、峰值保留显存不超过实机 70% 的门槛；不修改题数、种子、轮次、预热、阈值或容差。

## 入口

```fish
set py /home/link/trainvenv/bin/python
cd /home/link/project-genesis
$py -B -m unittest tests.test_shared_visual_v7163 -v
$py -B -m experiments.motion_v7163_bench verify-assets \
  --fixture "$fixture" --pin "$fpin" \
  --rules "$rules/numeric_rules.json" --rules-pin "$rpin" \
  --validation "$validation" --validation-pin "$vpin"
# 以下 run 仅在 Astra 明确批准后执行；当前阶段不要启动完整基准：
# $py -B -m experiments.motion_v7163_bench run \
#   --fixture "$fixture" --pin "$fpin" \
#   --rules "$rules/numeric_rules.json" --rules-pin "$rpin" \
#   --validation "$validation" --validation-pin "$vpin" \
#   --root "$bench" --profile public --execute-public
```

`verify-assets` 输出资产来源与检查结果；`run` 写出 `plan.json`、`summary.json`、`checklist.json`、`manifest.json` 及对应 `.sha256`，并在 smoke 失败时写出锁定的 `failure.json`/`failure.sha256`。正式计时失败时摘要标记 `status="invalid_formal_round"`、`valid=false` 且禁止晋级，保留全部失败现场。禁止读取旧封存、正式分卷、私有归档、旧权重或逐题预测；禁止重新校准、修改容差或启动完整基准。
