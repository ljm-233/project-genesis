# 参与 Project Genesis

[English](CONTRIBUTING.en.md) · [行为准则](CODE_OF_CONDUCT.md) · [审查清单](REVIEW.md) · [智能体协作](AGENTS.md) · [许可导读](COPYING.md)

欢迎提交最小失败样例、复现记录、负结果、代码、翻译和教材勘误。只修改文档无需 GPU。即使研究假设未通过，也可以提交可复现的实验。

## AI 工具披露

官方仓库拒绝全部或部分由 Claude 生成的贡献，包括代码、测试、文档和翻译。经人工编辑或其他工具转写后仍适用。请遵守[智能体协作规则](AGENTS.md)和[项目声明](NO-CLAUDE.md)。

每次贡献请在 PR 描述中列出使用的 AI 工具、已知模型及各自用途，包括子代理。直接提交时写入提交说明。未使用时请写明“未使用 AI”。例如：

> AI 工具：Codex（编写测试），人工核对了测试结果。

缺少披露时，请在合并前补齐。披露不豁免上述限制。

## 从正确的版本开始

通用修复从最新 main 开始。在研实验可能依赖尚未合并的父 PR。先核对任务给出的完整 SHA，再从该提交新建工作树。以下示例用于通用文档，分支名和目录请按任务调整。

```sh
git fetch origin main
git worktree add -b docs/example ../genesis-example origin/main
cd ../genesis-example
git rev-parse HEAD
git status --short --branch
```

## 验证改动

在仓库根目录运行。文档修改运行第一项和最后一项。代码修改增加相关专项和适用的完整测试。CPU 依赖参见 [CI 配置](.github/workflows/ci.yml) 和 [依赖清单](lesson-requirements.txt)。视觉测试所需的 PyTorch 环境见[视觉工作流](.github/workflows/torch-visual-cpu.yml)。

```sh
python -B -m unittest discover -s tests -p 'test_languages.py' -v
python -B -m unittest discover -s tests -v
git diff --check HEAD
```

公开测试可能使用临时目录进行小规模训练。检查跳过项，注明缺少的依赖。正式实验另按版本手册授权执行。结果目录放在工作树之外。

## 让研究可以复核

- 先写明研究问题、模型可见信息、单位、时间起点、对照、数据隔离、种子、资源预算和通过条件。把探索指标与正式判定分开。详见[实验协议](docs/experiments.md)。
- 新行为增加最小回归样例。报告逐种子结果、有效数和总数。不能比较的配对单列。改动已锁定协议时另开版本，保留旧结论及其边界。
- 开 PR 前检查 `git diff --cached` 和 `git status --short`。仅提交可公开内容。清理报告中的机器路径、凭据、私人数据及逐题材料。标明第三方来源、修改和许可。
- 一个 PR 说明一个主要目的。写明父分支、基线 SHA、复现命令、实际结果和未验证项。检查双语导航。实现提交、审核通过、实机验收、研究门槛和合并状态分别报告。

## 视觉 CI

所有目标分支的 PR 都运行 PyTorch CPU 检查，包括实验分支之间的 PR。使用工作流指定的 CPU 版 PyTorch，在根目录运行 `OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 python -B -m scripts.visual_ci`。共享视觉、训练命令行和课程测试分别至少执行 10、4、17 项。任一组数量不足、跳过或失败都会让检查失败。Actions 摘要按组列出计数和耗时，具体用例见日志。普通 CPU 工作流允许缺少 PyTorch 的测试跳过，不能单独证明视觉测试通过。
