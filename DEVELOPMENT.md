# Genesis 开发导航

**简体中文** · [English](DEVELOPMENT.en.md)

[当前状态](GENESIS_STATE.md) · [架构](ARCHITECTURE.md) · [实验索引](EXPERIMENT_INDEX.md) · [研究决策](RESEARCH_DECISIONS.md) · [贡献流程](CONTRIBUTING.md)

## 按需读取规则

1. 先读 [GENESIS_STATE.md](GENESIS_STATE.md)，确认任务阶段、当前结论和禁止事项；再核对 `git status --short --branch`、`git rev-parse HEAD`。
2. 只打开任务需要的文档：架构问题读 [ARCHITECTURE.md](ARCHITECTURE.md)，找实验读 [EXPERIMENT_INDEX.md](EXPERIMENT_INDEX.md)，判断约束读 [RESEARCH_DECISIONS.md](RESEARCH_DECISIONS.md)。需要具体方法时再打开对应协议、findings 和直接相关源码。
3. 不默认全仓扫描，不重复加载历史实验，不重复运行无关测试，不同步等待 CI；报告实际运行的命令、结果和未验证项。
4. 当前 Miyu 会话使用已安装的 `nano-coding` 技能：先定影响面、只做请求范围、复用现有代码和标准库、保持精确语义；功能正确优先于压缩。

## 边界与命令

- 不改已冻结的历史实验协议、源码、测试、权重、CI 或摘要锁链；不读取私有归档；没有明确授权不启动训练、正式分卷或评分。遵守 NO CLAUDE，禁止 Claude/Claude Code 及间接调用。
- 仅改文档时运行：
  ```sh
  python -B -m unittest discover -s tests -p 'test_languages.py' -v
  git diff --check
  ```
- 代码任务只跑相关专项回归；只有改动跨模块或验收要求时才扩大测试范围。不要为了“确认”运行全量视觉套件或正式实验。
- 交付时写明分支、完整提交 SHA、改动文件、命令/环境、通过项和未验证项；导航文档以 Qwen Token 实测规模报告，不虚构会话节省比例。
