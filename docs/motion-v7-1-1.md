# Genesis V7.1.1　外部观察记忆与按需检索

[研究路线](genesis-memory-roadmap.md) · [前轮证据](motion-v7-1-findings.md) · [记录库](../experiments/observation_memory.py) · [实验](../experiments/motion_v711.py) · [入口](../experiments/motion_v711_run.py)

**English summary.** On a known dropout during a repeated visit, retrieve one earlier two-frame clip by visual endpoint. Compare phase-aligned replay with fixed lookback, irrelevant recall, empty slots and recurrent history. Report retrieval and frozen prediction separately. Reversal on revisit is an indistinguishable negative control.

## 什么信息值得查回？

同一场景里，摄像机先后记录三个地点各两张图，再次看到其中一个地点时，球在第 0 秒出现在与旧片段末帧相同的位置。第 1 秒相机明确缺帧，仅收到灰图。预测第 2 秒落点。主任务约定重访时重复上次运动，反例中球改为反向。两者截至作答时的证据完全一样，无法同时保证正确。

例如第一次看到 19 m → 20 m，再访看到 20 m → 灰图，主目标是 22 m。配对题第一次看到 21 m → 20 m，其余图完全相同，主目标是 18 m。最近两帧相同，确定性单答案无法双对。每段内部间隔 1 秒。地点之间是镜头切换，场景设定提供重访相位，同一颗球没有瞬间横穿场地。

## 记录与调用边界

借鉴 [dsh-whale-memory](https://github.com/ljm-233/dsh-whale-memory) 的底账、派生信息和隔离原则。只用本进程内存，不接插件、聊天记录或用户库。

- 按实例、分区、场景、轨迹隔离。时间 −6…−1 的三次访问各两张，0、1 为当前输入。相机记录含拍摄时刻、收到时刻、可见性、访问编号与不可变像素。每条轨迹结束清空。预测单独记录生成与目标时间、版本和依据，检索只查相机记录。调用方负责来源和作用域，未实现多用户权限系统。
- 已知缺帧才查。只查截至决策时已收到、早于当前两帧、同次访问且相邻的可见帧对。比较旧末图与当前第 0 秒图的像素平方差，最小者胜，同分取最近。无候选返回缺失。派生距离按需计算。排序不使用坐标、标签、访问顺序答案、未来或预测。
- 每次最多取一个两帧片段。旧末图用作视觉键，旧前图作为一次额外状态更新，接当前第 0 秒图后自主推演两步。原时间戳不变。重放借用旧访问中的相对相位，模型没有学习任意时间间隔。灰图不作为球的图像编码。最近两帧基线因此只有一个可见输入。
- recent 从零开始，state 依次吸收六张旧图且跨切镜保留状态。两者分别增加 empty（有检索调用、无状态写入）、latest（最近旧对）、far（视觉最远旧对）和 content（最近似旧对）。空槽需逐值等价。带前缀 state_ 的策略在已有状态上再重放一次。固定、最远与内容三组写入预算相同，计算成本不同。visible_state 单独提供第 1 秒真图，作为信息更多的可见参考。反向反例只复用缺帧预测，按对内相反目标计分，不供选择。

## 预先固定的探索线

- 公开地点 (37,10)、(10,27)、(27,54) m，各 25 位置 × 四向 × 两速。复用两个 V7.1.0 区域，审计与 V7.0 公开候选干净帧及中心夹具零交集。清晰和轻噪声各 600 窗、300 对。噪声只加在第 0 秒，同对共享 [0,0.06) 正噪声并量化。每对只改变匹配片段的前图，匹配槽位各 100 对。重复样例不作独立统计推断。
- 每个条件先核对召回数，content 600、latest 200、far 和 empty 0。按取回前图和当前图做像素匀速外推须 600/600。此检查使用独立像素基线，模型不拿质心。检索容易，找对地点不保证会用。若核验失败则停查实现。
- 每个种子在清晰、噪声各自须有效 ≥570/600，且 content 对 recent、empty、latest、far **各净增至少 15/300 双对**。五种子至少四个满足才令 follow_up 为真。state_content 与对应四组独立同线比较，单列 recurrent_follow_up。两条判定不互相替代。比较含新增和损失，命中半径 0.25 m，拒答留在分母，缺答组不报 MAE。
- 同报快慢、槽位、反向反例、每条件各模式 600 次查找总秒数、每轨迹原始图像 32 KiB（不含对象和临时张量）、每种子全部策略墙时。检索按条件预计算一次供五种子共用。若只胜短输入而未胜循环状态相关对照，只支持短输入受益。若召回全对但定位不佳，先查重放；反向失败意味着要补新证据。没有自动遮挡识别或通用记忆结论。

## Dot 一次性交接（Arch / fish）

以交接的完整提交建独立干净工作树，沿用 V7.0 的 Python、原始私有目录与原四份只读摘要。依本机路径设置 pins（包含 plan.sha256、frozen.sha256、handoff.sha256、manifest.sha256）。下列步骤一次跑到底。只有影响有效性的异常才暂停并保留现场。

```fish
set py /home/link/trainvenv/bin/python
set root /home/link/genesis-motion-v7-private
set work (mktemp -d ~/genesis-v711.XXXXXXXX)
and test -n "$pins"
and git diff --quiet HEAD --
and $py -B -m unittest discover -s tests -p 'test_shared_visual_v71*.py' -v
and $py -B -m experiments.motion_v711_run run --root "$root" --pins "$pins" --out "$work/report" --execute-diagnostic
and sha256sum "$work/report/protocol.json" "$work/report/summary.json"
and cat "$work/report/protocol.sha256" "$work/report/summary.sha256"
```

确认专项无跳过，run 自动公开自检、核验四锁与五份 Clear 权重和读出器、写协议、CPU 单线程确定性 FP32 冻结诊断、写聚合及只读摘要。复核两个摘要与首次终端输出一致，另存至独立只读目录。检查五种子、两种条件、零更新。只回传提交、环境、退出码、核验、逐种子双对与覆盖、两条探索判定、摘要和 summary.json。门槛未过也正常交付。不读取封存卷或逐题预测，不训练、调阈值、覆盖、重复评分、上传私有文件或合并。
