# Genesis V7.2.2 · 预测中的负值排列、一次/连续删除与亮度可见性

[研究路线](genesis-memory-roadmap.md) · [V7.2.1 协议](motion-v7-2-1.md) · [V7.2.1 发现](motion-v7-2-1-findings.md) · [V7.2.0 发现](motion-v7-2-findings.md) · [English](motion-v7-2-2.en.md)

**状态：实现与公开回归完成，等待 Astra 复审；尚未启动正式诊断、训练或合并。** 主问题只有一个：在同一份 H3 预测上，改变负值的空间排列，是否比等幅改变负值强度更容易破坏 H6 定位？

## 1　依据、基线与边界

- 设计基线为 PR #52 冻结诊断提交 `62d847e5e9bc310fdef8f7617f21c755535686f0`。父分支随后只追加了 V7.2.1 研究发现与路线图四个文档文件；`git diff --name-only 62d847e..ae904cb` 仅含 `docs/genesis-memory-roadmap.md`、`docs/genesis-memory-roadmap.en.md`、`docs/motion-v7-2-1-findings.md`、`docs/motion-v7-2-1-findings.en.md`。本实现工作树基于文档提交 `ae904cb2843659aad9e53ba0aa649a0557ca4ecc`，分支 `experiment/motion-v7-2-2`，PR 指向 `experiment/motion-v7-2-1`；两份 SHA 均在协议与摘要中记录。
- V7.2.1 聚合结果保留在 [V7.2.1 发现](motion-v7-2-1-findings.md)：其聚合 SHA-256 为 `9a4c8fcdf6a802ea42f19d0bb43cbe0b84997557195f5516a155a5e7d2e3cc40`。V7.2.1 冻结诊断提交 `62d847e5e9bc310fdef8f7617f21c755535686f0`、协议 SHA-256 `9b6f865e03cccbd4a23c765175c69718db28e0f9534760a4a108ebfc5d41a601`；这些旧协议、旧结果、共享模型和读出器均不修改。
- 沿用 V7.1.4 公开夹具与 V7.2.1 的输入、顺序及噪声核查，V7.0 Clear 五个冻结种子及原探针，原四把锁。600 窗、300 对；每对末帧相同，快慢球各一、方向相反。六张真实历史帧，间隔 1 秒，从最后可见时刻起自主预测 H1–H8，不延至 H9。本轮重复使用已看过的公开样例，H3 与 H6 依据历史结果选定，只用于后续研究方向。
- 固定批量 24、CPU 6 线程、CUDA 确定性 FP32、关闭 TF32/AMP、无静默设备回退。冻结诊断零更新、零再校准；不取新卷、不读封存题或旧逐题预测。策略类干预只接触当时可见像素、自身预测与预制随机键；身份、标签、坐标、速度、未来画面与读出结果不参与干预。全组共用同一套权重和探针。

## 2　主实验 · 同一个 H3，等幅改变不同属性

沿用 `motion_v721.rollout`，每个种子的每只球只算一次清晰 A。预测记为 `z=(R,L)`：前四通道 `R` 是原始像素通道的预测（可取负值），后十二通道 `L` 是学习通道，`h` 是产生该步预测的隐藏状态；读出只用 `L`。全部干预均为非原地操作。

所有单次分叉复用 A 的 `z3`、`h3` 与 H1–H3 成绩；仅在 H3→H4 同时替换两条路径上的 `R`，保持 `L3`、`h3` 不动，H4 后恢复原生自主推演：

```python
z_star = torch.cat((R_star, z3[:, 4:]), dim=1)
h4 = model._update(z_star, h3, None)
z4 = z_star + model.predict_delta(h4)
```

### 2.1　四个分叉

每个样本、每个原始通道独立展平成 1,024 格。取 `M=max(-R,0)`；仅在 `M>0` 的格子内部打乱数值得到 `Mπ`，所有非负格逐值不变，四个像素相位之间不互换。范数在单样本单通道上计算：`d=0.5×‖M−Mπ‖₂`，`α=d/‖M‖₂`（分母为零时 `α=0`）。

| 分支 | R* | 测试内容 |
|---|---|---|
| S | `R + (M − Mπ)/2` | 负值与乱序副本各混一半，保持负值总量，改变局部排列并压低部分反差 |
| W | `R + αM` | 减弱负值，保持相对比例 |
| T | `R − αM` | 增强负值，保持相对比例 |
| X | 负值格取 `−Mπ`，非负格保持 `R` | 完全重排负值，保持原直方图和能量，作为空间解释的必要核查 |

`M`、`Mπ` 非负且等范数，故 `α≤1/√2`。S、W、T 的扰动范数为 `d`，负值位置集合不变；X 用 `where` 避免抵消误差，扰动范数为 `2d`，不参加等幅排名，但作为主判定的必要核查之一。S 单独掉分也可能来自局部平滑，需结合 X 判断。构造与范数核算使用 FP64，写回模型前转 FP32；逐样本逐通道核对实际改变量与目标范数，`atol=1e-6`、`rtol=1e-5`。记录各分支最大绝对/相对误差、零剂量数、`α` 分布（全部单位与负值单位各一份）和实际移动格占比。

`M=0`、只有一个负值、值全部相等或恰好未移动时原样保留，记零剂量并计入分母；不换随机键。验证 S 保持负值总量、X 排序后逐值一致、W/T 保持负值比例、非负格与 L 不变、原张量未被修改。`fork_star` 只使用 `r_star` 与 A 的 `z3`、`h3`，不重算编码或观测。

### 2.2　随机顺序固定，禁止借用另一条轨迹

预定排列种子 `72201`、`72202`、`72203`，各用独立 CPU `torch.Generator`，按全局对号 `0…299`、通道 `0…3` 顺序分别生成 `randperm(1024)` 作为位置键。同对两行使用相同键，按各自负值掩码筛选；五个模型重用键。保存三份键摘要（`protocol.json`、`summary.json` 及各 `runs`）。

位置置换使用目标顺序 `argsort(index + 1024×非负掩码)`、来源顺序 `argsort(key + 1024×非负掩码)`，再用目标顺序的逆置换与 `gather` 映射回原位；整数键无并列。测试含逐行朴素参考逐值相等、乱序批次还原与同对/跨对隔离。禁止按批重置、按结果换排列、混合两行值。三个排列只衡量同一模型对取样排列的敏感性，不扩成十五票。

### 2.3　唯一主判定

令 `a,s,w,t,x` 分别为同一模型、同一排列下清晰 H6 的双对数（分母固定 300）。每个比较另存同题新增、丢失、有效转拒答、拒答转有效；方向固定为 `first_to_second`：比较 `first−second` 时，`gained` 为 `first` 未命中且 `second` 命中，`lost` 为 `first` 命中且 `second` 未命中，`valid_to_reject` 为 `first` 有效且 `second` 拒答，`reject_to_valid` 为 `first` 拒答且 `second` 有效。

- 同一排列必须同时满足 `min(a−s, w−s, t−s, a−x) ≥ 15` 才记为原始通过；四个差不得跨排列拼票。
- 覆盖核查：对每个差 `Y−Z`，扣除 `Z` 中至少一题拒答的全部对（即 Z 的两端任一无效即整对扣除），在剩余对上计算保守差值；四项扣后仍均 `≥15` 才计为定位票。原始通过、扣后未过单列为覆盖敏感（`coverage_sensitive`），只作解释，不补填预测。
- 同一模型至少 2/3 个排列取得定位票才给该模型一票；至少 4/5 个模型同意才置 `spatial_follow_up=true`，否则记录未分清。保留各排列原始计数、保守差值、覆盖敏感状态及原始/模型两级通过数；禁止用跨种子均值或其他时间替代。
- 若仅 W 或 T 经常受损，报告单侧强度敏感线索；若 X 稳定而 N 明显受损，优先检查持续改写或负号支持集。主判定未过不能反推强度主导；即使通过，结论也只到冻结模型对这类排列干预敏感，不能称为找到速度编码或提高鲁棒性。

## 3　辅助一 · 一次干预与连续改写

在清晰 A 上补充以下四条；`R⁺=max(R,0)`，L 不变、不设上界。连续分支每次从自身当前预测出发，先评分再干预 H1→H2 至 H7→H8：

| 分支 | 状态更新输入 | 残差起点 | 时机 |
|---|---|---|---|
| N | R⁺ | R⁺ | 连续，复用 V7.2.1 N |
| U− | R⁺ | R | 连续 |
| P− | R | R⁺ | 连续 |
| N3 | R⁺ | R⁺ | 仅 H3→H4，同主实验 |

逐步对 H1–H8 报告 `A−N`、`A−N3`、`(U−)−A`、`(P−)−A` 及 `I=N−(U−)−(P−)+A`，分别覆盖双对、快球命中、慢球命中与有效数。每对在 A/U−/P−/N 下的四个双对标志组成 16 格直方图（位权 A=8、U−=4、P−=2、N=1）；从直方图独立重算 I 并与分数交互核对；单列两条单路径同时损伤（`both_single_damaged`: A=1、U−=0、P−=0，N 任意）与联合恢复（`joint_recovery`: A=1、U−=0、P−=0、N=1）的对数。

对 R、L、h 分别计算逐窗 RMS `(N − (U−) − (P−) + A)`：先保留有符号张量再做差，逐窗、逐速度报告均值与 P95；这只是描述性统计。任务阈值、两球联合计分和轨迹非线性都可能造成非加和；N 与 N3 同时改变介入时间和次数，不能直接解释为纯粹累积效应。

**负值在哪里。** 仅对 A、在自主轨迹计算完毕后，用 `pixel_shuffle(R,2)` 恢复 64×64 灰度排列。按真帧像素 `>0` 的掩码向外扩 2 像素（5×5 最大池化，边界裁切）划定当前球附近；上一时刻用同样扩张并扣除当前区得到上一位置独占区，余下为其他区域。H1 的上一位置用第六张可见帧。逐步、分速度报告 `current`、`previous_exclusive`、`other` 三区的面积、负值格数、负值平方和、占全图负能量比例与按区域总面积折算的负值 RMS；空区域或全图总能量为零时相应比例记 `null`。核对面积、负值格数与能量守恒。真帧只用于事后分区，绝不反传到选格或预测。

## 4　辅助二 · 亮度变化作用在哪些可见像素

沿用原生 A，保持前五帧不变。令 `x` 为最后清晰观测，`y=old.camera(x, .03)`（相机先裁剪再 8 位量化）。用观测 `x==0` 与 `x>0` 分区，不用球心真值；清晰 A 共享，另跑四个输入：

| 输入 | 最后一帧 |
|---|---|
| Full | `y` |
| BG | 仅 `x==0` 处替换为 `y` |
| FG | 仅 `x>0` 处替换为 `y` |
| Rand | V7.2.1 的 715 配对正噪声 `noisy_last` 直接复用 |

逐像素核对 BG、FG 拼回 Full，记录改动面积、掩码像素数、全图/掩码/实际改动像素的均值差与 RMS、改动平方和以及量化后的实际灰度增量（按整数灰度级差分统计唯一值与计数，并给出归一化增量均值与 RMS）。报告逐种子、逐步、逐速度的 `Full−BG−FG+A` 交互，以及各组相对 A 的总体/慢/快命中净变化、双对与有效数变化。BG 与 FG 的改动面积和总能量不同，此对照只定位该固定亮度操作的影响来源；Rand 仅作历史参考。

**防止把掉分误称减速。** 对每组 H1–H8，按真实方向投影预测位移：H1 起点为最后真实观测中心，H2 起用上一预测坐标。固定分母分箱（每档 300 题），优先级为缺端点 `MISS`、侧移 `SIDE`、纯正向 0.5 m `F05`、纯正向 1 m `F10`、其他正向 `OTHER`、静止 `STOP`、后退 `BACK`（直接复用 `motion_v4_score.categories` 的判定逻辑；其常量顺序为 `MISS/SIDE/F05/F10/STOP/BACK/OTHER`）。另报端点有效数、两端有效数、前向位移均值、归一化步幅均值、有符号纵向误差（预测减真值，正为超前）与横向绝对误差；缺端点不补零，分慢快球。对 Full、BG、FG、Rand 相对 A 另列共同有效端点上的配对前向位移差及样本数。命中减少也可能来自跑过头、横移或拒答，优先关注 H6、H8，不用缺答后的子集冒充全组。

## 5　核验、预算与交付

### 5.1　评分与历史锚点

原评分保持不动：复用 V7.2.1 的 `summarize`、`_process_prediction`、拒答键和 0.25 m 半径；每种子、条件、组、H1–H8 给 600 题总体与慢/快各 300 题的命中、有效、拒答原因、覆盖率与 300 对双对；仅全覆盖单元报告 MAE/P95，空值保留 `null`。非有限预测/状态/分数立即停止，只有冻结读出合法拒答坐标可为双 NaN。

同一次运行内核验下列历史锚点（逐种子 1–5，双对数）：

| 组 | H6 | H8 |
|---|---|---|
| A | 134 / 196 / 100 / 243 / 143 | 8 / 90 / 17 / 165 / 56 |
| N | 97 / 108 / 51 / 116 / 108 | 0 / 10 / 11 / 0 / 11 |
| Full | 0 / 5 / 6 / 0 / 52 | 0 / 0 / 0 / 0 / 5 |
| Rand | 2 / 12 / 8 / 0 / 63 | 0 / 0 / 0 / 0 / 6 |

清晰 H6 快球命中 A 为 `228/245/245/254/206`，N 为 `149/129/202/131/209`。任一锚点不符、原锁不符、样例或噪声错序、未来泄漏、强度/范数匹配失败、缺种子或分支、覆盖旧档风险均保留现场并停止；科学未过线照常交付。

### 5.2　预算、计算量与文件

- 每种子 1 条 A、4 条连续/单次删除对照（N、U−、P−、N3）、3×4 条等幅及直方图分叉、4 条观测对照（Full、BG、FG、Rand），共 21 条路径；五种子最多 63,000 条八步窗路径。
- 8 条完整路径（A、N、U−、P−、Full、BG、FG、Rand）× 8 步 + 13 条 H3 分叉（N3 与 3×4）× 5 步，每个窗口 129 个未来步；五种子共 387,000 个逐窗未来步（不计编码与公开自检）。实现中的 `compute` 字段逐种子记录 `full_paths=8`、`h3_forks=13`、`paths=21`、`windows=21×n`、`future_steps=129×n`，运行器汇总并检查预算上限。
- 分批聚合及时释放，不同时驻留全部长序列；运行器记录同步阶段墙时、逐种子墙时、GPU 分配/预留峰值、退出码与首次 SHA-256；不做三轮性能测试。协议与摘要写入新目录，stdout 只输出单个合法 JSON，进度写 stderr。
- 新增 `experiments/motion_v722.py`、`experiments/motion_v722_run.py`、`tests/test_shared_visual_v722.py` 与中英文协议页；复用 V7.2.1 输入与顺序检查、原生 A/N、读出、拒答和 V7.0 档案核验，不复制评分器。

### 5.3　公开回归覆盖

公开自检与测试不接触私有档案，覆盖：A/N 与 V7.2.1 同设备逐值一致；四连续组 H1 相同；H2 的 A=P−、U−=N 各自隐藏状态、学习通道与读出相同；全部单次分叉前三步与 A 相同；零扰动与 A 全程逐值一致；全零、单负、常数负、混合符号、超上界；随机键逐行朴素参考、同对共享、跨对隔离、乱序批还原与固定摘要；非原地；等范数及 X 排序直方图；BG/FG 拼回 Full；三空间区面积/格数/能量守恒；拒答分母与步幅/分箱；14/15/16 对、1/3 与 2/3 排列、3/5 与 4/5 模型、四项差不可跨排列拼票；16 格直方图交互；尾批和错序；替换未来真帧及目标只改变事后统计，原始预测（以 A 预测摘要核对）与选择键不变。

### 5.4　实现与交接

- 实现提交记录：设计基线 `62d847e5e9bc310fdef8f7617f21c755535686f0`；文档基线 `ae904cb2843659aad9e53ba0aa649a0557ca4ecc`；V7.2.1 聚合 `9a4c8fcdf6a802ea42f19d0bb43cbe0b84997557195f5516a155a5e7d2e3cc40`。
- Dot 一次性交接手册见独立锁 SHA 文件；在其中设置完整锁定 SHA（命令链中的 `sha`）后，在干净工作树运行唯一入口链。该链先检查锁定提交/工作树/依赖/私有路径，再跑专项测试，然后运行 `motion_v722_run run --device cuda --commit "$sha" --root /home/link/genesis-motion-v7-private --pins /home/link/genesis-motion-v7-pins --out "$work/report" --execute-diagnostic`，最后用 `sha256sum --check protocol.sha256 summary.sha256` 核对首次摘要。任一非零退出立即停止并保留 `$work`；不重跑、不改阈值、不切换设备、不覆盖输出。
- 实现阶段不启动完整 CUDA 诊断、不训练、不合并；Astra 复审放行后 Dot 一次连续完成专项测试、CUDA 自检、资产核验、诊断与归档。允许回传提交 SHA、环境、退出码、聚合协议/摘要及 SHA-256；禁止回传权重、原始附件、逐题预测或旧试卷。

### 5.5　一次性交接命令链

Dot 从独立锁定 SHA 手册取得完整四十位 `sha` 后在新工作树按序执行下列链（下列命令假设 `sha` 已设置）；任一步非零退出立即停止并保留 `$work`，不自动重跑、不切换设备、不覆盖输出：

```fish
set py /home/link/trainvenv/bin/python
set work (mktemp -d ~/genesis-v722.XXXXXXXX)
set log "$work/logs"
mkdir -p "$log"
cd /home/link/project-genesis
and string match -qr '^[0-9a-f]{40}$' -- "$sha"
and git fetch origin experiment/motion-v7-2-2
and git worktree add --detach "$work/wt" "$sha"
and cd "$work/wt"
and test (git rev-parse HEAD) = "$sha"
and test -z (git status --porcelain | string collect)
and git diff --quiet HEAD --
and test -x /home/link/trainvenv/bin/python
and test -d /home/link/genesis-motion-v7-private
and test -d /home/link/genesis-motion-v7-pins
and $py -B -m unittest discover -s tests -p 'test_shared_visual_v722.py' -v > "$log/tests.log" 2>&1
or begin; cat "$log/tests.log"; false; end
and cat "$log/tests.log"
and grep -qx 'OK' "$log/tests.log"
and $py -B -m experiments.motion_v722_run run --device cuda --commit "$sha" --root /home/link/genesis-motion-v7-private --pins /home/link/genesis-motion-v7-pins --out "$work/report" --execute-diagnostic > "$log/run.json" 2> "$log/run.stderr"
or begin; cat "$log/run.stderr"; false; end
and cat "$log/run.json"
and begin
    cd "$work/report"
    and sha256sum --check protocol.sha256 summary.sha256
end
```
