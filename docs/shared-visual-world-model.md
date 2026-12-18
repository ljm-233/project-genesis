# Genesis 可复用视觉预测器 · 实验候选

这一版不是题卡分类器。输入是一段按时间顺序等间隔采样的过去画面；
可选每个预测步之前的公开动作计划。预测器用同一组参数反复运行，
输出每个未来步的二维潜在特征图，而不是题号、固定选项或直接的物理参数。

- 观测：float32、归一化到 [0,1] 的灰度张量 `[B,T,1,64,64]`，至少两帧。
- 步长：同一实验约定的等间隔；这个接口中的未来长度是步数，不是秒。
  不混用不同时距或坐标、动作约定。动作分量含义与标准化由独立数据协议明示，
  模型不把它硬编码成力、速度或冲量。
- 动作：如提供，形状 `[B,H,2]`，第 i 项对应第 i 次未来转移。
  不提供和明确给出全零由不同标记表示；不提供不等于无力，
  也不是模型已经能可靠推断未知干预。
- 推理没有未来真值、坐标、样本 ID 或文件名入口。训练目标可以是未来图像
  经独立更新、停止梯度的目标编码器得到的特征；未来图像不得送进预测器。
- 无全局池化；编码在 32×32 网格中保留原图四个子格像素以及学到的通道。
  预测的未来潜在图不是已经验收的未来画面，也不是可信的坐标。
  人可读坐标需要单独冻结训练好的编码器，并在独立校准集拟合读出器。
- 这里只运行随机张量的工程合同测试。没有训练、物理出题、坐标读出、
  预测精度或性能承诺。历史数字不能写成此模型的成绩。

```sh
python -B -m unittest discover -s tests -p 'test_shared_visual*.py' -v
```

基础 Ubuntu/Arch CPU CI 未安装可选 PyTorch，缺失时会显式跳过本模块测试；
不要把跳过计成模型模块通过。上述命令请在已经安装 PyTorch 的环境执行。

## 后续验收（不自动启动）

1. 冻结模拟器与物理条件；未来图片只能作为训练目标，离线真值只进评分。
   整条轨迹及其同源变体一并划分；任何重叠历史、未来窗口都不跨划分。
2. 单次冻结最终预测器和坐标读出器，报告相同题族下逐时距的空间误差与碰撞子集，
   同时对比像素匀速、保持不动、同预算无动作模型；不能用较低训练损失代替通过。
3. 分开报告可能由观测歧义导致的多解；利用同一观测、不同公开动作的对照
   检查动作是否真的有用。用真实未来不断纠正历史只作诊断，不算自由推演。
4. 记录近零方差、常量预测、与保持不动对照的差别；单一方差数不证明模型学到运动。
   因为前端保留像素，亮度差变化本身就可能使方差非零。

## 最小使用示例

```python
import torch
from experiments.shared_visual_world_model import SpatialWorldModel

model = SpatialWorldModel().eval()
past = torch.zeros(1, 2, 1, 64, 64)  # 工程占位，不是物理轨迹
with torch.no_grad():
    predicted_latents = model(past, horizon=5)
print(predicted_latents.shape)  # [1, 5, 16, 32, 32]
```

这段会从随机初始化的权重得到合法形状，不能用来解释实际运动。
训练接口是 `VisualObjective(model)`：其调用分别接收历史和未来目标，
并返回可反传的损失；仅在真实优化器更新之后显式调用 `update_target(model)`。

## Bounded CPU plumbing smoke

`python -m experiments.train_shared_visual` is a no-update preflight.
To exercise the shared predictor, its MSE/EMA objective, and saving
state on a small generated fixture, explicitly request:

```sh
python -m experiments.train_shared_visual --execute-smoke --steps 2 --output runs/shared-plumbing
```

This mode uses an independent, in-memory no-contact integer-center
fixture from the exact zero-gravity solver, with a 1 m radius raster and
declared zero controls. It never opens any held-out data. A checkpoint
and loss only verify the compute path; they do not show generalization,
collision handling, action-sensitive prediction or learned physics.
This is separate from the legacy 8×8 visual CLI; never compare their
loss values or reuse their state dictionaries.
