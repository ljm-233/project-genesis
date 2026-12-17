# 单帧 + 题设条件 → 结构化结果

`experiments.image_conditions` 是无训练的规则入口，不是 JEPA，也不替换现有权重。它只处理已校准、固定墙、只含一个球的灰度图。输入是一个 4096 字节的 64×64 raw gray8 文件（亮球、黑背景，像素中心 x=列+0.5、y=63.5−行，单位米），和下面这样的公开条件 JSON：

```json
{"horizon_s":1,"initial_velocity_m_s":null,"gravity_m_s2":[0,0],"applied_force_n":[0,0],"friction_enabled":false}
```

只填写题面已给的条件；速度 `null` 表示未提供，`[0,0]` 表示题面明确静止。必须显式指定不大于 1 秒的正预测时距、零重力、零施力、无摩擦；它拒绝非零初速度和不在白名单中的键，包括模拟器真值和未来坐标。不是通用图像检测器，不支持 PNG/RGB 转换或真实场景。

```sh
python -B -m experiments.image_conditions --image frame.raw --conditions public.json
```

A、B 共用同一张图。A 的初速度未提供，未来位置留空；B 明确静止，未来位置是当前球心的像素估计，标为「依据条件推导」，不是模型猜出来的。输出只到标准输出；错误时无部分结果。不读历史、权重、训练文件或评分真值。
