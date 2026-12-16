# v1.9.6 R1 的独立速度对照

`a3_ultrasound.prafe_v196_benchmark` 只创建一次性模型与优化器。入口支持 C 和 C-NR，使用相同的 InceptionTime 主干、逐界面读出、完整监督 BCE、FP32 与 AdamW。训练入口的 `grouped` 和 `masked-r1` 保持原行为。独立测速输出不能作为正式训练的准入回执或恢复点。

|模式|实现|使用范围|
|---|---|---|
|original|原整批掩码、GroupNorm 与逐步检查|参考|
|where|用 torch.where 处理无效位置，合并锚点和监督检查，合并损失与梯度范数回传|CPU 和 CUDA，需按目标环境核对一致性|
|fused|在 where 基础上用 CUDA 合并掩码 GroupNorm 正向和一阶反向|仅 CUDA，浮点累加次序变化，不能假定逐位相同|

不同板保留各自的有效长度。输入按批补零，卷积照常保留时间轴。归一化按每条有效前缀与每组通道统计总体方差，掩码外的输出与输入梯度为零。该实现不改变采样顺序、层数、通道数、参数名、权重形状、局部旁路或分类阈值。

## 合成检查

从仓库根目录使用项目 Python 环境，设置 `PYTHONPATH=src`。下列命令使用同一个小型合成批次，输出 JSON，不读取实验数据，也不写模型。

~~~powershell
$env:PYTHONPATH = 'src'
python -m a3_ultrasound.prafe_v196_benchmark --arm C-NR --mode original --device cuda
python -m a3_ultrasound.prafe_v196_benchmark --arm C-NR --mode where --device cuda
python -m a3_ultrasound.prafe_v196_benchmark --arm C-NR --mode fused --device cuda
python -m pytest -q tests/test_prafe_v196_benchmark.py tests/test_prafe_v196_r1.py
~~~

烟测只用于确认执行路径。比较速度时，使用 `build(arm, device, mode)` 返回的模型、优化器、审计对象和 `step(batch, anchors)`，给各模式提供相同顺序的完整批次和相同初值，每段重新构建、热身并在计时边界同步。要同时保留两臂的对照，并分别核对损失、梯度、参数、审计结果与耗时。

融合路径按需调用 PyTorch 自带的 NVRTC 和私有 CUDA 加载接口，在 PyTorch 2.12.1 + CUDA 12.6 上进行验证。需要支持这些接口的 NVIDIA 环境。首次编译开销应单独记录。未安装 CUDA 时可对 original 和 where 使用 `--device cpu`。融合模式不支持二阶梯度、混合精度、跨版本数值一致性保证或正式训练中途切换。
