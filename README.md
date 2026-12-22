# A3 Layer Recognition

A3 从单条超声 RF 波形及已知的界面位置推断各界面状态。当前 **v1.9.7 开发版**包含同骨干的显式与单位增益对照、InceptionTime 跨区域辅助和轻微时移。

- [v1.9.7 读出设计、八臂协议与复核入口](docs/V197_DESIGN.md)
- [v1.9.6 R5 紧凑 C-NR 入口与合成验证](docs/V196_R5.md)
- [v1.9.6 R4 训练与对照](docs/V196_R4.md)
- [v1.9.6 条件判读、合成测试与逐板效果表](docs/V196_DEVELOPMENT.md)
- 查看模型、合成 CPU 烟测和开发边界。[v1.9.5 实现说明](docs/V195_IMPLEMENTATION.md)
- 按版本查看当时的设计动机、实现变化和原始记录。[版本历史](HISTORY.md)

## 历史 PRAFE 对照

[训练与验收计划](docs/PRAFE_V19_TRAINING_PLAN.md) · [T-Energy 20 轮开发配置](configs/experiment/prafe_v19_energy20.json) · [历史 15 轮配置](configs/experiment/prafe_v19_dev16.json)

## 本地验证

在仓库根目录使用 Python 3.11 或更高版本及项目依赖。以下命令运行 v1.9.7 合成测试及既有 PRAFE 回归。[依赖清单](pyproject.toml)

```powershell
python -m pip install -e .
python -m a3_ultrasound.prafe_v197_run plan
python -m pytest -q tests/test_prafe_v197_run.py tests/test_prafe_v197_backbones.py tests/test_prafe_v197_aux.py tests/test_prafe_v197_compare.py
python -m pytest -q tests/test_prafe_query_waveform.py tests/test_prafe_v196.py tests/test_prafe_v196_metrics.py tests/test_prafe_v196_data.py tests/test_prafe_v196_run.py
python -m pytest -q tests/test_prafe_v195.py tests/test_prafe_v194.py tests/test_prafe.py tests/test_prafe_front_alignment.py tests/test_losses.py
```

本版发布开发实现、默认关闭执行的配置和复算工具。真实实验的 RF、试件划分、运行配置、权重及研究报告由独立的 A3 研究资料库维护。
