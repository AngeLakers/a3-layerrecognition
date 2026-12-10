# A3 Layer Recognition

A3 从单条超声 RF 波形及已知的界面位置推断各界面状态。当前工程版本为 **v1.9.4**，默认分支为 `main`。学习路使用单一 InceptionTime 和结构化 Query，测量路读取物理声时窗的目标观测、上游传播条件及局部时相。两路使用静态 F-B 合分，测量分不可用时回退到学习路。

- 查看模型、工程读回、验证命令与正式训练前待落实的参数。[v1.9.4 实现说明](docs/V194_IMPLEMENTATION.md)
- 按版本查看当时的设计动机、实现变化和原始记录。[版本历史](HISTORY.md)

## 历史 PRAFE 对照

[训练与验收计划](docs/PRAFE_V19_TRAINING_PLAN.md) · [T-Energy 20 轮开发配置](configs/experiment/prafe_v19_energy20.json) · [历史 15 轮配置](configs/experiment/prafe_v19_dev16.json)

## 本地验证

在仓库根目录使用 Python 3.11 或更高版本及项目依赖。以下命令运行 v1.9.4 针对性测试和既有 PRAFE 回归。[依赖清单](pyproject.toml)

```powershell
python -m pip install -e .
python -m pytest -q tests/test_prafe_v194.py tests/test_prafe.py tests/test_prafe_front_alignment.py tests/test_losses.py
```

当前发布覆盖工程构建和开发输入读回，正式训练、校准与分类收益待验证。真实实验的 RF、试件划分、运行配置、权重及研究报告由独立的 A3 研究资料库维护。
