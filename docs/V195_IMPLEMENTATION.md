# v1.9.5 目标条件化 RF 读出

单条有符号 RF 进入冻结的 InceptionTime、Query 与 B32。按登记的声时中心读取 161 点目标窗，复用 31 点共享卷积读取合格先行窗，沿固定早中晚三段取得有效最大响应。E4 使用全域 Query 读取结果和合格先行窗，E5 同时读取目标局部波形。两臂的轻量头输出逐界面 logit 残差，真实目标窗无效时 E5 回退到 B32。E0–E3 分别提供 B32、整窗线性、局部卷积与同位置骨干特征对照。

## 坐标和池化约定

- E3 用骨干实际提供的原生特征中心匹配 RF 样点位置。共享或逐条中心表、坐标偏移与缺失中心均使用精确匹配。无匹配和无效位置由掩码排除，保持与已登记逐样点网格一致的结果。
- 三段采用自适应最大池化的 floor/ceil 边界，在 161 点时为 [0,54)、[53,108)、[107,161)。索引 53 与 107 各属于相邻两段。仅完整 31 点有效支撑的中心进入池化。空段令局部读出不可用。

## 合成 CPU 验证

安装仓库依赖后，从仓库根目录运行以下命令。烟测复用 v1.9.4 的工程 B32 配置构造随机底座，并输出一份新的合成核验记录。

~~~powershell
python -m a3_ultrasound.prafe_v195_run --smoke --config configs/experiment/prafe_v194_engineering.json --output v195_smoke_cpu.json
python -m pytest -q tests/test_prafe_v195.py tests/test_prafe_v194.py
~~~

本版提供模型与烟测入口。正式数据清单、逐折 B32 权重、拟合与源侧阈值绑定及留板结果由研究资料库管理。[版本历史](../HISTORY.md)

后续设计见[保留上游参考身份的修改方案](V195_RELATION_REVISION_PLAN.md)。
