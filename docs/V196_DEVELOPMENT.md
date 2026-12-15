# A3 v1.9.6 界面条件判读开发实现

以单通道有符号 RF 为输入，保留 InceptionTime、全波列结构 Query 与原有界面时间基准。模型和测试可独立运行。开发数据、分板清单、真实标签、运行锁和权重保留在本地。此分支没有实板性能结果。

## 从合成样例开始

使用项目 Python 3.11 环境和仓库依赖，工作目录为仓库根。以下示例为 PowerShell。输出路径必须是新目录。

~~~powershell
$env:PYTHONPATH = "$PWD/src"
python -m a3_ultrasound.prafe_v196_run smoke --output local/v196-smoke
python -m pytest -q tests/test_prafe_query_waveform.py tests/test_prafe_v196.py tests/test_prafe_v196_data.py tests/test_prafe_v196_metrics.py tests/test_prafe_v196_run.py
~~~

`smoke` 只检查九种模型的 CPU 前传、掩码、梯度和初值等价，写出 `SYNTHETIC.json`。单测在临时目录用人工波形、人工时间基准和模拟分配覆盖数据注册、短循环、恢复及汇总。完整回归含 54 个微型单元，CPU 上需要数分钟。分板示例只服务于测试。

## 读头和比较

| 臂 | 用途 |
|---|---|
| L | 完整目标窗上的局部诊断，不接全局分支。缺失位按不可用登记 |
| B32、B1、W-Q | 沿用全局、能量和既有波形读头。B1 的统计量只来自当前拟合侧 |
| Q | 沿用 W-Q 查询打分，159 点原值旁路加三段正负响应汇总 |
| S | 使用自身摘要的等容量对照，与 C 共用参考可用条件 |
| C | 对每个目标只读取更浅完整窗的均值摘要。显式摘要停止梯度，增益初值为 1 |
| C-W、C-B | 分开授权的训练权重对照，原始标签和计分分母保持一致。C-B 缺类时停止该臂 |

旧全局入口要求每个合法中心的两侧各有 80 点支持。连续 A 视图满足此条件时，局部 159 点窗完整。全局越界会报错。只有在全局有效且局部证据独立缺失时，Q、S、C 和两种弱化臂才回退到本臂全局分数。显式参考单向，原全波列编码仍可接收更晚的信息。

## 已登记开发环境

在仓库根执行 `python -m a3_ultrasound.prafe_v196_run --help` 可查看入口。真实输入需要独立核准的私有设计文件 `configs/experiment/prafe_v196.json`、已注册 A 视图指针和匹配的历史索引。缺少私有配置时，实板入口停止。命令行参数用于区分操作范围，不能代替研究者授权。

1. `prepare` 核验固定分组、登记 RF、实际标签和评分来源。对各组生成共享训练索引、验证记录、拟合支持和 B1 参数。封存数据集始终不创建。
2. `profile` 在指定 CUDA 设备上对拟合侧波形配合合成标签测时，临时权重丢弃。每个组和臂单独检查，记录版本和设备身份。
3. `fit` 每次只执行一个获准单元。需同组同臂的 `PROFILE.json` 和带时区的截止时间。每轮保存状态，`--resume` 从同一身份的完整轮末继续。单元只允许一个写入进程，已完成单元不可覆盖。
4. `report` 默认检查整个核心矩阵。可用 `--weak-arms C-W` 或 `--weak-arms C-W C-B` 显式选择附加范围。正常缺格只写 `INCOMPLETE.json`。仅当准备阶段已记录 B1 缺少校准支持时，允许其余核心臂在全部组完成后给出 `PARTIAL_REPORT.json` 和 `PARTIAL_EFFECTS.csv`，整套判定保持空值。

## 怎样读效果

先读 `EFFECTS.csv`。每个比较每块板一行，`delta_fpr90_pp` 为候选减参照的 FPR@R90 百分点差，负值表示误报更少。两侧实际召回、正负支持和权重并列。固定判决采用严格大于零。固定阈值的状态对误报、漏报与正常点误报越低越好，异常点整组正确率越高越好。I2 改对和改错列覆盖该位所有共同可靠点。空白表示不可评。

`REPORT.json` 给出 C 对 Q 的主比较、C 对 S 的等容量检查、分组和删一板结果及各保护项。先按板等权，再按两组等权。训练和回放源码摘要分列。`BOARDS.json` 和各 `*_PAIRED.json` 保留状态混淆、支持、改对改错及固定阈值的判断。

`MATCHED_FPR.json` 单列离线误报预算回放，Q 本身也重新定阈值。模型内关路、分支统计和逐轮梯度仅用于判断模型依赖。分支描述按抽中行等权，增益分位数合并样本和通道。指标增益本身不能证明具体传播机制。

## v1.9.6-r1 · 整批掩码执行

默认使用原有 `grouped`，按每条 RF 的真实长度分组。选择 `--execution masked-r1` 可让当前批次中的不同长度共同通过 InceptionTime。保留原 DataAlign、取窗、训练索引、批次顺序、样本权重、标签、Query 与读头。每批在最长有效位置截断。模型只复用已有参数，历史权重可按原键严格载入。

R1 在卷积前将无效位置置零，最大池化前以负无穷屏蔽无效位置，池化后再清零。GroupNorm 按单条波形和通道组计算有效位置的均值及总体方差，仿射变换与残差相加后屏蔽无效位置。仅支持本版 FP32 的 group8 InceptionTime。没有全局骨干的 L 保持原计算。

~~~powershell
python -m a3_ultrasound.prafe_v196_run smoke --execution masked-r1 --output local/v196-r1-smoke
python -m pytest -q tests/test_prafe_v196_r1.py
~~~

`prepare` 沿用原数据锁。实板测试时，`profile`、`fit` 与 `report` 必须选用同一执行方式，采用独立输出目录。记录缺少 execution 字段的旧结果按 grouped 处理。原始权重可用于推理对照，禁止跨模式从优化器断点续跑。批量卷积和浮点归约顺序可能引入数值差异，固定权重的回放不能保证从头训练的效果一致。
