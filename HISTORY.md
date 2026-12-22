# A3 版本历史

每节记录该版开发时要解决的问题、完成的工程改动及对应原文。历史配置和实验记录按各自的版本及适用范围阅读。当前入口见 [v1.9.7](docs/V197_DESIGN.md)。

## v1.9.7 · 上游增益配对与训练对照

使用 InceptionTime nf16、ResNet1D 和 TCN 分别配对显式增益与单位增益。InceptionTime 另外设置跨区域辅助与轻微时移两个独立训练臂。加入留板 EMA 选轮、逐点回传验收和五项比较入口。开发归档的 48 格完成回传，五项比较均未同时满足全部预设条件。[设计与复核入口](docs/V197_DESIGN.md)

## v1.9.6-r5 · 紧凑 C-NR

沿用 [R4](docs/V196_R4.md) 的全波列与局部条件读出。R5 使用 nf=16，融合宽度 64，分类隐藏层 32，共 117,969 个参数。提供独立模型工厂、H16 对照脚本与合成测试。R4 的现有入口保持原配置。

## v1.9.5 · 目标条件化观测融合

以冻结的 InceptionTime、Query 与 B32 为底座。从同源有符号 RF 裁取各界面局部窗，用共享卷积和早中晚掩码最大池化读取目标及有效先行窗。联合头将目标特征与上下文映射为逐界面 logit 残差。E0–E5 支持模型对照和合成 CPU 验证。正式训练与校准待研究运行配置冻结。

## v1.9.4 · InceptionTime 与 RF 双路评分

在 v1.9.3 RF 输入口径上接入单 InceptionTime 上下文评分和独立 RF 测量评分。测量路使用整窗功率、上游条件与目标功率的显式交互，以及目标窗局部时相特征。F-B 在对齐 logit 域静态合分并保留缺失回退。固定窗 CPU Hilbert 计算复用预计算卷积核。发布状态为工程实现和读回，正式训练和跨板分类验证待执行。

## v1.9.3 · DataAlign RF 输入与可辨识性诊断

PRAFE 开发分支接入按源行登记的底波后 RF 视图，提供零移位、DataAlign 对齐和仅训练时扰动三种输入。读入保留原始有符号 RF，使用真实有效长度计算掩码与界面读窗。

[输入准备](scripts/prepare_v193_rf_input.py)与[五折读回](scripts/verify_v193_rf_input.py)使用 A3 资料库配发的开发清单。诊断脚本覆盖 [RF 时间窗可辨识性](scripts/v193_rf_identifiability.py)、[一维传播路径](scripts/v193_propagation_reference.py)、[板内与跨板差波](scripts/v193_cross_board_direction.py)，以及[空间负对照与四板映射](scripts/v193_spatial_negative_control.py)。诊断依赖按脚本使用 scikit-learn、XGBoost 和 Matplotlib。

## v1.9.1 r1 · PRAFE 前表面对齐与同裁剪对照

PRAFE 开发版读取带摘要的前表面逐点偏移与可靠标签清单。在原始单通道有符号 RF 上统一有效裁剪，绑定源行身份，并在训练抽样与开发预测前应用登记的区域屏蔽。运行回执记录对齐模式、源数据校时表摘要和标签版本。

沿用 [`prafe_v19_energy20.json`](configs/experiment/prafe_v19_energy20.json) 的 seed 23 和固定 20 轮。登记的 `aligned` 模式支持 `global`、`local`、`energy-target-only` 与 `te-a`。`common-crop` 使用相同裁剪和零移位，供独立登记的 Local 对照使用。仅目标能量臂共享能量资格掩码，将参考幅值列固定为零。

使用 `python -m a3_ultrasound.prafe_run`，将项目配发的逐折冻结清单传给 `--frozen-inputs`。清单的 `required_front_alignment` 包含 `manifest`、`sha256` 和 `mode`。从冻结清单自动读取对齐参数，或通过 `--front-alignment` 与 `--front-alignment-mode` 显式指定且保持同一合同。`energy-target-only` 和 `te-a` 需要对应折的已审核能量清单。历史未绑定对齐的配置仍沿用原有入口。

v1.9.2 判别信息图谱使用同一份 v1.9.1 r1 源码快照。原 v1.9.2 分支和 v1.9.1 r1 的代码提交均为 `4d7125a`，该轮独立配置、执行与结果由 A3 研究资料库维护。

## v1.9 · PRAFE 开发臂

加入 PRAFE 局部证据、O1 几何与审核工具，以及固定轮数的 RF 能量比较。[历史构建计划](docs/PRAFE_V19_TRAINING_PLAN.md)

## v1.8.6 · 读头复算和 R1 对照

加入 Stage 1 donor 对照、板间相对时间尺度、R1 读头复算和 C3 比较。[实现](docs/V186.md) · [R1 记录](docs/V186_R1.md)

## v1.8.5 · 并行对照实现

加入 v1.8.5 的工程并行运行、指标和后处理模块，后续恢复基线随同一提交历史保留。

## v1.8 · 单通道 RF、逐界面读头与配对对照

**当时的想法。** 固定单条 RF 的输入边界，把时序骨干和界面判读分开比较。GRU 比较检验已判界面的候选状态是否能改变波形记忆，M1 比较检验两臂共享声时坐标时，编码后的限窗和高斯偏置能带来什么变化。

**更新。** 接入 PatchTST 的时序 token，与 ResNet1D 共用逐界面接口。实现状态条件 GRU 和只写波形的 GRU 对照。M1 在同一个 ResNet1D 上共用相对声时打分，以全时域读取对照局部窗及高斯偏置。2026-11-26 将 v1.8 实现、历史分支和版本文档合到 `master`，并将 Python 包版本标为 `1.8.0`。[v1.8 标签](https://github.com/AngeLakers/a3-layerrecognition/tree/v1.8) · [GRU/PatchTST 比较快照](https://github.com/AngeLakers/a3-layerrecognition/tree/31682de) · [M1 读头改动](https://github.com/AngeLakers/a3-layerrecognition/commit/17bd3fd)

## v1.7.1 · 固定输入，拆开骨干、读头和组合留出

**当时的想法。** 用固定训练预算和相同面板比较各骨干的 LP 与全局读头，单独看局部读头支持范围、等复检量下的置信度分流、以及留出一种缺陷组合时的表现。

**更新。** 补齐跨骨干及全时域 Local 的实验装配、基于联合 MAP 的复检评价、组合留出的两臂抽样及逐格授权收据。[原执行计划](docs/V171_EXECUTION_PLAN.md) · [代码快照](https://github.com/AngeLakers/a3-layerrecognition/tree/archive/v1.7.1-fixed40)

## v1.7 · 全时域 G1D 参照

**当时的想法。** 给逐界面 LP 增加同系列时序编码的全时域参照，比较整组状态的判读表现，为后续读头范围和置信度实验提供基础。

**更新。** 登记 G1D 架构和配套 runner，固定源码字节以追溯当时所用实现。[G1D 架构](scripts/a3_v17_g1d_model.py) · [运行器](scripts/a3_v17_g1d_runner_full.py) · [代码快照](https://github.com/AngeLakers/a3-layerrecognition/tree/archive/v1.7-baselines)

## v1.6 · 深层波形分离、训练接入与联合评价

**当时的想法。** 先验证浅层回波混响分解能否为深层界面提供可辨识的附加信号。用训练折拟合固定变换，在与原 RF 对齐的第二通道上比较，保留单通道参照与独立的启用条件。

**更新。** R3 加入 M3 残差和深层成分、D2 分组判据、按板评估及条件后验温度缩放。后续 runner 接入冻结时基、M6 校验与折绑定的在线 M3，加入学习率 warmup/cosine 和 guarded 验证导出。合并到主线时延续较新的数据行视图、v1.8 单 RF 时基、公共学习率函数及配置校验，历史 runner 快照仍可检出。[原实现说明及补记](docs/V16_R3_IMPLEMENTATION.md) · [R3 开发快照](https://github.com/AngeLakers/a3-layerrecognition/tree/archive/v1.6-dev) · [runner 快照](https://github.com/AngeLakers/a3-layerrecognition/tree/archive/v1.6-runner) · [PR #1](https://github.com/AngeLakers/a3-layerrecognition/pull/1)

## v1.5 系列 · 稳定训练输入和执行条件

| 版本 | 当时的想法和实现更新 | 原始记录 |
| --- | --- | --- |
| v1.5 | 在 v1.4 冻结协议基础上检验抑制策略、前缀扰动及固定物理特征，分别登记执行合同。 | [冻结快照](https://github.com/AngeLakers/a3-layerrecognition/tree/v1.5-freeze) |
| v1.5.1 | 在计算效率和填充隔离之间取得一致性，按有效长度分组执行 GroupNorm 骨干。 | [改动提交](https://github.com/AngeLakers/a3-layerrecognition/commit/27fa6e5) |
| v1.5.2 | 用始波与底波标定逐板时基，将局部窗口和薄板输入前缀固定到可复现配置。 | [时基校准报告](reports/v152_timebase_calibration.md) · [代码快照](https://github.com/AngeLakers/a3-layerrecognition/tree/v1.5.2) |
| v1.5.3 | 在确定性约束下比较执行加速，固定 TF32、batch16 和 FP32 精度配置，保留 v1.5.2 兼容入口。 | [速度补测报告](reports/v153_speed_final.md) · [代码快照](https://github.com/AngeLakers/a3-layerrecognition/tree/v1.5.3) |

## v1.1 至 v1.4 · 从结构化原型到冻结训练

| 版本 | 当时的想法和实现更新 | 原始记录 |
| --- | --- | --- |
| v1.1 | 利用已知层序和界面位置，从原始 RF 读取各界面证据，通过条件 Bernoulli 和精确枚举得到联合状态。 | [原型说明](https://github.com/AngeLakers/a3-layerrecognition/blob/dc691d2/README.md) |
| v1.2 | 通过保留时间的骨干和统一通道适配器装配可变界面的结构化读头，明确 Local、Pre、条件更新和推断的接口。 | [架构原文](docs/ARCHITECTURE_V1_2.md) · [当时的验证](docs/VALIDATION.md) |
| v1.3 | 让四类读头共享数据、损失、评估与训练入口，补齐真实 RF 流式加载、标签工具、权重与 OOF 汇总。 | [发布快照](https://github.com/AngeLakers/a3-layerrecognition/tree/113a02d) · [架构原文](https://github.com/AngeLakers/a3-layerrecognition/blob/113a02d/docs/ARCHITECTURE_V1_3.md) · [当时的验证](docs/VALIDATION_V1_3.md) |
| v1.4 | 将工作点从最深界面指标转向整组判对，加入完整正常点的误报护栏、逐轮正常点重抽及 checkpoint 诊断。 | [冻结协议](docs/V1_4_FREEZE.md) · [代码快照](https://github.com/AngeLakers/a3-layerrecognition/tree/v1.4-freeze) |

## 已合并分支的恢复点

`main` 保留各版本按原先提交次序积累的代码。标签可检出各阶段冻结时的 README、配置和源码。

| 原分支 | 提交 | 归档标签 |
| --- | --- | --- |
| `v1.5`、`v1.5.3` | `d72dc25` | [v1.5.3](https://github.com/AngeLakers/a3-layerrecognition/tree/v1.5.3) |
| `v1.6-dev` | `f93b796` | [archive/v1.6-dev](https://github.com/AngeLakers/a3-layerrecognition/tree/archive/v1.6-dev) |
| `claude/project-thread-lp54lp` | `9a246d7` | [archive/v1.6-runner](https://github.com/AngeLakers/a3-layerrecognition/tree/archive/v1.6-runner) |
| `v1.7-baselines` | `7c90714` | [archive/v1.7-baselines](https://github.com/AngeLakers/a3-layerrecognition/tree/archive/v1.7-baselines) |
| `codex/v171-fixed40` | `ee005bd` | [archive/v1.7.1-fixed40](https://github.com/AngeLakers/a3-layerrecognition/tree/archive/v1.7.1-fixed40) |
| `codex/v18-state-gru` | `ad25db0` | [archive/v1.8-state-gru](https://github.com/AngeLakers/a3-layerrecognition/tree/archive/v1.8-state-gru) |
| `master` | `b2dedb5` | [v1.8](https://github.com/AngeLakers/a3-layerrecognition/tree/v1.8) |
| `codex/v185-implementation` | `7f2f59a` | [v1.8.5](https://github.com/AngeLakers/a3-layerrecognition/tree/v1.8.5) |
| `codex/v186-stage1` | `bcd2705` | [v1.8.6](https://github.com/AngeLakers/a3-layerrecognition/tree/v1.8.6) |
| `codex/prafe-v19-16` | `b9d75c0` | [v1.9](https://github.com/AngeLakers/a3-layerrecognition/tree/v1.9) |
| `codex/v1.9.1-r1`、`codex/v1.9.2` | `4d7125a` | [v1.9.1](https://github.com/AngeLakers/a3-layerrecognition/tree/v1.9.1) · [v1.9.2 同源码快照](https://github.com/AngeLakers/a3-layerrecognition/tree/v1.9.2) |
| `codex/v1.9.3-rf-input` | `792cb67` | [v1.9.3](https://github.com/AngeLakers/a3-layerrecognition/tree/v1.9.3) |
