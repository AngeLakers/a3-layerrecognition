# v1.9.4 双路逐界面判别实现

本版在 v1.9.3 RF 输入上构建。当前可运行的是工程读回、源侧标度计算、单支优化步骤和独立算子核验。真实监督训练、从真实折内交叉拟合预测锁定工作点、封存评价均未执行。

## 计算路径

- 单通道有符号 RF → 单 InceptionTime 的 `final_pre_pool` → 全时域结构化 Query 读出 → 128 维上下文 → 跨界面共享的 B 头。B 头为 128 → 32 → 1 的 MLP。
- 相同 RF 和冻结声时 → 目标窗及合格上游参考 → 整窗均方功率、T-B、T-C、O → 跨界面共享的结构化线性 P 头。B/P 独立使用按有监督界面数归一后按记录平均的掩码 BCE。无标签、未知位、填充位和 P 的无效目标窗均不得产生该路梯度。
- 在对齐的 logit 域使用 F-B 静态加权。已登记模式的 P 可参与，P 缺失时明确标记并返回对齐 B。四个可核查出口为同输入旧 InceptionTime + PRAFE Local、B、P、F-B。无训练支持时保留 P 候选值，正式 P 栏为空。

## 输入与事件合同

1. `measure_windows` 复用 v1.9.3 的板级锚点、原生整数采样、视图与有效时间掩码。名义半窗宽 80 点。取窗后按各自有效样点计算整窗均方。上游窗右缘截在下一目标窗首样点以前。目标窗及参考有效下限均为原名义窗样点数的一半，向上取整。在准备好的 RF 上定义局部性。既有全道 LP20 处理和标定不在这个局部性声明内。
2. `e = (log(max(P_target, floor)) − center) / spread`，`d_j = max(0, (log(max(P_j, floor)) − base) / scale)`。所有预期先行窗有效才取 `D = Σ d_j`、`rho = D / (1+D)`。分开记录结构无上游、缺参考、参考齐备且贡献为零、参考齐备且贡献为正。P 支持表为 4 种 T 状态 × 2 种 O 可用状态。低功率分位数是源侧观测基准，未被标定成低反射系数。固定除数 131 保留共同数值单位。增益混杂仍需审计，LP20 后无法可靠回溯 ADC 削顶。
3. 工程候选使用登记 TRAIN 第 1 轮索引，每板最多 32 行。每块源板计算上游 log 功率 Q25、IQR 与目标 log 功率中位数、IQR，再按板取中位数。数值功率下限为 1e−10（共同缩放后的 RF 平方单位）。这是工程数值下限，实际噪声底待测。退化尺度拒绝运行。算法不直接读取标签，但索引沿用已登记的训练选点，不能宣称抽样一定与标签无关。
4. O 只变换目标窗内连续的有效 RF。无效样点置零、两端各加一窗零延拓、离散 Hilbert 变换、截回原窗，两端各去 4 个有效样点。相位差分和基带差分使用有效点对，时滞为 `max(1, round(fs/(4*f0)))`。折内 f0 取源板目标窗加 Hann 窗并去均值的谱峰，工程候选频带 2–15 MHz、512 点 FFT，先按板取中位再跨板取中位。工程数据 fs 为 200 MHz。5 MHz 是探头标称值。
5. O 五组落实为六个实数：归一化基带共轭积的实／虚部、按配对基带能量归一化的差分能量、相对标定声时的能量质心（秒）、归一化原始 I/Q。复响应为 `Σb/Σ|z|`，质心按解析信号模方加权。无质心相位补偿。质心仅在 P 头按固定单位换算成微秒。另存未归一化的差分模方均值（RF²）、有效对数、复数集中度和 O 可用位。归一化项为 Σ|b₂−b₁|² / Σ(|b₂|²+|b₁|²)，范围 0–2。缺有效支持或对能量不足时屏蔽 O。
6. P 的结构为 `b + wE·e + wT·rho + wET·e·rho + wO·o`。目标、加性、条件化三个 arm 单独控制计算项，O 独立开关。T/O 无效时屏蔽相应项，P 许可由 K、界面位置及 T/O 模式的已监督支持决定。无效目标回退；同一模式被观测过只证明该路径曾接受监督。它的跨板可用性须专门验证。训练支持计数随 checkpoint 保存。
7. 工程命令使用未训练权重，源侧分数未校准，固定恒等对齐和 0.5 只用于诊断。原始 B/P、对齐得分、F、回退和模拟合分分字段归档。另有候选源侧锁定函数，可用逐行留板谱系和预登记源行键作输入，同侧对齐后使用预设静态权重，再在源侧负例上保守锁定工作点。其误报预算是逐界面预算；C3 与正常点任层误报仍需另行评估。

## 文件与复现

| 入口 | 职责 |
| --- | --- |
| `models/prafe_v194_events.py` | 目标／上游掩码、功率、T-B 与 O |
| `models/prafe_v194.py` | 单一 InceptionTime 工厂、B/P、分支 BCE 与独立优化步骤、静态合分 |
| `prafe_v194_fusion.py` | 合格源预测上的候选分数对齐、工作点锁定及应用 |
| `prafe_v194_run.py` | 绑定已登记的折和 RF 视图，源侧估计、同点旧 Local 参照与工程读回 |
| `configs/experiment/prafe_v194_engineering.json` | 骨干与可复现工程候选值，未批准为正式训练参数 |
| `tests/test_prafe_v194.py`、`scripts/verify_v194_readback.py` | 单测及从原生跨度、源行与名义声时独立复算 T/O |

在项目环境设置 `PYTHONPATH=src`。CLI 与 PyCharm 指向相同模块、工作目录和配置。下例由使用方提供现有冻结输入清单和新的输出文件位置。

~~~text
python -m a3_ultrasound.prafe_v194_run --config configs/experiment/prafe_v194_engineering.json --input INPUT.json --view A --fold F1 --output F1_REAL.json
python scripts/verify_v194_readback.py --input INPUT.json --receipts F1_REAL.json --output READBACK_CHECK.json
python -m pytest -q tests/test_prafe_v194.py
~~~

`INPUT.json` 来自 v1.9.3 的 `v193_dataalign_rf_20261207/dataset`。同一输出文件不被覆盖。真实 RF 前向的正分、负分或回退比例均不能作为性能。正式训练前需登记最终源侧选点、T/O 数值标度、缺失模式支持、分数与阈值协议、所有模型选择及其板级谱系。

## 已验证的代码优化

161 点 CPU 窗用预计算的离散 Hilbert 卷积矩阵，等价于原 483 点零延拓后取回中间 161 点。其他设备保留 FFT 路径。只缓存由窗长确定的核，绝不缓存 RF 或跨折标度。完整 Event 基准见 `scripts/benchmark_v194_events.py`。

`scripts/audit_v194_coverage.py` 按折核对全部登记验证行的 Event 支持；`scripts/verify_v194_routing.py` 用合成单步参数和 checkpoint 在真实 RF 上检验 P 合分／B 回退代码分支。两者均不产生正式分类结果。
