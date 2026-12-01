# A3 V1.9 PRAFE 训练与验收计划

**版本** `a3-v1.9-prafe-energy20`

**状态** 开发候选。真实训练与封存评价按各自权限执行。

**任务** 已知两或三个界面的位置，从单侧有符号 RF 判别各界面状态。

## 物理依据与实现口径

保留单一 ResNet1D、GroupNorm、原全域 Query Readout、Q4、共享 128→16 局部投影、早中晚三段 Mean/Max/Min、R1 拼接及共享 MLP。采用按记录等权的有效标签掩码 BCE。Q4 取冻结界面中心前后各 80 个原生样点，保留 RF 符号和公共幅值尺度。GroupNorm 的时间统计与非因果卷积的感受野都可能引入跨窗依赖。T-Energy 与 O1 直接读取 RF，局部隐特征仍含上下文。

理想同阻抗、互易、无耗散、近法向单纵波模型中，单程能量透射系数为 $\mathcal T_j^{\rm one}=|T_j|^2=1-|R_j|^2$。往返幅值因子为 $|T_j^\downarrow T_j^\uparrow|=\mathcal T_j^{\rm one}$，往返能量因子为 $(\mathcal T_j^{\rm one})^2$。忽略本体衰减、声束变化和多次反射，并取工作频带中心附近的常系数近似时，目标一次反射幅值带有 $|R_k|\prod_{j<k}\mathcal T_j^{\rm one}$ 因子。线性界面仍可呈现频率依赖。实测目标窗含多次回波叠加和噪声，其平方包含相干交叉项。因此代码中的 RF 均方和 RMS 表示测量域响应。符号 $\mathcal T_k$ 在项目总表中另指完整上游传播项。[Schoenberg，线性滑移界面模型](https://www.math.purdue.edu/~santos/research/fracture_references/jasa_shoenberg_80.pdf)

### T-Energy 配对

原 T1 的正增益可与三段池化交换，作为历史重标定对照，以 `--arm t1` 显式启用。新配置省略 `--arm` 时使用 `local`。

- 从本层 RF 原生样点计算局部均方 $P_k(u)$。仅中心有效且其奇数宽邻域内的有效点数达到下限时，读取 $\log(P_k(u)+\eta^2)$。参考窗 RMS 为 $q_j$，同一最小点数用于整条参考窗资格检查。前两界面占固定槽，目标仅使用 $j<k$ 的槽。有效零响应保留，空段或无合格参考时整槽填零并保留独立掩码。
- `energy-stats` 每段每槽输出目标的三个对数均方池化值、参考 $\log(q_j^2+\eta^2)$ 和有效标记。`te-a` 将三个目标值分别减去同一个参考值并保留参考值和掩码。参考常量与三种池化可交换，因此两臂共享同一观测、支持、特征维度和分类头参数容量，也可用线性变换互相还原。TE-A 引入零算子参数。相同随机种子下的系数初始化和一般 AdamW 轨迹不保证在坐标变换下等价，性能差异只能先解释为参数化或优化效应。
- `local` 的无 O 分类头输入 287 维。两种能量臂增加 30 维，输入 317 维。两臂每增加一个合法 O 槽再加 12 维。`energy_support` 和 `o1_support` 独立写入预测。层序由固定槽表示。TE-B 的轻量关系映射、自相关、显式层距和声时条件以及 TE-C 累积机制均列入候选。只有源侧／配对证据支持时逐项引入。

### O1 独立验证

O1 主动打开独立的声路与 RF 参考清单，计算对齐后共同短邻域的有符号归一化内积。`local` 加 O1 可以在未选定 T-Energy 时独立验证。使用同清单运行 `score` 与 `mask-only`，以固定掩码和容量检验分数的增量。物理路径特异性还需同参考、同支持的普通融合或可区分错配对照。真实试件上的名义路径与首脉冲代理仅用于工程覆盖检查。具备参考解释、实测响应支持和源侧噪声标定时登记经审核清单。

## Claim Map

| 待验证问题 | 对照和证据 | 结果解释 |
|---|---|---|
| 目标和上游的 RF 均方统计是否增加判别信息 | 同板留出的源侧信息探针先比较本层观测与本层加上游能量。端到端比较 `local`、`energy-stats`、`te-a`，保持拆分、采样、种子、训练和阈值规则一致 | 普通能量若无稳定增量，暂停 TE-B 与 TE-C。仅 TE-A 对等价能量坐标的优势支持参数化价值 |
| O1 分数是否在可用性掩码之外提供信息 | 同一底座运行 O1 的 `score` 与 `mask-only`。已确认单算子作用后，在相同支持子集上进行 T/O 的 2×2 比较 | 报告单算子与组合的配对差及板间波动。T-only 或 O-only 结果仅对应已开启的角色 |

如需归因 `local` 与能量臂之间的差异，同样容量下补齐零填充或同掩码控制。对难组报告预先登记的低误报可达召回，主组保持 K3 `010↔011`，并报 `100↔101` 与 `110↔111`。沿用 1.5%–2.0% 目标实际误报率，两臂实际误报差至多 0.25 个百分点。按折、按板报告点数、权重、加权 Kish 支持及实际误报。重复验证板先板内取折平均，再按独立物理板等权。Kish 支持仅描述权重集中度，板内空间相关单列。基于验证标签算出的可达 ROC 工作点仅供开发诊断。

### 110↔101 错层归属

该次要评价组只取可靠完整标签的三界面记录。独立 Bernoulli 模型中，候选 101 相对 110 的模型对数概率比为 $d_{23}=\ell_3-\ell_2$。用加权 AUROC 和固定阈值 0 的平衡准确率报告两候选的区分能力，零分差归为 110 并单列并列比例。另按 $\ell_i\ge0$ 生成不受候选限制的三位预测，报告实际 110→101、101→110、逐层漏报与误报、整组正确率和各自分母。逐板保留三界面记录数、标签完整数与入组选例数，包括零支持板。该组评价异常层位互换，与固定上游条件下的深层可辨识性分开归约。

## 执行顺序与预算

| 阶段 | 操作 | 结束条件 |
|---|---|---|
| 工程验收 | 合成检查掩码、相对算子及普通对照的互相恢复、O1 独立性、断点恢复与错层指标。五折用 `use_epoch` 验证第 1–20 轮的文件、抽样及顺序 | 有限值、配对布局、分母与固定输入均可复核 |
| 源侧信息诊断 | `--audit-energy` 在每块源板抽取冻结首轮顺序中的最多 64 条，检查支持、响应变化与两种表示的恢复误差。正式源侧探针用相同折的训练板做内层留板，匹配支持与读头，诊断基础局部观测加能量是否有增量。O1 可独立预检 | 波包宽度、最少共同点、噪声项及角色清单由源侧证据制定并审核。工程抽查仅确认特征可计算 |
| F1 试跑 | 固定 seed 23，对 `local`、`energy-stats`、`te-a` 最多 3 格、60 模型轮。O1 的 `local + score` / `local + mask-only` 独立登记至多 2 格、40 模型轮 | 同点、同权重、同掩码、同检查点轮次。无合格支持时报告原因 |
| 五折开发 | 扩展仍有解释价值的配对。一个配对最多 10 格、200 模型轮，已完成且同口径的 F1 可复用。TE-B、TE-C、第二种子及归一化替换各自走后续对照 | 以主终点、板间方向和浅层／整组保护项共同判断。无增量时保留更简洁实现 |

开发入口校验固定 20 轮优化设置。AdamW 学习率 0.001，权重衰减 0，训练批量 16，验证批量 32，FP32 且关闭 TF32。第 5、10、15 轮保留 `EPOCH_05.pt`、`EPOCH_10.pt`、`EPOCH_15.pt`，第 20 轮保留 `FINAL.pt`。检查点含模型、优化器和 Python、NumPy、PyTorch 的随机状态，CUDA 运行另保存 CUDA 状态。主评价固定用第 20 轮。恢复校验同源码、关键运行库版本、设备、输入、角色和配置，输出到新目录并保留原段日志。开发折与封存折按物理板隔离。历史 15 轮配置可复现，20 轮历史门控对照需按同一新预算运行。

## 运行入口

在已配置项目依赖的仓库根目录运行。`FROZEN_F1` 指可读的 v1.8.6 no-thin F1 冻结输入。各实验使用独立的 Git 忽略输出目录。

```bash
CFG=configs/experiment/prafe_v19_energy20.json
PYTHONPATH=src python -m a3_ultrasound.prafe_run --config "$CFG" \
  --smoke --arm te-a --out local/prafe/te-smoke
PYTHONPATH=src python -m a3_ultrasound.prafe_run --config "$CFG" \
  --frozen-inputs "$FROZEN_F1" --fold F1 --check-epochs --out local/prafe/F1-epochs
PYTHONPATH=src python -m a3_ultrasound.prafe_run --config "$CFG" \
  --frozen-inputs "$FROZEN_F1" --fold F1 --audit-energy \
  --te-settings "$TE_F1_DIAGNOSTIC" --out local/prafe/F1-energy-audit
```

T-Energy 的逐折 JSON 包含 `version: "a3-prafe-energy-v1"`、`fold`、`source_timebase_sha256`、`purpose`、`settings_source`，以及 `settings` 内的 `width`、`minimum_pairs`、`noise_scale`。稳定项单位与原生 RF 的固定公共缩放一致。`purpose: "diagnostic"` 仅可用于只读审计。经源侧标定及评审后才登记 `purpose: "reviewed"`。

开发训练授权后，用同一份经审核的能量参数运行 `--arm energy-stats` 和 `--arm te-a`。以下为 TE-A 一格。恢复轮次时，附加 `--resume "$CHECKPOINT"` 并换新的输出目录。

```bash
PYTHONPATH=src python -m a3_ultrasound.prafe_run --config "$CFG" \
  --frozen-inputs "$FROZEN_F1" --fold F1 --run-development --device cuda \
  --arm te-a --te-settings "$TE_F1_REVIEWED" --out local/prafe/F1-te-a
PYTHONPATH=src python -m a3_ultrasound.evaluation.prafe_location \
  --predictions F1 local/prafe/F1-te-a/VALIDATION.jsonl --out local/prafe/F1-te-a/location.json
```

O1 只读审计使用 `--audit-o1 --o1-manifest "$O1_F1" --device cpu`，输出逐板、界面和固定槽的候选、共同支持和正负样点数。独立开发比较在同一 `--arm local` 运行中分别附加 `--o1-manifest "$O1_F1_REVIEWED" --o1-mode score` 或 `--o1-mode mask-only`。零 O 基线省略两项。若 T/O 均有资格，可用 `--arm te-a` 与同一个已审核的 O 清单组合。

O1 清单的 `version` 为 `a3-prafe-o1-geometry-v1`，另给 `fold`、`purpose`、`source_timebase_sha256`、`slots`、`settings_source`、`settings`（奇数 `width`、`minimum_pairs`、`noise_scale`）和 `boards`。每块活动板提供按界面排序的 `targets` 和 `missing_reason`，空槽用 `null`。每个非空槽提供 `path_id`、`reference_id`、`support_source`、`arrival`、`reference_center`、`target_start`、`target_end`、`reference_start`、`reference_end`。坐标为同一数组的原生样点，闭区间内的插值要求两侧样点均有效。对齐位移为参考中心减候选到时。真实板清单、RF、逐点输出和审计归项目内部。
