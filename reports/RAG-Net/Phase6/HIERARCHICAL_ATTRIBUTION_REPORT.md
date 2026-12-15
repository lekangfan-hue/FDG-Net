# FDG-Net Phase 6 — Batch 1
**Hierarchical Attribution of Variance-Aware Geometric Supervision**

**在当前五机制、固定预算实验中，U-Variance 的总体优势得到独立复现。保留分布机制内的权重集合是唯一通过全部判据的层级对照。** 两项比较均在全部 30 组获益。精确三元组匹配有正向均值，但未通过多重校正和一致性门槛。跨机制置换改变了批次归一化和各机制监督份额，现有证据不足以确定独立因果路径。

[代码审计](00_REPOSITORY_AUDIT.md) · [冻结协议](FROZEN_PROTOCOL.md) · [六项效应](../../../outputs/RAG-Net/Phase6/hierarchical_attribution/effects.csv) · [复核与恢复](REPRODUCE.md)

## 1. Research Questions

五项研究问题依次考察精确三元组、锚点、面板、分布机制层级的权重对应，以及消除这些对应后非均匀加权的价值。另以完整方差与等权对照复验总体收益。目标为识别当前设计下有证据支持的信息层级。

## 2. Previous Evidence

[V1.1 报告](../V1.1/U_VARIANCE_ATTRIBUTION_REPORT.md) 中 U-Variance 超过 U-Hard 1.454 个百分点。锚点内打乱后仍保留约 83.86% 的总增益。完整匹配仅比该置换高 0.235 个百分点，23/30 组正向，未达 24 组门槛。该置换同时保留了机制、面板及锚点的权重集合。

本轮只对 V1.1 旧训练归档做[结构检查](../../../outputs/RAG-Net/Phase6/hierarchical_attribution/exploratory_v11.csv)和[分层均值统计](../../../outputs/RAG-Net/Phase6/hierarchical_attribution/exploratory_v11_means.csv)。旧权重变异中机制、面板、锚点、三元组分别占 44.54%、6.60%、6.28%、42.58%。旧数据不进入本轮确认性样本。

## 3. Mathematical Formulation

固定机制 $m$、面板 $p$、历史锚点 $i$ 与候选 $j,k$。令 $q=(i,j,k)$，用未截断、未开方的平方 Energy U 估计构造

$$
G^U_{bc,q}=\widehat S^{U,(b,c)}_{ik}-\widehat S^{U,(b,c)}_{ij},\qquad
\bar G_{b,q}=C^{-1}\sum_cG^U_{bc,q},\qquad
y_q=\operatorname{sign}(B^{-1}\sum_b\bar G_{b,q}).
$$

设 $\widehat V_F$ 为历史组内未来样本方差的跨组平均，$\widehat V_H=s^2_{\bar G}-\widehat V_F/C$。由代入得到

$$
\widehat V_{\rm mean}=\frac{s^2_{\bar G}}{B}
=\frac{\widehat V_H}{B}+\frac{\widehat V_F}{BC},\qquad
w_q=\frac{c_V}{c_V+\widehat V_{{\rm mean},q}}.
$$

每次数据重复单独在全部训练项上估计 $c_V=\operatorname{median}_{\rm train}\widehat V_{\rm mean}$。历史分量保留符号，完整方差保持非负。数值分解最大绝对误差 $2.71\times10^{-20}$。精确平票在所有方法中置零且不参与置换。本轮训练平票数为 0。

在独立历史组与给定历史下独立同分布的未来抽样假设下，该均值方差估计刻画有限样本间隔均值的不确定性。排序方向错误概率还取决于真实间隔、偏差和误差分布。训练权重是前者的单调函数，几何排序准确率来自训练后网络的独立测试。四者不能互换，实验没有校准错误概率。

## 4. Hierarchical Weight Decomposition

在每组训练的有效项上以实际条数加权。按从粗到细的分组取条件均值，得到

$$
w=\bar w+(\bar w_m-\bar w)+(\bar w_{mp}-\bar w_m)
  +(\bar w_{mpi}-\bar w_{mp})+(w-\bar w_{mpi}).
$$

每个增量在其父分组内的和为零。更粗的增量在该父组内恒定，两者内积为零。故中心化权重平方和等于四个增量平方和之和，组大小不等时同样成立。所有方法按重复核对，归档 CSV 复算最大残差小于 $5\times10^{-13}$。等权方法的总变异为零，不定义其比例。

| 原始权重层级 | 平均平方和 | 平均占比 | 种子自举 95% 区间 |
|---|---:|---:|---:|
| 机制 | 327.62 | 44.53% | 43.81%–45.21% |
| 面板 | 48.63 | 6.62% | 6.27%–6.97% |
| 锚点 | 46.58 | 6.34% | 6.23%–6.45% |
| 三元组残差 | 312.63 | 42.51% | 42.06%–43.01% |

先计算每组的比例再取均值。这些比例描述权重的变动位置。机制和三元组两项占比接近，后续性能对照的结果明显不同。

![图 3 原始权重变异](../../../outputs/RAG-Net/Phase6/hierarchical_attribution/figures/03_variance.png)

[逐组平方和](../../../outputs/RAG-Net/Phase6/hierarchical_attribution/hierarchy_components.csv) · [分层均值](../../../outputs/RAG-Net/Phase6/hierarchical_attribution/hierarchy_means.csv) · [占比汇总](../../../outputs/RAG-Net/Phase6/hierarchical_attribution/hierarchy_variance_summary.csv)

## 5. Permutation Controls

H0 为 U-Hard，所有有效项权重 1。H1 为原始 U-Variance。H2 至 H5 直接从 H1 开始，依数据重复、置换层级、组键和根 126203 派生随机流。H2 沿用 V1.1 的 shuffle_pairs，在有效项索引上应用。允许自然固定点，不重新选择排列。每次训练全程固定，各模型种子共享。所有方法共用同一标签数组。

| 对照 | 置换范围 | 每组项数 | 组数 | 整组不变 | 改变比例 | Pearson | Spearman |
|---|---|---:|---:|---:|---:|---:|---:|
| H2 Anchor-Shuffle | 同面板同锚点 | 21 | 28,800 | 0 | 95.276% | 0.5741 | 0.5603 |
| H3 Panel-Shuffle | 同面板 | 168 | 3,600 | 0 | 99.408% | 0.5107 | 0.4959 |
| H4 Mechanism-Shuffle | 同重复同机制 | 4,032 | 150 | 0 | 99.975% | 0.4449 | 0.4310 |
| H5 Global-Shuffle | 同训练重复 | 20,160 | 30 | 0 | 99.994% | 0.0006 | 0.0010 |

每个保留分组的来源索引构成组内双射，排序后的权重逐元素相同，因而任何对称求和量均相同。全重复另行核对 H1–H5 的总量、平方和、ESS 和覆盖率。跨重复均值依次为 9309.19、5034.20、17214.91 / 20160 和 100%。H4、H5 无逐面板 ESS 约束。H5 原始机制间变异占比降至 0.018%，随机置换仍可留有有限样本波动。

![图 4 置换后的层级结构](../../../outputs/RAG-Net/Phase6/hierarchical_attribution/figures/04_permutations.png)

[置换核验](../../../outputs/RAG-Net/Phase6/hierarchical_attribution/permutation_diagnostics.csv) · [全局矩与 ESS](../../../outputs/RAG-Net/Phase6/hierarchical_attribution/global_statistics.csv) · [面板支持](../../../outputs/RAG-Net/Phase6/hierarchical_attribution/train_support.csv)

## 6. Experimental Protocol

[配置](../../../configs/RAG-Net/phase6_hierarchical_attribution.yaml) 沿用 V1.1。数据种子 1400 仅用于先导。正式 1401–1430，面板种子为数据种子乘 100 后加训练偏移 0–23 或测试偏移 60–63。每组含 Gaussian、Gaussian mixture、Student-t、GARCH、RS-VAR 五种机制，维度 4，每面板 8 个历史锚点且工况相同。M=32 指辅助历史轨迹数，R=32，B=24，C=5。保留原轨迹变换。

RAGNet 使用原 TemporalEncoder，隐藏维度 64，4 头、2 层、patch 4、步长 2、dropout 0.1，32 维归一化嵌入，共 72,736 参数。模型种子 126001、126002。AdamW 学习率 0.001、权重衰减 0.0001。每批 12 个完整面板，16 轮 160 步，固定末轮。模型仅以历史与可见工况为输入。训练尺度、均值、标准差和监督全由训练数据确定。权重和方向停止梯度。令 $g_q=\|z_i-z_k\|_2-\|z_i-z_j\|_2$，沿用批内归一化

$$
\mathcal L_{\mathcal B}=\frac{\sum_{q\in\mathcal B}w_q\,\operatorname{softplus}(-y_qg_q/0.15)}
{\sum_{q\in\mathcal B}w_q}.
$$

零质量跳过及极小分母保护保持原实现。本轮无跳步。先导重放 12 个模型的损失序列、状态哈希和首步梯度一致。正式训练同一模型种子下六个方法初值和排程哈希相同。所有模型重载后的嵌入与原预测逐元素一致。

| 实际完成项 | 数量 |
|---|---:|
| 独立数据重复 | 30 |
| 训练面板 / 测试面板 | 3,600 / 600 |
| 独立 EM 拟合 | 86,400 |
| 训练三元组 / 独立测试三元组 | 604,800 / 100,800 |
| 正式模型 / 有效更新 | 360 / 57,600 |
| 逐模型测试面板记录 | 7,200 |

全部模型确定后才生成独立参考。高斯两类 240 个面板通过 Laplace 求积检查。其余 360 个面板使用双流无偏平方 Energy Monte Carlo，每流 4096 次即通过，未启用 8192 档。稳定性和间隔桶沿用旧定义。完整测试集计分，任一侧平票记半分。主指标不按权重或难度筛选。

[训练记录](../../../outputs/RAG-Net/Phase6/hierarchical_attribution/runs.csv) · [逐轮损失](../../../outputs/RAG-Net/Phase6/hierarchical_attribution/training_log.csv) · [参考检查](../../../outputs/RAG-Net/Phase6/hierarchical_attribution/reference_checks.csv) · [模型面板指标](../../../outputs/RAG-Net/Phase6/hierarchical_attribution/panel_metrics.csv)

## 7. Batch-level Weight Diagnostics

用实际训练的 float32 权重在 float64 下复算全部 57,600 批。每种方法有 9,600 个批次，按数据重复、模型种子和步数配对。批次总量 $W=\sum w$，平方和 $Q=\sum w^2$，有效样本量 $ESS=W^2/Q$。每个机制或面板的份额为其质量除以 $W$，两份额向量的总变差距离 $TV=\frac12\sum_j|\rho_j-\rho'_j|$。下表为平均绝对变化及平均 TV。

| 比较 | ΔW 绝对值 | ΔESS 绝对值 | 机制 TV | 面板 TV |
|---|---:|---:|---:|---:|
| H1 与 H2 | 0 | < 1e−12 | 0 | 0 |
| H1 与 H3 | 0 | < 1e−12 | 0 | 0 |
| H1 与 H4 | 22.01 | 25.28 | 2.21% | 4.07% |
| H1 与 H5 | 60.32 | 54.04 | 11.65% | 12.32% |
| H4 与 H5 | 56.74 | 48.44 | 11.40% | 11.47% |

H1 批均总量 930.92，批均 ESS 1725.33 / 2016。所有批次非零覆盖率 100%。H2 和 H3 保留每个面板全部权重，完整面板构成的批次必然保留权重总量与 ESS。H4 和 H5 的全训练集权重集合相同，批次内仍有明显差异。

| 平均归一化监督份额 | Gaussian | Gaussian mixture | Student-t | GARCH | RS-VAR |
|---|---:|---:|---:|---:|---:|
| H0 | 20.00% | 20.00% | 20.00% | 20.00% | 20.00% |
| H1、H2、H3 | 19.55% | 11.73% | 26.23% | 24.68% | 17.81% |
| H4 | 19.54% | 11.73% | 26.22% | 24.68% | 17.83% |
| H5 | 20.00% | 19.98% | 20.00% | 20.01% | 20.01% |

H4 保留了较多给 Student-t 和 GARCH 的监督份额。与 H5 相比，H4 首步梯度的平均余弦为 0.9657，相对 L2 差为 26.54%。H1 与 H2 的对应值为 0.9895 和 14.47%。相对差以第二个方法的梯度范数为分母。结果证实优化信号随分配变化，首步梯度无法证明最终性能差的中介机制。H4 与 H5 改变了批内相对权重和分母，批次归一化是重要的替代解释。统一缩放整批权重本身会在损失中抵消。

![图 5 批次再分配](../../../outputs/RAG-Net/Phase6/hierarchical_attribution/figures/05_batches.png)

[批次矩与 ESS](../../../outputs/RAG-Net/Phase6/hierarchical_attribution/batch_weight_statistics.csv) · [机制份额](../../../outputs/RAG-Net/Phase6/hierarchical_attribution/batch_mechanism_shares.csv) · [面板份额](../../../outputs/RAG-Net/Phase6/hierarchical_attribution/batch_panel_shares.csv) · [批间比较](../../../outputs/RAG-Net/Phase6/hierarchical_attribution/batch_differences.csv) · [首步梯度](../../../outputs/RAG-Net/Phase6/hierarchical_attribution/gradients.csv) · [梯度汇总](../../../outputs/RAG-Net/Phase6/hierarchical_attribution/gradient_summary.csv)

## 8. Statistical Results

按同一测试面板平均两个模型、机制内平均四个面板、五机制等权平均。30 个数据种子是独立统计单位。主指标为完整同工况排序准确率。下表的准确率和近间隔错误率以百分比表示，秩相关按每面板的 28 个不同点对计算。其他间隔桶见[完整汇总](../../../outputs/RAG-Net/Phase6/hierarchical_attribution/summary.csv)。

| 方法 | 准确率 | 95% 区间 | Spearman | Kendall τ | 稳定准确率 | 近间隔错误率 |
|---|---:|---:|---:|---:|---:|---:|
| H0 U-Hard | 69.071 | 68.586–69.552 | 0.4647 | 0.3531 | 70.06 | 41.51 |
| H1 U-Variance | 70.502 | 69.995–71.019 | 0.4829 | 0.3741 | 71.57 | 39.87 |
| H2 Anchor-Shuffle | 70.261 | 69.763–70.764 | 0.4854 | 0.3746 | 71.29 | 40.32 |
| H3 Panel-Shuffle | 70.300 | 69.796–70.813 | 0.4851 | 0.3752 | 71.34 | 40.18 |
| H4 Mechanism-Shuffle | 70.404 | 69.908–70.913 | 0.4866 | 0.3771 | 71.44 | 40.16 |
| H5 Global-Shuffle | 69.024 | 68.513–69.524 | 0.4643 | 0.3526 | 70.02 | 41.41 |

![图 1 完整集准确率](../../../outputs/RAG-Net/Phase6/hierarchical_attribution/figures/01_accuracy.png)

按配对数据种子有放回自举 10,000 次，随机种子 126204，取单项百分位 95% 区间。按每个重复 13,440 个半分单位校正浮点舍入。精确双侧符号翻转要求零假设下各独立配对差符号可交换。六项共同进行 Holm 校正。$d_z$ 为配对差均值除以配对差的样本标准差。判定要求数据完整、区间下限大于零、Holm p 小于 0.05 且至少 24 个严格正向重复。下表差值按未舍入数据计算，以准确率百分点表示。

| 预设比较 | 差值 [95% 区间] | 正 / 平 / 负 | $d_z$ | 原始 p | Holm p | 通过全部条件 |
|---|---:|---:|---:|---:|---:|---|
| 总体 H1−H0 | +1.432 [1.193, 1.675] | 30 / 0 / 0 | 2.098 | 1.86e−9 | 1.12e−8 | 是 |
| 三元组 H1−H2 | +0.241 [0.064, 0.416] | 20 / 0 / 10 | 0.487 | 0.01277 | 0.05109 | 否 |
| 锚点 H2−H3 | −0.039 [−0.121, 0.048] | 12 / 0 / 18 | −0.161 | 0.38939 | 0.71487 | 否 |
| 面板 H3−H4 | −0.104 [−0.223, 0.005] | 11 / 1 / 18 | −0.322 | 0.09000 | 0.26999 | 否 |
| 机制 H4−H5 | +1.380 [1.163, 1.604] | 30 / 0 / 0 | 2.244 | 1.86e−9 | 1.12e−8 | 是 |
| 全局 H5−H0 | −0.047 [−0.143, 0.052] | 11 / 0 / 19 | −0.172 | 0.35743 | 0.71487 | 否 |

[逐种子成绩](../../../outputs/RAG-Net/Phase6/hierarchical_attribution/by_replication.csv) · [逐种子配对差](../../../outputs/RAG-Net/Phase6/hierarchical_attribution/paired_seed_effects.csv) · [效应与校正](../../../outputs/RAG-Net/Phase6/hierarchical_attribution/effects.csv)

## 9. Hierarchical Attribution

对每个数据种子均有

$$
A_1-A_0=(A_1-A_2)+(A_2-A_3)+(A_3-A_4)+(A_4-A_5)+(A_5-A_0).
$$

中间项相消给出算术恒等式。各项保留符号，差值依赖所选置换路径，不能解释为相互独立的因果贡献。精确匹配增量和机制层级对照分别为 +0.241 和 +1.380 个百分点。锚点、面板、全局差值的点估计为负，区间均包含零。没有证据把这些负值解释为稳定伤害，也没有完成等价检验。

- **通过预设判据。** 总体收益和保留机制内权重集合的优势均在 30 组独立重复中复现。H4 已打乱同机制内的面板、锚点和具体三元组对应，仍优于 H5。
- **仅有未经校正的平均信号。** 三元组匹配的单项区间为正，原始 p 小于 0.05。Holm p 为 0.05109，且只有 20 组严格正向。没有仅通过 Holm 而未通过其余门槛的比较。
- **未获支持。** 保留锚点、保留面板和全局非均匀赋权均未呈现可靠正向优势。H5 与 H0 接近的均值不能推出两者等价。

![图 2 五项相邻差](../../../outputs/RAG-Net/Phase6/hierarchical_attribution/figures/02_hierarchy.png)

## 10. Mechanism-wise Results

以下为描述性准确率，单位为百分比。分机制和次要指标没有额外确认性检验。

| 机制 | H0 | H1 | H2 | H3 | H4 | H5 |
|---|---:|---:|---:|---:|---:|---:|
| Gaussian | 67.78 | 68.65 | 68.59 | 68.42 | 68.54 | 67.60 |
| Gaussian mixture | 50.93 | 50.73 | 50.55 | 50.47 | 50.58 | 50.96 |
| Student-t | 80.69 | 84.30 | 83.39 | 83.58 | 83.74 | 80.77 |
| GARCH | 76.35 | 78.77 | 78.37 | 78.46 | 78.74 | 76.33 |
| RS-VAR | 69.61 | 70.08 | 70.42 | 70.58 | 70.43 | 69.46 |

H4 相对 H5 的差值在 Student-t 和 GARCH 分别为 +2.97 和 +2.41 个百分点，在 Gaussian mixture 为 −0.38 个百分点。较高监督份额与较大增益同时出现，仍无法区分可学习性、尺度及准确率基线差异。Gaussian mixture 六种方法均约为 50%–51%，总体结果不能外推为五种机制均有效。

![图 6 分机制表现](../../../outputs/RAG-Net/Phase6/hierarchical_attribution/figures/06_mechanisms.png)

[机制汇总](../../../outputs/RAG-Net/Phase6/hierarchical_attribution/by_mechanism.csv) · [分机制重复](../../../outputs/RAG-Net/Phase6/hierarchical_attribution/mechanism_replications.csv)

## 11. Scientific Conclusions

**解析性质。** 有效项上的嵌套条件均值增量两两正交。组内双射保持该组权重的经验分布和 ESS。完整面板组批时 H2/H3 保留每批总量、平方和及机制与面板份额。五项差值之和等于总差。以上性质单独均不推导性能改善。

**可用于论文的确认性陈述。** 在相同编码器、初始化、训练排程和完整独立测试集上，方差加权相对等权平均提升 1.432 个百分点。保持每种机制内部权重集合的置换相对全局置换提升 1.380 个百分点。两项均达到事前规定的统计和方向一致性要求。通过全局对照，现有实验将可复验的层级信号定位到保留机制权重结构这一操作。

**归因边界。** 机制和三元组分别解释了近半的权重变异，仅前者的性能对照达到完整支持标准。权重变异占比无法直接预测学习价值。未建立普遍随机重加权收益、精确可靠性识别、单一层级的独立因果效应或层级互补。分机制份额、首步梯度和次要性能为描述性证据。

## 12. Limitations

1. 数据是四维、同工况、五个参与训练的合成机制，固定一种 M/R 预算、编码器与优化方案。无法据此断言在未见机制、真实数据或不同预算上成立。
2. H4 与 H5 同时改变组内权重分布、批次分母和归一化后的机制份额。没有等批次结构的额外对照来分离这些路径。H4 保留了完整机制内权重集合，尚不能确定仅使用机制均值是否足够。
3. 每组每个层级只有一个固定置换，两个模型共享该置换。30 组覆盖数据和置换的联合变化，无法分离固定数据下的置换方差。H4 与 H1 的数值接近没有经过等价性设计。
4. 参考虽通过数值检查，仍有近间隔的不确定性。平均效应的单项区间未做同时覆盖校正。六项结论按 Holm 与一致性标准共同判定。未通过的比较不能解释为效应严格为零。

## 13. Reproducibility

- 基线 f804f3f9f1e81865c06bc237a6043545f848ed02。先导实现 7625e58cecf0b17afaf17695fff5959ead1bbbb9。**正式训练冻结 abe0ea51314037af43d11fa00d1c07c9432b6905**。分析与绘图 338207d4ab42d9dabdda213da6cb1ee421585c0d。所有正式回执来自同一冻结提交。
- [种子审计](../../../outputs/RAG-Net/Phase6/hierarchical_attribution/seed_audit.json) 未发现冲突。[回归](../../../outputs/RAG-Net/Phase6/hierarchical_attribution/regression.log) 63 项既有与 24 项新增均通过。[新增测试重跑](../../../outputs/RAG-Net/Phase6/hierarchical_attribution/new_tests.log) 24 项通过。[Gate A](../../../outputs/RAG-Net/Phase6/hierarchical_attribution/gate_a.json) 和[先导回执](../../../outputs/RAG-Net/Phase6/hierarchical_attribution/pilot/1400/run.json) 先于正式训练提交。
- 含先导共复核 4,340 个互异面板和 34,720 条互异历史，训练历史、未来、置换与预留参考随机根无跨组重用。逐项复算原始 U 标签与权重，训练阶段未读取测试参考。独立重建训练尺度、核验全部批次以及文件哈希的[记录](../../../outputs/RAG-Net/Phase6/hierarchical_attribution/verification.log)已保存。
- [独立复算](../../../outputs/RAG-Net/Phase6/hierarchical_attribution/crosscheck.json) 直接从测试嵌入和参考距离重建 7,200 条面板预测，主指标最大绝对误差 $1.11\times10^{-16}$。逐项用整数频数累计 $2^{30}$ 个符号组合的概率质量，六项双侧 p、Holm 校正、胜平负及配对区间均通过复核。
- [运行清单](../../../outputs/RAG-Net/Phase6/hierarchical_attribution/manifest.json) · [底层工件路径、字节数、SHA-256](../../../outputs/RAG-Net/Phase6/hierarchical_attribution/artifacts.csv) · [复现与恢复命令](REPRODUCE.md)。下列图件均可由正式 CSV 自动重建。[图 1](../../../outputs/RAG-Net/Phase6/hierarchical_attribution/figures/01_accuracy.pdf) · [图 2](../../../outputs/RAG-Net/Phase6/hierarchical_attribution/figures/02_hierarchy.pdf) · [图 3](../../../outputs/RAG-Net/Phase6/hierarchical_attribution/figures/03_variance.pdf) · [图 4](../../../outputs/RAG-Net/Phase6/hierarchical_attribution/figures/04_permutations.pdf) · [图 5](../../../outputs/RAG-Net/Phase6/hierarchical_attribution/figures/05_batches.pdf) · [图 6](../../../outputs/RAG-Net/Phase6/hierarchical_attribution/figures/06_mechanisms.pdf)。

## 14. Final Method Decision

**保留 U-Variance 作为辅助训练策略。** 当前足以在论文中报告其独立复验收益、严格层级置换对照与归因边界。精确三元组方差匹配不足以支撑核心方法创新。机制层级监督再分配是有证据的研究发现，尚待隔离批次归一化效应。

**Batch 2 建议。** 为每个预设 M/R 档保留六组配对对照及现有批次诊断。H0 与 H1 复验总收益，H2 检验预算是否改变精确匹配信号，H3 隔离锚点与跨面板置换边界，H4 和 H5 复验机制结构，H5 对 H0 约束一般重加权解释。如需确定资源优先级，H0、H1、H4、H5 是复验本轮两项支持结论的最低组合，缺少 H2、H3 时不能再完整回答前三个层级问题。预算间差异应提前规定交互检验和多重校正，不能凭两个预算的显著性标签不同推断交互。本轮未启动 Batch 2。
