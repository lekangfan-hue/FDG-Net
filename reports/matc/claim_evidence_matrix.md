# MATC 论文主张与证据矩阵

[理论命题](matc_theoretical_analysis.md)对应下列编号。[预案](matc_protocol.md)在 d3176d5 冻结。以下 pp 为百分点，p 为各族 Holm 值。确认阶段及其 [6 项共同校正](../../results/matc/confirmation_primary_stats.csv)只涵盖指定比较。完整对照与动态诊断均属 1501–1530 的后续分析。各结果表保留原始 p、配对标准差、标准化差与改善次数。

| 论文主张 | 数学依据与实施 | 实验与证据 | 判定边界 |
|---|---|---|---|
| 正比例变换保序，方差依尺度平方变换 | 命题 1，固定标签来自均值间隔。[变换](../../experiments/matc/scale.py) | MATC-1 [旧组](../../results/matc/followup_invariants.csv)和[新组](../../results/matc/confirmation_invariants.csv)逐项核验 | 数学恒等式，无显著性检验。只覆盖每个排序内部共享的尺度 |
| 原生权重具有全局尺度不变性，但异质缩放可改变训练收益 | 命题 1，赔率比消去训练中位数 | [MATC-1](matc1_scale_invariance_report.md)全局权重不变。S0−S2 +2.714、S0−S3 −.944 pp，[两项 p=7.45e−9](../../results/matc/followup_scale_stats.csv) | 识别指定尺度干预的影响，不能由此确定唯一最佳尺度 |
| 方差相对训练距离尺度定标后仍可优于等权 | 命题 2，均方根同次齐性。[S4/S5 实现](../../experiments/matc/scale.py) | MATC-1 后续分析 +1.507、+1.317 pp，28、29 次正向。见[独立确认](../../results/matc/confirmation_primary_pairs.csv) | S4 需训练机制标签，S5 需面板。两项均未检验优于原生或组均值方案 |
| 有限标签错误并非组间权重收益的必要条件 | 命题 4，在同一参考方向下只改变组份额。[交叉设计](../../experiments/matc/train.py) | [MATC-2](matc2_oracle_factorial_report.md) D−C +1.658 pp，30/30。[训练及测试稳定](../../results/matc/followup_factorial_masked_stabletest_stats.csv) +1.864 pp，均 p=9.31e−9 | 仅对所用参考，保留模拟和 MC 误差。不能推广到无任何统计误差 |
| 组内原生权重具有额外价值 | 命题 3 保留组份额，改变组内相对权重 | MATC-2 [E−D +.035 pp，p=.704](../../results/matc/followup_factorial_stats.csv)，交互 p=.345。反向分配 D−F +3.511 pp | 额外价值未成立。无等效结论，未检验完全静态组权重表 |
| 原生加权通过减少梯度冲突泛化 | 命题 3 检查十个组对、六个训练时点。[梯度测量](../../experiments/matc/dynamics.py) | MATC-3 [负对比例平均 +2.472 pp，p=.00841](../../results/matc/followup_dynamic_stats.csv)，20/30 上升 | 不支持减少冲突。反方向也未达 24/30，不能断言普遍增加。固定批局部方向不等于因果中介 |
| GMM 二次型与现有 Oracle 一致 | 命题 5，[独立积分](../../experiments/matc/gmm.py)，后验与组分权重分开计算 | MATC-3 [旧面板](../../results/matc/g0_1501.csv)与[新面板](../../results/matc/g0_1601.csv)共 1740 面板，方向差为零 | G0 为特权参考，只适用于共享组分及相同工况。共同生成器偏差不能排除 |
| 现有编码器对 GMM 泛化受限 | 命题 5，历史的 AR 二阶充分统计量。[G1 控制](../../experiments/matc/train.py) | [MATC-3](matc3_learnability_report.md) G1−G2 +25.972 pp，30/30，p=7.45e−9。G2 训练 89.89%、测试 53.39% | 统计特征具有预测信息，G1 使用 Oracle 标签、改变输入和模型，仅第一阶段运行 |
| 移除共享训练可以充分解决 GMM 失败 | G2 与 G3 逐步曝光匹配，[排程核验](../../experiments/matc/check.py) | [G2−G3 +3.517 pp，p=.000628](../../results/matc/followup_gmm_stats.csv)，21/30。对照[第二阶段](../../results/matc/confirmation_primary_stats.csv) | 仅能检验平均干扰。没有恢复到统计特征对照水平，单独训练五类还需五倍参数 |
| 原生风险可靠、逐项纠错、跨世界稳定及真实预测优势 | [FSV 证据链](../fsv/claim_evidence_matrix.md) | [FSV 总报告](../fsv/final_scientific_report.md)的负结果全部保留 | 本轮没有新的校准、噪声世界或下游实验，不能借 MATC 结果逆转旧判断 |
| 可追溯性与独立复算 | [复现指南](REPRODUCE.md)，[原始索引](../../results/matc/artifacts.csv) | [旧组复核](../../results/matc/followup_audit.json)、[新组复核](../../results/matc/confirmation_audit.json)、[更新及梯度](../../results/matc/gradient_checks.csv)、[34 个测试](../../results/matc/log/final_tests.log) | 计算核验不构成新的独立样本。首次无效 GMM 汇总另行归档 |

## 确认结果

对应 [独立重复检验表](../../results/matc/confirmation_primary_stats.csv)，S0−S2 为 +2.932 pp，S0−S3 为 −.891 pp，S4−S6 为 +1.571 pp，S5−S6 为 +1.598 pp，D−C 为 +1.815 pp。五项 Holm p 均为 1.12e−8，按均值方向分别为 30、29、30、30、30 次同向。G2−G3 为 +3.036 pp，25 次同向，Holm p=3.47e−6。六项均达到实际意义门槛，具体区间见[总报告](matc_final_report.md)。
