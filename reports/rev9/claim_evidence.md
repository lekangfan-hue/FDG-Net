# REV9 主张与证据

当前状态 INCOMPLETE。几何判据固定，预测未完成时不下完整预测结论。与原 FAV 并列，不回写旧结论。

| 主张 | 判定 | 依据与边界 |
|---|---|---|
| 统计理论的有限采样现象 | PARTIALLY_SUPPORTED | R 从 4 到 8，同状态集的 6/6 库分歧下降。仅观察相对另一参考的稳定性。无库具有四个共同支持 R=32 的状态，不识别历史与未来误差的独立分量。见 budget.csv |
| 几何监督尺度不变 | SUPPORTED | I 最大梯度绝对差 1.39e-16，九库重训与原模型一致。F、SSGE_S5 同样通过。数学命题不需 p 值。见 scale_audit.csv |
| SIHG 的额外层次化收益 | NOT_SUPPORTED | I−SSGE_S5 可估计库均差 +0.631 pp，无校正后正向通过。PEMS03 负向。不显著不能证明等价 |
| 统计结构归纳偏置 | INCONCLUSIVE | I−G 可用均差 +0.036 pp，Weather 正向，ECL 负向。H−A 与 I−J 为探索性，见 comparisons.csv |
| 完整模型相对 A 的外部优势 | NOT_SUPPORTED | 6/9 库可估计，I−A 可用均差 +2.349 pp，ECL −8.333 pp，PEMS08 +11.667 pp。逐库区间和 36 项校正见 contrasts.csv，未达到预注册的改善标准 |
| 逐历史预测用途 | INCONCLUSIVE | 检索 ES、CRPS 方向不统一，见 local_aggregate.csv。不替代状态几何检验 |
| 全通道标准预测与迁移 | INCOMPLETE | 已完成 30/756 个预测拟合。预测比较为探索性。精确覆盖与区间见 forecast_by_horizon.csv、forecast_exploratory.csv |

| dataset | 4 | 8 |
| --- | --- | --- |
| ECL | 0.182 | 0.129 |
| ETTm1 | 0.184 | 0.130 |
| ETTm2 | 0.115 | 0.100 |
| PEMS03 | 0.049 | 0.028 |
| PEMS08 | 0.088 | 0.079 |
| Weather | 0.208 | 0.168 |

## 主要对比逐项区间与校正

| dataset | contrast | estimate_pp | low_pp | high_pp | holm | supported |
| --- | --- | --- | --- | --- | --- | --- |
| ETTh1 | I-A | NA | NA | NA | 1.000 | False |
| ETTh1 | I-H | NA | NA | NA | 1.000 | False |
| ETTh1 | I-G | NA | NA | NA | 1.000 | False |
| ETTh1 | I-SSGE_S5 | NA | NA | NA | 1.000 | False |
| ETTh2 | I-A | NA | NA | NA | 1.000 | False |
| ETTh2 | I-H | NA | NA | NA | 1.000 | False |
| ETTh2 | I-G | NA | NA | NA | 1.000 | False |
| ETTh2 | I-SSGE_S5 | NA | NA | NA | 1.000 | False |
| ETTm1 | I-A | -0.238 | -0.952 | 1.310 | 1.000 | False |
| ETTm1 | I-H | 0.357 | -0.476 | 1.071 | 1.000 | False |
| ETTm1 | I-G | -0.119 | -0.833 | 1.548 | 1.000 | False |
| ETTm1 | I-SSGE_S5 | 0.119 | -0.357 | 2.024 | 1.000 | False |
| ETTm2 | I-A | 5.000 | 0.000 | 6.667 | 1.000 | False |
| ETTm2 | I-H | 1.667 | 0.000 | 5.000 | 1.000 | False |
| ETTm2 | I-G | -1.667 | -3.333 | 3.333 | 1.000 | False |
| ETTm2 | I-SSGE_S5 | 1.667 | -3.333 | 5.000 | 1.000 | False |
| ECL | I-A | -8.333 | -11.667 | 6.667 | 1.000 | False |
| ECL | I-H | -1.667 | -3.333 | 3.333 | 1.000 | False |
| ECL | I-G | -8.333 | -10.000 | 6.667 | 1.000 | False |
| ECL | I-SSGE_S5 | 3.333 | -1.667 | 6.667 | 1.000 | False |
| Traffic | I-A | NA | NA | NA | 1.000 | False |
| Traffic | I-H | NA | NA | NA | 1.000 | False |
| Traffic | I-G | NA | NA | NA | 1.000 | False |
| Traffic | I-SSGE_S5 | NA | NA | NA | 1.000 | False |
| Weather | I-A | 4.667 | -1.333 | 8.000 | 1.000 | False |
| Weather | I-H | 0.000 | -2.000 | 2.000 | 1.000 | False |
| Weather | I-G | 6.000 | -2.000 | 8.667 | 1.000 | False |
| Weather | I-SSGE_S5 | 0.000 | -1.333 | 2.667 | 1.000 | False |
| PEMS03 | I-A | 1.333 | -0.667 | 6.667 | 1.000 | False |
| PEMS03 | I-H | 1.333 | -0.667 | 4.000 | 1.000 | False |
| PEMS03 | I-G | -0.667 | -2.667 | 1.333 | 1.000 | False |
| PEMS03 | I-SSGE_S5 | -1.333 | -1.333 | 1.333 | 1.000 | False |
| PEMS08 | I-A | 11.667 | 5.000 | 20.000 | 0.256 | False |
| PEMS08 | I-H | 3.333 | -1.667 | 13.333 | 1.000 | False |
| PEMS08 | I-G | 5.000 | 1.667 | 13.333 | 1.000 | False |
| PEMS08 | I-SSGE_S5 | 0.000 | -1.667 | 3.333 | 1.000 | False |

NA 是不可估计，校正使用 p=1。无库通过独立优势门槛的表述指本轮有限设计，不是零效应证明。
