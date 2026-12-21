# G 轨道 | 时间外观测几何

目标为条件于历史状态的未来分布几何。每库独立训练。每状态 Query、RefA、RefB 均需 8 窗。少于 4 个状态时不估计 RGA。观测分离不等于统计独立。稳定参考 6/9，可计算 6/9，可确认 6/9。K 表示每库合格状态数，覆盖为所有角色总窗口中属于合格状态的比例。

| dataset | K | coverage | min_blocks | cycles | agreement | rho | nbr1 | negative | stable | reason | bootstrap_valid |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| ETTh1 | 2 | 0.465 | 6 | 9 | NA | NA | NA | NA | False | K<4 | NA |
| ETTh2 | 2 | 0.797 | 5 | 9 | NA | NA | NA | NA | False | K<4 | NA |
| ETTm1 | 8 | 1.000 | 5 | 36 | 0.935 | 0.955 | 0.750 | 0.000 | True | pass | 0.982 |
| ETTm2 | 4 | 0.966 | 5 | 36 | 0.917 | 0.943 | 0.750 | 0.000 | True | pass | 0.974 |
| ECL | 4 | 0.939 | 3 | 13 | 0.917 | 0.943 | 0.750 | 0.000 | True | pass | 0.901 |
| Traffic | 2 | 0.621 | 8 | 9 | NA | NA | NA | NA | False | K<4 | NA |
| Weather | 5 | 0.948 | 4 | 27 | 0.900 | 0.952 | 0.800 | 0.000 | True | pass | 0.978 |
| PEMS03 | 5 | 0.786 | 6 | 13 | 0.967 | 0.976 | 1.000 | 0.000 | True | pass | 0.999 |
| PEMS08 | 4 | 0.749 | 6 | 9 | 0.917 | 0.943 | 1.000 | 0.000 | True | pass | 1.000 |

## 五次配对初始化均值

RGA 以 0–1 表示，Raw 和 Stats 是确定性距离，无额外初始化。矩阵使用相同状态顺序，观测未来为有符号平方 Energy，预测为历史嵌入均值欧氏距离。负 U 保留。

| dataset | A | B | E | F | G | H | I | J | K | Raw | SSGE_S5 | Stats |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| ETTh1 | NA | NA | NA | NA | NA | NA | NA | NA | NA | NA | NA | NA |
| ETTh2 | NA | NA | NA | NA | NA | NA | NA | NA | NA | NA | NA | NA |
| ETTm1 | 0.799 | 0.783 | 0.801 | 0.795 | 0.798 | 0.793 | 0.796 | 0.788 | 0.601 | 0.845 | 0.795 | 0.649 |
| ETTm2 | 0.917 | 0.917 | 0.917 | 0.933 | 0.983 | 0.950 | 0.967 | 0.967 | 1.000 | 1.000 | 0.950 | 1.000 |
| ECL | 0.850 | 0.867 | 0.867 | 0.850 | 0.850 | 0.783 | 0.767 | 0.817 | 0.617 | 0.917 | 0.733 | 0.417 |
| Traffic | NA | NA | NA | NA | NA | NA | NA | NA | NA | NA | NA | NA |
| Weather | 0.733 | 0.727 | 0.740 | 0.707 | 0.720 | 0.780 | 0.780 | 0.773 | 0.633 | 0.867 | 0.780 | 0.667 |
| PEMS03 | 0.953 | 0.887 | 0.920 | 0.967 | 0.973 | 0.953 | 0.967 | 0.960 | 0.973 | 0.933 | 0.980 | 0.900 |
| PEMS08 | 0.733 | 0.683 | 0.683 | 0.783 | 0.800 | 0.817 | 0.850 | 0.833 | 0.917 | 1.000 | 0.850 | 1.000 |

## 四项主比较

效应和区间使用百分点。每项逐库移动块区间条件于已训练模型。confirm 表示满足确认性前提。无效项原始 p 记 NA，在 36 项校正族中按 1 处理。supported 要求至少 +1 pp 且调整 p<.05。

| dataset | contrast | estimate_pp | low_pp | high_pp | valid | confirm | p | holm | supported |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| ETTh1 | I-A | NA | NA | NA | NA | False | NA | 1.000 | False |
| ETTh1 | I-H | NA | NA | NA | NA | False | NA | 1.000 | False |
| ETTh1 | I-G | NA | NA | NA | NA | False | NA | 1.000 | False |
| ETTh1 | I-SSGE_S5 | NA | NA | NA | NA | False | NA | 1.000 | False |
| ETTh2 | I-A | NA | NA | NA | NA | False | NA | 1.000 | False |
| ETTh2 | I-H | NA | NA | NA | NA | False | NA | 1.000 | False |
| ETTh2 | I-G | NA | NA | NA | NA | False | NA | 1.000 | False |
| ETTh2 | I-SSGE_S5 | NA | NA | NA | NA | False | NA | 1.000 | False |
| ETTm1 | I-A | -0.238 | -0.952 | 1.310 | 0.982 | True | 0.777 | 1.000 | False |
| ETTm1 | I-H | 0.357 | -0.476 | 1.071 | 0.982 | True | 0.429 | 1.000 | False |
| ETTm1 | I-G | -0.119 | -0.833 | 1.548 | 0.982 | True | 0.926 | 1.000 | False |
| ETTm1 | I-SSGE_S5 | 0.119 | -0.357 | 2.024 | 0.982 | True | 0.945 | 1.000 | False |
| ETTm2 | I-A | 5.000 | 0.000 | 6.667 | 0.974 | True | 0.112 | 1.000 | False |
| ETTm2 | I-H | 1.667 | 0.000 | 5.000 | 0.974 | True | 0.764 | 1.000 | False |
| ETTm2 | I-G | -1.667 | -3.333 | 3.333 | 0.974 | True | 0.594 | 1.000 | False |
| ETTm2 | I-SSGE_S5 | 1.667 | -3.333 | 5.000 | 0.974 | True | 0.669 | 1.000 | False |
| ECL | I-A | -8.333 | -11.667 | 6.667 | 0.901 | True | 0.224 | 1.000 | False |
| ECL | I-H | -1.667 | -3.333 | 3.333 | 0.901 | True | 0.699 | 1.000 | False |
| ECL | I-G | -8.333 | -10.000 | 6.667 | 0.901 | True | 0.310 | 1.000 | False |
| ECL | I-SSGE_S5 | 3.333 | -1.667 | 6.667 | 0.901 | True | 0.427 | 1.000 | False |
| Traffic | I-A | NA | NA | NA | NA | False | NA | 1.000 | False |
| Traffic | I-H | NA | NA | NA | NA | False | NA | 1.000 | False |
| Traffic | I-G | NA | NA | NA | NA | False | NA | 1.000 | False |
| Traffic | I-SSGE_S5 | NA | NA | NA | NA | False | NA | 1.000 | False |
| Weather | I-A | 4.667 | -1.333 | 8.000 | 0.978 | True | 0.133 | 1.000 | False |
| Weather | I-H | 0.000 | -2.000 | 2.000 | 0.978 | True | 1.000 | 1.000 | False |
| Weather | I-G | 6.000 | -2.000 | 8.667 | 0.978 | True | 0.126 | 1.000 | False |
| Weather | I-SSGE_S5 | 0.000 | -1.333 | 2.667 | 0.978 | True | 1.000 | 1.000 | False |
| PEMS03 | I-A | 1.333 | -0.667 | 6.667 | 0.999 | True | 0.561 | 1.000 | False |
| PEMS03 | I-H | 1.333 | -0.667 | 4.000 | 0.999 | True | 0.351 | 1.000 | False |
| PEMS03 | I-G | -0.667 | -2.667 | 1.333 | 0.999 | True | 0.789 | 1.000 | False |
| PEMS03 | I-SSGE_S5 | -1.333 | -1.333 | 1.333 | 0.999 | True | 0.781 | 1.000 | False |
| PEMS08 | I-A | 11.667 | 5.000 | 20.000 | 1.000 | True | 0.007 | 0.256 | False |
| PEMS08 | I-H | 3.333 | -1.667 | 13.333 | 1.000 | True | 0.572 | 1.000 | False |
| PEMS08 | I-G | 5.000 | 1.667 | 13.333 | 1.000 | True | 0.137 | 1.000 | False |
| PEMS08 | I-SSGE_S5 | 0.000 | -1.667 | 3.333 | 1.000 | True | 1.000 | 1.000 | False |

## 按库及类别描述性聚合

| contrast | group | available | planned | datasets | confirmable | supported | pp |
| --- | --- | --- | --- | --- | --- | --- | --- |
| I-A | all9 | 6 | 9 | 6 | 6 | 0 | 2.349 |
| I-A | new6 | 4 | 6 | 4 | 4 | 0 | 4.440 |
| I-A | old3 | 2 | 3 | 2 | 2 | 0 | -1.833 |
| I-A | classes | 4 | 5 | 6 | 6 | 0 | 1.304 |
| I-G | all9 | 6 | 9 | 6 | 6 | 0 | 0.036 |
| I-G | new6 | 4 | 6 | 4 | 4 | 0 | 0.637 |
| I-G | old3 | 2 | 3 | 2 | 2 | 0 | -1.167 |
| I-G | classes | 4 | 5 | 6 | 6 | 0 | -0.265 |
| I-H | all9 | 6 | 9 | 6 | 6 | 0 | 0.837 |
| I-H | new6 | 4 | 6 | 4 | 4 | 0 | 1.673 |
| I-H | old3 | 2 | 3 | 2 | 2 | 0 | -0.833 |
| I-H | classes | 4 | 5 | 6 | 6 | 0 | 0.420 |
| I-SSGE_S5 | all9 | 6 | 9 | 6 | 6 | 0 | 0.631 |
| I-SSGE_S5 | new6 | 4 | 6 | 4 | 4 | 0 | 0.113 |
| I-SSGE_S5 | old3 | 2 | 3 | 2 | 2 | 0 | 1.667 |
| I-SSGE_S5 | classes | 4 | 5 | 6 | 6 | 0 | 0.890 |

只有可计算的库进入均值。类别内先平均各库，再对有值的类别等权。若缺类不能声称覆盖五类。旧库与新库分别报告。

## G1 有限未来子样本

每侧 200 次无放回子抽样，另一侧完整估计作参照并交换方向。q0 到 q3 按对侧参考绝对间隔由小到大分层，分歧越低越好。共同状态交集按最大预算 32 固定，若不支持则直接留空。样本数变化也会改变逐档的状态组成。不能把此结果解释为真实 M/R 方差分离。

| dataset | R | K | coverage | status | disagreement | mae | q0 | q3 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| ECL | 4 | 4 | 0.939 | OK | 0.182 | 0.170 | 0.407 | NA |
| ECL | 8 | 4 | 0.939 | OK | 0.129 | 0.107 | 0.370 | NA |
| ETTm1 | 4 | 8 | 1.000 | OK | 0.184 | 0.413 | 0.340 | 0.046 |
| ETTm1 | 8 | 8 | 1.000 | OK | 0.130 | 0.314 | 0.285 | 0.018 |
| ETTm1 | 16 | 7 | 0.967 | OK | 0.076 | 0.260 | 0.211 | 0.006 |
| ETTm2 | 4 | 4 | 0.966 | OK | 0.115 | 0.278 | 0.261 | NA |
| ETTm2 | 8 | 4 | 0.966 | OK | 0.100 | 0.200 | 0.269 | NA |
| PEMS03 | 4 | 5 | 0.786 | OK | 0.049 | 0.198 | 0.137 | 0.000 |
| PEMS03 | 8 | 5 | 0.786 | OK | 0.028 | 0.137 | 0.086 | 0.000 |
| PEMS08 | 4 | 4 | 0.749 | OK | 0.088 | 0.217 | 0.141 | NA |
| PEMS08 | 8 | 4 | 0.749 | OK | 0.079 | 0.192 | 0.130 | NA |
| Weather | 4 | 5 | 0.948 | OK | 0.208 | 0.194 | 0.354 | 0.073 |
| Weather | 8 | 5 | 0.948 | OK | 0.168 | 0.150 | 0.304 | 0.039 |
| Weather | 16 | 5 | 0.948 | OK | 0.141 | 0.129 | 0.265 | 0.024 |
| ETTh1 | 4 | 2 | NA | NA | NA | NA | NA | NA |
| ETTh1 | 8 | 2 | NA | NA | NA | NA | NA | NA |
| ETTh1 | 16 | 2 | NA | NA | NA | NA | NA | NA |
| ETTh1 | 32 | 2 | NA | NA | NA | NA | NA | NA |
| ETTh2 | 4 | 2 | NA | NA | NA | NA | NA | NA |
| ETTh2 | 8 | 2 | NA | NA | NA | NA | NA | NA |
| ETTh2 | 16 | 2 | NA | NA | NA | NA | NA | NA |
| ETTh2 | 32 | 2 | NA | NA | NA | NA | NA | NA |
| Traffic | 4 | 2 | NA | NA | NA | NA | NA | NA |
| Traffic | 8 | 2 | NA | NA | NA | NA | NA | NA |
| Traffic | 16 | 2 | NA | NA | NA | NA | NA | NA |
| Traffic | 32 | 2 | NA | NA | NA | NA | NA | NA |

## G3 组件与 G4 敏感性

| dataset | G-A | G-E | G-F | H-A | I-J | I-K | interaction |
| --- | --- | --- | --- | --- | --- | --- | --- |
| ECL | 0.000 | -0.017 | 0.000 | -0.067 | -0.050 | 0.150 | -0.017 |
| ETTm1 | -0.001 | -0.004 | 0.002 | -0.006 | 0.008 | 0.195 | 0.005 |
| ETTm2 | 0.067 | 0.067 | 0.050 | 0.033 | 0.000 | -0.033 | -0.050 |
| PEMS03 | 0.020 | 0.053 | 0.007 | 0.000 | 0.007 | -0.007 | -0.007 |
| PEMS08 | 0.067 | 0.117 | 0.017 | 0.083 | 0.017 | -0.067 | -0.033 |
| Weather | -0.013 | -0.020 | 0.013 | 0.047 | 0.007 | 0.147 | 0.013 |

| dataset | tag | design | K | coverage | agreement | rho | reason |
| --- | --- | --- | --- | --- | --- | --- | --- |
| ECL | main | km8 | 4 | 0.939 | 0.917 | 0.943 | pass |
| ECL | main | pc8 | 6 | 0.942 | 0.850 | 0.957 | pass |
| ECL | main | km16 | 4 | 0.939 | 1.000 | 1.000 | blocks |
| ECL | mid | km8 | 3 | 0.951 | NA | NA | K<4 |
| ETTh1 | main | km8 | 2 | 0.465 | NA | NA | K<4 |
| ETTh1 | main | pc8 | 1 | 0.355 | NA | NA | K<4 |
| ETTh1 | main | km16 | 2 | 0.465 | NA | NA | K<4 |
| ETTh2 | main | km8 | 2 | 0.797 | NA | NA | K<4 |
| ETTh2 | main | pc8 | 1 | 0.885 | NA | NA | K<4 |
| ETTh2 | main | km16 | 2 | 0.797 | NA | NA | K<4 |
| ETTm1 | main | km8 | 8 | 1.000 | 0.935 | 0.955 | pass |
| ETTm1 | main | pc8 | 8 | 1.000 | 0.940 | 0.970 | pass |
| ETTm1 | main | km16 | 7 | 0.967 | 0.905 | 0.936 | pass |
| ETTm2 | main | km8 | 4 | 0.966 | 0.917 | 0.943 | pass |
| ETTm2 | main | pc8 | 3 | 0.944 | NA | NA | K<4 |
| ETTm2 | main | km16 | 4 | 0.966 | 0.917 | 0.943 | pass |
| PEMS03 | main | km8 | 5 | 0.786 | 0.967 | 0.976 | pass |
| PEMS03 | main | pc8 | 7 | 0.869 | 0.895 | 0.934 | pass |
| PEMS03 | main | km16 | 6 | 0.893 | 0.983 | 0.996 | pass |
| PEMS03 | mid | km8 | 6 | 0.899 | 1.000 | 0.989 | pass |
| PEMS08 | main | km8 | 4 | 0.749 | 0.917 | 0.943 | pass |
| PEMS08 | main | pc8 | 3 | 0.493 | NA | NA | K<4 |
| PEMS08 | main | km16 | 3 | 0.623 | NA | NA | K<4 |
| PEMS08 | mid | km8 | 4 | 0.735 | 1.000 | 1.000 | blocks |
| Traffic | main | km8 | 2 | 0.621 | NA | NA | K<4 |
| Traffic | main | pc8 | 2 | 0.489 | NA | NA | K<4 |
| Traffic | main | km16 | 3 | 0.731 | NA | NA | K<4 |
| Traffic | mid | km8 | 3 | 0.721 | NA | NA | K<4 |
| Weather | main | km8 | 5 | 0.948 | 0.900 | 0.952 | pass |
| Weather | main | pc8 | 7 | 0.960 | 0.962 | 0.964 | pass |
| Weather | main | km16 | 5 | 0.948 | 0.800 | 0.842 | pass |

| dataset | tag | design | contrast | estimate | low | high |
| --- | --- | --- | --- | --- | --- | --- |
| ECL | main | km8 | I-A | -0.083 | -0.117 | 0.067 |
| ECL | main | km8 | I-H | -0.017 | -0.033 | 0.033 |
| ECL | main | pc8 | I-A | -0.007 | NA | NA |
| ECL | main | pc8 | I-H | -0.007 | NA | NA |
| ECL | main | km16 | I-A | -0.050 | NA | NA |
| ECL | main | km16 | I-H | 0.017 | NA | NA |
| ETTm1 | main | km8 | I-A | -0.002 | -0.010 | 0.013 |
| ETTm1 | main | km8 | I-H | 0.004 | -0.005 | 0.011 |
| ETTm1 | main | pc8 | I-A | 0.008 | NA | NA |
| ETTm1 | main | pc8 | I-H | -0.000 | NA | NA |
| ETTm1 | main | km16 | I-A | 0.004 | -0.010 | 0.011 |
| ETTm1 | main | km16 | I-H | 0.011 | -0.002 | 0.015 |
| ETTm2 | main | km8 | I-A | 0.050 | 0.000 | 0.067 |
| ETTm2 | main | km8 | I-H | 0.017 | 0.000 | 0.050 |
| ETTm2 | main | km16 | I-A | 0.033 | NA | NA |
| ETTm2 | main | km16 | I-H | 0.033 | NA | NA |
| PEMS03 | main | km8 | I-A | 0.013 | -0.007 | 0.067 |
| PEMS03 | main | km8 | I-H | 0.013 | -0.007 | 0.040 |
| PEMS03 | main | pc8 | I-A | 0.027 | NA | NA |
| PEMS03 | main | pc8 | I-H | 0.019 | NA | NA |
| PEMS03 | main | km16 | I-A | 0.020 | NA | NA |
| PEMS03 | main | km16 | I-H | 0.010 | NA | NA |
| PEMS03 | mid | km8 | I-A | 0.010 | NA | NA |
| PEMS03 | mid | km8 | I-H | 0.010 | NA | NA |
| PEMS08 | main | km8 | I-A | 0.117 | 0.050 | 0.200 |
| PEMS08 | main | km8 | I-H | 0.033 | -0.017 | 0.133 |
| PEMS08 | mid | km8 | I-A | 0.017 | NA | NA |
| PEMS08 | mid | km8 | I-H | -0.017 | NA | NA |
| Weather | main | km8 | I-A | 0.047 | -0.013 | 0.080 |
| Weather | main | km8 | I-H | 0.000 | -0.020 | 0.020 |
| Weather | main | pc8 | I-A | -0.006 | NA | NA |
| Weather | main | pc8 | I-H | -0.002 | NA | NA |
| Weather | main | km16 | I-A | 0.027 | -0.020 | 0.087 |
| Weather | main | km16 | I-H | -0.000 | -0.020 | 0.020 |

## 逐历史检索

固定库的 32 个近邻未来互不重叠。ES 和边际 CRPS 越低越好。差值按 I 减对照计算。不用于代替几何主检验。

| dataset | arm | es | crps | es_vs_Raw | crps_vs_Raw | es_vs_A | crps_vs_A | es_vs_H | crps_vs_H |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| ECL | I | 1.919 | 0.226 | -0.032 | -0.003 | -0.007 | -0.001 | -0.006 | -0.001 |
| ETTh1 | I | 5.073 | 0.699 | -0.552 | -0.095 | 0.051 | 0.008 | -0.003 | -0.000 |
| ETTh2 | I | 3.065 | 0.442 | -0.117 | -0.028 | 0.070 | 0.011 | 0.007 | 0.003 |
| ETTm1 | I | 2.682 | 0.389 | -0.298 | -0.048 | -0.003 | 0.002 | -0.006 | -0.001 |
| ETTm2 | I | 2.669 | 0.372 | 0.194 | 0.014 | -0.044 | -0.001 | 0.004 | 0.001 |
| PEMS03 | I | 0.831 | 0.123 | -0.025 | -0.005 | 0.004 | 0.001 | 0.000 | 0.000 |
| PEMS08 | I | 1.140 | 0.163 | 0.044 | 0.006 | 0.009 | 0.001 | -0.001 | -0.000 |
| Traffic | I | 2.711 | 0.296 | 0.234 | 0.037 | -0.000 | 0.003 | -0.003 | -0.001 |
| Weather | I | 2.449 | 0.351 | 0.145 | 0.014 | -0.135 | -0.016 | -0.023 | -0.002 |

逐窗口邻居与得分在协议目录 G/库/main/local.csv。分位组交叉评价和计数见 margin.csv。模型逐种子分数含两个单侧参考、Spearman、Recall、遗憾，见 geometry_by_seed.csv。参考状态比例、漂移和相邻块交界同状态率见 reference_quality.csv。
