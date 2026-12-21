# G2 | 训练监督单位变换

首个初始化同一参数和批次在双精度下求导，160 批检查系数。距离与间隔按 a 缩放，间隔方差按 a² 缩放。下表是跨库最大差，非不变量的变化不意味着性能下降。S5 与 SIHG 均使用面板二阶尺度，尺度不变性不专属于层次化。

| arm | scale | loss_diff | gradient_abs | gradient_relative | weights_abs | mass_abs |
| --- | --- | --- | --- | --- | --- | --- |
| A | base | 0 | 0 | 0 | 0 | 0 |
| A | cycle | 0 | 0 | 0 | 0 | 0 |
| A | random | 0 | 0 | 0 | 0 | 0 |
| A | uniform | 0 | 0 | 0 | 0 | 0 |
| A | wide | 0 | 0 | 0 | 0 | 0 |
| B | base | 0 | 0 | 0 | 0 | 0 |
| B | cycle | 0.05768 | 0.03255 | 0.8339 | 0.002035 | 0.289 |
| B | random | 0.05355 | 0.0546 | 1.095 | 0.001987 | 0.2907 |
| B | uniform | 1.11e-16 | 5.551e-17 | 7.229e-16 | 6.505e-19 | 5.551e-17 |
| B | wide | 0.05991 | 0.03344 | 0.8673 | 0.002267 | 0.315 |
| E | base | 0 | 0 | 0 | 0 | 0 |
| E | cycle | 0.048 | 0.03109 | 0.5436 | 0.00172 | 0.289 |
| E | random | 0.05067 | 0.05343 | 1.154 | 0.00173 | 0.2907 |
| E | uniform | 1.11e-16 | 3.469e-17 | 5.663e-16 | 5.421e-19 | 1.11e-16 |
| E | wide | 0.04939 | 0.03186 | 0.5604 | 0.001875 | 0.315 |
| F | base | 0 | 0 | 0 | 0 | 0 |
| F | cycle | 1.665e-16 | 8.327e-17 | 6.647e-16 | 6.505e-19 | 5.551e-17 |
| F | random | 1.665e-16 | 8.327e-17 | 6.442e-16 | 6.505e-19 | 8.327e-17 |
| F | uniform | 1.11e-16 | 8.327e-17 | 5.961e-16 | 6.505e-19 | 5.551e-17 |
| F | wide | 1.665e-16 | 8.327e-17 | 6.855e-16 | 6.505e-19 | 5.551e-17 |
| G | base | 0 | 0 | 0 | 0 | 0 |
| G | cycle | 1.11e-16 | 8.327e-17 | 5.359e-16 | 4.337e-19 | 1.11e-16 |
| G | random | 5.551e-17 | 8.327e-17 | 5.202e-16 | 4.337e-19 | 1.249e-16 |
| G | uniform | 1.11e-16 | 8.327e-17 | 8.084e-16 | 4.337e-19 | 1.388e-16 |
| G | wide | 5.551e-17 | 1.11e-16 | 5.484e-16 | 4.337e-19 | 1.11e-16 |
| I | base | 0 | 0 | 0 | 0 | 0 |
| I | cycle | 2.22e-16 | 5.551e-17 | 3.422e-16 | 4.337e-19 | 1.11e-16 |
| I | random | 2.22e-16 | 1.388e-16 | 3.235e-16 | 4.337e-19 | 1.249e-16 |
| I | uniform | 2.22e-16 | 6.939e-17 | 3.951e-16 | 4.337e-19 | 1.388e-16 |
| I | wide | 2.22e-16 | 6.939e-17 | 3.619e-16 | 4.337e-19 | 1.11e-16 |
| SSGE_S5 | base | 0 | 0 | 0 | 0 | 0 |
| SSGE_S5 | cycle | 1.11e-16 | 8.327e-17 | 4.709e-16 | 6.505e-19 | 5.551e-17 |
| SSGE_S5 | random | 1.11e-16 | 1.11e-16 | 4.226e-16 | 6.505e-19 | 8.327e-17 |
| SSGE_S5 | uniform | 1.11e-16 | 6.939e-17 | 4.338e-16 | 6.505e-19 | 5.551e-17 |
| SSGE_S5 | wide | 2.22e-16 | 8.327e-17 | 4.269e-16 | 6.505e-19 | 5.551e-17 |

随机对数尺度重训按初始化 126001 与原配置配对。缺失 RGA 表示独立参考不足，仍检查末态与表示距离。前后差异只作确定性与路径核验。

| dataset | arm | original | rescaled | same_state | weights_match | max_distance |
| --- | --- | --- | --- | --- | --- | --- |
| Traffic | G | NA | NA | True | False | 0.000 |
| Traffic | F | NA | NA | True | False | 0.000 |
| Traffic | I | NA | NA | True | False | 0.000 |
| Traffic | B | NA | NA | False | False | 0.397 |
| ETTm2 | G | 1.000 | 1.000 | True | False | 0.000 |
| ETTm2 | F | 0.917 | 0.917 | True | False | 0.000 |
| ETTm2 | I | 1.000 | 1.000 | True | False | 0.000 |
| ETTm2 | B | 0.917 | 0.917 | False | False | 0.316 |
| PEMS08 | G | 0.833 | 0.833 | True | False | 0.000 |
| PEMS08 | F | 0.833 | 0.833 | True | False | 0.000 |
| PEMS08 | I | 0.833 | 0.833 | True | False | 0.000 |
| PEMS08 | B | 0.750 | 0.833 | False | False | 0.603 |
| ECL | G | 0.833 | 0.833 | True | False | 0.000 |
| ECL | F | 0.917 | 0.917 | True | False | 0.000 |
| ECL | I | 0.667 | 0.667 | True | False | 0.000 |
| ECL | B | 0.917 | 1.000 | False | False | 0.387 |
| PEMS03 | G | 1.000 | 1.000 | True | False | 0.000 |
| PEMS03 | F | 0.967 | 0.967 | True | False | 0.000 |
| PEMS03 | I | 0.967 | 0.967 | True | False | 0.000 |
| PEMS03 | B | 0.867 | 0.933 | False | False | 0.509 |
| ETTh2 | G | NA | NA | True | False | 0.000 |
| ETTh2 | F | NA | NA | True | False | 0.000 |
| ETTh2 | I | NA | NA | True | False | 0.000 |
| ETTh2 | B | NA | NA | False | False | 0.551 |
| ETTm1 | G | 0.786 | 0.786 | True | False | 0.000 |
| ETTm1 | F | 0.792 | 0.792 | True | False | 0.000 |
| ETTm1 | I | 0.798 | 0.798 | True | False | 0.000 |
| ETTm1 | B | 0.774 | 0.792 | False | False | 0.337 |
| Weather | G | 0.767 | 0.767 | True | False | 0.000 |
| Weather | F | 0.700 | 0.700 | True | False | 0.000 |
| Weather | I | 0.800 | 0.800 | True | False | 0.000 |
| Weather | B | 0.733 | 0.800 | False | False | 0.808 |
| ETTh1 | G | NA | NA | True | False | 0.000 |
| ETTh1 | F | NA | NA | True | False | 0.000 |
| ETTh1 | I | NA | NA | True | False | 0.000 |
| ETTh1 | B | NA | NA | False | False | 0.513 |

| dataset | tag | seconds | B | C | R | zero_scale | zero_median | invalid |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Traffic | mid | 2.750 | 24 | 5 | 32 | 0 | False | 0 |
| Traffic | main | 2.789 | 24 | 5 | 32 | 0 | False | 0 |
| ETTm2 | main | 5.518 | 24 | 5 | 32 | 0 | False | 0 |
| PEMS08 | mid | 2.665 | 24 | 5 | 32 | 0 | False | 0 |
| PEMS08 | main | 2.693 | 24 | 5 | 32 | 0 | False | 0 |
| ECL | mid | 3.273 | 24 | 5 | 32 | 0 | False | 0 |
| ECL | main | 3.130 | 24 | 5 | 32 | 0 | False | 0 |
| PEMS03 | mid | 3.044 | 24 | 5 | 32 | 0 | False | 0 |
| PEMS03 | main | 3.098 | 24 | 5 | 32 | 0 | False | 0 |
| ETTh2 | main | 2.730 | 24 | 5 | 32 | 0 | False | 0 |
| ETTm1 | main | 5.380 | 24 | 5 | 32 | 0 | False | 0 |
| Weather | main | 4.551 | 24 | 5 | 32 | 0 | False | 0 |
| ETTh1 | main | 3.003 | 24 | 5 | 32 | 0 | False | 0 |
