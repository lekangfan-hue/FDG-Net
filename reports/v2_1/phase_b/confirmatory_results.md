# Phase B — 10-Seed Confirmatory Experiment Report (Temporal & Coupling)

- **Seeds**: `[42, 102, 202, 302, 402, 502, 602, 702, 802, 902]` (`10` independent seeds, `80` independent test Condition Groups per configuration)
- **Oracle MC Configuration**: Upgraded per Gate A (`MC-A=64, MC-B=64, MC-C=64`, exact LSA; isolated from V2 `MC-A=32` Pilot)
- **Statistical Inference**: Exact Pooled Within-Condition Spearman with 2-level Hierarchical Bootstrap (`Seed -> Condition Group`, `2,000` reps), group-level paired sign-flip tests (`10,000` permutations), and Holm-Bonferroni correction.

## 1. Confirmatory Summary Table (10 Seeds)

| Mechanism | Mode | Method | Ablation | Global ρ | Pooled Within-C ρ [95% Hier. CI] | Within-C P@3 | Within-C Local $W_1@3$ [MC-B] |
|---|---|---|---|---:|---:|---:|---:|
| temporal | history_only | `fdar_dgce` | `full` | 0.4622 | 0.4214 [0.3340, 0.4988] | 0.4427 | 1.1896 (Ora 1.1723) |
| temporal | history_only | `fdar_dgce` | `drop_condition` | 0.4268 | 0.4194 [0.3256, 0.4890] | 0.4382 | 1.1905 (Ora 1.1723) |
| temporal | history_only | `fdar_dgce` | `drop_history` | 0.0037 | NA (deg) | 0.2727 | 1.2160 (Ora 1.1723) |
| temporal | history_only | `fdar_dgce` | `shuffle_history` | 0.0430 | -0.0513 [-0.1383, 0.0545] | 0.2934 | 1.2141 (Ora 1.1723) |
| temporal | history_only | `fdar_dgce` | `shuffle_time` | 0.1773 | 0.1612 [0.0698, 0.2488] | 0.3392 | 1.2062 (Ora 1.1723) |
| temporal | history_only | `raw_euclidean` | `full` | 0.0882 | 0.1050 [0.0429, 0.1602] | 0.3625 | 1.2068 (Ora 1.1723) |
| temporal | history_only | `mse_encoder` | `full` | -0.0746 | 0.0107 [-0.1235, 0.1333] | 0.2646 | 1.2142 (Ora 1.1723) |
| temporal | history_only | `ssl_encoder` | `full` | -0.2351 | -0.2924 [-0.3421, -0.2412] | 0.1715 | 1.2224 (Ora 1.1723) |
| temporal | condition_only | `fdar_dgce` | `full` | 0.9927 | NA (deg) | NA (deg) | 1.2101 (Ora 1.2102) |
| temporal | condition_only | `fdar_dgce` | `drop_condition` | 0.0020 | NA (deg) | NA (deg) | 1.2104 (Ora 1.2102) |
| temporal | condition_only | `fdar_dgce` | `drop_history` | 0.9973 | NA (deg) | NA (deg) | 1.2102 (Ora 1.2102) |
| temporal | condition_only | `fdar_dgce` | `shuffle_condition` | 0.0972 | NA (deg) | NA (deg) | 1.2103 (Ora 1.2102) |
| temporal | condition_only | `raw_euclidean` | `full` | 0.0239 | NA (deg) | NA (deg) | 1.2102 (Ora 1.2102) |
| temporal | condition_only | `mse_encoder` | `full` | 0.7285 | NA (deg) | NA (deg) | 1.2101 (Ora 1.2102) |
| temporal | condition_only | `ssl_encoder` | `full` | 0.5257 | NA (deg) | NA (deg) | 1.2103 (Ora 1.2102) |
| temporal | joint | `fdar_dgce` | `full` | 0.6150 | 0.3738 [0.2851, 0.4481] | 0.3878 | 1.1853 (Ora 1.1653) |
| temporal | joint | `fdar_dgce` | `drop_condition` | 0.4655 | 0.4446 [0.3850, 0.5020] | 0.4576 | 1.1820 (Ora 1.1653) |
| temporal | joint | `fdar_dgce` | `drop_history` | 0.2574 | NA (deg) | 0.2727 | 1.2087 (Ora 1.1653) |
| temporal | joint | `fdar_dgce` | `shuffle_history` | 0.2344 | 0.0508 [-0.0447, 0.1522] | 0.2771 | 1.2081 (Ora 1.1653) |
| temporal | joint | `fdar_dgce` | `shuffle_condition` | 0.4635 | 0.4156 [0.3059, 0.5105] | 0.4420 | 1.1830 (Ora 1.1653) |
| temporal | joint | `fdar_dgce` | `shuffle_time` | 0.3629 | 0.1491 [0.0534, 0.2367] | 0.3205 | 1.2006 (Ora 1.1653) |
| temporal | joint | `raw_euclidean` | `full` | 0.0887 | 0.1045 [0.0434, 0.1588] | 0.3618 | 1.1995 (Ora 1.1653) |
| temporal | joint | `mse_encoder` | `full` | 0.1431 | -0.0873 [-0.2142, 0.0590] | 0.2649 | 1.2070 (Ora 1.1653) |
| temporal | joint | `ssl_encoder` | `full` | -0.0554 | -0.2951 [-0.3449, -0.2441] | 0.1708 | 1.2151 (Ora 1.1653) |
| coupling | history_only | `fdar_dgce` | `full` | 0.7494 | 0.7137 [0.6876, 0.7442] | 0.6302 | 1.1790 (Ora 1.1704) |
| coupling | history_only | `fdar_dgce` | `drop_condition` | 0.7585 | 0.7195 [0.6897, 0.7514] | 0.6396 | 1.1785 (Ora 1.1704) |
| coupling | history_only | `fdar_dgce` | `drop_history` | -0.0082 | NA (deg) | 0.2727 | 1.2150 (Ora 1.1704) |
| coupling | history_only | `fdar_dgce` | `shuffle_history` | -0.0124 | 0.0106 [-0.1120, 0.1294] | 0.2753 | 1.2135 (Ora 1.1704) |
| coupling | history_only | `fdar_dgce` | `shuffle_time` | 0.6957 | 0.6634 [0.6342, 0.7019] | 0.6094 | 1.1794 (Ora 1.1704) |
| coupling | history_only | `raw_euclidean` | `full` | 0.0413 | 0.0656 [0.0187, 0.1095] | 0.3170 | 1.2084 (Ora 1.1704) |
| coupling | history_only | `mse_encoder` | `full` | -0.0769 | 0.0680 [-0.0615, 0.1680] | 0.2903 | 1.2153 (Ora 1.1704) |
| coupling | history_only | `ssl_encoder` | `full` | 0.0120 | 0.0163 [-0.0379, 0.0746] | 0.3125 | 1.2095 (Ora 1.1704) |
| coupling | condition_only | `fdar_dgce` | `full` | 0.9935 | NA (deg) | NA (deg) | 1.2102 (Ora 1.2102) |
| coupling | condition_only | `fdar_dgce` | `drop_condition` | -0.0008 | NA (deg) | NA (deg) | 1.2104 (Ora 1.2102) |
| coupling | condition_only | `fdar_dgce` | `drop_history` | 0.9973 | NA (deg) | NA (deg) | 1.2102 (Ora 1.2102) |
| coupling | condition_only | `fdar_dgce` | `shuffle_condition` | 0.0605 | NA (deg) | NA (deg) | 1.2106 (Ora 1.2102) |
| coupling | condition_only | `raw_euclidean` | `full` | 0.0255 | NA (deg) | NA (deg) | 1.2100 (Ora 1.2102) |
| coupling | condition_only | `mse_encoder` | `full` | 0.6068 | NA (deg) | NA (deg) | 1.2102 (Ora 1.2102) |
| coupling | condition_only | `ssl_encoder` | `full` | 0.5764 | NA (deg) | NA (deg) | 1.2102 (Ora 1.2102) |
| coupling | joint | `fdar_dgce` | `full` | 0.7629 | 0.6899 [0.6576, 0.7265] | 0.6080 | 1.1728 (Ora 1.1631) |
| coupling | joint | `fdar_dgce` | `drop_condition` | 0.6648 | 0.6737 [0.6247, 0.7258] | 0.5872 | 1.1738 (Ora 1.1631) |
| coupling | joint | `fdar_dgce` | `drop_history` | 0.2586 | NA (deg) | 0.2727 | 1.2074 (Ora 1.1631) |
| coupling | joint | `fdar_dgce` | `shuffle_history` | 0.2426 | 0.0408 [-0.0752, 0.1495] | 0.2951 | 1.2037 (Ora 1.1631) |
| coupling | joint | `fdar_dgce` | `shuffle_condition` | 0.6462 | 0.6981 [0.6477, 0.7439] | 0.5840 | 1.1746 (Ora 1.1631) |
| coupling | joint | `fdar_dgce` | `shuffle_time` | 0.7154 | 0.6406 [0.5775, 0.6958] | 0.5861 | 1.1736 (Ora 1.1631) |
| coupling | joint | `raw_euclidean` | `full` | 0.0368 | 0.0654 [0.0179, 0.1113] | 0.3167 | 1.2008 (Ora 1.1631) |
| coupling | joint | `mse_encoder` | `full` | 0.1269 | -0.0457 [-0.1402, 0.0643] | 0.2875 | 1.2077 (Ora 1.1631) |
| coupling | joint | `ssl_encoder` | `full` | 0.1928 | 0.0171 [-0.0344, 0.0758] | 0.3125 | 1.2018 (Ora 1.1631) |

## 2. Paired Confirmatory Hypothesis Tests (Pooled Within-Condition Spearman, Holm-Adjusted)

| Family | Mechanism | Mode | Comparison | Diff [95% Hier. CI] | Cohen's $d_z$ | Raw p | Holm-Adjusted p |
|---|---|---|---|---|---:|---|---|
| Primary | temporal | history_only | `fdar_vs_mse` | +0.4107 [+0.2637, +0.5874] | +2.47 | p < 0.001 | p = 0.0250 |
| Primary | temporal | history_only | `fdar_vs_ssl` | +0.7138 [+0.6032, +0.8178] | +3.32 | p < 0.001 | p = 0.0250 |
| Primary | temporal | history_only | `fdar_vs_raw` | +0.3164 [+0.2304, +0.4014] | +1.51 | p < 0.001 | p = 0.0250 |
| Primary | temporal | history_only | `full_vs_shuffle_history` | +0.4726 [+0.3369, +0.5989] | +1.49 | p < 0.001 | p = 0.0250 |
| Primary | temporal | history_only | `full_vs_shuffle_time` | +0.2602 [+0.1583, +0.3723] | +1.19 | p < 0.001 | p = 0.0250 |
| Secondary | temporal | history_only | `full_vs_drop_condition` | +0.0019 [-0.0414, +0.0652] | +0.28 | p = 0.9285 | p = 1.0000 |
| Primary | temporal | joint | `fdar_vs_mse` | +0.4610 [+0.2661, +0.6277] | +1.83 | p < 0.001 | p = 0.0250 |
| Primary | temporal | joint | `fdar_vs_ssl` | +0.6688 [+0.5527, +0.7723] | +2.54 | p < 0.001 | p = 0.0250 |
| Primary | temporal | joint | `fdar_vs_raw` | +0.2692 [+0.1704, +0.3606] | +0.92 | p < 0.001 | p = 0.0250 |
| Primary | temporal | joint | `full_vs_shuffle_history` | +0.3229 [+0.1719, +0.4677] | +1.17 | p < 0.001 | p = 0.0250 |
| Primary | temporal | joint | `full_vs_shuffle_time` | +0.2247 [+0.1159, +0.3486] | +0.90 | p < 0.001 | p = 0.0250 |
| Secondary | temporal | joint | `full_vs_drop_condition` | -0.0708 [-0.1431, -0.0122] | -0.98 | p = 0.0230 | p = 0.2299 |
| Primary | coupling | history_only | `fdar_vs_mse` | +0.6457 [+0.5368, +0.7923] | +4.91 | p < 0.001 | p = 0.0250 |
| Primary | coupling | history_only | `fdar_vs_ssl` | +0.6974 [+0.6337, +0.7615] | +3.98 | p < 0.001 | p = 0.0250 |
| Primary | coupling | history_only | `fdar_vs_raw` | +0.6481 [+0.5921, +0.7073] | +4.74 | p < 0.001 | p = 0.0250 |
| Primary | coupling | history_only | `full_vs_shuffle_history` | +0.7031 [+0.5732, +0.8375] | +4.64 | p < 0.001 | p = 0.0250 |
| Primary | coupling | history_only | `full_vs_shuffle_time` | +0.0503 [+0.0106, +0.0900] | +0.43 | p = 0.0140 | p = 0.0980 |
| Secondary | coupling | history_only | `full_vs_drop_condition` | -0.0057 [-0.0220, +0.0088] | -0.17 | p = 0.4778 | p = 1.0000 |
| Primary | coupling | joint | `fdar_vs_mse` | +0.7356 [+0.6278, +0.8417] | +4.97 | p < 0.001 | p = 0.0250 |
| Primary | coupling | joint | `fdar_vs_ssl` | +0.6728 [+0.6120, +0.7360] | +3.77 | p < 0.001 | p = 0.0250 |
| Primary | coupling | joint | `fdar_vs_raw` | +0.6245 [+0.5707, +0.6830] | +4.51 | p < 0.001 | p = 0.0250 |
| Primary | coupling | joint | `full_vs_shuffle_history` | +0.6491 [+0.5250, +0.7820] | +3.72 | p < 0.001 | p = 0.0250 |
| Primary | coupling | joint | `full_vs_shuffle_time` | +0.0493 [-0.0037, +0.1115] | +0.34 | p = 0.0670 | p = 0.4018 |
| Secondary | coupling | joint | `full_vs_drop_condition` | +0.0162 [-0.0278, +0.0528] | +0.14 | p = 0.4558 | p = 1.0000 |
