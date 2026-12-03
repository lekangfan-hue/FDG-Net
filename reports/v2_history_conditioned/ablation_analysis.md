# V2 Input Ablation & Four-Mechanism Analysis Report

## 1. Phase 2A: Six Controlled Input Ablations Across Three Dependency Modes (Temporal, 3 Seeds)

| Dependency Mode | Input Ablation | Global Spearman | Within-C Spearman [95% Cluster CI] | Within-C P@3 | Within-C Local $W_1@3$ [MC-B] |
|---|---|---:|---:|---:|---:|
| Mode A (History-only) | Full (X, C) | 0.3733 ± 0.0957 | 0.3712 [0.3421, 0.4349] | 0.4132 ± 0.0637 | 1.1885 ± 0.0032 (Ora 1.1704) |
| Mode A (History-only) | History-only Input (X, 0) | 0.4206 ± 0.0422 | 0.4165 [0.3762, 0.4725] | 0.4525 ± 0.0175 | 1.1865 ± 0.0060 (Ora 1.1704) |
| Mode A (History-only) | Condition-only Input (0, C) | -0.0089 ± 0.0382 | NA (deg) | 0.2727 ± 0.0000 | 1.2128 ± 0.0069 (Ora 1.1704) |
| Mode A (History-only) | History-shuffle (within-group) | 0.0708 ± 0.0078 | 0.0557 [-0.0309, 0.1408] | 0.2986 ± 0.0271 | 1.2091 ± 0.0052 (Ora 1.1704) |
| Mode A (History-only) | Condition-shuffle (across-group) | 0.4560 ± 0.0523 | 0.4549 [0.4164, 0.5050] | 0.4664 ± 0.0112 | 1.1852 ± 0.0057 (Ora 1.1704) |
| Mode A (History-only) | Time-shuffle (perm t) | 0.1064 ± 0.0306 | 0.1079 [0.0471, 0.1947] | 0.3218 ± 0.0209 | 1.2043 ± 0.0051 (Ora 1.1704) |
| Mode B (Condition-only) | Full (X, C) | 0.9958 ± 0.0016 | NA (deg) | NA (deg) | 1.2144 ± 0.0028 (Ora 1.2149) |
| Mode B (Condition-only) | History-only Input (X, 0) | -0.0036 ± 0.0331 | NA (deg) | NA (deg) | 1.2148 ± 0.0027 (Ora 1.2149) |
| Mode B (Condition-only) | Condition-only Input (0, C) | 0.9989 ± 0.0014 | NA (deg) | NA (deg) | 1.2146 ± 0.0031 (Ora 1.2149) |
| Mode B (Condition-only) | History-shuffle (within-group) | 0.9965 ± 0.0013 | NA (deg) | NA (deg) | 1.2147 ± 0.0026 (Ora 1.2149) |
| Mode B (Condition-only) | Condition-shuffle (across-group) | 0.1442 ± 0.1902 | NA (deg) | NA (deg) | 1.2148 ± 0.0026 (Ora 1.2149) |
| Mode B (Condition-only) | Time-shuffle (perm t) | 0.9960 ± 0.0020 | NA (deg) | NA (deg) | 1.2149 ± 0.0033 (Ora 1.2149) |
| Mode C (Joint) | Full (X, C) | 0.5098 ± 0.0818 | 0.3397 [0.2990, 0.3841] | 0.3970 ± 0.0122 | 1.1842 ± 0.0088 (Ora 1.1648) |
| Mode C (Joint) | History-only Input (X, 0) | 0.4211 ± 0.1018 | 0.4272 [0.3817, 0.4883] | 0.4722 ± 0.0366 | 1.1795 ± 0.0074 (Ora 1.1648) |
| Mode C (Joint) | Condition-only Input (0, C) | 0.2020 ± 0.0597 | NA (deg) | 0.2727 ± 0.0000 | 1.2071 ± 0.0092 (Ora 1.1648) |
| Mode C (Joint) | History-shuffle (within-group) | 0.1618 ± 0.1019 | 0.0717 [-0.0177, 0.1349] | 0.2616 ± 0.0175 | 1.2065 ± 0.0099 (Ora 1.1648) |
| Mode C (Joint) | Condition-shuffle (across-group) | 0.4335 ± 0.0484 | 0.4446 [0.4192, 0.4978] | 0.4491 ± 0.0191 | 1.1807 ± 0.0092 (Ora 1.1648) |
| Mode C (Joint) | Time-shuffle (perm t) | 0.2562 ± 0.1102 | 0.0807 [-0.0128, 0.2021] | 0.3171 ± 0.0381 | 1.1975 ± 0.0072 (Ora 1.1648) |

## 2. Phase 2A: Baseline Comparison on Full Input (3 Seeds)

| Dependency Mode | Method | Global Spearman | Within-C Spearman [95% Cluster CI] | Within-C P@3 | Within-C Local $W_1@3$ |
|---|---|---:|---:|---:|---:|
| Mode A (History-only) | `raw_euclidean` | 0.1308 ± 0.0404 | 0.1365 [0.0568, 0.2242] | 0.3692 ± 0.0384 | 1.2033 ± 0.0037 |
| Mode A (History-only) | `mse_encoder` | -0.0148 ± 0.0607 | 0.0097 [-0.0697, 0.0732] | 0.2743 ± 0.0060 | 1.2103 ± 0.0070 |
| Mode A (History-only) | `ssl_encoder` | -0.1961 ± 0.0269 | -0.2069 [-0.2816, -0.1654] | 0.1921 ± 0.0106 | 1.2187 ± 0.0078 |
| Mode A (History-only) | `fdar_dgce` | 0.3733 ± 0.0957 | 0.3712 [0.3421, 0.4349] | 0.4132 ± 0.0637 | 1.1885 ± 0.0032 |
| Mode B (Condition-only) | `raw_euclidean` | 0.0359 ± 0.0484 | NA (deg) | NA (deg) | 1.2142 ± 0.0030 |
| Mode B (Condition-only) | `mse_encoder` | 0.7821 ± 0.0949 | NA (deg) | NA (deg) | 1.2147 ± 0.0026 |
| Mode B (Condition-only) | `ssl_encoder` | 0.5561 ± 0.0425 | NA (deg) | NA (deg) | 1.2147 ± 0.0023 |
| Mode B (Condition-only) | `fdar_dgce` | 0.9958 ± 0.0016 | NA (deg) | NA (deg) | 1.2144 ± 0.0028 |
| Mode C (Joint) | `raw_euclidean` | 0.1250 ± 0.0463 | 0.1362 [0.0562, 0.2247] | 0.3692 ± 0.0384 | 1.1976 ± 0.0060 |
| Mode C (Joint) | `mse_encoder` | 0.1105 ± 0.0271 | -0.0083 [-0.0682, 0.0580] | 0.2824 ± 0.0414 | 1.2039 ± 0.0093 |
| Mode C (Joint) | `ssl_encoder` | -0.0683 ± 0.0826 | -0.2067 [-0.2817, -0.1653] | 0.1921 ± 0.0106 | 1.2129 ± 0.0099 |
| Mode C (Joint) | `fdar_dgce` | 0.5098 ± 0.0818 | 0.3397 [0.2990, 0.3841] | 0.3970 ± 0.0122 | 1.1842 ± 0.0088 |

## 3. Phase 2B: Four Statistical Mechanisms Under Joint Mode (Within-Condition Spearman, 3 Seeds)

| Mechanism | FDAR Full | FDAR Hist-only | FDAR Hist-shuf | FDAR Time-shuf | MSE Full | SSL Full | Raw Eucl |
|---|---:|---:|---:|---:|---:|---:|---:|
| Temporal AR(1) | **0.3397 ± 0.0414** | 0.4272 ± 0.0671 | 0.0717 ± 0.0867 | 0.0807 ± 0.1503 | -0.0083 ± 0.0406 | -0.2067 ± 0.0112 | 0.1362 ± 0.0374 |
| Cross-Variable Coupling | **0.6325 ± 0.0312** | 0.5986 ± 0.0693 | 0.0251 ± 0.0140 | 0.5896 ± 0.0234 | -0.0198 ± 0.0346 | -0.0085 ± 0.0681 | 0.0640 ± 0.0367 |
| Heavy-Tail (Student-t) | **0.1664 ± 0.0633** | 0.0699 ± 0.0552 | 0.0508 ± 0.0491 | 0.0187 ± 0.0563 | 0.1561 ± 0.0390 | 0.0205 ± 0.0078 | 0.0962 ± 0.0315 |
| Multimodal Mixture | **0.2600 ± 0.0434** | 0.1981 ± 0.0732 | 0.0249 ± 0.1012 | 0.0043 ± 0.1897 | 0.0720 ± 0.0456 | -0.0223 ± 0.0395 | -0.0433 ± 0.0382 |

## 4. Per-Token Descriptor $R^2$ Across All Four Mechanisms (FDAR Full, Joint Mode)

| Mechanism | Location $R^2$ | Temporal $R^2$ | Coupling $R^2$ | Tail-Mode $R^2$ |
|---|---:|---:|---:|---:|
| Temporal AR(1) | 0.504 | 0.741 | -0.018 | 0.129 |
| Cross-Variable Coupling | 0.626 | -0.031 | 0.758 | 0.159 |
| Heavy-Tail (Student-t) | 0.737 | -0.037 | -0.036 | 0.188 |
| Multimodal Mixture | 0.690 | -0.031 | -0.028 | 0.164 |
