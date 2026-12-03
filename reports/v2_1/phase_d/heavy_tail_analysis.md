# Phase D — Trajectory-Level Heavy-Tail & GARCH Clustering Analysis

Separates pure innovation tail heaviness (`student_t`, $\nu \in \{4.5, 8, 25\}$) from unit-unconditional-variance volatility clustering (`garch_clustering`, $\omega = 1 - \alpha - \beta$, 5 seeds).

| Variant | Method | Ablation | Pooled Within-C ρ [95% Hier. CI] | Within-C P@3 | Within-C Local $W_1@3$ | Tail-Mode $R^2$ |
|---|---|---|---:|---:|---:|---:|
| `student_t` | `raw_euclidean` | `full` | 0.0309 [-0.0502, 0.1334] | 0.2917 | 1.2051 (Ora 1.2030) | nan |
| `student_t` | `mse_encoder` | `full` | -0.2571 [-0.4954, 0.1899] | 0.3097 | 1.2043 (Ora 1.2030) | nan |
| `student_t` | `ssl_encoder` | `full` | -0.0001 [-0.0949, 0.0931] | 0.2715 | 1.2067 (Ora 1.2030) | nan |
| `student_t` | `fdar_dgce` | `full` | 0.2920 [0.1236, 0.4215] | 0.4306 | 1.2017 (Ora 1.2030) | 0.145 |
| `student_t` | `fdar_dgce` | `drop_condition` | 0.2559 [0.1419, 0.3377] | 0.3903 | 1.2033 (Ora 1.2030) | -0.021 |
| `student_t` | `fdar_dgce` | `shuffle_history` | -0.1194 [-0.2722, 0.0679] | 0.2785 | 1.2068 (Ora 1.2030) | 0.098 |
| `student_t` | `fdar_dgce` | `shuffle_time` | 0.1296 [-0.1306, 0.3384] | 0.2931 | 1.2063 (Ora 1.2030) | 0.095 |
| `garch_clustering` | `raw_euclidean` | `full` | 0.4906 [0.3570, 0.5915] | 0.5729 | 1.1675 (Ora 1.1428) | nan |
| `garch_clustering` | `mse_encoder` | `full` | 0.2847 [0.1277, 0.5687] | 0.4437 | 1.1776 (Ora 1.1428) | nan |
| `garch_clustering` | `ssl_encoder` | `full` | 0.1161 [0.0349, 0.2153] | 0.3153 | 1.1988 (Ora 1.1428) | nan |
| `garch_clustering` | `fdar_dgce` | `full` | 0.5247 [0.4367, 0.5883] | 0.4562 | 1.1777 (Ora 1.1428) | 0.143 |
| `garch_clustering` | `fdar_dgce` | `drop_condition` | 0.4731 [0.3963, 0.5576] | 0.4347 | 1.1785 (Ora 1.1428) | 0.007 |
| `garch_clustering` | `fdar_dgce` | `shuffle_history` | 0.0106 [-0.1955, 0.2087] | 0.2687 | 1.2052 (Ora 1.1428) | 0.066 |
| `garch_clustering` | `fdar_dgce` | `shuffle_time` | 0.2074 [0.0504, 0.3419] | 0.3139 | 1.1942 (Ora 1.1428) | 0.078 |
