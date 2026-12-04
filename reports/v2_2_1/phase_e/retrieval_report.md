# Phase E — Non-Leakage Future Conditional Distribution Retrieval Report

## 1. Strict Protocol Notes
- 检索库严格仅使用独立生成的训练集轨迹（无窗口重叠，无测试未来泄漏），统一 `History-Only` 编码器（禁止离散工况 ID 泄漏）。
- `oracle_retrieval_reference` 仅作为参考方法，不称为理论上界。
- `coordinate_marginal_coverage_90` 为逐坐标边际覆盖率，不等同于整条 120 维多变量轨迹的联合覆盖率。

## 2. Headline Results ($K = 10$, Distance-Weighted Retrieval, 3 Seeds)

| Mechanism | Method | Cond $W_1$ (↓) | Cond $SW_1$ (↓) | Cond Energy (↓) | Energy Score (↓) | Variogram (↓) | CRPS (↓) | Coord Marg Cov90 | Top-10 Ret Acc |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `gaussian_var` | `raw_history_knn` | 1.2781 | 0.4451 | 0.4283 | 0.7616 | 0.1795 | 0.6133 | 0.831 | 0.100 |
| `gaussian_var` | `mse_knn` | 1.2775 | 0.4641 | 0.4540 | 0.7744 | 0.1792 | 0.6213 | 0.811 | 0.094 |
| `gaussian_var` | `ssl_knn` | 1.2923 | 0.4486 | 0.4317 | 0.7653 | 0.1809 | 0.6143 | 0.829 | 0.026 |
| `gaussian_var` | `v22_global_fdar_M1` | 1.2749 | 0.4400 | 0.4257 | 0.7625 | 0.1792 | 0.6129 | 0.825 | 0.079 |
| `gaussian_var` | `v221_within_fdar_M2` | 1.2777 | 0.4360 | 0.4212 | 0.7600 | 0.1791 | 0.6097 | 0.830 | 0.075 |
| `gaussian_var` | `v221_selective_fdar_M5` | 1.2763 | 0.4384 | 0.4240 | 0.7604 | 0.1767 | 0.6090 | 0.828 | 0.070 |
| `gaussian_var` | `oracle_retrieval_reference` | 1.2618 | 0.4089 | 0.3951 | 0.7519 | 0.1838 | 0.6082 | 0.824 | 1.000 |
| `gaussian_coupling` | `raw_history_knn` | 1.2827 | 0.4331 | 0.4116 | 0.7539 | 0.1830 | 0.6030 | 0.839 | 0.052 |
| `gaussian_coupling` | `mse_knn` | 1.2735 | 0.4501 | 0.4350 | 0.7642 | 0.1805 | 0.6123 | 0.815 | 0.068 |
| `gaussian_coupling` | `ssl_knn` | 1.2768 | 0.4308 | 0.4106 | 0.7593 | 0.1825 | 0.6092 | 0.832 | 0.070 |
| `gaussian_coupling` | `v22_global_fdar_M1` | 1.2731 | 0.4376 | 0.4155 | 0.7619 | 0.1817 | 0.6114 | 0.831 | 0.095 |
| `gaussian_coupling` | `v221_within_fdar_M2` | 1.2721 | 0.4322 | 0.4109 | 0.7622 | 0.1804 | 0.6116 | 0.832 | 0.093 |
| `gaussian_coupling` | `v221_selective_fdar_M5` | 1.2687 | 0.4333 | 0.4162 | 0.7660 | 0.1817 | 0.6149 | 0.828 | 0.102 |
| `gaussian_coupling` | `oracle_retrieval_reference` | 1.2769 | 0.4144 | 0.3973 | 0.7551 | 0.1835 | 0.6078 | 0.846 | 1.000 |
| `garch` | `raw_history_knn` | 1.2030 | 0.4104 | 0.3936 | 0.7569 | 0.1856 | 0.5989 | 0.768 | 0.165 |
| `garch` | `mse_knn` | 1.2399 | 0.4297 | 0.4142 | 0.7695 | 0.1810 | 0.6083 | 0.789 | 0.074 |
| `garch` | `ssl_knn` | 1.2764 | 0.4275 | 0.4020 | 0.7581 | 0.1812 | 0.5979 | 0.818 | 0.043 |
| `garch` | `v22_global_fdar_M1` | 1.2607 | 0.4172 | 0.3957 | 0.7582 | 0.1831 | 0.5991 | 0.815 | 0.060 |
| `garch` | `v221_within_fdar_M2` | 1.2565 | 0.4143 | 0.3958 | 0.7568 | 0.1826 | 0.5988 | 0.811 | 0.066 |
| `garch` | `v221_selective_fdar_M5` | 1.2627 | 0.4195 | 0.3999 | 0.7578 | 0.1823 | 0.6003 | 0.817 | 0.041 |
| `garch` | `oracle_retrieval_reference` | 1.1082 | 0.4013 | 0.3849 | 0.7510 | 0.1915 | 0.5952 | 0.697 | 1.000 |

完整 $K \in \{5, 10, 20\}$ 及逐 Seed 原始数据见 `retrieval_summary.csv` 与 `retrieval_raw_per_seed.csv`。
