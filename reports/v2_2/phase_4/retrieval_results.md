# Phase 4 — Future Conditional Distribution Retrieval & Probabilistic Evaluation

## 1. Non-Leakage Retrieval Protocol
- 检索库严格仅来自训练集（`library = train.future_observed_raw`），测试查询绝不访问验证或测试未来轨迹。
- 比较 `K in {3, 5, 10, 20, 50}` 与 `uniform` / `distance` 两种核加权估计。
- Oracle 分布指标（Conditional $W_1$、Sliced $W_1$、Energy Distance）严格仅在具备独立高精 Oracle 测试云的合成基准上报告；严格适当概率评分（Energy Score、Variogram Score、CRPS、90% Coverage）对照单条真实未来轨迹计算。

## 2. Headline Comparison ($K=10$, Distance-Weighted Retrieval, 3 Seeds)

| Oracle | Method | Cond $W_1$ (↓) | Cond $SW_1$ (↓) | Cond Energy Dist (↓) | Energy Score (↓) | Variogram (↓) | CRPS (↓) | 90% Cov (Cal Err) |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| `gaussian_temporal` | `raw_euclidean` | 1.2551 | 0.4327 | 0.4163 | 0.7794 | 0.1832 | 0.6276 | 0.807 (err 0.093) |
| `gaussian_temporal` | `mse_encoder` | 1.2756 | 0.4260 | 0.4089 | 0.7701 | 0.1854 | 0.6182 | 0.814 (err 0.086) |
| `gaussian_temporal` | `ssl_encoder` | 1.2802 | 0.4284 | 0.4107 | 0.7715 | 0.1833 | 0.6189 | 0.814 (err 0.086) |
| `gaussian_temporal` | `v21_fdar_hard` | 1.2602 | 0.4260 | 0.4052 | 0.7693 | 0.1837 | 0.6183 | 0.817 (err 0.083) |
| `gaussian_temporal` | `v22_fdar_ens_hard` | 1.2578 | 0.4226 | 0.4011 | 0.7699 | 0.1841 | 0.6184 | 0.817 (err 0.083) |
| `gaussian_temporal` | `v22_fdar_wsoft` | 1.2646 | 0.4304 | 0.4157 | 0.7737 | 0.1849 | 0.6214 | 0.812 (err 0.088) |
| `gaussian_temporal` | `oracle_neighbor` | 1.2259 | 0.4048 | 0.3785 | 0.7611 | 0.1845 | 0.6108 | 0.815 (err 0.085) |
| `gaussian_coupling` | `raw_euclidean` | 1.2700 | 0.4165 | 0.3957 | 0.7667 | 0.1856 | 0.6149 | 0.821 (err 0.079) |
| `gaussian_coupling` | `mse_encoder` | 1.2808 | 0.4169 | 0.3942 | 0.7593 | 0.1857 | 0.6080 | 0.824 (err 0.076) |
| `gaussian_coupling` | `ssl_encoder` | 1.2712 | 0.4102 | 0.3916 | 0.7597 | 0.1869 | 0.6105 | 0.821 (err 0.079) |
| `gaussian_coupling` | `v21_fdar_hard` | 1.2529 | 0.4102 | 0.3912 | 0.7588 | 0.1881 | 0.6094 | 0.822 (err 0.078) |
| `gaussian_coupling` | `v22_fdar_ens_hard` | 1.2500 | 0.4119 | 0.3899 | 0.7584 | 0.1884 | 0.6089 | 0.821 (err 0.079) |
| `gaussian_coupling` | `v22_fdar_wsoft` | 1.2528 | 0.4107 | 0.3920 | 0.7583 | 0.1877 | 0.6085 | 0.821 (err 0.079) |
| `gaussian_coupling` | `oracle_neighbor` | 1.2398 | 0.4022 | 0.3838 | 0.7594 | 0.1872 | 0.6080 | 0.817 (err 0.083) |
| `garch_clustering` | `raw_euclidean` | 1.2483 | 0.4277 | 0.3978 | 0.7494 | 0.1826 | 0.5884 | 0.789 (err 0.111) |
| `garch_clustering` | `mse_encoder` | 1.2468 | 0.4126 | 0.3900 | 0.7483 | 0.1819 | 0.5874 | 0.807 (err 0.093) |
| `garch_clustering` | `ssl_encoder` | 1.2795 | 0.4293 | 0.3997 | 0.7500 | 0.1854 | 0.5885 | 0.824 (err 0.076) |
| `garch_clustering` | `v21_fdar_hard` | 1.2298 | 0.4041 | 0.3779 | 0.7431 | 0.1799 | 0.5836 | 0.795 (err 0.105) |
| `garch_clustering` | `v22_fdar_ens_hard` | 1.2365 | 0.4070 | 0.3814 | 0.7451 | 0.1800 | 0.5849 | 0.798 (err 0.102) |
| `garch_clustering` | `v22_fdar_wsoft` | 1.2871 | 0.4307 | 0.4014 | 0.7554 | 0.1858 | 0.5917 | 0.825 (err 0.075) |
| `garch_clustering` | `oracle_neighbor` | 1.1522 | 0.3939 | 0.3705 | 0.7395 | 0.1868 | 0.5802 | 0.742 (err 0.158) |

完整 $K \in \{3,5,10,20,50\}$ 与均匀/距离加权结果见 `retrieval_metrics.csv`、`probabilistic_scores.csv` 与 `calibration_results.csv`。
