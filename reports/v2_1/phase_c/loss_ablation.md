# Phase C — FDAR Seven-Combination Loss Ablation & Sensitivity Report

All seven loss combinations (`L1`–`L7`) are evaluated under **initial-scale normalization** (`normalize_scales=True`) across **10 confirmatory seeds** (`42..902`) under `joint` mode on `temporal` and `coupling`.

## 1. Seven Loss Combinations (L1–L7, 10 Seeds)

| Mechanism | Variant | $\lambda_t / \lambda_r / \lambda_d$ | Pooled Within-C ρ [95% Hier. CI] | Within-C P@3 | Within-C Local $W_1@3$ | Temp / Coup $R^2$ |
|---|---|---|---:|---:|---:|---:|
| temporal | `L1_token_only` | 1.0/0.0/0.0 | -0.1544 [-0.1970, -0.1069] | 0.3187 | 1.1904 | 0.739 / -0.041 |
| temporal | `L2_rank_only` | 0.0/1.0/0.0 | 0.4087 [0.3333, 0.4872] | 0.4146 | 1.1842 | -0.046 / -0.063 |
| temporal | `L3_dist_only` | 0.0/0.0/1.0 | -0.1647 [-0.2592, -0.0634] | 0.2108 | 1.2111 | -0.042 / -0.057 |
| temporal | `L4_token_rank` | 1.0/1.0/0.0 | 0.3703 [0.2975, 0.4349] | 0.4076 | 1.1845 | 0.735 / -0.023 |
| temporal | `L5_token_dist` | 1.0/0.0/1.0 | 0.0140 [-0.0730, 0.1001] | 0.3229 | 1.1916 | 0.607 / -0.019 |
| temporal | `L6_rank_dist` | 0.0/1.0/1.0 | 0.3239 [0.2633, 0.3848] | 0.3865 | 1.1868 | -0.042 / -0.071 |
| temporal | `L7_full_fdar` | 1.0/1.0/0.2 | 0.3228 [0.2420, 0.3898] | 0.3635 | 1.1873 | 0.724 / -0.024 |
| coupling | `L1_token_only` | 1.0/0.0/0.0 | 0.4238 [0.3788, 0.4717] | 0.5118 | 1.1798 | -0.034 / 0.744 |
| coupling | `L2_rank_only` | 0.0/1.0/0.0 | 0.5826 [0.5161, 0.6650] | 0.5858 | 1.1739 | -0.061 / -0.038 |
| coupling | `L3_dist_only` | 0.0/0.0/1.0 | 0.0296 [-0.1177, 0.1518] | 0.2747 | 1.2098 | -0.056 / -0.040 |
| coupling | `L4_token_rank` | 1.0/1.0/0.0 | 0.6861 [0.6511, 0.7273] | 0.6038 | 1.1730 | -0.028 / 0.799 |
| coupling | `L5_token_dist` | 1.0/0.0/1.0 | 0.2608 [0.0843, 0.4156] | 0.4184 | 1.1906 | -0.032 / 0.479 |
| coupling | `L6_rank_dist` | 0.0/1.0/1.0 | 0.4891 [0.2066, 0.6743] | 0.5458 | 1.1784 | -0.061 / -0.042 |
| coupling | `L7_full_fdar` | 1.0/1.0/0.2 | 0.6732 [0.6384, 0.7109] | 0.5840 | 1.1741 | -0.031 / 0.790 |

## 2. Log-Scale Weight Sensitivity ($\lambda \in \{10^{-3}, 10^{-2}, 10^{-1}, 1, 10\}$, 3 Seeds, Validation-Monitored)

| Mechanism | Parameter | Value | Val Pooled Within-C ρ | Test Pooled Within-C ρ |
|---|---|---:|---:|---:|
| temporal | `lambda_rank` | 0.001 | -0.0631 ± 0.0525 | 0.0021 |
| temporal | `lambda_rank` | 0.01 | -0.0203 ± 0.0566 | 0.0415 |
| temporal | `lambda_rank` | 0.1 | 0.1378 ± 0.0814 | 0.1900 |
| temporal | `lambda_rank` | 1 | 0.2851 ± 0.0398 | 0.2849 |
| temporal | `lambda_rank` | 10 | 0.4183 ± 0.0215 | 0.3818 |
| temporal | `lambda_dist` | 0.001 | 0.4533 ± 0.0118 | 0.4125 |
| temporal | `lambda_dist` | 0.01 | 0.4582 ± 0.0372 | 0.4059 |
| temporal | `lambda_dist` | 0.1 | 0.3379 ± 0.0543 | 0.3410 |
| temporal | `lambda_dist` | 1 | 0.3135 ± 0.0963 | 0.2823 |
| temporal | `lambda_dist` | 10 | 0.1706 ± 0.2282 | 0.1983 |
| coupling | `lambda_rank` | 0.001 | 0.3599 ± 0.1459 | 0.3876 |
| coupling | `lambda_rank` | 0.01 | 0.4106 ± 0.1639 | 0.4363 |
| coupling | `lambda_rank` | 0.1 | 0.6161 ± 0.1014 | 0.6194 |
| coupling | `lambda_rank` | 1 | 0.6779 ± 0.0342 | 0.6844 |
| coupling | `lambda_rank` | 10 | 0.6983 ± 0.0252 | 0.6785 |
| coupling | `lambda_dist` | 0.001 | 0.6864 ± 0.0154 | 0.6863 |
| coupling | `lambda_dist` | 0.01 | 0.7002 ± 0.0148 | 0.6953 |
| coupling | `lambda_dist` | 0.1 | 0.6859 ± 0.0232 | 0.6941 |
| coupling | `lambda_dist` | 1 | 0.6886 ± 0.0315 | 0.6981 |
| coupling | `lambda_dist` | 10 | 0.1240 ± 0.3392 | 0.1704 |
