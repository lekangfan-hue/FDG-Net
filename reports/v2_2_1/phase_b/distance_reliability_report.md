# Phase B — Finite-Sample Distance Reliability & Fair-Budget MC Ensemble Analysis

## 1. Fair-Budget Comparison (Identical Total Budget $B = 640$ per Anchor: Single vs Ensemble vs Pooled)

| Mechanism | Strategy | $R$ | Batch $M$ | Total $B$ | Spearman vs Oracle $W_1$ | Ranking Error Rate (↓) | Bias | Variance |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| `gaussian_var` | `A_Single_B` | 1 | 640 | 640 | 0.9844 | 0.0446 | +0.0936 | 1.21e-05 |
| `gaussian_var` | `B_Ensemble_R_x_B_over_R` | 1 | 640 | 640 | 0.9815 | 0.0481 | +0.0934 | 1.31e-05 |
| `gaussian_var` | `C_Pooled_B` | 1 | 640 | 640 | 0.9815 | 0.0481 | +0.0934 | 1.31e-05 |
| `gaussian_var` | `B_Ensemble_R_x_B_over_R` | 5 | 128 | 640 | 0.9824 | 0.0473 | +0.1768 | 1.33e-05 |
| `gaussian_var` | `C_Pooled_B` | 5 | 128 | 640 | 0.9834 | 0.0450 | +0.0933 | 1.31e-05 |
| `gaussian_var` | `B_Ensemble_R_x_B_over_R` | 10 | 64 | 640 | 0.9814 | 0.0501 | +0.2148 | 1.31e-05 |
| `gaussian_var` | `C_Pooled_B` | 10 | 64 | 640 | 0.9826 | 0.0465 | +0.0939 | 1.26e-05 |
| `gaussian_var` | `B_Ensemble_R_x_B_over_R` | 20 | 32 | 640 | 0.9751 | 0.0588 | +0.2535 | 1.44e-05 |
| `gaussian_var` | `C_Pooled_B` | 20 | 32 | 640 | 0.9832 | 0.0464 | +0.0936 | 1.31e-05 |
| `gaussian_var` | `B_Ensemble_R_x_B_over_R` | 40 | 16 | 640 | 0.9673 | 0.0682 | +0.2946 | 1.41e-05 |
| `gaussian_var` | `C_Pooled_B` | 40 | 16 | 640 | 0.9844 | 0.0432 | +0.0934 | 1.21e-05 |
| `gaussian_coupling` | `A_Single_B` | 1 | 640 | 640 | 0.9786 | 0.0595 | +0.0940 | 1.10e-05 |
| `gaussian_coupling` | `B_Ensemble_R_x_B_over_R` | 1 | 640 | 640 | 0.9775 | 0.0608 | +0.0933 | 1.17e-05 |
| `gaussian_coupling` | `C_Pooled_B` | 1 | 640 | 640 | 0.9775 | 0.0608 | +0.0933 | 1.17e-05 |
| `gaussian_coupling` | `B_Ensemble_R_x_B_over_R` | 5 | 128 | 640 | 0.9743 | 0.0659 | +0.1778 | 1.20e-05 |
| `gaussian_coupling` | `C_Pooled_B` | 5 | 128 | 640 | 0.9766 | 0.0631 | +0.0938 | 1.16e-05 |
| `gaussian_coupling` | `B_Ensemble_R_x_B_over_R` | 10 | 64 | 640 | 0.9751 | 0.0650 | +0.2159 | 1.21e-05 |
| `gaussian_coupling` | `C_Pooled_B` | 10 | 64 | 640 | 0.9792 | 0.0595 | +0.0941 | 1.13e-05 |
| `gaussian_coupling` | `B_Ensemble_R_x_B_over_R` | 20 | 32 | 640 | 0.9637 | 0.0776 | +0.2555 | 1.26e-05 |
| `gaussian_coupling` | `C_Pooled_B` | 20 | 32 | 640 | 0.9756 | 0.0641 | +0.0941 | 1.11e-05 |
| `gaussian_coupling` | `B_Ensemble_R_x_B_over_R` | 40 | 16 | 640 | 0.9527 | 0.0891 | +0.2977 | 1.56e-05 |
| `gaussian_coupling` | `C_Pooled_B` | 40 | 16 | 640 | 0.9749 | 0.0649 | +0.0941 | 1.30e-05 |
| `student_t_var` | `A_Single_B` | 1 | 640 | 640 | 0.8727 | 0.1503 | +0.0938 | 1.48e-05 |
| `student_t_var` | `B_Ensemble_R_x_B_over_R` | 1 | 640 | 640 | 0.8482 | 0.1640 | +0.0938 | 1.52e-05 |
| `student_t_var` | `C_Pooled_B` | 1 | 640 | 640 | 0.8482 | 0.1640 | +0.0938 | 1.52e-05 |
| `student_t_var` | `B_Ensemble_R_x_B_over_R` | 5 | 128 | 640 | 0.8684 | 0.1535 | +0.1773 | 1.56e-05 |
| `student_t_var` | `C_Pooled_B` | 5 | 128 | 640 | 0.8745 | 0.1494 | +0.0937 | 1.49e-05 |
| `student_t_var` | `B_Ensemble_R_x_B_over_R` | 10 | 64 | 640 | 0.8421 | 0.1667 | +0.2146 | 1.68e-05 |
| `student_t_var` | `C_Pooled_B` | 10 | 64 | 640 | 0.8540 | 0.1598 | +0.0935 | 1.54e-05 |
| `student_t_var` | `B_Ensemble_R_x_B_over_R` | 20 | 32 | 640 | 0.8590 | 0.1591 | +0.2542 | 1.90e-05 |
| `student_t_var` | `C_Pooled_B` | 20 | 32 | 640 | 0.8735 | 0.1499 | +0.0941 | 1.71e-05 |
| `student_t_var` | `B_Ensemble_R_x_B_over_R` | 40 | 16 | 640 | 0.8384 | 0.1711 | +0.2959 | 1.74e-05 |
| `student_t_var` | `C_Pooled_B` | 40 | 16 | 640 | 0.8649 | 0.1555 | +0.0944 | 1.43e-05 |
| `garch` | `A_Single_B` | 1 | 640 | 640 | 0.9859 | 0.0388 | +0.0921 | 7.19e-05 |
| `garch` | `B_Ensemble_R_x_B_over_R` | 1 | 640 | 640 | 0.9868 | 0.0368 | +0.0942 | 6.68e-05 |
| `garch` | `C_Pooled_B` | 1 | 640 | 640 | 0.9868 | 0.0368 | +0.0942 | 6.68e-05 |
| `garch` | `B_Ensemble_R_x_B_over_R` | 5 | 128 | 640 | 0.9839 | 0.0416 | +0.1766 | 8.35e-05 |
| `garch` | `C_Pooled_B` | 5 | 128 | 640 | 0.9844 | 0.0408 | +0.0933 | 8.25e-05 |
| `garch` | `B_Ensemble_R_x_B_over_R` | 10 | 64 | 640 | 0.9846 | 0.0417 | +0.2134 | 1.02e-04 |
| `garch` | `C_Pooled_B` | 10 | 64 | 640 | 0.9849 | 0.0411 | +0.0928 | 1.01e-04 |
| `garch` | `B_Ensemble_R_x_B_over_R` | 20 | 32 | 640 | 0.9887 | 0.0345 | +0.2519 | 5.63e-05 |
| `garch` | `C_Pooled_B` | 20 | 32 | 640 | 0.9903 | 0.0314 | +0.0928 | 5.36e-05 |
| `garch` | `B_Ensemble_R_x_B_over_R` | 40 | 16 | 640 | 0.9863 | 0.0388 | +0.2935 | 8.11e-05 |
| `garch` | `C_Pooled_B` | 40 | 16 | 640 | 0.9881 | 0.0356 | +0.0936 | 7.71e-05 |

完整 7 类机制 × 5 类估计器（Exact $W_1$、Debiased Sinkhorn、Sliced $W_1$、Energy、RBF-MMD）及预算扩展实验（固定 $M_0=64$, $R=1..40$）见 `mc_ranking_stability.csv`、`mc_variance_analysis.csv` 与 `mc_budget_comparison.csv`。
