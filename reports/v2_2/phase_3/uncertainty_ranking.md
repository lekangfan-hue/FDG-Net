# Phase 3 — Uncertainty-Aware Ranking (M1–M5) & 10-Seed Confirmatory Evaluation

## 1. Gate 1 Adherence & Experimental Scope
- **Confirmatory 10-Seed Mechanisms (`42..902`)**: `gaussian_temporal` and `gaussian_coupling` (passed Gate 1 with $M_{90}=64$).
- **Extended 5-Seed Mechanisms (`42..402`, explicitly exploratory)**: `student_t` (noisy Exact $W_1$ stress test) and `garch_clustering` (Stationary-Marginal V2.2 Oracle).
- **Gate 1 Exclusion**: `moment_matched_bimodal` is intentionally **NOT** trained under L2-$W_1$ ranking here because Phase 1 proved its L2-$W_1$ reference does not converge even at $M=4096$ ($\rho=0.43$, SNR $=0.33$ at $M=256$). Training ranking models on non-converged labels violates Gate 1.
- **M5 Validation-Only Hyperparameter Selection**: Selected $\lambda_d$ strictly on Validation: `{'gaussian_temporal': 0.005, 'gaussian_coupling': 0.05, 'student_t': 0.1, 'garch_clustering': 0.005}`.
- **Fairness Control (`M2b_hard_ens_mean`)**: Included alongside single-draw `M2_token_hard_rank` to separate multi-replicate variance reduction from soft/confidence-weighted probabilistic loss shaping.

## 2. Five-Method Comparison (M1–M5 + M2b Control, Unified Pooled Within-C Estimator)

| Oracle | Tier | Method | Pooled Within-C ρ [95% Hier. CI] | Kendall τ | Within-C P@3 | Within-C Local $W_1@3$ |
|---|---|---|---:|---:|---:|---:|
| `gaussian_temporal` | confirmatory_10seed | `M1_v21_hard_full` | 0.4821 [0.441, 0.527] | 0.3502 | 0.420 | 1.1697 (Ora 1.1526) |
| `gaussian_temporal` | confirmatory_10seed | `M2_token_hard_rank` | 0.5347 [0.485, 0.581] | 0.3830 | 0.441 | 1.1677 (Ora 1.1526) |
| `gaussian_temporal` | confirmatory_10seed | `M2b_hard_ens_mean` | 0.5551 [0.520, 0.592] | 0.4000 | 0.438 | 1.1678 (Ora 1.1526) |
| `gaussian_temporal` | confirmatory_10seed | `M3_token_soft_rank` | 0.5143 [0.482, 0.545] | 0.3623 | 0.405 | 1.1682 (Ora 1.1526) |
| `gaussian_temporal` | confirmatory_10seed | `M4_token_wsoft_rank` | 0.5229 [0.487, 0.557] | 0.3673 | 0.409 | 1.1685 (Ora 1.1526) |
| `gaussian_temporal` | confirmatory_10seed | `M5_token_soft_dist` | 0.5171 [0.484, 0.550] | 0.3657 | 0.398 | 1.1692 (Ora 1.1526) |
| `gaussian_coupling` | confirmatory_10seed | `M1_v21_hard_full` | 0.6313 [0.593, 0.668] | 0.4571 | 0.567 | 1.1519 (Ora 1.1375) |
| `gaussian_coupling` | confirmatory_10seed | `M2_token_hard_rank` | 0.6443 [0.608, 0.686] | 0.4829 | 0.589 | 1.1491 (Ora 1.1375) |
| `gaussian_coupling` | confirmatory_10seed | `M2b_hard_ens_mean` | 0.6802 [0.646, 0.714] | 0.5000 | 0.589 | 1.1499 (Ora 1.1375) |
| `gaussian_coupling` | confirmatory_10seed | `M3_token_soft_rank` | 0.5993 [0.505, 0.667] | 0.4247 | 0.565 | 1.1538 (Ora 1.1375) |
| `gaussian_coupling` | confirmatory_10seed | `M4_token_wsoft_rank` | 0.5729 [0.450, 0.656] | 0.4070 | 0.550 | 1.1546 (Ora 1.1375) |
| `gaussian_coupling` | confirmatory_10seed | `M5_token_soft_dist` | 0.5458 [0.499, 0.591] | 0.3829 | 0.518 | 1.1565 (Ora 1.1375) |
| `student_t` | exploratory_5seed | `M1_v21_hard_full` | 0.3428 [0.280, 0.413] | 0.2383 | 0.465 | 1.1750 (Ora 1.1753) |
| `student_t` | exploratory_5seed | `M2_token_hard_rank` | 0.1223 [0.060, 0.208] | 0.1127 | 0.394 | 1.1769 (Ora 1.1753) |
| `student_t` | exploratory_5seed | `M2b_hard_ens_mean` | 0.2112 [0.097, 0.346] | 0.1925 | 0.446 | 1.1758 (Ora 1.1753) |
| `student_t` | exploratory_5seed | `M3_token_soft_rank` | -0.0397 [-0.099, 0.040] | -0.0158 | 0.378 | 1.1766 (Ora 1.1753) |
| `student_t` | exploratory_5seed | `M4_token_wsoft_rank` | -0.0687 [-0.131, 0.007] | -0.0486 | 0.344 | 1.1778 (Ora 1.1753) |
| `student_t` | exploratory_5seed | `M5_token_soft_dist` | 0.2104 [0.148, 0.274] | 0.1442 | 0.432 | 1.1761 (Ora 1.1753) |
| `garch_clustering` | exploratory_5seed | `M1_v21_hard_full` | 0.3387 [0.268, 0.420] | 0.2514 | 0.386 | 1.1559 (Ora 1.1089) |
| `garch_clustering` | exploratory_5seed | `M2_token_hard_rank` | 0.2909 [0.204, 0.415] | 0.2312 | 0.365 | 1.1584 (Ora 1.1089) |
| `garch_clustering` | exploratory_5seed | `M2b_hard_ens_mean` | 0.3599 [0.266, 0.452] | 0.2491 | 0.404 | 1.1584 (Ora 1.1089) |
| `garch_clustering` | exploratory_5seed | `M3_token_soft_rank` | 0.1752 [0.083, 0.278] | 0.1203 | 0.316 | 1.1699 (Ora 1.1089) |
| `garch_clustering` | exploratory_5seed | `M4_token_wsoft_rank` | 0.1678 [0.074, 0.268] | 0.1136 | 0.309 | 1.1694 (Ora 1.1089) |
| `garch_clustering` | exploratory_5seed | `M5_token_soft_dist` | 0.1630 [0.080, 0.295] | 0.1628 | 0.319 | 1.1659 (Ora 1.1089) |

## 3. Exact Seed-Level Paired Statistical Comparisons

| Oracle | Tier | Comparison | Pooled Diff [95% Hier. CI] | Seed Cohen's $d_z$ | Exact Sign-Flip p | Holm-Adj p |
|---|---|---|---:|---:|---|---|
| `gaussian_temporal` | confirmatory_10seed | `M3_soft_vs_M2_hard` | -0.0204 [-0.064, +0.017] | -0.48 | p = 0.1641 | p = 1.0000 |
| `gaussian_temporal` | confirmatory_10seed | `M4_wsoft_vs_M2_hard` | -0.0118 [-0.061, +0.029] | -0.30 | p = 0.4180 | p = 1.0000 |
| `gaussian_temporal` | confirmatory_10seed | `M4_wsoft_vs_M3_soft` | +0.0086 [-0.009, +0.025] | +0.29 | p = 0.3652 | p = 1.0000 |
| `gaussian_temporal` | confirmatory_10seed | `M4_wsoft_vs_M2b_ens_hard` | -0.0322 [-0.074, +0.004] | -0.70 | p = 0.0312 | p = 0.3125 |
| `gaussian_temporal` | confirmatory_10seed | `M5_soft_dist_vs_M2_hard` | -0.0176 [-0.058, +0.024] | -0.34 | p = 0.2949 | p = 1.0000 |
| `gaussian_temporal` | confirmatory_10seed | `M4_wsoft_vs_M1_v21_full` | +0.0408 [-0.007, +0.083] | +0.38 | p = 0.2559 | p = 1.0000 |
| `gaussian_coupling` | confirmatory_10seed | `M3_soft_vs_M2_hard` | -0.0450 [-0.145, +0.030] | -0.43 | p = 0.1934 | p = 1.0000 |
| `gaussian_coupling` | confirmatory_10seed | `M4_wsoft_vs_M2_hard` | -0.0714 [-0.205, +0.026] | -0.48 | p = 0.1191 | p = 1.0000 |
| `gaussian_coupling` | confirmatory_10seed | `M4_wsoft_vs_M3_soft` | -0.0264 [-0.079, +0.021] | -0.36 | p = 0.3027 | p = 1.0000 |
| `gaussian_coupling` | confirmatory_10seed | `M4_wsoft_vs_M2b_ens_hard` | -0.1073 [-0.238, -0.017] | -0.66 | p = 0.0137 | p = 0.1504 |
| `gaussian_coupling` | confirmatory_10seed | `M5_soft_dist_vs_M2_hard` | -0.0986 [-0.167, -0.040] | -1.23 | p = 0.0059 | p = 0.0703 |
| `gaussian_coupling` | confirmatory_10seed | `M4_wsoft_vs_M1_v21_full` | -0.0584 [-0.188, +0.035] | -0.33 | p = 0.3750 | p = 1.0000 |
| `student_t` | exploratory_5seed | `M3_soft_vs_M2_hard` | -0.1620 [-0.250, -0.078] | -5.38 | p = 0.0625 | p = 0.7500 |
| `student_t` | exploratory_5seed | `M4_wsoft_vs_M2_hard` | -0.1910 [-0.284, -0.110] | -6.50 | p = 0.0625 | p = 0.7500 |
| `student_t` | exploratory_5seed | `M4_wsoft_vs_M3_soft` | -0.0289 [-0.105, +0.035] | -1.31 | p = 0.1250 | p = 0.7500 |
| `student_t` | exploratory_5seed | `M4_wsoft_vs_M2b_ens_hard` | -0.2799 [-0.415, -0.162] | -4.20 | p = 0.0625 | p = 0.7500 |
| `student_t` | exploratory_5seed | `M5_soft_dist_vs_M2_hard` | +0.0881 [-0.007, +0.160] | +1.06 | p = 0.0625 | p = 0.7500 |
| `student_t` | exploratory_5seed | `M4_wsoft_vs_M1_v21_full` | -0.4115 [-0.494, -0.337] | -4.93 | p = 0.0625 | p = 0.7500 |
| `garch_clustering` | exploratory_5seed | `M3_soft_vs_M2_hard` | -0.1157 [-0.262, +0.002] | -1.49 | p = 0.1250 | p = 0.7500 |
| `garch_clustering` | exploratory_5seed | `M4_wsoft_vs_M2_hard` | -0.1231 [-0.272, -0.006] | -1.67 | p = 0.0625 | p = 0.7500 |
| `garch_clustering` | exploratory_5seed | `M4_wsoft_vs_M3_soft` | -0.0074 [-0.039, +0.022] | -0.47 | p = 0.3750 | p = 0.7500 |
| `garch_clustering` | exploratory_5seed | `M4_wsoft_vs_M2b_ens_hard` | -0.1921 [-0.297, -0.090] | -2.44 | p = 0.0625 | p = 0.7500 |
| `garch_clustering` | exploratory_5seed | `M5_soft_dist_vs_M2_hard` | -0.1279 [-0.229, +0.002] | -0.96 | p = 0.1250 | p = 0.7500 |
| `garch_clustering` | exploratory_5seed | `M4_wsoft_vs_M1_v21_full` | -0.1709 [-0.269, -0.071] | -3.44 | p = 0.0625 | p = 0.7500 |

## 4. Confidence Weighting Function Sensitivity (3 Screening Seeds)

| Oracle | Weighting Mode | Test Pooled Within-C ρ (Mean ± SD) |
|---|---|---:|
| `gaussian_temporal` | `linear` | 0.5002 ± 0.0290 |
| `gaussian_temporal` | `quadratic` | 0.5085 ± 0.0324 |
| `gaussian_temporal` | `entropy` | 0.5276 ± 0.0283 |
| `gaussian_temporal` | `threshold` | 0.5044 ± 0.0313 |
| `gaussian_coupling` | `linear` | 0.4354 ± 0.2941 |
| `gaussian_coupling` | `quadratic` | 0.4586 ± 0.2953 |
| `gaussian_coupling` | `entropy` | 0.4824 ± 0.3238 |
| `gaussian_coupling` | `threshold` | 0.4706 ± 0.3294 |
