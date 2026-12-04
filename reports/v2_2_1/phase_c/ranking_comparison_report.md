# Phase C — Condition-Aware FDAR (M1–M5) 10-Seed Confirmatory Report

## 1. Strict Experimental Controls
- **Primary Model Input**: `history_only` ($Z_i = f_\theta(X_i)$, discrete Condition ID strictly withheld from encoder; see `condition_shortcut_ablation.csv` for `history_plus_continuous_c` ablation).
- **Same Backbone & Budget**: All M1–M5 share identical DGCE architecture, `ConditionGroupBatchSampler`, optimizer, epochs, 10 paired seeds (`42..902`), and identical MC budget (`M=64, R=10`, `debiased_sinkhorn`).
- **Validation-Only Hyperparameters**: `{'gaussian_var': {'lambda_cross': 0.1, 'selective_tau': 0.9}, 'gaussian_coupling': {'lambda_cross': 0.1, 'selective_tau': 0.7}, 'regime_switching_var': {'lambda_cross': 0.1, 'selective_tau': 0.9}, 'garch': {'lambda_cross': 1.0, 'selective_tau': 0.9}}`.

## 2. Pre-Registered Primary & Secondary Metrics (10 Independent Paired Seeds)

| Mechanism | Method | Within-C ρ [Seed Boot CI] | Within-C τ | Pairwise Acc | Local $W_1@3$ (↓) | P@3 | Cross-C ρ | Kept Frac |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| `gaussian_var` | `M1_global_hard` | 0.3662 [0.296, 0.431] | 0.2533 | 0.6348 | 1.1616 | 0.397 | 0.353 | 1.00 |
| `gaussian_var` | `M2_within_hard` | 0.2801 [0.225, 0.331] | 0.1922 | 0.6015 | 1.1626 | 0.396 | 0.277 | 1.00 |
| `gaussian_var` | `M3_cross_hard` | 0.4152 [0.374, 0.452] | 0.2889 | 0.6500 | 1.1598 | 0.415 | 0.384 | 1.00 |
| `gaussian_var` | `M4_hybrid` | 0.3269 [0.261, 0.389] | 0.2249 | 0.6155 | 1.1619 | 0.407 | 0.313 | 1.00 |
| `gaussian_var` | `M5_selective_within` | 0.4314 [0.406, 0.454] | 0.2969 | 0.6587 | 1.1599 | 0.395 | 0.395 | 0.62 |
| `gaussian_coupling` | `M1_global_hard` | 0.5605 [0.393, 0.663] | 0.4034 | 0.7018 | 1.1509 | 0.550 | 0.449 | 1.00 |
| `gaussian_coupling` | `M2_within_hard` | 0.6243 [0.579, 0.666] | 0.4474 | 0.7287 | 1.1476 | 0.583 | 0.498 | 1.00 |
| `gaussian_coupling` | `M3_cross_hard` | 0.6229 [0.578, 0.666] | 0.4434 | 0.7280 | 1.1455 | 0.609 | 0.498 | 1.00 |
| `gaussian_coupling` | `M4_hybrid` | 0.6426 [0.604, 0.675] | 0.4622 | 0.7331 | 1.1454 | 0.602 | 0.512 | 1.00 |
| `gaussian_coupling` | `M5_selective_within` | 0.6819 [0.661, 0.702] | 0.4949 | 0.7530 | 1.1449 | 0.598 | 0.529 | 0.85 |
| `garch` | `M1_global_hard` | 0.2285 [0.168, 0.283] | 0.1538 | 0.5603 | 1.1596 | 0.334 | 0.180 | 1.00 |
| `garch` | `M2_within_hard` | 0.2239 [0.170, 0.283] | 0.1507 | 0.5603 | 1.1594 | 0.325 | 0.184 | 1.00 |
| `garch` | `M3_cross_hard` | 0.2650 [0.206, 0.324] | 0.1779 | 0.5747 | 1.1586 | 0.349 | 0.218 | 1.00 |
| `garch` | `M4_hybrid` | 0.2419 [0.139, 0.347] | 0.1649 | 0.5833 | 1.1593 | 0.332 | 0.228 | 1.00 |
| `garch` | `M5_selective_within` | 0.2915 [0.243, 0.340] | 0.1973 | 0.5834 | 1.1576 | 0.354 | 0.243 | 0.74 |

## 3. Strictly Seed-Level Paired Statistical Tests (Within-C Spearman, $2^{10}=1024$ Exact Sign-Flip)

| Mechanism | Comparison | Seed Mean Diff [Seed Boot CI] | Seed $d_z$ | Exact Sign-Flip p | Holm-Adj p | Paired t p | Wilcoxon p |
|---|---|---:|---:|---|---|---|---|
| `gaussian_var` | `M2_within_vs_M1_global` | -0.0861 [-0.140, -0.025] | -0.87 | p = 0.0293 | p = 0.3223 | p = 0.0225 | p = 0.0371 |
| `gaussian_var` | `M4_hybrid_vs_M1_global` | -0.0394 [-0.125, +0.049] | -0.27 | p = 0.4297 | p = 1.0000 | p = 0.4167 | p = 0.3223 |
| `gaussian_var` | `M5_selective_vs_M1_global` | +0.0652 [+0.006, +0.135] | +0.58 | p = 0.0645 | p = 0.6250 | p = 0.0984 | p = 0.0840 |
| `gaussian_var` | `M5_selective_vs_M2_within` | +0.1513 [+0.111, +0.201] | +1.97 | p = 0.0020 | p = 0.0293 | p < 0.001 | p = 0.0020 |
| `gaussian_var` | `M2_within_vs_M3_cross` | -0.1351 [-0.189, -0.088] | -1.58 | p = 0.0020 | p = 0.0293 | p < 0.001 | p = 0.0020 |
| `gaussian_coupling` | `M2_within_vs_M1_global` | +0.0638 [-0.029, +0.220] | +0.27 | p = 0.7363 | p = 1.0000 | p = 0.4145 | p = 1.0000 |
| `gaussian_coupling` | `M4_hybrid_vs_M1_global` | +0.0821 [-0.001, +0.216] | +0.40 | p = 0.1504 | p = 1.0000 | p = 0.2331 | p = 0.1602 |
| `gaussian_coupling` | `M5_selective_vs_M1_global` | +0.1214 [+0.027, +0.276] | +0.52 | p = 0.0156 | p = 0.1875 | p = 0.1321 | p = 0.0195 |
| `gaussian_coupling` | `M5_selective_vs_M2_within` | +0.0575 [+0.026, +0.094] | +1.00 | p = 0.0020 | p = 0.0293 | p = 0.0118 | p = 0.0020 |
| `gaussian_coupling` | `M2_within_vs_M3_cross` | +0.0014 [-0.037, +0.041] | +0.02 | p = 0.9512 | p = 1.0000 | p = 0.9477 | p = 0.8457 |
| `garch` | `M2_within_vs_M1_global` | -0.0046 [-0.057, +0.049] | -0.05 | p = 0.8730 | p = 1.0000 | p = 0.8728 | p = 0.8457 |
| `garch` | `M4_hybrid_vs_M1_global` | +0.0134 [-0.068, +0.094] | +0.10 | p = 0.7676 | p = 1.0000 | p = 0.7644 | p = 0.9219 |
| `garch` | `M5_selective_vs_M1_global` | +0.0630 [+0.003, +0.137] | +0.55 | p = 0.0859 | p = 0.6875 | p = 0.1132 | p = 0.1055 |
| `garch` | `M5_selective_vs_M2_within` | +0.0677 [+0.011, +0.129] | +0.69 | p = 0.0625 | p = 0.6250 | p = 0.0575 | p = 0.0840 |
| `garch` | `M2_within_vs_M3_cross` | -0.0412 [-0.095, +0.013] | -0.45 | p = 0.1875 | p = 1.0000 | p = 0.1856 | p = 0.1602 |
