# Phase 0 — V2.2 Seed-Level Statistical Inference Audit

## 1. Fixes Applied Over V2.1
1. **Independent Experimental Unit = Training Seed ($S=10$ confirmatory, $S=5$ exploratory)**：每项配对差值 $\Delta_s = M_{\text{FDAR},s} - M_{\text{Base},s}$ 严格在 Seed 层面定义，绝不将同一 Seed 内的多个 Condition Groups 视为独立样本。
2. **Exact Seed-Level Sign-Flip Permutation Test ($2^{10}=1024$)**：枚举全部 $2^S$ 种符号组合（依赖零假设下配对 Seed 差值的符号对称性/可交换性假设），并附精确 Wilcoxon Signed-Rank 检验作敏感性对照。对于 $S=5$ 的高阶实验，双侧最小可达 $p = 2/32 = 0.0625 > 0.05$，严格标注为探索性证据（Exploratory）。
3. **Unified Two-Level Hierarchical Bootstrap (`Seed -> Condition Group`, 2000 reps)**：仅用于估计点估计与 95% 置信区间（点估计与 CI 使用完全一致的 Pooled Within-C Spearman 泛函），不再将 Bootstrap 重采样当作零假设 p-value。
4. **Seed-Level Paired Cohen's $d_z$**：在 $S$ 个独立 Seed 差值上计算 $d_z = \bar{\Delta} / s_\Delta$（消除 V2.1 跨 80 组低估标准误的问题）。
5. **Pre-specified Holm Multiple Testing**：严格在预定义主验证族（`Temporal`, `Coupling` × `joint`, `history_only` × `MSE/SSL/Raw`，共 12 项主比较）内执行 Holm 校正，探索性消融与 5-seed 高阶机制单独报告。

## 2. Clustered Simulation Calibration Check ($S=10, G=8, \text{ICC}=0.66$, 300 trials)
- **V2.2 Exact Seed-Level Sign-Flip $H_0$ Type-I Error ($\alpha=0.05$)**：**`0.0567`**（校准良好）
- **V2.2 Exact Wilcoxon $H_0$ Type-I Error ($\alpha=0.05$)**：**`0.0567`**
- **V2.1 Naive Group-Level Sign-Flip $H_0$ Type-I Error（对照组）**：**`0.4200`**（明确量化组级独立假设下的显著膨胀！）
- **V2.2 $H_1$ Power ($\Delta=0.25$)**：Seed Sign-Flip = **`0.9967`**, Wilcoxon = **`0.9933`**
- **Hierarchical Bootstrap 95% CI Empirical Coverage**：$H_0$ = **`0.9000`**, $H_1$ = **`0.8967`**

## 3. Re-Audited V2.1 Phase B Primary Confirmatory Table (10 Seeds, Exact $2^{10}=1024$ Sign-Flip)

| Mechanism | Mode | Comparison | Pooled Diff [95% Hier. CI] | Seed Cohen's $d_z$ | Exact Sign-Flip p | Holm-Adj p (12 tests) | Exact Wilcoxon p |
|---|---|---|---:|---:|---|---|---|
| temporal | joint | `fdar_vs_mse` | +0.4610 [+0.2661, +0.6277] | +3.41 | p = 0.0020 | p = 0.0234 | p = 0.0020 |
| temporal | joint | `fdar_vs_ssl` | +0.6688 [+0.5527, +0.7723] | +5.03 | p = 0.0020 | p = 0.0234 | p = 0.0020 |
| temporal | joint | `fdar_vs_raw` | +0.2692 [+0.1704, +0.3606] | +2.26 | p = 0.0020 | p = 0.0234 | p = 0.0020 |
| temporal | history_only | `fdar_vs_mse` | +0.4107 [+0.2637, +0.5874] | +4.25 | p = 0.0020 | p = 0.0234 | p = 0.0020 |
| temporal | history_only | `fdar_vs_ssl` | +0.7138 [+0.6032, +0.8178] | +6.35 | p = 0.0020 | p = 0.0234 | p = 0.0020 |
| temporal | history_only | `fdar_vs_raw` | +0.3164 [+0.2304, +0.4014] | +3.78 | p = 0.0020 | p = 0.0234 | p = 0.0020 |
| coupling | joint | `fdar_vs_mse` | +0.7356 [+0.6278, +0.8417] | +21.06 | p = 0.0020 | p = 0.0234 | p = 0.0020 |
| coupling | joint | `fdar_vs_ssl` | +0.6728 [+0.6120, +0.7360] | +9.63 | p = 0.0020 | p = 0.0234 | p = 0.0020 |
| coupling | joint | `fdar_vs_raw` | +0.6245 [+0.5707, +0.6830] | +12.65 | p = 0.0020 | p = 0.0234 | p = 0.0020 |
| coupling | history_only | `fdar_vs_mse` | +0.6457 [+0.5368, +0.7923] | +17.98 | p = 0.0020 | p = 0.0234 | p = 0.0020 |
| coupling | history_only | `fdar_vs_ssl` | +0.6974 [+0.6337, +0.7615] | +9.78 | p = 0.0020 | p = 0.0234 | p = 0.0020 |
| coupling | history_only | `fdar_vs_raw` | +0.6481 [+0.5921, +0.7073] | +13.23 | p = 0.0020 | p = 0.0234 | p = 0.0020 |

## 4. Exploratory Higher-Order 5-Seed Audit (Explicitly Exploratory; $2^5=32 \Rightarrow \min p = 0.0625$)

| Variant | Comparison | Seeds (Tier) | Pooled Diff [95% Hier. CI] | Seed Cohen's $d_z$ | Exact Sign-Flip p |
|---|---|---|---:|---:|---|
| student_t | `fdar_vs_mse` | 5 (exploratory) | +0.5491 [+0.1704, +0.8333] | +5.09 | p = 0.0625 (min=0.0625) |
| student_t | `fdar_vs_ssl` | 5 (exploratory) | +0.2921 [+0.1482, +0.4276] | +7.81 | p = 0.0625 (min=0.0625) |
| student_t | `fdar_vs_raw` | 5 (exploratory) | +0.2611 [+0.0740, +0.4222] | +3.62 | p = 0.0625 (min=0.0625) |
| garch_clustering | `fdar_vs_mse` | 5 (exploratory) | +0.2400 [-0.0639, +0.3876] | +0.30 | p = 0.5000 (min=0.0625) |
| garch_clustering | `fdar_vs_ssl` | 5 (exploratory) | +0.4086 [+0.2692, +0.5318] | +4.09 | p = 0.0625 (min=0.0625) |
| garch_clustering | `fdar_vs_raw` | 5 (exploratory) | +0.0340 [-0.1194, +0.1777] | +0.09 | p = 0.8750 (min=0.0625) |
| moment_matched_bimodal | `fdar_vs_mse` | 5 (exploratory) | +0.1314 [-0.5195, +0.6514] | -0.06 | p = 0.9375 (min=0.0625) |
| moment_matched_bimodal | `fdar_vs_ssl` | 5 (exploratory) | -0.1069 [-0.3924, +0.2508] | -0.72 | p = 0.2500 (min=0.0625) |
| moment_matched_bimodal | `fdar_vs_raw` | 5 (exploratory) | -0.0416 [-0.3410, +0.3030] | -0.30 | p = 0.5625 (min=0.0625) |
| three_mode_mixture | `fdar_vs_mse` | 5 (exploratory) | +0.1573 [+0.0596, +0.3382] | +3.99 | p = 0.0625 (min=0.0625) |
| three_mode_mixture | `fdar_vs_ssl` | 5 (exploratory) | +0.2372 [+0.1570, +0.3276] | +2.42 | p = 0.0625 (min=0.0625) |
| three_mode_mixture | `fdar_vs_raw` | 5 (exploratory) | +0.2080 [+0.1165, +0.2931] | +2.15 | p = 0.0625 (min=0.0625) |
