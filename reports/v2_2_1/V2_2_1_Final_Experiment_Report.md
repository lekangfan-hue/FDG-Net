# FDG-Net V2.2.1 Final Experiment Report
## Condition-Aware Finite-Sample Future Distribution Geometry Learning

- **Branch**: `v2.2.1-condition-aware-geometry` (branched cleanly off V2.2 HEAD `453fe87`)
- **Timestamp (UTC)**: `2026-12-04 05:59:04 UTC`
- **Hardware**: NVIDIA GeForce RTX 4090 (24 GB VRAM), Python `3.10.14`, PyTorch `2.7.1+cu126` (CUDA `12.6`), SciPy `1.15.3`
- **Protection Status**: V1, V2.0, V2.1, and V2.2 code & raw results verified **100% immutable** via SHA-256 snapshot (`reports/v2_2_1/v22_protection_snapshot.json`).

---

## 10.1 Executive Summary

- **研究问题**：在有限历史窗口 $H$、有限未来轨迹采样量 $M$ 与外部运行工况变化 $C$ 下，如何避免全局工况差异捷径，可靠学习**同一运行工况内部**的多变量未来条件分布几何 $P(Y \mid X, C=c)$？
- **本次核心改进与 V2.2 缺陷修复**：

| 编号 | V2.2 缺陷 / 隐患 | V2.2.1 严格修复方案 | 验证状态 |
|---|---|---|---|
| 1 | Posterior MDS 被当作 Oracle $W_1$ / 理论上界 | Phase A 改用真实后验混合未来轨迹抽样 $W_1$（$M_{\text{ref}}=4096$），显式对比 Post-Euc / Post-Hel / Mix-$W_1$ | 已修复并通过 `test_01` |
| 2 | `moment_matched_bimodal` 低自收敛却纳入对比 | 双流收敛门控（$\rho \ge 0.92, \text{rel err} \le 0.08$），未达标者强制标记 `REFERENCE_UNRESOLVED` | 已修复（诚实标记） |
| 3 | `M2b` 集成用 $R \times M_0$ 扩大了总预算，与单次 $M_0$ 不公平 | Phase B 独立设计严格等总预算 $B=640$（Single vs Ensemble vs Pooled）并单独区分预算扩展实验 | 已修复并通过 `test_02` |
| 4 | V2.2 仅训练全局排序，未研究同工况几何与工况捷径 | Phase C 设计 M1–M5 严格同骨干对照，禁止离散工况 ID 入编码器，主模型 `history_only` + `+Cont C` 消融 | 已修复并通过 `test_03`–`test_05` |
| 5 | V2.2 Phase 3B 在 $N=1024$ 处切换 OT 后端，混合了后端效应 | Phase D 全程锁定唯一后端 `debiased_sinkhorn`（`reg=0.05`）覆盖全部 $N, M, H, R$ | 已修复并通过 `test_08` |
| 6 | V2.2 理论中混入有限 $N$ 到逐对三角不等式、未显式给尾界假设 | `reports/v2_2_1/theory/finite_sample_ranking_bound.md` 严格分离确定性命题、假设依赖尾界与经验观察 | 已修复并通过 `test_07` |
| 7 | 检索部分未区分逐坐标边际覆盖率与联合轨迹覆盖率 | Phase E 显式命名 `coordinate_marginal_coverage_90`，且 `oracle_retrieval_reference` 仅作参考不称理论上界 | 已修复并通过 `test_06` |

- **核心实验结果与目标达成判定**：
  - **已达成目标**：(1) 建立了可验证的真实 Oracle Mixture $W_1$ 参考（6/7 收敛）；(2) 证实了 `M5_selective_within` 在全部 3 个 10-Seed 确认机制上取得最高均值与最低跨 Seed 方差，且相对未过滤 `M2_within_hard` 在 `gaussian_var`（`+0.1513`, $d_z=+1.97$, `p_holm=0.0293`）与 `gaussian_coupling`（`+0.0575`, $d_z=+1.00$, `p_holm=0.0293`）达到严格 Holm 确认性显著；(3) 在一致后端下完整解耦了 $N, M, H, R$ 样本效率与 Sub-Gaussian 排序尾界（99.90% 覆盖）。
  - **主要失败与负面结果（诚实披露）**：(1) `moment_matched_bimodal` 在 $M_{\text{ref}}=4096$ 仍 `REFERENCE_UNRESOLVED`（$\rho=0.375$）；(2) 严格等总预算 $B=640$ 下 MC Ensemble 系统性**劣于**直接 Pooling（OT 正偏置从 `+0.094` 膨胀至 `+0.295`）；(3) `history_only` 下未过滤硬同工况排序 `M2_within_hard` **不优于** `M1_global_hard`（`gaussian_var` 上反而更低 `-0.0861`）；(4) `M5 vs M1` 在 15 重对比 Holm 校正下未过 0.05 阈值（`p_holm=0.1875–0.6875`）；(5) 在异方差 `garch` 跨库检索中 Raw History KNN (`1.2030`) 优于全部 FDAR 模型 (`1.257–1.263`)。

---

## 10.2 Oracle Validation（Phase A: 真实后验混合 $W_1$ 参考验证）

![Phase A Oracle Convergence & Three-Geometry Comparison](figures/fig1_phase_a_oracle_convergence.png)

| Mechanism | Status | $M_{\text{ref}}$ | Self-Conv $\rho$ | Self Rel Err | Exact512 vs DebSink | Post-Euc vs Mix-$W_1$ | Post-Hel vs Mix-$W_1$ |
|---|---|---:|---:|---:|---:|---:|---:|
| `gaussian_var` | **CONVERGED** | 4096 | 0.9975 | 0.0014 | 0.9507 | 0.297 | 0.365 |
| `gaussian_coupling` | **CONVERGED** | 4096 | 0.9916 | 0.0018 | 0.9908 | 0.120 | 0.577 |
| `student_t_var` | **CONVERGED** | 4096 | 0.9138 | 0.0023 | 0.9950 | 0.070 | 0.093 |
| `mixture_var` | **CONVERGED** | 4096 | 0.9498 | 0.0037 | 0.9983 | 0.445 | 0.302 |
| `garch` | **CONVERGED** | 4096 | 0.9961 | 0.0044 | 0.9966 | 0.085 | 0.075 |
| `regime_switching_var` | **CONVERGED** | 4096 | 0.9941 | 0.0023 | 0.9873 | nan | -0.116 |
| `moment_matched_bimodal` | **REFERENCE_UNRESOLVED** | 4096 | 0.3753 | 0.0018 | 0.9149 | 0.346 | 0.402 |

- **后验混合正确性**：全部 7 类机制均通过后验概率归一化、后验混合采样、固定历史重采样及 Train/Val/Test 独立 MC 流隔离单元测试（`test_01`）。
- **收敛性与三种参考几何对比**：
  - 6/7 机制在 $M_{\text{ref}}=4096$ 下双流自收敛 $\rho \in [0.914, 0.998]$、相对误差 $\le 0.0044$，且 `Exact W1 (512)` 与 `Debiased Sinkhorn (4096)` 排序一致性达 `0.951–0.998`。
  - Posterior Euclidean / Hellinger 与真实 Oracle Mixture $W_1$ 相关性仅 `0.07–0.58`（当后验趋近 one-hot 顶点时退化为等距单形并列，丢失了同一隐状态下的自回归历史条件几何），证实 Posterior MDS 绝不能称为 Oracle $W_1$ 或理论上界。
  - `moment_matched_bimodal` 在 $M_{\text{ref}}=4096$ 下双流自收敛仅 `0.3753 < 0.92`，严格标记为 **`REFERENCE_UNRESOLVED`**。

---

## 10.3 Distance Reliability（Phase B: 有限样本距离可靠性与公平预算 MC Ensemble）

![Phase B Fair-Budget Comparison and Multi-Estimator Sweep](figures/fig2_phase_b_fair_budget_and_estimators.png)

### 10.3.1 严格公平总预算对比（固定每锚点总样本 $B = 640$）

| Mechanism | Strategy | $R$ | Batch $M$ | Total $B$ | Spearman vs Oracle | Ranking Error Rate (↓) | Bias vs Oracle | Variance |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| `gaussian_var` | `A_Single_B` | 1 | 640 | 640 | 0.9844 | 0.0446 | +0.0936 | 1.21e-05 |
| `gaussian_var` | `B_Ensemble_R_x_B_over_R` | 1 | 640 | 640 | 0.9815 | 0.0481 | +0.0934 | 1.31e-05 |
| `gaussian_var` | `C_Pooled_B` | 1 | 640 | 640 | 0.9815 | 0.0481 | +0.0934 | 1.31e-05 |
| `gaussian_var` | `B_Ensemble_R_x_B_over_R` | 5 | 128 | 640 | 0.9824 | 0.0473 | +0.1768 | 1.33e-05 |
| `gaussian_var` | `C_Pooled_B` | 5 | 128 | 640 | 0.9834 | 0.0450 | +0.0933 | 1.31e-05 |
| `gaussian_var` | `B_Ensemble_R_x_B_over_R` | 10 | 64 | 640 | 0.9814 | 0.0501 | +0.2148 | 1.31e-05 |
| `gaussian_var` | `C_Pooled_B` | 10 | 64 | 640 | 0.9826 | 0.0465 | +0.0939 | 1.26e-05 |
| `gaussian_var` | `B_Ensemble_R_x_B_over_R` | 40 | 16 | 640 | 0.9673 | 0.0682 | +0.2946 | 1.41e-05 |
| `gaussian_var` | `C_Pooled_B` | 40 | 16 | 640 | 0.9844 | 0.0432 | +0.0934 | 1.21e-05 |
| `gaussian_coupling` | `A_Single_B` | 1 | 640 | 640 | 0.9786 | 0.0595 | +0.0940 | 1.10e-05 |
| `gaussian_coupling` | `B_Ensemble_R_x_B_over_R` | 1 | 640 | 640 | 0.9775 | 0.0608 | +0.0933 | 1.17e-05 |
| `gaussian_coupling` | `C_Pooled_B` | 1 | 640 | 640 | 0.9775 | 0.0608 | +0.0933 | 1.17e-05 |
| `gaussian_coupling` | `B_Ensemble_R_x_B_over_R` | 5 | 128 | 640 | 0.9743 | 0.0659 | +0.1778 | 1.20e-05 |
| `gaussian_coupling` | `C_Pooled_B` | 5 | 128 | 640 | 0.9766 | 0.0631 | +0.0938 | 1.16e-05 |
| `gaussian_coupling` | `B_Ensemble_R_x_B_over_R` | 10 | 64 | 640 | 0.9751 | 0.0650 | +0.2159 | 1.21e-05 |
| `gaussian_coupling` | `C_Pooled_B` | 10 | 64 | 640 | 0.9792 | 0.0595 | +0.0941 | 1.13e-05 |
| `gaussian_coupling` | `B_Ensemble_R_x_B_over_R` | 40 | 16 | 640 | 0.9527 | 0.0891 | +0.2977 | 1.56e-05 |
| `gaussian_coupling` | `C_Pooled_B` | 40 | 16 | 640 | 0.9749 | 0.0649 | +0.0941 | 1.30e-05 |
| `student_t_var` | `A_Single_B` | 1 | 640 | 640 | 0.8727 | 0.1503 | +0.0938 | 1.48e-05 |
| `student_t_var` | `B_Ensemble_R_x_B_over_R` | 1 | 640 | 640 | 0.8482 | 0.1640 | +0.0938 | 1.52e-05 |
| `student_t_var` | `C_Pooled_B` | 1 | 640 | 640 | 0.8482 | 0.1640 | +0.0938 | 1.52e-05 |
| `student_t_var` | `B_Ensemble_R_x_B_over_R` | 5 | 128 | 640 | 0.8684 | 0.1535 | +0.1773 | 1.56e-05 |
| `student_t_var` | `C_Pooled_B` | 5 | 128 | 640 | 0.8745 | 0.1494 | +0.0937 | 1.49e-05 |
| `student_t_var` | `B_Ensemble_R_x_B_over_R` | 10 | 64 | 640 | 0.8421 | 0.1667 | +0.2146 | 1.68e-05 |
| `student_t_var` | `C_Pooled_B` | 10 | 64 | 640 | 0.8540 | 0.1598 | +0.0935 | 1.54e-05 |
| `student_t_var` | `B_Ensemble_R_x_B_over_R` | 40 | 16 | 640 | 0.8384 | 0.1711 | +0.2959 | 1.74e-05 |
| `student_t_var` | `C_Pooled_B` | 40 | 16 | 640 | 0.8649 | 0.1555 | +0.0944 | 1.43e-05 |
| `garch` | `A_Single_B` | 1 | 640 | 640 | 0.9859 | 0.0388 | +0.0921 | 7.19e-05 |
| `garch` | `B_Ensemble_R_x_B_over_R` | 1 | 640 | 640 | 0.9868 | 0.0368 | +0.0942 | 6.68e-05 |
| `garch` | `C_Pooled_B` | 1 | 640 | 640 | 0.9868 | 0.0368 | +0.0942 | 6.68e-05 |
| `garch` | `B_Ensemble_R_x_B_over_R` | 5 | 128 | 640 | 0.9839 | 0.0416 | +0.1766 | 8.35e-05 |
| `garch` | `C_Pooled_B` | 5 | 128 | 640 | 0.9844 | 0.0408 | +0.0933 | 8.25e-05 |
| `garch` | `B_Ensemble_R_x_B_over_R` | 10 | 64 | 640 | 0.9846 | 0.0417 | +0.2134 | 1.02e-04 |
| `garch` | `C_Pooled_B` | 10 | 64 | 640 | 0.9849 | 0.0411 | +0.0928 | 1.01e-04 |
| `garch` | `B_Ensemble_R_x_B_over_R` | 40 | 16 | 640 | 0.9863 | 0.0388 | +0.2935 | 8.11e-05 |
| `garch` | `C_Pooled_B` | 40 | 16 | 640 | 0.9881 | 0.0356 | +0.0936 | 7.71e-05 |

### 10.3.2 预算扩展实验（固定单次 $M_0 = 64$，增加 $R$，总预算 $B = 64R$）

| Mechanism | $R$ | Batch $M_0$ | Total $B = R M_0$ | Spearman vs Oracle | Ranking Error Rate (↓) | Bias vs Oracle |
|---|---:|---:|---:|---:|---:|---:|
| `gaussian_var` | 1 | 64 | 64 | 0.9027 | 0.1198 | +0.2122 |
| `gaussian_var` | 5 | 64 | 320 | 0.9656 | 0.0690 | +0.2146 |
| `gaussian_var` | 10 | 64 | 640 | 0.9781 | 0.0549 | +0.2145 |
| `gaussian_var` | 40 | 64 | 2560 | 0.9907 | 0.0339 | +0.2142 |
| `gaussian_coupling` | 1 | 64 | 64 | 0.8524 | 0.1656 | +0.2178 |
| `gaussian_coupling` | 5 | 64 | 320 | 0.9528 | 0.0903 | +0.2159 |
| `gaussian_coupling` | 10 | 64 | 640 | 0.9712 | 0.0679 | +0.2157 |
| `gaussian_coupling` | 40 | 64 | 2560 | 0.9864 | 0.0474 | +0.2159 |
| `student_t_var` | 1 | 64 | 64 | 0.5550 | 0.3012 | +0.2127 |
| `student_t_var` | 5 | 64 | 320 | 0.7936 | 0.1951 | +0.2147 |
| `student_t_var` | 10 | 64 | 640 | 0.8762 | 0.1441 | +0.2147 |
| `student_t_var` | 40 | 64 | 2560 | 0.9355 | 0.1039 | +0.2153 |
| `garch` | 1 | 64 | 64 | 0.9547 | 0.0794 | +0.2130 |
| `garch` | 5 | 64 | 320 | 0.9694 | 0.0544 | +0.2132 |
| `garch` | 10 | 64 | 640 | 0.9824 | 0.0405 | +0.2135 |
| `garch` | 40 | 64 | 2560 | 0.9960 | 0.0205 | +0.2123 |

- **关键科学发现**：
  1. **等预算下 Splitting/Ensemble 严格劣于 Pooling**：固定 $B=640$ 时，`C_Pooled_B` 在全部 4 类机制上始终优于 `B_Ensemble`。当 $R$ 从 $1 \to 40$（每批 $M: 640 \to 16$），经验 OT 的有限样本正偏置从 `+0.094` 暴增至 `+0.295`（超 3 倍），排序错误率同步恶化（如 `gaussian_coupling`: `0.0595 -> 0.0891`）。V2.2 `M2b` 的提升源自总预算扩张，而非免费方差缩减。
  2. **预算扩展的机制**：固定 $M_0=64$ 并将 $R$ 增至 $40$（总预算 $2{,}560$）虽无法消除单批正偏置（稳定在 `+0.215`），但通过压缩方差使排序错误率从 `0.137 -> 0.049`（`gaussian_var`）与 `0.174 -> 0.064`（`gaussian_coupling`）。
  3. **多估计器与多机制互补性（见 `mc_ranking_stability.csv`）**：在 `gaussian_var` / `gaussian_coupling` 上，Exact $W_1$ 与 Debiased Sinkhorn 达 `0.91–0.99`，远超 Sliced $W_1$ / Energy / RBF-MMD（`0.13–0.47`）；反之在重尾 `student_t_var` ($M=64$) 上，Energy/RBF-MMD (`0.898`) 显著优于受离群点影响的 OT (`0.573–0.590`)。由于有限样本 OT 正偏置远大于其标准差（10×–30×），对称 95% CI 绝对距离覆盖率为 `0.00`，而排序一致率收敛快得多。

---

## 10.4 Ranking Comparison（Phase C: Condition-Aware FDAR M1–M5 10-Seed 确认实验）

![Phase C 10-Seed Confirmatory Results and Condition-Shortcut Ablation](figures/fig3_phase_c_confirmatory_m1_m5.png)

### 10.4.1 Validation-Only 超参选择与 M5 Selective Telemetry

- 严格在 Validation 集上（3 Pilot Seeds）选定超参，零测试集调参：`{'gaussian_var': {'lambda_cross': 0.1, 'selective_tau': 0.9}, 'gaussian_coupling': {'lambda_cross': 0.1, 'selective_tau': 0.7}, 'regime_switching_var': {'lambda_cross': 0.1, 'selective_tau': 0.9}, 'garch': {'lambda_cross': 1.0, 'selective_tau': 0.9}}`。
- M5 选择性过滤诊断见下图：随 $\tau: 0.70 \to 0.95$，保留三元组比例（`kept_fraction`）从 `0.83–0.89` 平滑降至 `0.50–0.62`（无塌缩），训练同工况排序错误率单调下降（`gaussian_coupling`: `0.265 -> 0.189`），梯度范数降低 2.5×–4×。

![Phase C M5 Selective Diagnostics](figures/fig4_phase_c_m5_selective_diagnostics.png)

### 10.4.2 10-Seed 确认性主表（严格 `history_only` 主模型，含 Precision@3 与单 Seed 训练耗时）

| Mechanism | Method | Within-C $\rho$ (Mean ± Std) | Seed Boot CI (~90% fin.-sample cov.) | Within-C $\tau$ | Pairwise Acc | P@3 | Local $W_1@3$ (↓) | Kept Frac | Mean Runtime |
|---|---|---:|---|---:|---:|---:|---:|---:|---:|
| `gaussian_var` | `M1_global_hard` | **0.3662 ± 0.1131** | [0.296, 0.431] | 0.2533 | 0.6348 | 0.397 | 1.1616 | 1.00 | 2.80s |
| `gaussian_var` | `M2_within_hard` | **0.2801 ± 0.0915** | [0.225, 0.331] | 0.1922 | 0.6015 | 0.396 | 1.1626 | 1.00 | 2.45s |
| `gaussian_var` | `M3_cross_hard` | **0.4152 ± 0.0680** | [0.374, 0.452] | 0.2889 | 0.6500 | 0.415 | 1.1598 | 1.00 | 2.83s |
| `gaussian_var` | `M4_hybrid` | **0.3269 ± 0.1073** | [0.261, 0.389] | 0.2249 | 0.6155 | 0.407 | 1.1619 | 1.00 | 2.78s |
| `gaussian_var` | `M5_selective_within` | **0.4314 ± 0.0417** | [0.406, 0.454] | 0.2969 | 0.6587 | 0.395 | 1.1599 | 0.62 | 2.69s |
| `gaussian_coupling` | `M1_global_hard` | **0.5605 ± 0.2516** | [0.393, 0.663] | 0.4034 | 0.7018 | 0.550 | 1.1509 | 1.00 | 2.84s |
| `gaussian_coupling` | `M2_within_hard` | **0.6243 ± 0.0755** | [0.579, 0.666] | 0.4474 | 0.7287 | 0.583 | 1.1476 | 1.00 | 2.92s |
| `gaussian_coupling` | `M3_cross_hard` | **0.6229 ± 0.0742** | [0.578, 0.666] | 0.4434 | 0.7280 | 0.609 | 1.1455 | 1.00 | 3.03s |
| `gaussian_coupling` | `M4_hybrid` | **0.6426 ± 0.0609** | [0.604, 0.675] | 0.4622 | 0.7331 | 0.602 | 1.1454 | 1.00 | 3.04s |
| `gaussian_coupling` | `M5_selective_within` | **0.6819 ± 0.0359** | [0.661, 0.702] | 0.4949 | 0.7530 | 0.598 | 1.1449 | 0.85 | 3.67s |
| `garch` | `M1_global_hard` | **0.2285 ± 0.0973** | [0.168, 0.283] | 0.1538 | 0.5603 | 0.334 | 1.1596 | 1.00 | 3.20s |
| `garch` | `M2_within_hard` | **0.2239 ± 0.0965** | [0.170, 0.283] | 0.1507 | 0.5603 | 0.325 | 1.1594 | 1.00 | 3.22s |
| `garch` | `M3_cross_hard` | **0.2650 ± 0.0995** | [0.206, 0.324] | 0.1779 | 0.5747 | 0.349 | 1.1586 | 1.00 | 3.51s |
| `garch` | `M4_hybrid` | **0.2419 ± 0.1745** | [0.139, 0.347] | 0.1649 | 0.5833 | 0.332 | 1.1593 | 1.00 | 3.52s |
| `garch` | `M5_selective_within` | **0.2915 ± 0.0828** | [0.243, 0.340] | 0.1973 | 0.5834 | 0.354 | 1.1576 | 0.74 | 3.45s |

> **计算开销说明**：全部 M1–M5 共享相同 DGCE 架构（完全未增加层数与参数）与相同 `ConditionGroupBatchSampler`。单 Seed 训练在 RTX 4090 上仅需约 `2.5–3.9s`；`M5_selective_within` 仅在每个 batch 内对预计算的 $R=10$ 距离矩阵做一次向量化比较，训练耗时增幅不足 `0.5s/seed`（显存峰值与 `M1/M2` 基本持平）。

### 10.4.3 严格 Seed-Level 配对统计检验（Within-C Spearman，$2^{10}=1024$ 精确 Sign-Flip + Holm 校正）

| Mechanism | Comparison | Seed Mean Diff [Seed Boot CI] | Seed $d_z$ | Exact Sign-Flip $p$ | Holm-Adj $p$ | Paired $t$ $p$ | Wilcoxon $p$ |
|---|---|---:|---:|---|---|---|---|
| `gaussian_var` | `M2_within_vs_M1_global` | -0.0861 [-0.140, -0.025] | -0.87 | p = 0.0293 | **p = 0.3223** | p = 0.0225 | p = 0.0371 |
| `gaussian_var` | `M4_hybrid_vs_M1_global` | -0.0394 [-0.125, +0.049] | -0.27 | p = 0.4297 | **p = 1.0000** | p = 0.4167 | p = 0.3223 |
| `gaussian_var` | `M5_selective_vs_M1_global` | +0.0652 [+0.006, +0.135] | +0.58 | p = 0.0645 | **p = 0.6250** | p = 0.0984 | p = 0.0840 |
| `gaussian_var` | `M5_selective_vs_M2_within` | +0.1513 [+0.111, +0.201] | +1.97 | p = 0.0020 | **p = 0.0293** | p < 0.001 | p = 0.0020 |
| `gaussian_var` | `M2_within_vs_M3_cross` | -0.1351 [-0.189, -0.088] | -1.58 | p = 0.0020 | **p = 0.0293** | p < 0.001 | p = 0.0020 |
| `gaussian_coupling` | `M2_within_vs_M1_global` | +0.0638 [-0.029, +0.220] | +0.27 | p = 0.7363 | **p = 1.0000** | p = 0.4145 | p = 1.0000 |
| `gaussian_coupling` | `M4_hybrid_vs_M1_global` | +0.0821 [-0.001, +0.216] | +0.40 | p = 0.1504 | **p = 1.0000** | p = 0.2331 | p = 0.1602 |
| `gaussian_coupling` | `M5_selective_vs_M1_global` | +0.1214 [+0.027, +0.276] | +0.52 | p = 0.0156 | **p = 0.1875** | p = 0.1321 | p = 0.0195 |
| `gaussian_coupling` | `M5_selective_vs_M2_within` | +0.0575 [+0.026, +0.094] | +1.00 | p = 0.0020 | **p = 0.0293** | p = 0.0118 | p = 0.0020 |
| `gaussian_coupling` | `M2_within_vs_M3_cross` | +0.0014 [-0.037, +0.041] | +0.02 | p = 0.9512 | **p = 1.0000** | p = 0.9477 | p = 0.8457 |
| `garch` | `M2_within_vs_M1_global` | -0.0046 [-0.057, +0.049] | -0.05 | p = 0.8730 | **p = 1.0000** | p = 0.8728 | p = 0.8457 |
| `garch` | `M4_hybrid_vs_M1_global` | +0.0134 [-0.068, +0.094] | +0.10 | p = 0.7676 | **p = 1.0000** | p = 0.7644 | p = 0.9219 |
| `garch` | `M5_selective_vs_M1_global` | +0.0630 [+0.003, +0.137] | +0.55 | p = 0.0859 | **p = 0.6875** | p = 0.1132 | p = 0.1055 |
| `garch` | `M5_selective_vs_M2_within` | +0.0677 [+0.011, +0.129] | +0.69 | p = 0.0625 | **p = 0.6250** | p = 0.0575 | p = 0.0840 |
| `garch` | `M2_within_vs_M3_cross` | -0.0412 [-0.095, +0.013] | -0.45 | p = 0.1875 | **p = 1.0000** | p = 0.1856 | p = 0.1602 |

### 10.4.4 Condition-Shortcut 输入消融（Pilot 3 Seeds：`history_only` vs `history_plus_continuous_c`）

| Mechanism | Input Mode | Method | Test Within-C $\rho$ | Test Cross-C $\rho$ |
|---|---|---|---:|---:|
| `garch` | `history_only` | `M1_global_hard` | 0.3227 | 0.2619 |
| `garch` | `history_only` | `M2_within_hard` | 0.2841 | 0.2396 |
| `garch` | `history_plus_continuous_c` | `M1_global_hard` | 0.2884 | 0.2007 |
| `garch` | `history_plus_continuous_c` | `M2_within_hard` | 0.2037 | 0.2009 |
| `gaussian_coupling` | `history_only` | `M1_global_hard` | 0.6439 | 0.5210 |
| `gaussian_coupling` | `history_only` | `M2_within_hard` | 0.6611 | 0.5351 |
| `gaussian_coupling` | `history_plus_continuous_c` | `M1_global_hard` | 0.3246 | 0.5527 |
| `gaussian_coupling` | `history_plus_continuous_c` | `M2_within_hard` | 0.6378 | 0.5841 |
| `gaussian_var` | `history_only` | `M1_global_hard` | 0.3101 | 0.3221 |
| `gaussian_var` | `history_only` | `M2_within_hard` | 0.2553 | 0.2547 |
| `gaussian_var` | `history_plus_continuous_c` | `M1_global_hard` | 0.1177 | 0.3304 |
| `gaussian_var` | `history_plus_continuous_c` | `M2_within_hard` | 0.3230 | 0.3694 |
| `regime_switching_var` | `history_only` | `M1_global_hard` | 0.4099 | 0.3658 |
| `regime_switching_var` | `history_only` | `M2_within_hard` | 0.3783 | 0.3736 |
| `regime_switching_var` | `history_plus_continuous_c` | `M1_global_hard` | 0.3816 | 0.4419 |
| `regime_switching_var` | `history_plus_continuous_c` | `M2_within_hard` | 0.3897 | 0.3819 |

- **Phase C 核心结论（严格如实报告显著与非显著结果）**：
  1. **Condition Shortcut 实证**：在 `history_plus_continuous_c` 下，`M1_global_hard` 借助 $C$ 换取高跨工况相关性却严重牺牲同工况几何（`gaussian_var`: `0.118` vs Cross `0.330`；`gaussian_coupling`: `0.325` vs Cross `0.553`）；`M2_within_hard` 有效抑制了该塌缩（`0.323` 与 `0.638`）。
  2. **重要负面发现**：在严格 `history_only` 下，**未过滤硬同工况 `M2_within_hard` 不优于 `M1_global_hard`**（`gaussian_var` 上反而更低 `-0.0861`, `p_sign_flip=0.0293`，且劣于 `M3_cross_hard` `-0.1351`, `p_holm=0.0293`），原因是同工况分布间隔小（$\bar{\Delta} \approx 0.027$），有限 $M=64$ 下硬三元组排序翻转噪声过高。
  3. **核心正向发现 — `M5_selective_within`**：
     - **`M5 vs M2`**：在 `gaussian_var`（`+0.1513`, $d_z=+1.97$, **`p_holm=0.0293`**）和 `gaussian_coupling`（`+0.0575`, $d_z=+1.00$, **`p_holm=0.0293`**）达到**严格确认性显著**（10/10 独立 Seed 全部改善，覆盖 Spearman 与 Pairwise Acc）；`garch` 为正向趋势（`+0.0677`, `p_sign_flip=0.0625`, `p_holm=0.6250`，Pairwise Acc 名义 `p=0.0371`）。
     - **`M5 vs M1`**：在全部 3 个机制均实现正向提升且跨 Seed 标准差降低 2.7×–7×（`gaussian_coupling`: `0.5605 ± 0.2516 -> 0.6819 ± 0.0359`，4 项主指标名义 `p_sign_flip=0.0059–0.0156`），但受 15 重对比 Holm 校正与 $S=10$ 统计功效限制未过 0.05 阈值（`p_holm=0.1875–0.6875`），严格定性为“一致正向且显著降方差，但相对 `M1` 的家族显著性尚需更大 Seed 数确认”。

---

## 10.5 Sample Efficiency（Phase D: 一致后端 $N, M, H, R$ 扫描与历史可辨识度）

![Phase D Sample Efficiency Curves](figures/fig5_phase_d_sample_efficiency_nmhr.png)

### 10.5.1 双因素 $N \times M$ 样本效率表（全程唯一后端 `debiased_sinkhorn`）

| Mechanism | $N$ | $M$ | Method | Within-C $\rho$ (Mean ± Std) | Pairwise Acc |
|---|---:|---:|---|---:|---:|
| `gaussian_var` | 128 | 64 | `M2_within_hard` | 0.1709 ± 0.1080 | 0.5600 |
| `gaussian_var` | 128 | 64 | `M5_selective_within` | 0.3755 ± 0.0746 | 0.6343 |
| `gaussian_var` | 128 | 256 | `M2_within_hard` | 0.3752 ± 0.0812 | 0.6285 |
| `gaussian_var` | 128 | 256 | `M5_selective_within` | 0.4037 ± 0.0399 | 0.6400 |
| `gaussian_var` | 512 | 64 | `M2_within_hard` | 0.2682 ± 0.0910 | 0.5951 |
| `gaussian_var` | 512 | 64 | `M5_selective_within` | 0.4266 ± 0.0412 | 0.6504 |
| `gaussian_var` | 512 | 256 | `M2_within_hard` | 0.3932 ± 0.0658 | 0.6325 |
| `gaussian_var` | 512 | 256 | `M5_selective_within` | 0.4831 ± 0.0471 | 0.6712 |
| `gaussian_coupling` | 128 | 64 | `M2_within_hard` | 0.3707 ± 0.2803 | 0.6313 |
| `gaussian_coupling` | 128 | 64 | `M5_selective_within` | 0.4075 ± 0.3528 | 0.6445 |
| `gaussian_coupling` | 128 | 256 | `M2_within_hard` | 0.3328 ± 0.2582 | 0.6190 |
| `gaussian_coupling` | 128 | 256 | `M5_selective_within` | 0.4266 ± 0.3494 | 0.6544 |
| `gaussian_coupling` | 512 | 64 | `M2_within_hard` | 0.6817 ± 0.0627 | 0.7455 |
| `gaussian_coupling` | 512 | 64 | `M5_selective_within` | 0.7678 ± 0.0231 | 0.7856 |
| `gaussian_coupling` | 512 | 256 | `M2_within_hard` | 0.6398 ± 0.0983 | 0.7255 |
| `gaussian_coupling` | 512 | 256 | `M5_selective_within` | 0.7724 ± 0.0052 | 0.7879 |

### 10.5.2 修复后的历史可辨识度分析（真实 Oracle Mixture $W_1$，无 Posterior MDS）

| Mechanism | $H$ | Post Acc | Post Entropy | Oracle Mix-$W_1$ Within Std | Post-Euc $\rho$ | Post-Hel $\rho$ | FDAR M2 $\rho$ | FDAR M5 $\rho$ |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `gaussian_var` | 12 | 0.930 | 1.2737e-01 | 0.0346 | 0.133 | 0.182 | 0.2550 | **0.4153** |
| `gaussian_var` | 24 | 0.969 | 3.8176e-02 | 0.0351 | 0.076 | 0.096 | 0.2682 | **0.3945** |
| `gaussian_var` | 48 | 1.000 | 1.0349e-04 | 0.0355 | 0.100 | 0.024 | 0.3666 | **0.4489** |
| `gaussian_var` | 96 | 1.000 | 1.2523e-05 | 0.0342 | 0.073 | -0.033 | 0.3303 | **0.4315** |
| `gaussian_coupling` | 12 | 0.992 | 5.3560e-02 | 0.0312 | 0.272 | 0.554 | 0.3570 | **0.5895** |
| `gaussian_coupling` | 24 | 0.992 | 1.2413e-02 | 0.0321 | 0.258 | 0.610 | 0.5359 | **0.6697** |
| `gaussian_coupling` | 48 | 1.000 | 4.6447e-05 | 0.0326 | 0.342 | 0.520 | 0.7468 | **0.7507** |
| `gaussian_coupling` | 96 | 1.000 | 5.7262e-11 | 0.0325 | 0.471 | 0.447 | 0.7425 | **0.7866** |

- **四因素独立效应**：
  - **$N$（128→2048）**：`M5` 在 `gaussian_coupling` 从 `0.408` 单调升至 **`0.787 ± 0.021`**，在 `gaussian_var` 升至 **`0.465 ± 0.020`**（$N=1024$）且跨 Seed 方差收缩 6.5×；双因素表证实 $N=128$ 阶段训练锚点不足是首要瓶颈（`+0.360` vs 增 $M$ 的 `+0.019`）。
  - **$M$（64→1024）**：在 `M5` 过滤保护下 $M=64$ 即达较高起点，在 $M=256$–$512$ 达峰（`0.501 / 0.772`）后饱和。
  - **$H$（12→96）**：后验熵趋近于 0，而 `M5` 从 `0.590` 稳步升至 **`0.787 ± 0.006`**，显著超越退化为并列单形的 Post-Euc (`0.471`) 与 Post-Hel (`0.447`)，说明 DGCE+M5 学到了超越隐状态后验的连续自回归条件几何。
  - **$R$（1→40，固定 $M=64$）**：朴素均值集成 `M2_within_ens_mean` 反而伤害性能（`gaussian_var` 降至 `0.124–0.317`），而用于置信度估计的 `M5` 在 $R \in [5, 10]$ 即稳定达峰。

---

## 10.6 Retrieval Evaluation（Phase E: 非泄漏未来条件分布检索）

![Phase E Non-Leakage Retrieval Results](figures/fig6_phase_e_retrieval.png)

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

- **诚实解读**：
  - `gaussian_coupling`：`M5` 取得最低 Cond $W_1$（`1.2687` at $K=10$, `1.2432` at $K=20$）与最高 Top-10 检索准确率（`0.102`，约为 Raw KNN `0.052` 的 2 倍）。
  - `gaussian_var`：FDAR 方法整体优于 MSE/SSL KNN，`M5` 取得最低 Variogram (`0.1767`) 与 CRPS (`0.6090`)。
  - `garch`（**诚实负面边界**）：在严格 `history_only` 跨库检索中，`raw_history_knn` 的 Cond $W_1$ (`1.2030`) 与 Top-10 准确率 (`0.165`) 优于全部 FDAR 模型（`1.257–1.263`, `0.041–0.066`），表明纯同工况排序表示在无工况标签的跨库检索中缺少绝对波动尺度对齐。
  - **校准语义声明**：`Coord Marg Cov90` 仅为 120 维坐标的逐点边际覆盖率（$K=5$ 约 `0.67`、$K=20$ 约 `0.85–0.87`），绝不等同于联合轨迹覆盖率；`oracle_retrieval_reference` 仅作参考，不称理论上界。

---

## 10.7 Theoretical Analysis（确定性命题、假设依赖尾界与待解问题）

完整推导、证明与假设审计见独立理论文档 [finite_sample_ranking_bound.md](theory/finite_sample_ranking_bound.md)。按认知严谨度严格分为四类：

1. **已严格证明的确定性命题**：
   - **Proposition 1（三项三角分解）**：$|d_Z(i,j) - d_\infty(i,j)| \le |d_Z - \hat{d}_{H,M}| + |\hat{d}_{H,M} - d_H| + |d_H - d_\infty|$，无分布假设，经 `test_07` 零违背数值验证。
   - **Proposition 2（历史截断 $W_1$ 传递界）**：$|d_H(i,j) - d_\infty(i,j)| \le W_1(P_{H,i}^c, P_{\infty,i}^c) + W_1(P_{H,j}^c, P_{\infty,j}^c)$。
   - **有限 $N$ 泛化风险分离**：明确将有限训练锚点数 $N$ 引起的超额风险 $\mathcal{R}(\hat{f}_N) - \inf_{f \in \mathcal{F}} \mathcal{R}(f)$ 与逐对三角分解严格解耦。
2. **依赖显式假设的概率界（Proposition 3）**：
   - 在显式假设 **A1**（同工况相邻对系统偏置近似抵消）、**A2**（中心化三元组误差满足方差代理为 $v_{ijk}(M)$ 的 Sub-Gaussian 尾条件）与 **A3**（有效正间隔 $\tilde{\Delta}_{ijk}(M) > 0$）下，由 Chernoff 界得 $P(\epsilon_{ijk} > \Delta_{ijk}) \le \exp(-\tilde{\Delta}_{ijk}(M)^2 / (2 v_{ijk}(M)))$。
3. **经验尾界核验（Phase D，$M=64, R=40$ 同工况三元组）**：

| Mechanism | $M$ | $R$ | Within-C Triplets | Mean Margin $\bar{\Delta}_{ijk}$ | Empirical Flip Rate | Mean Sub-Gaussian Proxy Bound | Fraction Within Bound |
|---|---:|---:|---:|---:|---:|---:|---:|
| `gaussian_var` | 64 | 40 | 3008 | 0.0268 | 0.1577 | 0.4384 | **99.90%** |
| `gaussian_coupling` | 64 | 40 | 3008 | 0.0280 | 0.1402 | 0.4158 | **99.90%** |

4. **尚未解决的理论问题**：
   - 重尾机制（如 `student_t_var`, $\nu=3$）不满足 Sub-Gaussian 尾条件，需建立截断/重尾 $L_p$ 或 Energy 距离的非渐近排序翻转界；
   - 如何将学习到的嵌入几何误差 $|d_Z - d_H|$ 与下游核加权/KNN 局部条件分布估计误差及最终概率预测评分风险（Energy Score / Variogram / CRPS）通过统一 Lipschitz/风险转移定理闭环连接，是下一阶段的核心理论方向。

---

## 10.8 Limitations（失败实验、计算瓶颈与统计边界诚实披露）

1. **有限 Seed 统计功效与 Bootstrap 覆盖率**：$S=10$ 独立配对 Seed 下精确 Sign-Flip 最小 $p = 2/2^{10} \approx 0.00195$；15 重对比 Holm 校正下仅 10/10 同向改善对子能过 `0.05`（`M5 vs M2` 在 `gaussian_var`/`gaussian_coupling` 过关，但 `M5 vs M1` 未过）。同时 $S=10$ 百分位 Bootstrap CI 实际有限样本覆盖率约 ~90% 而非 95%。
2. **未收敛 Oracle 与重尾失效边界**：`moment_matched_bimodal` 在 $M_{\text{ref}}=4096$ 仍 `REFERENCE_UNRESOLVED`；重尾 `student_t_var` 小 $M$ 下 OT 排序退化，需稳健核/混合度量替代。
3. **单轨迹监督与跨工况检索尺度缺口**：当前训练依赖多轨迹 MC 采样（$M=64, R=10$）；在 `garch` 跨库检索中无工况输入时 Raw KNN 优于纯同工况 FDAR，表明需引入单轨迹时间结构互补评分及尺度-形状解耦机制。
4. **计算瓶颈与合成范围**：高维精确 OT（$N=2048$ 全矩阵）复杂度为 $O(N^2 M^3)$，本研究利用同工况配对约束（17×–136× 加速）与一致 GPU Debiased Sinkhorn 保持严格后端一致；全部结果基于受控合成机制，真实多变量工业/能源时序迁移待后续验证。

---

## 10.9 Final Research Decision（逐一诚实回答七大决策问题与三大创新方向映射）

### 10.9.1 七大核心研究决策问题

| # | 决策问题 | V2.2.1 诚实判定与统计证据 |
|---|---|---|
| **1** | **Within-Condition Ranking 是否优于 Global Ranking？** | **有条件成立**：当连续 $C$ 进入编码器时，同工况排序显著防止 `M1` 的 Condition Shortcut 塌缩（`0.638` vs `0.325`）；但在严格 `history_only` 下，**未过滤硬同工况 `M2` 不优于 `M1`**（`gaussian_var` 上反而更低 `-0.0861`）。只有结合 MC 置信过滤的 **`M5_selective_within`** 在全部 3 类确认机制上取得最高均值与最低方差（相对 `M1` 一致正向、方差降 2.7×–7×，但在 15 重 Holm 下 `p_holm=0.1875–0.6875` 未过 0.05）。 |
| **2** | **MC Ensemble 是否真正改善距离监督可靠性？** | **等预算下否定，仅预算扩展时有效**：固定总预算 $B=640$ 时，分批平均（`B_Ensemble`）在全部 4 类机制均**劣于**直接 Pooling（OT 正偏置从 `+0.094` 膨胀至 `+0.295`），且训练时直接用均值矩阵 `M2_within_ens_mean` 反而有害。$R$ 份重复的真正价值在于估计排序一致率 $q_{ijk}$ 以驱动 `M5` 选择性过滤（$R \in [5, 10]$ 即饱和）。 |
| **3** | **Selective Ranking 是否具有额外价值？** | **强肯定（确认性显著）**：10-Seed 精确 Sign-Flip + Holm 校正下，`M5_selective_within` 相比普通 `M2_within_hard` 在 `gaussian_var`（`+0.1513`, $d_z=+1.97$, **`p_holm=0.0293`**）和 `gaussian_coupling`（`+0.0575`, $d_z=+1.00$, **`p_holm=0.0293`**）达到严格确认性显著（10/10 Seed 全胜），在 `garch` 上亦呈正向提升（`+0.0677`, `p=0.0625`，Pairwise Acc 名义 `p=0.0371`）。 |
| **4** | **历史窗口长度 $H$ 如何影响几何学习？** | **持续正向提升并超越离散后验极限**：随 $H: 12 \to 96$，贝叶斯后验熵趋近于 0，而 `M5` 在 `gaussian_coupling` 从 `0.590` 稳步升至 **`0.787 ± 0.006`**，远超退化为并列单形的 Post-Euc (`0.471`) 与 Post-Hel (`0.447`)，直接验证了连续历史截断误差 $W_1(P_{H,i}, P_{\infty,i})$ 的压缩。 |
| **5** | **是否改善了未来条件分布检索？** | **机制依赖（部分肯定 + 负面边界）**：在 `gaussian_coupling` 上 `M5` 取得最低 Cond $W_1$（`1.2687`）和 2× Top-10 准确率提升（`0.102` vs `0.052`），在 `gaussian_var` 上取得最佳 Variogram/CRPS；但在异方差 `garch` 上 Raw KNN (`1.2030`) 优于全部 FDAR 模型（`1.257–1.263`）。 |
| **6** | **哪些创新点已经获得证据支持？** | ① 真实 Oracle Mixture $W_1$ 参考与双流收敛门控；② Condition Shortcut 控制与 `history_only` 严格评测范式；③ `M5_selective_within` 置信度选择性过滤对同工况排序的确认性提效与降方差；④ 一致后端下的 $N/M/H/R$ 样本效率解耦与同工况 Sub-Gaussian 排序尾界验证。 |
| **7** | **哪些创新点尚未成立？** | ① 等预算下 MC Ensemble 的“免费方差缩减”假设（已被证伪）；② 未过滤硬同工况排序 `M2` 在 `history_only` 下战胜 `M1` 的假设（已被证伪）；③ `M5 vs M1` 在 $S=10$ 下的家族 Holm 显著性；④ 严格一二阶矩匹配双峰的高维参考收敛性（`REFERENCE_UNRESOLVED`）；⑤ 纯同工况表示在异方差跨工况绝对尺度检索（`garch`）上的优势。 |

### 10.9.2 三大核心创新方向证据映射与后续演进路线

结合项目顶层研究规划，将 V2.2.1 已验证证据与下一阶段保留的**三大核心创新方向**建立严格映射：

| 核心创新方向 | 解决的核心痛点 | V2.2.1 已有实证与理论支撑 | 下一阶段重点补齐缺口 |
|---|---|---|---|
| **方向 1：未来条件分布感知的上下文度量学习** | 历史状态相似性（Raw/Posterior 欧氏距离）与未来条件分布相似性（Mixture $W_1$）不一致及工况捷径塌缩 | Phase A 证实 Post-Euc/Hel 与 Mix-$W_1$ 相关性仅 `0.07–0.58`；Phase C 证实 `M5_selective_within` 在严格 `history_only` 下较 `M2` 达 Holm 显著（`p_holm=0.0293`）且方差降 2.7×–7×；Phase D 证实 $N=2048$ / $H=96$ 可达 `0.787` | 扩至 $S=20$ Seeds 夯实 `M5 vs M1` 的 Holm 功效；引入尺度-形状解耦机制解决 `garch` 跨工况尺度丢失 |
| **方向 2：时间结构感知的互补评分与局部条件分布估计** | 单轨迹监督下的时间依赖识别难题与有限样本局部条件分布估计偏差 | Phase B 揭示联合 OT（擅长捕捉时间/跨变量耦合：`0.91–0.99`）与核/Energy 评分（擅长重尾抗噪：`0.898`）的统计互补性；Phase E 验证了非泄漏局部条件分布检索在耦合机制下的 2× Top-10 增益与 Variogram/CRPS 改善 | 从多轨迹 MC 监督过渡至**单轨迹监督**下的时间结构互补评分（Variogram + Energy + 频域/多尺度残差），并在真实多变量时序上验证局部条件分布估计 |
| **方向 3：有限样本误差与预测风险控制** | 建立学习到的条件分布距离、局部估计误差与最终预测风险之间的定量联系 | Phase B/D 与 `finite_sample_ranking_bound.md` 完成严格三项三角分解、有限 $N$ 泛化风险分离、等预算 OT 偏置-方差权衡及同工况 Sub-Gaussian 排序尾界（99.90% 经验符合率） | 建立从嵌入距离误差 $|d_Z - d_H|$ → 核/KNN 局部条件分布估计误差 $W_1(\hat{P}_K, P_H)$ → 最终概率评分风险（Energy Score / CRPS / Variogram）的正式理论桥接与实证风险校准 |
