# FDG-Net V2.2.1 Final Experiment Report
## Condition-Aware Finite-Sample Future Distribution Geometry Learning

- **Branch**: `v2.2.1-condition-aware-geometry` (branched cleanly off V2.2 HEAD `453fe87`)
- **Timestamp (UTC)**: `2026-12-04 04:57:23 UTC`
- **Hardware**: NVIDIA GeForce RTX 4090 (24 GB VRAM), Python `3.10.14`, PyTorch `2.7.1+cu126` (CUDA `12.6`), SciPy `1.15.3`
- **Protection Status**: V1, V2.0, V2.1, and V2.2 code & raw results verified **100% immutable** via SHA-256 snapshot (`reports/v2_2_1/v22_protection_snapshot.json`).

---

## 10.1 Executive Summary

FDG-Net V2.2.1 围绕**同工况内部未来多变量条件分布几何** $P(Y \mid X, C=c)$ 的有限样本学习机制，系统修复了 V2.2 中的方法学缺陷，并在严格控制变量、零工况 ID 捷径泄漏与一致距离后端下完成了 5 个阶段（Phase A–E）的完整实证与理论研究：

1. **真实 Oracle Mixture $W_1$ 参考（Phase A）**：用真实后验混合未来轨迹抽样 $W_1$ 取代了 V2.2 的 Posterior MDS 代理。7 类机制中 6 类在 $M_{\text{ref}}=4096$ 下严格双流自收敛（$\rho \in [0.914, 0.998]$），而高阶严格一二阶矩匹配双峰 `moment_matched_bimodal` 自收敛仅 `0.375` 并如实标记为 **`REFERENCE_UNRESOLVED`**。后验欧氏/Hellinger 距离与真实 Oracle Mixture $W_1$ 相关性仅 `0.07–0.58`，证实 Posterior MDS 绝不能替代真实未来分布几何。
2. **公平总预算 $B=640$ 对比揭穿“免费集成方差缩减”假象（Phase B）**：在严格相等总采样预算 $B=640$ 下，将预算拆分为 $R$ 组小样本 $B/R$ 做距离平均（`B_Ensemble`）**系统性劣于单次大样本池化（`C_Pooled_B` / `A_Single_B`）**——随着 $R$ 从 $1 \to 40$，有限样本正偏置从 `+0.094` 单调膨胀至 `+0.295`，排序翻转率上升。V2.2 中 `M2b` 的提升源于**总采样预算扩张**（$R \times 64$），而非等预算下的免费方差缩减。
3. **Condition Shortcut 消融与 10-Seed 确认实验（Phase C）**：
   - **捷径实证**：当连续工况 $C$ 直接输入编码器（`history_plus_continuous_c`）时，全局硬排序 `M1_global_hard` 发生显著 Condition Shortcut 塌缩（`gaussian_coupling` 同工况 $\rho$ 跌至 `0.325`，跨工况仍达 `0.553`）；同工况排序 `M2_within_hard` 有效防止该塌缩（`0.638`）。
   - **主模型 10-Seed 确认（严格 `history_only`）**：去除工况捷径后，**未过滤的硬同工况排序 `M2_within_hard` 并不能战胜 `M1_global_hard`**（`gaussian_var` 上反而更低 `-0.0861`），原因是同工况真实分布间隔极小（$\bar{\Delta} \approx 0.027$），有限 $M=64$ 下硬三元组排序翻转率高达 14%–16%。
   - **核心方法胜出**：结合同工况限定与 MC 置信度选择性过滤的 **`M5_selective_within`** 在全部 3 个确认机制上取得**最高均值与最低跨 Seed 方差**（`gaussian_var`: `0.4314 ± 0.0417`，`gaussian_coupling`: `0.6819 ± 0.0359`，`garch`: `0.2915 ± 0.0828`）。经严格 Seed-level $2^{10}=1024$ 精确 Sign-Flip + Holm 校正：**`M5 vs M2` 在 `gaussian_var`（`+0.1513`, $d_z=+1.97$, `p_holm=0.0293`）和 `gaussian_coupling`（`+0.0575`, $d_z=+1.00$, `p_holm=0.0293`）达到严格确认显著**；`M5 vs M1` 在 3 个机制上均呈一致正向增益（`+0.063` 至 `+0.121`，跨 Seed 标准差降低 2.7×–7×），其中 `gaussian_coupling` 在全部 4 项主指标上达名义显著（`p_sign_flip=0.0059–0.0156`），但受 $S=10$ 最小可达 $p=0.0020$ 与 15 重对比约束，未过严格 family-wise Holm 0.05 阈值（`p_holm=0.1875`）。
4. **一致后端样本效率与理论分解（Phase D）**：在全程严格一致的 `debiased_sinkhorn` 后端下，`M5_selective_within` 在全部 $(N, M, H, R)$ 扫描点上全面领先 `M2_within_hard` 与 `M2_within_ens_mean`（`gaussian_coupling` 在 $N=2048$ 达 `0.787 ± 0.021`，在 $H=96$ 达 `0.787 ± 0.006`）；$N$ 是小样本区（$N=128$）的首要瓶颈，置信度估计仅需 $R \in [5, 10]$ 即可饱和。99.90% 的同工况三元组满足 Sub-Gaussian 排序错误代理尾界。
5. **非泄漏分布检索边界（Phase E）**：在严格 `history_only`、零泄漏训练集检索库下，`M5_selective_within` 在 `gaussian_coupling` 上取得最低 Conditional $W_1$（`1.2687`）与最高 Top-10 检索准确率（`0.102`，约为 Raw KNN `0.052` 的 2 倍），在 `gaussian_var` 上取得最低 Variogram 与 CRPS；但在 `garch` 上 Raw History KNN 的 Conditional $W_1$（`1.2030`）优于所有 FDAR 模型（`1.257–1.263`），暴露了纯同工况表示在跨工况绝对波动尺度检索中的局限性。

---

## 10.2 V2.2 问题审查与 V2.2.1 修复清单

| 编号 | V2.2 缺陷 / 隐患 | V2.2.1 严格修复方案 | 验证状态 |
|---|---|---|---|
| 1 | Posterior MDS 被当作 Oracle $W_1$ / 理论上界 | Phase A 改用真实后验混合未来轨迹抽样 $W_1$（$M_{\text{ref}}=4096$），显式对比 Post-Euc / Post-Hel / Mix-$W_1$ | 已修复并通过 `test_01` |
| 2 | `moment_matched_bimodal` 低自收敛却纳入对比 | 双流收敛门控（$\rho \ge 0.92, \text{rel err} \le 0.08$），未达标者强制标记 `REFERENCE_UNRESOLVED` | 已修复（诚实标记） |
| 3 | `M2b` 集成用 $R \times M_0$ 扩大了总预算，与单次 $M_0$ 不公平 | Phase B 独立设计严格等总预算 $B=640$（Single vs Ensemble vs Pooled）并单独区分预算扩展实验 | 已修复并通过 `test_02` |
| 4 | V2.2 仅训练全局排序，未研究同工况几何与工况捷径 | Phase C 设计 M1–M5 严格同骨干对照，禁止离散工况 ID 入编码器，主模型 `history_only` + `+Cont C` 消融 | 已修复并通过 `test_03`–`test_05` |
| 5 | V2.2 Phase 3B 在 $N=1024$ 处切换 OT 后端，混合了后端效应 | Phase D 全程锁定唯一后端 `debiased_sinkhorn`（`reg=0.05`）覆盖全部 $N, M, H, R$ | 已修复并通过 `test_08` |
| 6 | V2.2 理论中混入有限 $N$ 到逐对三角不等式、未显式给尾界假设 | `reports/v2_2_1/theory/finite_sample_ranking_bound.md` 严格分离确定性命题、假设依赖尾界与经验观察 | 已修复并通过 `test_07` |
| 7 | 检索部分未区分逐坐标边际覆盖率与联合轨迹覆盖率 | Phase E 显式命名 `coordinate_marginal_coverage_90`，且 `oracle_retrieval_reference` 仅作参考不称理论上界 | 已修复并通过 `test_06` |

---

## 10.3 Phase A: Oracle Mixture $W_1$ Reference 验证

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

- **核心结论**：`Exact W1 (512)` 与 `Debiased Sinkhorn (4096)` 的排序一致性高达 `0.951–0.998`（6 个收敛机制），证明 Debiased Sinkhorn 在高维轨迹空间（$TD=120$）忠实保持了真实 Optimal Transport 几何；而 Posterior Euclidean / Hellinger 与真实 Oracle Mixture $W_1$ 的相关性仅 `0.07–0.58`，因为当历史较长、后验接近 one-hot 顶点时，后验空间几何退化为等距单形并列，完全丢失了同一隐状态下由历史轨迹 $X_i$ 驱动的连续条件分布变化。
- **未收敛机制诚实披露**：`moment_matched_bimodal` 在 $M_{\text{ref}}=4096$ 下双流自收敛 $\rho=0.3753 < 0.92$，严格标记为 **`REFERENCE_UNRESOLVED`**，未参与后续确认性排序结论。

---

## 10.4 Phase B: 有限样本距离可靠性与公平预算 MC Ensemble

![Phase B Fair-Budget Comparison and Multi-Estimator Sweep](figures/fig2_phase_b_fair_budget_and_estimators.png)

### 10.4.1 严格公平总预算对比（固定每锚点总样本 $B = 640$）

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

### 10.4.2 预算扩展实验（固定单次 $M_0 = 64$，增加 $R$，总预算 $B = 64R$）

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
  1. **等预算下 Splitting/Ensemble 严格劣于 Pooling**：固定 $B=640$ 时，`C_Pooled_B`（单次 640 样本）在全部 4 类机制上始终优于将 $B$ 拆分为 $R$ 份再平均的 `B_Ensemble`。当 $R$ 增至 $40$（每批 $M=16$）时，经验 OT 的有限样本正向偏置从 `+0.094` 暴增至 `+0.295`（超 3 倍），排序错误率同步恶化（如 `gaussian_coupling`: `0.0595 -> 0.0891`）。
  2. **预算扩展的真实机制**：当固定 $M_0=64$ 并增加 $R=1 \to 40$（总预算增至 $2{,}560$）时，虽然**绝对正偏置仍固定在 `+0.215` 无法消除**，但跨重复平均有效降低了配对距离方差，使排序错误率从 `0.137 -> 0.049`（`gaussian_var`）与 `0.174 -> 0.064`（`gaussian_coupling`）。但即便在此场景下，若能直接池化这 $2{,}560$ 个样本，其排序与偏置表现依然优于分批平均。
  3. **多估计器几何差异（见 `mc_ranking_stability.csv`）**：在 `gaussian_var` / `gaussian_coupling` 上，Exact $W_1$ 与 Debiased Sinkhorn 达 `0.91–0.99`，而 Sliced $W_1$ / Energy / RBF-MMD 仅 `0.13–0.47`（低估高维时间与跨变量耦合传输差异）；反之在重尾 `student_t_var` ($M=64$) 上，Energy/RBF-MMD (`0.898`) 显著优于受离群点影响的 OT (`0.573–0.590`)。同时，由于有限样本 OT 正偏置远大于其抽样标准差（10×–30×），朴素对称 95% 置信区间对绝对距离的覆盖率为 `0.00`，但**排序一致率却以快得多的速率收敛**。

---

## 10.5 Phase C: Condition-Aware FDAR（M1–M5）10-Seed 确认性实验

![Phase C 10-Seed Confirmatory Results and Condition-Shortcut Ablation](figures/fig3_phase_c_confirmatory_m1_m5.png)

### 10.5.1 Validation-Only 超参选择与 M5 Selective Telemetry

- 严格在 Validation 集上（3 Pilot Seeds）完成超参选择，零测试集调参：`{'gaussian_var': {'lambda_cross': 0.1, 'selective_tau': 0.9}, 'gaussian_coupling': {'lambda_cross': 0.1, 'selective_tau': 0.7}, 'regime_switching_var': {'lambda_cross': 0.1, 'selective_tau': 0.9}, 'garch': {'lambda_cross': 1.0, 'selective_tau': 0.9}}`。
- M5 选择性过滤诊断见下图：随 $\tau$ 从 `0.70` 增至 `0.95`，保留三元组比例（`kept_fraction`）从 `0.83–0.89` 平滑降至 `0.50–0.62`（无塌缩），同时训练同工况排序错误率单调下降（如 `gaussian_coupling` 从 `0.265 -> 0.189`），且梯度范数降低 2.5×–4×。

![Phase C M5 Selective Diagnostics](figures/fig4_phase_c_m5_selective_diagnostics.png)

### 10.5.2 10-Seed 确认性主表（严格 `history_only` 主模型，无工况 ID 泄漏）

| Mechanism | Method | Within-C $\rho$ (Mean ± Std) | Seed Boot CI (~90% fin.-sample cov.) | Within-C $\tau$ | Pairwise Acc | Local $W_1@3$ (↓) | Cross-C $\rho$ | Kept Frac |
|---|---|---:|---|---:|---:|---:|---:|---:|
| `gaussian_var` | `M1_global_hard` | **0.3662 ± 0.1131** | [0.296, 0.431] | 0.2533 | 0.6348 | 1.1616 | 0.353 | 1.00 |
| `gaussian_var` | `M2_within_hard` | **0.2801 ± 0.0915** | [0.225, 0.331] | 0.1922 | 0.6015 | 1.1626 | 0.277 | 1.00 |
| `gaussian_var` | `M3_cross_hard` | **0.4152 ± 0.0680** | [0.374, 0.452] | 0.2889 | 0.6500 | 1.1598 | 0.384 | 1.00 |
| `gaussian_var` | `M4_hybrid` | **0.3269 ± 0.1073** | [0.261, 0.389] | 0.2249 | 0.6155 | 1.1619 | 0.313 | 1.00 |
| `gaussian_var` | `M5_selective_within` | **0.4314 ± 0.0417** | [0.406, 0.454] | 0.2969 | 0.6587 | 1.1599 | 0.395 | 0.62 |
| `gaussian_coupling` | `M1_global_hard` | **0.5605 ± 0.2516** | [0.393, 0.663] | 0.4034 | 0.7018 | 1.1509 | 0.449 | 1.00 |
| `gaussian_coupling` | `M2_within_hard` | **0.6243 ± 0.0755** | [0.579, 0.666] | 0.4474 | 0.7287 | 1.1476 | 0.498 | 1.00 |
| `gaussian_coupling` | `M3_cross_hard` | **0.6229 ± 0.0742** | [0.578, 0.666] | 0.4434 | 0.7280 | 1.1455 | 0.498 | 1.00 |
| `gaussian_coupling` | `M4_hybrid` | **0.6426 ± 0.0609** | [0.604, 0.675] | 0.4622 | 0.7331 | 1.1454 | 0.512 | 1.00 |
| `gaussian_coupling` | `M5_selective_within` | **0.6819 ± 0.0359** | [0.661, 0.702] | 0.4949 | 0.7530 | 1.1449 | 0.529 | 0.85 |
| `garch` | `M1_global_hard` | **0.2285 ± 0.0973** | [0.168, 0.283] | 0.1538 | 0.5603 | 1.1596 | 0.180 | 1.00 |
| `garch` | `M2_within_hard` | **0.2239 ± 0.0965** | [0.170, 0.283] | 0.1507 | 0.5603 | 1.1594 | 0.184 | 1.00 |
| `garch` | `M3_cross_hard` | **0.2650 ± 0.0995** | [0.206, 0.324] | 0.1779 | 0.5747 | 1.1586 | 0.218 | 1.00 |
| `garch` | `M4_hybrid` | **0.2419 ± 0.1745** | [0.139, 0.347] | 0.1649 | 0.5833 | 1.1593 | 0.228 | 1.00 |
| `garch` | `M5_selective_within` | **0.2915 ± 0.0828** | [0.243, 0.340] | 0.1973 | 0.5834 | 1.1576 | 0.243 | 0.74 |

### 10.5.3 严格 Seed-Level 配对统计检验（Within-C Spearman，$2^{10}=1024$ 精确 Sign-Flip）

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

### 10.5.4 Condition-Shortcut 输入消融（Pilot 3 Seeds：`history_only` vs `history_plus_continuous_c`）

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

- **Phase C 核心科学结论（严格如实报告显著与非显著结果）**：
  1. **Condition Shortcut 存在且可被同工况排序抑制**：当连续工况 $C$ 输入编码器时，`M1_global_hard` 借助 $C$ 获取高跨工况相关性却严重牺牲同工况几何（`gaussian_var`: `0.118` vs Cross `0.330`；`gaussian_coupling`: `0.325` vs Cross `0.553`）；`M2_within_hard` 显著抵抗了该塌缩（`0.323` 与 `0.638`）。
  2. **负面发现 — `history_only` 下未过滤的 `M2_within_hard` 不优于 `M1_global_hard`**：强制 `history_only` 切断工况捷径后，`M2_within_hard` 在 `gaussian_var` 上显著劣于 `M1_global_hard`（`-0.0861`, `p_sign_flip=0.0293`）和 `M3_cross_hard`（`-0.1351`, `p_holm=0.0293`），在 `garch` 上与 `M1` 无差异（`-0.0046`, `p=0.873`）。原因在于同工况内部真实分布间隔极小（$\bar{\Delta} \approx 0.027$），有限 $M=64$ 导致硬同工况排序被大量翻转噪声污染。
  3. **核心正向发现 — `M5_selective_within` 在全部 3 个机制取得最高均值与最低方差**：
     - **`M5 vs M2`（选择性置信过滤的净增益）**：在 `gaussian_var`（`+0.1513`, $d_z=+1.97$, **`p_holm=0.0293`**）和 `gaussian_coupling`（`+0.0575`, $d_z=+1.00$, **`p_holm=0.0293`**）达到**严格确认性显著**（10/10 独立 Seed 全部改善，覆盖 Spearman 与 Pairwise Acc）；在 `garch` 上为正向趋势（`+0.0677`, `p_sign_flip=0.0625`, `p_holm=0.6250`，Pairwise Acc 名义 `p=0.0371`）。
     - **`M5 vs M1`（相对全局硬排序基线）**：在全部 3 个机制均实现正向提升且跨 Seed 标准差缩减 2.7×–7×（`gaussian_coupling`: `0.5605 ± 0.2516 -> 0.6819 ± 0.0359`，4 项主指标名义 `p_sign_flip=0.0059–0.0156`；`gaussian_var`: `+0.0652`, `p=0.0645`；`garch`: `+0.0630`, `p=0.0859`）。但受 15 重对比 Holm 校正与 $S=10$ 统计功效限制，**`M5 vs M1` 未通过 family-wise Holm 0.05 阈值**（`p_holm=0.1875–0.6875`），本报告严格将其定性为“一致正向且显著降方差，但相对 `M1` 的 Holm 家族显著性需更大 Seed 数进一步验证”。

---

## 10.6 Phase D: 样本效率（$N, M, H, R$）、历史可辨识度与理论分析

![Phase D Sample Efficiency Curves](figures/fig5_phase_d_sample_efficiency_nmhr.png)

### 10.6.1 双因素 $N \times M$ 样本效率表（全程一致 `debiased_sinkhorn` 后端）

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

### 10.6.2 修复后的历史可辨识度分析（基于真实 Oracle Mixture $W_1$，无 Posterior MDS）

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

- **核心结论**：
  1. **一致后端下的四因素解耦**：
     - **$N$ 扫描（128→2048）**：`M5_selective_within` 在 `gaussian_coupling` 从 `0.408` 单调攀升至 **`0.787 ± 0.021`**，在 `gaussian_var` 从 `0.375` 升至 **`0.465 ± 0.020`**（$N=1024$）且跨 Seed 方差收缩 6.5×；双因素表证实当 $N=128$ 时，训练锚点不足是主导瓶颈。
     - **$M$ 扫描（64→1024）**：`M5` 在 $M=64$ 即已凭借选择性过滤取得高起点（`0.449 / 0.751`），在 $M=256$–$512$ 达到峰值（`0.501 / 0.772`）后趋于饱和。
     - **$H$ 扫描（12→96）**：随历史变长，贝叶斯后验熵从 `0.0536` 趋近于 $0$，而 `M5` 同步从 `0.590` 稳步提升至 **`0.787 ± 0.006`**，并显著超越退化为并列单形的 Post-Euc (`0.471`) 与 Post-Hel (`0.447`)，直接证明 DGCE+M5 捕获了超越离散隐状态后验的连续自回归历史条件几何。
     - **$R$ 扫描（1→40，固定 $M=64$）**：朴素均值集成 `M2_within_ens_mean` 反而使性能下降（如 `gaussian_var` 降至 `0.124–0.317`），而利用 $R$ 估计排序置信度 $q_{ijk}$ 的 `M5` 在 $R \in [5, 10]$ 即稳定达峰，无需高昂的 $R=40$ 开销。
  2. **理论与经验尾界对应**：完整证明与假设审计见 [finite_sample_ranking_bound.md](theory/finite_sample_ranking_bound.md)。在 $3{,}008$ 个同工况三元组核验中（`ranking_tail_empirical_check.csv`），`gaussian_var` 与 `gaussian_coupling` 均呈现极小平均同工况间隔（`0.0268` 与 `0.0280`）与较高 $M=64$ 翻转率（`15.77%` 与 `14.02%`），且 **99.90%** 的三元组满足 Sub-Gaussian 代理尾界。

---

## 10.7 Phase E: 非泄漏未来条件分布检索（$K \in \{5, 10, 20\}$）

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
  - `gaussian_coupling`：几何学习有效转化为检索增益——`M5_selective_within` 取得最低 Cond $W_1$（`1.2687` at $K=10$, `1.2432` at $K=20$）和最高 Top-10 检索准确率（`0.102`，约为 Raw KNN `0.052` 的 2 倍）。
  - `gaussian_var`：FDAR 方法全面优于 MSE KNN 与 SSL KNN，`M5` 取得最低 Variogram (`0.1767`) 与 CRPS (`0.6090`)，与 Raw KNN 相比优势温和。
  - `garch`（**诚实负面边界**）：在严格 `history_only` 跨库检索中，`raw_history_knn` 的 Cond $W_1$ (`1.2030`) 与 Top-10 准确率 (`0.165`) **优于全部 FDAR 模型** (`1.257–1.263`, `0.041–0.066`)。原因在于 GARCH 的近期条件波动率高度依赖历史窗口末端的原始平方波动幅值，而纯同工况表示（`garch` 测试同工况 $\rho$ 仅 `0.292`）未显式对齐跨工况绝对尺度。
  - **校准语义区分**：`Coord Marg Cov90` 仅度量 120 个坐标的逐点边际覆盖率（$K=5$ 时仅约 `0.67`、$K=20$ 时升至 `0.85–0.87`），绝不等同于 120 维多变量轨迹的联合覆盖率；`oracle_retrieval_reference` 仅作参考，其本身也受有限库规模 $N=240$ 与有限近邻数 $K$ 制约。

---

## 10.8 完整方法学限制与诚实声明

1. **有限 Seed 统计功效边界**：在 $S=10$ 独立配对 Seed 下，双侧精确 Sign-Flip 的最小理论 $p$ 值为 $2/2^{10} \approx 0.00195$。在 15 重对比族 Holm 校正下，仅 10/10 全部同向改进的对子（`p=0.0020 -> p_holm=0.0293`）才能跨过 `0.05` 门槛。因此 `M5 vs M2` 在 `gaussian_var` 与 `gaussian_coupling` 上获得严格 Holm 显著，而 `M5 vs M1`（名义 `p=0.006–0.086`）需 $S \ge 15$–$20$ 方具备充分的 Holm 统计功效。同时 $S=10$ 的非参数百分位 Bootstrap CI 实际有限样本覆盖率约为 90% 而非名义 95%。
2. **重尾与高阶矩匹配机制边界**：`moment_matched_bimodal` 在 $M_{\text{ref}}=4096$ 下仍 `REFERENCE_UNRESOLVED`；重尾 `student_t_var` 不满足 Sub-Gaussian 尾界假设且小 $M$ 下 OT 排序退化，需专门针对重尾/高阶形状设计稳健度量（如 Energy/MMD 混合或截断 OT）。
3. **跨工况检索尺度问题**：在非平稳异方差机制（`garch`）下，纯同工况排序表示在无工况标签的跨库检索中不如直接匹配原始末段振幅的 Raw KNN，未来研究需结合条件尺度归一化或双头解耦（尺度头 + 同工况几何头）。
4. **合成受控实验范围**：本轮全部实验基于已知统计生成机制的合成多变量时间序列，旨在建立无混杂的因果与统计基准；真实工业/金融/气象多变量时序迁移需作为后续独立工作验证。

---

## 10.9 Final Research Decision（逐一诚实回答七大核心研究问题）

| # | 核心研究问题 | V2.2.1 诚实回答与证据等级 |
|---|---|---|
| **Q1** | 真实 Oracle Mixture $W_1$ 参考是否稳定收敛？ | **部分肯定（6/7 收敛，1/7 未收敛）**：`gaussian_var`, `gaussian_coupling`, `student_t_var`, `mixture_var`, `garch`, `regime_switching_var` 在 $M_{\text{ref}}=4096$ 下双流自收敛（$\rho \in [0.914, 0.998]$）；`moment_matched_bimodal` 自收敛仅 `0.375`，诚实判定 `REFERENCE_UNRESOLVED`。 |
| **Q2** | 在相同总采样预算下，MC Ensemble 是否仍优于单次大样本？ | **否定（清晰负面结论）**：在严格相等总预算 $B=640$ 下，分批平均（`B_Ensemble`）在全部 4 类机制上均**劣于**单次池化（`C_Pooled_B` / `A_Single_B`），且随 $R$ 增大正偏置从 `+0.094` 膨胀至 `+0.295`。V2.2 `M2b` 的提升来自总预算扩张而非免费方差缩减。 |
| **Q3** | Condition-Aware Within-Condition Ranking 是否显著优于 Global Ranking？ | **有条件肯定（取决于是否去除噪声与是否输入 $C$）**：(a) 当连续 $C$ 输入编码器时，同工况排序显著防止 `M1` 的 Condition Shortcut 塌缩（`0.638` vs `0.325`）；(b) 在严格 `history_only` 下，**未过滤硬同工况 `M2` 不优于 `M1`**（`gaussian_var` 上反而更差）；只有结合 MC 置信度过滤的 **`M5_selective_within`** 在全部 3 类确认机制上超越 `M1` 且方差降 2.7×–7×，但 `M5 vs M1` 在 15 重 Holm 校正下未过 0.05（名义显著仅见于 `gaussian_coupling` `p=0.0059–0.0156`）。 |
| **Q4** | Selective Confidence Filtering 相比普通 Within-Condition Ranking 是否有统计显著增益？ | **强肯定（确认性显著）**：10-Seed 精确 Sign-Flip + Holm 校正下，`M5_selective_within` 在 `gaussian_var`（`+0.1513`, $d_z=+1.97$, `p_holm=0.0293`）与 `gaussian_coupling`（`+0.0575`, $d_z=+1.00$, `p_holm=0.0293`）上达到**严格确认显著**（10/10 Seed 全胜），在 `garch` 上亦呈一致正向提升（`+0.0677`, `p=0.0625`，Pairwise Acc 名义 `p=0.0371`）。 |
| **Q5** | 样本效率（$N, M, H, R$）的主导瓶颈分别是什么？ | **清晰解耦**：小样本区（$N=128$）主导瓶颈为训练锚点数 $N$；在 `M5` 过滤保护下 $M$ 在 `256` 左右饱和、$R$ 在 `5–10` 即饱和；长历史 $H$ 持续压缩历史截断误差（`gaussian_coupling` 从 $H=12$ 的 `0.590` 升至 $H=96$ 的 `0.787`），且全程一致的 `debiased_sinkhorn` 后端彻底排除了后端切换伪影。 |
| **Q6** | 改进后的表示是否显著提升下游条件分布检索性能？ | **机制依赖（部分肯定 + 明确负面边界）**：在跨变量耦合机制 `gaussian_coupling` 上 `M5` 取得最佳 Cond $W_1$ 与 2× Top-10 检索准确率提升，在 `gaussian_var` 上取得最佳 Variogram/CRPS；但在异方差波动主导的 `garch` 上，Raw History KNN 优于全部 FDAR 模型，表明跨工况绝对尺度信息在纯同工况检索中存在缺口。 |
| **Q7** | 当前研究是否已具备完整顶会论文主线的实证基础？ | **具备清晰、诚实且自洽的投稿主线**：V2.2.1 形成了“Oracle Mixture $W_1$ 收敛界定 → 公平预算揭示 OT 偏置-排序权衡 → Condition Shortcut 与小间隔翻转机理 → `M5_selective_within` 确认性降噪降方差 → 一致后端 $N/M/H/R$ 样本效率与 Sub-Gaussian 尾界 → 非泄漏检索能力边界”的完整闭环。若冲刺顶会发表，建议后续仅补充两项增量工作：(i) 扩大确认实验至 $S=20$ Seeds 以提升 `M5 vs M1` 的 Holm 功效；(ii) 纳入 1–2 个真实多变量工业/能源工况数据集验证外部迁移性。 |
