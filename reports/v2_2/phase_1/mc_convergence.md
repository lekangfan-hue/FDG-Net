# Phase 1 — Finite-Sample Oracle Distance Estimation & MC Convergence

## 1. Experimental Protocol
- **5 Canonical Oracles**: `gaussian_temporal`, `gaussian_coupling`, `student_t`, `garch_clustering` (V2.2 Stationary-Marginal), `moment_matched_bimodal` (exact $\mathbb{E}[Y]=0, \operatorname{Cov}(Y)=\Sigma$ verified analytically to `< 1e-15`).
- **Fixed Within-Condition Anchor Bank**: 24 anchors per Oracle (8 per state, identical $C_0$, 276 anchor pairs), shared identically across all sample sizes $M$ and all 4 distance metrics.
- **Strictly Independent MC Streams**: `MC-A` (training), `MC-B` (pilot/validation), `MC-C` (high-precision reference `4096/8192/16384`), `MC-D` (`n_reps=20` repeated uncertainty evaluation).
- **Metric Non-Conflation**: Each metric ($W_1$ Exact LSA, Sinkhorn $W_1$, Sliced $W_1$, Energy Distance, RBF-MMD) is evaluated strictly against **its own** self-converged reference geometry; Sinkhorn is explicitly labeled `sinkhorn_w1` (never `exact_w1`).

## 2. $M_{90}$ Threshold Table (Minimum $M$ Reaching $\rho \ge 0.90$ for Two Consecutive Sizes)

| Oracle | Exact $W_1$ (LSA, $\le 512$) | Sinkhorn $W_1$ ($\text{reg}=0.05$) | Sliced $W_1$ ($L=256$) | Energy Distance | RBF-MMD (Median BW) |
|---|---:|---:|---:|---:|---:|
| `gaussian_temporal` | 64 | 64 | 64 | 32 | 32 |
| `gaussian_coupling` | 64 | 64 | 128 | 128 | 128 |
| `student_t` | NA | 1024 | 128 | 128 | 128 |
| `garch_clustering` | 32 | 32 | 128 | 64 | 64 |
| `moment_matched_bimodal` | NA | NA | NA | NA | NA |

## 3. High-Precision Reference Self-Convergence Audit

| Oracle | Metric | Check 1 | Check 2 | Reference Stable? |
|---|---|---|---|---|
| `gaussian_temporal` | `sliced_w1_256` | 4096_vs_8192: 0.9995 | 8192_vs_16384: 0.9997 | Yes |
| `gaussian_temporal` | `energy_distance` | 4096_vs_8192: 0.9996 | 8192_vs_16384: 0.9998 | Yes |
| `gaussian_temporal` | `rbf_mmd_med` | 4096_vs_8192: 0.9996 | 8192_vs_16384: 0.9998 | Yes |
| `gaussian_temporal` | `sinkhorn_w1_reg0.05` | 1024_vs_2048: 0.9947 | 2048_vs_4096: 0.9940 | Yes |
| `gaussian_temporal` | `exact_w1_lsa` | 512_repA_vs_512_repB: 0.9796 | exact512_vs_sinkhorn4096: 0.9878 | Yes |
| `gaussian_coupling` | `sliced_w1_256` | 4096_vs_8192: 0.9974 | 8192_vs_16384: 0.9983 | Yes |
| `gaussian_coupling` | `energy_distance` | 4096_vs_8192: 0.9973 | 8192_vs_16384: 0.9987 | Yes |
| `gaussian_coupling` | `rbf_mmd_med` | 4096_vs_8192: 0.9974 | 8192_vs_16384: 0.9987 | Yes |
| `gaussian_coupling` | `sinkhorn_w1_reg0.05` | 1024_vs_2048: 0.9922 | 2048_vs_4096: 0.9960 | Yes |
| `gaussian_coupling` | `exact_w1_lsa` | 512_repA_vs_512_repB: 0.9688 | exact512_vs_sinkhorn4096: 0.9817 | Yes |
| `student_t` | `sliced_w1_256` | 4096_vs_8192: 0.9971 | 8192_vs_16384: 0.9989 | Yes |
| `student_t` | `energy_distance` | 4096_vs_8192: 0.9980 | 8192_vs_16384: 0.9992 | Yes |
| `student_t` | `rbf_mmd_med` | 4096_vs_8192: 0.9980 | 8192_vs_16384: 0.9992 | Yes |
| `student_t` | `sinkhorn_w1_reg0.05` | 1024_vs_2048: 0.9267 | 2048_vs_4096: 0.9460 | Yes |
| `student_t` | `exact_w1_lsa` | 512_repA_vs_512_repB: 0.7997 | exact512_vs_sinkhorn4096: 0.9003 | NO (Unstable) |
| `garch_clustering` | `sliced_w1_256` | 4096_vs_8192: 0.9986 | 8192_vs_16384: 0.9992 | Yes |
| `garch_clustering` | `energy_distance` | 4096_vs_8192: 0.9989 | 8192_vs_16384: 0.9993 | Yes |
| `garch_clustering` | `rbf_mmd_med` | 4096_vs_8192: 0.9987 | 8192_vs_16384: 0.9992 | Yes |
| `garch_clustering` | `sinkhorn_w1_reg0.05` | 1024_vs_2048: 0.9966 | 2048_vs_4096: 0.9984 | Yes |
| `garch_clustering` | `exact_w1_lsa` | 512_repA_vs_512_repB: 0.9899 | exact512_vs_sinkhorn4096: 0.9932 | Yes |
| `moment_matched_bimodal` | `sliced_w1_256` | 4096_vs_8192: 0.1402 | 8192_vs_16384: 0.2178 | NO (Unstable) |
| `moment_matched_bimodal` | `energy_distance` | 4096_vs_8192: 0.0018 | 8192_vs_16384: 0.0812 | NO (Unstable) |
| `moment_matched_bimodal` | `rbf_mmd_med` | 4096_vs_8192: 0.0180 | 8192_vs_16384: 0.0729 | NO (Unstable) |
| `moment_matched_bimodal` | `sinkhorn_w1_reg0.05` | 1024_vs_2048: 0.2831 | 2048_vs_4096: 0.4322 | NO (Unstable) |
| `moment_matched_bimodal` | `exact_w1_lsa` | 512_repA_vs_512_repB: -0.0611 | exact512_vs_sinkhorn4096: 0.1246 | NO (Unstable) |

## 4. Key Scientific Findings (Answering Phase 1 Questions)
- **Temporal & Coupling**: Exact $W_1$ and Sinkhorn $W_1$ converge rapidly (check `oracle_distance_metrics.csv` for exact SNR & Top-5 Overlap curves).
- **Student-t & GARCH**: Higher variance requires larger $M$ for reliable distance ranking; GARCH benefits strongly from trajectory-level conditional variance signal, while pure Student-t innovation tails require larger $M$ or kernel/sliced metrics.
- **Moment-Matched Bimodal (`E[Y]=0, Cov(Y)=Sigma`)**: Directly exposes the finite-sample geometry bottleneck — check Reference Self-Convergence and `M_90` above to see which metrics (if any) reliably separate strictly moment-matched bimodality at $M \le 2048$!
