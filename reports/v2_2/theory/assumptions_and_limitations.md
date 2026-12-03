# Theory 4 — Assumptions, Scope, and Theoretical Limitations

## 1. Explicit Assumptions Behind V2.2 Statistical & Theoretical Claims

| Component | Required Assumption | Consequence if Violated |
|---|---|---|
| Exact Seed-Level Sign-Flip Test ($2^S$) | Paired seed differences $\Delta_s$ are independent and sign-symmetric / exchangeable under $H_0$. | Asymmetric heavy-tailed seed outliers could affect power; mitigated via exact Wilcoxon signed-rank sensitivity check. |
| Stationary GARCH Marginal Posterior | Conditionally independent variables given $S$, with burn-in matching stationary initial variance $\pi_{\mathrm{stat}}(\sigma_1^2 \mid S)$. | Cross-variable volatility spillovers would require multivariate GARCH particle filtering. |
| Ranking Stability Margin ($\Delta_{ijk} > 2\epsilon$) | Bounded per-pair estimation error $|\widehat d - d| \le \epsilon$. | Heavy-tailed $W_1$ (Student-$t$) lacks sub-Gaussian tails, yielding slower concentration and higher $M_{90}$. |
| Confidence-Weighted Soft Ranking | $\hat q_{ijk}$ concentrates around $q_{ijk}^* = \mathbb{P}(\widehat d_{ij}^{(M)} < \widehat d_{ik}^{(M)})$, and differential bias does not flip the mean ordering. | If finite-sample bias reverses the true order (e.g., severe effective-dimension mismatch), larger $R$ at fixed small $M$ cannot fix systematic bias. |
| Real-World Data (ECL / PEMS) | No analytic Oracle conditional distribution $P(Y \mid X, C)$ exists. | Conditional $W_1$ CANNOT be reported on real data; only strictly proper forecast scores (Energy Score, Variogram Score, CRPS, Coverage) on held-out future realizations are valid. |

## 2. Core Theoretical Limitations Identified in V2.2
1. **Curse of Dimensionality in $Y \in \mathbb{R}^{120}$**: Empirical $W_1$ converges at $O(M^{-1/d_{\mathrm{eff}}})$, NOT $O(M^{-1/2})$. For strictly moment-matched high-order distributions (`moment_matched_bimodal`, $\mathbb{E}[Y]=0, \operatorname{Cov}(Y)=\Sigma$), global L2 $W_1$, Sliced $W_1$, Energy Distance, and median-bandwidth MMD fail to stabilize even at $M = 16,384$; only localized small-bandwidth RBF-MMD ($0.25\times$ median) begins to resolve mode geometry.
2. **Sample-Size Triplet $(N, M, H)$ Non-Interchangeability**: Increasing training anchors $N$ cannot compensate for non-converged MC labels ($M$ too small) or unidentifiable history windows ($H$ too short / $\sigma_{\mathrm{obs}}$ too large).
3. **Exploratory Power Limit at $S = 5$ Seeds**: Any two-sided exact seed-level test with $S=5$ has minimum achievable $p = 2/32 = 0.0625 > 0.05$; confirmatory claims require $S \ge 10$ independent seeds.
