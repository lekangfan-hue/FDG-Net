# Theory 2 — Finite-Sample Ranking Stability Conditions

## 1. Deterministic Margin Condition for Zero Ranking Flip `[Proven]`

Consider a triplet $(i, j, k)$ with true future distribution distances $d_{ij} = W_1(P_i, P_j)$ and $d_{ik} = W_1(P_i, P_k)$ satisfying $d_{ij} < d_{ik}$. Define the **true distance margin**:
$$
\Delta_{ijk} := d_{ik} - d_{ij} > 0.
$$

**Proposition 1 (Sufficient Condition for Order Preservation).** `[Proven]`
Suppose the finite-sample estimators satisfy $|\widehat d_{ij}^{(M)} - d_{ij}| \le \epsilon$ and $|\widehat d_{ik}^{(M)} - d_{ik}| \le \epsilon$. If
$$
\Delta_{ijk} > 2\epsilon,
$$
then the estimated ordering strictly preserves the true ordering: $\widehat d_{ij}^{(M)} < \widehat d_{ik}^{(M)}$.

*Proof.*
$$
\widehat d_{ik}^{(M)} - \widehat d_{ij}^{(M)}
= (d_{ik} - d_{ij}) + (\widehat d_{ik}^{(M)} - d_{ik}) - (\widehat d_{ij}^{(M)} - d_{ij})
\ge \Delta_{ijk} - |\widehat d_{ik}^{(M)} - d_{ik}| - |\widehat d_{ij}^{(M)} - d_{ij}|
\ge \Delta_{ijk} - 2\epsilon > 0. \qquad \square
$$

---

## 2. Probabilistic Ranking Flip Bound & Empirical Confidence Concentration `[Corollary of Known Theorem]`

In practice, $\widehat d_{ij}^{(M)}$ is random with variance $\sigma_{ij}^2(M)$ and finite-sample bias $b_{ij}(M) := \mathbb{E}[\widehat d_{ij}^{(M)}] - d_{ij}$. Define the **bias-shifted effective margin**:
$$
\widetilde{\Delta}_{ijk}(M) := \mathbb{E}[\widehat d_{ik}^{(M)} - \widehat d_{ij}^{(M)}] = \Delta_{ijk} + \bigl(b_{ik}(M) - b_{ij}(M)\bigr).
$$

**Remark 1 (Bias Cancellation vs. Bias Distortion).** `[Proven / Structural Insight]`
- When two pairs $(i, j)$ and $(i, k)$ have similar intrinsic effective dimension ($b_{ik}(M) \approx b_{ij}(M)$), the large high-dimensional positive bias of empirical $W_1$ largely cancels in the difference $\widehat d_{ik}^{(M)} - \widehat d_{ij}^{(M)}$! This explains our Phase 1 empirical discovery that **ranking convergence (`Spearman > 0.96` at $M=64$)** occurs orders of magnitude faster than **absolute distance convergence** (`Rel Err ~ 0.10–0.25`) on Temporal and Coupling!
- Conversely, when true $\Delta_{ijk}$ is tiny relative to sampling noise $\sigma(M)$ — as in `moment_matched_bimodal` where $\mathbb{E}[Y]=0$ and $\operatorname{Cov}(Y)=\Sigma$ match identically — $\widetilde{\Delta}_{ijk}(M) / \sigma(M) \ll 1$, so the flip probability approaches $1/2$.

**Proposition 2 (Hoeffding Concentration for Empirical Ranking Confidence $\hat q_{ijk}$).** `[Corollary of Known Theorem]`
Let $q_{ijk}^* := \mathbb{P}(\widehat d_{ij}^{(M)} < \widehat d_{ik}^{(M)})$ denote the true population probability that an $M$-sample estimate preserves the order of $(i, j, k)$. Given $R$ independent MC replicates and $\hat q_{ijk}^{\mathrm{raw}} = \frac{1}{R}\sum_{r=1}^R \mathbf{1}[\widehat d_{ij}^{(r)} < \widehat d_{ik}^{(r)}]$, Hoeffding's inequality yields for all $t > 0$:
$$
\mathbb{P}\!\left(\bigl|\hat q_{ijk}^{\mathrm{raw}} - q_{ijk}^*\bigr| \ge t\right) \;\le\; 2\exp(-2 R t^2).
$$
For $R = 20$, the standard error is at most $\frac{1}{2\sqrt{R}} \approx 0.112$; for $R = 50$, at most $0.071$.
*(Strict terminology note: $\hat q_{ijk}$ is an empirical Monte Carlo frequency estimate of $q_{ijk}^*$, NOT a Bayesian posterior over the true order.)*

---

## 3. Why Confidence-Weighted Soft Ranking Mitigates Noisy Supervision `[Structural Motivation + Conjecture]`

Define the noisy hard label $\tilde y_{ijk} = \mathbf{1}[\widehat d_{ij}^{(1)} < \widehat d_{ik}^{(1)}] \in \{0, 1\}$ vs. the soft target $\hat q_{ijk}$ weighted by $w_{ijk} = |2\hat q_{ijk} - 1|$.
- **Ambiguous regime ($\Delta_{ijk} \ll \sigma(M) \Rightarrow q_{ijk}^* \approx 0.5$)**: Hard ranking forces deterministic $+1/-1$ gradients with ~50% label flip rate (pure gradient noise), whereas $w_{ijk} = |2\hat q_{ijk} - 1| \to 0$ automatically attenuates gradient variance on non-identifiable triplets.
- **High-margin regime ($\Delta_{ijk} \gg 2\sigma(M) \Rightarrow q_{ijk}^* \to 1$)**: Both $w_{ijk} \to 1$ and $\hat q_{ijk} \to 1$, recovering full ranking supervision.
- **Limitation (Bias Not Removed by Re-Sampling $M$)**: Notice that $\hat q_{ijk}$ estimates $q_{ijk}^* = \mathbb{P}(\widehat d_{ij}^{(M)} < \widehat d_{ik}^{(M)})$, NOT $\mathbf{1}[d_{ij} < d_{ik}]$ directly! If systematic finite-sample bias reverses the mean ordering ($\widetilde{\Delta}_{ijk}(M) < 0$ while $\Delta_{ijk} > 0$), increasing $R$ at fixed small $M$ cannot eliminate systematic bias — only increasing $M$ or changing the distance metric can.
