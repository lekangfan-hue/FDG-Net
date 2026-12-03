# Theory 1 — Finite-Sample Distribution Distance & Representation Error Decomposition

## 1. Setup and Notation
Let $\mathcal{X} \subset \mathbb{R}^{H \times D_x}$ be the space of observable history windows, $\mathcal{C} \subset \mathbb{R}^q$ be external operating conditions, and $\mathcal{Y} = \mathbb{R}^{T \times D_y} \cong \mathbb{R}^d$ (here $d = T \cdot D_y = 120$) be the future trajectory space endowed with normalized Euclidean ground metric $c(y, y') = \|y - y'\|_2 / \sqrt{d}$.
For each historical context $x_i = (X_i, C_i)$:
- $P_i = P(Y \mid X_i, C_i) \in \mathcal{P}_1(\mathcal{Y})$ is the true future conditional distribution;
- $\widehat P_i^{(M)} = \frac{1}{M} \sum_{m=1}^M \delta_{Y_i^{(m)}}$ is its $M$-sample Monte Carlo empirical measure;
- $d(P_i, P_j) = W_1(P_i, P_j)$ is the true Wasserstein-1 distance, and $\widehat d_{ij}^{(M)} = W_1(\widehat P_i^{(M)}, \widehat P_j^{(M)})$ is the finite-sample empirical estimate;
- $d_Z(i, j) = \|f_\theta(x_i) - f_\theta(x_j)\|_2$ is the learned representation distance.

---

## 2. Basic Distance Error Decomposition `[Proven]`

**Proposition 1 (Triangle Inequality Decomposition).** Define the finite-sample distance estimation error $\epsilon_{\mathrm{dist}}(i, j) := |\widehat d_{ij}^{(M)} - d(P_i, P_j)|$ and the empirical representation fitting error $\epsilon_{\mathrm{repr}}(i, j) := |d_Z(i, j) - \widehat d_{ij}^{(M)}|$. Then for every pair $(i, j)$:
$$
\bigl|d_Z(i, j) - d(P_i, P_j)\bigr| \;\le\; \epsilon_{\mathrm{repr}}(i, j) + \epsilon_{\mathrm{dist}}(i, j).
$$
*Proof.* Immediate from the triangle inequality on $\mathbb{R}$:
$|d_Z(i, j) - d(P_i, P_j)| = |(d_Z(i, j) - \widehat d_{ij}^{(M)}) + (\widehat d_{ij}^{(M)} - d(P_i, P_j))| \le |d_Z(i, j) - \widehat d_{ij}^{(M)}| + |\widehat d_{ij}^{(M)} - d(P_i, P_j)|$. $\square$

---

## 3. Fine-Grained Decomposition Separating $M$ and $H$ `[Proven]`

When $P_i = P(Y \mid X_i, C_i)$ is generated from an unobserved latent regime $S_i$ via the exact Bayesian posterior mixture $P(Y \mid X_i, C_i) = \sum_s P(S_i = s \mid X_i) P(Y \mid S_i = s, C_i)$, the estimation error $\epsilon_{\mathrm{dist}}(i, j)$ further splits into **sampling error** (governed by $M$) and **numerical OT approximation error** (if an entropic solver such as Sinkhorn $\widehat d_{ij}^{(M,\varepsilon)}$ is used):

**Proposition 2 (Wasserstein Sampling + Solver Decomposition).** `[Proven]`
$$
\bigl|\widehat d_{ij}^{(M,\varepsilon)} - W_1(P_i, P_j)\bigr|
\;\le\;
\underbrace{W_1(\widehat P_i^{(M)}, P_i) + W_1(\widehat P_j^{(M)}, P_j)}_{\text{Monte Carlo sampling error } \epsilon_{\mathrm{MC}}(M)}
\;+\;
\underbrace{\bigl|\widehat d_{ij}^{(M,\varepsilon)} - W_1(\widehat P_i^{(M)}, \widehat P_j^{(M)})\bigr|}_{\text{Numerical solver error } \epsilon_{\mathrm{num}}(\varepsilon)}.
$$
*Proof.* By the metric triangle inequality for $W_1$, $|W_1(\widehat P_i^{(M)}, \widehat P_j^{(M)}) - W_1(P_i, P_j)| \le W_1(\widehat P_i^{(M)}, P_i) + W_1(\widehat P_j^{(M)}, P_j)$. Adding and subtracting $W_1(\widehat P_i^{(M)}, \widehat P_j^{(M)})$ yields the result. For exact linear sum assignment (LSA), $\epsilon_{\mathrm{num}} = 0$. $\square$

---

## 4. High-Dimensional Dimensionality Dependence (`d = 120`) `[Corollary of Known Theorem]`

**Remark 1 (No Universal $M^{-1/2}$ Rate for Empirical $W_1$ in $\mathbb{R}^{120}$).**
By Fournier & Guillin (2015, *Probab. Theory Relat. Fields*, Theorem 1) and Weed & Bach (2019, *Bernoulli*), for a distribution $P$ on $\mathbb{R}^d$ with finite $q$-th moment ($q > 1$) and intrinsic/ambient dimension $d > 2$:
$$
\mathbb{E}\bigl[W_1(\widehat P^{(M)}, P)\bigr] \;\lesssim\; M^{-1/d_{\mathrm{eff}}},
$$
where $d_{\mathrm{eff}} \le d$ is the upper Wasserstein dimension of the support of $P$.
- **Critical implication for $Y \in \mathbb{R}^{120}$**: One CANNOT assume the parametric $M^{-1/2}$ rate for empirical $W_1$! Even when trajectories exhibit temporal/cross-variable smoothness (lowering $d_{\mathrm{eff}}$ below 120), the self-distance bias $\mathbb{E}[W_1(\widehat P^{(M)}, \widehat P'^{(M)})] \approx c \cdot M^{-1/d_{\mathrm{eff}}}$ decays very slowly with $M$ — directly matching our Phase 1 empirical null-bias curves (`1.13 -> 0.99` from $M=32$ to $512$).
- By contrast, **Sliced Wasserstein $SW_1$**, **Energy Distance**, and **RBF-MMD** achieve dimension-free $O(M^{-1/2})$ sample convergence rates (`[Corollary of Known Theorem]`: Gretton et al. 2012; Székely & Rizzo 2013; Nadjahi et al. 2020), albeit measuring *different* probability divergences than $W_1$.

## 5. Historical Information Bottleneck ($H$ and Noise $\sigma_{\mathrm{obs}}$) `[Empirical Observation]`
Distinct from $\epsilon_{\mathrm{dist}}(M)$, finite history length $H$ and observation noise $\sigma_{\mathrm{obs}}$ contract the Bayesian posterior $\pi(X_i) = P(S \mid X_i)$ toward the prior, shrinking the true inter-context distribution distances $W_1(P_i, P_j)$ themselves! Consequently, even with $M \to \infty$, historical identifiability imposes an irreducible statistical upper bound measured by our Phase 2 Oracle Posterior Reference.
