# Theory 3 — Finite-Sample Generalization Bound Structure (Separating $N$, $M$, and $H$)

## 1. Strict Epistemic Classification
In accordance with rigorous academic standards, we explicitly distinguish:
- **`[Proven]`**: Exact algebraic or probability inequalities proved in full here.
- **`[Corollary of Known Theorem]`**: Direct consequences of published theorems (cited explicitly).
- **`[Research Conjecture / Structural Decomposition]`**: Composite generalization structure proposed for future formal proof (NOT claimed as an already-proved theorem).

---

## 2. Population vs. Empirical Pairwise/Triplet Ranking Risk

Let $\mathcal{F} = \{f_\theta : \mathcal{X} \times \mathcal{C} \to \mathbb{R}^{d_z}\}$ be the representation function class (e.g., DGCE with bounded spectral norms). For any triplet $t = (x_i, x_j, x_k)$ with true order label $y^*(t) = \mathbf{1}[W_1(P_i, P_j) < W_1(P_i, P_k)]$, define a bounded $L_\ell$-Lipschitz ranking surrogate loss $\ell(f_\theta(t), y) \in [0, B]$ (such as logistic soft cross-entropy truncated or evaluated on bounded-norm embeddings):
- **True population ranking risk**:
  $$R(\theta) := \mathbb{E}_{t}\bigl[\ell(f_\theta(t), y^*(t))\bigr].$$
- **Empirical risk on $N$ training anchors with $M$-sample noisy labels $\tilde y^{(M)}$**:
  $$\widehat R_{N,M}(\theta) := \frac{1}{|\mathcal{T}_N|} \sum_{t \in \mathcal{T}_N} \ell\bigl(f_\theta(t), \tilde y^{(M)}(t)\bigr).$$

---

## 3. Structural Finite-Sample Generalization Bound `[Research Conjecture / Structural Decomposition]`

Adding and subtracting the clean-label empirical risk $\widehat R_N^*(\theta) := \frac{1}{|\mathcal{T}_N|} \sum_{t \in \mathcal{T}_N} \ell(f_\theta(t), y^*(t))$ yields the exact algebraic split `[Proven]`:
$$
R(\theta) - \widehat R_{N,M}(\theta)
\;=\;
\underbrace{\bigl(R(\theta) - \widehat R_N^*(\theta)\bigr)}_{\text{Finite-}N\text{ generalization gap}}
\;+\;
\underbrace{\bigl(\widehat R_N^*(\theta) - \widehat R_{N,M}(\theta)\bigr)}_{\text{Finite-}M\text{ distance-label noise gap}}.
$$

Combining existing U-statistic ranking generalization theory (Clémençon, Lugosi & Vayatis 2008, *Annals of Statistics*) with bounded-loss label-noise perturbation motivates the following **target composite bound structure** `[Research Conjecture — NOT yet a formally proved theorem for deep DGCE]`:
$$
R(\theta)
\;\le\;
\widehat R_{N,M}(\theta)
\;+\;
\underbrace{\mathcal{E}_{\mathrm{sample}}(N, \delta)}_{\text{U-stat concentration } O(\sqrt{\log(1/\delta)/N})}
\;+\;
\underbrace{\mathcal{E}_{\mathrm{complexity}}(\mathcal{F}, N)}_{\text{Rademacher / covering number of } \mathcal{F}}
\;+\;
\underbrace{\mathcal{E}_{\mathrm{distance}}(M, d_{\mathrm{eff}}, \mu_\Delta)}_{\text{Label-flip rate driven by } \Delta_{ijk} \text{ vs } \epsilon_{\mathrm{MC}}(M)}.
$$

### Role of Each Term
1. **$\mathcal{E}_{\mathrm{sample}}(N, \delta)$** `[Corollary of Known Theorem]`: Because triplets $(i, j, k)$ drawn from $N$ i.i.d. anchors form a degree-3 U-statistic (not $N^3$ independent observations!), Hoeffding's U-statistic inequality gives concentration at rate $O(N^{-1/2})$ governed by the number of independent anchors $N$ (or independent condition groups $G$).
2. **$\mathcal{E}_{\mathrm{complexity}}(\mathcal{F}, N)$** `[Corollary of Known Theorem]`: Controlled by the empirical Rademacher complexity $\mathfrak{R}_N(\mathcal{G})$ of the pairwise distance class $\mathcal{G} = \{(x, x') \mapsto \|f_\theta(x) - f_\theta(x')\|_2\}$.
3. **$\mathcal{E}_{\mathrm{distance}}(M, d_{\mathrm{eff}}, \mu_\Delta)$** `[Proven upper bound on label-perturbation term]`: For any loss bounded by $B$,
   $$|\widehat R_N^*(\theta) - \widehat R_{N,M}(\theta)| \le B \cdot \frac{1}{|\mathcal{T}_N|} \sum_{t \in \mathcal{T}_N} \mathbf{1}\bigl[\tilde y^{(M)}(t) \ne y^*(t)\bigr].$$
   By Theory 2 (Proposition 1), the expected flip rate is bounded by the margin distribution $\mu_\Delta$:
   $$\mathbb{P}(\tilde y^{(M)}(t) \ne y^*(t)) \le \mathbb{P}(\Delta_t \le 2\epsilon_M) + \mathbb{P}(\epsilon_{\mathrm{dist}}(t) > \epsilon_M).$$
   Under high-dimensional empirical $W_1$ ($d = 120$), $\epsilon_M$ suffers from the $O(M^{-1/d_{\mathrm{eff}}})$ curse of dimensionality unless differential bias cancels across compared pairs.
4. **Role of History Length $H$**: $H$ enters implicitly through the **margin distribution $\mu_\Delta$**! Shorter $H$ or higher noise $\sigma_{\mathrm{obs}}$ blurs the posterior $P(S \mid X_{1:H})$, pushing true pairwise margins $\Delta_{ijk}$ toward $0$ and inflating $\mathbb{P}(\Delta_t \le 2\epsilon_M)$.

## 4. What Remains Open for Future Formal Proof
- Tight dimension-free bounds on the **differential bias** $|b_{ik}(M) - b_{ij}(M)|$ of empirical $W_1$ on structured Gaussian/GARCH time-series trajectories;
- Sharp minimax excess-risk rates for confidence-weighted soft ranking when weights $w_{ijk}$ are estimated from $R$ finite MC draws rather than exact oracle margin probabilities.
