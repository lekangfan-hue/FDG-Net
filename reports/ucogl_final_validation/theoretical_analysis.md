# Theoretical Analysis of UCOGL
## From Finite-Sample Distance Estimation Error to Geometry Learning Generalization Risk

All probability statements are conditional on fixed target histories and conditions unless the theorem explicitly averages over training groups. The experiment reports distinguish model-based simulations and diagnostics from the guarantees below.

---

## 1. Unified Logic Chain & Notation

We establish a complete four-link theoretical chain connecting finite-sample trajectory sampling to deep conditional distribution geometry learning:

$$
\underbrace{\text{Theorem 1}}_{\text{Distance Error Decomposition}}
\;\Longrightarrow\;
\underbrace{\text{Theorem 2}}_{\text{Ranking Error Probability}}
\;\Longrightarrow\;
\underbrace{\text{Theorem 3}}_{\text{Hoeffding Reliability Lower Bound}}
\;\Longrightarrow\;
\underbrace{\text{Theorem 4}}_{\text{Shared-Anchor Generalization Risk}}
$$

### Notation
- Observable history window $X_i \in \mathbb{R}^{H \times D}$, ideal infinite history $X_i^\infty$, observable condition covariate $C_i \in \mathbb{R}^q$, future trajectory $Y_i \in \mathbb{R}^{T \times D}$.
- True finite-history conditional distribution $P_{H,i} := P(Y \mid X_i, C_i)$, ideal infinite-history distribution $P_{\infty,i} := P(Y \mid X_i^\infty, C_i)$, estimated conditional model distribution $\tilde{P}_{H,i}$ (in controlled Oracle benchmarks $\tilde{P}_{H,i} = P_{H,i}$).
- Injective temporal-difference transform $\Psi(Y) = D_\Psi^{-1/2}[\sqrt{\alpha_0}\tilde{Y}, \sqrt{\alpha_1}\Delta_1\tilde{Y}, \dots, \sqrt{\alpha_L}\Delta_L\tilde{Y}]^\top$ with $\alpha_0 > 0$.
- Population Trajectory-Aware Energy Distance: $d_H(i, j) := \mathcal{E}_\Psi(P_{H,i}, P_{H,j})$ and $d_\infty(i, j) := \mathcal{E}_\Psi(P_{\infty,i}, P_{\infty,j})$.
- Finite-sample V-statistic estimate from $M$ i.i.d. draws: $\hat{d}_{H,M}^{(r)}(i, j) := \widehat{\mathcal{E}}_\Psi(\mathcal{S}_i^{(r)}, \mathcal{S}_j^{(r)})$ for independent replicates $r = 1, \dots, R$.
- Embedding distance: $d_Z(i, j) := \|f_\theta(X_i, C_i) - f_\theta(X_j, C_j)\|_2 / \sqrt{d}$ with bounded embedding norm $\|f_\theta(X, C)\|_2 \le B_Z$.

### Lemma 0 (Metricity of $\mathcal{E}_\Psi$ — Székely & Rizzo)
Assume $\mathbb{E}_{P}[\|\Psi(Y)\|_2] < \infty$ for all distributions in class $\mathcal{P}_1$. Since $\alpha_0 > 0$ renders $\Psi$ injective and $(u, v) \mapsto \|u - v\|_2$ is strictly conditionally negative definite on $\mathbb{R}^{D_\Psi}$, $\mathcal{E}_\Psi(P, Q)$ is a **strict metric** on $\mathcal{P}_1$: it is non-negative, symmetric, satisfies $\mathcal{E}_\Psi(P, Q) = 0 \iff P = Q$, and obeys the triangle inequality $\mathcal{E}_\Psi(P, Q) \le \mathcal{E}_\Psi(P, R) + \mathcal{E}_\Psi(R, Q)$. $\square$

---

## 2. Theorem 1: Finite-Sample Distribution Distance Error Decomposition

### Assumptions
- **(A1.1)** All conditional distributions $P_{\infty,i}, P_{H,i}, \tilde{P}_{H,i}$ belong to $\mathcal{P}_1$ (finite first moment in $\Psi$-space).

### Statement (Pointwise Decomposition)
For any fixed encoder $f_\theta$ and any anchor pair $(i, j)$:

$$
\begin{aligned}
\big|d_Z(i,j) - d_\infty(i,j)\big|
\le\;&
\underbrace{\big|d_Z(i,j) - \hat{d}_{H,M}(i,j)\big|}_{\text{(I) Deep Representation Residual}}
+ \underbrace{\big|\hat{d}_{H,M}(i,j) - \mathcal{E}_\Psi(\tilde{P}_{H,i}, \tilde{P}_{H,j})\big|}_{\text{(II) Finite-}M\text{ MC Estimation Error}} \\
&+ \underbrace{\big|\mathcal{E}_\Psi(\tilde{P}_{H,i}, \tilde{P}_{H,j}) - d_H(i,j)\big|}_{\text{(III) Conditional Distribution Estimation Error}}
+ \underbrace{\big|d_H(i,j) - d_\infty(i,j)\big|}_{\text{(IV) History Truncation Error}}.
\end{aligned}
$$

Moreover, by Lemma 0 (metric triangle inequality for $\mathcal{E}_\Psi$), Terms (III) and (IV) are bounded respectively by single-anchor distributional discrepancies:

$$
\big|\mathcal{E}_\Psi(\tilde{P}_{H,i}, \tilde{P}_{H,j}) - d_H(i,j)\big|
\le \mathcal{E}_\Psi(\tilde{P}_{H,i}, P_{H,i}) + \mathcal{E}_\Psi(\tilde{P}_{H,j}, P_{H,j}),
$$

$$
\big|d_H(i,j) - d_\infty(i,j)\big|
\le \mathcal{E}_\Psi(P_{H,i}, P_{\infty,i}) + \mathcal{E}_\Psi(P_{H,j}, P_{\infty,j}).
$$

### Proof
Add and subtract $\hat{d}_{H,M}(i,j)$, $\mathcal{E}_\Psi(\tilde{P}_{H,i}, \tilde{P}_{H,j})$, and $d_H(i,j)$ inside $|d_Z(i,j) - d_\infty(i,j)|$, then apply the real triangle inequality three times to obtain the four-term bound. For Term (IV), Lemma 0 yields:
$$
\mathcal{E}_\Psi(P_{H,i}, P_{H,j}) \le \mathcal{E}_\Psi(P_{H,i}, P_{\infty,i}) + \mathcal{E}_\Psi(P_{\infty,i}, P_{\infty,j}) + \mathcal{E}_\Psi(P_{\infty,j}, P_{H,j}),
$$
and swapping the roles of $H$ and $\infty$ yields the reverse inequality, establishing $|d_H(i,j) - d_\infty(i,j)| \le \mathcal{E}_\Psi(P_{H,i}, P_{\infty,i}) + \mathcal{E}_\Psi(P_{H,j}, P_{\infty,j})$. The identical argument yields the bound for Term (III). $\square$

### Scope & Separation from Training Sample Size $N$
- Term (III) is zero when the sampler implements the stipulated conditional law. For a conditional generator fitted from histories with one observed future each, this term can be nonzero. Cross-fitting limits information reuse and does not bound the term.
- **Strict Separation**: Theorem 1 is a **pointwise deterministic decomposition** for a fixed encoder $f_\theta$. Statistical generalization error induced by finite training anchor count $N = G \times A$ does NOT enter as an additive fifth term in Theorem 1; it is analyzed rigorously at the expected risk level in **Theorem 4**.

---

## 3. Theorem 2: Finite-Sample Ranking Error Probability

Consider any within-condition triplet $(i, j, k)$ ($C_i = C_j = C_k$) with true finite-history distance margin:

$$
\Delta_{ijk} := d_H(i, k) - d_H(i, j) > 0.
$$

For $R$ independent MC replicates $r = 1, \dots, R$ (each of sample size $M$), define the replicate margin $\hat{\Delta}_{ijk}^{(r)} := \hat{d}_{H,M}^{(r)}(i, k) - \hat{d}_{H,M}^{(r)}(i, j)$ and the $R$-replicate mean margin $\bar{\Delta}_{ijk}^{(R)} := \frac{1}{R}\sum_{r=1}^{R} \hat{\Delta}_{ijk}^{(r)}$. Define the finite-sample margin bias:

$$
b_{ijk} := \Delta_{ijk} - \mathbb{E}\big[\hat{\Delta}_{ijk}^{(r)}\big]
= \big(\mathbb{E}[\hat{d}_{H,M}^{(r)}(i,j)] - d_H(i,j)\big) - \big(\mathbb{E}[\hat{d}_{H,M}^{(r)}(i,k)] - d_H(i,k)\big).
$$

### Assumptions
- **(A2.1 Independence across Replicates)**: $\mathcal{S}^{(1)}, \dots, \mathcal{S}^{(R)}$ are mutually independent across $r = 1, \dots, R$ (enforced by disjoint RNG seed streams in `fdgnet/ucogl/mc_supervision.py`). Note that within a single replicate $r$, $\hat{d}_{H,M}^{(r)}(i,j)$ and $\hat{d}_{H,M}^{(r)}(i,k)$ share anchor cloud $\mathcal{S}_i^{(r)}$ and are **not** assumed independent; their covariance is absorbed into the triplet variance proxy $v_{ijk}(M)$.
- **(A2.2 Sub-Gaussian Concentration)**: The centered single-replicate margin fluctuation $\xi_{ijk}^{(r)} := \mathbb{E}[\hat{\Delta}_{ijk}^{(r)}] - \hat{\Delta}_{ijk}^{(r)}$ is sub-Gaussian with variance proxy $v_{ijk}(M) > 0$:
  $$
  \forall \lambda > 0, \qquad \mathbb{E}\big[\exp(\lambda \xi_{ijk}^{(r)})\big] \le \exp\!\left(\frac{\lambda^2 v_{ijk}(M)}{2}\right).
  $$
  *Sufficient condition for the square-root distance*: Suppose $\|\Psi(Y)\|_2\le L_\Psi$. The negative-type Euclidean distance induces a feature map $\varphi$ with $\|\varphi(u)-\varphi(v)\|_{\mathcal H}^2=\|u-v\|$. Hence $\widehat{\mathcal E}_\Psi=\sqrt{2}\|\bar\varphi_i-\bar\varphi_j\|_{\mathcal H}$. Replacing one observation changes a pair distance by at most $2\sqrt{L_\Psi}/M$. For the margin, one observation from $i$ has sensitivity $4\sqrt{L_\Psi}/M$, while one from $j$ or $k$ has sensitivity $2\sqrt{L_\Psi}/M$. For $3M$ independent inputs the sum of squared sensitivities is at most $24L_\Psi/M$. The bounded-differences moment-generating-function inequality gives the proxy $v_{ijk}(M)=6L_\Psi/M$.
- **(A2.3 Controlled Finite-Sample Bias)**: $b_{ijk} < \Delta_{ijk}$ (so the effective expected margin $\Delta_{ijk} - b_{ijk} > 0$).

### Statement
Under Assumptions (A2.1)–(A2.3), the ranking error probability of the $R$-replicate estimator satisfies:

$$
P\big(\bar{\Delta}_{ijk}^{(R)} < 0\big)
\le \exp\!\left(-\frac{R\,(\Delta_{ijk} - b_{ijk})^2}{2\,v_{ijk}(M)}\right).
$$

### Proof
Observe that $\bar{\Delta}_{ijk}^{(R)} < 0 \iff \frac{1}{R}\sum_{r=1}^R \xi_{ijk}^{(r)} > \Delta_{ijk} - b_{ijk}$. Let $t := \Delta_{ijk} - b_{ijk} > 0$ (by A2.3). For any $\lambda > 0$, by Markov's inequality, (A2.1), and (A2.2):
$$
P\!\left(\frac{1}{R}\sum_{r=1}^R \xi_{ijk}^{(r)} > t\right)
\le e^{-\lambda R t} \prod_{r=1}^R \mathbb{E}\big[e^{\lambda \xi_{ijk}^{(r)}}\big]
\le \exp\!\left(-\lambda R t + \frac{R \lambda^2 v_{ijk}(M)}{2}\right).
$$
Minimizing the exponent over $\lambda > 0$ at $\lambda^\star = t / v_{ijk}(M) > 0$ yields $\exp\big(-R t^2 / (2 v_{ijk}(M))\big)$. $\square$

### Applicability Boundaries & Heavy-Tail Limitation (Explicit Caveat)
1. Let $a_i=\mathbb E\|\Psi(Y_i)-\Psi(Y_i')\|$. The zero diagonal terms give $\mathbb E\widehat{\mathcal E}_\Psi^2(i,j)-\mathcal E_\Psi^2(i,j)=(a_i+a_j)/M$. The shared $a_i/M$ cancels in the squared-distance margin. The square-root margin used by UCOGL has its own bias $b_{ijk}$.
2. Student-$t$ innovations do not justify the sub-Gaussian margin assumption. If transformed trajectories have finite first moments, $\widehat{\mathcal E}_\Psi^2(i,j)$ is bounded above by the integrable cross term. The square-root distance and its margin therefore have finite variance. A positive mean margin allows the Cantelli bound
   $$
   P\big(\bar{\Delta}_{ijk}^{(R)} < 0\big) \le \frac{v_{ijk}^{\text{var}}(M)}{v_{ijk}^{\text{var}}(M) + R(\Delta_{ijk} - b_{ijk})^2}.
   $$
   The variance plug-in curves in E2 are diagnostics. Observed variance need not equal a valid sub-Gaussian proxy. Theorem 2 analyzes the mean margin, whereas the next theorem analyzes sign agreement.

---

## 4. Theorem 3: Hoeffding Conservative Reliability Lower Bound & Supervision Bridge

For a fixed triplet $(i,j,k)$, let $s_{ijk}^{(r)} \in \{0, 0.5, 1\}$ denote the tie-safe ordering indicator on replicate $r$, with replicate expectation $p_{ijk}^\star := \mathbb{E}[s_{ijk}^{(r)}] \in [0, 1]$ and true replicate ordering consistency $q_{ijk}^\star := \max(p_{ijk}^\star, 1 - p_{ijk}^\star) \in [0.5, 1]$. Let $\hat{p}_{ijk} = \frac{1}{R}\sum_{r=1}^R s_{ijk}^{(r)}$ and $\hat{q}_{ijk} = \max(\hat{p}_{ijk}, 1 - \hat{p}_{ijk})$.

### Statement
**Part (a) — Distribution-Free Guarantee on Replicate Consistency (Requires ONLY A2.1, NO Sub-Gaussian or Moment Assumptions!)**:
For any $\delta \in (0, 1)$ and $R \ge 2$, define the Hoeffding conservative lower bound:

$$
q_{ijk}^{L} := \max\!\left(\frac{1}{2},\; \hat{q}_{ijk} - \sqrt{\frac{\ln(2/\delta)}{2R}}\right).
$$

Then **for ANY trajectory distribution (including heavy-tailed Student-$t$)**,

$$
P\big(q_{ijk}^{\star} \ge q_{ijk}^{L}\big) \ge 1 - \delta.
$$

**Part (b) — Bias-Control Bridge to True Population Ordering Correctness**:
Suppose in addition that the distance estimator satisfies the **sign-preserving bias condition** on triplet $(i, j, k)$:

$$
\text{(A3.1)}\qquad \operatorname{sign}\!\left(p_{ijk}^\star - \frac{1}{2}\right) = \operatorname{sign}(\Delta_{ijk}).
$$

For $\Delta_{ijk}>0$, a sufficient condition is $\Pr(\hat{\Delta}_{ijk}^{(r)}\le0)<1/2$. It follows from the non-strict tail form of Theorem 2 at $R=1$ when $(\Delta_{ijk}-b_{ijk})^2>2v_{ijk}(M)\log 2$, or from Cantelli when the positive mean margin exceeds its standard deviation. The probability of accepting the wrong direction satisfies

$$
P\!\left(\hat{q}_{ijk} - \sqrt{\frac{\ln(2/\delta)}{2R}} > \frac{1}{2} \;\wedge\; \operatorname{sign}\!\left(\hat{p}_{ijk} - \frac{1}{2}\right) \neq \operatorname{sign}(\Delta_{ijk})\right) \le \frac{\delta}{2}.
$$

### Proof
**Part (a)**: Since $s_{ijk}^{(1)}, \dots, s_{ijk}^{(R)}$ are i.i.d. in $[0, 1]$ with mean $p_{ijk}^\star$, two-sided Hoeffding's inequality gives $P(|\hat{p}_{ijk} - p_{ijk}^\star| > \varepsilon) \le 2 \exp(-2 R \varepsilon^2)$. Because $u \mapsto \max(u, 1-u)$ is $1$-Lipschitz, $|\hat{q}_{ijk} - q_{ijk}^\star| \le |\hat{p}_{ijk} - p_{ijk}^\star|$. Setting $\varepsilon = \sqrt{\ln(2/\delta) / (2R)}$ gives $P(q_{ijk}^\star < \hat{q}_{ijk} - \varepsilon) \le \delta$. Since $q_{ijk}^\star \ge \frac{1}{2}$ always, $q_{ijk}^\star \ge \max(\frac{1}{2}, \hat{q}_{ijk} - \varepsilon) = q_{ijk}^L$ with probability $\ge 1 - \delta$.

**Part (b)**: Without loss of generality assume $\Delta_{ijk} > 0$, so (A3.1) implies $p_{ijk}^\star > \frac{1}{2}$. The wrong-direction active event requires $\hat{p}_{ijk} < \frac{1}{2} - \varepsilon$, which implies $\hat{p}_{ijk} - p_{ijk}^\star < -\varepsilon$. By one-sided Hoeffding's inequality, $P(\hat{p}_{ijk} - p_{ijk}^\star < -\varepsilon) \le \exp(-2 R \varepsilon^2) = \delta / 2$. $\square$

### Critical Scientific Caveat
An inverted estimator can give $q_{ijk}^\star$ close to one. The bound applies to the joint event of accepting and being wrong for a fixed triplet. A conditional error bound would divide by the acceptance probability, and simultaneous coverage over many triplets requires a multiplicity argument.

---

## 5. Theorem 4: Finite-Sample Generalization Risk Bound under Shared-Anchor Dependence

A common theoretical error in metric/ranking learning is treating all $O(G A^3)$ within-condition triplets as i.i.d. samples. **Triplets $(i, j, k)$ and $(i, j', k')$ within the same condition group $\mathcal{G}_g$ share anchors and are strictly dependent.** We derive a valid generalization bound respecting this exact dependency structure.

### Setup & Assumptions
- **(A4.1 Independent Condition Groups)**: The $G$ condition groups are i.i.d. conditional on fixed hyperparameters and a fixed or independently fitted preprocessing transform. Each group contains $A$ anchors and their MC clouds. Fitting preprocessing on these same groups couples the resulting losses. The extension below includes the preprocessing parameters in the uniform complexity bound. Dependence between the raw groups requires a separate mixing or blocking argument.
- **(A4.2 Bounded Embeddings & Lipschitz UCOGL Loss)**: For all $f \in \mathcal{F}$ and inputs $(X, C)$, $\|f(X, C)\|_2 \le B_Z$, so normalized embedding distances satisfy $d_{ij}^f \in [0, 2 B_Z / \sqrt{d}]$ and logits satisfy $|(d_{ik}^f - d_{ij}^f)/\tau| \le U := 2 B_Z / (\tau \sqrt{d})$. Consequently, the soft-label binary cross-entropy loss $\phi(z, p) := -[p \log \sigma(z) + (1-p)\log(1-\sigma(z))]$ is:
  - **Bounded**: $0 \le \phi(z, p) \le L_{\max} := \log(1 + e^{U})$ for all $|z| \le U, p \in [0, 1]$;
  - **$1$-Lipschitz in $z$**: $|\partial_z \phi(z, p)| = |\sigma(z) - p| \le 1$, hence $\frac{1}{\tau}$-Lipschitz in $(d_{ik}^f - d_{ij}^f)$.
- **(A4.3 Normalized Group-Level Risk)**: Define the weighted UCOGL loss on condition group $\mathcal{G}_g$ (with weights $w_{ijk} = (2 q_{ijk}^L - 1)^\gamma \in [0, 1]$):
  $$
  \mathcal{L}_g(f) := \frac{1}{|\mathcal{T}_g|} \sum_{(i,j,k)\in\mathcal{T}_g} w_{ijk}\,\phi\!\left(\frac{d_{ik}^f - d_{ij}^f}{\tau},\; \hat{p}_{ijk}\right) \in [0, L_{\max}].
  $$
  Define the empirical UCOGL risk $\widehat{\mathcal{R}}_G(f) := \frac{1}{G}\sum_{g=1}^G \mathcal{L}_g(f)$ and population UCOGL risk $\mathcal{R}_{\text{UCOGL}}(f) := \mathbb{E}_{\mathcal{G}}[\mathcal{L}_{\mathcal{G}}(f)]$, as well as the ideal population Oracle-labeled risk $\mathcal{R}_{\text{Oracle}}(f) := \mathbb{E}_{\mathcal{G}}\!\left[\frac{1}{|\mathcal{T}|}\sum_{(i,j,k)} w_{ijk}\,\phi\!\left(\frac{d_{ik}^f - d_{ij}^f}{\tau},\; y_{ijk}^\star\right)\right]$ where $y_{ijk}^\star = \mathbb{1}[\Delta_{ijk} > 0]$.

### Statement
**Part (a) — Group-Clustered Generalization Bound (Exact under Shared-Anchor Dependence)**:
Under Assumptions (A4.1)–(A4.3), for any $\eta \in (0, 1)$, with probability at least $1 - \eta$ over the draw of the $G$ training condition groups:

$$
\sup_{f \in \mathcal{F}} \Big|\mathcal{R}_{\text{UCOGL}}(f) - \widehat{\mathcal{R}}_G(f)\Big|
\le 2\,\mathfrak{R}_G(\mathcal{L} \circ \mathcal{F}) + L_{\max}\sqrt{\frac{\ln(2/\eta)}{2 G}},
$$

where $\mathfrak{R}_G(\mathcal{L} \circ \mathcal{F}) := \mathbb{E}_{\mathcal{G}, \sigma}\!\left[\sup_{f\in\mathcal{F}} \frac{1}{G}\sum_{g=1}^G \sigma_g \mathcal{L}_g(f)\right]$ is the group-level Rademacher complexity over i.i.d. Rademacher signs $\sigma_1, \dots, \sigma_G \in \{-1, +1\}$.

**Part (b) — Within-Group U-Statistic Effective Sample Size ($N_{\text{eff}} = G \lfloor A/3 \rfloor$)**:
Within each condition group $\mathcal{G}_g$ of $A \ge 3$ conditionally i.i.d. anchors (given $C_g$), $\mathcal{L}_g(f)$ is a U-statistic of order $3$. By Hoeffding's U-statistic representation (averaging over all permutations into $m_A := \lfloor A/3 \rfloor$ anchor-disjoint triplets), the conditional concentration around $\mathbb{E}[\mathcal{L}_g(f) \mid C_g]$ has effective sample count $m_A = \lfloor A/3 \rfloor$, giving total independent triplet-block sample size across $G$ groups of $N_{\text{eff}} = G \lfloor A/3 \rfloor$ (strictly $O(N)$, NEVER $O(G A^3)$!).

**Part (c) — Supervision Noise Decomposition (Why Reliability Weighting $w_{ijk}$ Controls Oracle Risk)**:
For every $f \in \mathcal{F}$, the gap between UCOGL population risk and true Oracle-labeled risk satisfies:

$$
\Big|\mathcal{R}_{\text{Oracle}}(f) - \mathcal{R}_{\text{UCOGL}}(f)\Big|
\le U \cdot \mathbb{E}\!\left[w_{ijk}\,\big|\hat{p}_{ijk} - y_{ijk}^\star\big|\right], \qquad U = \frac{2 B_Z}{\tau\sqrt{d}}.
$$

### Proof
**Part (a)**: Define $\Phi_+=\sup_f(\mathcal R(f)-\widehat{\mathcal R}_G(f))$ and $\Phi_-=\sup_f(\widehat{\mathcal R}_G(f)-\mathcal R(f))$. Replacing one group changes each by at most $L_{\max}/G$. A ghost sample followed by pairwise sign symmetrization bounds both expectations by $2\mathfrak R_G$. Apply the one-sided bounded-differences inequality to each supremum at failure probability $\eta/2$ and take the union bound.

**Part (b)**: Average over permutations into $m_A$ disjoint triplets per group. Each ordered triple has equal probability of occupying each block, so the permutation average equals the full group loss. Conditional on the sampled $C_{1:G}$, assume i.i.d. anchors and independent anchor clouds. Each fixed permutation then uses $Gm_A$ independent blocks. For fixed $f$, center each permuted average at its conditional expectation. Jensen's inequality for the exponential of the permutation average and Hoeffding's lemma give
$$
\Pr\!\left(\left|\widehat{\mathcal R}_G(f)-G^{-1}\sum_g\mathbb E[\mathcal L_g(f)\mid C_g]\right|>t\mid C_{1:G}\right)
\le 2\exp\!\left(-2Gm_A t^2/L_{\max}^2\right).
$$
This is conditional and for fixed $f$. Condition means still fluctuate across $G$ groups. The same proof works for independent, non-identically distributed anchors after conditioning on the full allocation of latent-state labels in a state-balanced design. Each permuted average uses independent blocks and is centered at its own conditional expectation before Jensen. This extension leaves any between-allocation variability outside the conditional bound.

**Part (c)**: Observe that $\phi(z, p) - \phi(z, y^\star) = (y^\star - p) \log\frac{\sigma(z)}{1 - \sigma(z)} = (y^\star - p) \cdot z$ (exact algebraic identity for logistic cross-entropy!). Taking expectations and applying $|z| \le U$ gives:
$$
\big|\mathcal{R}_{\text{Oracle}}(f) - \mathcal{R}_{\text{UCOGL}}(f)\big|
= \left|\mathbb{E}\big[w_{ijk}(y_{ijk}^\star - \hat{p}_{ijk}) z_{ijk}^f\big]\right|
\le U\,\mathbb{E}\big[w_{ijk}|\hat{p}_{ijk} - y_{ijk}^\star|\big]. \qquad \square
$$

### Theoretical Insight from Theorem 4(c)
The exact logistic identity $\phi(z, \hat{p}) - \phi(z, y^\star) = (y^\star - \hat{p}) z$ reveals the precise mathematical mechanism of **UCOGL**:
1. Under unweighted hard/soft BCE ($w_{ijk} \equiv 1$), noisy low-margin triplets with $|\hat{p}_{ijk} - y_{ijk}^\star| \approx 0.5$ contribute linearly to the Oracle risk gap $\mathcal{R}_{\text{Oracle}} - \mathcal{R}_{\text{UCOGL}}$.
2. For $\gamma>0$, triplets with $q^L=1/2$ have zero weight. The rule can exclude correct triplets and include wrong ones. The risk bound uses the same weights for the estimated labels and the Oracle labels. Comparing to the unweighted Oracle risk adds at most $L_{\max}\mathbb E[1-w]$ from the change of target.
3. **Honest Tradeoff**: Setting $\delta$ too small or $\gamma$ too large reduces $\mathbb{E}[w_{ijk}|\hat{p}_{ijk} - y_{ijk}^\star|]$ at the cost of shrinking the effective weight mass $\mathbb{E}[w_{ijk}]$ (and shifting the reweighted risk $\mathcal{R}_{\text{Oracle}}$ toward larger-margin triplets). Balancing this bias–variance–coverage tradeoff requires validation-only tuning of $(\tau, \gamma, \delta)$ (as executed in E3) and explains why UCOGL is empirically compared head-to-head against unweighted Soft-BCE (A2) and empirical weighting (A4).

---

### Normalized and minibatch objectives

The fixed-triplet-count objective in the supplementary E3 study is the empirical mean of $w\phi$ and matches the numerator in Theorem 4. The earlier E3–E5 runs divide each batch's weighted loss by its weight sum and use first-batch loss scaling in the ranking methods. For the group-average population ratio $R(f)=E[H_f]/E[W]$ with mean weight $E[W]>0$ and $0\le H_f\le L_{\max}W$, let $\widehat R(f)=\overline H_f/\overline W$ for $\overline W>0$. Then

$$
|\widehat R(f)-R(f)|
\le \frac{|\overline H_f-E[H_f]|+L_{\max}|\overline W-E[W]|}{E[W]},
$$

because $E[W](\widehat R-R)=\overline H_f-E[H_f]+\widehat R(E[W]-\overline W)$. Part (a) bounds the numerator loss uniformly and Hoeffding bounds the weight mean for independent groups. The mean of per-batch ratios is a different risk. An analogous bounded-loss argument applies to independent fixed-size batches treated as blocks. It does not justify using the proposed group bound directly for the implementation's reshuffled training path or prove improvement on the unweighted ordinal or retrieval risk.

Theorem 4(a) also permits a preprocessing transform chosen from the training groups if its parameters are included in the supremum. Replace the loss class by all group losses with all admissible preprocessing parameters, including parameters that change pseudo-labels and reliability. For each fixed member of this class, replacing one group changes the group average by at most $L_{\max}/G$. The resulting uniform bound therefore applies to the jointly selected encoder and transform. It has the complexity of the enlarged class. Part (b), which is pointwise with respect to the loss, cannot be directly applied to that joint selection.

## 6. Open Theoretical Questions Beyond Current Scope

1. **Exact Non-Asymptotic Rate of $\mathfrak{R}_G(\mathcal{L} \circ \mathcal{F})$ for Transformer/DGCE Encoders**: Bounding $\mathfrak{R}_G$ in terms of spectral norms of DGCE attention weights and patch tokenization remains an open deep-learning theory question; Theorem 4 keeps $\mathfrak{R}_G(\mathcal{L} \circ \mathcal{F})$ explicit without overclaiming tight neural covering numbers.
2. **Closed-Form Risk Transfer from Weighted Ordinal Loss to Downstream Proper Scoring Rules**: Connecting $L_{\mathrm{UCOGL}}$ directly to Energy Score / CRPS / Variogram Score excess risk of a Top-$K$ retrieved empirical distribution requires local Lipschitzness of the map $(X, C) \mapsto P(Y \mid X, C)$ and density lower bounds on the training library; we therefore evaluate downstream retrieval & probabilistic forecasting empirically in **E5** rather than claiming an unproven risk-transfer theorem.
