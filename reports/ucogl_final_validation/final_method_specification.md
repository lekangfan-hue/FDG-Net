# UCOGL: Final Method Specification
## Uncertainty-Calibrated Ordinal Geometry Learning for Multivariate Time Series

---

## 1. Problem Formulation and Frozen Research Scope

Let $X_i \in \mathbb{R}^{H \times D}$ denote a finite-length multivariate history window, $Y_i \in \mathbb{R}^{T \times D}$ denote the corresponding future multivariate trajectory, and $C_i \in \mathbb{R}^{q}$ denote observable continuous operating condition covariates. The target statistical object is the future conditional trajectory distribution:

$$
P_i := P(Y \mid X_i, C_i).
$$

We strictly separate two well-posed experimental regimes to eliminate hidden-condition confounding:

1. **History-Only Mode**: The data-generating process itself satisfies $P(Y \mid X, C) = P(Y \mid X)$ ($C_i \equiv \mathbf{0}$), isolating pure history-state identifiability.
2. **Condition-Aware Mode**: The future distribution $P(Y \mid X_i, C_i)$ depends jointly on $(X_i, C_i)$, and the encoder observes both $X_i$ and the continuous covariates $C_i$ (discrete condition group IDs are **strictly withheld** from the network and used solely for within-condition triplet scoping and stratified evaluation).

The representation learning goal is to learn an embedding $z_i = f_\theta(X_i, C_i) \in \mathbb{R}^{d}$ via an unchanged DGCE backbone such that Euclidean distances in embedding space preserve the local within-condition ordinal geometry of future conditional distributions:

$$
\|z_i - z_j\|_2 \approx g\big(\mathcal{E}_\Psi(P_i, P_j)\big), \qquad C_i = C_j = c,
$$

where $g$ is a strictly increasing monotone map.

---

## 2. Trajectory-Aware Energy Distance $\mathcal{E}_\Psi$

### 2.1 Injective Multi-Order Temporal Difference Map

To capture both trajectory levels and temporal dynamics (velocity, autocorrelation, volatility clustering, and cross-variable co-movement), define the training-standardized trajectory $\tilde{Y} = Y \oslash \hat{\sigma}_{\text{train}}$, where $\hat{\sigma}_{\text{train}} \in \mathbb{R}_{>0}^{D}$ is estimated **exclusively on the training split**. Define the injective multi-order temporal difference transform:

$$
\Psi(Y) = \frac{1}{\sqrt{D_\Psi}}
\begin{bmatrix}
\sqrt{\alpha_0}\,\operatorname{vec}(\tilde{Y}) \\
\sqrt{\alpha_1}\,\operatorname{vec}(\Delta_1 \tilde{Y}) \\
\vdots \\
\sqrt{\alpha_L}\,\operatorname{vec}(\Delta_L \tilde{Y})
\end{bmatrix} \in \mathbb{R}^{D_\Psi},
$$

with $\alpha_0 > 0$ (frozen default: $L=2$, $(\alpha_0, \alpha_1, \alpha_2) = (1.0, 0.5, 0.25)$). Because $\alpha_0 > 0$, $\Psi$ is a linear bijection onto its image, ensuring full identifiability: $P_i = P_j \iff \Psi_\# P_i = \Psi_\# P_j$.

### 2.2 Population and V-Statistic Empirical Energy Distance

For probability measures $P_i, P_j$ with finite first moment ($\mathbb{E}\|\Psi(Y)\|_2 < \infty$), define the Trajectory-Aware Energy Distance:

$$
\mathcal{E}_\Psi(P_i, P_j)
= \Big(
2\,\mathbb{E}\|\Psi(Y_i) - \Psi(Y_j)\|_2
- \mathbb{E}\|\Psi(Y_i) - \Psi(Y_i')\|_2
- \mathbb{E}\|\Psi(Y_j) - \Psi(Y_j')\|_2
\Big)^{1/2},
$$

where $Y_i, Y_i' \stackrel{\text{i.i.d.}}{\sim} P_i$ and $Y_j, Y_j' \stackrel{\text{i.i.d.}}{\sim} P_j$. By Székely & Rizzo's negative-definite kernel theorem, $\mathcal{E}_\Psi$ is a **strict metric** on the space of finite-first-moment distributions in $\Psi$-space ($\mathcal{E}_\Psi(P, Q) = 0 \iff P = Q$, symmetric, and satisfies the triangle inequality).

Given empirical sample clouds $\mathcal{S}_i = \{Y_i^{(1)}, \dots, Y_i^{(M_i)}\}$ and $\mathcal{S}_j = \{Y_j^{(1)}, \dots, Y_j^{(M_j)}\}$, UCOGL evaluates the exact V-statistic:

$$
\widehat{\mathcal{E}}_\Psi^2(\mathcal{S}_i, \mathcal{S}_j)
= \frac{2}{M_i M_j}\sum_{a=1}^{M_i}\sum_{b=1}^{M_j}\|\Psi(Y_i^{(a)})-\Psi(Y_j^{(b)})\|_2
- \frac{1}{M_i^2}\sum_{a,a'=1}^{M_i}\|\Psi(Y_i^{(a)})-\Psi(Y_i^{(a')})\|_2
- \frac{1}{M_j^2}\sum_{b,b'=1}^{M_j}\|\Psi(Y_j^{(b)})-\Psi(Y_j^{(b')})\|_2.
$$

Because the empirical V-statistic is mathematically guaranteed $\ge 0$ for any empirical measures, the implementation asserts $\min \widehat{\mathcal{E}}_\Psi^2 \ge -10^{-4}$ (raising `FloatingPointError` upon any genuine numerical bug) before computing $\widehat{\mathcal{E}}_\Psi = \sqrt{\max(\widehat{\mathcal{E}}_\Psi^2, 0)}$.

---

## 3. Finite-Sample MC Supervision: Separating Point Estimation and Reliability

For each training anchor $i$, generate $R \ge 2$ **strictly independent** Monte Carlo batches $\mathcal{S}_i^{(1)}, \dots, \mathcal{S}_i^{(R)}$, each of size $M$, with disjoint RNG seed streams (total sampling budget $B = R M$; default $R=16, M=40, B=640$).

### Task A: Pooled Point Distance Estimation (Used by Point Baselines M1, M2, A1)

$$
\hat{d}_{ij}^{\text{pool}} = \widehat{\mathcal{E}}_\Psi\!\left(\bigcup_{r=1}^{R}\mathcal{S}_i^{(r)},\; \bigcup_{r=1}^{R}\mathcal{S}_j^{(r)}\right).
$$

This uses the full budget $B = RM$ in a single pooled cloud rather than naively averaging $R$ small-batch distances (which inflates finite-sample bias).

### Task B: Ordinal Reliability Estimation (Used by UCOGL; Requires $R \ge 2$)

For each independent replicate $r \in \{1, \dots, R\}$ and within-condition triplet $(i, j, k)$ ($C_i = C_j = C_k$):

1. Compute replicate margin $g_{ijk}^{(r)} = \hat{d}_{ik}^{(r)} - \hat{d}_{ij}^{(r)}$ and tie-safe indicator:
   $$
   s_{ijk}^{(r)} = \begin{cases} 1, & g_{ijk}^{(r)} > 0, \\ 0, & g_{ijk}^{(r)} < 0, \\ 0.5, & g_{ijk}^{(r)} = 0. \end{cases}
   $$
2. Empirical soft ordinal probability and replicate consistency:
   $$
   \hat{p}_{ijk} = \frac{1}{R}\sum_{r=1}^{R} s_{ijk}^{(r)}, \qquad \hat{q}_{ijk} = \max(\hat{p}_{ijk}, 1 - \hat{p}_{ijk}) \in [0.5, 1].
   $$
3. Hoeffding conservative lower bound on replicate ordering consistency (at confidence $1-\delta$):
   $$
   q_{ijk}^{L} = \max\!\left(\frac{1}{2},\; \hat{q}_{ijk} - \sqrt{\frac{\ln(2/\delta)}{2R}}\right).
   $$
4. Continuous reliability weight:
   $$
   w_{ijk} = \big(2 q_{ijk}^{L} - 1\big)^{\gamma} \in [0, 1].
   $$

> **Epistemic Clarification**: $q_{ijk}^{L}$ is rigorously a $(1-\delta)$ statistical lower bound on the **replicate ordering consistency** $q_{ijk}^\star = \max(p_{ijk}^\star, 1 - p_{ijk}^\star)$ where $p_{ijk}^\star = \mathbb{E}[s_{ijk}^{(r)}]$. Connecting $q_{ijk}^\star$ to true population ordering correctness requires bias control ($|b_{ijk}| < \Delta_{ijk}$), proven explicitly in Theorem 3 of `theoretical_analysis.md`.

---

## 4. Network Architecture and UCOGL Objective

### 4.1 Frozen DGCE Backbone

UCOGL retains the exact V1/V2.2 DGCE encoder without adding layers, attention heads, or auxiliary modules:
- Input: standardized history $X_i \in \mathbb{R}^{H \times D}$, continuous condition covariates $C_i \in \mathbb{R}^{q}$ (identically $0$ in `history_only`), time position $u_i$.
- Tokenization: **strictly frozen** `patch_size = 4`, `patch_stride = 2` across all experiments and all history lengths $H \in \{12, 24, 48, 96\}$.
- Output: embedding $z_i \in \mathbb{R}^{128}$ and four distribution token descriptor heads (`location`, `temporal`, `coupling`, `tail_mode`).

### 4.2 UCOGL Ordinal Loss

Define normalized embedding distance $d_{ij}^{Z} = \|z_i - z_j\|_2 / \sqrt{d}$ and predicted ordinal probability:

$$
p_{ijk}^{\theta} = \sigma\!\left(\frac{d_{ik}^{Z} - d_{ij}^{Z}}{\tau}\right), \qquad \sigma(u) = \frac{1}{1 + e^{-u}}.
$$

The UCOGL ordinal supervision loss over within-condition triplets $\mathcal{T}_{\text{within}}$ is:

$$
L_{\mathrm{UCOGL}}
= -\frac{1}{|\mathcal T_{\text{within}}|}
\sum_{(i,j,k)\in\mathcal{T}_{\text{within}}}
w_{ijk}\Big[
\hat{p}_{ijk}\log p_{ijk}^{\theta}
+ (1 - \hat{p}_{ijk})\log(1 - p_{ijk}^{\theta})
\Big],
$$

For a fixed triplet count this differs from the frozen summed objective by a common factor. The confirmatory revalidation uses this mean and the same fixed token and ranking multipliers for all arms. An all-zero-weight batch contributes zero ordinal loss. Earlier runs used a weight-sum denominator and adaptive first-batch loss scaling. Those runs are retained with their original estimand.

---

## 5. Training, Inference, and Complexity Analysis

### Algorithm 1: UCOGL Training & Retrieval Inference

1. **Offline Supervision Precomputation (Training Split Only)**:
   - Fit trajectory standardizers $\hat{\sigma}_{\text{train}}$ on training futures only.
   - Sample $R$ independent MC clouds per training anchor and compute their V-statistic distance matrices. New runs use the partitioned dataset scheme with a separate random stream namespace for each mechanism, task mode, data seed and sampling role.
2. **Mini-Batch Optimization**:
   - Sample $G_b = 4$ condition groups per batch (`ConditionGroupBatchSampler`).
   - Encode $(X, C, u) \mapsto (z, \hat{\phi}_{\text{tokens}})$ via DGCE.
   - Sample within-condition triplets $(i,j,k)$ with $C_i = C_j = C_k$; compute $(\hat{p}_{ijk}, \hat{q}_{ijk}, q_{ijk}^L, w_{ijk})$ from $\{\hat{D}^{(r)}\}_{r=1}^R$.
   - Backpropagate $L_{\text{total}}$ with AdamW (`lr=1e-3`, cosine decay, `grad_clip=1.0`, early stopping on Validation Within-C Spearman).
3. **Inference & Non-Leakage Retrieval**:
   - Given a test history $(X_{\text{test}}, C_{\text{test}})$, compute $z_{\text{test}}$ in one encoder forward pass. The retrieval method uses observed training futures, while the synthetic Oracle samples are generated separately for evaluation.
   - Retrieve Top-$K$ neighbors from the **training library only** by Euclidean distance $\|z_{\text{test}} - z_{\text{train}, m}\|_2$, forming distance-weighted empirical predictive trajectory distribution $\hat{P}_K(\cdot \mid X_{\text{test}}, C_{\text{test}})$.

### Complexity Analysis

| Stage | Time Complexity | Memory Complexity | Notes |
|---|---|---|---|
| V-statistic $\widehat{\mathcal{E}}_\Psi$ ($R$ replicates) | $O(R P M^2 D_\Psi)$ | $O(B_{\mathrm{pairs}} M^2)$ | $P=O(G A^2)$ for within-group pairs or $O(N^2)$ when shared with global controls |
| Pooled baseline $\widehat{\mathcal{E}}_\Psi$ ($B=RM$) | $O(P (RM)^2 D_\Psi)$ | $O(B_{\mathrm{pairs}} (RM)^2)$ | Same number of draws. The pooling computation has $R$ times the pairwise arithmetic of split replicates |
| Per-epoch DGCE + UCOGL training | $O(N\,\mathrm{DGCE}+|\mathcal T|R)$ | $O(B_{\mathrm{batch}}^2 R)$ | The triplet loss reads precomputed matrices |
| Test-time encoding + Top-$K$ retrieval | $O(\text{DGCE} + N_{\text{train}} d)$ | $O(N_{\text{train}} d)$ | Zero online OT or MC sampling at inference |
