# V2 Oracle Validation Report

## 1. Exact Bayesian Posterior Identifiability Across All Four Mechanisms

Posteriors $\pi_{ik} = P(S=s_k \mid X_i)$ are computed strictly from observable history $X_i$ via exact log-likelihoods with log-sum-exp stabilization. Neither `true_state` nor future trajectories enter posterior calculation or future sampling.

| Mechanism | Posterior Accuracy ↑ | Posterior NLL ↓ | Brier Score ↓ | Entropy | Confusion Matrix (s1, s2, s3) |
|---|---:|---:|---:|---:|---|
| Temporal AR(1) | 1.0000 | 0.0001 | 0.0000 | 0.0006 | `[[120, 0, 0], [0, 120, 0], [0, 0, 120]]` |
| Cross-Variable Coupling | 1.0000 | 0.0000 | 0.0000 | 0.0000 | `[[120, 0, 0], [0, 120, 0], [0, 0, 120]]` |
| Heavy-Tail (Student-t) | 0.7417 | 0.5327 | 0.3342 | 0.5724 | `[[99, 20, 1], [22, 73, 25], [0, 25, 95]]` |
| Multimodal Mixture | 0.8333 | 0.3080 | 0.2009 | 0.3192 | `[[87, 33, 0], [27, 93, 0], [0, 0, 120]]` |

## 2. Per-State Empirical Statistical Matching Check

Each mechanism isolates a single distributional factor while matching marginal variance (~1.0):

| Mechanism | State | Marg Var | Lag-1 ACF | Off-Diag Corr | Excess Kurt | |e| q95 / q99 | P(|e|>3) | Bimodality |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| Temporal AR(1) | s1 | 1.006 | 0.147 | 0.002 | -0.00 | 1.97 / 2.60 | 0.0026 | 0.334 |
| Temporal AR(1) | s2 | 0.989 | 0.493 | -0.003 | 0.07 | 1.97 / 2.57 | 0.0031 | 0.326 |
| Temporal AR(1) | s3 | 1.009 | 0.818 | 0.002 | 0.02 | 1.98 / 2.61 | 0.0031 | 0.331 |
| Cross-Variable Coupling | s1 | 1.000 | 0.494 | -0.181 | -0.01 | 1.98 / 2.59 | 0.0029 | 0.334 |
| Cross-Variable Coupling | s2 | 0.989 | 0.494 | 0.095 | 0.06 | 1.97 / 2.58 | 0.0028 | 0.327 |
| Cross-Variable Coupling | s3 | 1.014 | 0.493 | 0.654 | -0.01 | 1.97 / 2.62 | 0.0034 | 0.335 |
| Heavy-Tail (Student-t) | s1 | 1.043 | 0.498 | 0.002 | 36.75 | 2.00 / 3.23 | 0.0140 | 0.055 |
| Heavy-Tail (Student-t) | s2 | 1.021 | 0.499 | 0.006 | 1.36 | 2.01 / 3.01 | 0.0100 | 0.229 |
| Heavy-Tail (Student-t) | s3 | 0.993 | 0.493 | -0.002 | 0.29 | 1.97 / 2.69 | 0.0049 | 0.304 |
| Multimodal Mixture | s1 | 1.002 | 0.496 | 0.002 | -0.00 | 1.97 / 2.60 | 0.0026 | 0.334 |
| Multimodal Mixture | s2 | 0.988 | 0.493 | -0.002 | -0.36 | 1.90 / 2.38 | 0.0012 | 0.379 |
| Multimodal Mixture | s3 | 1.009 | 0.504 | 0.000 | -1.04 | 1.72 / 2.08 | 0.0000 | 0.512 |

## 3. Condition-Only Analytic $W_1$ Verification

For Mode B (`condition_only`), $Y \perp (X, S) \mid C$ with $Y_t = Z_t^{\mathrm{ind}} + \mu(C)$. Using Common Random Numbers (CRN) for MC-A yields exact agreement with the analytical translation formula $W_1(P_C, P_{C'}) = \|(\mu(C) - \mu(C'))/s\|_2 / \sqrt{D}$:

- **Max absolute difference vs Analytic $W_1$**: `0.00e+00`
- **Mean absolute difference vs Analytic $W_1$**: `0.00e+00`
- **Within-group max $W_1$** (must be 0): `0.00e+00`
- **Between-group mean $W_1$**: `0.1797`

## 4. Three-Stream Monte Carlo Independence

All V2 bundles use strictly disjoint RNG streams:
- `MC-A` (`M=32`): Oracle $W_1$ pairwise matrix only.
- `MC-B` (`M=64`): Independent Within-Condition Local $W_1@3$ & $W_1@5$ evaluation only (never used in training).
- `MC-C` (`M=64`): Four Oracle statistical descriptors only (never used in $W_1$ matrix).
