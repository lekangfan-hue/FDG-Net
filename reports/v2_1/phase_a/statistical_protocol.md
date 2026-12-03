# Phase A2 — Unified Statistical Protocol

## 1. Estimator-CI Alignment Fix (Correcting V2 Discrepancy)

- **V2 Issue Identified**: V2 reported pooled Within-Condition Spearman as point estimate while bootstrapping group-wise means for the 95% CI.
- **V2.1 Resolution**: Every bootstrap replicate resamples `(Training Seed -> Condition Group)` hierarchically (`2,000` reps), re-pools all resampled within-group `(d_Z, d_Oracle)` pairs, and recomputes the **exact same pooled Within-Condition Spearman functional**. Group-wise mean Spearman is reported separately as a supplementary metric.

## 2. Paired Testing & Multiple Comparison Hierarchy

- **Pooled Spearman comparisons**: Paired Hierarchical Bootstrap (`Seed -> Condition Group`) with shared resampling indices and continuity-corrected two-sided p-value `(1 + count) / (B + 1)`.
- **Group-additive comparisons (`Precision@K`, `Local W1@K`, `Group-wise Spearman`)**: Group-level paired sign-flip permutation test (`10,000` permutations) + paired Cohen's $d_z$ + Hierarchical 95% CI.
- **Multiple Testing**: Holm-Bonferroni step-down correction for Primary & Secondary families; Benjamini-Hochberg FDR for Exploratory comparisons. `p = 0.000` is strictly prohibited (`p < 0.001` or exact 4-decimal value).
