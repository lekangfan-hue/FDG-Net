# UCOGL: Final Experimental Protocol

---

## 1. Pre-Registered Scientific Hypotheses

1. **H1 (Oracle Convergence & Identifiability)**: Under the injective Trajectory-Aware Energy Distance $\mathcal{E}_\Psi$ ($\alpha = (1.0, 0.5, 0.25)$), independent dual-stream Oracle references converge strictly at the final budget $M_{\text{ref}} = 4096$ ($\rho_{\text{self}} \ge 0.95$, relative error $\le 0.05$) across Gaussian, heavy-tailed Student-$t$, volatility-clustering GARCH, and regime-switching mechanisms.
2. **H2 (Finite-Sample Distance Tradeoff)**: At fixed total budget $B = RM$, pooling all $B$ samples is hypothesized to reduce bias and ranking error relative to ensemble averaging. Independently held-out draws evaluate repeat agreement and ranking errors. Plug-in estimates of the mean and variance are used for empirical comparison with the shapes derived in Theorem 2.
3. **H3 (Orthogonal Value of UCOGL)**: Under strictly identical DGCE architecture, splits, optimizer, and **identical total MC budget $B = 640$** (Pooled $1 \times 640$ for M1/M2/A1 vs $R=16 \times M=40$ for A2–A5/UCOGL), UCOGL improves within-condition ordinal geometry (`Within-C Spearman`, `Local Distribution Distance`) over M1 Global, M2 Within, Soft-BCE (A2), and Reliability-Weighted Hard-BCE (A3).
4. **H4 (Finite-Sample Scaling)**: Under frozen tokenization (`patch_size=4, patch_stride=2`), representation quality scales cleanly with condition-group count $G$, per-group anchors $A$, history length $H$, and MC budget $(R, M)$.
5. **H5 (Downstream Distribution Retrieval)**: Under matched observable conditions and a library built from the training split, the directional hypothesis is that UCOGL reduces Top-$K$ Local Energy Distance and Retrieval Regret relative to Raw History, DGCE/FDAR, M1, and M2. Probabilistic scores and coverage are separately evaluated on independent observed trajectories.

---

## 2. Experimental Matrix (E1 – E5)

| Exp | Scientific Question | Mechanisms | Task Modes | Seeds (Strictly Isolated) | Primary Metrics |
|---|---|---|---|---|---|
| **E1** | Oracle convergence & primary metric freeze | 6 mechanisms (`gaussian_var`, `gaussian_coupling`, `student_t_var`, `mixture_var`, `garch`, `regime_switching_var`) | `history_only`, `condition_aware` | `seed=701` | Final-level `self_spearman >= 0.95`, `self_rel_err <= 0.05`, identifiability ratio |
| **E2** | Finite-sample bias, variance, flip rate & Theorem 2 check | 6 mechanisms × 5 metrics (`trajectory_energy`, `exact_w1_lsa`, `debiased_sinkhorn`, `sliced_w1`, `rbf_mmd`) | `condition_aware` | `seed=702`, 4 independent trials | Bias, Variance, Spearman, Kendall, Pairwise Acc, Ranking Error, Repeat Consistency |
| **E3** | 8-method fair orthogonal comparison & confirmatory test | `gaussian_var`, `gaussian_coupling`, `student_t_var`, `garch` | Primary: `condition_aware`; Secondary: `history_only` | **Pilot HP**: `data_seed=11`, `train=[301..303]`; **Confirmatory**: `data=[201..205]` × `train=[1001..1005]` (25 runs/cell) | **Primary**: `Within-C Spearman`, `Within-C Local Dist@3`; **Secondary**: Kendall, Pairwise Acc, P@3, Local $W_1@3$ |
| **E4** | Finite-sample generalization ($G, A, H, M, R$) | `gaussian_var`, `gaussian_coupling` | `condition_aware` | Brand-new `data=[401..403]` × `train=[2001..2003]` | `Within-C Spearman`, Pairwise Acc, Local Dist@3 (fixed `patch_size=4`) |
| **E5** | Leak-free conditional distribution retrieval & forecasting | `gaussian_var`, `gaussian_coupling`, `student_t_var`, `garch` | `condition_aware` & `history_only` | `data=[201..205]` × `train=[1001..1003]`, $K \in \{5, 10, 20\}$ | Top-$K$ Local Energy, Local $W_1$, Retrieval Regret, Energy Score, Variogram, Marginal CRPS, Coord Marginal Cov80/90 |

---

## 3. Orthogonal 8-Method Design (E3)

| Method | Triplet Scope | Distance / Label Source ($B=640$ Equal) | Loss Form | Reliability Weighting |
|---|---|---|---|---|
| `M1_global_hard` | Global | Task A Pooled ($1 \times 640$), hard sign | Hinge | None |
| `M2_within_hard` | Within-Condition | Task A Pooled ($1 \times 640$), hard sign | Hinge | None |
| `A1_hard_bce` | Within-Condition | Task A Pooled ($1 \times 640$), hard `{0,1}` | Logistic BCE ($\tau$) | None ($w=1$) |
| `A2_soft_bce` | Within-Condition | Task B $R=16 \times 40$, soft $\hat{p}_{ijk}$ | Logistic BCE ($\tau$) | None ($w=1$) |
| `A3_weighted_hard` | Within-Condition | Task B $R=16 \times 40$, hard $\mathbb{1}[\hat{p}>0.5]$ | Logistic BCE ($\tau$) | Hoeffding $w=(2q^L-1)^\gamma$ |
| `A4_weighted_soft_emp` | Within-Condition | Task B $R=16 \times 40$, soft $\hat{p}_{ijk}$ | Logistic BCE ($\tau$) | Empirical $(2\hat{q}-1)^\gamma$ |
| `A5_selective_thresh` | Within-Condition | Task B $R=16 \times 40$, soft $\hat{p}_{ijk}$ | Logistic BCE ($\tau$) | Hard threshold $\mathbb{1}[\hat{q} \ge \tau_{\text{sel}}]$ |
| **`UCOGL`** | Within-Condition | Task B $R=16 \times 40$, soft $\hat{p}_{ijk}$ | Logistic BCE ($\tau$) | **Hoeffding $w=(2q^L-1)^\gamma$** |

---

## 4. Data Partitioning, Leakage Controls & Hyperparameter Isolation

1. **Split Independence**: Train ($G_{\text{tr}}=16$), Validation ($G_{\text{val}}=6$), and Test ($G_{\text{te}}=8$) groups are generated from completely disjoint RNG seeds with zero overlapping trajectories and disjoint condition draws.
2. **MC Stream Independence**: Earlier within-dataset roles had different offsets, but offsets overlapped across some nominal dataset seeds. The replacement dataset scheme namespaces seed roots by mechanism, task mode, data seed and role. The earlier results are preserved as exploratory evidence. Held-out within-condition geometry uses a finite empirical reference with $M_{\text{test}}=512$.
3. **Train-Only Standardization**: Trajectory normalization scales $\hat{\sigma}_{\text{train}}$, history standardizers, and descriptor standardizers are fitted **strictly on the training split**.
4. **Validation-Only Hyperparameter Freeze**: Global $(\tau, \gamma, \delta, \tau_{\text{sel}})$ are selected exclusively on the Validation split of isolated `pilot_data_seed = 11` (`pilot_train_seeds = [301, 302, 303]`) and frozen before running a single confirmatory seed (`201..205`). Test splits are NEVER touched during model selection.

---

## 5. Pre-Registered Statistical Inference & Acceptance Criteria

- **Primary Comparisons**: `UCOGL vs M1`, `UCOGL vs M2`, `UCOGL vs A2_soft_bce`, `UCOGL vs A3_weighted_hard`.
- **Hierarchical Clustering Unit**: Independent **`data_seed`** ($C = 5$ independent dataset clusters per mechanism). Training seeds nested within a `data_seed` are aggregated to cluster means prior to inference and resampled via **two-stage hierarchical cluster bootstrap** (5,000 replicates) for 95% CIs; never treated as $25$ independent datasets.
- **Hypothesis Tests**: Paired cluster-level exact sign-flip test ($2^5 = 32$ combinations, $p_{\min} = 0.0625$ noted transparently) alongside cluster-level paired $t$-test, Cohen's $d_z$, and **Holm-Bonferroni** family-wise multiplicity adjustment across the pre-registered primary comparison family.
- **Acceptance Criteria**:
  1. Final-budget Oracle convergence verified (`CONVERGED` vs honest `REFERENCE_UNRESOLVED`).
  2. Equal-budget contrasts control the relevant label source, loss scaling and encoder. Negative results and earlier comparison limitations remain in the audit trail.
  3. Replicable results across independent `data_seed` clusters with hierarchical inference.
  4. Theoretical theorems strictly match implemented statistical objects (explicit assumptions & heavy-tail caveats).
  5. Independent leak-free downstream retrieval & proper scoring evaluation completed.
  6. Reproducible analysis from YAML and the saved raw data, with unit/regression tests and V1–V2.2.1 immutability checked.

## 6. Amendments before the replacement runs

- **E2 independent check.** Keep the E1 references and original cross-metric results. Recompute each control metric against an independent reference in its own geometry with a fixed Sliced W1 projection seed and an independently fixed MMD bandwidth. For the Energy Distance ordinal check, orient each triplet by the independently estimated E1 reference and exclude the unresolved mixture reference. Estimate reliability using the first 16 repeats from the calibration stream. Use a disjoint stream to estimate majority agreement and the error of mean margins for $R=1,4,16$.
- **E3 partitioned revalidation.** Four condition-aware mechanisms use dataset seeds 601–605 and training seeds 4001–4005. Carry over the original validation-only choices and use the same fixed token/ordinal weights, the same triplet denominator and $B=640$ for all arms. Add a hard version of the same repeat labels for the soft-label contrast. Compare selection to continuous empirical weights, compare empirical weights to lower-bound weights, and compare pooled to averaged distance supervision for M2. This revision was frozen after identifying design issues in earlier runs and before evaluating the replacement seeds. Earlier E3 results retain their original estimands, including weight-sum normalization.
- **E3 test-reference check.** Rescore the frozen embeddings on two new independent empirical Energy Distance streams of 4096 trajectories per anchor. Apply the original E1 gate to each test panel. The main macro summary includes the mechanisms whose five panels all pass. Save the previous 512-sample test scores for sensitivity. The holdout does not select hyperparameters, training checkpoints, or the distance metric.
- **E3 fixed training budget.** Run the four primary baseline comparisons on dataset seeds 751–755 and model seeds 5101–5103. All five arms complete 35 epochs over the same batches and choose a checkpoint by the same validation rule. Keep the 640-trajectory annotation budget and the previously frozen labels and hyperparameters. Score each frozen embedding with dual 4096-draw references and apply the same gate. This separate run addresses actual optimization effort under the common early-stopping rule in the broader ablation.
- **E4 independent checks.** Freeze validation/test anchor counts at 12 per group. Verify equality of held-out histories and conditions, and use the base setting's training scales for the common test matrix whenever H is fixed. The model's preprocessing and validation scales are fitted within each setting. The fixed-A sweep uses 6, 12 and 24 training anchors per group. For G, H, M, fixed-M R and fixed-B R/M, compare one pre-specified alternative each against the A=12 base case. All use five dataset seeds and three training seeds. The H contrast uses separate simulated histories at each length and freezes tokenization. The original broad 3×3 sweeps remain exploratory.
- **E5 partitioned revalidation.** Dataset seeds 651–655 and training seeds 4501–4503 are separate from E3 and the pilot. Run both task modes, $K=5,10,20$, with $K=10$ fixed for primary downstream contrasts. The DGCE/FDAR arm uses the original token, ranking and distance-regression loss with the same pooled Energy Distance input and backbone as the study. Each oracle cross-reference stream has 256 draws per anchor. Local W1 uses 64 equal-weight resamples on each side. Energy and Variogram Scores and Marginal CRPS are computed against held-out observed futures. Report coordinate-wise coverage and all-coordinate intersection coverage separately.
- **Inference.** Retain the exact paired sign-flip test at the dataset level. Its two-sided floor at five clusters is 0.0625. Report paired $t$ inference under its assumptions, $d_z$, and hierarchical bootstrap intervals. Mechanism-level and equal-mechanism macro comparisons have separate Holm families within each metric. The report code uses 2,500 resamples on a fixed seed. Model seeds stay nested within the dataset-level analysis.
