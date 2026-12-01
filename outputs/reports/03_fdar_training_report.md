# 03 — FDAR Training Convergence Report

## 1. Optimization Setup

- **Objective**: $\mathcal{L}_{\mathrm{FDAR}} = \mathcal{L}_{\mathrm{token}} + 1.0\,\mathcal{L}_{\mathrm{rank}} + 0.2\,\mathcal{L}_{\mathrm{dist}}$
- **Optimizer**: AdamW (`lr=1e-3`, `weight_decay=1e-4`), Cosine Annealing LR (`min_lr=1e-5`), gradient clipping (`1.0`), early stopping (`patience=15`, selected strictly on validation).
- **Zero Oracle Leakage in Baselines**: MSE Encoder early-stops strictly on validation MSE; SSL Encoder early-stops strictly on validation NT-Xent loss.

## 2. Training Dynamics (Seed 42 Representative Runs)

| Generator | Epochs Run | Best Epoch | Train Total Loss (Start → End) | Val Total Loss (Start → End) | Best Val Spearman | Test Spearman |
|---|---:|---:|---|---|---:|---:|
| Gaussian VAR | 40 | 24 | 0.4841 → 0.0984 | 0.4549 → 0.1183 | 0.9350 | 0.9408 |
| Student-t VAR | 40 | 24 | 0.4702 → 0.2294 | 0.4751 → 0.3183 | 0.8732 | 0.8698 |
| Mixture VAR | 28 | 12 | 0.5704 → 0.0739 | 0.5228 → 0.0875 | 0.9420 | 0.9451 |
| VAR-GARCH | 48 | 32 | 0.5593 → 0.2278 | 0.5376 → 0.3617 | 0.7729 | 0.7596 |
| Regime-Switching VAR | 40 | 24 | 0.5735 → 0.2385 | 0.5475 → 0.3845 | 0.7383 | 0.7169 |

## 3. Observations

- Across all five stochastic generators, total loss, token descriptor Huber loss, stratified triplet ranking loss, and log-distance regression loss decrease smoothly without NaN/Inf instabilities.
- Early stopping prevents overfitting, with validation Spearman closely tracking test Spearman on independent test trajectories.
- Full per-epoch training logs and best checkpoints are persisted under `outputs/metrics/geometry_compare/<generator>/seed_<seed>/fdar_dgce/`.
