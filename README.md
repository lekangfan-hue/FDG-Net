# FDG-Net · Future Distribution Geometry Network

## Final algorithm validation

The frozen model combines scale-invariant hierarchical geometry learning (SIHG) with a statistical structure-guided encoder (SSGE). The final study evaluates conditional distribution geometry with 30 independent synthetic seeds, two starts per seed and three chronological downstream datasets.

**Decision C** focuses the paper on statistical geometry learning. Held-out triplet accuracy was 76.561% versus 68.176% for equal weighting on the original encoder. SIHG preserves supervision scale invariance and improves over equal weighting. It did not pass the full prespecified comparison against alternative weighting strategies. Real forecasting gains were inconsistent.

[Scientific report](reports/fav/final_scientific_report.md) · [Decision](reports/fav/FINAL_RESEARCH_DECISION.md) · [Frozen protocol](reports/fav/frozen_protocol.md) · [Evidence matrix](reports/fav/claim_evidence_matrix.md) · [Reproduction](reports/fav/REPRODUCE.md)

[15-arm results](reports/fav/E3_final_ablation_report.md) · [Paired data](results/fav/primary_pairs.csv) · [All figures](figures/fav/) · [Artifact index](results/fav/artifact_manifest.csv)

The study trained 3,555 new models and reused 15 supervised baselines. Model checkpoints and simulation caches remain on the experiment host. The Git branch includes their hashes and the tables required for the paper.

![FDG-Net study design](figures/fav/figure_01.png)

---

## Historical Stage 1 overview

**Future Distribution Geometry-aware Network (未来条件分布几何感知网络)** — Stage 1 standalone research repository investigating:

- **DGCE**: Distribution Geometry-aware Condition Encoder (Temporal, Variable, Regime encoders + 4 Distribution Query Tokens)
- **FDAR**: Future-Distribution-Aware Representation Learning (`L_token + lambda_r L_rank + lambda_d L_dist`)

## Core Scientific Question

Can a neural state encoder $Z_i = E_\theta(X_i, C_i, u_i)$ learn an embedding space whose Euclidean distance faithfully preserves the Wasserstein-1 distance between future conditional trajectory distributions $P_i = P(Y \mid X_i, C_i, u_i)$, even when historical windows have similar point values?

$$W_1(P_i, P_j) \approx g(\|Z_i - Z_j\|_2)$$

## Directory Layout

- `configs/` — YAML configurations for generators, models, and experiments
- `fdgnet/data/` — Five Oracle multivariate time-series generators + train-only preprocessing
- `fdgnet/oracle/` — Conditional Monte Carlo sampler, four statistical descriptor families, exact LSA / Sinkhorn empirical $W_1$, and configuration-hashed Oracle cache
- `fdgnet/models/` — DGCE (Temporal/Variable/Regime encoders + 4 Distribution Tokens) and fair shared-backbone MSE & SSL baselines
- `fdgnet/losses/` — Token Huber loss, stratified Oracle ranking loss, log-distance regression loss, and joint FDAR loss
- `fdgnet/metrics/` — Spearman correlation, Precision@K, Local $W_1@K$, and per-token descriptor metrics
- `fdgnet/training/` — Unified FDAR and baseline trainers, evaluator, and checkpointing
- `experiments/` — Reproducible Phase 1 (Oracle), Phase 4 (Geometry, Diagnostics, Ablation), and Phase 5 (Stability) runners
- `tests/` — Pytest verification suite (31 tests covering all 16 required invariants)
- `outputs/` — Cached Oracle datasets, checkpoints, logs, metrics JSON/CSV, 300 DPI PNG + PDF figures, and Stage 1 reports

## Quick Start

```bash
cd ~/zjy_work/FDG-Net
.venv/bin/pytest -q
CUDA_VISIBLE_DEVICES=1 .venv/bin/python scripts/run_smoke.py
CUDA_VISIBLE_DEVICES=1 .venv/bin/python experiments/oracle/run_oracle_generation.py
CUDA_VISIBLE_DEVICES=1 .venv/bin/python experiments/geometry/run_geometry_compare.py
CUDA_VISIBLE_DEVICES=1 .venv/bin/python experiments/geometry/run_diagnostic_scenarios.py
CUDA_VISIBLE_DEVICES=1 .venv/bin/python experiments/ablation/run_ablation.py
CUDA_VISIBLE_DEVICES=1 .venv/bin/python experiments/stability/run_stability.py
.venv/bin/python scripts/generate_figures.py
.venv/bin/python scripts/generate_reports.py
```
