# 01 — Oracle Conditional Distribution Generator Report

## 1. Five Multivariate Stochastic Mechanisms

All five generators enforce independent trajectories across Train/Validation/Test splits (zero window overlap), fixed-history conditional Monte Carlo sampling, strictly history-only filtering (GARCH volatility recursion and HMM Hamilton forward-filtering posterior), and separate independent Monte Carlo ensembles for Oracle $W_1$ labels versus Oracle statistical descriptors.

| Generator | Cache Key (Seed 42) | Anchors (Tr/Va/Te) | MC Samples M | Test $W_1$ (Mean ± Std) | Exact vs Sinkhorn Spearman | Build Time |
|---|---|---|---|---|---|---|
| Gaussian VAR | `87bdc1ada1922e65` | 512/128/128 | 64 | 1.2519 ± 0.3867 | 0.9988 (bias +5.09%) | 17.54s |
| Student-t VAR | `888790d1f476aded` | 512/128/128 | 64 | 1.0990 ± 0.1403 | 0.9998 (bias +6.62%) | 9.83s |
| Mixture VAR | `6d51b8ce8bd1b15e` | 512/128/128 | 64 | 1.0047 ± 0.3763 | 0.9997 (bias +2.85%) | 10.08s |
| VAR-GARCH | `a7b7fa234ad2a204` | 512/128/128 | 64 | 1.1866 ± 0.0979 | 0.9995 (bias +7.26%) | 10.29s |
| Regime-Switching VAR | `7a12afa5af563b92` | 512/128/128 | 64 | 1.1220 ± 0.0646 | 0.9992 (bias +7.48%) | 13.71s |

## 2. Empirical $W_1$ Monte Carlo Convergence Analysis (M = 32, 64, 128 vs M = 256 Reference)

| Generator | M | Spearman vs M=256 | Repeat-Seed Spearman | Relative MAE vs M=256 | Mean $W_1$ |
|---|---|---|---|---|---|
| Gaussian VAR | 32 | 0.9941 | 0.9896 | 0.0419 | 1.1971 |
| Gaussian VAR | 64 | 0.9974 | 0.9964 | 0.0238 | 1.1737 |
| Gaussian VAR | 128 | 0.9984 | 0.9982 | 0.0138 | 1.1618 |
| Student-t VAR | 32 | 0.8333 | 0.7983 | 0.0833 | 1.2701 |
| Student-t VAR | 64 | 0.9466 | 0.8990 | 0.0376 | 1.2141 |
| Student-t VAR | 128 | 0.9562 | 0.9430 | 0.0239 | 1.1939 |
| Mixture VAR | 32 | 0.9464 | 0.8812 | 0.1030 | 1.0341 |
| Mixture VAR | 64 | 0.9593 | 0.9457 | 0.0941 | 1.0360 |
| Mixture VAR | 128 | 0.9805 | 0.9740 | 0.0597 | 1.0010 |
| VAR-GARCH | 32 | 0.8820 | 0.8695 | 0.0569 | 1.2026 |
| VAR-GARCH | 64 | 0.9640 | 0.9268 | 0.0350 | 1.1784 |
| VAR-GARCH | 128 | 0.9745 | 0.9722 | 0.0199 | 1.1590 |
| Regime-Switching VAR | 32 | 0.8007 | 0.7534 | 0.0695 | 1.1565 |
| Regime-Switching VAR | 64 | 0.9015 | 0.8387 | 0.0530 | 1.1391 |
| Regime-Switching VAR | 128 | 0.9130 | 0.9124 | 0.0278 | 1.1118 |

## 3. Key Verification Findings

- **Exact vs Sinkhorn Agreement**: Across all five stochastic processes, entropic Sinkhorn (`reg=0.05`) tracks exact `linear_sum_assignment` $W_1$ with Spearman $\rho > 0.99$, while exact LSA avoids positive entropic bias and runs in seconds for $N=512, M=64$ via multi-core execution.
- **MC Sample Convergence**: Increasing $M$ from 32 to 64 and 128 monotonically increases rank correlation against the $M=256$ reference and monotonically decreases relative estimation error across every generator, validating $M=64$ as a strong accuracy/compute operating point for Stage 1 training.
- **Provenance**: Summary artifact `outputs/metrics/phase1_oracle_summary.json`, log `outputs/logs/phase1_oracle.log`, cached bundles in `outputs/cache/`.
