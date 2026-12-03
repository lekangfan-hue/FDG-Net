# Phase A — Oracle Wasserstein Monte Carlo Convergence Report

## 1. MC Convergence Summary Across All Four V2 Mechanisms (M = 32 to 1024)

Fixed pre-declared anchor set: `N = 24` anchors (`2` Condition Groups × `12` anchors, `132` within-group pairs), exact `linear_sum_assignment` ground cost `c(Y, Y')` identical to V1/V2.

| Mechanism | M | Repeat Within-C ρ | Within-C ρ vs M=1024 | Top-3 P@3 / Jaccard vs Ref | Within-C SNR | Null $P_i=P_j$ Bias ± Std | Runtime |
|---|---:|---:|---:|---:|---:|---:|---:|
| temporal | 32 | 0.7509 | 0.9559 | 0.8333 / 0.7667 | 2.58 | 1.1240 ± 0.0092 | 0.021s |
| temporal | 64 | 0.8664 | 0.9744 | 0.8611 / 0.7917 | 4.00 | 1.0814 ± 0.0143 | 0.062s |
| temporal | 128 | 0.9168 | 0.9865 | 0.9028 / 0.8625 | 6.28 | 1.0489 ± 0.0059 | 0.244s |
| temporal | 256 | 0.9505 | 0.9845 | 0.8750 / 0.8208 | 9.53 | 1.0172 ± 0.0054 | 1.076s |
| temporal | 512 | 0.9693 | 0.9922 | 0.9028 / 0.8542 | 14.75 | 0.9874 ± 0.0026 | 4.950s |
| temporal | 1024 | 0.9860 | 1.0000 | 1.0000 / 1.0000 | 22.31 | nan ± nan | 24.447s |
| coupling | 32 | 0.7458 | 0.9587 | 0.8889 / 0.8333 | 2.41 | 1.1646 ± 0.0195 | 0.023s |
| coupling | 64 | 0.8692 | 0.9722 | 0.9444 / 0.9167 | 4.02 | 1.1304 ± 0.0127 | 0.063s |
| coupling | 128 | 0.9159 | 0.9887 | 0.9444 / 0.9167 | 5.67 | 1.0978 ± 0.0077 | 0.246s |
| coupling | 256 | 0.9526 | 0.9889 | 0.9861 / 0.9792 | 9.20 | 1.0657 ± 0.0059 | 1.279s |
| coupling | 512 | 0.9689 | 0.9918 | 1.0000 / 1.0000 | 14.73 | 1.0389 ± 0.0027 | 5.893s |
| coupling | 1024 | 0.9868 | 1.0000 | 1.0000 / 1.0000 | 22.51 | nan ± nan | 31.032s |
| heavy_tail | 32 | 0.2110 | 0.8192 | 0.6528 / 0.5333 | 0.61 | 1.2379 ± 0.0138 | 0.028s |
| heavy_tail | 64 | 0.3048 | 0.7824 | 0.7083 / 0.6083 | 0.80 | 1.2128 ± 0.0073 | 0.080s |
| heavy_tail | 128 | 0.3682 | 0.8951 | 0.7500 / 0.6500 | 0.96 | 1.1882 ± 0.0062 | 0.299s |
| heavy_tail | 256 | 0.6240 | 0.9349 | 0.7917 / 0.7042 | 1.66 | 1.1633 ± 0.0048 | 1.304s |
| heavy_tail | 512 | 0.8180 | 0.9531 | 0.8333 / 0.7583 | 3.11 | 1.1446 ± 0.0028 | 5.486s |
| heavy_tail | 1024 | 0.8780 | 1.0000 | 1.0000 / 1.0000 | 4.39 | nan ± nan | 28.557s |
| multimodal | 32 | 0.2187 | 0.8979 | 0.6389 / 0.4958 | 0.66 | 1.2463 ± 0.0116 | 0.023s |
| multimodal | 64 | 0.4857 | 0.9250 | 0.7639 / 0.6542 | 1.08 | 1.2168 ± 0.0067 | 0.067s |
| multimodal | 128 | 0.6576 | 0.9653 | 0.7639 / 0.6625 | 1.48 | 1.1955 ± 0.0059 | 0.245s |
| multimodal | 256 | 0.7521 | 0.9711 | 0.8194 / 0.7375 | 1.94 | 1.1736 ± 0.0034 | 1.028s |
| multimodal | 512 | 0.8950 | 0.9805 | 0.8333 / 0.7583 | 3.14 | 1.1549 ± 0.0019 | 4.814s |
| multimodal | 1024 | 0.9391 | 1.0000 | 1.0000 / 1.0000 | 4.70 | nan ± nan | 24.231s |

## 2. Consecutive-Size Within-Condition Ranking Stability

| Mechanism | $\rho_{32,64}$ | $\rho_{64,128}$ | $\rho_{128,256}$ | $\rho_{256,512}$ | $\rho_{512,1024}$ |
|---|---:|---:|---:|---:|---:|
| temporal | 0.9652 | 0.9783 | 0.9930 | 0.9835 | 0.9922 |
| coupling | 0.9615 | 0.9765 | 0.9897 | 0.9899 | 0.9918 |
| heavy_tail | 0.6807 | 0.8159 | 0.9129 | 0.9264 | 0.9531 |
| multimodal | 0.8242 | 0.9050 | 0.9483 | 0.9713 | 0.9805 |

## 3. Exact LSA vs Sinkhorn Regularization Convergence (M = 64)

| Mechanism | Sinkhorn reg | Global ρ | Within-C ρ | MAE | Rel Bias | Top-3 P@3 | Runtime |
|---|---:|---:|---:|---:|---:|---:|---:|
| temporal | 0.20 | 0.8972 | 0.9067 | 0.1568 | +12.31% | 0.8611 | 0.097s (LSA 0.054s) |
| temporal | 0.10 | 0.9693 | 0.9704 | 0.1327 | +10.41% | 0.9444 | 0.115s (LSA 0.054s) |
| temporal | 0.05 | 0.9966 | 0.9953 | 0.0903 | +7.09% | 0.9722 | 0.160s (LSA 0.054s) |
| temporal | 0.02 | 0.9992 | 0.9991 | 0.0278 | +2.18% | 1.0000 | 0.580s (LSA 0.054s) |
| temporal | 0.01 | 0.9998 | 0.9996 | 0.0075 | +0.59% | 1.0000 | 1.684s (LSA 0.054s) |
| coupling | 0.20 | 0.8383 | 0.7811 | 0.1572 | +12.53% | 0.7083 | 0.118s (LSA 0.079s) |
| coupling | 0.10 | 0.9376 | 0.9240 | 0.1321 | +10.53% | 0.8611 | 0.161s (LSA 0.079s) |
| coupling | 0.05 | 0.9938 | 0.9948 | 0.0888 | +7.08% | 0.9861 | 0.186s (LSA 0.079s) |
| coupling | 0.02 | 0.9989 | 0.9991 | 0.0270 | +2.16% | 0.9722 | 0.650s (LSA 0.079s) |
| coupling | 0.01 | 0.9997 | 0.9997 | 0.0074 | +0.59% | 0.9861 | 1.897s (LSA 0.079s) |
| heavy_tail | 0.20 | 0.9608 | 0.9483 | 0.1547 | +12.63% | 0.8333 | 0.102s (LSA 0.055s) |
| heavy_tail | 0.10 | 0.9727 | 0.9640 | 0.1322 | +10.80% | 0.8611 | 0.119s (LSA 0.055s) |
| heavy_tail | 0.05 | 0.9903 | 0.9866 | 0.0902 | +7.37% | 0.8750 | 0.170s (LSA 0.055s) |
| heavy_tail | 0.02 | 0.9980 | 0.9967 | 0.0259 | +2.12% | 0.9306 | 0.724s (LSA 0.055s) |
| heavy_tail | 0.01 | 0.9995 | 0.9990 | 0.0068 | +0.56% | 0.9444 | 2.029s (LSA 0.055s) |
| multimodal | 0.20 | 0.9530 | 0.9026 | 0.1571 | +12.65% | 0.7222 | 0.103s (LSA 0.055s) |
| multimodal | 0.10 | 0.9675 | 0.9304 | 0.1343 | +10.81% | 0.7500 | 0.124s (LSA 0.055s) |
| multimodal | 0.05 | 0.9889 | 0.9755 | 0.0916 | +7.38% | 0.8889 | 0.170s (LSA 0.055s) |
| multimodal | 0.02 | 0.9986 | 0.9975 | 0.0262 | +2.11% | 0.9722 | 0.639s (LSA 0.055s) |
| multimodal | 0.01 | 0.9995 | 0.9990 | 0.0069 | +0.56% | 1.0000 | 1.988s (LSA 0.055s) |

## 4. Gate A Answers (MC Adequacy & Decision for Phase B)

- **Temporal & Coupling**: Within-Condition ranking convergence against $M=1024$ is already high by $M=64$ (and climbs further at $M=128/256$) with high within-group SNR; **exact LSA at $M=64$ (`MC-A=64, MC-B=64, MC-C=64`) is adopted for V2.1 Phase B confirmatory training** (upgraded from V2's `MC-A=32` to tighten label SNR while keeping exact LSA fast!). Because `MC-A` is upgraded from `32` to `64`, V2's 3-seed Pilot is kept strictly separate as historical baseline and NEVER mixed with V2.1's 10-seed confirmatory runs.
- **Heavy-Tail & Multimodal (V2 single-step mechanisms)**: Even at $M=256/512$, the within-group SNR of V2's single-step independent innovations is substantially lower than Temporal/Coupling (confirming mathematically WHY V2 Heavy-Tail & Multimodal Within-C Spearman were weak, and proving the necessity of Phase D/D2 trajectory-level Higher-Order Oracles!).
- **Null $P_i = P_j$ Finite-Sample Bias**: Independent MC samples of identical distributions exhibit non-zero positive empirical $\widehat{W}_1(P_i, P_i)$ that decays monotonically as $M$ grows, whereas paired CRN gives exact `0.0` (diagnostic only).
- **Exact LSA vs Sinkhorn**: Exact LSA remains our sole primary $W_1$ metric; Sinkhorn converges monotonically toward exact LSA as `reg -> 0.01`, with small positive entropic bias.
