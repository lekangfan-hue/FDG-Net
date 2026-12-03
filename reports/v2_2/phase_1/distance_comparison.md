# Phase 1 — Cross-Metric Distance Comparison, Sensitivity & Runtime Benchmark

## 1. Finite-Sample Comparison at $M = 256$ (20 Independent MC Repetitions)

| Oracle | Metric | Spearman vs Own Ref [95% MC CI] | Kendall | Pairwise Order Acc | Top-5 Overlap | Distance SNR |
|---|---|---:|---:|---:|---:|---:|
| `gaussian_temporal` | `exact_w1` | 0.9687 [0.952, 0.981] | 0.8664 | 0.9332 | 0.905 | 10.78 |
| `gaussian_temporal` | `sinkhorn_w1` | 0.9790 [0.967, 0.987] | 0.8909 | 0.9455 | 0.934 | 12.02 |
| `gaussian_temporal` | `sliced_w1_256` | 0.9914 [0.988, 0.994] | 0.9227 | 0.9614 | 0.768 | 10.11 |
| `gaussian_temporal` | `energy_distance` | 0.9943 [0.992, 0.996] | 0.9383 | 0.9690 | 0.785 | 9.91 |
| `gaussian_temporal` | `rbf_mmd_med` | 0.9943 [0.992, 0.996] | 0.9383 | 0.9690 | 0.785 | 9.88 |
| `gaussian_coupling` | `exact_w1` | 0.9700 [0.960, 0.978] | 0.8531 | 0.9265 | 0.893 | 8.92 |
| `gaussian_coupling` | `sinkhorn_w1` | 0.9793 [0.972, 0.987] | 0.8794 | 0.9397 | 0.905 | 9.79 |
| `gaussian_coupling` | `sliced_w1_256` | 0.9724 [0.962, 0.981] | 0.8617 | 0.9308 | 0.833 | 4.78 |
| `gaussian_coupling` | `energy_distance` | 0.9782 [0.968, 0.984] | 0.8772 | 0.9386 | 0.843 | 4.98 |
| `gaussian_coupling` | `rbf_mmd_med` | 0.9782 [0.968, 0.984] | 0.8773 | 0.9386 | 0.839 | 4.98 |
| `student_t` | `exact_w1` | nan [nan, nan] | nan | nan | nan | 1.25 |
| `student_t` | `sinkhorn_w1` | 0.7359 [0.627, 0.855] | 0.5526 | 0.7763 | 0.567 | 1.30 |
| `student_t` | `sliced_w1_256` | 0.9709 [0.964, 0.977] | 0.8571 | 0.9285 | 0.828 | 4.34 |
| `student_t` | `energy_distance` | 0.9808 [0.978, 0.984] | 0.8845 | 0.9423 | 0.870 | 5.15 |
| `student_t` | `rbf_mmd_med` | 0.9808 [0.978, 0.984] | 0.8847 | 0.9423 | 0.869 | 5.15 |
| `garch_clustering` | `exact_w1` | 0.9903 [0.984, 0.994] | 0.9267 | 0.9634 | 0.945 | 8.54 |
| `garch_clustering` | `sinkhorn_w1` | 0.9917 [0.985, 0.995] | 0.9336 | 0.9668 | 0.938 | 8.67 |
| `garch_clustering` | `sliced_w1_256` | 0.9796 [0.972, 0.987] | 0.8781 | 0.9391 | 0.872 | 5.65 |
| `garch_clustering` | `energy_distance` | 0.9853 [0.980, 0.990] | 0.8987 | 0.9493 | 0.898 | 5.77 |
| `garch_clustering` | `rbf_mmd_med` | 0.9855 [0.980, 0.990] | 0.8990 | 0.9495 | 0.898 | 5.76 |
| `moment_matched_bimodal` | `exact_w1` | nan [nan, nan] | nan | nan | nan | 0.33 |
| `moment_matched_bimodal` | `sinkhorn_w1` | nan [nan, nan] | nan | nan | nan | 0.38 |
| `moment_matched_bimodal` | `sliced_w1_256` | nan [nan, nan] | nan | nan | nan | 0.19 |
| `moment_matched_bimodal` | `energy_distance` | nan [nan, nan] | nan | nan | nan | 0.19 |
| `moment_matched_bimodal` | `rbf_mmd_med` | nan [nan, nan] | nan | nan | nan | 0.19 |

## 2. Sinkhorn Regularization Sensitivity vs Exact LSA ($M = 256$)

| Oracle | Sinkhorn reg | Spearman vs Exact LSA | MAE vs Exact LSA | Rel Err vs Exact LSA |
|---|---:|---:|---:|---:|
| `gaussian_temporal` | 0.05 | 0.9973 | 0.0903 | 0.0762 |
| `gaussian_temporal` | 0.10 | 0.9804 | 0.1502 | 0.1267 |
| `gaussian_temporal` | 0.20 | 0.9250 | 0.1859 | 0.1568 |
| `gaussian_temporal` | 0.50 | 0.8435 | 0.2075 | 0.1751 |
| `gaussian_coupling` | 0.05 | 0.9981 | 0.0895 | 0.0755 |
| `gaussian_coupling` | 0.10 | 0.9901 | 0.1499 | 0.1264 |
| `gaussian_coupling` | 0.20 | 0.9480 | 0.1863 | 0.1571 |
| `gaussian_coupling` | 0.50 | 0.7577 | 0.2086 | 0.1759 |
| `student_t` | 0.05 | 0.9943 | 0.0929 | 0.0791 |
| `student_t` | 0.10 | 0.9808 | 0.1556 | 0.1323 |
| `student_t` | 0.20 | 0.9697 | 0.1894 | 0.1612 |
| `student_t` | 0.50 | 0.9631 | 0.2093 | 0.1780 |
| `garch_clustering` | 0.05 | 0.9998 | 0.0920 | 0.0782 |
| `garch_clustering` | 0.10 | 0.9978 | 0.1517 | 0.1290 |
| `garch_clustering` | 0.20 | 0.9956 | 0.1845 | 0.1568 |
| `garch_clustering` | 0.50 | 0.9940 | 0.2036 | 0.1731 |
| `moment_matched_bimodal` | 0.05 | 0.9832 | 0.0678 | 0.0675 |
| `moment_matched_bimodal` | 0.10 | 0.9652 | 0.1783 | 0.1775 |
| `moment_matched_bimodal` | 0.20 | 0.8875 | 0.2811 | 0.2799 |
| `moment_matched_bimodal` | 0.50 | 0.8233 | 0.3508 | 0.3492 |

## 3. Runtime & Peak GPU Memory Benchmark ($Y \in \mathbb{R}^{120}$)

| Metric | $M$ | Latency / Pair | Peak GPU VRAM |
|---|---:|---:|---:|
| `exact_w1_lsa` | 32 | 0.059 ms | 8.1 MB |
| `sinkhorn_w1_gpu` | 32 | 0.151 ms | 9.6 MB |
| `sliced_w1_256_gpu` | 32 | 0.017 ms | 11.8 MB |
| `energy_distance_gpu` | 32 | 0.113 ms | 8.3 MB |
| `rbf_mmd_gpu` | 32 | 0.124 ms | 8.3 MB |
| `exact_w1_lsa` | 64 | 0.205 ms | 8.1 MB |
| `sinkhorn_w1_gpu` | 64 | 0.147 ms | 11.2 MB |
| `sliced_w1_256_gpu` | 64 | 0.019 ms | 15.3 MB |
| `energy_distance_gpu` | 64 | 0.127 ms | 8.6 MB |
| `rbf_mmd_gpu` | 64 | 0.137 ms | 8.6 MB |
| `exact_w1_lsa` | 128 | 0.879 ms | 8.1 MB |
| `sinkhorn_w1_gpu` | 128 | 0.150 ms | 16.2 MB |
| `sliced_w1_256_gpu` | 128 | 0.018 ms | 23.3 MB |
| `energy_distance_gpu` | 128 | 0.129 ms | 9.0 MB |
| `rbf_mmd_gpu` | 128 | 0.141 ms | 9.1 MB |
| `exact_w1_lsa` | 256 | 4.053 ms | 8.1 MB |
| `sinkhorn_w1_gpu` | 256 | 0.170 ms | 35.1 MB |
| `sliced_w1_256_gpu` | 256 | 0.024 ms | 36.6 MB |
| `energy_distance_gpu` | 256 | 0.143 ms | 10.3 MB |
| `rbf_mmd_gpu` | 256 | 0.156 ms | 10.5 MB |
| `exact_w1_lsa` | 512 | 18.842 ms | 8.1 MB |
| `sinkhorn_w1_gpu` | 512 | 0.319 ms | 100.5 MB |
| `sliced_w1_256_gpu` | 512 | 0.036 ms | 65.1 MB |
| `energy_distance_gpu` | 512 | 0.142 ms | 13.9 MB |
| `rbf_mmd_gpu` | 512 | 0.153 ms | 14.9 MB |
| `exact_w1_lsa` | 1024 | 92.445 ms | 8.1 MB |
| `sinkhorn_w1_gpu` | 1024 | 3.001 ms | 452.8 MB |
| `sliced_w1_256_gpu` | 1024 | 0.062 ms | 121.9 MB |
| `energy_distance_gpu` | 1024 | 0.189 ms | 25.8 MB |
| `rbf_mmd_gpu` | 1024 | 0.206 ms | 29.8 MB |
