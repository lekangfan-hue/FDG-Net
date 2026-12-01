# 04 — Geometry Preservation & Ablation Experiment Report

## 1. Main Benchmark Across Five Stochastic Generators (3 Seeds, Mean ± Std)

| Generator | Method | Test Spearman ↑ | Precision@10 ↑ | Local $W_1@10$ ↓ |
|---|---|---:|---:|---:|
| Gaussian VAR | Raw Euclidean | 0.8112 ± 0.0479 | 0.4984 ± 0.0299 | 0.8360 ± 0.0357 (Oracle 0.7713) |
| Gaussian VAR | MSE Encoder | 0.8239 ± 0.0277 | 0.5445 ± 0.0523 | 0.8240 ± 0.0551 (Oracle 0.7713) |
| Gaussian VAR | SSL Encoder | 0.4178 ± 0.0404 | 0.3185 ± 0.0343 | 0.9181 ± 0.0461 (Oracle 0.7713) |
| Gaussian VAR | FDAR / DGCE | 0.9558 ± 0.0140 | 0.6680 ± 0.1072 | 0.8012 ± 0.0628 (Oracle 0.7713) |
| Student-t VAR | Raw Euclidean | 0.3201 ± 0.0668 | 0.1911 ± 0.0203 | 1.0493 ± 0.0477 (Oracle 0.9954) |
| Student-t VAR | MSE Encoder | 0.6030 ± 0.0705 | 0.3388 ± 0.0242 | 1.0246 ± 0.0532 (Oracle 0.9954) |
| Student-t VAR | SSL Encoder | 0.2832 ± 0.0129 | 0.2125 ± 0.0154 | 1.0500 ± 0.0425 (Oracle 0.9954) |
| Student-t VAR | FDAR / DGCE | 0.8376 ± 0.0305 | 0.5055 ± 0.0120 | 1.0114 ± 0.0506 (Oracle 0.9954) |
| Mixture VAR | Raw Euclidean | 0.0036 ± 0.0028 | 0.0831 ± 0.0090 | 0.7930 ± 0.0355 (Oracle 0.3189) |
| Mixture VAR | MSE Encoder | 0.6905 ± 0.0745 | 0.3086 ± 0.0162 | 0.4672 ± 0.0260 (Oracle 0.3189) |
| Mixture VAR | SSL Encoder | 0.3065 ± 0.0995 | 0.1615 ± 0.0347 | 0.6058 ± 0.0784 (Oracle 0.3189) |
| Mixture VAR | FDAR / DGCE | 0.9329 ± 0.0131 | 0.5477 ± 0.0633 | 0.3763 ± 0.0120 (Oracle 0.3189) |
| VAR-GARCH | Raw Euclidean | 0.5473 ± 0.1048 | 0.2620 ± 0.0351 | 1.1165 ± 0.0081 (Oracle 1.0749) |
| VAR-GARCH | MSE Encoder | 0.3707 ± 0.0372 | 0.1659 ± 0.0224 | 1.1430 ± 0.0089 (Oracle 1.0749) |
| VAR-GARCH | SSL Encoder | 0.0650 ± 0.0249 | 0.0964 ± 0.0087 | 1.1679 ± 0.0111 (Oracle 1.0749) |
| VAR-GARCH | FDAR / DGCE | 0.7952 ± 0.0451 | 0.3031 ± 0.0151 | 1.1166 ± 0.0060 (Oracle 1.0749) |
| Regime-Switching VAR | Raw Euclidean | 0.1088 ± 0.0626 | 0.1000 ± 0.0095 | 1.0943 ± 0.0249 (Oracle 1.0456) |
| Regime-Switching VAR | MSE Encoder | 0.2601 ± 0.1104 | 0.1180 ± 0.0359 | 1.0928 ± 0.0289 (Oracle 1.0456) |
| Regime-Switching VAR | SSL Encoder | 0.0039 ± 0.0055 | 0.0703 ± 0.0016 | 1.1093 ± 0.0257 (Oracle 1.0456) |
| Regime-Switching VAR | FDAR / DGCE | 0.7092 ± 0.0267 | 0.2102 ± 0.0343 | 1.0759 ± 0.0239 (Oracle 1.0456) |

## 2. Per-Token Descriptor Prediction Performance (FDAR / DGCE, Standardized Space)

| Generator | Location MAE (R²) | Temporal MAE (R²) | Coupling MAE (R²) | Tail-Mode MAE (R²) |
|---|---:|---:|---:|---:|
| Gaussian VAR | 0.2029 (R²=0.911) | 0.2657 (R²=0.817) | 0.3733 (R²=0.757) | 0.4263 (R²=0.553) |
| Student-t VAR | 0.3199 (R²=0.830) | 0.7000 (R²=-0.005) | 0.7263 (R²=0.105) | 0.5923 (R²=0.348) |
| Mixture VAR | 0.2155 (R²=0.913) | 0.3526 (R²=0.702) | 0.3194 (R²=0.789) | 0.3293 (R²=0.647) |
| VAR-GARCH | 0.6844 (R²=0.198) | 0.4982 (R²=0.508) | 0.6941 (R²=0.224) | 0.6986 (R²=0.206) |
| Regime-Switching VAR | 0.6303 (R²=0.291) | 0.7083 (R²=0.150) | 0.7439 (R²=0.110) | 0.7235 (R²=0.146) |

## 3. Controlled Statistical-Difference Diagnostic Scenarios (Section 6.2, 3 Seeds)

| Distributional Difference Type | Raw Euclidean ρ | MSE Encoder ρ | SSL Encoder ρ | FDAR / DGCE ρ | Local $W_1@10$ (FDAR vs MSE) |
|---|---:|---:|---:|---:|---:|
| 1. Same Mean, Diff Variance | 0.9531 ± 0.0030 | 0.6202 ± 0.0149 | 0.0839 ± 0.0487 | **0.9169 ± 0.0125** | 0.9864 vs 1.0025 |
| 2. Same Mean/Var, Diff Temporal ACF | 0.0352 ± 0.0415 | -0.0289 ± 0.0690 | 0.0227 ± 0.0196 | **0.8248 ± 0.0145** | 1.1742 vs 1.1989 |
| 3. Same Marginals, Diff Coupling | 0.0178 ± 0.0426 | 0.0946 ± 0.0098 | 0.3919 ± 0.0617 | **0.8797 ± 0.0192** | 1.1913 vs 1.2153 |
| 4. Same Mean/Var, Diff Tail Heaviness | 0.3957 ± 0.1232 | 0.1415 ± 0.0873 | -0.0255 ± 0.0483 | **0.3953 ± 0.0640** | 1.2094 vs 1.2106 |
| 5. Same Mean/Var, Diff Multimodality | -0.0291 ± 0.0234 | 0.1448 ± 0.1186 | 0.2143 ± 0.0112 | **0.9065 ± 0.0060** | 1.0208 vs 1.0694 |

## 4. Token & Loss Ablation Study (Section 6.3, 3 Seeds)

| Variant | Mixture VAR ρ | VAR-GARCH ρ | Regime-Switching ρ | Mean ρ ↑ | Mean P@10 ↑ | Mean Local $W_1@10$ ↓ |
|---|---:|---:|---:|---:|---:|---:|
| DGCE-1 | 0.9359 | 0.7817 | 0.7178 | 0.8118 | 0.3315 | 0.8585 |
| DGCE-2 | 0.9345 | 0.7874 | 0.7137 | 0.8119 | 0.3493 | 0.8573 |
| DGCE-3 | 0.9342 | 0.8007 | 0.6896 | 0.8082 | 0.3556 | 0.8557 |
| DGCE-4 | 0.9329 | 0.7952 | 0.7092 | 0.8124 | 0.3536 | 0.8563 |
| FDAR-1 | 0.8996 | 0.4245 | 0.4358 | 0.5866 | 0.2686 | 0.8711 |
| FDAR-2 | 0.9365 | 0.7752 | 0.6773 | 0.7963 | 0.3120 | 0.8631 |
| FDAR-3 | 0.9302 | 0.7858 | 0.7061 | 0.8074 | 0.3473 | 0.8570 |
| FDAR-4 | 0.9329 | 0.7952 | 0.7092 | 0.8124 | 0.3536 | 0.8563 |

## 5. Associated Figures & Raw Artifacts

- Figures: `fig03_conditional_diff_diagnostics`, `fig04_oracle_vs_embedding_scatter`, `fig05_spearman_comparison`, `fig06_precision_at_k_comparison`, `fig07_local_w1_comparison`, `fig08_token_loss_ablation` in `outputs/figures/` (300 DPI PNG + PDF).
- Raw metrics: `outputs/metrics/geometry_compare/geometry_compare_summary.json`, `outputs/metrics/diagnostic_scenarios/diagnostic_scenarios_summary.json`, `outputs/metrics/ablation/ablation_summary.json`.
