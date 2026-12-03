# Phase D2 — Moment-Matched Trajectory-Level Multimodal Analysis

Evaluates coherent trajectory-level multimodality (`moment_matched_bimodal` with EXACT $\mathbb{E}[Y]=0$ and $\operatorname{Cov}(Y)=\Sigma$ across all 3 states, plus `three_mode_mixture` with state-dependent $P(M\mid S)$, 5 seeds).

| Variant | Method | Ablation | Pooled Within-C ρ [95% Hier. CI] | Within-C P@3 | Within-C Local $W_1@3$ | Tail-Mode $R^2$ | Mode Probe Acc | Mode Sep MAE |
|---|---|---|---:|---:|---:|---:|---:|---:|
| `moment_matched_bimodal` | `raw_euclidean` | `full` | -0.0550 [-0.1364, 0.0537] | 0.2549 | 1.0515 (Ora 1.0524) | nan | 0.346 | 0.392 |
| `moment_matched_bimodal` | `mse_encoder` | `full` | -0.2281 [-0.4773, 0.1885] | 0.2687 | 1.0524 (Ora 1.0524) | nan | 0.417 | 0.365 |
| `moment_matched_bimodal` | `ssl_encoder` | `full` | 0.0103 [-0.0629, 0.0930] | 0.2799 | 1.0526 (Ora 1.0524) | nan | 0.696 | 0.235 |
| `moment_matched_bimodal` | `fdar_dgce` | `full` | -0.0966 [-0.3630, 0.2336] | 0.2590 | 1.0522 (Ora 1.0524) | 0.104 | 0.325 | 0.369 |
| `moment_matched_bimodal` | `fdar_dgce` | `drop_condition` | 0.0988 [-0.2218, 0.2899] | 0.2896 | 1.0515 (Ora 1.0524) | -0.036 | nan | nan |
| `moment_matched_bimodal` | `fdar_dgce` | `shuffle_history` | 0.2442 [-0.0379, 0.4403] | 0.2611 | 1.0514 (Ora 1.0524) | 0.108 | nan | nan |
| `moment_matched_bimodal` | `fdar_dgce` | `shuffle_time` | 0.1653 [-0.1556, 0.4101] | 0.2792 | 1.0517 (Ora 1.0524) | 0.108 | nan | nan |
| `three_mode_mixture` | `raw_euclidean` | `full` | -0.0263 [-0.0932, 0.0517] | 0.2618 | 1.0075 (Ora 0.9633) | nan | 0.346 | 0.392 |
| `three_mode_mixture` | `mse_encoder` | `full` | 0.0245 [-0.1298, 0.1177] | 0.2903 | 1.0071 (Ora 0.9633) | nan | 0.446 | 0.354 |
| `three_mode_mixture` | `ssl_encoder` | `full` | -0.0554 [-0.1135, -0.0070] | 0.3646 | 1.0035 (Ora 0.9633) | nan | 0.696 | 0.235 |
| `three_mode_mixture` | `fdar_dgce` | `full` | 0.1817 [0.1267, 0.2509] | 0.5785 | 0.9936 (Ora 0.9633) | 0.137 | 0.787 | 0.210 |
| `three_mode_mixture` | `fdar_dgce` | `drop_condition` | 0.1001 [0.0308, 0.1803] | 0.5097 | 0.9972 (Ora 0.9633) | -0.004 | nan | nan |
| `three_mode_mixture` | `fdar_dgce` | `shuffle_history` | 0.0265 [-0.0874, 0.1325] | 0.3056 | 1.0035 (Ora 0.9633) | -0.025 | nan | nan |
| `three_mode_mixture` | `fdar_dgce` | `shuffle_time` | -0.0632 [-0.1653, 0.0795] | 0.3014 | 1.0075 (Ora 0.9633) | -0.017 | nan | nan |
