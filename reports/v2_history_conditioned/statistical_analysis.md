# V2 Statistical Analysis Report (Group-Level Cluster Bootstrap)

## 1. Methodology & Pilot Scope Caveat

- **Resampling Unit**: Condition Group (never individual anchor pairs, preserving within-group correlation structure).
- **Bootstrap Repetitions**: 1,000 percentile resamples (`confidence_level = 0.95`) over pooled independent test Condition Groups across 3 Pilot seeds (`8 groups/seed × 3 seeds = 24 Condition Groups`).
- **Scope Discipline**: Three-seed Pilot results provide structured preliminary evidence; strong formal significance claims for publication should follow the Full 10-seed (`16 test groups × 10 seeds`) configuration.

## 2. Paired Group-Level Cluster Bootstrap Comparisons (Phase 2A Temporal)

| Mode | Comparison (A - B) | Metric | Mean Diff | 95% Cluster Bootstrap CI | Two-Sided p | Matched Groups |
|---|---|---|---:|---|---:|---:|
| history_only | `fdar_full_vs_drop_condition` | `within_c_spearman` | -0.0360 | [-0.0693, -0.0035] | 0.0340 | 24 |
| history_only | `fdar_full_vs_drop_condition` | `within_c_precision@3` | -0.0394 | [-0.0764, -0.0035] | 0.0360 | 24 |
| history_only | `fdar_full_vs_drop_condition` | `within_c_local_w1@3` | +0.0020 | [-0.0002, +0.0042] | 0.0720 | 24 |
| history_only | `fdar_full_vs_drop_history` | `within_c_spearman` | NA (deg) | NA | NA | 0 |
| history_only | `fdar_full_vs_drop_history` | `within_c_precision@3` | +0.1405 | [+0.1057, +0.1729] | 0.0000 | 24 |
| history_only | `fdar_full_vs_drop_history` | `within_c_local_w1@3` | -0.0243 | [-0.0275, -0.0210] | 0.0000 | 24 |
| history_only | `fdar_full_vs_shuffle_history` | `within_c_spearman` | +0.3351 | [+0.2380, +0.4287] | 0.0000 | 24 |
| history_only | `fdar_full_vs_shuffle_history` | `within_c_precision@3` | +0.1146 | [+0.0671, +0.1586] | 0.0000 | 24 |
| history_only | `fdar_full_vs_shuffle_history` | `within_c_local_w1@3` | -0.0206 | [-0.0244, -0.0160] | 0.0000 | 24 |
| history_only | `fdar_full_vs_shuffle_condition` | `within_c_spearman` | -0.0716 | [-0.1149, -0.0303] | 0.0000 | 24 |
| history_only | `fdar_full_vs_shuffle_condition` | `within_c_precision@3` | -0.0532 | [-0.0856, -0.0208] | 0.0000 | 24 |
| history_only | `fdar_full_vs_shuffle_condition` | `within_c_local_w1@3` | +0.0034 | [+0.0014, +0.0054] | 0.0000 | 24 |
| history_only | `fdar_full_vs_shuffle_time` | `within_c_spearman` | +0.2625 | [+0.1853, +0.3438] | 0.0000 | 24 |
| history_only | `fdar_full_vs_shuffle_time` | `within_c_precision@3` | +0.0914 | [+0.0486, +0.1366] | 0.0000 | 24 |
| history_only | `fdar_full_vs_shuffle_time` | `within_c_local_w1@3` | -0.0158 | [-0.0196, -0.0123] | 0.0000 | 24 |
| history_only | `fdar_full_vs_raw_euclidean_full` | `within_c_spearman` | +0.2477 | [+0.1601, +0.3332] | 0.0000 | 24 |
| history_only | `fdar_full_vs_raw_euclidean_full` | `within_c_precision@3` | +0.0440 | [-0.0023, +0.0961] | 0.0680 | 24 |
| history_only | `fdar_full_vs_raw_euclidean_full` | `within_c_local_w1@3` | -0.0148 | [-0.0184, -0.0110] | 0.0000 | 24 |
| history_only | `fdar_full_vs_mse_encoder_full` | `within_c_spearman` | +0.3870 | [+0.3176, +0.4588] | 0.0000 | 24 |
| history_only | `fdar_full_vs_mse_encoder_full` | `within_c_precision@3` | +0.1389 | [+0.1018, +0.1806] | 0.0000 | 24 |
| history_only | `fdar_full_vs_mse_encoder_full` | `within_c_local_w1@3` | -0.0218 | [-0.0251, -0.0183] | 0.0000 | 24 |
| history_only | `fdar_full_vs_ssl_encoder_full` | `within_c_spearman` | +0.6081 | [+0.5233, +0.6894] | 0.0000 | 24 |
| history_only | `fdar_full_vs_ssl_encoder_full` | `within_c_precision@3` | +0.2211 | [+0.1863, +0.2523] | 0.0000 | 24 |
| history_only | `fdar_full_vs_ssl_encoder_full` | `within_c_local_w1@3` | -0.0302 | [-0.0336, -0.0268] | 0.0000 | 24 |
| condition_only | `fdar_full_vs_drop_condition` | `within_c_spearman` | NA (deg) | NA | NA | 0 |
| condition_only | `fdar_full_vs_drop_condition` | `within_c_precision@3` | NA (deg) | NA | NA | 0 |
| condition_only | `fdar_full_vs_drop_condition` | `within_c_local_w1@3` | -0.0004 | [-0.0012, +0.0004] | 0.3000 | 24 |
| condition_only | `fdar_full_vs_drop_history` | `within_c_spearman` | NA (deg) | NA | NA | 0 |
| condition_only | `fdar_full_vs_drop_history` | `within_c_precision@3` | NA (deg) | NA | NA | 0 |
| condition_only | `fdar_full_vs_drop_history` | `within_c_local_w1@3` | -0.0002 | [-0.0009, +0.0006] | 0.6100 | 24 |
| condition_only | `fdar_full_vs_shuffle_history` | `within_c_spearman` | NA (deg) | NA | NA | 0 |
| condition_only | `fdar_full_vs_shuffle_history` | `within_c_precision@3` | NA (deg) | NA | NA | 0 |
| condition_only | `fdar_full_vs_shuffle_history` | `within_c_local_w1@3` | -0.0003 | [-0.0012, +0.0007] | 0.5160 | 24 |
| condition_only | `fdar_full_vs_shuffle_condition` | `within_c_spearman` | NA (deg) | NA | NA | 0 |
| condition_only | `fdar_full_vs_shuffle_condition` | `within_c_precision@3` | NA (deg) | NA | NA | 0 |
| condition_only | `fdar_full_vs_shuffle_condition` | `within_c_local_w1@3` | -0.0004 | [-0.0011, +0.0002] | 0.2600 | 24 |
| condition_only | `fdar_full_vs_shuffle_time` | `within_c_spearman` | NA (deg) | NA | NA | 0 |
| condition_only | `fdar_full_vs_shuffle_time` | `within_c_precision@3` | NA (deg) | NA | NA | 0 |
| condition_only | `fdar_full_vs_shuffle_time` | `within_c_local_w1@3` | -0.0006 | [-0.0015, +0.0004] | 0.2560 | 24 |
| condition_only | `fdar_full_vs_raw_euclidean_full` | `within_c_spearman` | NA (deg) | NA | NA | 0 |
| condition_only | `fdar_full_vs_raw_euclidean_full` | `within_c_precision@3` | NA (deg) | NA | NA | 0 |
| condition_only | `fdar_full_vs_raw_euclidean_full` | `within_c_local_w1@3` | +0.0002 | [-0.0007, +0.0010] | 0.6080 | 24 |
| condition_only | `fdar_full_vs_mse_encoder_full` | `within_c_spearman` | NA (deg) | NA | NA | 0 |
| condition_only | `fdar_full_vs_mse_encoder_full` | `within_c_precision@3` | NA (deg) | NA | NA | 0 |
| condition_only | `fdar_full_vs_mse_encoder_full` | `within_c_local_w1@3` | -0.0004 | [-0.0010, +0.0002] | 0.2560 | 24 |
| condition_only | `fdar_full_vs_ssl_encoder_full` | `within_c_spearman` | NA (deg) | NA | NA | 0 |
| condition_only | `fdar_full_vs_ssl_encoder_full` | `within_c_precision@3` | NA (deg) | NA | NA | 0 |
| condition_only | `fdar_full_vs_ssl_encoder_full` | `within_c_local_w1@3` | -0.0003 | [-0.0009, +0.0003] | 0.2800 | 24 |
| joint | `fdar_full_vs_drop_condition` | `within_c_spearman` | -0.0930 | [-0.1494, -0.0365] | 0.0020 | 24 |
| joint | `fdar_full_vs_drop_condition` | `within_c_precision@3` | -0.0752 | [-0.1076, -0.0405] | 0.0000 | 24 |
| joint | `fdar_full_vs_drop_condition` | `within_c_local_w1@3` | +0.0047 | [+0.0031, +0.0064] | 0.0000 | 24 |
| joint | `fdar_full_vs_drop_history` | `within_c_spearman` | NA (deg) | NA | NA | 0 |
| joint | `fdar_full_vs_drop_history` | `within_c_precision@3` | +0.1243 | [+0.0942, +0.1532] | 0.0000 | 24 |
| joint | `fdar_full_vs_drop_history` | `within_c_local_w1@3` | -0.0229 | [-0.0261, -0.0198] | 0.0000 | 24 |
| joint | `fdar_full_vs_shuffle_history` | `within_c_spearman` | +0.2837 | [+0.1969, +0.3726] | 0.0000 | 24 |
| joint | `fdar_full_vs_shuffle_history` | `within_c_precision@3` | +0.1354 | [+0.0926, +0.1771] | 0.0000 | 24 |
| joint | `fdar_full_vs_shuffle_history` | `within_c_local_w1@3` | -0.0223 | [-0.0262, -0.0187] | 0.0000 | 24 |
| joint | `fdar_full_vs_shuffle_condition` | `within_c_spearman` | -0.1157 | [-0.1534, -0.0763] | 0.0000 | 24 |
| joint | `fdar_full_vs_shuffle_condition` | `within_c_precision@3` | -0.0521 | [-0.0926, -0.0127] | 0.0100 | 24 |
| joint | `fdar_full_vs_shuffle_condition` | `within_c_local_w1@3` | +0.0035 | [+0.0015, +0.0054] | 0.0020 | 24 |
| joint | `fdar_full_vs_shuffle_time` | `within_c_spearman` | +0.2405 | [+0.1295, +0.3606] | 0.0000 | 24 |
| joint | `fdar_full_vs_shuffle_time` | `within_c_precision@3` | +0.0799 | [+0.0440, +0.1192] | 0.0000 | 24 |
| joint | `fdar_full_vs_shuffle_time` | `within_c_local_w1@3` | -0.0133 | [-0.0172, -0.0098] | 0.0000 | 24 |
| joint | `fdar_full_vs_raw_euclidean_full` | `within_c_spearman` | +0.2017 | [+0.1059, +0.3029] | 0.0000 | 24 |
| joint | `fdar_full_vs_raw_euclidean_full` | `within_c_precision@3` | +0.0278 | [-0.0185, +0.0729] | 0.2240 | 24 |
| joint | `fdar_full_vs_raw_euclidean_full` | `within_c_local_w1@3` | -0.0134 | [-0.0171, -0.0100] | 0.0000 | 24 |
| joint | `fdar_full_vs_mse_encoder_full` | `within_c_spearman` | +0.3443 | [+0.2761, +0.4137] | 0.0000 | 24 |
| joint | `fdar_full_vs_mse_encoder_full` | `within_c_precision@3` | +0.1146 | [+0.0764, +0.1562] | 0.0000 | 24 |
| joint | `fdar_full_vs_mse_encoder_full` | `within_c_local_w1@3` | -0.0197 | [-0.0227, -0.0165] | 0.0000 | 24 |
| joint | `fdar_full_vs_ssl_encoder_full` | `within_c_spearman` | +0.5620 | [+0.4873, +0.6430] | 0.0000 | 24 |
| joint | `fdar_full_vs_ssl_encoder_full` | `within_c_precision@3` | +0.2049 | [+0.1736, +0.2396] | 0.0000 | 24 |
| joint | `fdar_full_vs_ssl_encoder_full` | `within_c_local_w1@3` | -0.0288 | [-0.0321, -0.0253] | 0.0000 | 24 |
