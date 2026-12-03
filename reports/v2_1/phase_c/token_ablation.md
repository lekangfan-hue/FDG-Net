# Phase C2 — Distribution Tokens Necessity Ablation Report (Parameter-Controlled)

Evaluates all 8 canonical token configurations (`A`–`H`) plus a **parameter-matched single-token control** (`F_only_temporal_param_matched`, `hidden_dim=136`) to separate token specialization from parameter count. Core 5 variants (`A, C, D, E, H`) are confirmed across **10 seeds**; remaining variants are screened across **3 seeds**.

| Mechanism | Variant | Seeds | Params | FLOPs | Emb Dim | Train Time | Pooled Within-C ρ [95% Hier. CI] | Within-C P@3 | Within-C Local $W_1@3$ |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| temporal | `A_full_tokens` | 10 | 1,131,799 | 7.32M | 512 | 2.51s | 0.3738 [0.2851, 0.4481] | 0.3878 | 1.1853 |
| temporal | `B_remove_location` | 3 | 1,131,799 | 7.01M | 384 | 2.18s | 0.4651 [0.3476, 0.5216] | 0.4051 | 1.1822 |
| temporal | `C_remove_temporal` | 10 | 1,131,799 | 7.01M | 384 | 2.47s | 0.3522 [0.2656, 0.4375] | 0.3858 | 1.1865 |
| temporal | `D_remove_coupling` | 10 | 1,131,799 | 7.01M | 384 | 2.49s | 0.3216 [0.2531, 0.3861] | 0.3736 | 1.1862 |
| temporal | `E_remove_tail_mode` | 10 | 1,131,799 | 6.99M | 384 | 2.32s | 0.3637 [0.3001, 0.4251] | 0.3875 | 1.1849 |
| temporal | `F_only_temporal` | 3 | 1,131,799 | 6.38M | 128 | 2.27s | 0.3825 [0.2609, 0.4565] | 0.3843 | 1.1829 |
| temporal | `G_only_coupling` | 3 | 1,131,799 | 6.38M | 128 | 1.85s | 0.5488 [0.4687, 0.5955] | 0.4514 | 1.1802 |
| temporal | `H_temporal_coupling` | 10 | 1,131,799 | 6.69M | 256 | 2.27s | 0.4251 [0.3447, 0.4881] | 0.4031 | 1.1835 |
| temporal | `F_only_temporal_param_matched` | 3 | 1,272,151 | 7.18M | 136 | 2.40s | 0.4306 [0.3447, 0.4963] | 0.3970 | 1.1822 |
| coupling | `A_full_tokens` | 10 | 1,131,799 | 7.32M | 512 | 2.41s | 0.6899 [0.6576, 0.7265] | 0.6080 | 1.1728 |
| coupling | `B_remove_location` | 3 | 1,131,799 | 7.01M | 384 | 2.18s | 0.6707 [0.6311, 0.7351] | 0.5880 | 1.1767 |
| coupling | `C_remove_temporal` | 10 | 1,131,799 | 7.01M | 384 | 2.41s | 0.6761 [0.6391, 0.7150] | 0.5913 | 1.1737 |
| coupling | `D_remove_coupling` | 10 | 1,131,799 | 7.01M | 384 | 2.48s | 0.6413 [0.6016, 0.6905] | 0.5830 | 1.1740 |
| coupling | `E_remove_tail_mode` | 10 | 1,131,799 | 6.99M | 384 | 2.32s | 0.6808 [0.6500, 0.7139] | 0.5910 | 1.1741 |
| coupling | `F_only_temporal` | 3 | 1,131,799 | 6.38M | 128 | 1.94s | 0.5090 [0.4606, 0.6677] | 0.5451 | 1.1805 |
| coupling | `G_only_coupling` | 3 | 1,131,799 | 6.38M | 128 | 1.99s | 0.6789 [0.6288, 0.7406] | 0.5856 | 1.1771 |
| coupling | `H_temporal_coupling` | 10 | 1,131,799 | 6.69M | 256 | 1.87s | 0.6568 [0.6068, 0.7071] | 0.5750 | 1.1744 |
| coupling | `F_only_temporal_param_matched` | 3 | 1,272,151 | 7.18M | 136 | 1.76s | 0.6416 [0.5268, 0.7386] | 0.5405 | 1.1812 |
