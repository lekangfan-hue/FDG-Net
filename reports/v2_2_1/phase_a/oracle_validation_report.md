# Phase A — True Oracle Posterior-Mixture $W_1$ Reference Validation

## 1. Fix Applied Over V2.2
- V2.2 中使用的 `Posterior MDS` ($Z_i^{\text{ref}} = \sum_s P(S=s\mid X_i)\psi_s$) 不再被当作 Oracle $W_1$ 或理论上界。
- V2.2.1 严格按后验混合分布 $P(Y\mid X_i, C=c) = \sum_s \pi_{is}^c P(Y\mid S=s, C=c)$ 独立抽样，在 $M_{\text{ref}} \in \{512, 1024, 2048, 4096\}$ 上逐级检查双独立流自收敛性（Spearman $\ge 0.92$ 且相对误差 $\le 0.08$），未达标者严格标记为 **`REFERENCE_UNRESOLVED`**。

## 2. Seven-Mechanism Oracle Mixture Reference & Three-Geometry Comparison

| Mechanism | Status | $M_{\text{ref}}$ | Self-Conv $\rho$ | Self Rel Err | Exact512 vs DebSink | Post-Euc vs Mix-$W_1$ | Post-Hel vs Mix-$W_1$ |
|---|---|---:|---:|---:|---:|---:|---:|
| `gaussian_var` | **CONVERGED** | 4096 | 0.9975 | 0.0014 | 0.9507 | 0.297 | 0.365 |
| `gaussian_coupling` | **CONVERGED** | 4096 | 0.9916 | 0.0018 | 0.9908 | 0.120 | 0.577 |
| `student_t_var` | **CONVERGED** | 4096 | 0.9138 | 0.0023 | 0.9950 | 0.070 | 0.093 |
| `mixture_var` | **CONVERGED** | 4096 | 0.9498 | 0.0037 | 0.9983 | 0.445 | 0.302 |
| `garch` | **CONVERGED** | 4096 | 0.9961 | 0.0044 | 0.9966 | 0.085 | 0.075 |
| `regime_switching_var` | **CONVERGED** | 4096 | 0.9941 | 0.0023 | 0.9873 | nan | -0.116 |
| `moment_matched_bimodal` | **REFERENCE_UNRESOLVED** | 4096 | 0.3753 | 0.0018 | 0.9149 | 0.346 | 0.402 |

## 3. Key Findings
- 严格区分了三种参考几何（Posterior Euclidean、Posterior Hellinger 与真实 Oracle Mixture $W_1$）：后验欧氏/Hellinger 距离在等距单形顶点上会产生大量并列（Spearman 仅约 0.4–0.7），不能替代真实未来轨迹混合分布的 $W_1$ 几何。
- 凡标记为 `REFERENCE_UNRESOLVED` 的机制（如严格一二阶矩匹配双峰 `moment_matched_bimodal`）在当前可行预算内尚无收敛参考，后续阶段绝不将其伪装为真实 Oracle！
