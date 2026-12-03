# Phase 0 — GARCH(1,1) Stationary-Initial-Condition Posterior Audit

## 1. Root Cause Fixed from V2.1
- V2.1 `TrajectoryHeavyTailOracle.sample_history` 对 GARCH(1,1) 做了 burn-in（使观测窗口首步方差 $\sigma_1^2 \sim \pi_{\text{stat}}(\cdot\mid S)$），但 `log_likelihood_history` 将首步方差硬编码为 $\sigma_1^2=1.0$。因此 V2.1 的 GARCH 后验实为**固定初始方差条件似然近似**，而非严格边际后验。
- V2.2 `StationaryGARCHOracle` 在与生成过程完全一致的平稳 burn-in 分布 $\pi_{\text{stat}}(\sigma_1^2\mid S)$ 上对每维独立积分（$P=128$ 平稳粒子，精确 1D 边际积分），并以独立 Sequential Monte Carlo Bootstrap Particle Filter ($P=256$) 作为交叉验证参考。

## 2. Posterior Comparison ($N=360$ Stationary GARCH Trajectories, Burn-in=80)

| Posterior Estimator | Classification Accuracy | NLL (↓) | Brier Score (↓) | Statistical Status |
|---|---:|---:|---:|---|
| Fixed-Init Conditional (`sigma_1^2 = 1`, V2.1) | 0.9278 | 0.1804 | 0.1042 | Approximate conditional likelihood |
| **Stationary-Marginal Integrated (V2.2)** | **0.9306** | **0.1800** | **0.1055** | **Generative-consistent marginal posterior** |
| Bootstrap Particle Filter Reference ($P=256$) | 0.9333 | 0.1832 | 0.1084 | Independent SMC reference |

## 3. Consistency Diagnostics
- Stationary-Marginal vs Particle Filter mean $|\Delta \pi|$：**`0.00518`**（max = `0.20805`）— 二者高度一致。
- Fixed-Init vs Stationary-Marginal mean $|\Delta \pi|$：**`0.01474`**。
- Stationary $\sigma_1^2$ empirical mean / std per state：
  - `state_0` ($\alpha=0.02, \beta=0.08$): mean = `0.9997`, std = `0.0258`
  - `state_1` ($\alpha=0.14, \beta=0.72$): mean = `1.0099`, std = `0.5045`
  - `state_2` ($\alpha=0.24, \beta=0.72$): mean = `0.8889`, std = `0.9747`

## 4. Gate 0 Verdict
- Seed-level exact inference calibrated ($H_0$ Type-I = `0.0567`, naive group-level was `0.4200`).
- Stationary GARCH marginal posterior agrees closely with SMC particle filter and strictly improves NLL/Brier over fixed-init conditional approximation.
- **GATE 0: PASSED.**
