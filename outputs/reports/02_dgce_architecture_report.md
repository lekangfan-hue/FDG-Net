# 02 — DGCE Network Architecture Report

## 1. Architecture Summary

DGCE encodes strictly observable pre-horizon context $(X_t \in \mathbb{R}^{H \times D}, C_t \in \mathbb{R}^q, u_t \in [0,1])$ via three specialized branches and fuses them through four learnable Distribution Query Tokens using multi-head cross-attention:

1. **Temporal Encoder** (`fdgnet/models/temporal_encoder.py`): Dual-scale 1D convolutional patch embeddings (fine kernel 8/stride 4, coarse kernel 16/stride 8), sinusoidal positional encoding, scale embeddings, and a 2-layer pre-norm PyTorch `TransformerEncoder`.
2. **Variable Encoder** (`fdgnet/models/variable_encoder.py`): Encodes each of the $D$ variables as an independent token combining its historical series with 6 observable per-variable statistics, followed by a 2-layer inter-variable Self-Attention Transformer.
3. **Regime Encoder** (`fdgnet/models/regime_encoder.py`): Consumes strictly pre-horizon summary statistics (terminal state, full/recent/short-window volatility, velocity, recent step magnitudes, tail spike frequency), operating condition $C_t$, and Fourier harmonics of $u_t$, gated through a Softmax Soft Regime Gate over learnable regime prototypes.
4. **Four Distribution Query Tokens** (`fdgnet/models/distribution_tokens.py`): Explicit learnable queries (`location_query`, `temporal_query`, `coupling_query`, `tail_mode_query`) attending over the branch-tagged fused memory via 2 cross-attention + self-attention + FFN blocks, outputting `tokens` of shape `[B, 4, 128]`, L2-normalized embedding `z` of shape `[B, 512]`, and four independent MLP descriptor heads.

## 2. Descriptor Output Dimensions (H=48, T=24, D=5)

| Distribution Token | Target Future Statistics | Head Output Dim |
|---|---|---|
| Location | Global/horizon-segmented means, median, trend slope, robust midmean | 35 |
| Temporal | Lags 1/2/4 ACF & increment variance, lags 1/3/6 variogram, vol persistence, horizon std | 60 |
| Coupling | Full/early/late pairwise Spearman matrices, cross-lag cross-variable correlations | 50 |
| Tail-Mode | Horizon & terminal 5%/50%/95% quantiles, tail probabilities, quantile kurtosis ratio, 8 fixed random-projection histograms + skew/bimodality | 130 |

## 3. Parameter Parity with Baselines

| Model | Trainable Parameters | Embedding Dim | Training Supervision |
|---|---:|---:|---|
| DGCE (FDAR) | 1,131,799 | 512 (L2-norm) | 4 Descriptor Heads + Oracle Ranking + Log-Distance |
| MSE Encoder (Baseline B) | 1,056,636 | 512 (L2-norm) | Forecasting MSE $\|\hat{Y} - Y\|_2^2$ |
| SSL Encoder (Baseline C) | 1,058,692 | 512 (L2-norm) | Order-preserving augmentations + NT-Xent |

All neural models share the exact same unified interface `model.encode(history, condition, time_position)`.
