# Section 9 — Real-Data Validation Protocol (ECL & PEMS Preparation)

## 1. Strict Scientific Boundary
Per V2.2 Section 9, real-world benchmarks (**ECL** electricity load and **PEMS** traffic flow) are prepared at the **protocol and data-interface level** without prematurely conflating real-data pseudo-labels with Oracle conditional distributions.

## 2. Strict Non-Leakage Evaluation Protocol for ECL & PEMS
1. **Chronological Split with Mandatory $H + T$ Gap**:
   - `Train`: `[0, t_train_end)`
   - `Gap 1`: `[t_train_end, t_train_end + H + T)` (discarded — prevents window overlap)
   - `Validation`: `[t_val_start, t_val_end)`
   - `Gap 2`: `[t_val_end, t_val_end + H + T)` (discarded)
   - `Test`: `[t_test_start, t_end)`
   - Enforced programmatically via `fdgnet.v2_2.retrieval.future_distribution_retrieval.enforce_temporal_split_gap`.
2. **Normalization**: Mean/std computed strictly on `Train` only.
3. **Retrieval Library**: Strictly historical training windows (`train_embeddings`, `train_futures`); test queries NEVER retrieve future or adjacent overlapping windows.
4. **Prohibited vs. Valid Metrics on Real Data**:
   - **STRICTLY PROHIBITED**: Reporting fabricated Oracle Conditional $W_1$ or labeling cross-fitted kNN pseudo-distributions as "Oracle".
   - **VALID PROPER SCORES** (already implemented and unit-tested in `fdgnet/v2_2/retrieval/probabilistic_evaluation.py`):
     - Multivariate **Energy Score** against realized held-out trajectory $Y_q^{\mathrm{obs}}$;
     - **Variogram Score ($p=0.5$)** measuring preservation of temporal & cross-variable covariance;
     - Marginal **CRPS**, **80% / 90% Quantile Coverage**, **Interval Width**, and **Calibration Error**.
5. **Operating Condition Encoding $C_t$**: Calendar/cyclical covariates (hour-of-day, day-of-week, holiday indicators) serving as known external operating context $C_t$.
