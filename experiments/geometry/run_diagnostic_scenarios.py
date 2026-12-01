"""Phase 4B: Controlled 5 Statistical-Difference Diagnostic Scenarios (Section 6.2).

Tests whether DGCE / FDAR distinguishes future conditional distributions when:
  1. same_mean_diff_var: Identical conditional mean, different conditional variance.
  2. same_mv_diff_temporal: Matched mean and variance, different temporal autocorrelation.
  3. same_marginal_diff_coupling: Identical marginal distributions, different cross-variable coupling.
  4. same_mv_diff_tail: Matched mean and variance, different tail heaviness (kurtosis / Student-t df).
  5. same_mv_diff_multimodal: Matched mean and variance, unimodal vs symmetric bimodal futures.
"""

from __future__ import annotations

import json
import time
from typing import Any, Dict, List

import numpy as np

from fdgnet.data.base_generator import BaseOracleGenerator, ContextBatch, build_correlation_matrix
from fdgnet.data.preprocessing import DescriptorStandardizer, TimeSeriesStandardizer
from fdgnet.metrics import paired_bootstrap_ci
from fdgnet.oracle import (
    OracleConditionalSampler,
    compute_variable_scales,
)
from fdgnet.oracle.oracle_cache import OracleBundle, OracleSplitData
from fdgnet.training import (
    evaluate_raw_euclidean,
    train_fdar_dgce,
    train_mse_encoder,
    train_ssl_encoder,
)
from fdgnet.utils.config import PROJECT_ROOT, load_config
from fdgnet.utils.logger import setup_logger


SCENARIOS = [
    "same_mean_diff_var",
    "same_mv_diff_temporal",
    "same_marginal_diff_coupling",
    "same_mv_diff_tail",
    "same_mv_diff_multimodal",
]
METHODS = ["raw_euclidean", "mse_encoder", "ssl_encoder", "fdar_dgce"]
SEEDS = [42, 102, 202]


class ControlledDiagnosticGenerator(BaseOracleGenerator):
    """Generates controlled contexts isolating a single distributional difference type."""

    def __init__(
        self,
        scenario: str,
        history_length: int = 48,
        prediction_length: int = 24,
        num_variables: int = 5,
        condition_dim: int = 4,
        base_seed: int = 42,
    ) -> None:
        super().__init__(
            history_length=history_length,
            prediction_length=prediction_length,
            num_variables=num_variables,
            condition_dim=condition_dim,
            base_seed=base_seed,
            scenario=scenario,
        )
        self.name = f"diag_{scenario}"
        self.scenario = scenario

    def _simulate_history(self, regime_param: float, rng: np.random.Generator) -> np.ndarray:
        """Generate a stationary zero-mean history with subtle scenario-appropriate signature."""
        H, D = self.history_length, self.num_variables
        x = np.zeros((H, D), dtype=np.float64)
        # Mild AR(1) background so histories look numerically similar across regimes
        if self.scenario == "same_mean_diff_var":
            sigma = regime_param
            for t in range(H):
                prev = x[t - 1] if t > 0 else np.zeros(D)
                x[t] = 0.35 * prev + rng.normal(0.0, 0.5 * sigma + 0.3, size=D)
        elif self.scenario == "same_mv_diff_temporal":
            phi = regime_param
            innov_std = np.sqrt(max(1.0 - phi * phi, 0.05))
            for t in range(H):
                prev = x[t - 1] if t > 0 else rng.normal(0.0, 1.0, size=D)
                x[t] = phi * prev + rng.normal(0.0, innov_std, size=D)
        elif self.scenario == "same_marginal_diff_coupling":
            rho = regime_param
            chol = np.linalg.cholesky(build_correlation_matrix(D, rho) + 1e-8 * np.eye(D))
            for t in range(H):
                prev = x[t - 1] if t > 0 else np.zeros(D)
                x[t] = 0.30 * prev + np.sqrt(1.0 - 0.09) * (chol @ rng.standard_normal(D))
        elif self.scenario == "same_mv_diff_tail":
            df = regime_param
            scale = np.sqrt((df - 2.0) / df)
            for t in range(H):
                z = rng.standard_normal(D)
                w = rng.chisquare(df)
                eps = scale * z / np.sqrt(max(w / df, 1e-12))
                prev = x[t - 1] if t > 0 else np.zeros(D)
                x[t] = 0.30 * prev + np.sqrt(1.0 - 0.09) * eps
        elif self.scenario == "same_mv_diff_multimodal":
            # Histories have matched mean 0 and matched variance 1; condition signals upcoming bifurcation
            for t in range(H):
                prev = x[t - 1] if t > 0 else np.zeros(D)
                x[t] = 0.45 * prev + np.sqrt(1.0 - 0.45**2) * rng.standard_normal(D)
        return x

    def _resolve_param(self, condition: np.ndarray) -> float:
        """Map observable condition c[0] smoothly/discretely to the scenario control parameter."""
        s = float(np.tanh(condition[0]))  # in (-1, 1)
        if self.scenario == "same_mean_diff_var":
            # Std ranges continuously from 0.35 to 1.85 (identical mean 0)
            return float(1.10 + 0.75 * s)
        if self.scenario == "same_mv_diff_temporal":
            # Autocorrelation phi ranges from 0.10 to 0.88 (matched marginal mean 0 & var 1)
            return float(0.49 + 0.39 * s)
        if self.scenario == "same_marginal_diff_coupling":
            # Cross-variable correlation rho ranges from -0.60 to +0.80 (matched marginals N(0,1))
            return float(0.10 + 0.70 * s)
        if self.scenario == "same_mv_diff_tail":
            # Student-t df in {2.5, 4.0, 25.0} (matched mean 0 & variance 1)
            if s < -0.33:
                return 2.5
            elif s < 0.33:
                return 4.5
            return 25.0
        if self.scenario == "same_mv_diff_multimodal":
            # Mode separation fraction alpha in [0, 0.92]:
            # Y = sgn * (alpha * sigma) + sqrt(1 - alpha^2) * sigma * eps
            # Guarantees EXACT mean 0 and EXACT variance sigma^2 for EVERY alpha!
            return float(0.46 * (s + 1.0))  # in [0.0, 0.92]
        raise ValueError(self.scenario)

    def sample_future_conditional(
        self,
        history: np.ndarray,
        condition: np.ndarray,
        time_position: float,
        n_mc: int,
        seed: int,
    ) -> np.ndarray:
        rng = np.random.default_rng(int(seed))
        T, D = self.prediction_length, self.num_variables
        param = self._resolve_param(np.asarray(condition, dtype=np.float64))
        out = np.zeros((n_mc, T, D), dtype=np.float64)

        if self.scenario == "same_mean_diff_var":
            # Identical mean 0, conditional std = param
            z = rng.standard_normal((n_mc, T, D))
            for t in range(T):
                prev = out[:, t - 1, :] if t > 0 else 0.0
                out[:, t, :] = 0.45 * prev + np.sqrt(1.0 - 0.45**2) * param * z[:, t, :]

        elif self.scenario == "same_mv_diff_temporal":
            # Exact mean 0 and exact marginal variance 1.0, AR(1) phi = param
            phi = param
            innov_std = np.sqrt(max(1.0 - phi * phi, 1e-4))
            z = rng.standard_normal((n_mc, T, D))
            out[:, 0, :] = z[:, 0, :]
            for t in range(1, T):
                out[:, t, :] = phi * out[:, t - 1, :] + innov_std * z[:, t, :]

        elif self.scenario == "same_marginal_diff_coupling":
            # Exact marginal N(0, 1) for every variable, cross-variable corr = param
            chol = np.linalg.cholesky(build_correlation_matrix(D, param) + 1e-8 * np.eye(D))
            z = rng.standard_normal((n_mc, T, D)) @ chol.T
            out[:, 0, :] = z[:, 0, :]
            for t in range(1, T):
                out[:, t, :] = 0.40 * out[:, t - 1, :] + np.sqrt(1.0 - 0.16) * z[:, t, :]

        elif self.scenario == "same_mv_diff_tail":
            # Exact mean 0 and variance 1, Student-t df = param
            df = param
            scale = np.sqrt((df - 2.0) / df)
            z = rng.standard_normal((n_mc, T, D))
            w = rng.chisquare(df, size=(n_mc, T, 1))
            eps = scale * z / np.sqrt(np.maximum(w / df, 1e-12))
            out[:, 0, :] = eps[:, 0, :]
            for t in range(1, T):
                out[:, t, :] = 0.40 * out[:, t - 1, :] + np.sqrt(1.0 - 0.16) * eps[:, t, :]

        elif self.scenario == "same_mv_diff_multimodal":
            # Exact mean 0 and exact variance 1.0 at every step; unimodal (alpha=0) vs bimodal (alpha->0.92)
            alpha = param
            within_std = np.sqrt(max(1.0 - alpha * alpha, 1e-4))
            signs = rng.choice([-1.0, 1.0], size=(n_mc, 1, 1))
            # Shared persistent mode direction across horizon
            mode_dir = np.array([1.0 if d % 2 == 0 else -1.0 for d in range(D)], dtype=np.float64)[
                None, None, :
            ]
            z = rng.standard_normal((n_mc, T, D))
            eps = np.zeros((n_mc, T, D), dtype=np.float64)
            eps[:, 0, :] = z[:, 0, :]
            for t in range(1, T):
                eps[:, t, :] = 0.40 * eps[:, t - 1, :] + np.sqrt(1.0 - 0.16) * z[:, t, :]
            out = signs * alpha * mode_dir + within_std * eps

        return out.astype(np.float32)

    def sample_history_contexts(self, n_samples: int, split: str, seed: int) -> ContextBatch:
        rng = self._split_rng(split, seed)
        H, T, D, q = (
            self.history_length,
            self.prediction_length,
            self.num_variables,
            self.condition_dim,
        )
        histories = np.zeros((n_samples, H, D), dtype=np.float32)
        conditions = rng.normal(0.0, 1.0, size=(n_samples, q)).astype(np.float32)
        time_pos = rng.uniform(0.0, 1.0, size=(n_samples, 1)).astype(np.float32)
        futures = np.zeros((n_samples, T, D), dtype=np.float32)
        params = np.zeros((n_samples,), dtype=np.float32)

        for i in range(n_samples):
            p_i = self._resolve_param(conditions[i].astype(np.float64))
            params[i] = p_i
            histories[i] = self._simulate_history(p_i, rng).astype(np.float32)
            futures[i] = self.sample_future_conditional(
                histories[i], conditions[i], float(time_pos[i, 0]), n_mc=1, seed=int(rng.integers(0, 10**9))
            )[0]

        return ContextBatch(
            history=histories,
            condition=conditions,
            time_position=time_pos,
            future=futures,
            metadata={"scenario": self.scenario, "params": params},
        )


def build_diagnostic_bundle(scenario: str, cfg: Dict[str, Any], seed: int) -> OracleBundle:
    """Build an in-memory OracleBundle for a controlled diagnostic scenario."""
    data_cfg = cfg["data"]
    oracle_cfg = cfg["oracle"]
    anchors = cfg["anchors"]

    gen = ControlledDiagnosticGenerator(
        scenario=scenario,
        history_length=int(data_cfg["history_length"]),
        prediction_length=int(data_cfg["prediction_length"]),
        num_variables=int(data_cfg["num_variables"]),
        condition_dim=int(data_cfg["condition_dim"]),
        base_seed=seed,
    )
    sampler = OracleConditionalSampler(
        gen,
        num_projections=int(oracle_cfg.get("random_projections", 8)),
        histogram_bins=int(oracle_cfg.get("histogram_bins", 6)),
    )

    tr_ctx = sampler.sample_history_contexts(int(anchors["train"]), "train", seed)
    va_ctx = sampler.sample_history_contexts(int(anchors["validation"]), "validation", seed)
    te_ctx = sampler.sample_history_contexts(int(anchors["test"]), "test", seed)

    ts_std = TimeSeriesStandardizer().fit(tr_ctx.history, tr_ctx.condition, tr_ctx.future)
    scales = compute_variable_scales(tr_ctx.future)
    y_mean = tr_ctx.future.mean(axis=(0, 1)).astype(np.float64)

    m_tr = int(oracle_cfg["mc_samples"])
    m_va = int(oracle_cfg["validation_mc_samples"])
    m_te = int(oracle_cfg["test_mc_samples"])

    tr_mc_w1 = sampler.sample_batch_futures(tr_ctx, m_tr, seed + 100001)
    tr_mc_d = sampler.sample_batch_futures(tr_ctx, m_tr, seed + 1100001)
    va_mc_w1 = sampler.sample_batch_futures(va_ctx, m_va, seed + 200001)
    va_mc_d = sampler.sample_batch_futures(va_ctx, m_va, seed + 2100001)
    te_mc_w1 = sampler.sample_batch_futures(te_ctx, m_te, seed + 300001)
    te_mc_d = sampler.sample_batch_futures(te_ctx, m_te, seed + 3100001)

    tr_dr = sampler.compute_oracle_descriptors(tr_mc_d, scales=scales, means=y_mean)
    va_dr = sampler.compute_oracle_descriptors(va_mc_d, scales=scales, means=y_mean)
    te_dr = sampler.compute_oracle_descriptors(te_mc_d, scales=scales, means=y_mean)

    desc_std = DescriptorStandardizer().fit(tr_dr)
    tr_dn, va_dn, te_dn = desc_std.transform(tr_dr), desc_std.transform(va_dr), desc_std.transform(te_dr)

    tr_w1 = sampler.compute_w1_matrix(tr_mc_w1, scales=scales)
    va_w1 = sampler.compute_w1_matrix(va_mc_w1, scales=scales)
    te_w1 = sampler.compute_w1_matrix(te_mc_w1, scales=scales)

    triu = np.triu_indices(tr_w1.shape[0], k=1)
    w1_norm = max(float(np.median(tr_w1[triu])), 1e-4)

    def _mk(ctx: ContextBatch, mc: np.ndarray, dr: dict, dn: dict, w1: np.ndarray) -> OracleSplitData:
        return OracleSplitData(
            history_raw=ctx.history,
            condition_raw=ctx.condition,
            time_position=ctx.time_position,
            future_raw=ctx.future,
            history_norm=ts_std.transform_history(ctx.history),
            condition_norm=ts_std.transform_condition(ctx.condition),
            future_norm=ts_std.transform_future(ctx.future),
            mc_futures_w1=mc,
            descriptors_raw=dr,
            descriptors_norm=dn,
            w1_matrix=w1,
        )

    return OracleBundle(
        cache_key=f"diag_{scenario}_{seed}",
        cache_path=PROJECT_ROOT / f"outputs/cache/diag_{scenario}_{seed}.npz",
        metadata={"scenario": scenario, "seed": seed},
        w1_scales=scales.astype(np.float32),
        w1_norm_factor=w1_norm,
        ts_standardizer=ts_std,
        desc_standardizer=desc_std,
        train=_mk(tr_ctx, tr_mc_w1, tr_dr, tr_dn, tr_w1),
        validation=_mk(va_ctx, va_mc_w1, va_dr, va_dn, va_w1),
        test=_mk(te_ctx, te_mc_w1, te_dr, te_dn, te_w1),
    )


def main() -> None:
    logger = setup_logger("diagnostics", PROJECT_ROOT / "outputs/logs/diagnostic_scenarios.log")
    t0 = time.time()
    out_root = PROJECT_ROOT / "outputs/metrics/diagnostic_scenarios"
    out_root.mkdir(parents=True, exist_ok=True)

    runs: Dict[str, Dict[str, List[Dict[str, Any]]]] = {
        sc: {m: [] for m in METHODS} for sc in SCENARIOS
    }

    for sc in SCENARIOS:
        for seed in SEEDS:
            cfg = load_config(
                overrides={
                    "data": {"generator": f"diag_{sc}"},
                    "anchors": {"train": 256, "validation": 96, "test": 96},
                    "oracle": {
                        "mc_samples": 64,
                        "descriptor_mc_samples": 64,
                        "validation_mc_samples": 64,
                        "test_mc_samples": 64,
                        "random_seed": seed,
                    },
                    "training": {"seed": seed, "epochs": 60, "batch_size": 64, "early_stopping_patience": 12},
                }
            )
            bundle = build_diagnostic_bundle(sc, cfg, seed)
            base_dir = out_root / sc / f"seed_{seed}"

            r_raw = evaluate_raw_euclidean(bundle, cfg, base_dir / "raw_euclidean")
            r_mse = train_mse_encoder(bundle, cfg, base_dir / "mse_encoder", seed=seed)
            r_ssl = train_ssl_encoder(bundle, cfg, base_dir / "ssl_encoder", seed=seed)
            r_fdar = train_fdar_dgce(bundle, cfg, base_dir / "fdar_dgce", seed=seed)

            runs[sc]["raw_euclidean"].append(r_raw)
            runs[sc]["mse_encoder"].append(r_mse)
            runs[sc]["ssl_encoder"].append(r_ssl)
            runs[sc]["fdar_dgce"].append(r_fdar)

            logger.info(
                "Diag [%s | seed=%d] Spearman: Raw=%.4f MSE=%.4f SSL=%.4f FDAR=%.4f | LocalW1@10: Raw=%.4f MSE=%.4f SSL=%.4f FDAR=%.4f (Oracle=%.4f)",
                sc,
                seed,
                r_raw["test"]["spearman"],
                r_mse["test"]["spearman"],
                r_ssl["test"]["spearman"],
                r_fdar["test"]["spearman"],
                r_raw["test"]["local_w1@10"],
                r_mse["test"]["local_w1@10"],
                r_ssl["test"]["local_w1@10"],
                r_fdar["test"]["local_w1@10"],
                r_fdar["test"]["oracle_local_w1@10"],
            )

    agg: Dict[str, Dict[str, Any]] = {}
    keys = [
        "spearman",
        "precision@10",
        "local_w1@10",
        "oracle_local_w1@10",
        "desc_location_mae",
        "desc_temporal_mae",
        "desc_coupling_mae",
        "desc_tail_mode_mae",
    ]
    for sc in SCENARIOS:
        agg[sc] = {}
        for m in METHODS:
            agg[sc][m] = {}
            for k in keys:
                vals = [float(r["test"][k]) for r in runs[sc][m] if k in r["test"] and np.isfinite(r["test"][k])]
                if not vals:
                    continue
                arr = np.asarray(vals, dtype=np.float64)
                mean_v, lo, hi = paired_bootstrap_ci(arr, n_bootstrap=1000)
                agg[sc][m][k] = {
                    "mean": mean_v,
                    "std": float(arr.std(ddof=1)) if arr.size > 1 else 0.0,
                    "ci95_low": lo,
                    "ci95_high": hi,
                }

    payload = {
        "scenarios": SCENARIOS,
        "methods": METHODS,
        "seeds": SEEDS,
        "elapsed_sec": round(time.time() - t0, 2),
        "aggregated": agg,
        "runs": runs,
    }
    with open(out_root / "diagnostic_scenarios_summary.json", "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)
    logger.info("Diagnostic scenarios finished in %.2fs", payload["elapsed_sec"])


if __name__ == "__main__":
    main()
