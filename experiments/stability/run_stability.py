"""Phase 5: Statistical Stability Experiments (Section 7, One-Factor-At-A-Time).

Evaluates sensitivity to:
  1. Sample size N in {128, 256, 512, 1024}
  2. Monte Carlo sample count M in {32, 64, 128}
  3. Heavy-tail degrees of freedom nu in {3, 5, 8}
  4. Regime-switching frequency (high persistence, medium persistence, high frequency)
  5. Prediction horizon length T in {12, 24, 48}
All experiments run across multiple random seeds with Mean, Std, and 95% Bootstrap CI.
"""

from __future__ import annotations

import json
import time
from typing import Any, Dict, List

import numpy as np

from fdgnet.metrics import paired_bootstrap_ci
from fdgnet.oracle import get_or_build_oracle_bundle
from fdgnet.training import (
    evaluate_raw_euclidean,
    train_fdar_dgce,
    train_mse_encoder,
    train_ssl_encoder,
)
from fdgnet.utils.config import PROJECT_ROOT, load_config
from fdgnet.utils.logger import setup_logger


SEEDS = [42, 102, 202]
METHODS = ["raw_euclidean", "mse_encoder", "ssl_encoder", "fdar_dgce"]


def _agg(runs: List[Dict[str, Any]]) -> Dict[str, Dict[str, float]]:
    out: Dict[str, Dict[str, float]] = {}
    for k in ("spearman", "precision@10", "local_w1@10", "oracle_local_w1@10", "desc_overall_mae"):
        vals = [float(r["test"][k]) for r in runs if k in r["test"] and np.isfinite(r["test"][k])]
        if not vals:
            continue
        arr = np.asarray(vals, dtype=np.float64)
        mean_v, lo, hi = paired_bootstrap_ci(arr, n_bootstrap=1000)
        out[k] = {
            "mean": mean_v,
            "std": float(arr.std(ddof=1)) if arr.size > 1 else 0.0,
            "ci95_low": lo,
            "ci95_high": hi,
        }
    return out


def _run_four_methods(cfg: Dict[str, Any], seed: int, base_dir: Any) -> Dict[str, Dict[str, Any]]:
    bundle = get_or_build_oracle_bundle(cfg)
    return {
        "raw_euclidean": evaluate_raw_euclidean(bundle, cfg, base_dir / "raw_euclidean"),
        "mse_encoder": train_mse_encoder(bundle, cfg, base_dir / "mse_encoder", seed=seed),
        "ssl_encoder": train_ssl_encoder(bundle, cfg, base_dir / "ssl_encoder", seed=seed),
        "fdar_dgce": train_fdar_dgce(bundle, cfg, base_dir / "fdar_dgce", seed=seed),
    }


def main() -> None:
    logger = setup_logger("stability", PROJECT_ROOT / "outputs/logs/stability.log")
    t0 = time.time()
    out_root = PROJECT_ROOT / "outputs/metrics/stability"
    out_root.mkdir(parents=True, exist_ok=True)

    results: Dict[str, Any] = {
        "seeds": SEEDS,
        "sample_size": {},
        "mc_samples": {},
        "heavy_tail_nu": {},
        "regime_switching_freq": {},
        "prediction_length": {},
    }

    # 1. Sample size N in {128, 256, 512, 1024} on regime_switching_var
    logger.info("=== Stability 1/5: Sample Size N in {128, 256, 512, 1024} ===")
    for n_tr in [128, 256, 512, 1024]:
        per_method = {m: [] for m in METHODS}
        for seed in SEEDS:
            cfg = load_config(
                generator="regime_switching_var",
                experiment="geometry_compare",
                overrides={
                    "anchors": {"train": n_tr, "validation": 128, "test": 128},
                    "oracle": {"random_seed": seed},
                    "training": {"seed": seed},
                },
            )
            res = _run_four_methods(cfg, seed, out_root / "sample_size" / f"N_{n_tr}" / f"seed_{seed}")
            for m in METHODS:
                per_method[m].append(res[m])
        results["sample_size"][str(n_tr)] = {m: _agg(per_method[m]) for m in METHODS}
        logger.info(
            "N=%d -> FDAR Spearman=%.4f (std=%.4f), MSE=%.4f, Raw=%.4f",
            n_tr,
            results["sample_size"][str(n_tr)]["fdar_dgce"]["spearman"]["mean"],
            results["sample_size"][str(n_tr)]["fdar_dgce"]["spearman"]["std"],
            results["sample_size"][str(n_tr)]["mse_encoder"]["spearman"]["mean"],
            results["sample_size"][str(n_tr)]["raw_euclidean"]["spearman"]["mean"],
        )

    # 2. Monte Carlo samples M in {32, 64, 128} on mixture_var
    logger.info("=== Stability 2/5: Monte Carlo Samples M in {32, 64, 128} ===")
    for m_mc in [32, 64, 128]:
        per_method = {m: [] for m in METHODS}
        for seed in SEEDS:
            cfg = load_config(
                generator="mixture_var",
                experiment="geometry_compare",
                overrides={
                    "anchors": {"train": 384, "validation": 128, "test": 128},
                    "oracle": {
                        "mc_samples": m_mc,
                        "descriptor_mc_samples": m_mc,
                        "validation_mc_samples": m_mc,
                        "test_mc_samples": m_mc,
                        "random_seed": seed,
                    },
                    "training": {"seed": seed},
                },
            )
            res = _run_four_methods(cfg, seed, out_root / "mc_samples" / f"M_{m_mc}" / f"seed_{seed}")
            for m in METHODS:
                per_method[m].append(res[m])
        results["mc_samples"][str(m_mc)] = {m: _agg(per_method[m]) for m in METHODS}
        logger.info(
            "M=%d -> FDAR Spearman=%.4f (std=%.4f), LocalW1@10=%.4f",
            m_mc,
            results["mc_samples"][str(m_mc)]["fdar_dgce"]["spearman"]["mean"],
            results["mc_samples"][str(m_mc)]["fdar_dgce"]["spearman"]["std"],
            results["mc_samples"][str(m_mc)]["fdar_dgce"]["local_w1@10"]["mean"],
        )

    # 3. Heavy-tail nu in {3, 5, 8} on student_var
    logger.info("=== Stability 3/5: Heavy-tail degrees of freedom nu in {3, 5, 8} ===")
    for nu in [3.0, 5.0, 8.0]:
        per_method = {m: [] for m in METHODS}
        for seed in SEEDS:
            cfg = load_config(
                generator="student_var",
                experiment="geometry_compare",
                overrides={
                    "generator_params": {"fixed_df": nu, "condition_controls_df": False},
                    "oracle": {"random_seed": seed},
                    "training": {"seed": seed},
                },
            )
            res = _run_four_methods(cfg, seed, out_root / "heavy_tail" / f"nu_{int(nu)}" / f"seed_{seed}")
            for m in METHODS:
                per_method[m].append(res[m])
        results["heavy_tail_nu"][str(int(nu))] = {m: _agg(per_method[m]) for m in METHODS}
        logger.info(
            "nu=%d -> FDAR Spearman=%.4f (std=%.4f), MSE=%.4f, Raw=%.4f",
            int(nu),
            results["heavy_tail_nu"][str(int(nu))]["fdar_dgce"]["spearman"]["mean"],
            results["heavy_tail_nu"][str(int(nu))]["fdar_dgce"]["spearman"]["std"],
            results["heavy_tail_nu"][str(int(nu))]["mse_encoder"]["spearman"]["mean"],
            results["heavy_tail_nu"][str(int(nu))]["raw_euclidean"]["spearman"]["mean"],
        )

    # 4. Regime switching frequency
    logger.info("=== Stability 4/5: Regime Switching Frequency ===")
    regime_configs = {
        "high_persistence": [[0.96, 0.04], [0.04, 0.96]],
        "medium_persistence": [[0.90, 0.10], [0.12, 0.88]],
        "high_frequency": [[0.75, 0.25], [0.25, 0.75]],
    }
    for label, trans in regime_configs.items():
        per_method = {m: [] for m in METHODS}
        for seed in SEEDS:
            cfg = load_config(
                generator="regime_switching_var",
                experiment="geometry_compare",
                overrides={
                    "generator_params": {"transition_matrix": trans},
                    "oracle": {"random_seed": seed},
                    "training": {"seed": seed},
                },
            )
            res = _run_four_methods(cfg, seed, out_root / "regime_freq" / label / f"seed_{seed}")
            for m in METHODS:
                per_method[m].append(res[m])
        results["regime_switching_freq"][label] = {m: _agg(per_method[m]) for m in METHODS}
        logger.info(
            "Regime [%s] -> FDAR Spearman=%.4f (std=%.4f), MSE=%.4f, Raw=%.4f",
            label,
            results["regime_switching_freq"][label]["fdar_dgce"]["spearman"]["mean"],
            results["regime_switching_freq"][label]["fdar_dgce"]["spearman"]["std"],
            results["regime_switching_freq"][label]["mse_encoder"]["spearman"]["mean"],
            results["regime_switching_freq"][label]["raw_euclidean"]["spearman"]["mean"],
        )

    # 5. Prediction horizon length T in {12, 24, 48} on var_garch
    logger.info("=== Stability 5/5: Prediction Length T in {12, 24, 48} ===")
    for pred_t in [12, 24, 48]:
        per_method = {m: [] for m in METHODS}
        for seed in SEEDS:
            cfg = load_config(
                generator="var_garch",
                experiment="geometry_compare",
                overrides={
                    "data": {"prediction_length": pred_t},
                    "oracle": {"random_seed": seed},
                    "training": {"seed": seed},
                },
            )
            res = _run_four_methods(cfg, seed, out_root / "pred_len" / f"T_{pred_t}" / f"seed_{seed}")
            for m in METHODS:
                per_method[m].append(res[m])
        results["prediction_length"][str(pred_t)] = {m: _agg(per_method[m]) for m in METHODS}
        logger.info(
            "T=%d -> FDAR Spearman=%.4f (std=%.4f), MSE=%.4f, Raw=%.4f",
            pred_t,
            results["prediction_length"][str(pred_t)]["fdar_dgce"]["spearman"]["mean"],
            results["prediction_length"][str(pred_t)]["fdar_dgce"]["spearman"]["std"],
            results["prediction_length"][str(pred_t)]["mse_encoder"]["spearman"]["mean"],
            results["prediction_length"][str(pred_t)]["raw_euclidean"]["spearman"]["mean"],
        )

    results["elapsed_sec"] = round(time.time() - t0, 2)
    with open(out_root / "stability_summary.json", "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2)
    logger.info("Stability experiments finished in %.2fs", results["elapsed_sec"])


if __name__ == "__main__":
    main()
