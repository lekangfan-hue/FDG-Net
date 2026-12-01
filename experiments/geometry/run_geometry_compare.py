"""Phase 4A: Geometry preservation comparison across all 5 generators, 4 methods, and 3 seeds."""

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


GENERATORS = [
    "gaussian_var",
    "student_var",
    "mixture_var",
    "var_garch",
    "regime_switching_var",
]
METHODS = ["raw_euclidean", "mse_encoder", "ssl_encoder", "fdar_dgce"]
SEEDS = [42, 102, 202]


def aggregate_runs(runs: List[Dict[str, Any]], keys: List[str]) -> Dict[str, Dict[str, float]]:
    """Aggregate multi-seed test metrics into mean, std, and 95% bootstrap CI."""
    agg: Dict[str, Dict[str, float]] = {}
    for k in keys:
        vals = [float(r["test"][k]) for r in runs if k in r["test"] and np.isfinite(r["test"][k])]
        if not vals:
            continue
        arr = np.asarray(vals, dtype=np.float64)
        mean_v, low_v, high_v = paired_bootstrap_ci(arr, n_bootstrap=1000, confidence_level=0.95)
        agg[k] = {
            "mean": mean_v,
            "std": float(arr.std(ddof=1)) if arr.size > 1 else 0.0,
            "ci95_low": low_v,
            "ci95_high": high_v,
            "n_seeds": int(arr.size),
        }
    return agg


def main() -> None:
    logger = setup_logger("geometry_compare", PROJECT_ROOT / "outputs/logs/geometry_compare.log")
    t0 = time.time()
    out_root = PROJECT_ROOT / "outputs/metrics/geometry_compare"
    out_root.mkdir(parents=True, exist_ok=True)

    metric_keys = [
        "spearman",
        "anchor_spearman_mean",
        "precision@5",
        "precision@10",
        "precision@20",
        "local_w1@10",
        "oracle_local_w1@10",
        "local_w1@10_gap",
        "desc_location_mae",
        "desc_temporal_mae",
        "desc_coupling_mae",
        "desc_tail_mode_mae",
        "desc_overall_mae",
        "desc_location_r2",
        "desc_temporal_r2",
        "desc_coupling_r2",
        "desc_tail_mode_r2",
    ]

    all_runs: Dict[str, Dict[str, List[Dict[str, Any]]]] = {
        g: {m: [] for m in METHODS} for g in GENERATORS
    }

    for gen in GENERATORS:
        for seed in SEEDS:
            cfg = load_config(
                generator=gen,
                experiment="geometry_compare",
                overrides={"oracle": {"random_seed": seed}, "training": {"seed": seed}},
            )
            bundle = get_or_build_oracle_bundle(cfg)
            base_dir = out_root / gen / f"seed_{seed}"

            def _run_or_load(method_name: str, fn: Any) -> Dict[str, Any]:
                m_path = base_dir / method_name / "metrics.json"
                e_path = base_dir / method_name / "test_embeddings.npy"
                if m_path.exists() and e_path.exists():
                    with open(m_path, "r", encoding="utf-8") as f:
                        return json.load(f)
                return fn()

            res_raw = _run_or_load(
                "raw_euclidean",
                lambda: evaluate_raw_euclidean(bundle, cfg, base_dir / "raw_euclidean"),
            )
            res_mse = _run_or_load(
                "mse_encoder",
                lambda: train_mse_encoder(bundle, cfg, base_dir / "mse_encoder", seed=seed),
            )
            res_ssl = _run_or_load(
                "ssl_encoder",
                lambda: train_ssl_encoder(bundle, cfg, base_dir / "ssl_encoder", seed=seed),
            )
            res_fdar = _run_or_load(
                "fdar_dgce",
                lambda: train_fdar_dgce(bundle, cfg, base_dir / "fdar_dgce", seed=seed),
            )

            all_runs[gen]["raw_euclidean"].append(res_raw)
            all_runs[gen]["mse_encoder"].append(res_mse)
            all_runs[gen]["ssl_encoder"].append(res_ssl)
            all_runs[gen]["fdar_dgce"].append(res_fdar)

            logger.info(
                "[%s | seed=%d] Spearman -> Raw=%.4f | MSE=%.4f | SSL=%.4f | FDAR=%.4f || LocalW1@10 -> Raw=%.4f | MSE=%.4f | SSL=%.4f | FDAR=%.4f (Oracle=%.4f)",
                gen,
                seed,
                res_raw["test"]["spearman"],
                res_mse["test"]["spearman"],
                res_ssl["test"]["spearman"],
                res_fdar["test"]["spearman"],
                res_raw["test"]["local_w1@10"],
                res_mse["test"]["local_w1@10"],
                res_ssl["test"]["local_w1@10"],
                res_fdar["test"]["local_w1@10"],
                res_fdar["test"]["oracle_local_w1@10"],
            )

    aggregated: Dict[str, Dict[str, Any]] = {}
    for gen in GENERATORS:
        aggregated[gen] = {}
        for m in METHODS:
            aggregated[gen][m] = aggregate_runs(all_runs[gen][m], metric_keys)

    payload = {
        "generators": GENERATORS,
        "methods": METHODS,
        "seeds": SEEDS,
        "elapsed_sec": round(time.time() - t0, 2),
        "aggregated": aggregated,
        "runs": all_runs,
    }
    summary_path = out_root / "geometry_compare_summary.json"
    with open(summary_path, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)
    logger.info("Geometry comparison finished in %.2fs -> %s", payload["elapsed_sec"], summary_path)


if __name__ == "__main__":
    main()
