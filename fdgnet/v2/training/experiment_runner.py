"""V2 Experiment orchestration, aggregation, and paired group-level cluster bootstrap comparisons."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, List, Sequence

import numpy as np

from fdgnet.utils.config import PROJECT_ROOT, load_yaml, merge_configs
from fdgnet.v2.data.grouped_dataset import get_or_build_v2_bundle
from fdgnet.v2.metrics.cluster_bootstrap import cluster_bootstrap_ci, paired_cluster_bootstrap
from fdgnet.v2.training.fdar_trainer import (
    evaluate_v2_raw_euclidean,
    train_v2_fdar_dgce,
    train_v2_mse_encoder,
    train_v2_ssl_encoder,
)


METHOD_DISPATCH = {
    "raw_euclidean": evaluate_v2_raw_euclidean,
    "mse_encoder": train_v2_mse_encoder,
    "ssl_encoder": train_v2_ssl_encoder,
    "fdar_dgce": train_v2_fdar_dgce,
}


def load_v2_config(config_path: Path, overrides: Dict[str, Any] | None = None) -> Dict[str, Any]:
    """Load V1 default base merged with a V2 YAML config (never modifying V1 defaults)."""
    base = load_yaml(PROJECT_ROOT / "configs/default.yaml")
    v2_cfg = load_yaml(config_path)
    cfg = merge_configs(base, v2_cfg)
    if overrides:
        cfg = merge_configs(cfg, overrides)
    return cfg


def run_single_v2_experiment(
    cfg: Dict[str, Any],
    mechanism: str,
    dependency_mode: str,
    method: str,
    ablation: str,
    seed: int,
    out_root: Path,
    resume: bool = True,
) -> Dict[str, Any]:
    """Run (or resume) one (mechanism, dependency_mode, method, ablation, seed) cell."""
    run_dir = out_root / mechanism / dependency_mode / method / ablation / f"seed_{seed}"
    metrics_path = run_dir / "metrics.json"
    emb_path = run_dir / "test_embeddings.npy"
    if resume and metrics_path.exists() and emb_path.exists():
        with open(metrics_path, "r", encoding="utf-8") as f:
            return json.load(f)

    bundle = get_or_build_v2_bundle(
        cfg=cfg,
        mechanism=mechanism,
        dependency_mode=dependency_mode,
        seed=seed,
    )
    fn = METHOD_DISPATCH[method]
    return fn(bundle=bundle, cfg=cfg, ablation=ablation, seed=seed, run_dir=run_dir)


def aggregate_seed_runs(
    runs: Sequence[Dict[str, Any]],
    bootstrap_reps: int = 1000,
    confidence_level: float = 0.95,
) -> Dict[str, Any]:
    """Aggregate multi-seed scalar metrics and pooled group-level cluster bootstrap CIs."""
    scalar_keys = [
        "global_spearman",
        "within_c_spearman",
        "within_c_group_mean_spearman",
        "within_c_precision@1",
        "within_c_precision@3",
        "within_c_precision@5",
        "within_c_local_w1@3",
        "within_c_local_w1@5",
        "oracle_within_c_local_w1@3",
        "oracle_within_c_local_w1@5",
        "within_c_local_w1@3_gap",
        "within_c_local_w1@5_gap",
        "desc_location_mae",
        "desc_temporal_mae",
        "desc_coupling_mae",
        "desc_tail_mode_mae",
        "desc_location_r2",
        "desc_temporal_r2",
        "desc_coupling_r2",
        "desc_tail_mode_r2",
    ]
    out: Dict[str, Any] = {
        "n_seeds": len(runs),
        "any_within_c_degenerate": any(bool(r["test"].get("within_c_degenerate", False)) for r in runs),
        "any_global_degenerate": any(bool(r["test"].get("global_degenerate", False)) for r in runs),
        "metrics": {},
    }

    for k in scalar_keys:
        vals = [
            float(r["test"][k])
            for r in runs
            if k in r["test"] and r["test"][k] is not None and np.isfinite(r["test"][k])
        ]
        if not vals:
            out["metrics"][k] = {
                "mean": float("nan"),
                "std": float("nan"),
                "cluster_ci_low": float("nan"),
                "cluster_ci_high": float("nan"),
                "n_valid_seeds": 0,
            }
            continue
        arr = np.asarray(vals, dtype=np.float64)

        # Pool per-group metrics across seeds (each (seed, group_id) is an independent Condition Group!)
        pooled_group_vals: List[float] = []
        for r in runs:
            pg = r["test"].get("per_group", {}).get(k)
            if pg:
                pooled_group_vals.extend(float(v) for v in pg.values() if np.isfinite(v))

        if pooled_group_vals:
            boot = cluster_bootstrap_ci(
                pooled_group_vals,
                repetitions=bootstrap_reps,
                confidence_level=confidence_level,
                seed=42,
            )
            ci_lo, ci_hi = boot["ci_low"], boot["ci_high"]
        else:
            boot = cluster_bootstrap_ci(
                arr.tolist(),
                repetitions=bootstrap_reps,
                confidence_level=confidence_level,
                seed=42,
            )
            ci_lo, ci_hi = boot["ci_low"], boot["ci_high"]

        out["metrics"][k] = {
            "mean": float(arr.mean()),
            "std": float(arr.std(ddof=1)) if arr.size > 1 else 0.0,
            "cluster_ci_low": float(ci_lo),
            "cluster_ci_high": float(ci_hi),
            "n_valid_seeds": int(arr.size),
        }

    return out


def compute_paired_ablation_comparison(
    runs_a: Sequence[Dict[str, Any]],
    runs_b: Sequence[Dict[str, Any]],
    metric_key: str,
    bootstrap_reps: int = 1000,
    confidence_level: float = 0.95,
) -> Dict[str, float]:
    """Paired group-level cluster bootstrap comparing runs_a - runs_b across matched (seed, group_id)."""
    map_a: Dict[int, float] = {}
    map_b: Dict[int, float] = {}

    by_seed_a = {int(r["seed"]): r for r in runs_a}
    by_seed_b = {int(r["seed"]): r for r in runs_b}
    shared_seeds = sorted(set(by_seed_a.keys()).intersection(by_seed_b.keys()))

    cluster_idx = 0
    for s in shared_seeds:
        pg_a = by_seed_a[s]["test"].get("per_group", {}).get(metric_key, {})
        pg_b = by_seed_b[s]["test"].get("per_group", {}).get(metric_key, {})
        for gid in sorted(set(pg_a.keys()).intersection(pg_b.keys())):
            map_a[cluster_idx] = float(pg_a[gid])
            map_b[cluster_idx] = float(pg_b[gid])
            cluster_idx += 1

    return paired_cluster_bootstrap(
        map_a,
        map_b,
        repetitions=bootstrap_reps,
        confidence_level=confidence_level,
        seed=42,
    )
