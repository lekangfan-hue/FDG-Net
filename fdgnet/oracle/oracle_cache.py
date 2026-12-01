"""Versioned, configuration-hashed Oracle cache preventing stale artifact reuse."""

from __future__ import annotations

from dataclasses import dataclass
import json
from pathlib import Path
from typing import Any, Dict, Optional, Union

import numpy as np

from fdgnet.data import (
    DescriptorStandardizer,
    TimeSeriesStandardizer,
    build_generator,
)
from fdgnet.oracle.conditional_sampler import OracleConditionalSampler
from fdgnet.oracle.path_metric import compute_variable_scales
from fdgnet.utils.config import PROJECT_ROOT, config_hash


@dataclass
class OracleSplitData:
    """Complete Oracle data for a single dataset split (train, validation, or test)."""

    history_raw: np.ndarray  # [N, H, D]
    condition_raw: np.ndarray  # [N, q]
    time_position: np.ndarray  # [N, 1]
    future_raw: np.ndarray  # [N, T, D]
    history_norm: np.ndarray  # [N, H, D]
    condition_norm: np.ndarray  # [N, q]
    future_norm: np.ndarray  # [N, T, D]
    mc_futures_w1: np.ndarray  # [N, M, T, D] raw scale
    descriptors_raw: Dict[str, np.ndarray]
    descriptors_norm: Dict[str, np.ndarray]
    w1_matrix: np.ndarray  # [N, N]


@dataclass
class OracleBundle:
    """Full cached train/validation/test Oracle dataset bundle."""

    cache_key: str
    cache_path: Path
    metadata: Dict[str, Any]
    w1_scales: np.ndarray
    w1_norm_factor: float
    ts_standardizer: TimeSeriesStandardizer
    desc_standardizer: DescriptorStandardizer
    train: OracleSplitData
    validation: OracleSplitData
    test: OracleSplitData


def build_cache_signature(cfg: Dict[str, Any]) -> Dict[str, Any]:
    """Construct exact provenance dictionary for cache keying."""
    data_cfg = cfg["data"]
    oracle_cfg = cfg["oracle"]
    anchors_cfg = cfg["anchors"]
    return {
        "generator": data_cfg["generator"],
        "generator_params": cfg.get("generator_params", {}),
        "dataset_version": data_cfg.get("dataset_version", "v1.0"),
        "history_length": int(data_cfg["history_length"]),
        "prediction_length": int(data_cfg["prediction_length"]),
        "num_variables": int(data_cfg["num_variables"]),
        "condition_dim": int(data_cfg["condition_dim"]),
        "burn_in": int(data_cfg.get("burn_in", 120)),
        "oracle_seed": int(oracle_cfg.get("random_seed", 42)),
        "mc_samples": int(oracle_cfg.get("mc_samples", 64)),
        "descriptor_mc_samples": int(
            oracle_cfg.get("descriptor_mc_samples", oracle_cfg.get("mc_samples", 64))
        ),
        "validation_mc_samples": int(oracle_cfg.get("validation_mc_samples", 64)),
        "test_mc_samples": int(oracle_cfg.get("test_mc_samples", 64)),
        "path_metric": oracle_cfg.get("path_metric", "standardized_l2"),
        "w1_method": oracle_cfg.get("w1_method", "exact_lsa"),
        "sinkhorn_reg": float(oracle_cfg.get("sinkhorn_reg", 0.05)),
        "random_projections": int(oracle_cfg.get("random_projections", 8)),
        "histogram_bins": int(oracle_cfg.get("histogram_bins", 6)),
        "anchors": {
            "train": int(anchors_cfg["train"]),
            "validation": int(anchors_cfg["validation"]),
            "test": int(anchors_cfg["test"]),
        },
    }


def _pack_split(prefix: str, split: OracleSplitData, store: Dict[str, np.ndarray]) -> None:
    store[f"{prefix}_history_raw"] = split.history_raw
    store[f"{prefix}_condition_raw"] = split.condition_raw
    store[f"{prefix}_time_position"] = split.time_position
    store[f"{prefix}_future_raw"] = split.future_raw
    store[f"{prefix}_history_norm"] = split.history_norm
    store[f"{prefix}_condition_norm"] = split.condition_norm
    store[f"{prefix}_future_norm"] = split.future_norm
    store[f"{prefix}_mc_futures_w1"] = split.mc_futures_w1
    store[f"{prefix}_w1_matrix"] = split.w1_matrix
    for k, v in split.descriptors_raw.items():
        store[f"{prefix}_desc_raw_{k}"] = v
    for k, v in split.descriptors_norm.items():
        store[f"{prefix}_desc_norm_{k}"] = v


def _unpack_split(prefix: str, npz: Any) -> OracleSplitData:
    keys = ["location", "temporal", "coupling", "tail_mode"]
    return OracleSplitData(
        history_raw=npz[f"{prefix}_history_raw"],
        condition_raw=npz[f"{prefix}_condition_raw"],
        time_position=npz[f"{prefix}_time_position"],
        future_raw=npz[f"{prefix}_future_raw"],
        history_norm=npz[f"{prefix}_history_norm"],
        condition_norm=npz[f"{prefix}_condition_norm"],
        future_norm=npz[f"{prefix}_future_norm"],
        mc_futures_w1=npz[f"{prefix}_mc_futures_w1"],
        descriptors_raw={k: npz[f"{prefix}_desc_raw_{k}"] for k in keys},
        descriptors_norm={k: npz[f"{prefix}_desc_norm_{k}"] for k in keys},
        w1_matrix=npz[f"{prefix}_w1_matrix"],
    )


def get_or_build_oracle_bundle(
    cfg: Dict[str, Any],
    cache_dir: Optional[Union[str, Path]] = None,
    force_rebuild: bool = False,
) -> OracleBundle:
    """Load Oracle dataset bundle from verified cache or generate and persist it."""
    sig = build_cache_signature(cfg)
    key = config_hash(sig)
    gen_name = sig["generator"]

    root = Path(cache_dir) if cache_dir is not None else PROJECT_ROOT / cfg.get("project", {}).get("cache_dir", "outputs/cache")
    root.mkdir(parents=True, exist_ok=True)
    npz_path = root / f"oracle_{gen_name}_{key}.npz"
    meta_path = root / f"oracle_{gen_name}_{key}.meta.json"

    if not force_rebuild and npz_path.exists() and meta_path.exists():
        with open(meta_path, "r", encoding="utf-8") as f:
            saved_meta = json.load(f)
        if saved_meta.get("signature") == sig:
            with np.load(npz_path, allow_pickle=False) as npz:
                ts_std = TimeSeriesStandardizer.from_state_dict(
                    {
                        "x_mean": npz["ts_x_mean"],
                        "x_std": npz["ts_x_std"],
                        "y_mean": npz["ts_y_mean"],
                        "y_std": npz["ts_y_std"],
                        "c_mean": npz["ts_c_mean"],
                        "c_std": npz["ts_c_std"],
                    }
                )
                desc_keys = ["location", "temporal", "coupling", "tail_mode"]
                desc_std = DescriptorStandardizer.from_state_dict(
                    {
                        "means": {k: npz[f"desc_mean_{k}"] for k in desc_keys},
                        "stds": {k: npz[f"desc_std_{k}"] for k in desc_keys},
                    }
                )
                return OracleBundle(
                    cache_key=key,
                    cache_path=npz_path,
                    metadata=saved_meta,
                    w1_scales=npz["w1_scales"],
                    w1_norm_factor=float(npz["w1_norm_factor"]),
                    ts_standardizer=ts_std,
                    desc_standardizer=desc_std,
                    train=_unpack_split("train", npz),
                    validation=_unpack_split("val", npz),
                    test=_unpack_split("test", npz),
                )

    # Generate fresh Oracle data from scratch
    generator = build_generator(cfg)
    sampler = OracleConditionalSampler(
        generator=generator,
        num_projections=sig["random_projections"],
        histogram_bins=sig["histogram_bins"],
    )
    seed = sig["oracle_seed"]
    w1_method = sig["w1_method"]
    sinkhorn_reg = sig["sinkhorn_reg"]
    sinkhorn_max_iter = int(cfg["oracle"].get("sinkhorn_max_iter", 100))

    # Independent trajectories for train / validation / test
    train_ctx = sampler.sample_history_contexts(sig["anchors"]["train"], split="train", seed=seed)
    val_ctx = sampler.sample_history_contexts(
        sig["anchors"]["validation"], split="validation", seed=seed
    )
    test_ctx = sampler.sample_history_contexts(sig["anchors"]["test"], split="test", seed=seed)

    # Fit standardizers STRICTLY on training data
    ts_std = TimeSeriesStandardizer().fit(train_ctx.history, train_ctx.condition, train_ctx.future)
    w1_scales = compute_variable_scales(train_ctx.future)
    train_y_mean = train_ctx.future.mean(axis=(0, 1)).astype(np.float64)

    # Draw SEPARATE Monte Carlo ensembles for W1 vs Descriptors (Section 3.10)
    train_mc_w1 = sampler.sample_batch_futures(train_ctx, n_mc=sig["mc_samples"], base_seed=seed + 1000001)
    train_mc_desc = sampler.sample_batch_futures(
        train_ctx, n_mc=sig["descriptor_mc_samples"], base_seed=seed + 11000001
    )

    val_mc_w1 = sampler.sample_batch_futures(
        val_ctx, n_mc=sig["validation_mc_samples"], base_seed=seed + 2000001
    )
    val_mc_desc = sampler.sample_batch_futures(
        val_ctx, n_mc=sig["validation_mc_samples"], base_seed=seed + 21000001
    )

    test_mc_w1 = sampler.sample_batch_futures(
        test_ctx, n_mc=sig["test_mc_samples"], base_seed=seed + 3000001
    )
    test_mc_desc = sampler.sample_batch_futures(
        test_ctx, n_mc=sig["test_mc_samples"], base_seed=seed + 31000001
    )

    # Compute Oracle descriptors (standardized using training mean & scale)
    train_desc_raw = sampler.compute_oracle_descriptors(
        train_mc_desc, scales=w1_scales, means=train_y_mean
    )
    val_desc_raw = sampler.compute_oracle_descriptors(
        val_mc_desc, scales=w1_scales, means=train_y_mean
    )
    test_desc_raw = sampler.compute_oracle_descriptors(
        test_mc_desc, scales=w1_scales, means=train_y_mean
    )

    desc_std = DescriptorStandardizer().fit(train_desc_raw)
    train_desc_norm = desc_std.transform(train_desc_raw)
    val_desc_norm = desc_std.transform(val_desc_raw)
    test_desc_norm = desc_std.transform(test_desc_raw)

    # Compute Oracle W1 pairwise matrices
    train_w1 = sampler.compute_w1_matrix(
        train_mc_w1,
        scales=w1_scales,
        method=w1_method,
        sinkhorn_reg=sinkhorn_reg,
        sinkhorn_max_iter=sinkhorn_max_iter,
    )
    val_w1 = sampler.compute_w1_matrix(
        val_mc_w1,
        scales=w1_scales,
        method=w1_method,
        sinkhorn_reg=sinkhorn_reg,
        sinkhorn_max_iter=sinkhorn_max_iter,
    )
    test_w1 = sampler.compute_w1_matrix(
        test_mc_w1,
        scales=w1_scales,
        method=w1_method,
        sinkhorn_reg=sinkhorn_reg,
        sinkhorn_max_iter=sinkhorn_max_iter,
    )

    # Training-only median off-diagonal Oracle W1 for distance normalization
    triu_idx = np.triu_indices(train_w1.shape[0], k=1)
    w1_norm_factor = float(np.median(train_w1[triu_idx])) if triu_idx[0].size > 0 else 1.0
    w1_norm_factor = max(w1_norm_factor, 1e-4)

    def _build_split(ctx: Any, mc_w1: np.ndarray, d_raw: Dict[str, np.ndarray], d_norm: Dict[str, np.ndarray], w1_mat: np.ndarray) -> OracleSplitData:
        return OracleSplitData(
            history_raw=ctx.history,
            condition_raw=ctx.condition,
            time_position=ctx.time_position,
            future_raw=ctx.future,
            history_norm=ts_std.transform_history(ctx.history),
            condition_norm=ts_std.transform_condition(ctx.condition),
            future_norm=ts_std.transform_future(ctx.future),
            mc_futures_w1=mc_w1,
            descriptors_raw=d_raw,
            descriptors_norm=d_norm,
            w1_matrix=w1_mat,
        )

    train_split = _build_split(train_ctx, train_mc_w1, train_desc_raw, train_desc_norm, train_w1)
    val_split = _build_split(val_ctx, val_mc_w1, val_desc_raw, val_desc_norm, val_w1)
    test_split = _build_split(test_ctx, test_mc_w1, test_desc_raw, test_desc_norm, test_w1)

    metadata = {
        "cache_key": key,
        "signature": sig,
        "descriptor_dims": {k: int(v.shape[1]) for k, v in train_desc_raw.items()},
        "w1_norm_factor": w1_norm_factor,
        "w1_scales": [float(x) for x in w1_scales],
    }

    # Persist cache
    store: Dict[str, np.ndarray] = {
        "w1_scales": w1_scales.astype(np.float32),
        "w1_norm_factor": np.asarray(w1_norm_factor, dtype=np.float32),
        "ts_x_mean": ts_std.x_mean,
        "ts_x_std": ts_std.x_std,
        "ts_y_mean": ts_std.y_mean,
        "ts_y_std": ts_std.y_std,
        "ts_c_mean": ts_std.c_mean,
        "ts_c_std": ts_std.c_std,
    }
    for k in desc_std.means:
        store[f"desc_mean_{k}"] = desc_std.means[k]
        store[f"desc_std_{k}"] = desc_std.stds[k]
    _pack_split("train", train_split, store)
    _pack_split("val", val_split, store)
    _pack_split("test", test_split, store)

    np.savez_compressed(npz_path, **store)
    with open(meta_path, "w", encoding="utf-8") as f:
        json.dump(metadata, f, indent=2)

    return OracleBundle(
        cache_key=key,
        cache_path=npz_path,
        metadata=metadata,
        w1_scales=w1_scales.astype(np.float32),
        w1_norm_factor=w1_norm_factor,
        ts_standardizer=ts_std,
        desc_standardizer=desc_std,
        train=train_split,
        validation=val_split,
        test=test_split,
    )
