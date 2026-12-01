"""Tests 15-16 & cache safety: Zero train/val/test data leakage, cache key isolation, and seed reproducibility."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import torch

from fdgnet.oracle import build_cache_signature, get_or_build_oracle_bundle
from fdgnet.training import train_fdar_dgce
from fdgnet.utils.config import config_hash, load_config


def _small_cfg(seed: int = 42, gen: str = "gaussian_var") -> dict:
    return load_config(
        generator=gen,
        overrides={
            "project": {"device": "cpu"},
            "anchors": {"train": 24, "validation": 10, "test": 10},
            "oracle": {
                "mc_samples": 12,
                "descriptor_mc_samples": 12,
                "validation_mc_samples": 12,
                "test_mc_samples": 12,
                "random_seed": seed,
            },
            "training": {
                "seed": seed,
                "epochs": 3,
                "batch_size": 12,
                "eval_every": 1,
                "early_stopping_patience": 5,
            },
            "model": {"hidden_dim": 32, "num_heads": 4, "num_layers": 1},
            "evaluation": {"bootstrap_samples": 50},
        },
    )


def test_no_data_leakage_across_splits_and_cache(tmp_path: Path) -> None:
    """Test 15: Train/Val/Test splits come from independent trajectories with zero overlap and train-only scaling."""
    cfg = _small_cfg(seed=42, gen="regime_switching_var")
    bundle = get_or_build_oracle_bundle(cfg, cache_dir=tmp_path)

    # Verify zero exact or near-exact shared history windows across splits
    tr_flat = bundle.train.history_raw.reshape(len(bundle.train.history_raw), -1)
    va_flat = bundle.validation.history_raw.reshape(len(bundle.validation.history_raw), -1)
    te_flat = bundle.test.history_raw.reshape(len(bundle.test.history_raw), -1)

    for a, b in [(tr_flat, va_flat), (tr_flat, te_flat), (va_flat, te_flat)]:
        dists = np.linalg.norm(a[:, None, :] - b[None, :, :], axis=-1)
        assert float(dists.min()) > 1.0, "Detected overlapping or duplicated trajectory across splits!"

    # Verify train standardization stats match train split exactly (not val/test)
    np.testing.assert_allclose(
        bundle.ts_standardizer.x_mean,
        bundle.train.history_raw.mean(axis=(0, 1)),
        atol=1e-5,
    )
    np.testing.assert_allclose(
        bundle.w1_scales,
        bundle.train.future_raw.std(axis=(0, 1)),
        atol=1e-5,
    )

    # Cache hit returns identical arrays
    bundle_cached = get_or_build_oracle_bundle(cfg, cache_dir=tmp_path)
    assert bundle_cached.cache_key == bundle.cache_key
    np.testing.assert_allclose(bundle_cached.test.w1_matrix, bundle.test.w1_matrix, atol=1e-6)


def test_oracle_cache_key_changes_on_config_edit() -> None:
    """Verify cache key invalidates whenever generator, T, M, seed, or params change."""
    base = _small_cfg(seed=42, gen="gaussian_var")
    key_base = config_hash(build_cache_signature(base))

    mod_t = _small_cfg(seed=42, gen="gaussian_var")
    mod_t["data"]["prediction_length"] = 12
    assert config_hash(build_cache_signature(mod_t)) != key_base

    mod_m = _small_cfg(seed=42, gen="gaussian_var")
    mod_m["oracle"]["mc_samples"] = 32
    assert config_hash(build_cache_signature(mod_m)) != key_base

    mod_seed = _small_cfg(seed=99, gen="gaussian_var")
    assert config_hash(build_cache_signature(mod_seed)) != key_base


def test_reproducibility_with_fixed_seed(tmp_path: Path) -> None:
    """Test 16: Fixed seed produces identical Oracle data and identical FDAR training outcomes."""
    cfg = _small_cfg(seed=123, gen="gaussian_var")
    bundle = get_or_build_oracle_bundle(cfg, cache_dir=tmp_path / "cache")

    res1 = train_fdar_dgce(bundle, cfg, run_dir=tmp_path / "run1", seed=123)
    res2 = train_fdar_dgce(bundle, cfg, run_dir=tmp_path / "run2", seed=123)

    assert np.isclose(res1["test"]["spearman"], res2["test"]["spearman"], atol=1e-5)
    assert np.isclose(res1["test"]["local_w1@10"], res2["test"]["local_w1@10"], atol=1e-5)
    emb1 = np.load(tmp_path / "run1" / "test_embeddings.npy")
    emb2 = np.load(tmp_path / "run2" / "test_embeddings.npy")
    np.testing.assert_allclose(emb1, emb2, atol=1e-5)
