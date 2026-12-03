"""V2 Test 7: Strict zero-leakage checks across dataset, standardizer, ablations, and MC streams."""

from __future__ import annotations

from pathlib import Path
import numpy as np

from fdgnet.utils.config import PROJECT_ROOT
from fdgnet.v2.data import V2TorchDataset, get_or_build_v2_bundle
from fdgnet.v2.training import load_v2_config


def test_zero_leakage_invariants(tmp_path: Path) -> None:
    cfg = load_v2_config(PROJECT_ROOT / "configs/v2/smoke_test.yaml")
    bundle = get_or_build_v2_bundle(
        cfg, mechanism="temporal", dependency_mode="joint", seed=42, cache_dir=tmp_path
    )

    # 1. true_state must NEVER appear in PyTorch Dataset items fed to models
    ds_full = V2TorchDataset(bundle.train, ablation="full", ablation_seed=42)
    sample = ds_full[0]
    assert "true_state" not in sample
    assert set(sample.keys()) == {"index", "history", "condition", "time_position", "future", "descriptors"}

    # 2. Standardization stats match Train split ONLY (not Val or Test)
    np.testing.assert_allclose(
        bundle.standardizer.x_mean, bundle.train.history_raw.mean(axis=(0, 1)), atol=1e-5
    )
    np.testing.assert_allclose(
        bundle.w1_scales, bundle.train.future_observed_raw.std(axis=(0, 1)), atol=1e-5
    )

    # 3. Three MC streams (MC-A, MC-B, MC-C) have strictly distinct seeds across all splits
    all_seeds = []
    for sp in (bundle.train, bundle.validation, bundle.test):
        all_seeds.extend(sp.mc_seeds.values())
    assert len(all_seeds) == len(set(all_seeds)) == 9

    # 4. Input shuffle ablations MUST NOT mutate Oracle W1 matrix or descriptors in bundle
    w1_before = bundle.test.w1_matrix.copy()
    desc_before = {k: v.copy() for k, v in bundle.test.descriptors_norm.items()}
    _ = V2TorchDataset(bundle.test, ablation="shuffle_history", ablation_seed=123)
    _ = V2TorchDataset(bundle.test, ablation="shuffle_condition", ablation_seed=123)
    _ = V2TorchDataset(bundle.test, ablation="shuffle_time", ablation_seed=123)
    np.testing.assert_allclose(bundle.test.w1_matrix, w1_before)
    for k in desc_before:
        np.testing.assert_allclose(bundle.test.descriptors_norm[k], desc_before[k])
