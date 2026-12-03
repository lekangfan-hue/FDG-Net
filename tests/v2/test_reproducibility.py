"""V2 Test 8: End-to-end reproducibility with fixed seed and V1 snapshot file integrity check."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
import numpy as np

from fdgnet.utils.config import PROJECT_ROOT
from fdgnet.v2.data import get_or_build_v2_bundle
from fdgnet.v2.training import load_v2_config, train_v2_fdar_dgce


def test_v2_end_to_end_reproducibility(tmp_path: Path) -> None:
    cfg = load_v2_config(
        PROJECT_ROOT / "configs/v2/smoke_test.yaml",
        overrides={
            "project": {"device": "cpu"},
            "model": {"hidden_dim": 32, "num_heads": 4, "num_layers": 1},
            "training": {"epochs": 2, "batch_size": 18},
            "bootstrap": {"repetitions": 50},
        },
    )
    bundle = get_or_build_v2_bundle(
        cfg, mechanism="temporal", dependency_mode="joint", seed=42, cache_dir=tmp_path / "cache"
    )
    r1 = train_v2_fdar_dgce(bundle, cfg, ablation="full", seed=42, run_dir=tmp_path / "r1")
    r2 = train_v2_fdar_dgce(bundle, cfg, ablation="full", seed=42, run_dir=tmp_path / "r2")

    assert np.isclose(r1["test"]["global_spearman"], r2["test"]["global_spearman"], atol=1e-5)
    assert np.isclose(r1["test"]["within_c_spearman"], r2["test"]["within_c_spearman"], atol=1e-5)
    np.testing.assert_allclose(
        np.load(tmp_path / "r1/test_embeddings.npy"),
        np.load(tmp_path / "r2/test_embeddings.npy"),
        atol=1e-5,
    )
    for fname in ("best_model.pt", "config.yaml", "train_history.csv", "metrics.json", "test_embeddings.npy"):
        assert (tmp_path / "r1" / fname).exists()


def test_v1_snapshot_integrity_unmodified() -> None:
    """Confirm zero V1 core files were altered during V2 development."""
    manifest_path = PROJECT_ROOT / "reports/v2_history_conditioned/v1_snapshot_manifest.json"
    assert manifest_path.exists(), "V1 snapshot manifest missing!"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    for rel_path, expected_sha in manifest["v1_core_files_sha256"].items():
        p = PROJECT_ROOT / rel_path
        assert p.exists(), f"V1 file missing: {rel_path}"
        actual_sha = hashlib.sha256(p.read_bytes()).hexdigest()
        assert actual_sha == expected_sha, f"V1 core file was unexpectedly modified: {rel_path}"
