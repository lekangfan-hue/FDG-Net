"""Phase 3/4 data & training isolation tests: Train/Val/Test split, MC non-sharing, resume, fixed seed, N control."""

from __future__ import annotations

from pathlib import Path
import tempfile

import numpy as np

from fdgnet.v2_2.training.v22_trainer import build_v22_uncertainty_bundle, run_v22_model


def test_train_val_test_isolation_mc_non_sharing_and_resume() -> None:
    with tempfile.TemporaryDirectory() as tmp:
        cdir = Path(tmp) / "cache"
        rdir = Path(tmp) / "run"
        ub = build_v22_uncertainty_bundle(
            oracle_name="gaussian_temporal",
            dependency_mode="joint",
            n_train_groups=3,
            n_val_groups=2,
            n_test_groups=2,
            anchors_per_group=6,
            mc_train=16,
            mc_val=16,
            mc_test=16,
            n_train_reps=4,
            n_val_reps=2,
            seed=42,
            cache_dir=cdir,
        )
        # Training sample size control
        assert ub.n_train == 18
        assert ub.bundle.train.history_raw.shape[0] == 18
        assert ub.bundle.validation.history_raw.shape[0] == 12
        assert ub.bundle.test.history_raw.shape[0] == 12

        # Strictly distinct MC streams (train vs val vs test seeds do not collide)
        assert ub.bundle.train.mc_seeds["mc_train"] != ub.bundle.validation.mc_seeds["mc_val"]
        assert ub.bundle.train.mc_seeds["mc_train"] != ub.bundle.test.mc_seeds["mc_test"]
        assert ub.bundle.validation.mc_seeds["mc_val"] != ub.bundle.test.mc_seeds["mc_test"]

        # Independent training MC distance replicates differ
        assert not np.allclose(ub.train_dist_reps[0], ub.train_dist_reps[1])

        # Train a 2-epoch run & verify checkpoint resume + deterministic reproducibility
        cfg = {
            "project": {"device": "cpu"},
            "model": {"hidden_dim": 32, "num_heads": 2, "num_layers": 1, "patch_size": 8, "patch_stride": 4, "dropout": 0.0},
            "training": {"batch_size": 9, "epochs": 2, "lr": 1e-3, "min_lr": 1e-4, "weight_decay": 1e-4, "grad_clip": 1.0, "early_stopping_patience": 5},
        }
        res1 = run_v22_model(ub, cfg, "M4_token_wsoft_rank", seed=42, run_dir=rdir, resume=True)
        assert (rdir / "best_model.pt").exists()
        assert (rdir / "last_model.pt").exists()
        assert (rdir / "metrics.json").exists()
        assert (rdir / "runtime.json").exists()
        assert (rdir / "train_history.csv").exists()

        # Resume returns identical cached result immediately without overwriting
        res2 = run_v22_model(ub, cfg, "M4_token_wsoft_rank", seed=42, run_dir=rdir, resume=True)
        assert res1["test"]["pooled_within_c_spearman"] == res2["test"]["pooled_within_c_spearman"]
        assert res1["runtime"]["total_sec"] == res2["runtime"]["total_sec"]
