"""Phase 0 unit & calibration tests: Seed-level inference, Holm correction, GARCH stationary posterior, V2.1 SHA256."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np
import pytest

from fdgnet.utils.config import PROJECT_ROOT
from fdgnet.v2_1.oracle.trajectory_heavytail import HeavyTailOracleSpec
from fdgnet.v2_2.metrics.seed_level_inference import (
    exact_seed_sign_flip_test,
    holm_correction,
    paired_seed_comparison_group_metric,
    run_phase0_calibration_simulation,
)
from fdgnet.v2_2.oracle.garch_posterior import StationaryGARCHOracle, audit_garch_posterior_consistency


def test_v1_v2_v21_snapshot_sha256_intact() -> None:
    manifest_path = PROJECT_ROOT / "reports/v2_2/v2_snapshot_manifest.json"
    assert manifest_path.exists()
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    for section in ("v1_only_files", "v2_core_files", "v2_1_core_files"):
        for rel, expected_hash in manifest[section].items():
            p = PROJECT_ROOT / rel
            assert p.exists(), f"Missing protected file: {rel}"
            h = hashlib.sha256(p.read_bytes()).hexdigest()
            assert h == expected_hash, f"Protected file mutated: {rel}"


def test_exact_seed_sign_flip_properties() -> None:
    # 10 positive seeds => exact 2/1024 = 0.001953125
    res10 = exact_seed_sign_flip_test([0.4, 0.35, 0.5, 0.42, 0.38, 0.44, 0.31, 0.48, 0.39, 0.41])
    assert res10["is_exact"] is True
    assert res10["n_combinations"] == 1024
    assert np.isclose(res10["p_sign_flip"], 2.0 / 1024.0)
    assert res10["evidence_tier"] == "confirmatory"
    assert res10["cohens_dz_seed"] > 5.0

    # 5 positive seeds => exact 2/32 = 0.0625, strictly exploratory!
    res5 = exact_seed_sign_flip_test([0.3, 0.4, 0.35, 0.25, 0.5])
    assert res5["n_combinations"] == 32
    assert np.isclose(res5["p_sign_flip"], 2.0 / 32.0)
    assert res5["evidence_tier"] == "exploratory"


def test_holm_correction_monotonicity() -> None:
    raw = [0.002, 0.04, 0.01, 0.5]
    adj = holm_correction(raw)
    assert np.isclose(adj[0], 0.008)
    assert np.isclose(adj[2], 0.03)
    assert np.isclose(adj[1], 0.08)
    assert np.isclose(adj[3], 0.5)


def test_phase0_calibration_simulation() -> None:
    sim = run_phase0_calibration_simulation(n_trials=120, n_seeds=10, n_groups_per_seed=8, bootstrap_reps=150, seed=42)
    # Seed-level exact test should stay calibrated near alpha=0.05 (well below naive group-level inflation)
    assert sim["h0_type1_error_seed_sign_flip"] <= 0.12
    assert sim["h0_type1_error_naive_group_sign_flip"] > sim["h0_type1_error_seed_sign_flip"] + 0.10
    assert sim["h1_power_seed_sign_flip"] >= 0.85
    assert 0.84 <= sim["hierarchical_ci95_coverage_h1"] <= 0.99


def test_garch_stationary_posterior_matches_particle_filter() -> None:
    audit = audit_garch_posterior_consistency(n_per_state=40, burn_in=60, n_init_particles=96, seed=42)
    assert audit.mean_abs_diff_marginal_vs_pf < 0.02
    assert audit.stationary_marginal_accuracy >= 0.85
    assert audit.stationary_marginal_nll <= audit.fixed_init_nll + 0.02

    # Ensure future conditional sampling produces finite [n_mc, T, D] arrays
    spec = HeavyTailOracleSpec(variant="garch_clustering", dependency_mode="joint")
    oracle = StationaryGARCHOracle(spec, burn_in=40, n_init_particles=64)
    rng = np.random.default_rng(7)
    h = oracle.sample_history(2, 1, rng)[0]
    y = oracle.sample_future_conditional(h, np.zeros(4, dtype=np.float32), n_mc=16, seed=99)
    assert y.shape == (16, 24, 5)
    assert np.all(np.isfinite(y))
