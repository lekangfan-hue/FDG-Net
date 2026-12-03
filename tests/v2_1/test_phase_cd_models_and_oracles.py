"""V2.1 Phase D/D2 & Model Tests: Student-t, GARCH unit-variance, Moment-Matched Multimodal, Token/Loss ablation & V1/V2 SHA-256."""

from __future__ import annotations

import hashlib
import json
import numpy as np
import torch

from fdgnet.utils.config import PROJECT_ROOT
from fdgnet.v2_1.losses import LOSS_ABLATION_SPECS, ScaleNormalizedFDARLoss
from fdgnet.v2_1.models import TOKEN_ABLATION_SPECS, build_token_ablation_dgce
from fdgnet.v2_1.oracle import (
    HeavyTailOracleSpec,
    TrajectoryHeavyTailOracle,
    TrajectoryMultimodalOracle,
    TrajectoryMultimodalSpec,
    compute_heavy_tail_diagnostics,
    verify_moment_matching,
)


def test_phase_d_student_t_and_garch_oracles() -> None:
    # 1. Student-t likelihood & variance match
    st_oracle = TrajectoryHeavyTailOracle(HeavyTailOracleSpec(variant="student_t"))
    st_diag = compute_heavy_tail_diagnostics(st_oracle, n_per_state=100, seed=42)
    assert st_diag["posterior_diagnostics"]["accuracy"] > 0.65
    for k in range(3):
        assert 0.85 <= st_diag["per_state"][f"state_{k}"]["marginal_var"] <= 1.25
    assert (
        st_diag["per_state"]["state_0"]["innov_abs_q99"]
        > st_diag["per_state"]["state_2"]["innov_abs_q99"] + 0.25
    )

    # 2. GARCH stationarity, unit unconditional variance, volatility clustering, and posterior identifiability
    g_oracle = TrajectoryHeavyTailOracle(HeavyTailOracleSpec(variant="garch_clustering"))
    for k, (a, b) in enumerate(zip(g_oracle.spec.garch_alphas, g_oracle.spec.garch_betas)):
        assert a + b < 1.0
        assert np.isclose(g_oracle.garch_omegas[k] / (1.0 - a - b), 1.0, atol=1e-6)
    g_diag = compute_heavy_tail_diagnostics(g_oracle, n_per_state=120, seed=42)
    assert g_diag["posterior_diagnostics"]["accuracy"] > 0.70
    # Unconditional variance stays close to 1.0 across regimes
    for k in range(3):
        assert 0.70 <= g_diag["per_state"][f"state_{k}"]["innov_var"] <= 1.35
    # Volatility clustering (squared innovation lag-1 ACF) strictly higher in state_2 than state_0
    assert (
        g_diag["per_state"]["state_2"]["sq_innov_lag1_autocorr"]
        > g_diag["per_state"]["state_0"]["sq_innov_lag1_autocorr"] + 0.08
    )


def test_phase_d2_moment_matched_trajectory_multimodal() -> None:
    mm_oracle = TrajectoryMultimodalOracle(TrajectoryMultimodalSpec(variant="moment_matched_bimodal"))
    # Exact analytical 2nd-moment matching: (L_k L_k^T) + m_k m_k^T == Sigma identically to 1e-12
    for k in range(3):
        exact_cov = mm_oracle.cond_chols[k] @ mm_oracle.cond_chols[k].T + np.outer(
            mm_oracle.mode_vectors[k], mm_oracle.mode_vectors[k]
        )
        np.testing.assert_allclose(exact_cov, mm_oracle.sigma_full, atol=1e-12)

    res = verify_moment_matching(mm_oracle, n_mc=8000, seed=42)
    # 1. Empirical 1st-moment matching (E[Y] = 0) across all 3 states
    for k in range(3):
        assert res["per_state"][f"state_{k}"]["max_abs_mean"] < 0.08
        # 2. Empirical 2nd-moment Wishart convergence (Cov(Y) = Sigma) across all 3 states
        assert res["per_state"][f"state_{k}"]["cov_frobenius_err_vs_sigma"] < 0.10
    assert res["rel_cov_diff_s0_vs_s2"] < 0.12
    # 3. Bimodality increases monotonically from unimodal s0 (gamma=0) to strong bimodal s2 (gamma=0.90)
    assert (
        res["per_state"]["state_2"]["mode_proj_bimodality_coeff"]
        > res["per_state"]["state_0"]["mode_proj_bimodality_coeff"] + 0.35
    )
    # 4. Smooth trajectory coherence matches exact Sigma (0.39+) & strong early/late sign agreement
    assert res["per_state"]["state_2"]["early_late_trajectory_coherence"] > 0.35
    assert abs(
        res["per_state"]["state_2"]["early_late_trajectory_coherence"]
        - res["per_state"]["state_0"]["early_late_trajectory_coherence"]
    ) < 0.05
    assert res["per_state"]["state_2"]["early_late_sign_agreement"] > 0.65

    # Three-mode mixture variant samples cleanly
    tm_oracle = TrajectoryMultimodalOracle(TrajectoryMultimodalSpec(variant="three_mode_mixture"))
    rng = np.random.default_rng(7)
    h = tm_oracle.sample_history(2, 1, rng)[0]
    y = tm_oracle.sample_future_conditional(h, np.zeros(4, dtype=np.float32), n_mc=32, seed=9)
    assert y.shape == (32, 24, 5) and np.all(np.isfinite(y))


def test_loss_and_token_ablation_compatibility() -> None:
    d_dims = {"location": 35, "temporal": 60, "coupling": 50, "tail_mode": 130}
    x = torch.randn(8, 48, 5)
    c = torch.randn(8, 4)
    u = torch.full((8, 1), 0.5)
    targets = {k: torch.randn(8, d) for k, d in d_dims.items()}
    w1 = torch.cdist(torch.randn(8, 3), torch.randn(8, 3))

    # All 9 token variants build, encode cleanly, and report param/FLOP profiles
    for v_name in TOKEN_ABLATION_SPECS:
        model, prof = build_token_ablation_dgce(v_name, 5, 48, 4, d_dims)
        out = model.encode(x, c, u)
        assert out["embedding"].shape == (8, prof["embedding_dim"])
        assert prof["trainable_params"] > 0 and prof["approx_forward_flops"] > 0

    # All 7 loss combinations L1-L7 forward & backward cleanly with scale normalization
    model, _ = build_token_ablation_dgce("A_full_tokens", 5, 48, 4, d_dims)
    for l_name, weights in LOSS_ABLATION_SPECS.items():
        model.zero_grad()
        crit = ScaleNormalizedFDARLoss(**weights, normalize_scales=True)
        out = model.encode(x, c, u)
        losses = crit(out, targets, w1)
        assert torch.isfinite(losses["total_loss"])
        losses["total_loss"].backward()


def test_v1_and_v2_snapshot_sha256_intact() -> None:
    manifest_path = PROJECT_ROOT / "reports/v2_1/v2_snapshot_manifest.json"
    assert manifest_path.exists()
    m = json.loads(manifest_path.read_text(encoding="utf-8"))
    for group_key in ("v1_core_files_sha256", "v2_core_files_sha256", "v2_configs_sha256"):
        for rel, exp in m[group_key].items():
            p = PROJECT_ROOT / rel
            assert p.exists(), f"Protected file missing: {rel}"
            assert hashlib.sha256(p.read_bytes()).hexdigest() == exp, f"Protected file altered: {rel}"
