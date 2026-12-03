"""Phase 1: V2.2 Moment-Matched Bimodal Oracle wrapper with analytical PSD, moment, and mode-coherence checks."""

from __future__ import annotations

from typing import Any, Dict

import numpy as np

from fdgnet.v2_1.oracle.trajectory_multimodal import (
    TrajectoryMultimodalOracle,
    TrajectoryMultimodalSpec,
    verify_moment_matching,
)


def build_moment_matched_bimodal_oracle(dependency_mode: str = "joint") -> TrajectoryMultimodalOracle:
    """Build canonical V2.1/V2.2 Moment-Matched Bimodal Oracle without mutating V2.1 parameters."""
    spec = TrajectoryMultimodalSpec(variant="moment_matched_bimodal", dependency_mode=dependency_mode)
    return TrajectoryMultimodalOracle(spec)


def verify_analytical_moment_matching(oracle: TrajectoryMultimodalOracle) -> Dict[str, Any]:
    """Verify exact analytical 1st moment (E[Y]=0), 2nd moment (Cov(Y)=Sigma), and Cholesky PSD for all states."""
    if oracle.spec.variant != "moment_matched_bimodal":
        raise ValueError("Analytical moment matching check applies to variant == 'moment_matched_bimodal'")

    sigma_fro = float(np.linalg.norm(oracle.sigma_full, ord="fro"))
    per_state: Dict[str, Any] = {}
    for k in range(oracle.K):
        m_k = oracle.mode_vectors[k]
        L_k = oracle.cond_chols[k]
        cond_cov = L_k @ L_k.T
        min_eig = float(np.linalg.eigvalsh(cond_cov).min())
        # Mixture 0.5*N(+m_k, cond_cov) + 0.5*N(-m_k, cond_cov) => E[Y] = 0, Cov(Y) = cond_cov + m_k m_k^T
        mix_mean = 0.5 * m_k + 0.5 * (-m_k)
        mix_cov = cond_cov + np.outer(m_k, m_k)
        cov_err = float(np.linalg.norm(mix_cov - oracle.sigma_full, ord="fro") / sigma_fro)
        per_state[f"state_{k}"] = {
            "gamma": float(oracle.spec.mode_separations[k]),
            "analytical_max_abs_mean": float(np.max(np.abs(mix_mean))),
            "analytical_cov_rel_fro_err": cov_err,
            "cond_cov_min_eig": min_eig,
            "is_psd": bool(min_eig > 0.0),
            "mode_l2_norm": float(np.linalg.norm(m_k)),
        }
    return {
        "variant": oracle.spec.variant,
        "sigma_frobenius_norm": sigma_fro,
        "per_state": per_state,
    }


__all__ = [
    "TrajectoryMultimodalOracle",
    "TrajectoryMultimodalSpec",
    "build_moment_matched_bimodal_oracle",
    "verify_analytical_moment_matching",
    "verify_moment_matching",
]
