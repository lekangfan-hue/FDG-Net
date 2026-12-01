"""Abstract base class and shared linear-algebra utilities for Oracle generators."""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import Any, Dict, Optional, Tuple

import numpy as np


SPLIT_SEED_OFFSETS = {
    "train": 100003,
    "validation": 200003,
    "val": 200003,
    "test": 300007,
}


@dataclass
class ContextBatch:
    """Container for sampled history contexts and observed ground-truth futures."""

    history: np.ndarray  # [N, H, D]
    condition: np.ndarray  # [N, q]
    time_position: np.ndarray  # [N, 1]
    future: np.ndarray  # [N, T, D]
    metadata: Dict[str, Any]


def build_correlation_matrix(dim: int, rho: float) -> np.ndarray:
    """Construct a valid positive-definite Toeplitz correlation matrix."""
    idx = np.arange(dim)
    corr = rho ** np.abs(idx[:, None] - idx[None, :])
    # Ensure strict positive definiteness
    eigvals = np.linalg.eigvalsh(corr)
    if eigvals.min() < 1e-4:
        corr = corr + (1e-4 - eigvals.min()) * np.eye(dim)
        d = np.sqrt(np.diag(corr))
        corr = corr / np.outer(d, d)
    return corr.astype(np.float64)


def stabilize_var_matrices(
    matrices: list[np.ndarray], max_spectral_radius: float = 0.88
) -> list[np.ndarray]:
    """Scale VAR coefficient matrices so the companion matrix is strictly stable."""
    p = len(matrices)
    d = matrices[0].shape[0]
    companion = np.zeros((p * d, p * d), dtype=np.float64)
    for lag, mat in enumerate(matrices):
        companion[:d, lag * d : (lag + 1) * d] = mat
    if p > 1:
        companion[d:, : (p - 1) * d] = np.eye((p - 1) * d, dtype=np.float64)

    eigvals = np.linalg.eigvals(companion)
    radius = float(np.max(np.abs(eigvals))) if eigvals.size > 0 else 0.0
    if radius >= max_spectral_radius and radius > 0:
        scale = max_spectral_radius / (radius + 1e-8)
        # Scaling A_l by scale^l scales all companion eigenvalues by scale
        matrices = [mat * (scale ** (lag + 1)) for lag, mat in enumerate(matrices)]
    return matrices


def make_var_matrices(
    dim: int,
    order: int,
    autocorr_strength: float,
    coupling_strength: float,
    rng: np.random.Generator,
    max_spectral_radius: float = 0.88,
) -> list[np.ndarray]:
    """Construct stable VAR(p) coefficient matrices with configurable autocorr and coupling."""
    matrices: list[np.ndarray] = []
    for lag in range(order):
        decay = 0.55**lag
        diag_vals = autocorr_strength * decay * (0.85 + 0.30 * rng.random(dim))
        off_diag = rng.normal(0.0, coupling_strength * decay / max(dim - 1, 1), size=(dim, dim))
        # Add structured neighbor coupling so cross-variable effects are salient
        for i in range(dim):
            for j in range(dim):
                if i != j and abs(i - j) == 1:
                    off_diag[i, j] += 0.5 * coupling_strength * decay * (1.0 if i < j else -0.6)
        np.fill_diagonal(off_diag, 0.0)
        mat = np.diag(diag_vals) + off_diag
        matrices.append(mat.astype(np.float64))
    return stabilize_var_matrices(matrices, max_spectral_radius=max_spectral_radius)


class BaseOracleGenerator(ABC):
    """Unified interface for all FDG-Net Stage 1 Oracle data generators."""

    name: str = "base"

    def __init__(
        self,
        history_length: int = 48,
        prediction_length: int = 24,
        num_variables: int = 5,
        condition_dim: int = 4,
        burn_in: int = 120,
        base_seed: int = 42,
        **kwargs: Any,
    ) -> None:
        self.history_length = int(history_length)
        self.prediction_length = int(prediction_length)
        self.num_variables = int(num_variables)
        self.condition_dim = int(condition_dim)
        self.burn_in = int(burn_in)
        self.base_seed = int(base_seed)
        self.extra_params = dict(kwargs)

    def _split_rng(self, split: str, seed: int) -> np.random.Generator:
        offset = SPLIT_SEED_OFFSETS.get(split, 400009)
        return np.random.default_rng(int(seed) + offset)

    @abstractmethod
    def sample_history_contexts(
        self,
        n_samples: int,
        split: str,
        seed: int,
    ) -> ContextBatch:
        """Sample n_samples independent (X, C, u, Y) tuples for the specified split."""

    @abstractmethod
    def sample_future_conditional(
        self,
        history: np.ndarray,
        condition: np.ndarray,
        time_position: float,
        n_mc: int,
        seed: int,
    ) -> np.ndarray:
        """Draw n_mc Monte Carlo future trajectories [n_mc, T, D] given fixed observable context."""

    def get_config(self) -> Dict[str, Any]:
        """Return JSON-serializable generator configuration for caching and provenance."""
        return {
            "name": self.name,
            "history_length": self.history_length,
            "prediction_length": self.prediction_length,
            "num_variables": self.num_variables,
            "condition_dim": self.condition_dim,
            "burn_in": self.burn_in,
            "base_seed": self.base_seed,
            "params": self.extra_params,
        }
