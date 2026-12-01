"""Unified Oracle conditional sampling wrapper enforcing zero future leakage."""

from __future__ import annotations

from typing import Dict, Optional

import numpy as np

from fdgnet.data.base_generator import BaseOracleGenerator, ContextBatch
from fdgnet.oracle.descriptors import compute_batch_oracle_descriptors, compute_oracle_descriptors
from fdgnet.oracle.empirical_w1 import compute_oracle_w1, compute_pairwise_w1_matrix


class OracleConditionalSampler:
    """High-level unified Oracle interface wrapping any BaseOracleGenerator."""

    def __init__(
        self,
        generator: BaseOracleGenerator,
        num_projections: int = 8,
        histogram_bins: int = 6,
    ) -> None:
        self.generator = generator
        self.num_projections = int(num_projections)
        self.histogram_bins = int(histogram_bins)

    def sample_history_contexts(self, n_samples: int, split: str, seed: int) -> ContextBatch:
        return self.generator.sample_history_contexts(n_samples=n_samples, split=split, seed=seed)

    def sample_future_conditional(
        self,
        history: np.ndarray,
        condition: np.ndarray,
        time_position: float,
        n_mc: int,
        seed: int,
    ) -> np.ndarray:
        return self.generator.sample_future_conditional(
            history=history,
            condition=condition,
            time_position=time_position,
            n_mc=n_mc,
            seed=seed,
        )

    def sample_batch_futures(
        self,
        batch: ContextBatch,
        n_mc: int,
        base_seed: int,
    ) -> np.ndarray:
        """Draw [N, n_mc, T, D] conditional futures independently for every anchor in batch."""
        n = batch.history.shape[0]
        T = self.generator.prediction_length
        D = self.generator.num_variables
        out = np.zeros((n, n_mc, T, D), dtype=np.float32)
        for i in range(n):
            out[i] = self.sample_future_conditional(
                history=batch.history[i],
                condition=batch.condition[i],
                time_position=float(batch.time_position[i, 0]),
                n_mc=n_mc,
                seed=int(base_seed) + i * 7919,
            )
        return out

    def compute_oracle_descriptors(
        self,
        future_samples: np.ndarray,
        scales: Optional[np.ndarray] = None,
        means: Optional[np.ndarray] = None,
    ) -> Dict[str, np.ndarray]:
        if future_samples.ndim == 3:
            return compute_oracle_descriptors(
                future_samples,
                scales=scales,
                means=means,
                num_projections=self.num_projections,
                histogram_bins=self.histogram_bins,
            )
        return compute_batch_oracle_descriptors(
            future_samples,
            scales=scales,
            means=means,
            num_projections=self.num_projections,
            histogram_bins=self.histogram_bins,
        )

    def compute_oracle_w1(
        self,
        samples_a: np.ndarray,
        samples_b: np.ndarray,
        scales: Optional[np.ndarray] = None,
        method: str = "exact_lsa",
        sinkhorn_reg: float = 0.05,
        sinkhorn_max_iter: int = 100,
    ) -> float:
        return compute_oracle_w1(
            samples_a,
            samples_b,
            scales=scales,
            method=method,
            sinkhorn_reg=sinkhorn_reg,
            sinkhorn_max_iter=sinkhorn_max_iter,
        )

    def compute_w1_matrix(
        self,
        mc_samples: np.ndarray,
        scales: Optional[np.ndarray] = None,
        method: str = "exact_lsa",
        sinkhorn_reg: float = 0.05,
        sinkhorn_max_iter: int = 100,
    ) -> np.ndarray:
        return compute_pairwise_w1_matrix(
            mc_samples=mc_samples,
            scales=scales,
            method=method,
            sinkhorn_reg=sinkhorn_reg,
            sinkhorn_max_iter=sinkhorn_max_iter,
        )
