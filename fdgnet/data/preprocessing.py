"""Train-only standardization utilities for histories, conditions, futures, and descriptors."""

from __future__ import annotations

from typing import Dict, Optional

import numpy as np


class TimeSeriesStandardizer:
    """Standardizes histories, futures, and conditions using training statistics only."""

    def __init__(self, eps: float = 1e-6) -> None:
        self.eps = eps
        self.x_mean: Optional[np.ndarray] = None
        self.x_std: Optional[np.ndarray] = None
        self.y_mean: Optional[np.ndarray] = None
        self.y_std: Optional[np.ndarray] = None
        self.c_mean: Optional[np.ndarray] = None
        self.c_std: Optional[np.ndarray] = None

    def fit(
        self,
        history: np.ndarray,
        condition: np.ndarray,
        future: np.ndarray,
    ) -> "TimeSeriesStandardizer":
        self.x_mean = history.mean(axis=(0, 1)).astype(np.float32)
        self.x_std = np.maximum(history.std(axis=(0, 1)), self.eps).astype(np.float32)
        self.y_mean = future.mean(axis=(0, 1)).astype(np.float32)
        self.y_std = np.maximum(future.std(axis=(0, 1)), self.eps).astype(np.float32)
        self.c_mean = condition.mean(axis=0).astype(np.float32)
        self.c_std = np.maximum(condition.std(axis=0), self.eps).astype(np.float32)
        return self

    def transform_history(self, history: np.ndarray) -> np.ndarray:
        assert self.x_mean is not None and self.x_std is not None
        return ((history - self.x_mean[None, None, :]) / self.x_std[None, None, :]).astype(
            np.float32
        )

    def transform_condition(self, condition: np.ndarray) -> np.ndarray:
        assert self.c_mean is not None and self.c_std is not None
        return ((condition - self.c_mean[None, :]) / self.c_std[None, :]).astype(np.float32)

    def transform_future(self, future: np.ndarray) -> np.ndarray:
        assert self.y_mean is not None and self.y_std is not None
        return ((future - self.y_mean[None, None, :]) / self.y_std[None, None, :]).astype(
            np.float32
        )

    def inverse_transform_future(self, future_norm: np.ndarray) -> np.ndarray:
        assert self.y_mean is not None and self.y_std is not None
        return (future_norm * self.y_std[None, None, :] + self.y_mean[None, None, :]).astype(
            np.float32
        )

    def state_dict(self) -> Dict[str, np.ndarray]:
        return {
            "x_mean": self.x_mean,
            "x_std": self.x_std,
            "y_mean": self.y_mean,
            "y_std": self.y_std,
            "c_mean": self.c_mean,
            "c_std": self.c_std,
        }

    @classmethod
    def from_state_dict(cls, state: Dict[str, np.ndarray]) -> "TimeSeriesStandardizer":
        obj = cls()
        obj.x_mean = np.asarray(state["x_mean"], dtype=np.float32)
        obj.x_std = np.asarray(state["x_std"], dtype=np.float32)
        obj.y_mean = np.asarray(state["y_mean"], dtype=np.float32)
        obj.y_std = np.asarray(state["y_std"], dtype=np.float32)
        obj.c_mean = np.asarray(state["c_mean"], dtype=np.float32)
        obj.c_std = np.asarray(state["c_std"], dtype=np.float32)
        return obj


class DescriptorStandardizer:
    """Separately normalizes each of the four Oracle descriptor families using train stats only."""

    def __init__(self, eps: float = 1e-6) -> None:
        self.eps = eps
        self.means: Dict[str, np.ndarray] = {}
        self.stds: Dict[str, np.ndarray] = {}

    def fit(self, descriptors: Dict[str, np.ndarray]) -> "DescriptorStandardizer":
        for key, arr in descriptors.items():
            clean = np.nan_to_num(arr, nan=0.0, posinf=0.0, neginf=0.0)
            self.means[key] = clean.mean(axis=0).astype(np.float32)
            self.stds[key] = np.maximum(clean.std(axis=0), self.eps).astype(np.float32)
        return self

    def transform(self, descriptors: Dict[str, np.ndarray]) -> Dict[str, np.ndarray]:
        out: Dict[str, np.ndarray] = {}
        for key, arr in descriptors.items():
            clean = np.nan_to_num(arr, nan=0.0, posinf=0.0, neginf=0.0)
            norm = (clean - self.means[key][None, :]) / self.stds[key][None, :]
            out[key] = np.clip(norm, -10.0, 10.0).astype(np.float32)
        return out

    def state_dict(self) -> Dict[str, Dict[str, np.ndarray]]:
        return {"means": self.means, "stds": self.stds}

    @classmethod
    def from_state_dict(cls, state: Dict[str, Dict[str, np.ndarray]]) -> "DescriptorStandardizer":
        obj = cls()
        obj.means = {k: np.asarray(v, dtype=np.float32) for k, v in state["means"].items()}
        obj.stds = {k: np.asarray(v, dtype=np.float32) for k, v in state["stds"].items()}
        return obj
