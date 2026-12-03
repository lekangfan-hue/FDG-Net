"""Train-only standardization safe for constant condition dimensions in V2."""

from __future__ import annotations

from typing import Dict, Optional

import numpy as np


class V2Standardizer:
    """Fits mean/std strictly on Train split; preserves constant zero dimensions safely."""

    def __init__(self, eps: float = 1e-6) -> None:
        self.eps = eps
        self.x_mean: Optional[np.ndarray] = None
        self.x_std: Optional[np.ndarray] = None
        self.y_mean: Optional[np.ndarray] = None
        self.y_std: Optional[np.ndarray] = None
        self.c_mean: Optional[np.ndarray] = None
        self.c_std: Optional[np.ndarray] = None

    @staticmethod
    def _safe_std(raw_std: np.ndarray, eps: float) -> np.ndarray:
        # Constant features (e.g. C_2..C_q == 0) divide by 1.0 so (x - mean)/1.0 == 0.0 cleanly
        return np.where(raw_std < eps, 1.0, raw_std).astype(np.float32)

    def fit(
        self,
        history: np.ndarray,
        condition: np.ndarray,
        future: np.ndarray,
    ) -> "V2Standardizer":
        self.x_mean = history.mean(axis=(0, 1)).astype(np.float32)
        self.x_std = self._safe_std(history.std(axis=(0, 1)), self.eps)
        self.y_mean = future.mean(axis=(0, 1)).astype(np.float32)
        self.y_std = self._safe_std(future.std(axis=(0, 1)), self.eps)
        self.c_mean = condition.mean(axis=0).astype(np.float32)
        self.c_std = self._safe_std(condition.std(axis=0), self.eps)
        return self

    def transform_history(self, history: np.ndarray) -> np.ndarray:
        assert self.x_mean is not None and self.x_std is not None
        return ((history - self.x_mean[None, None, :]) / self.x_std[None, None, :]).astype(np.float32)

    def transform_condition(self, condition: np.ndarray) -> np.ndarray:
        assert self.c_mean is not None and self.c_std is not None
        return ((condition - self.c_mean[None, :]) / self.c_std[None, :]).astype(np.float32)

    def transform_future(self, future: np.ndarray) -> np.ndarray:
        assert self.y_mean is not None and self.y_std is not None
        return ((future - self.y_mean[None, None, :]) / self.y_std[None, None, :]).astype(np.float32)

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
    def from_state_dict(cls, state: Dict[str, np.ndarray]) -> "V2Standardizer":
        obj = cls()
        obj.x_mean = np.asarray(state["x_mean"], dtype=np.float32)
        obj.x_std = np.asarray(state["x_std"], dtype=np.float32)
        obj.y_mean = np.asarray(state["y_mean"], dtype=np.float32)
        obj.y_std = np.asarray(state["y_std"], dtype=np.float32)
        obj.c_mean = np.asarray(state["c_mean"], dtype=np.float32)
        obj.c_std = np.asarray(state["c_std"], dtype=np.float32)
        return obj
