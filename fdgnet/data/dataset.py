"""PyTorch Dataset wrapper for FDG-Net contexts, Oracle descriptors, and anchor indices."""

from __future__ import annotations

from typing import Dict

import numpy as np
import torch
from torch.utils.data import Dataset


class FDGDataset(Dataset):
    """Dataset yielding standardized (history, condition, time_position, future, descriptors, idx)."""

    def __init__(
        self,
        history: np.ndarray,
        condition: np.ndarray,
        time_position: np.ndarray,
        future: np.ndarray,
        descriptors: Dict[str, np.ndarray],
    ) -> None:
        self.history = torch.as_tensor(history, dtype=torch.float32)
        self.condition = torch.as_tensor(condition, dtype=torch.float32)
        self.time_position = torch.as_tensor(time_position, dtype=torch.float32)
        self.future = torch.as_tensor(future, dtype=torch.float32)
        self.descriptors = {
            k: torch.as_tensor(v, dtype=torch.float32) for k, v in descriptors.items()
        }
        self.n_samples = self.history.shape[0]

    def __len__(self) -> int:
        return self.n_samples

    def __getitem__(self, idx: int) -> Dict[str, object]:
        return {
            "index": idx,
            "history": self.history[idx],
            "condition": self.condition[idx],
            "time_position": self.time_position[idx],
            "future": self.future[idx],
            "descriptors": {k: v[idx] for k, v in self.descriptors.items()},
        }
