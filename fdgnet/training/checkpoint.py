"""Checkpoint saving and loading for models, configs, and training history."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, Union

import torch
import torch.nn as nn


def save_checkpoint(
    path: Union[str, Path],
    model: nn.Module,
    cfg: Dict[str, Any],
    epoch: int,
    best_metric: float,
    extra: Dict[str, Any] | None = None,
) -> Path:
    """Persist model state_dict and training metadata."""
    out_path = Path(path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "epoch": int(epoch),
        "best_metric": float(best_metric),
        "model_state_dict": model.state_dict(),
        "config": cfg,
        "extra": extra or {},
    }
    torch.save(payload, out_path)
    return out_path


def load_checkpoint(
    path: Union[str, Path],
    model: nn.Module,
    device: Union[str, torch.device] = "cpu",
) -> Dict[str, Any]:
    """Load saved weights into model and return checkpoint metadata."""
    ckpt = torch.load(path, map_location=device, weights_only=False)
    model.load_state_dict(ckpt["model_state_dict"])
    return ckpt


def save_json(data: Dict[str, Any], path: Union[str, Path]) -> Path:
    """Write JSON report/metrics cleanly."""
    out_path = Path(path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(data, f, indent=2, default=str)
    return out_path
