"""Per-token descriptor prediction error metrics (MAE, RMSE, R^2)."""

from __future__ import annotations

from typing import Dict

import numpy as np


def compute_descriptor_metrics(
    pred_descriptors: Dict[str, np.ndarray],
    target_descriptors: Dict[str, np.ndarray],
) -> Dict[str, float]:
    """Evaluate Location, Temporal, Coupling, and Tail-Mode descriptor prediction accuracy."""
    metrics: Dict[str, float] = {}
    maes = []
    for name in ("location", "temporal", "coupling", "tail_mode"):
        if name not in pred_descriptors or name not in target_descriptors:
            continue
        pred = np.asarray(pred_descriptors[name], dtype=np.float64)
        targ = np.asarray(target_descriptors[name], dtype=np.float64)
        err = pred - targ
        mae = float(np.mean(np.abs(err)))
        rmse = float(np.sqrt(np.mean(err * err)))
        ss_res = float(np.sum(err * err))
        ss_tot = float(np.sum((targ - targ.mean(axis=0, keepdims=True)) ** 2))
        r2 = 1.0 - ss_res / max(ss_tot, 1e-8)

        metrics[f"desc_{name}_mae"] = mae
        metrics[f"desc_{name}_rmse"] = rmse
        metrics[f"desc_{name}_r2"] = float(r2)
        maes.append(mae)

    metrics["desc_overall_mae"] = float(np.mean(maes)) if maes else float("nan")
    return metrics
