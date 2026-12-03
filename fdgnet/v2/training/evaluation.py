"""V2 evaluation computing Global + Within-Condition geometry, MC-B Local W1, Descriptors, and Cluster Bootstrap."""

from __future__ import annotations

from typing import Any, Dict, Optional, Sequence

import numpy as np
import torch
import torch.nn as nn

from fdgnet.metrics.descriptor_metrics import compute_descriptor_metrics
from fdgnet.v2.data.grouped_dataset import V2SplitData, V2TorchDataset
from fdgnet.v2.metrics import (
    cluster_bootstrap_ci,
    compute_global_spearman,
    compute_within_condition_local_w1,
    compute_within_condition_precision_at_k,
    compute_within_condition_spearman,
)


@torch.no_grad()
def encode_v2_dataset(
    model: nn.Module,
    dataset: V2TorchDataset,
    device: torch.device,
    batch_size: int = 128,
) -> Dict[str, Any]:
    """Encode an entire V2TorchDataset via unified model.encode(history, condition, time_position)."""
    model.eval()
    n = len(dataset)
    embs = []
    desc_collect: Dict[str, list[np.ndarray]] = {}

    for start in range(0, n, batch_size):
        end = min(start + batch_size, n)
        h = dataset.history[start:end].to(device)
        c = dataset.condition[start:end].to(device)
        u = dataset.time_position[start:end].to(device)
        out = model.encode(h, c, u)
        embs.append(out["embedding"].detach().cpu().numpy())
        for k, v in out.get("descriptors", {}).items():
            desc_collect.setdefault(k, []).append(v.detach().cpu().numpy())

    embeddings = np.concatenate(embs, axis=0).astype(np.float32)
    descriptors = {k: np.concatenate(v, axis=0).astype(np.float32) for k, v in desc_collect.items()}
    return {"embedding": embeddings, "descriptors": descriptors}


def evaluate_v2_embeddings(
    embeddings: np.ndarray,
    split: V2SplitData,
    w1_scales: np.ndarray,
    pred_descriptors: Optional[Dict[str, np.ndarray]] = None,
    precision_ks: Sequence[int] = (1, 3, 5),
    local_w1_ks: Sequence[int] = (3, 5),
    compute_local_w1: bool = True,
    bootstrap_reps: int = 1000,
    confidence_level: float = 0.95,
    seed: int = 42,
) -> Dict[str, Any]:
    """Evaluate Global Spearman, Within-Condition Spearman, tie-aware P@K, MC-B Local W1, and Group Bootstrap."""
    metrics: Dict[str, Any] = {}
    per_group_records: Dict[str, Dict[int, float]] = {}

    # 1. Global Spearman
    g_sp = compute_global_spearman(embeddings, split.w1_matrix)
    metrics.update(g_sp)

    # 2. Within-Condition Spearman (strictly within Condition Groups; degenerate -> NaN + flag)
    wc_sp = compute_within_condition_spearman(embeddings, split.w1_matrix, split.group_id)
    metrics["within_c_spearman"] = wc_sp["within_c_spearman"]
    metrics["within_c_group_mean_spearman"] = wc_sp["within_c_group_mean_spearman"]
    metrics["within_c_degenerate"] = wc_sp["within_c_degenerate"]
    metrics["within_c_degenerate_reason"] = wc_sp["within_c_degenerate_reason"]
    per_group_records["within_c_spearman"] = wc_sp["per_group_spearman"]

    boot_sp = cluster_bootstrap_ci(
        wc_sp["per_group_spearman"],
        repetitions=bootstrap_reps,
        confidence_level=confidence_level,
        seed=seed,
    )
    metrics["within_c_spearman_ci_low"] = boot_sp["ci_low"]
    metrics["within_c_spearman_ci_high"] = boot_sp["ci_high"]

    # 3. Tie-aware Within-Condition Precision@K
    wc_pk = compute_within_condition_precision_at_k(
        embeddings, split.w1_matrix, split.group_id, k_values=precision_ks
    )
    for k in precision_ks:
        metrics[f"within_c_precision@{k}"] = wc_pk[f"within_c_precision@{k}"]
        metrics[f"within_c_precision@{k}_degenerate"] = wc_pk[f"within_c_precision@{k}_degenerate"]
        per_group_records[f"within_c_precision@{k}"] = wc_pk[f"within_c_precision@{k}_per_group"]
        b_pk = cluster_bootstrap_ci(
            wc_pk[f"within_c_precision@{k}_per_group"],
            repetitions=bootstrap_reps,
            confidence_level=confidence_level,
            seed=seed + int(k),
        )
        metrics[f"within_c_precision@{k}_ci_low"] = b_pk["ci_low"]
        metrics[f"within_c_precision@{k}_ci_high"] = b_pk["ci_high"]

    # 4. Independent MC-B Within-Condition Local W1@K
    if compute_local_w1:
        wc_w1 = compute_within_condition_local_w1(
            embeddings=embeddings,
            oracle_w1=split.w1_matrix,
            mc_futures_eval=split.mc_futures_eval,
            group_ids=split.group_id,
            scales=w1_scales,
            k_values=local_w1_ks,
            tie_seed=seed + 1000,
        )
        for k in local_w1_ks:
            metrics[f"within_c_local_w1@{k}"] = wc_w1[f"within_c_local_w1@{k}"]
            metrics[f"oracle_within_c_local_w1@{k}"] = wc_w1[f"oracle_within_c_local_w1@{k}"]
            metrics[f"within_c_local_w1@{k}_gap"] = wc_w1[f"within_c_local_w1@{k}_gap"]
            per_group_records[f"within_c_local_w1@{k}"] = wc_w1[f"within_c_local_w1@{k}_per_group"]
            per_group_records[f"oracle_within_c_local_w1@{k}"] = wc_w1[
                f"oracle_within_c_local_w1@{k}_per_group"
            ]
            b_w1 = cluster_bootstrap_ci(
                wc_w1[f"within_c_local_w1@{k}_per_group"],
                repetitions=bootstrap_reps,
                confidence_level=confidence_level,
                seed=seed + 100 + int(k),
            )
            metrics[f"within_c_local_w1@{k}_ci_low"] = b_w1["ci_low"]
            metrics[f"within_c_local_w1@{k}_ci_high"] = b_w1["ci_high"]

    # 5. Four Distribution Token Descriptor Errors
    if pred_descriptors:
        dm = compute_descriptor_metrics(pred_descriptors, split.descriptors_norm)
        metrics.update(dm)

    # Convert int keys in per_group_records to str for clean JSON serialization
    metrics["per_group"] = {
        m_key: {str(gid): float(val) for gid, val in g_map.items()}
        for m_key, g_map in per_group_records.items()
    }
    return metrics
