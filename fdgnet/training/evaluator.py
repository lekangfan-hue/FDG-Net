"""Unified model encoder extraction and geometry/descriptor evaluation."""

from __future__ import annotations

from typing import Any, Dict, Optional, Sequence

import numpy as np
import torch
import torch.nn as nn

from fdgnet.metrics import (
    compute_descriptor_metrics,
    compute_local_w1_at_k,
    compute_precision_at_k,
    compute_spearman_geometry,
    paired_bootstrap_ci,
)
from fdgnet.oracle.oracle_cache import OracleSplitData


@torch.no_grad()
def encode_split(
    model: nn.Module,
    split: OracleSplitData,
    device: torch.device,
    batch_size: int = 128,
) -> Dict[str, Any]:
    """Run unified model.encode(history, condition, time_position) across a full split."""
    model.eval()
    n = split.history_norm.shape[0]
    embs = []
    tokens_list = []
    desc_collect: Dict[str, list[np.ndarray]] = {}

    for start in range(0, n, batch_size):
        end = min(start + batch_size, n)
        h = torch.as_tensor(split.history_norm[start:end], dtype=torch.float32, device=device)
        c = torch.as_tensor(split.condition_norm[start:end], dtype=torch.float32, device=device)
        u = torch.as_tensor(split.time_position[start:end], dtype=torch.float32, device=device)
        out = model.encode(h, c, u)
        embs.append(out["embedding"].detach().cpu().numpy())
        if "tokens" in out and out["tokens"] is not None:
            tokens_list.append(out["tokens"].detach().cpu().numpy())
        for k, v in out.get("descriptors", {}).items():
            desc_collect.setdefault(k, []).append(v.detach().cpu().numpy())

    embeddings = np.concatenate(embs, axis=0).astype(np.float32)
    tokens = np.concatenate(tokens_list, axis=0).astype(np.float32) if tokens_list else None
    descriptors = {k: np.concatenate(v, axis=0).astype(np.float32) for k, v in desc_collect.items()}
    return {
        "embedding": embeddings,
        "tokens": tokens,
        "descriptors": descriptors,
    }


def evaluate_embeddings(
    embeddings: np.ndarray,
    split: OracleSplitData,
    w1_scales: np.ndarray,
    pred_descriptors: Optional[Dict[str, np.ndarray]] = None,
    top_k: Sequence[int] = (5, 10, 20),
    default_k: int = 10,
    w1_method: str = "exact_lsa",
    sinkhorn_reg: float = 0.05,
    compute_local_w1: bool = True,
    max_local_w1_queries: Optional[int] = None,
    bootstrap_samples: int = 500,
    confidence_level: float = 0.95,
) -> Dict[str, Any]:
    """Compute Spearman, Precision@K, Local W1@K, descriptor errors, and bootstrap CIs."""
    metrics: Dict[str, Any] = {}

    # 1. Spearman rank correlation
    sp = compute_spearman_geometry(embeddings, split.w1_matrix)
    metrics.update(sp)

    # 2. Precision@K
    pk = compute_precision_at_k(embeddings, split.w1_matrix, k_values=top_k)
    for k in top_k:
        metrics[f"precision@{k}"] = float(pk[f"precision@{k}"])
    if f"precision@{default_k}_per_anchor" in pk:
        mean_pk, low_pk, high_pk = paired_bootstrap_ci(
            pk[f"precision@{default_k}_per_anchor"],
            n_bootstrap=bootstrap_samples,
            confidence_level=confidence_level,
        )
        metrics[f"precision@{default_k}_ci_low"] = low_pk
        metrics[f"precision@{default_k}_ci_high"] = high_pk

    # 3. Local W1@K
    if compute_local_w1:
        lw1 = compute_local_w1_at_k(
            embeddings=embeddings,
            oracle_w1_matrix=split.w1_matrix,
            mc_futures=split.mc_futures_w1,
            scales=w1_scales,
            k=default_k,
            w1_method=w1_method,
            sinkhorn_reg=sinkhorn_reg,
            max_queries=max_local_w1_queries,
        )
        metrics[f"local_w1@{default_k}"] = float(lw1[f"local_w1@{default_k}"])
        metrics[f"local_w1@{default_k}_std"] = float(lw1[f"local_w1@{default_k}_std"])
        metrics[f"oracle_local_w1@{default_k}"] = float(lw1[f"oracle_local_w1@{default_k}"])
        metrics[f"local_w1@{default_k}_gap"] = float(lw1[f"local_w1@{default_k}_gap"])
        _, low_w1, high_w1 = paired_bootstrap_ci(
            lw1[f"local_w1@{default_k}_per_anchor"],
            n_bootstrap=bootstrap_samples,
            confidence_level=confidence_level,
        )
        metrics[f"local_w1@{default_k}_ci_low"] = low_w1
        metrics[f"local_w1@{default_k}_ci_high"] = high_w1

    # 4. Token Descriptor Error
    if pred_descriptors:
        dm = compute_descriptor_metrics(pred_descriptors, split.descriptors_norm)
        metrics.update(dm)

    return metrics


def evaluate_model(
    model: nn.Module,
    split: OracleSplitData,
    w1_scales: np.ndarray,
    device: torch.device,
    cfg: Dict[str, Any],
    compute_local_w1: bool = True,
    max_local_w1_queries: Optional[int] = None,
) -> Dict[str, Any]:
    """End-to-end model evaluation on an OracleSplitData split."""
    eval_cfg = cfg.get("evaluation", {})
    oracle_cfg = cfg.get("oracle", {})
    encoded = encode_split(
        model, split, device=device, batch_size=int(cfg["training"].get("batch_size", 64)) * 2
    )
    metrics = evaluate_embeddings(
        embeddings=encoded["embedding"],
        split=split,
        w1_scales=w1_scales,
        pred_descriptors=encoded["descriptors"],
        top_k=eval_cfg.get("top_k", [5, 10, 20]),
        default_k=int(eval_cfg.get("default_k", 10)),
        w1_method=oracle_cfg.get("w1_method", "exact_lsa"),
        sinkhorn_reg=float(oracle_cfg.get("sinkhorn_reg", 0.05)),
        compute_local_w1=compute_local_w1,
        max_local_w1_queries=max_local_w1_queries,
        bootstrap_samples=int(eval_cfg.get("bootstrap_samples", 500)),
        confidence_level=float(eval_cfg.get("confidence_level", 0.95)),
    )
    return {"metrics": metrics, "encoded": encoded}
