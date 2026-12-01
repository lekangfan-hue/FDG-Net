"""FDAR Trainer for DGCE with AdamW, Cosine LR, Gradient Clipping, Early Stopping, and CSV logging."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, Optional, Union

import numpy as np
import torch
from torch.utils.data import DataLoader

from fdgnet.data.dataset import FDGDataset
from fdgnet.losses.fdar_loss import FDARLoss
from fdgnet.models.dgce import DGCE
from fdgnet.oracle.oracle_cache import OracleBundle
from fdgnet.training.checkpoint import load_checkpoint, save_checkpoint, save_json
from fdgnet.training.evaluator import evaluate_model
from fdgnet.utils.config import save_config
from fdgnet.utils.logger import CSVLogger
from fdgnet.utils.seed import set_seed


def resolve_device(device_str: str = "cuda") -> torch.device:
    if device_str.startswith("cuda") and torch.cuda.is_available():
        return torch.device(device_str)
    return torch.device("cpu")


def build_dgce_from_bundle(bundle: OracleBundle, cfg: Dict[str, Any]) -> DGCE:
    data_cfg = cfg["data"]
    model_cfg = cfg["model"]
    desc_dims = {k: int(v.shape[1]) for k, v in bundle.train.descriptors_norm.items()}
    return DGCE(
        num_variables=int(data_cfg["num_variables"]),
        history_length=int(data_cfg["history_length"]),
        condition_dim=int(data_cfg["condition_dim"]),
        descriptor_dims=desc_dims,
        hidden_dim=int(model_cfg.get("hidden_dim", 128)),
        num_heads=int(model_cfg.get("num_heads", 4)),
        num_layers=int(model_cfg.get("num_layers", 2)),
        patch_size=int(model_cfg.get("patch_size", 8)),
        patch_stride=int(model_cfg.get("patch_stride", 4)),
        dropout=float(model_cfg.get("dropout", 0.1)),
        active_tokens=model_cfg.get(
            "active_tokens", ["location", "temporal", "coupling", "tail_mode"]
        ),
    )


def train_fdar_dgce(
    bundle: OracleBundle,
    cfg: Dict[str, Any],
    run_dir: Union[str, Path],
    seed: Optional[int] = None,
) -> Dict[str, Any]:
    """Train DGCE using FDAR loss and evaluate best checkpoint on validation and test splits."""
    train_cfg = cfg["training"]
    loss_cfg = cfg["loss"]
    eval_cfg = cfg.get("evaluation", {})
    default_k = int(eval_cfg.get("default_k", 10))

    run_seed = int(seed if seed is not None else train_cfg.get("seed", 42))
    set_seed(run_seed)

    run_path = Path(run_dir)
    run_path.mkdir(parents=True, exist_ok=True)
    save_config(cfg, run_path / "config.yaml")

    device = resolve_device(cfg.get("project", {}).get("device", "cuda"))
    model = build_dgce_from_bundle(bundle, cfg).to(device)

    criterion = FDARLoss(
        lambda_token=float(loss_cfg.get("lambda_token", 1.0)),
        lambda_rank=float(loss_cfg.get("lambda_rank", 1.0)),
        lambda_dist=float(loss_cfg.get("lambda_dist", 0.2)),
        token_weights=loss_cfg.get("token_weight"),
        ranking_margin=float(loss_cfg.get("ranking_margin", 0.15)),
        ranking_min_gap=float(loss_cfg.get("ranking_min_gap", 0.10)),
        ranking_triplets_per_batch=int(loss_cfg.get("ranking_triplets_per_batch", 256)),
        huber_delta=float(loss_cfg.get("huber_delta", 1.0)),
    )

    train_ds = FDGDataset(
        history=bundle.train.history_norm,
        condition=bundle.train.condition_norm,
        time_position=bundle.train.time_position,
        future=bundle.train.future_norm,
        descriptors=bundle.train.descriptors_norm,
    )
    val_ds = FDGDataset(
        history=bundle.validation.history_norm,
        condition=bundle.validation.condition_norm,
        time_position=bundle.validation.time_position,
        future=bundle.validation.future_norm,
        descriptors=bundle.validation.descriptors_norm,
    )

    batch_size = int(train_cfg.get("batch_size", 64))
    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True, drop_last=False)
    val_loader = DataLoader(val_ds, batch_size=batch_size * 2, shuffle=False, drop_last=False)

    # Normalized Oracle W1 tensors (scaled strictly by training median W1)
    norm_factor = max(float(bundle.w1_norm_factor), 1e-4)
    train_w1_norm = torch.as_tensor(
        bundle.train.w1_matrix / norm_factor, dtype=torch.float32, device=device
    )
    val_w1_norm = torch.as_tensor(
        bundle.validation.w1_matrix / norm_factor, dtype=torch.float32, device=device
    )

    epochs = int(train_cfg.get("epochs", 80))
    lr = float(train_cfg.get("lr", 1e-3))
    weight_decay = float(train_cfg.get("weight_decay", 1e-4))
    grad_clip = float(train_cfg.get("grad_clip", 1.0))
    patience = int(train_cfg.get("early_stopping_patience", 15))
    eval_every = max(int(train_cfg.get("eval_every", 2)), 1)

    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=max(epochs, 1), eta_min=float(train_cfg.get("min_lr", 1e-5))
    )

    csv_logger = CSVLogger(run_path / "train_history.csv")
    ckpt_path = run_path / "best_model.pt"

    best_score = -np.inf
    best_epoch = 0
    epochs_no_improve = 0
    history_records = []

    for epoch in range(1, epochs + 1):
        model.train()
        tr_tot, tr_tok, tr_rnk, tr_dst = [], [], [], []

        for batch in train_loader:
            idx = batch["index"].to(device)
            h = batch["history"].to(device)
            c = batch["condition"].to(device)
            u = batch["time_position"].to(device)
            descs = {k: v.to(device) for k, v in batch["descriptors"].items()}
            w1_sub = train_w1_norm[idx][:, idx]

            optimizer.zero_grad(set_to_none=True)
            out = model.encode(h, c, u)
            losses = criterion(out, descs, w1_sub)
            losses["total_loss"].backward()
            if grad_clip > 0:
                torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
            optimizer.step()

            tr_tot.append(float(losses["total_loss"].item()))
            tr_tok.append(float(losses["token_loss"].item()))
            tr_rnk.append(float(losses["ranking_loss"].item()))
            tr_dst.append(float(losses["distance_loss"].item()))

        scheduler.step()

        # Validation loss computation
        model.eval()
        va_tot, va_tok, va_rnk, va_dst = [], [], [], []
        with torch.no_grad():
            for batch in val_loader:
                idx = batch["index"].to(device)
                h = batch["history"].to(device)
                c = batch["condition"].to(device)
                u = batch["time_position"].to(device)
                descs = {k: v.to(device) for k, v in batch["descriptors"].items()}
                w1_sub = val_w1_norm[idx][:, idx]
                out = model.encode(h, c, u)
                losses = criterion(out, descs, w1_sub)
                va_tot.append(float(losses["total_loss"].item()))
                va_tok.append(float(losses["token_loss"].item()))
                va_rnk.append(float(losses["ranking_loss"].item()))
                va_dst.append(float(losses["distance_loss"].item()))

        row: Dict[str, Any] = {
            "epoch": epoch,
            "lr": float(optimizer.param_groups[0]["lr"]),
            "train_total_loss": float(np.mean(tr_tot)),
            "train_token_loss": float(np.mean(tr_tok)),
            "train_ranking_loss": float(np.mean(tr_rnk)),
            "train_distance_loss": float(np.mean(tr_dst)),
            "val_total_loss": float(np.mean(va_tot)),
            "val_token_loss": float(np.mean(va_tok)),
            "val_ranking_loss": float(np.mean(va_rnk)),
            "val_distance_loss": float(np.mean(va_dst)),
        }

        if epoch % eval_every == 0 or epoch == epochs or epoch == 1:
            tr_eval = evaluate_model(
                model,
                bundle.train,
                bundle.w1_scales,
                device,
                cfg,
                compute_local_w1=False,
            )["metrics"]
            va_eval = evaluate_model(
                model,
                bundle.validation,
                bundle.w1_scales,
                device,
                cfg,
                compute_local_w1=True,
                max_local_w1_queries=min(16, bundle.validation.history_norm.shape[0]),
            )["metrics"]

            row["train_spearman"] = float(tr_eval["spearman"])
            row["val_spearman"] = float(va_eval["spearman"])
            row[f"val_precision@{default_k}"] = float(va_eval[f"precision@{default_k}"])
            row[f"val_local_w1@{default_k}"] = float(va_eval[f"local_w1@{default_k}"])
            row["val_desc_overall_mae"] = float(va_eval.get("desc_overall_mae", float("nan")))

            # Validation selection criterion (strictly validation-only, never test)
            val_score = float(va_eval["spearman"]) - 0.05 * float(np.mean(va_tot))
            if val_score > best_score:
                best_score = val_score
                best_epoch = epoch
                epochs_no_improve = 0
                save_checkpoint(
                    ckpt_path,
                    model=model,
                    cfg=cfg,
                    epoch=epoch,
                    best_metric=best_score,
                    extra={"val_spearman": float(va_eval["spearman"])},
                )
            else:
                epochs_no_improve += eval_every
        else:
            row["train_spearman"] = float("nan")
            row["val_spearman"] = float("nan")
            row[f"val_precision@{default_k}"] = float("nan")
            row[f"val_local_w1@{default_k}"] = float("nan")
            row["val_desc_overall_mae"] = float("nan")

        csv_logger.log(row)
        history_records.append(row)

        if epochs_no_improve >= patience:
            break

    # Load best checkpoint and run full validation + test evaluation
    if ckpt_path.exists():
        load_checkpoint(ckpt_path, model, device=device)

    val_res = evaluate_model(
        model,
        bundle.validation,
        bundle.w1_scales,
        device,
        cfg,
        compute_local_w1=True,
        max_local_w1_queries=None,
    )
    test_res = evaluate_model(
        model,
        bundle.test,
        bundle.w1_scales,
        device,
        cfg,
        compute_local_w1=True,
        max_local_w1_queries=None,
    )

    summary = {
        "method": "fdar_dgce",
        "generator": cfg["data"]["generator"],
        "seed": run_seed,
        "best_epoch": best_epoch,
        "best_val_score": float(best_score),
        "cache_key": bundle.cache_key,
        "checkpoint": str(ckpt_path),
        "validation": val_res["metrics"],
        "test": test_res["metrics"],
    }
    save_json(summary, run_path / "metrics.json")
    np.save(run_path / "test_embeddings.npy", test_res["encoded"]["embedding"])
    return summary
