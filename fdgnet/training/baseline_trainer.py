"""Baseline trainers and evaluators: Baseline A (Raw Euclidean), B (MSE), and C (SSL)."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, Optional, Union

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

from fdgnet.data.dataset import FDGDataset
from fdgnet.models.mse_encoder import MSEEncoder
from fdgnet.models.ssl_encoder import SSLEncoder, augment_time_series, nt_xent_loss
from fdgnet.oracle.oracle_cache import OracleBundle
from fdgnet.training.checkpoint import load_checkpoint, save_checkpoint, save_json
from fdgnet.training.evaluator import evaluate_embeddings, evaluate_model
from fdgnet.training.trainer import resolve_device
from fdgnet.utils.config import save_config
from fdgnet.utils.logger import CSVLogger
from fdgnet.utils.seed import set_seed


def evaluate_raw_euclidean(
    bundle: OracleBundle,
    cfg: Dict[str, Any],
    run_dir: Union[str, Path],
) -> Dict[str, Any]:
    """Baseline A: Raw Euclidean distance on flattened standardized history windows (no training)."""
    run_path = Path(run_dir)
    run_path.mkdir(parents=True, exist_ok=True)
    save_config(cfg, run_path / "config.yaml")

    eval_cfg = cfg.get("evaluation", {})
    oracle_cfg = cfg.get("oracle", {})

    val_emb = bundle.validation.history_norm.reshape(bundle.validation.history_norm.shape[0], -1)
    test_emb = bundle.test.history_norm.reshape(bundle.test.history_norm.shape[0], -1)

    val_metrics = evaluate_embeddings(
        embeddings=val_emb,
        split=bundle.validation,
        w1_scales=bundle.w1_scales,
        top_k=eval_cfg.get("top_k", [5, 10, 20]),
        default_k=int(eval_cfg.get("default_k", 10)),
        w1_method=oracle_cfg.get("w1_method", "exact_lsa"),
        sinkhorn_reg=float(oracle_cfg.get("sinkhorn_reg", 0.05)),
        compute_local_w1=False,
        bootstrap_samples=int(eval_cfg.get("bootstrap_samples", 500)),
        confidence_level=float(eval_cfg.get("confidence_level", 0.95)),
    )
    test_metrics = evaluate_embeddings(
        embeddings=test_emb,
        split=bundle.test,
        w1_scales=bundle.w1_scales,
        top_k=eval_cfg.get("top_k", [5, 10, 20]),
        default_k=int(eval_cfg.get("default_k", 10)),
        w1_method=oracle_cfg.get("w1_method", "exact_lsa"),
        sinkhorn_reg=float(oracle_cfg.get("sinkhorn_reg", 0.05)),
        compute_local_w1=True,
        bootstrap_samples=int(eval_cfg.get("bootstrap_samples", 500)),
        confidence_level=float(eval_cfg.get("confidence_level", 0.95)),
    )

    summary = {
        "method": "raw_euclidean",
        "generator": cfg["data"]["generator"],
        "seed": int(cfg["training"].get("seed", 42)),
        "cache_key": bundle.cache_key,
        "validation": val_metrics,
        "test": test_metrics,
    }
    save_json(summary, run_path / "metrics.json")
    np.save(run_path / "test_embeddings.npy", test_emb.astype(np.float32))
    return summary


def train_mse_encoder(
    bundle: OracleBundle,
    cfg: Dict[str, Any],
    run_dir: Union[str, Path],
    seed: Optional[int] = None,
) -> Dict[str, Any]:
    """Baseline B: Train shared-backbone encoder strictly with forecasting MSE loss."""
    train_cfg = cfg["training"]
    data_cfg = cfg["data"]
    model_cfg = cfg["model"]

    run_seed = int(seed if seed is not None else train_cfg.get("seed", 42))
    set_seed(run_seed)

    run_path = Path(run_dir)
    run_path.mkdir(parents=True, exist_ok=True)
    save_config(cfg, run_path / "config.yaml")

    device = resolve_device(cfg.get("project", {}).get("device", "cuda"))
    model = MSEEncoder(
        num_variables=int(data_cfg["num_variables"]),
        history_length=int(data_cfg["history_length"]),
        prediction_length=int(data_cfg["prediction_length"]),
        condition_dim=int(data_cfg["condition_dim"]),
        hidden_dim=int(model_cfg.get("hidden_dim", 128)),
        num_heads=int(model_cfg.get("num_heads", 4)),
        num_layers=int(model_cfg.get("num_layers", 2)),
        patch_size=int(model_cfg.get("patch_size", 8)),
        patch_stride=int(model_cfg.get("patch_stride", 4)),
        dropout=float(model_cfg.get("dropout", 0.1)),
    ).to(device)

    train_ds = FDGDataset(
        bundle.train.history_norm,
        bundle.train.condition_norm,
        bundle.train.time_position,
        bundle.train.future_norm,
        bundle.train.descriptors_norm,
    )
    val_ds = FDGDataset(
        bundle.validation.history_norm,
        bundle.validation.condition_norm,
        bundle.validation.time_position,
        bundle.validation.future_norm,
        bundle.validation.descriptors_norm,
    )
    batch_size = int(train_cfg.get("batch_size", 64))
    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True)
    val_loader = DataLoader(val_ds, batch_size=batch_size * 2, shuffle=False)

    epochs = int(train_cfg.get("epochs", 80))
    grad_clip = float(train_cfg.get("grad_clip", 1.0))
    patience = int(train_cfg.get("early_stopping_patience", 15))

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=float(train_cfg.get("lr", 1e-3)),
        weight_decay=float(train_cfg.get("weight_decay", 1e-4)),
    )
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=max(epochs, 1), eta_min=float(train_cfg.get("min_lr", 1e-5))
    )

    csv_logger = CSVLogger(run_path / "train_history.csv")
    ckpt_path = run_path / "best_model.pt"

    best_val_loss = float("inf")
    best_epoch = 0
    no_improve = 0

    for epoch in range(1, epochs + 1):
        model.train()
        tr_losses = []
        for batch in train_loader:
            h = batch["history"].to(device)
            c = batch["condition"].to(device)
            u = batch["time_position"].to(device)
            y = batch["future"].to(device)

            optimizer.zero_grad(set_to_none=True)
            out = model(h, c, u)
            loss = F.mse_loss(out["prediction"], y)
            loss.backward()
            if grad_clip > 0:
                torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
            optimizer.step()
            tr_losses.append(float(loss.item()))
        scheduler.step()

        model.eval()
        va_losses = []
        with torch.no_grad():
            for batch in val_loader:
                h = batch["history"].to(device)
                c = batch["condition"].to(device)
                u = batch["time_position"].to(device)
                y = batch["future"].to(device)
                out = model(h, c, u)
                va_losses.append(float(F.mse_loss(out["prediction"], y).item()))

        tr_m = float(np.mean(tr_losses))
        va_m = float(np.mean(va_losses))
        csv_logger.log(
            {
                "epoch": epoch,
                "lr": float(optimizer.param_groups[0]["lr"]),
                "train_mse_loss": tr_m,
                "val_mse_loss": va_m,
            }
        )

        # Strictly early-stop on MSE validation loss (zero Oracle leakage into Baseline B)
        if va_m < best_val_loss:
            best_val_loss = va_m
            best_epoch = epoch
            no_improve = 0
            save_checkpoint(ckpt_path, model, cfg, epoch, -va_m)
        else:
            no_improve += 1
            if no_improve >= patience:
                break

    if ckpt_path.exists():
        load_checkpoint(ckpt_path, model, device=device)

    val_res = evaluate_model(model, bundle.validation, bundle.w1_scales, device, cfg, compute_local_w1=False)
    test_res = evaluate_model(model, bundle.test, bundle.w1_scales, device, cfg, compute_local_w1=True)

    summary = {
        "method": "mse_encoder",
        "generator": cfg["data"]["generator"],
        "seed": run_seed,
        "best_epoch": best_epoch,
        "best_val_mse": best_val_loss,
        "cache_key": bundle.cache_key,
        "checkpoint": str(ckpt_path),
        "validation": val_res["metrics"],
        "test": test_res["metrics"],
    }
    save_json(summary, run_path / "metrics.json")
    np.save(run_path / "test_embeddings.npy", test_res["encoded"]["embedding"])
    return summary


def train_ssl_encoder(
    bundle: OracleBundle,
    cfg: Dict[str, Any],
    run_dir: Union[str, Path],
    seed: Optional[int] = None,
) -> Dict[str, Any]:
    """Baseline C: Train shared-backbone encoder with order-preserving augmentations + NT-Xent."""
    train_cfg = cfg["training"]
    data_cfg = cfg["data"]
    model_cfg = cfg["model"]

    run_seed = int(seed if seed is not None else train_cfg.get("seed", 42))
    set_seed(run_seed)

    run_path = Path(run_dir)
    run_path.mkdir(parents=True, exist_ok=True)
    save_config(cfg, run_path / "config.yaml")

    device = resolve_device(cfg.get("project", {}).get("device", "cuda"))
    model = SSLEncoder(
        num_variables=int(data_cfg["num_variables"]),
        history_length=int(data_cfg["history_length"]),
        condition_dim=int(data_cfg["condition_dim"]),
        hidden_dim=int(model_cfg.get("hidden_dim", 128)),
        projection_dim=int(model_cfg.get("projection_dim", 128)),
        num_heads=int(model_cfg.get("num_heads", 4)),
        num_layers=int(model_cfg.get("num_layers", 2)),
        patch_size=int(model_cfg.get("patch_size", 8)),
        patch_stride=int(model_cfg.get("patch_stride", 4)),
        dropout=float(model_cfg.get("dropout", 0.1)),
    ).to(device)

    train_ds = FDGDataset(
        bundle.train.history_norm,
        bundle.train.condition_norm,
        bundle.train.time_position,
        bundle.train.future_norm,
        bundle.train.descriptors_norm,
    )
    val_ds = FDGDataset(
        bundle.validation.history_norm,
        bundle.validation.condition_norm,
        bundle.validation.time_position,
        bundle.validation.future_norm,
        bundle.validation.descriptors_norm,
    )
    batch_size = int(train_cfg.get("batch_size", 64))
    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True, drop_last=len(train_ds) > batch_size)
    val_loader = DataLoader(val_ds, batch_size=batch_size, shuffle=False)

    epochs = int(train_cfg.get("epochs", 80))
    grad_clip = float(train_cfg.get("grad_clip", 1.0))
    patience = int(train_cfg.get("early_stopping_patience", 15))
    temperature = float(train_cfg.get("ssl_temperature", 0.2))

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=float(train_cfg.get("lr", 1e-3)),
        weight_decay=float(train_cfg.get("weight_decay", 1e-4)),
    )
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=max(epochs, 1), eta_min=float(train_cfg.get("min_lr", 1e-5))
    )

    csv_logger = CSVLogger(run_path / "train_history.csv")
    ckpt_path = run_path / "best_model.pt"

    best_val_loss = float("inf")
    best_epoch = 0
    no_improve = 0

    for epoch in range(1, epochs + 1):
        model.train()
        tr_losses = []
        for batch in train_loader:
            h = batch["history"].to(device)
            c = batch["condition"].to(device)
            u = batch["time_position"].to(device)
            if h.size(0) < 2:
                continue

            h1, c1 = augment_time_series(h, c)
            h2, c2 = augment_time_series(h, c)

            optimizer.zero_grad(set_to_none=True)
            z1 = model(h1, c1, u)["projection"]
            z2 = model(h2, c2, u)["projection"]
            loss = nt_xent_loss(z1, z2, temperature=temperature)
            loss.backward()
            if grad_clip > 0:
                torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
            optimizer.step()
            tr_losses.append(float(loss.item()))
        scheduler.step()

        model.eval()
        va_losses = []
        with torch.no_grad():
            for batch in val_loader:
                h = batch["history"].to(device)
                c = batch["condition"].to(device)
                u = batch["time_position"].to(device)
                if h.size(0) < 2:
                    continue
                h1, c1 = augment_time_series(h, c)
                h2, c2 = augment_time_series(h, c)
                z1 = model(h1, c1, u)["projection"]
                z2 = model(h2, c2, u)["projection"]
                va_losses.append(float(nt_xent_loss(z1, z2, temperature=temperature).item()))

        tr_m = float(np.mean(tr_losses)) if tr_losses else 0.0
        va_m = float(np.mean(va_losses)) if va_losses else 0.0
        csv_logger.log(
            {
                "epoch": epoch,
                "lr": float(optimizer.param_groups[0]["lr"]),
                "train_ssl_loss": tr_m,
                "val_ssl_loss": va_m,
            }
        )

        # Strictly early-stop on NT-Xent validation loss (zero Oracle leakage into Baseline C)
        if va_m < best_val_loss:
            best_val_loss = va_m
            best_epoch = epoch
            no_improve = 0
            save_checkpoint(ckpt_path, model, cfg, epoch, -va_m)
        else:
            no_improve += 1
            if no_improve >= patience:
                break

    if ckpt_path.exists():
        load_checkpoint(ckpt_path, model, device=device)

    val_res = evaluate_model(model, bundle.validation, bundle.w1_scales, device, cfg, compute_local_w1=False)
    test_res = evaluate_model(model, bundle.test, bundle.w1_scales, device, cfg, compute_local_w1=True)

    summary = {
        "method": "ssl_encoder",
        "generator": cfg["data"]["generator"],
        "seed": run_seed,
        "best_epoch": best_epoch,
        "best_val_ssl_loss": best_val_loss,
        "cache_key": bundle.cache_key,
        "checkpoint": str(ckpt_path),
        "validation": val_res["metrics"],
        "test": test_res["metrics"],
    }
    save_json(summary, run_path / "metrics.json")
    np.save(run_path / "test_embeddings.npy", test_res["encoded"]["embedding"])
    return summary
