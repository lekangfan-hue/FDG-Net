"""V2 Trainer reusing V1 DGCE, FDARLoss, MSEEncoder, and SSLEncoder without modifying V1 behavior."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, Union

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

from fdgnet.losses.fdar_loss import FDARLoss
from fdgnet.models.dgce import DGCE
from fdgnet.models.mse_encoder import MSEEncoder
from fdgnet.models.ssl_encoder import SSLEncoder, augment_time_series, nt_xent_loss
from fdgnet.training.checkpoint import load_checkpoint, save_checkpoint, save_json
from fdgnet.training.trainer import resolve_device
from fdgnet.utils.config import save_config
from fdgnet.utils.logger import CSVLogger
from fdgnet.utils.seed import set_seed
from fdgnet.v2.data.grouped_dataset import V2GroupedBundle, V2TorchDataset
from fdgnet.v2.training.evaluation import encode_v2_dataset, evaluate_v2_embeddings


def _build_ablation_datasets(
    bundle: V2GroupedBundle,
    ablation: str,
    seed: int,
) -> tuple[V2TorchDataset, V2TorchDataset, V2TorchDataset]:
    """Apply input ablation with distinct deterministic seeds per split (never modifies Oracle labels)."""
    tr_ds = V2TorchDataset(bundle.train, ablation=ablation, ablation_seed=seed + 11)
    va_ds = V2TorchDataset(bundle.validation, ablation=ablation, ablation_seed=seed + 22)
    te_ds = V2TorchDataset(bundle.test, ablation=ablation, ablation_seed=seed + 33)
    return tr_ds, va_ds, te_ds


def _eval_kwargs(cfg: Dict[str, Any], seed: int) -> Dict[str, Any]:
    ev = cfg.get("evaluation", {})
    boot = cfg.get("bootstrap", {})
    return {
        "precision_ks": ev.get("precision_ks", [1, 3, 5]),
        "local_w1_ks": ev.get("local_w1_ks", [3, 5]),
        "bootstrap_reps": int(boot.get("repetitions", 1000)),
        "confidence_level": float(boot.get("confidence_level", 0.95)),
        "seed": seed,
    }


def evaluate_v2_raw_euclidean(
    bundle: V2GroupedBundle,
    cfg: Dict[str, Any],
    ablation: str,
    seed: int,
    run_dir: Union[str, Path],
) -> Dict[str, Any]:
    """Non-trained Baseline A (Raw Euclidean on ablated standardized history windows)."""
    run_path = Path(run_dir)
    run_path.mkdir(parents=True, exist_ok=True)
    save_config(cfg, run_path / "config.yaml")

    _, va_ds, te_ds = _build_ablation_datasets(bundle, ablation, seed)
    va_emb = va_ds.history_np.reshape(len(va_ds), -1).astype(np.float32)
    te_emb = te_ds.history_np.reshape(len(te_ds), -1).astype(np.float32)

    ek = _eval_kwargs(cfg, seed)
    val_metrics = evaluate_v2_embeddings(
        va_emb, bundle.validation, bundle.w1_scales, compute_local_w1=False, **ek
    )
    test_metrics = evaluate_v2_embeddings(
        te_emb, bundle.test, bundle.w1_scales, compute_local_w1=True, **ek
    )

    summary = {
        "method": "raw_euclidean",
        "mechanism": bundle.spec.mechanism,
        "dependency_mode": bundle.spec.dependency_mode,
        "ablation": ablation,
        "seed": int(seed),
        "cache_key": bundle.cache_key,
        "validation": val_metrics,
        "test": test_metrics,
    }
    save_json(summary, run_path / "metrics.json")
    np.save(run_path / "test_embeddings.npy", te_emb)
    return summary


def train_v2_fdar_dgce(
    bundle: V2GroupedBundle,
    cfg: Dict[str, Any],
    ablation: str,
    seed: int,
    run_dir: Union[str, Path],
) -> Dict[str, Any]:
    """Train V1 DGCE with V1 FDARLoss on V2 grouped dataset under the requested input ablation."""
    set_seed(int(seed))
    run_path = Path(run_dir)
    run_path.mkdir(parents=True, exist_ok=True)
    save_config(cfg, run_path / "config.yaml")

    device = resolve_device(cfg.get("project", {}).get("device", "cuda"))
    model_cfg = cfg["model"]
    loss_cfg = cfg["loss"]
    train_cfg = cfg["training"]

    desc_dims = {k: int(v.shape[1]) for k, v in bundle.train.descriptors_norm.items()}
    model = DGCE(
        num_variables=bundle.spec.num_variables,
        history_length=bundle.spec.history_length,
        condition_dim=bundle.spec.condition_dim,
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
    ).to(device)

    # Reuse V1 FDARLoss with exact V1 weights (no manual retuning)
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

    tr_ds, va_ds, te_ds = _build_ablation_datasets(bundle, ablation, seed)
    batch_size = int(train_cfg.get("batch_size", 64))
    tr_loader = DataLoader(tr_ds, batch_size=batch_size, shuffle=True, drop_last=False)
    va_loader = DataLoader(va_ds, batch_size=batch_size * 2, shuffle=False, drop_last=False)

    # Train-only W1 normalization factor
    norm_factor = max(float(bundle.w1_norm_factor), 1e-4)
    tr_w1_norm = torch.as_tensor(bundle.train.w1_matrix / norm_factor, dtype=torch.float32, device=device)
    va_w1_norm = torch.as_tensor(
        bundle.validation.w1_matrix / norm_factor, dtype=torch.float32, device=device
    )

    epochs = int(train_cfg.get("epochs", 40))
    grad_clip = float(train_cfg.get("grad_clip", 1.0))
    patience = int(train_cfg.get("early_stopping_patience", 8))
    eval_every = max(int(train_cfg.get("eval_every", 2)), 1)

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
        tr_tot, tr_tok, tr_rnk, tr_dst = [], [], [], []
        for batch in tr_loader:
            idx = batch["index"].to(device)
            h = batch["history"].to(device)
            c = batch["condition"].to(device)
            u = batch["time_position"].to(device)
            descs = {k: v.to(device) for k, v in batch["descriptors"].items()}
            w1_sub = tr_w1_norm[idx][:, idx]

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

        model.eval()
        va_tot, va_tok, va_rnk, va_dst = [], [], [], []
        with torch.no_grad():
            for batch in va_loader:
                idx = batch["index"].to(device)
                h = batch["history"].to(device)
                c = batch["condition"].to(device)
                u = batch["time_position"].to(device)
                descs = {k: v.to(device) for k, v in batch["descriptors"].items()}
                w1_sub = va_w1_norm[idx][:, idx]
                out = model.encode(h, c, u)
                losses = criterion(out, descs, w1_sub)
                va_tot.append(float(losses["total_loss"].item()))
                va_tok.append(float(losses["token_loss"].item()))
                va_rnk.append(float(losses["ranking_loss"].item()))
                va_dst.append(float(losses["distance_loss"].item()))

        va_total_mean = float(np.mean(va_tot))
        row: Dict[str, Any] = {
            "epoch": epoch,
            "lr": float(optimizer.param_groups[0]["lr"]),
            "train_total_loss": float(np.mean(tr_tot)),
            "train_token_loss": float(np.mean(tr_tok)),
            "train_ranking_loss": float(np.mean(tr_rnk)),
            "train_distance_loss": float(np.mean(tr_dst)),
            "val_total_loss": va_total_mean,
            "val_token_loss": float(np.mean(va_tok)),
            "val_ranking_loss": float(np.mean(va_rnk)),
            "val_distance_loss": float(np.mean(va_dst)),
        }

        if epoch % eval_every == 0 or epoch == epochs or epoch == 1:
            va_enc = encode_v2_dataset(model, va_ds, device, batch_size=batch_size * 2)
            va_m = evaluate_v2_embeddings(
                va_enc["embedding"],
                bundle.validation,
                bundle.w1_scales,
                pred_descriptors=va_enc["descriptors"],
                compute_local_w1=False,
                bootstrap_reps=50,
                seed=seed,
            )
            row["val_global_spearman"] = va_m["global_spearman"]
            row["val_within_c_spearman"] = va_m["within_c_spearman"]
        else:
            row["val_global_spearman"] = float("nan")
            row["val_within_c_spearman"] = float("nan")

        csv_logger.log(row)

        # Strictly validation-loss early stopping (zero test leakage, uniform across all modes & ablations)
        if va_total_mean < best_val_loss:
            best_val_loss = va_total_mean
            best_epoch = epoch
            no_improve = 0
            save_checkpoint(ckpt_path, model, cfg, epoch, -va_total_mean)
        else:
            no_improve += 1
            if no_improve >= patience:
                break

    if ckpt_path.exists():
        load_checkpoint(ckpt_path, model, device=device)

    va_enc = encode_v2_dataset(model, va_ds, device, batch_size=batch_size * 2)
    te_enc = encode_v2_dataset(model, te_ds, device, batch_size=batch_size * 2)
    ek = _eval_kwargs(cfg, seed)

    val_metrics = evaluate_v2_embeddings(
        va_enc["embedding"],
        bundle.validation,
        bundle.w1_scales,
        pred_descriptors=va_enc["descriptors"],
        compute_local_w1=False,
        **ek,
    )
    test_metrics = evaluate_v2_embeddings(
        te_enc["embedding"],
        bundle.test,
        bundle.w1_scales,
        pred_descriptors=te_enc["descriptors"],
        compute_local_w1=True,
        **ek,
    )

    summary = {
        "method": "fdar_dgce",
        "mechanism": bundle.spec.mechanism,
        "dependency_mode": bundle.spec.dependency_mode,
        "ablation": ablation,
        "seed": int(seed),
        "best_epoch": int(best_epoch),
        "best_val_loss": float(best_val_loss),
        "cache_key": bundle.cache_key,
        "checkpoint": str(ckpt_path),
        "validation": val_metrics,
        "test": test_metrics,
    }
    save_json(summary, run_path / "metrics.json")
    np.save(run_path / "test_embeddings.npy", te_enc["embedding"])
    return summary


def train_v2_mse_encoder(
    bundle: V2GroupedBundle,
    cfg: Dict[str, Any],
    ablation: str,
    seed: int,
    run_dir: Union[str, Path],
) -> Dict[str, Any]:
    """Train V1 MSEEncoder on V2 grouped dataset (early-stopped strictly on val MSE)."""
    set_seed(int(seed))
    run_path = Path(run_dir)
    run_path.mkdir(parents=True, exist_ok=True)
    save_config(cfg, run_path / "config.yaml")

    device = resolve_device(cfg.get("project", {}).get("device", "cuda"))
    model_cfg = cfg["model"]
    train_cfg = cfg["training"]

    model = MSEEncoder(
        num_variables=bundle.spec.num_variables,
        history_length=bundle.spec.history_length,
        prediction_length=bundle.spec.prediction_length,
        condition_dim=bundle.spec.condition_dim,
        hidden_dim=int(model_cfg.get("hidden_dim", 128)),
        num_heads=int(model_cfg.get("num_heads", 4)),
        num_layers=int(model_cfg.get("num_layers", 2)),
        patch_size=int(model_cfg.get("patch_size", 8)),
        patch_stride=int(model_cfg.get("patch_stride", 4)),
        dropout=float(model_cfg.get("dropout", 0.1)),
    ).to(device)

    tr_ds, va_ds, te_ds = _build_ablation_datasets(bundle, ablation, seed)
    batch_size = int(train_cfg.get("batch_size", 64))
    tr_loader = DataLoader(tr_ds, batch_size=batch_size, shuffle=True)
    va_loader = DataLoader(va_ds, batch_size=batch_size * 2, shuffle=False)

    epochs = int(train_cfg.get("epochs", 40))
    grad_clip = float(train_cfg.get("grad_clip", 1.0))
    patience = int(train_cfg.get("early_stopping_patience", 8))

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

    best_val = float("inf")
    best_epoch = 0
    no_improve = 0

    for epoch in range(1, epochs + 1):
        model.train()
        tr_l = []
        for batch in tr_loader:
            h = batch["history"].to(device)
            c = batch["condition"].to(device)
            u = batch["time_position"].to(device)
            y = batch["future"].to(device)
            optimizer.zero_grad(set_to_none=True)
            loss = F.mse_loss(model(h, c, u)["prediction"], y)
            loss.backward()
            if grad_clip > 0:
                torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
            optimizer.step()
            tr_l.append(float(loss.item()))
        scheduler.step()

        model.eval()
        va_l = []
        with torch.no_grad():
            for batch in va_loader:
                h = batch["history"].to(device)
                c = batch["condition"].to(device)
                u = batch["time_position"].to(device)
                y = batch["future"].to(device)
                va_l.append(float(F.mse_loss(model(h, c, u)["prediction"], y).item()))

        va_m = float(np.mean(va_l))
        csv_logger.log(
            {"epoch": epoch, "train_mse_loss": float(np.mean(tr_l)), "val_mse_loss": va_m}
        )
        if va_m < best_val:
            best_val = va_m
            best_epoch = epoch
            no_improve = 0
            save_checkpoint(ckpt_path, model, cfg, epoch, -va_m)
        else:
            no_improve += 1
            if no_improve >= patience:
                break

    if ckpt_path.exists():
        load_checkpoint(ckpt_path, model, device=device)

    va_enc = encode_v2_dataset(model, va_ds, device, batch_size=batch_size * 2)
    te_enc = encode_v2_dataset(model, te_ds, device, batch_size=batch_size * 2)
    ek = _eval_kwargs(cfg, seed)

    summary = {
        "method": "mse_encoder",
        "mechanism": bundle.spec.mechanism,
        "dependency_mode": bundle.spec.dependency_mode,
        "ablation": ablation,
        "seed": int(seed),
        "best_epoch": int(best_epoch),
        "best_val_mse": float(best_val),
        "cache_key": bundle.cache_key,
        "checkpoint": str(ckpt_path),
        "validation": evaluate_v2_embeddings(
            va_enc["embedding"], bundle.validation, bundle.w1_scales, compute_local_w1=False, **ek
        ),
        "test": evaluate_v2_embeddings(
            te_enc["embedding"], bundle.test, bundle.w1_scales, compute_local_w1=True, **ek
        ),
    }
    save_json(summary, run_path / "metrics.json")
    np.save(run_path / "test_embeddings.npy", te_enc["embedding"])
    return summary


def train_v2_ssl_encoder(
    bundle: V2GroupedBundle,
    cfg: Dict[str, Any],
    ablation: str,
    seed: int,
    run_dir: Union[str, Path],
) -> Dict[str, Any]:
    """Train V1 SSLEncoder on V2 grouped dataset (early-stopped strictly on val NT-Xent)."""
    set_seed(int(seed))
    run_path = Path(run_dir)
    run_path.mkdir(parents=True, exist_ok=True)
    save_config(cfg, run_path / "config.yaml")

    device = resolve_device(cfg.get("project", {}).get("device", "cuda"))
    model_cfg = cfg["model"]
    train_cfg = cfg["training"]

    model = SSLEncoder(
        num_variables=bundle.spec.num_variables,
        history_length=bundle.spec.history_length,
        condition_dim=bundle.spec.condition_dim,
        hidden_dim=int(model_cfg.get("hidden_dim", 128)),
        projection_dim=int(model_cfg.get("projection_dim", 128)),
        num_heads=int(model_cfg.get("num_heads", 4)),
        num_layers=int(model_cfg.get("num_layers", 2)),
        patch_size=int(model_cfg.get("patch_size", 8)),
        patch_stride=int(model_cfg.get("patch_stride", 4)),
        dropout=float(model_cfg.get("dropout", 0.1)),
    ).to(device)

    tr_ds, va_ds, te_ds = _build_ablation_datasets(bundle, ablation, seed)
    batch_size = int(train_cfg.get("batch_size", 64))
    tr_loader = DataLoader(tr_ds, batch_size=batch_size, shuffle=True, drop_last=len(tr_ds) > batch_size)
    va_loader = DataLoader(va_ds, batch_size=batch_size, shuffle=False)

    epochs = int(train_cfg.get("epochs", 40))
    grad_clip = float(train_cfg.get("grad_clip", 1.0))
    patience = int(train_cfg.get("early_stopping_patience", 8))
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

    best_val = float("inf")
    best_epoch = 0
    no_improve = 0

    for epoch in range(1, epochs + 1):
        model.train()
        tr_l = []
        for batch in tr_loader:
            h = batch["history"].to(device)
            c = batch["condition"].to(device)
            u = batch["time_position"].to(device)
            if h.size(0) < 2:
                continue
            h1, c1 = augment_time_series(h, c)
            h2, c2 = augment_time_series(h, c)
            optimizer.zero_grad(set_to_none=True)
            loss = nt_xent_loss(
                model(h1, c1, u)["projection"], model(h2, c2, u)["projection"], temperature=temperature
            )
            loss.backward()
            if grad_clip > 0:
                torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
            optimizer.step()
            tr_l.append(float(loss.item()))
        scheduler.step()

        model.eval()
        va_l = []
        with torch.no_grad():
            for batch in va_loader:
                h = batch["history"].to(device)
                c = batch["condition"].to(device)
                u = batch["time_position"].to(device)
                if h.size(0) < 2:
                    continue
                h1, c1 = augment_time_series(h, c)
                h2, c2 = augment_time_series(h, c)
                va_l.append(
                    float(
                        nt_xent_loss(
                            model(h1, c1, u)["projection"],
                            model(h2, c2, u)["projection"],
                            temperature=temperature,
                        ).item()
                    )
                )

        va_m = float(np.mean(va_l)) if va_l else 0.0
        csv_logger.log(
            {"epoch": epoch, "train_ssl_loss": float(np.mean(tr_l)) if tr_l else 0.0, "val_ssl_loss": va_m}
        )
        if va_m < best_val:
            best_val = va_m
            best_epoch = epoch
            no_improve = 0
            save_checkpoint(ckpt_path, model, cfg, epoch, -va_m)
        else:
            no_improve += 1
            if no_improve >= patience:
                break

    if ckpt_path.exists():
        load_checkpoint(ckpt_path, model, device=device)

    va_enc = encode_v2_dataset(model, va_ds, device, batch_size=batch_size * 2)
    te_enc = encode_v2_dataset(model, te_ds, device, batch_size=batch_size * 2)
    ek = _eval_kwargs(cfg, seed)

    summary = {
        "method": "ssl_encoder",
        "mechanism": bundle.spec.mechanism,
        "dependency_mode": bundle.spec.dependency_mode,
        "ablation": ablation,
        "seed": int(seed),
        "best_epoch": int(best_epoch),
        "best_val_ssl_loss": float(best_val),
        "cache_key": bundle.cache_key,
        "checkpoint": str(ckpt_path),
        "validation": evaluate_v2_embeddings(
            va_enc["embedding"], bundle.validation, bundle.w1_scales, compute_local_w1=False, **ek
        ),
        "test": evaluate_v2_embeddings(
            te_enc["embedding"], bundle.test, bundle.w1_scales, compute_local_w1=True, **ek
        ),
    }
    save_json(summary, run_path / "metrics.json")
    np.save(run_path / "test_embeddings.npy", te_enc["embedding"])
    return summary
