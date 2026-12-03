"""V2.1 Confirmatory Trainer with full provenance, best+last checkpoints, resume safety, and unified pooled stats."""

from __future__ import annotations

import json
from pathlib import Path
import subprocess
import time
from typing import Any, Dict, Optional, Sequence, Union

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

from fdgnet.metrics.descriptor_metrics import compute_descriptor_metrics
from fdgnet.models.dgce import DGCE
from fdgnet.models.mse_encoder import MSEEncoder
from fdgnet.models.ssl_encoder import SSLEncoder, augment_time_series, nt_xent_loss
from fdgnet.training.checkpoint import load_checkpoint, save_checkpoint, save_json
from fdgnet.training.trainer import resolve_device
from fdgnet.utils.config import PROJECT_ROOT, config_hash, save_config
from fdgnet.utils.logger import CSVLogger
from fdgnet.utils.seed import set_seed
from fdgnet.v2.data.grouped_dataset import V2GroupedBundle, V2SplitData, V2TorchDataset
from fdgnet.v2.metrics.grouped_local_w1 import compute_within_condition_local_w1
from fdgnet.v2.training.evaluation import encode_v2_dataset
from fdgnet.v2_1.losses.loss_ablation import ScaleNormalizedFDARLoss
from fdgnet.v2_1.metrics.conditional_geometry import compute_unified_within_c_geometry
from fdgnet.v2_1.models.token_ablation import count_trainable_parameters


def _current_git_commit() -> str:
    try:
        return subprocess.check_output(["git", "rev-parse", "--short", "HEAD"], cwd=PROJECT_ROOT, text=True).strip()
    except Exception:
        return "unknown"


def _evaluate_v2_1_split(
    embeddings: np.ndarray,
    split: V2SplitData,
    w1_scales: np.ndarray,
    pred_descriptors: Optional[Dict[str, np.ndarray]] = None,
    precision_ks: Sequence[int] = (1, 3, 5),
    local_w1_ks: Sequence[int] = (3, 5),
    compute_local_w1: bool = True,
    seed: int = 42,
) -> tuple[Dict[str, Any], Dict[str, np.ndarray]]:
    """Compute unified V2.1 geometry metrics and extract raw group-pair tables for exact hierarchical bootstrap."""
    geom = compute_unified_within_c_geometry(
        embeddings=embeddings,
        oracle_w1=split.w1_matrix,
        group_ids=split.group_id,
        precision_ks=precision_ks,
    )
    group_pair_tables = geom.pop("group_pair_tables")
    per_group_rho = geom.pop("per_group_within_c_spearman")

    per_group_json: Dict[str, Dict[str, float]] = {
        "group_wise_within_c_spearman": {str(g): float(v) for g, v in per_group_rho.items()}
    }
    for k in precision_ks:
        pg_pk = geom.pop(f"within_c_precision@{k}_per_group")
        per_group_json[f"within_c_precision@{k}"] = {str(g): float(v) for g, v in pg_pk.items()}

    if compute_local_w1:
        lw = compute_within_condition_local_w1(
            embeddings=embeddings,
            oracle_w1=split.w1_matrix,
            mc_futures_eval=split.mc_futures_eval,
            group_ids=split.group_id,
            scales=w1_scales,
            k_values=local_w1_ks,
            tie_seed=seed + 1000,
        )
        for k in local_w1_ks:
            geom[f"within_c_local_w1@{k}"] = lw[f"within_c_local_w1@{k}"]
            geom[f"oracle_within_c_local_w1@{k}"] = lw[f"oracle_within_c_local_w1@{k}"]
            geom[f"within_c_local_w1@{k}_gap"] = lw[f"within_c_local_w1@{k}_gap"]
            per_group_json[f"within_c_local_w1@{k}"] = {
                str(g): float(v) for g, v in lw[f"within_c_local_w1@{k}_per_group"].items()
            }
            per_group_json[f"oracle_within_c_local_w1@{k}"] = {
                str(g): float(v) for g, v in lw[f"oracle_within_c_local_w1@{k}_per_group"].items()
            }

    if pred_descriptors:
        geom.update(compute_descriptor_metrics(pred_descriptors, split.descriptors_norm))

    geom["per_group"] = per_group_json

    # Pack raw within-group pair tables for exact pooled hierarchical bootstrap
    pair_store: Dict[str, np.ndarray] = {}
    for g, (zv, ov) in group_pair_tables.items():
        pair_store[f"g{g}_z"] = zv.astype(np.float32)
        pair_store[f"g{g}_o"] = ov.astype(np.float32)
    return geom, pair_store


def load_group_pair_tables(npz_path: Path) -> Dict[int, tuple[np.ndarray, np.ndarray]]:
    """Reload exact per-group (d_z, d_oracle) pair tables saved alongside a V2.1 run."""
    out: Dict[int, tuple[np.ndarray, np.ndarray]] = {}
    with np.load(npz_path, allow_pickle=False) as npz:
        gids = sorted({int(k.split("_")[0][1:]) for k in npz.files if k.endswith("_z")})
        for g in gids:
            out[g] = (npz[f"g{g}_z"].astype(np.float64), npz[f"g{g}_o"].astype(np.float64))
    return out


def run_v2_1_model(
    bundle: V2GroupedBundle,
    cfg: Dict[str, Any],
    method: str,
    ablation: str,
    seed: int,
    run_dir: Union[str, Path],
    loss_override: Optional[Dict[str, Any]] = None,
    model_override: Optional[Dict[str, Any]] = None,
    resume: bool = True,
) -> Dict[str, Any]:
    """Train/evaluate one V2.1 run with complete provenance, best+last checkpoints, and resume safety."""
    run_path = Path(run_dir)
    metrics_path = run_path / "metrics.json"
    pairs_path = run_path / "test_group_pairs.npz"
    if resume and metrics_path.exists() and pairs_path.exists():
        with open(metrics_path, "r", encoding="utf-8") as f:
            return json.load(f)

    t_start = time.perf_counter()
    set_seed(int(seed))
    run_path.mkdir(parents=True, exist_ok=True)
    save_config(cfg, run_path / "config.yaml")

    device = resolve_device(cfg.get("project", {}).get("device", "cuda"))
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)

    tr_ds = V2TorchDataset(bundle.train, ablation=ablation, ablation_seed=int(seed) + 11)
    va_ds = V2TorchDataset(bundle.validation, ablation=ablation, ablation_seed=int(seed) + 22)
    te_ds = V2TorchDataset(bundle.test, ablation=ablation, ablation_seed=int(seed) + 33)

    train_cfg = cfg["training"]
    model_cfg = dict(cfg["model"])
    if model_override:
        model_cfg.update(model_override)
    loss_cfg = dict(cfg["loss"])
    if loss_override:
        loss_cfg.update(loss_override)

    ev_cfg = cfg.get("evaluation", {})
    p_ks = ev_cfg.get("precision_ks", [1, 3, 5])
    lw_ks = ev_cfg.get("local_w1_ks", [3, 5])

    # Non-trained Baseline A
    if method == "raw_euclidean":
        te_emb = te_ds.history_np.reshape(len(te_ds), -1).astype(np.float32)
        va_emb = va_ds.history_np.reshape(len(va_ds), -1).astype(np.float32)
        val_m, _ = _evaluate_v2_1_split(
            va_emb, bundle.validation, bundle.w1_scales, compute_local_w1=False, precision_ks=p_ks, local_w1_ks=lw_ks, seed=seed
        )
        test_m, test_pairs = _evaluate_v2_1_split(
            te_emb, bundle.test, bundle.w1_scales, compute_local_w1=True, precision_ks=p_ks, local_w1_ks=lw_ks, seed=seed
        )
        elapsed = time.perf_counter() - t_start
        np.save(run_path / "test_embeddings.npy", te_emb)
        np.savez_compressed(pairs_path, **test_pairs)
        runtime_info = {"total_sec": round(elapsed, 4), "epochs_run": 0, "peak_gpu_mb": 0.0}
        save_json(runtime_info, run_path / "runtime.json")
        summary = {
            "method": method,
            "mechanism": bundle.spec.mechanism,
            "dependency_mode": bundle.spec.dependency_mode,
            "ablation": ablation,
            "seed": int(seed),
            "git_commit": _current_git_commit(),
            "dataset_hash": bundle.cache_key,
            "oracle_hash": config_hash(bundle.spec.to_dict()),
            "model_hash": "raw_euclidean",
            "trainable_params": 0,
            "embedding_dim": int(te_emb.shape[1]),
            "validation": val_m,
            "test": test_m,
            "runtime": runtime_info,
        }
        save_json(summary, metrics_path)
        return summary

    # Neural models (DGCE, MSEEncoder, SSLEncoder)
    desc_dims = {k: int(v.shape[1]) for k, v in bundle.train.descriptors_norm.items()}
    if method == "fdar_dgce":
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
            active_tokens=model_cfg.get("active_tokens", ["location", "temporal", "coupling", "tail_mode"]),
        ).to(device)
    elif method == "mse_encoder":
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
    elif method == "ssl_encoder":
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
    else:
        raise ValueError(f"Unknown method '{method}'")

    n_params = count_trainable_parameters(model)
    batch_size = int(train_cfg.get("batch_size", 64))
    tr_loader = DataLoader(tr_ds, batch_size=batch_size, shuffle=True, drop_last=(method == "ssl_encoder" and len(tr_ds) > batch_size))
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

    criterion = None
    tr_w1_norm = None
    va_w1_norm = None
    if method == "fdar_dgce":
        criterion = ScaleNormalizedFDARLoss(
            lambda_token=float(loss_cfg.get("lambda_token", 1.0)),
            lambda_rank=float(loss_cfg.get("lambda_rank", 1.0)),
            lambda_dist=float(loss_cfg.get("lambda_dist", 0.2)),
            token_weights=loss_cfg.get("token_weight"),
            ranking_margin=float(loss_cfg.get("ranking_margin", 0.15)),
            ranking_min_gap=float(loss_cfg.get("ranking_min_gap", 0.10)),
            ranking_triplets_per_batch=int(loss_cfg.get("ranking_triplets_per_batch", 256)),
            huber_delta=float(loss_cfg.get("huber_delta", 1.0)),
            normalize_scales=bool(loss_cfg.get("normalize_scales", False)),
        ).to(device)
        nf = max(float(bundle.w1_norm_factor), 1e-4)
        tr_w1_norm = torch.as_tensor(bundle.train.w1_matrix / nf, dtype=torch.float32, device=device)
        va_w1_norm = torch.as_tensor(bundle.validation.w1_matrix / nf, dtype=torch.float32, device=device)

    csv_logger = CSVLogger(run_path / "train_history.csv")
    best_ckpt = run_path / "best_model.pt"
    last_ckpt = run_path / "last_model.pt"

    best_val_loss = float("inf")
    best_epoch = 0
    no_improve = 0
    epoch_times = []
    ssl_temp = float(train_cfg.get("ssl_temperature", 0.2))

    for epoch in range(1, epochs + 1):
        ep_t0 = time.perf_counter()
        model.train()
        tr_losses = []

        for batch in tr_loader:
            h = batch["history"].to(device)
            c = batch["condition"].to(device)
            u = batch["time_position"].to(device)
            optimizer.zero_grad(set_to_none=True)

            if method == "fdar_dgce":
                idx = batch["index"].to(device)
                descs = {k: v.to(device) for k, v in batch["descriptors"].items()}
                w1_sub = tr_w1_norm[idx][:, idx]
                loss = criterion(model.encode(h, c, u), descs, w1_sub)["total_loss"]
            elif method == "mse_encoder":
                y = batch["future"].to(device)
                loss = F.mse_loss(model(h, c, u)["prediction"], y)
            else:
                if h.size(0) < 2:
                    continue
                h1, c1 = augment_time_series(h, c)
                h2, c2 = augment_time_series(h, c)
                loss = nt_xent_loss(model(h1, c1, u)["projection"], model(h2, c2, u)["projection"], temperature=ssl_temp)

            loss.backward()
            if grad_clip > 0:
                torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
            optimizer.step()
            tr_losses.append(float(loss.item()))
        scheduler.step()

        model.eval()
        va_losses = []
        with torch.no_grad():
            for batch in va_loader:
                h = batch["history"].to(device)
                c = batch["condition"].to(device)
                u = batch["time_position"].to(device)
                if method == "fdar_dgce":
                    idx = batch["index"].to(device)
                    descs = {k: v.to(device) for k, v in batch["descriptors"].items()}
                    w1_sub = va_w1_norm[idx][:, idx]
                    va_l = criterion(model.encode(h, c, u), descs, w1_sub)["total_loss"]
                elif method == "mse_encoder":
                    va_l = F.mse_loss(model(h, c, u)["prediction"], batch["future"].to(device))
                else:
                    if h.size(0) < 2:
                        continue
                    h1, c1 = augment_time_series(h, c)
                    h2, c2 = augment_time_series(h, c)
                    va_l = nt_xent_loss(model(h1, c1, u)["projection"], model(h2, c2, u)["projection"], temperature=ssl_temp)
                va_losses.append(float(va_l.item()))

        tr_m = float(np.mean(tr_losses)) if tr_losses else 0.0
        va_m = float(np.mean(va_losses)) if va_losses else 0.0
        epoch_times.append(time.perf_counter() - ep_t0)
        csv_logger.log({"epoch": epoch, "lr": float(optimizer.param_groups[0]["lr"]), "train_loss": tr_m, "val_loss": va_m})

        if va_m < best_val_loss:
            best_val_loss = va_m
            best_epoch = epoch
            no_improve = 0
            save_checkpoint(best_ckpt, model, cfg, epoch, -va_m)
        else:
            no_improve += 1
            if no_improve >= patience:
                break

    # Save last model as required by Section 12.1
    save_checkpoint(last_ckpt, model, cfg, epoch, -va_m)
    if best_ckpt.exists():
        load_checkpoint(best_ckpt, model, device=device)

    va_enc = encode_v2_dataset(model, va_ds, device, batch_size=batch_size * 2)
    te_enc = encode_v2_dataset(model, te_ds, device, batch_size=batch_size * 2)

    val_m, _ = _evaluate_v2_1_split(
        va_enc["embedding"],
        bundle.validation,
        bundle.w1_scales,
        pred_descriptors=va_enc["descriptors"],
        compute_local_w1=False,
        precision_ks=p_ks,
        local_w1_ks=lw_ks,
        seed=seed,
    )
    test_m, test_pairs = _evaluate_v2_1_split(
        te_enc["embedding"],
        bundle.test,
        bundle.w1_scales,
        pred_descriptors=te_enc["descriptors"],
        compute_local_w1=True,
        precision_ks=p_ks,
        local_w1_ks=lw_ks,
        seed=seed,
    )

    peak_gpu_mb = (
        float(torch.cuda.max_memory_allocated(device) / (1024.0 * 1024.0))
        if device.type == "cuda"
        else 0.0
    )
    elapsed = time.perf_counter() - t_start
    runtime_info = {
        "total_sec": round(elapsed, 4),
        "epochs_run": len(epoch_times),
        "mean_epoch_sec": round(float(np.mean(epoch_times)), 4) if epoch_times else 0.0,
        "peak_gpu_mb": round(peak_gpu_mb, 2),
    }

    np.save(run_path / "test_embeddings.npy", te_enc["embedding"])
    np.savez_compressed(pairs_path, **test_pairs)
    save_json(runtime_info, run_path / "runtime.json")

    summary = {
        "method": method,
        "mechanism": bundle.spec.mechanism,
        "dependency_mode": bundle.spec.dependency_mode,
        "ablation": ablation,
        "seed": int(seed),
        "best_epoch": int(best_epoch),
        "best_val_loss": float(best_val_loss),
        "git_commit": _current_git_commit(),
        "dataset_hash": bundle.cache_key,
        "oracle_hash": config_hash(bundle.spec.to_dict()),
        "model_hash": config_hash({"method": method, "model_cfg": model_cfg, "loss_cfg": loss_cfg}),
        "trainable_params": int(n_params),
        "embedding_dim": int(te_enc["embedding"].shape[1]),
        "checkpoint_best": str(best_ckpt),
        "checkpoint_last": str(last_ckpt),
        "validation": val_m,
        "test": test_m,
        "runtime": runtime_info,
    }
    save_json(summary, metrics_path)
    return summary

