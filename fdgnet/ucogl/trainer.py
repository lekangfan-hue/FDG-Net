"""UCOGL Dataset Bundle & Unified Fair Trainer (E3, E4, E5).

Strict scientific guarantees:
  1. Unchanged V1/V2.2 DGCE backbone with FROZEN tokenization (`patch_size=4, patch_stride=2`) across ALL H!
  2. Strict task-mode alignment:
     - `history_only`   : Oracle dependency_mode='history_only', C=0 everywhere (zero hidden condition variable).
     - `condition_aware`: Oracle dependency_mode='joint', continuous observable C_i passed to encoder (NEVER group ID!).
  3. Identical total MC budget B = R * M across ALL 8 methods:
     - Point baselines (M1, M2, A1) use Task A TRUE Pooled distance d_pool (computed over all B=R*M samples).
     - Replicate methods (A2..A5, UCOGL) use Task B R independent replicates of size M (same total B=R*M).
     - Explicit `point_dist_source='ensemble'` switch supported ONLY for the Pooled-vs-Ensemble ablation.
  4. Saves per-triplet reliability logs (p_hat, q_hat, q_lower, weight) for UCOGL auditability.
"""

from __future__ import annotations

from dataclasses import dataclass
import hashlib
import json
from pathlib import Path
import subprocess
import time
from typing import Any, Dict, List, Optional, Union

import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset

from fdgnet.data.preprocessing import DescriptorStandardizer
from fdgnet.losses.fdar_loss import FDARLoss
from fdgnet.models.dgce import DGCE
from fdgnet.oracle.descriptors import compute_batch_oracle_descriptors
from fdgnet.training.checkpoint import load_checkpoint, save_checkpoint, save_json
from fdgnet.training.trainer import resolve_device
from fdgnet.utils.config import PROJECT_ROOT, config_hash, save_config
from fdgnet.utils.logger import CSVLogger
from fdgnet.utils.seed import set_seed
from fdgnet.v2.data.preprocessing import V2Standardizer
from fdgnet.v2_1.models.token_ablation import count_trainable_parameters
from fdgnet.v2_2_1.evaluation.geometry_metrics import compute_v221_geometry_metrics
from fdgnet.v2_2_1.oracle.posterior_sampling import sample_posterior_mixture_futures
from fdgnet.v2_2_1.sampling.condition_triplet_sampler import ConditionGroupBatchSampler

from fdgnet.ucogl.distances import TrajectoryMapConfig, compute_distance_matrix
from fdgnet.ucogl.losses import UCOGLObjective
from fdgnet.ucogl.mc_supervision import compute_pooled_and_replicate_distances
from fdgnet.ucogl.oracle import build_ucogl_oracle, generate_grouped_anchors


def _git_sha() -> str:
    try:
        return subprocess.check_output(["git", "rev-parse", "--short", "HEAD"], cwd=PROJECT_ROOT, text=True).strip()
    except Exception:
        return "unknown"


@dataclass
class UCOGLSplit:
    history_raw: np.ndarray
    condition_raw: np.ndarray
    time_position: np.ndarray
    future_observed_raw: np.ndarray
    history_norm: np.ndarray
    condition_norm: np.ndarray
    group_id: np.ndarray
    true_state: np.ndarray
    posterior: np.ndarray
    descriptors_norm: Dict[str, np.ndarray]
    dist_pooled: np.ndarray          # [N, N] Task A pooled distance (or high-precision Oracle ref on Test)
    dist_ensemble: Optional[np.ndarray]  # [N, N] simple mean of R replicates (for ablation)
    dist_reps: Optional[np.ndarray]  # [R, N, N] Task B independent replicates
    mc_futures_eval: Optional[np.ndarray]  # [N, M_eval, T, D] independent Test evaluation cloud


@dataclass
class UCOGLDatasetBundle:
    mechanism: str
    task_mode: str              # "history_only" | "condition_aware"
    metric: str                 # frozen primary metric (e.g. "trajectory_energy")
    traj_alphas: tuple[float, ...]
    data_seed: int
    history_length: int
    prediction_length: int
    num_variables: int
    condition_dim: int
    n_train_groups: int
    anchors_per_group: int
    n_train: int
    n_reps: int
    mc_per_rep: int
    total_mc_budget: int
    mc_test_ref: int
    scales: np.ndarray          # [D] fitted STRICTLY on training data
    dist_norm_factor: float
    train: UCOGLSplit
    validation: UCOGLSplit
    test: UCOGLSplit
    cache_key: str
    provenance: Dict[str, Any]


class _UCOGLTorchDataset(Dataset):
    """Yields observable inputs strictly matched to task_mode (NEVER passes discrete group_id to encoder)."""

    def __init__(self, split: UCOGLSplit, task_mode: str) -> None:
        self.split = split
        self.task_mode = str(task_mode)
        self.desc_keys = sorted(split.descriptors_norm.keys())

    def __len__(self) -> int:
        return int(self.split.history_norm.shape[0])

    def __getitem__(self, idx: int) -> Dict[str, Any]:
        c_vec = (
            np.zeros_like(self.split.condition_norm[idx], dtype=np.float32)
            if self.task_mode == "history_only"
            else self.split.condition_norm[idx].astype(np.float32)
        )
        return {
            "index": int(idx),
            "group_id": int(self.split.group_id[idx]),
            "history": torch.from_numpy(self.split.history_norm[idx].astype(np.float32)),
            "condition": torch.from_numpy(c_vec),
            "time_position": torch.from_numpy(self.split.time_position[idx].astype(np.float32)),
            "descriptors": {
                k: torch.from_numpy(self.split.descriptors_norm[k][idx].astype(np.float32)) for k in self.desc_keys
            },
        }


def build_ucogl_dataset_bundle(
    mechanism: str,
    task_mode: str = "condition_aware",
    metric: str = "trajectory_energy",
    traj_alphas: tuple[float, ...] = (1.0, 0.5, 0.25),
    history_length: int = 48,
    prediction_length: int = 24,
    n_train_groups: int = 16,
    n_val_groups: int = 6,
    n_test_groups: int = 8,
    anchors_per_group: int = 12,
    n_reps: int = 16,
    mc_per_rep: int = 40,
    mc_test_ref: int = 512,
    data_seed: int = 101,
    within_condition_pairs_only: bool = False,
    cache_dir: Optional[Path] = None,
    rng_scheme: str = "legacy_v1",
    evaluation_anchors_per_group: Optional[int] = None,
) -> UCOGLDatasetBundle:
    """Build or load cached UCOGL grouped dataset with strictly isolated Train/Val/Test MC streams."""
    oracle = build_ucogl_oracle(
        mechanism=mechanism, task_mode=task_mode, history_length=history_length, prediction_length=prediction_length
    )
    traj_cfg = TrajectoryMapConfig(alphas=tuple(float(a) for a in traj_alphas))
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    n_tr = int(n_train_groups) * int(anchors_per_group)
    eval_anchors = anchors_per_group if evaluation_anchors_per_group is None else evaluation_anchors_per_group
    n_va = int(n_val_groups) * int(eval_anchors)
    n_te = int(n_test_groups) * int(eval_anchors)

    prov = {
        "v": "ucogl_ds_v1",
        "mechanism": mechanism,
        "task_mode": task_mode,
        "metric": metric,
        "traj_alphas": list(traj_cfg.alphas),
        "history_length": int(history_length),
        "prediction_length": int(prediction_length),
        "n_train_groups": int(n_train_groups),
        "n_val_groups": int(n_val_groups),
        "n_test_groups": int(n_test_groups),
        "anchors_per_group": int(anchors_per_group),
        "n_reps": int(n_reps),
        "mc_per_rep": int(mc_per_rep),
        "mc_test_ref": int(mc_test_ref),
        "data_seed": int(data_seed),
        "within_condition_pairs_only": bool(within_condition_pairs_only),
    }
    if rng_scheme not in ("legacy_v1", "partitioned_v2"):
        raise ValueError(f"Unknown dataset RNG scheme: {rng_scheme}")
    if rng_scheme == "partitioned_v2":
        prov["v"] = "ucogl_ds_v2"
    if evaluation_anchors_per_group is not None:
        prov["evaluation_anchors_per_group"] = int(eval_anchors)
    ckey = config_hash(prov)
    croot = cache_dir or (PROJECT_ROOT / "outputs/ucogl_final_validation/cache")
    croot.mkdir(parents=True, exist_ok=True)
    cpath = croot / f"{mechanism}_{task_mode}_ds{data_seed}_H{history_length}_G{n_train_groups}A{anchors_per_group}_R{n_reps}M{mc_per_rep}_{ckey[:10]}.npz"

    if cpath.exists():
        z = np.load(cpath, allow_pickle=False)
        tr_d = {k: z[f"tr_{k}"] for k in ("history_raw", "condition_raw", "time_position", "group_id", "true_state", "future_observed_raw", "posterior")}
        va_d = {k: z[f"va_{k}"] for k in ("history_raw", "condition_raw", "time_position", "group_id", "true_state", "future_observed_raw", "posterior")}
        te_d = {k: z[f"te_{k}"] for k in ("history_raw", "condition_raw", "time_position", "group_id", "true_state", "future_observed_raw", "posterior")}
        scales = z["scales"]
        tr_pool, tr_ens, tr_reps = z["tr_pool"], z["tr_ens"], z["tr_reps"]
        va_pool, va_ens, va_reps = z["va_pool"], z["va_ens"], z["va_reps"]
        te_dist, te_eval_mc = z["te_dist"], z["te_eval_mc"]
        tr_descs = {k: z[f"tr_desc_{k}"] for k in ("location", "temporal", "coupling", "tail_mode")}
        va_descs = {k: z[f"va_desc_{k}"] for k in ("location", "temporal", "coupling", "tail_mode")}
        te_descs = {k: z[f"te_desc_{k}"] for k in ("location", "temporal", "coupling", "tail_mode")}
    else:
        ds_off = int(data_seed) * 100_000

        def stream_seed(role: str, old_seed: int) -> int:
            if rng_scheme == "legacy_v1":
                return old_seed
            namespace = f"ucogl-dataset-v2|{mechanism}|{task_mode}|{data_seed}|{role}"
            return int.from_bytes(hashlib.sha256(namespace.encode()).digest()[:16], "big")

        tr_d = generate_grouped_anchors(oracle, n_train_groups, anchors_per_group, seed=stream_seed("train_anchors", ds_off + 11), task_mode=task_mode)
        va_d = generate_grouped_anchors(oracle, n_val_groups, eval_anchors, seed=stream_seed("validation_anchors", ds_off + 22), task_mode=task_mode)
        te_d = generate_grouped_anchors(oracle, n_test_groups, eval_anchors, seed=stream_seed("test_anchors", ds_off + 33), task_mode=task_mode)

        # Fit trajectory normalization scales STRICTLY on training observed futures (zero val/test leakage!)
        scales = np.maximum(tr_d["future_observed_raw"].reshape(-1, oracle.D).std(axis=0), 1e-4).astype(np.float32)

        tr_gmask = tr_d["group_id"] if within_condition_pairs_only else None
        va_gmask = va_d["group_id"] if within_condition_pairs_only else None

        # Train MC stream A (strictly isolated by data_seed)
        tr_mc_b, tr_pool_clouds = compute_pooled_and_replicate_distances(
            oracle, tr_d["history_raw"], tr_d["condition_raw"], tr_d["posterior"], scales,
            n_reps=n_reps, mc_per_rep=mc_per_rep, base_seed_offset=stream_seed("train_mc", ds_off * 100 + 1_000_000),
            metric=metric, traj_cfg=traj_cfg, group_ids=tr_gmask, device=device,
        )
        tr_pool, tr_ens, tr_reps = tr_mc_b.dist_pooled, tr_mc_b.dist_ensemble, tr_mc_b.dist_reps
        # Independent descriptor cloud for train
        tr_desc_mc = np.stack(
            [sample_posterior_mixture_futures(oracle, tr_d["history_raw"][i], tr_d["condition_raw"][i], 64, stream_seed("train_descriptors", ds_off * 100 + 50_000_000) + i * 31, tr_d["posterior"][i]) for i in range(n_tr)],
            axis=0,
        )
        tr_descs = compute_batch_oracle_descriptors(tr_desc_mc, scales=scales)

        # Validation MC stream B (strictly independent from Train and Test)
        va_mc_b, _ = compute_pooled_and_replicate_distances(
            oracle, va_d["history_raw"], va_d["condition_raw"], va_d["posterior"], scales,
            n_reps=n_reps, mc_per_rep=mc_per_rep, base_seed_offset=stream_seed("validation_mc", ds_off * 100 + 80_000_000),
            metric=metric, traj_cfg=traj_cfg, group_ids=va_gmask, device=device,
        )
        va_pool, va_ens, va_reps = va_mc_b.dist_pooled, va_mc_b.dist_ensemble, va_mc_b.dist_reps
        va_desc_mc = np.stack(
            [sample_posterior_mixture_futures(oracle, va_d["history_raw"][i], va_d["condition_raw"][i], 64, stream_seed("validation_descriptors", ds_off * 100 + 130_000_000) + i * 31, va_d["posterior"][i]) for i in range(n_va)],
            axis=0,
        )
        va_descs = compute_batch_oracle_descriptors(va_desc_mc, scales=scales)

        # Test Oracle high-precision Reference stream C1 + independent Test evaluation cloud C2
        te_ref_mc = np.stack(
            [sample_posterior_mixture_futures(oracle, te_d["history_raw"][i], te_d["condition_raw"][i], mc_test_ref, stream_seed("test_reference", ds_off * 100 + 200_000_000) + i * 31, te_d["posterior"][i]) for i in range(n_te)],
            axis=0,
        )
        te_dist = compute_distance_matrix(te_ref_mc, scales, metric=metric, traj_cfg=traj_cfg, device=device, seed=data_seed)
        te_eval_mc = np.stack(
            [sample_posterior_mixture_futures(oracle, te_d["history_raw"][i], te_d["condition_raw"][i], min(mc_test_ref, 256), stream_seed("test_forecast_eval", ds_off * 100 + 300_000_000) + i * 31, te_d["posterior"][i]) for i in range(n_te)],
            axis=0,
        )
        te_descs = compute_batch_oracle_descriptors(te_eval_mc, scales=scales)

        save_d: Dict[str, Any] = {
            "scales": scales, "tr_pool": tr_pool, "tr_ens": tr_ens, "tr_reps": tr_reps,
            "va_pool": va_pool, "va_ens": va_ens, "va_reps": va_reps,
            "te_dist": te_dist, "te_eval_mc": te_eval_mc,
        }
        for pref, dd in (("tr", tr_d), ("va", va_d), ("te", te_d)):
            for k, v in dd.items():
                save_d[f"{pref}_{k}"] = v
        for k in ("location", "temporal", "coupling", "tail_mode"):
            save_d[f"tr_desc_{k}"] = tr_descs[k]
            save_d[f"va_desc_{k}"] = va_descs[k]
            save_d[f"te_desc_{k}"] = te_descs[k]
        np.savez_compressed(cpath, **save_d)

    stdz = V2Standardizer().fit(tr_d["history_raw"], tr_d["condition_raw"], tr_d["future_observed_raw"])
    desc_stdz = DescriptorStandardizer().fit(tr_descs)

    pi_n, pj_n = np.triu_indices(n_tr, k=1)
    if within_condition_pairs_only:
        wm = tr_d["group_id"][pi_n] == tr_d["group_id"][pj_n]
        pi_n, pj_n = pi_n[wm], pj_n[wm]
    dist_norm = max(float(np.median(tr_pool[pi_n, pj_n])), 1e-4)

    def _mk_split(dd, descs, dp, de, dr, ev_mc) -> UCOGLSplit:
        return UCOGLSplit(
            history_raw=dd["history_raw"], condition_raw=dd["condition_raw"],
            time_position=dd["time_position"], future_observed_raw=dd["future_observed_raw"],
            history_norm=stdz.transform_history(dd["history_raw"]),
            condition_norm=(
                np.zeros_like(dd["condition_raw"], dtype=np.float32)
                if task_mode == "history_only"
                else stdz.transform_condition(dd["condition_raw"])
            ),
            group_id=dd["group_id"], true_state=dd["true_state"], posterior=dd["posterior"],
            descriptors_norm=desc_stdz.transform(descs),
            dist_pooled=dp, dist_ensemble=de, dist_reps=dr, mc_futures_eval=ev_mc,
        )

    return UCOGLDatasetBundle(
        mechanism=mechanism, task_mode=task_mode, metric=metric, traj_alphas=traj_cfg.alphas,
        data_seed=int(data_seed), history_length=oracle.H, prediction_length=oracle.T,
        num_variables=oracle.D, condition_dim=oracle.q,
        n_train_groups=int(n_train_groups), anchors_per_group=int(anchors_per_group), n_train=n_tr,
        n_reps=int(n_reps), mc_per_rep=int(mc_per_rep), total_mc_budget=int(n_reps) * int(mc_per_rep),
        mc_test_ref=int(mc_test_ref), scales=scales, dist_norm_factor=dist_norm,
        train=_mk_split(tr_d, tr_descs, tr_pool, tr_ens, tr_reps, None),
        validation=_mk_split(va_d, va_descs, va_pool, va_ens, va_reps, None),
        test=_mk_split(te_d, te_descs, te_dist, None, None, te_eval_mc),
        cache_key=ckey, provenance=prov,
    )


@torch.no_grad()
def _encode_split(model: DGCE, ds: _UCOGLTorchDataset, device: torch.device, batch_size: int = 128) -> np.ndarray:
    model.eval()
    loader = DataLoader(ds, batch_size=batch_size, shuffle=False)
    embs = []
    for batch in loader:
        embs.append(
            model.encode(batch["history"].to(device), batch["condition"].to(device), batch["time_position"].to(device))["embedding"].cpu().numpy()
        )
    return np.concatenate(embs, axis=0).astype(np.float32)


def train_and_eval_ucogl(
    bundle: UCOGLDatasetBundle,
    cfg: Dict[str, Any],
    method: str,
    train_seed: int,
    run_dir: Union[str, Path],
    tau_temp: float = 0.15,
    gamma: float = 1.0,
    delta: float = 0.10,
    selective_tau: float = 0.80,
    point_dist_source: str = "pooled",   # "pooled" (default fair B=R*M) | "ensemble" (explicit ablation)
    n_reps_use: Optional[int] = None,
    save_triplet_snapshot: bool = False,
    compute_local_w1: bool = True,
    resume: bool = True,
    save_all_triplet_labels: bool = False,
) -> Dict[str, Any]:
    """Train & evaluate one UCOGL / baseline model under strictly identical DGCE backbone & MC budget."""
    run_path = Path(run_dir)
    metrics_path = run_path / "metrics.json"
    if resume and metrics_path.exists() and (run_path / "test_embeddings.npy").exists():
        return json.loads(metrics_path.read_text(encoding="utf-8"))

    t0 = time.perf_counter()
    set_seed(int(train_seed))
    run_path.mkdir(parents=True, exist_ok=True)
    device = resolve_device(cfg.get("project", {}).get("device", "cuda"))
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)

    mc = cfg["model"]
    tc = cfg["training"]
    lc = cfg.get("loss", {})

    # STRICTLY FROZEN tokenization across all H (audit fix A5: never change patch_size across H!)
    p_size = int(mc.get("patch_size", 4))
    p_stride = int(mc.get("patch_stride", 2))

    save_config(
        {
            "cfg": cfg, "method": method, "data_seed": bundle.data_seed, "train_seed": int(train_seed),
            "task_mode": bundle.task_mode, "metric": bundle.metric,
            "tau_temp": float(tau_temp), "gamma": float(gamma), "delta": float(delta),
            "selective_tau": float(selective_tau), "point_dist_source": point_dist_source,
            "n_reps_use": n_reps_use, "patch_size": p_size, "patch_stride": p_stride,
        },
        run_path / "config.yaml",
    )

    tr_ds = _UCOGLTorchDataset(bundle.train, task_mode=bundle.task_mode)
    va_ds = _UCOGLTorchDataset(bundle.validation, task_mode=bundle.task_mode)
    te_ds = _UCOGLTorchDataset(bundle.test, task_mode=bundle.task_mode)

    gpb = int(tc.get("groups_per_batch", 4))
    tr_sampler = ConditionGroupBatchSampler(bundle.train.group_id, groups_per_batch=gpb, shuffle=True, seed=int(train_seed))
    va_sampler = ConditionGroupBatchSampler(bundle.validation.group_id, groups_per_batch=gpb, shuffle=False, seed=int(train_seed))
    tr_loader = DataLoader(tr_ds, batch_sampler=tr_sampler)
    va_loader = DataLoader(va_ds, batch_sampler=va_sampler)

    desc_dims = {k: int(v.shape[1]) for k, v in bundle.train.descriptors_norm.items()}
    model = DGCE(
        num_variables=bundle.num_variables, history_length=bundle.history_length,
        condition_dim=bundle.condition_dim, descriptor_dims=desc_dims,
        hidden_dim=int(mc.get("hidden_dim", 128)), num_heads=int(mc.get("num_heads", 4)),
        num_layers=int(mc.get("num_layers", 2)), patch_size=p_size, patch_stride=p_stride,
        dropout=float(mc.get("dropout", 0.1)),
        active_tokens=mc.get("active_tokens", ["location", "temporal", "coupling", "tail_mode"]),
    ).to(device)
    n_params = count_trainable_parameters(model)

    epochs = int(tc.get("epochs", 35))
    grad_clip = float(tc.get("grad_clip", 1.0))
    patience = int(tc.get("early_stopping_patience", 8))

    optimizer = torch.optim.AdamW(model.parameters(), lr=float(tc.get("lr", 1e-3)), weight_decay=float(tc.get("weight_decay", 1e-4)))
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(epochs, 1), eta_min=float(tc.get("min_lr", 1e-5)))

    original_fdar = method == "DGCE_FDAR"
    criterion = FDARLoss(
        lambda_dist=float(lc.get("fdar_lambda_dist", 0.2)),
        ranking_margin=float(lc.get("hinge_margin", 0.15)),
        ranking_min_gap=float(lc.get("fdar_min_gap", 0.10)),
        ranking_triplets_per_batch=int(lc.get("triplets_per_batch", 256)),
    ).to(device) if original_fdar else UCOGLObjective(
        method=method, tau_temp=tau_temp, gamma=gamma, delta=delta, selective_tau=selective_tau,
        hinge_margin=float(lc.get("hinge_margin", 0.15)), hinge_min_gap=float(lc.get("hinge_min_gap", 0.0)),
        triplets_per_batch=int(lc.get("triplets_per_batch", 256)),
        lambda_token=float(lc.get("lambda_token", 1.0)), lambda_rank=float(lc.get("lambda_rank", 1.0)),
        normalize_scales=bool(lc.get("normalize_scales", True)),
        normalize_rank_weights=bool(lc.get("normalize_rank_weights", True)),
    ).to(device)

    nf = max(float(bundle.dist_norm_factor), 1e-4)
    assert bundle.train.dist_reps is not None and bundle.validation.dist_reps is not None
    r_eff = min(int(n_reps_use), bundle.train.dist_reps.shape[0]) if n_reps_use else bundle.train.dist_reps.shape[0]

    tr_reps_t = torch.as_tensor(bundle.train.dist_reps[:r_eff] / nf, dtype=torch.float32, device=device)
    va_reps_t = torch.as_tensor(bundle.validation.dist_reps[:r_eff] / nf, dtype=torch.float32, device=device)

    if point_dist_source == "pooled":
        tr_pt_t = torch.as_tensor(bundle.train.dist_pooled / nf, dtype=torch.float32, device=device)
        va_pt_t = torch.as_tensor(bundle.validation.dist_pooled / nf, dtype=torch.float32, device=device)
    elif point_dist_source == "ensemble":
        tr_pt_t = tr_reps_t.mean(dim=0)
        va_pt_t = va_reps_t.mean(dim=0)
    else:
        raise ValueError(f"Unknown point_dist_source '{point_dist_source}'")

    csv_logger = CSVLogger(run_path / "train_history.csv")
    best_ckpt = run_path / "best_model.pt"

    best_val_score = -999.0
    best_epoch = 0
    no_improve = 0
    active_fracs, mean_weights, order_errs, grad_norms = [], [], [], []
    saved_triplet_arrays: Optional[Dict[str, np.ndarray]] = None
    all_triplet_arrays = []

    for epoch in range(1, epochs + 1):
        tr_sampler.set_epoch(epoch)
        model.train()
        tr_losses = []
        for b_idx, batch in enumerate(tr_loader):
            h = batch["history"].to(device)
            c = batch["condition"].to(device)
            u = batch["time_position"].to(device)
            idx = batch["index"].to(device)
            gids = batch["group_id"].to(device)
            descs = {k: v.to(device) for k, v in batch["descriptors"].items()}

            optimizer.zero_grad(set_to_none=True)
            out = model.encode(h, c, u)
            point_distances = tr_pt_t[idx][:, idx]
            if original_fdar:
                ld = criterion(out, descs, point_distances)
            else:
                ld = criterion(out, descs, point_distances, gids, dist_reps_batch=tr_reps_t[:, idx][:, :, idx])
            loss = ld["total_loss"]
            loss.backward()
            gn = float(torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip).item()) if grad_clip > 0 else 0.0
            optimizer.step()

            tr_losses.append(float(loss.item()))
            grad_norms.append(gn)
            if not original_fdar:
                active_fracs.append(float(ld["active_fraction"]))
                mean_weights.append(float(ld["mean_weight"]))
                order_errs.append(float(ld["order_err"].item()))

            if save_triplet_snapshot and epoch == 1 and b_idx == 0 and ld.get("triplet_logs") is not None:
                saved_triplet_arrays = {k: v.cpu().numpy() for k, v in ld["triplet_logs"].items()}
            if save_all_triplet_labels and ld.get("triplet_logs") is not None:
                record = ld["triplet_logs"]
                all_triplet_arrays.append({
                    **{key: idx[record[key]].cpu().numpy() for key in ("i", "j", "k")},
                    **{key: record[key].cpu().numpy() for key in ("p_hat", "q_hat", "q_lower", "weight")},
                    "epoch": np.full(record["i"].numel(), epoch, dtype=np.int16),
                    "batch": np.full(record["i"].numel(), b_idx, dtype=np.int16),
                })

        scheduler.step()

        # Validation monitoring strictly on Validation split (using Val Within-C Spearman)
        va_emb = _encode_split(model, va_ds, device)
        va_geom = compute_v221_geometry_metrics(
            va_emb, bundle.validation.dist_pooled, bundle.validation.group_id, compute_local_w1=False, seed=train_seed
        )
        va_score = float(va_geom["within_c_spearman"]) if np.isfinite(va_geom["within_c_spearman"]) else -float(np.mean(tr_losses))
        csv_logger.log({"epoch": epoch, "train_loss": float(np.mean(tr_losses)), "val_within_c_spearman": va_score})

        if va_score > best_val_score + 1e-5:
            best_val_score = va_score
            best_epoch = epoch
            no_improve = 0
            save_checkpoint(best_ckpt, model, cfg, epoch, va_score)
        else:
            no_improve += 1
            if no_improve >= patience:
                break

    if best_ckpt.exists():
        load_checkpoint(best_ckpt, model, device=device)

    tr_emb = _encode_split(model, tr_ds, device)
    va_emb = _encode_split(model, va_ds, device)
    te_emb = _encode_split(model, te_ds, device)

    val_metrics = compute_v221_geometry_metrics(
        va_emb, bundle.validation.dist_pooled, bundle.validation.group_id, compute_local_w1=False, seed=train_seed
    )
    ev_cloud = bundle.test.mc_futures_eval[:, :64] if (compute_local_w1 and bundle.test.mc_futures_eval is not None) else None
    test_metrics = compute_v221_geometry_metrics(
        te_emb, bundle.test.dist_pooled, bundle.test.group_id,
        mc_futures_eval=ev_cloud, w1_scales=bundle.scales,
        compute_local_w1=bool(compute_local_w1), seed=train_seed,
    )

    # Also compute Test Within-C Local Distribution Distance (mean Oracle dist of top-3 embedding neighbors within group)
    te_z = np.linalg.norm(te_emb[:, None, :] - te_emb[None, :, :], axis=-1)
    local_d_list, oracle_d_list = [], []
    for g in np.unique(bundle.test.group_id):
        gidx = np.where(bundle.test.group_id == g)[0]
        if len(gidx) < 4:
            continue
        sub_z = te_z[np.ix_(gidx, gidx)]
        sub_o = bundle.test.dist_pooled[np.ix_(gidx, gidx)]
        for r_i in range(len(gidx)):
            z_ord = np.argsort(sub_z[r_i])
            z_nn = [q for q in z_ord if q != r_i][:3]
            o_ord = np.argsort(sub_o[r_i])
            o_nn = [q for q in o_ord if q != r_i][:3]
            local_d_list.append(float(np.mean(sub_o[r_i, z_nn])))
            oracle_d_list.append(float(np.mean(sub_o[r_i, o_nn])))
    test_metrics["within_c_local_dist@3"] = float(np.mean(local_d_list)) if local_d_list else float("nan")
    test_metrics["oracle_within_c_local_dist@3"] = float(np.mean(oracle_d_list)) if oracle_d_list else float("nan")
    test_metrics["within_c_local_regret@3"] = (
        test_metrics["within_c_local_dist@3"] - test_metrics["oracle_within_c_local_dist@3"]
        if local_d_list
        else float("nan")
    )

    np.save(run_path / "train_embeddings.npy", tr_emb)
    np.save(run_path / "test_embeddings.npy", te_emb)
    if saved_triplet_arrays is not None:
        np.savez_compressed(run_path / "triplet_reliability_snapshot.npz", **saved_triplet_arrays)
    if all_triplet_arrays:
        np.savez_compressed(
            run_path / "triplet_reliability.npz",
            **{key: np.concatenate([record[key] for record in all_triplet_arrays]) for key in all_triplet_arrays[0]},
        )

    elapsed = time.perf_counter() - t0
    peak_mb = float(torch.cuda.max_memory_allocated(device) / (1024.0 * 1024.0)) if device.type == "cuda" else 0.0

    summary = {
        "method": method,
        "mechanism": bundle.mechanism,
        "task_mode": bundle.task_mode,
        "metric": bundle.metric,
        "data_seed": int(bundle.data_seed),
        "train_seed": int(train_seed),
        "n_train_groups": int(bundle.n_train_groups),
        "anchors_per_group": int(bundle.anchors_per_group),
        "n_train": int(bundle.n_train),
        "history_length": int(bundle.history_length),
        "n_reps_used": int(r_eff),
        "mc_per_rep": int(bundle.mc_per_rep),
        "total_mc_budget": int(r_eff) * int(bundle.mc_per_rep),
        "point_dist_source": point_dist_source,
        "tau_temp": float(tau_temp),
        "gamma": float(gamma),
        "delta": float(delta),
        "selective_tau": float(selective_tau),
        "patch_size": int(p_size),
        "patch_stride": int(p_stride),
        "trainable_params": int(n_params),
        "best_epoch": int(best_epoch),
        "git_commit": _git_sha(),
        "dataset_hash": bundle.cache_key,
        "validation": val_metrics,
        "test": test_metrics,
        "telemetry": {
            "active_fraction_mean": float(np.mean(active_fracs)) if active_fracs else 0.0,
            "mean_weight": float(np.mean(mean_weights)) if mean_weights else 0.0,
            "train_order_err_mean": float(np.mean(order_errs)) if order_errs else float("nan"),
            "mean_grad_norm": float(np.mean(grad_norms)) if grad_norms else 0.0,
        },
        "runtime": {"total_sec": round(elapsed, 4), "peak_gpu_mb": round(peak_mb, 2)},
    }
    save_json(summary, metrics_path)
    return summary
