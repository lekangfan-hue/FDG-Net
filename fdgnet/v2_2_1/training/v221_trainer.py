"""Phase C/D/E: Condition-Aware FDAR Trainer enforcing Condition Shortcut Control & consistent distance backends.

Key design guarantees:
1. Reuses V1/V2.2 DGCE architecture unchanged (zero added layers/tokens).
2. Condition Shortcut Control (Section 4.2):
   - Discrete `group_id` is NEVER passed to DGCE; used ONLY for triplet sampling & stratified evaluation.
   - `input_mode == 'history_only'` (Primary Model): zeroes condition vector before DGCE so Z_i = f_theta(X_i).
   - `input_mode == 'history_plus_continuous_c'` (Ablation): passes continuous normalized C_i alongside X_i.
3. Consistent Distance Backend (Section 12 Rule #8):
   - Explicitly parameterized (`exact_w1_lsa` or `debiased_sinkhorn`), NEVER silently switching mid-sweep.
4. Fair MC Budget Support:
   - Supports single-draw M, fixed-budget ensemble (R batches of B/R averaged), or multi-rep confidence q_ijk.
5. Full M5 Selective Triplet Telemetry:
   - Records kept/dropped fraction, within-C train ranking error, per-condition supervision count, and grad norm.
"""

from __future__ import annotations

from dataclasses import dataclass
import json
from pathlib import Path
import subprocess
import time
from typing import Any, Dict, List, Optional, Tuple, Union

import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset

from fdgnet.data.preprocessing import DescriptorStandardizer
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
from fdgnet.v2_2_1.losses.within_condition_ranking import V221FDARObjective
from fdgnet.v2_2_1.oracle.distance_estimation import debiased_sinkhorn_pairs, exact_w1_pairs
from fdgnet.v2_2_1.oracle.posterior_sampling import (
    build_v221_oracle,
    compute_exact_posterior,
    sample_posterior_mixture_futures,
)
from fdgnet.v2_2_1.sampling.condition_triplet_sampler import ConditionGroupBatchSampler


def _git_sha() -> str:
    try:
        return subprocess.check_output(["git", "rev-parse", "--short", "HEAD"], cwd=PROJECT_ROOT, text=True).strip()
    except Exception:
        return "unknown"


@dataclass
class V221Split:
    history_raw: np.ndarray        # [N, H, D]
    condition_raw: np.ndarray      # [N, q]
    time_position: np.ndarray      # [N, 1]
    future_observed_raw: np.ndarray  # [N, T, D]
    history_norm: np.ndarray
    condition_norm: np.ndarray
    group_id: np.ndarray           # [N] discrete condition group ID (NEVER passed to encoder!)
    true_state: np.ndarray         # [N] eval-only metadata
    posterior: np.ndarray          # [N, K] exact Bayesian posterior
    descriptors_norm: Dict[str, np.ndarray]
    dist_matrix: np.ndarray        # [N, N] primary distance matrix (or mean across R)
    dist_reps: Optional[np.ndarray]  # [R, N, N] independent MC distance replicates (train/val)
    mc_futures_eval: Optional[np.ndarray]  # [N, M_eval, T, D] independent test MC cloud for Local W1 & Retrieval
    mc_stream_seed: int


@dataclass
class V221DatasetBundle:
    mechanism: str
    dependency_mode: str
    history_length: int
    prediction_length: int
    num_variables: int
    condition_dim: int
    n_train: int
    mc_per_rep: int
    n_reps: int
    mc_test_ref: int
    distance_backend: str  # "exact_w1_lsa" | "debiased_sinkhorn"
    w1_scales: np.ndarray
    w1_norm_factor: float
    train: V221Split
    validation: V221Split
    test: V221Split
    cache_key: str
    provenance: Dict[str, Any]


class _V221TorchDataset(Dataset):
    """Yields observable inputs strictly enforcing Condition Shortcut Control (`history_only` zeroes C)."""

    def __init__(self, split: V221Split, input_mode: str = "history_only") -> None:
        if input_mode not in ("history_only", "history_plus_continuous_c"):
            raise ValueError(f"Unknown input_mode '{input_mode}'")
        self.split = split
        self.input_mode = input_mode
        self.desc_keys = sorted(split.descriptors_norm.keys())

    def __len__(self) -> int:
        return int(self.split.history_norm.shape[0])

    def __getitem__(self, idx: int) -> Dict[str, Any]:
        c_vec = (
            np.zeros_like(self.split.condition_norm[idx], dtype=np.float32)
            if self.input_mode == "history_only"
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


def _compute_dist_matrix(
    mc_clouds: np.ndarray,
    scales: np.ndarray,
    backend: str,
    sinkhorn_reg: float = 0.05,
    device: Optional[torch.device] = None,
    group_ids: Optional[np.ndarray] = None,
) -> np.ndarray:
    """Compute symmetric [N, N] distance matrix using the explicitly specified backend (zero silent switching).

    When `group_ids` is provided, computes only within-condition pairs (`group_ids[i] == group_ids[j]`),
    which is 100% mathematically identical for M2/M5 within-condition ranking while avoiding O(N^2) cross-pair cost.
    """
    n, m, T, D = mc_clouds.shape
    inv_s = (1.0 / np.maximum(scales, 1e-6))[None, None, None, :]
    flat = (mc_clouds * inv_s).reshape(n, m, T * D).astype(np.float32)
    pi, pj = np.triu_indices(n, k=1)
    if group_ids is not None:
        wmask = group_ids[pi] == group_ids[pj]
        pi, pj = pi[wmask], pj[wmask]
    if backend == "exact_w1_lsa":
        vals = exact_w1_pairs(flat, pi, pj, normalize_dim=True, max_workers=12)
    elif backend == "debiased_sinkhorn":
        vals = debiased_sinkhorn_pairs(flat, pi, pj, reg=sinkhorn_reg, n_iters=50, device=device, normalize_dim=True)
    else:
        raise ValueError(f"Unknown distance_backend '{backend}'")
    mat = np.zeros((n, n), dtype=np.float32)
    mat[pi, pj] = vals.astype(np.float32)
    mat[pj, pi] = vals.astype(np.float32)
    return mat


def build_v221_dataset_bundle(
    mechanism: str,
    dependency_mode: str = "joint",
    history_length: int = 48,
    prediction_length: int = 24,
    n_train_groups: int = 20,
    n_val_groups: int = 6,
    n_test_groups: int = 8,
    anchors_per_group: int = 12,
    mc_per_rep: int = 64,
    n_reps: int = 10,
    mc_test_ref: int = 256,
    distance_backend: str = "debiased_sinkhorn",
    sinkhorn_reg: float = 0.05,
    seed: int = 42,
    cache_dir: Optional[Path] = None,
    within_condition_pairs_only: bool = False,
) -> V221DatasetBundle:
    """Generate (or load cached) V2.2.1 grouped dataset with strictly isolated Train/Val/Test MC streams."""
    oracle = build_v221_oracle(
        mechanism=mechanism,
        dependency_mode=dependency_mode,
        history_length=history_length,
        prediction_length=prediction_length,
    )
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    n_tr = int(n_train_groups) * int(anchors_per_group)
    n_va = int(n_val_groups) * int(anchors_per_group)
    n_te = int(n_test_groups) * int(anchors_per_group)

    prov = {
        "v": "v2_2_1_ds_v1",
        "mechanism": mechanism,
        "dependency_mode": dependency_mode,
        "history_length": int(history_length),
        "prediction_length": int(prediction_length),
        "n_train_groups": int(n_train_groups),
        "n_val_groups": int(n_val_groups),
        "n_test_groups": int(n_test_groups),
        "anchors_per_group": int(anchors_per_group),
        "mc_per_rep": int(mc_per_rep),
        "n_reps": int(n_reps),
        "mc_test_ref": int(mc_test_ref),
        "distance_backend": distance_backend,
        "sinkhorn_reg": float(sinkhorn_reg),
        "seed": int(seed),
    }
    if within_condition_pairs_only:
        prov["within_condition_pairs_only"] = True
    ckey = config_hash(prov)
    croot = cache_dir or (PROJECT_ROOT / "outputs/cache_v2_2_1")
    croot.mkdir(parents=True, exist_ok=True)
    cpath = croot / f"{mechanism}_H{history_length}_N{n_tr}_M{mc_per_rep}_R{n_reps}_{distance_backend}_{ckey[:10]}.npz"

    def _gen_inputs(n_groups: int, rng_s: np.random.Generator):
        nt = n_groups * anchors_per_group
        hs = np.zeros((nt, oracle.H, oracle.D), dtype=np.float32)
        cs = np.zeros((nt, oracle.q), dtype=np.float32)
        us = np.full((nt, 1), 0.5, dtype=np.float32)
        gids = np.zeros(nt, dtype=np.int64)
        sts = np.zeros(nt, dtype=np.int64)
        futs = np.zeros((nt, oracle.T, oracle.D), dtype=np.float32)
        idx = 0
        for g in range(n_groups):
            cg = rng_s.normal(0.0, 1.0, size=(oracle.q,)).astype(np.float32)
            st_order = [k % oracle.K for k in range(anchors_per_group)]
            rng_s.shuffle(st_order)
            for sk in st_order:
                hi = oracle.sample_history(sk, 1, rng_s)[0]
                hs[idx] = hi
                cs[idx] = cg
                gids[idx] = g
                sts[idx] = sk
                futs[idx] = oracle.sample_observed_future(hi, cg, sk, rng_s)
                idx += 1
        post = compute_exact_posterior(oracle, hs).astype(np.float32)
        return hs, cs, us, gids, sts, futs, post

    if cpath.exists():
        z = np.load(cpath, allow_pickle=False)
        tr_h, tr_c, tr_u, tr_g, tr_s, tr_f, tr_p = z["tr_h"], z["tr_c"], z["tr_u"], z["tr_g"], z["tr_s"], z["tr_f"], z["tr_p"]
        va_h, va_c, va_u, va_g, va_s, va_f, va_p = z["va_h"], z["va_c"], z["va_u"], z["va_g"], z["va_s"], z["va_f"], z["va_p"]
        te_h, te_c, te_u, te_g, te_s, te_f, te_p = z["te_h"], z["te_c"], z["te_u"], z["te_g"], z["te_s"], z["te_f"], z["te_p"]
        w1_scales = z["w1_scales"]
        tr_reps = z["tr_reps"]
        va_reps = z["va_reps"]
        te_dist = z["te_dist"]
        te_eval_mc = z["te_eval_mc"]
        tr_descs = {k: z[f"tr_desc_{k}"] for k in ("location", "temporal", "coupling", "tail_mode")}
        va_descs = {k: z[f"va_desc_{k}"] for k in ("location", "temporal", "coupling", "tail_mode")}
        te_descs = {k: z[f"te_desc_{k}"] for k in ("location", "temporal", "coupling", "tail_mode")}
    else:
        rng_tr = np.random.default_rng(int(seed) + 111)
        rng_va = np.random.default_rng(int(seed) + 222)
        rng_te = np.random.default_rng(int(seed) + 333)
        tr_h, tr_c, tr_u, tr_g, tr_s, tr_f, tr_p = _gen_inputs(n_train_groups, rng_tr)
        va_h, va_c, va_u, va_g, va_s, va_f, va_p = _gen_inputs(n_val_groups, rng_va)
        te_h, te_c, te_u, te_g, te_s, te_f, te_p = _gen_inputs(n_test_groups, rng_te)

        # Train MC-A rep 0 -> scales
        tr_mc0 = np.stack(
            [sample_posterior_mixture_futures(oracle, tr_h[i], tr_c[i], mc_per_rep, 100_000 + i * 31, tr_p[i]) for i in range(n_tr)],
            axis=0,
        )
        w1_scales = np.maximum(tr_mc0.reshape(-1, oracle.D).std(axis=0), 1e-4).astype(np.float32)

        # Independent descriptor streams per split
        tr_mc_d = np.stack(
            [sample_posterior_mixture_futures(oracle, tr_h[i], tr_c[i], mc_per_rep, 1_500_000 + i * 31, tr_p[i]) for i in range(n_tr)],
            axis=0,
        )
        tr_descs = compute_batch_oracle_descriptors(tr_mc_d, scales=w1_scales)

        tr_g_mask = tr_g if within_condition_pairs_only else None
        va_g_mask = va_g if within_condition_pairs_only else None
        tr_reps = np.zeros((int(n_reps), n_tr, n_tr), dtype=np.float32)
        tr_reps[0] = _compute_dist_matrix(
            tr_mc0, w1_scales, backend=distance_backend, sinkhorn_reg=sinkhorn_reg, device=device, group_ids=tr_g_mask
        )
        for r in range(1, int(n_reps)):
            off = 100_000 + r * 50_000
            mc_r = np.stack(
                [sample_posterior_mixture_futures(oracle, tr_h[i], tr_c[i], mc_per_rep, off + i * 31, tr_p[i]) for i in range(n_tr)],
                axis=0,
            )
            tr_reps[r] = _compute_dist_matrix(
                mc_r, w1_scales, backend=distance_backend, sinkhorn_reg=sinkhorn_reg, device=device, group_ids=tr_g_mask
            )

        # Strictly independent Validation MC-B stream
        va_mc_d = np.stack(
            [sample_posterior_mixture_futures(oracle, va_h[i], va_c[i], mc_per_rep, 3_500_000 + i * 31, va_p[i]) for i in range(n_va)],
            axis=0,
        )
        va_descs = compute_batch_oracle_descriptors(va_mc_d, scales=w1_scales)
        n_va_reps = min(int(n_reps), 5)
        va_reps = np.zeros((n_va_reps, n_va, n_va), dtype=np.float32)
        for r in range(n_va_reps):
            off = 3_000_000 + r * 50_000
            mc_r = np.stack(
                [sample_posterior_mixture_futures(oracle, va_h[i], va_c[i], mc_per_rep, off + i * 31, va_p[i]) for i in range(n_va)],
                axis=0,
            )
            va_reps[r] = _compute_dist_matrix(
                mc_r, w1_scales, backend=distance_backend, sinkhorn_reg=sinkhorn_reg, device=device, group_ids=va_g_mask
            )

        # Strictly independent high-precision Test Oracle Mixture Reference (MC-C1) + independent Eval Cloud (MC-C2)
        te_mc_ref = np.stack(
            [sample_posterior_mixture_futures(oracle, te_h[i], te_c[i], mc_test_ref, 6_000_000 + i * 31, te_p[i]) for i in range(n_te)],
            axis=0,
        )
        te_dist = _compute_dist_matrix(te_mc_ref, w1_scales, backend=distance_backend, sinkhorn_reg=sinkhorn_reg, device=device)
        te_eval_mc = np.stack(
            [sample_posterior_mixture_futures(oracle, te_h[i], te_c[i], min(mc_test_ref, 128), 7_000_000 + i * 31, te_p[i]) for i in range(n_te)],
            axis=0,
        )
        te_descs = compute_batch_oracle_descriptors(te_eval_mc, scales=w1_scales)

        save_d = dict(
            tr_h=tr_h, tr_c=tr_c, tr_u=tr_u, tr_g=tr_g, tr_s=tr_s, tr_f=tr_f, tr_p=tr_p,
            va_h=va_h, va_c=va_c, va_u=va_u, va_g=va_g, va_s=va_s, va_f=va_f, va_p=va_p,
            te_h=te_h, te_c=te_c, te_u=te_u, te_g=te_g, te_s=te_s, te_f=te_f, te_p=te_p,
            w1_scales=w1_scales, tr_reps=tr_reps, va_reps=va_reps, te_dist=te_dist, te_eval_mc=te_eval_mc,
        )
        for k in ("location", "temporal", "coupling", "tail_mode"):
            save_d[f"tr_desc_{k}"] = tr_descs[k]
            save_d[f"va_desc_{k}"] = va_descs[k]
            save_d[f"te_desc_{k}"] = te_descs[k]
        np.savez_compressed(cpath, **save_d)

    stdz = V2Standardizer().fit(tr_h, tr_c, tr_f)
    desc_stdz = DescriptorStandardizer().fit(tr_descs)

    tr_d0 = tr_reps[0]
    pi_n, pj_n = np.triu_indices(n_tr, k=1)
    if within_condition_pairs_only:
        wm = tr_g[pi_n] == tr_g[pj_n]
        pi_n, pj_n = pi_n[wm], pj_n[wm]
    w1_norm = max(float(np.median(tr_d0[pi_n, pj_n])), 1e-4)

    tr_split = V221Split(
        history_raw=tr_h, condition_raw=tr_c, time_position=tr_u, future_observed_raw=tr_f,
        history_norm=stdz.transform_history(tr_h), condition_norm=stdz.transform_condition(tr_c),
        group_id=tr_g, true_state=tr_s, posterior=tr_p, descriptors_norm=desc_stdz.transform(tr_descs),
        dist_matrix=tr_d0, dist_reps=tr_reps, mc_futures_eval=None, mc_stream_seed=100_000,
    )
    va_split = V221Split(
        history_raw=va_h, condition_raw=va_c, time_position=va_u, future_observed_raw=va_f,
        history_norm=stdz.transform_history(va_h), condition_norm=stdz.transform_condition(va_c),
        group_id=va_g, true_state=va_s, posterior=va_p, descriptors_norm=desc_stdz.transform(va_descs),
        dist_matrix=va_reps[0], dist_reps=va_reps, mc_futures_eval=None, mc_stream_seed=3_000_000,
    )
    te_split = V221Split(
        history_raw=te_h, condition_raw=te_c, time_position=te_u, future_observed_raw=te_f,
        history_norm=stdz.transform_history(te_h), condition_norm=stdz.transform_condition(te_c),
        group_id=te_g, true_state=te_s, posterior=te_p, descriptors_norm=desc_stdz.transform(te_descs),
        dist_matrix=te_dist, dist_reps=None, mc_futures_eval=te_eval_mc, mc_stream_seed=6_000_000,
    )
    return V221DatasetBundle(
        mechanism=mechanism,
        dependency_mode=dependency_mode,
        history_length=oracle.H,
        prediction_length=oracle.T,
        num_variables=oracle.D,
        condition_dim=oracle.q,
        n_train=n_tr,
        mc_per_rep=int(mc_per_rep),
        n_reps=int(n_reps),
        mc_test_ref=int(mc_test_ref),
        distance_backend=distance_backend,
        w1_scales=w1_scales,
        w1_norm_factor=w1_norm,
        train=tr_split,
        validation=va_split,
        test=te_split,
        cache_key=ckey,
        provenance=prov,
    )


@torch.no_grad()
def _encode_split(model: DGCE, ds: _V221TorchDataset, device: torch.device, batch_size: int = 128) -> np.ndarray:
    model.eval()
    loader = DataLoader(ds, batch_size=batch_size, shuffle=False)
    embs = []
    for batch in loader:
        h = batch["history"].to(device)
        c = batch["condition"].to(device)
        u = batch["time_position"].to(device)
        embs.append(model.encode(h, c, u)["embedding"].cpu().numpy())
    return np.concatenate(embs, axis=0).astype(np.float32)


def train_and_eval_v221(
    bundle: V221DatasetBundle,
    cfg: Dict[str, Any],
    method: str,
    seed: int,
    run_dir: Union[str, Path],
    input_mode: str = "history_only",
    lambda_cross: float = 0.25,
    selective_tau: float = 0.80,
    use_ensemble_mean_dist: bool = False,
    n_reps_use: Optional[int] = None,
    resume: bool = True,
) -> Dict[str, Any]:
    """Train & evaluate one V2.2.1 Condition-Aware FDAR model (M1-M5) with full telemetry & resume safety."""
    run_path = Path(run_dir)
    metrics_path = run_path / "metrics.json"
    if resume and metrics_path.exists() and (run_path / "test_embeddings.npy").exists():
        return json.loads(metrics_path.read_text(encoding="utf-8"))

    t0 = time.perf_counter()
    set_seed(int(seed))
    run_path.mkdir(parents=True, exist_ok=True)
    device = resolve_device(cfg.get("project", {}).get("device", "cuda"))
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)

    model_cfg = cfg["model"]
    train_cfg = cfg["training"]
    loss_cfg = cfg.get("loss", {})
    save_config(
        {
            "cfg": cfg,
            "method": method,
            "seed": int(seed),
            "input_mode": input_mode,
            "lambda_cross": float(lambda_cross),
            "selective_tau": float(selective_tau),
            "use_ensemble_mean_dist": bool(use_ensemble_mean_dist),
            "n_reps_use": n_reps_use,
        },
        run_path / "config.yaml",
    )

    tr_ds = _V221TorchDataset(bundle.train, input_mode=input_mode)
    va_ds = _V221TorchDataset(bundle.validation, input_mode=input_mode)
    te_ds = _V221TorchDataset(bundle.test, input_mode=input_mode)

    gpb = int(train_cfg.get("groups_per_batch", 4))
    tr_sampler = ConditionGroupBatchSampler(bundle.train.group_id, groups_per_batch=gpb, shuffle=True, seed=int(seed))
    va_sampler = ConditionGroupBatchSampler(bundle.validation.group_id, groups_per_batch=gpb, shuffle=False, seed=int(seed))
    tr_loader = DataLoader(tr_ds, batch_sampler=tr_sampler)
    va_loader = DataLoader(va_ds, batch_sampler=va_sampler)

    desc_dims = {k: int(v.shape[1]) for k, v in bundle.train.descriptors_norm.items()}
    # Ensure patch_size fits short history H=12 cleanly when running Phase D H-sweeps
    p_size = int(model_cfg.get("patch_size", 8))
    p_stride = int(model_cfg.get("patch_stride", 4))
    if bundle.history_length < p_size * 2:
        p_size, p_stride = 4, 2

    model = DGCE(
        num_variables=bundle.num_variables,
        history_length=bundle.history_length,
        condition_dim=bundle.condition_dim,
        descriptor_dims=desc_dims,
        hidden_dim=int(model_cfg.get("hidden_dim", 128)),
        num_heads=int(model_cfg.get("num_heads", 4)),
        num_layers=int(model_cfg.get("num_layers", 2)),
        patch_size=p_size,
        patch_stride=p_stride,
        dropout=float(model_cfg.get("dropout", 0.1)),
        active_tokens=model_cfg.get("active_tokens", ["location", "temporal", "coupling", "tail_mode"]),
    ).to(device)
    n_params = count_trainable_parameters(model)

    epochs = int(train_cfg.get("epochs", 35))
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

    criterion = V221FDARObjective(
        method=method,
        lambda_token=float(loss_cfg.get("lambda_token", 1.0)),
        lambda_rank=float(loss_cfg.get("lambda_rank", 1.0)),
        lambda_cross=float(lambda_cross),
        selective_tau=float(selective_tau),
        margin=float(loss_cfg.get("margin", 0.15)),
        min_gap=float(loss_cfg.get("min_gap", 0.05)),
        triplets_per_batch=int(loss_cfg.get("triplets_per_batch", 256)),
        softplus_scale=float(loss_cfg.get("softplus_scale", 4.0)),
        normalize_scales=bool(loss_cfg.get("normalize_scales", True)),
    ).to(device)

    nf = max(float(bundle.w1_norm_factor), 1e-4)
    assert bundle.train.dist_reps is not None and bundle.validation.dist_reps is not None
    r_eff = min(int(n_reps_use), bundle.train.dist_reps.shape[0]) if n_reps_use else bundle.train.dist_reps.shape[0]
    tr_reps_t = torch.as_tensor(bundle.train.dist_reps[:r_eff] / nf, dtype=torch.float32, device=device)
    va_reps_t = torch.as_tensor(bundle.validation.dist_reps / nf, dtype=torch.float32, device=device)

    tr_dist_t = tr_reps_t.mean(dim=0) if use_ensemble_mean_dist else tr_reps_t[0]
    va_dist_t = va_reps_t.mean(dim=0) if use_ensemble_mean_dist else va_reps_t[0]

    csv_logger = CSVLogger(run_path / "train_history.csv")
    best_ckpt = run_path / "best_model.pt"
    last_ckpt = run_path / "last_model.pt"

    best_val_score = -999.0
    best_epoch = 0
    no_improve = 0
    epoch_times: List[float] = []
    # M5 telemetry accumulators
    kept_fracs, drop_fracs, train_order_errs, grad_norms = [], [], [], []
    per_cond_sup: Dict[int, int] = {}

    for epoch in range(1, epochs + 1):
        ep_t0 = time.perf_counter()
        tr_sampler.set_epoch(epoch)
        model.train()
        tr_losses = []

        for batch in tr_loader:
            h = batch["history"].to(device)
            c = batch["condition"].to(device)
            u = batch["time_position"].to(device)
            idx = batch["index"].to(device)
            gids = batch["group_id"].to(device)
            descs = {k: v.to(device) for k, v in batch["descriptors"].items()}

            optimizer.zero_grad(set_to_none=True)
            out = model.encode(h, c, u)
            d_sub = tr_dist_t[idx][:, idx]
            r_sub = tr_reps_t[:, idx][:, :, idx]
            loss_d = criterion(out, descs, d_sub, gids, dist_reps_batch=r_sub)
            loss = loss_d["total_loss"]
            loss.backward()
            if grad_clip > 0:
                gn = float(torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip).item())
            else:
                gn = 0.0
            optimizer.step()

            tr_losses.append(float(loss.item()))
            grad_norms.append(gn)
            train_order_errs.append(float(loss_d["order_err"].item()))
            if "selective_stats" in loss_d:
                st = loss_d["selective_stats"]
                kept_fracs.append(st.kept_fraction)
                drop_fracs.append(st.dropped_fraction)
                for gk, cnt in st.per_condition_kept.items():
                    per_cond_sup[gk] = per_cond_sup.get(gk, 0) + int(cnt)

        scheduler.step()

        # Validation monitoring strictly on Validation split (using Val Within-C Spearman + loss)
        model.eval()
        va_losses = []
        with torch.no_grad():
            for batch in va_loader:
                h = batch["history"].to(device)
                c = batch["condition"].to(device)
                u = batch["time_position"].to(device)
                idx = batch["index"].to(device)
                gids = batch["group_id"].to(device)
                descs = {k: v.to(device) for k, v in batch["descriptors"].items()}
                out = model.encode(h, c, u)
                va_l = criterion(out, descs, va_dist_t[idx][:, idx], gids, dist_reps_batch=va_reps_t[:, idx][:, :, idx])["total_loss"]
                va_losses.append(float(va_l.item()))

        va_emb = _encode_split(model, va_ds, device)
        va_geom = compute_v221_geometry_metrics(
            va_emb, bundle.validation.dist_matrix, bundle.validation.group_id, compute_local_w1=False, seed=seed
        )
        va_score = float(va_geom["within_c_spearman"]) if np.isfinite(va_geom["within_c_spearman"]) else -float(np.mean(va_losses))

        tr_m = float(np.mean(tr_losses)) if tr_losses else 0.0
        va_m = float(np.mean(va_losses)) if va_losses else 0.0
        epoch_times.append(time.perf_counter() - ep_t0)
        csv_logger.log(
            {"epoch": epoch, "lr": float(optimizer.param_groups[0]["lr"]), "train_loss": tr_m, "val_loss": va_m, "val_within_c_spearman": va_score}
        )

        if va_score > best_val_score + 1e-5:
            best_val_score = va_score
            best_epoch = epoch
            no_improve = 0
            save_checkpoint(best_ckpt, model, cfg, epoch, va_score)
        else:
            no_improve += 1
            if no_improve >= patience:
                break

    save_checkpoint(last_ckpt, model, cfg, epoch, va_score)
    if best_ckpt.exists():
        load_checkpoint(best_ckpt, model, device=device)

    tr_emb = _encode_split(model, tr_ds, device)
    va_emb = _encode_split(model, va_ds, device)
    te_emb = _encode_split(model, te_ds, device)

    val_metrics = compute_v221_geometry_metrics(
        va_emb, bundle.validation.dist_matrix, bundle.validation.group_id, compute_local_w1=False, seed=seed
    )
    test_metrics = compute_v221_geometry_metrics(
        te_emb,
        bundle.test.dist_matrix,
        bundle.test.group_id,
        mc_futures_eval=bundle.test.mc_futures_eval,
        w1_scales=bundle.w1_scales,
        compute_local_w1=True,
        seed=seed,
    )

    peak_gpu_mb = float(torch.cuda.max_memory_allocated(device) / (1024.0 * 1024.0)) if device.type == "cuda" else 0.0
    elapsed = time.perf_counter() - t0
    runtime_info = {
        "total_sec": round(elapsed, 4),
        "epochs_run": len(epoch_times),
        "mean_epoch_sec": round(float(np.mean(epoch_times)), 4) if epoch_times else 0.0,
        "peak_gpu_mb": round(peak_gpu_mb, 2),
    }

    np.save(run_path / "train_embeddings.npy", tr_emb)
    np.save(run_path / "test_embeddings.npy", te_emb)
    save_json(runtime_info, run_path / "runtime.json")

    selective_telemetry = {
        "kept_fraction": float(np.mean(kept_fracs)) if kept_fracs else 1.0,
        "dropped_fraction": float(np.mean(drop_fracs)) if drop_fracs else 0.0,
        "train_within_c_order_err": float(np.mean(train_order_errs)) if train_order_errs else float("nan"),
        "mean_grad_norm": float(np.mean(grad_norms)) if grad_norms else 0.0,
        "per_condition_effective_supervision": {str(k): int(v) for k, v in sorted(per_cond_sup.items())},
    }

    summary = {
        "method": method,
        "mechanism": bundle.mechanism,
        "input_mode": input_mode,
        "distance_backend": bundle.distance_backend,
        "n_train": bundle.n_train,
        "mc_per_rep": bundle.mc_per_rep,
        "n_reps_used": int(r_eff),
        "use_ensemble_mean_dist": bool(use_ensemble_mean_dist),
        "lambda_cross": float(lambda_cross),
        "selective_tau": float(selective_tau),
        "seed": int(seed),
        "best_epoch": int(best_epoch),
        "best_val_within_c_spearman": float(best_val_score),
        "trainable_params": int(n_params),
        "git_commit": _git_sha(),
        "dataset_hash": bundle.cache_key,
        "validation": val_metrics,
        "test": test_metrics,
        "selective_telemetry": selective_telemetry,
        "runtime": runtime_info,
    }
    save_json(summary, metrics_path)
    return summary
