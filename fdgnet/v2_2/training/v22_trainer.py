"""Phase 3: V2.2 Uncertainty-Aware FDAR Trainer with independent Train/Val/Test MC streams & R-replicate confidence."""

from __future__ import annotations

from dataclasses import dataclass
import json
from pathlib import Path
import subprocess
import time
from typing import Any, Dict, List, Optional, Sequence, Tuple, Union

import numpy as np
import torch
from torch.utils.data import DataLoader

from fdgnet.data.preprocessing import DescriptorStandardizer
from fdgnet.models.dgce import DGCE
from fdgnet.oracle.descriptors import compute_batch_oracle_descriptors
from fdgnet.oracle.empirical_w1 import compute_pairwise_w1_matrix
from fdgnet.training.checkpoint import load_checkpoint, save_checkpoint, save_json
from fdgnet.training.trainer import resolve_device
from fdgnet.utils.config import PROJECT_ROOT, config_hash, save_config
from fdgnet.utils.logger import CSVLogger
from fdgnet.utils.seed import set_seed
from fdgnet.v2.data.grouped_dataset import V2GroupedBundle, V2SplitData, V2TorchDataset
from fdgnet.v2.data.preprocessing import V2Standardizer
from fdgnet.v2.oracle.conditional_sampler import sample_future_conditional as v2_sample_future
from fdgnet.v2.oracle.history_state_oracle import HistoryStateOracle
from fdgnet.v2.oracle.state_posterior import compute_state_posterior
from fdgnet.v2.training.evaluation import encode_v2_dataset
from fdgnet.v2_1.models.token_ablation import count_trainable_parameters
from fdgnet.v2_1.training.confirmatory_trainer import _evaluate_v2_1_split
from fdgnet.v2_2.losses.uncertainty_aware_fdar import UncertaintyAwareFDARLoss, V22_METHOD_SPECS
from fdgnet.v2_2.metrics.distance_uncertainty import safe_kendall
from fdgnet.v2_2.metrics.finite_sample_distance import exact_w1_pairs, sinkhorn_w1_pairs
from fdgnet.v2_2.oracle.finite_sample_oracle import build_v22_oracle
from fdgnet.v2_2.oracle.garch_posterior import StationaryGARCHOracle
from fdgnet.v2_2.oracle.posterior_reference import compute_posterior_calibration_metrics


def _git_commit() -> str:
    try:
        return subprocess.check_output(["git", "rev-parse", "--short", "HEAD"], cwd=PROJECT_ROOT, text=True).strip()
    except Exception:
        return "unknown"


@dataclass
class V22UncertaintyBundle:
    """V2.2 dataset bundle with strictly isolated Train/Val/Test MC streams and R-replicate training distances."""

    oracle_name: str
    dependency_mode: str
    n_train: int
    mc_train: int
    mc_test: int
    n_reps: int
    bundle: V2GroupedBundle
    train_dist_reps: np.ndarray  # [R, N_train, N_train] independent MC-A replicates (Exact LSA or Sinkhorn)
    val_dist_reps: np.ndarray    # [R_val, N_val, N_val] independent MC-B replicates
    dist_backend: str            # "exact_lsa" | "sinkhorn_gpu"
    provenance: Dict[str, Any]


def _sample_future_any(oracle: Any, hist: np.ndarray, cond: np.ndarray, n_mc: int, seed: int, posterior: np.ndarray) -> np.ndarray:
    if isinstance(oracle, HistoryStateOracle):
        return v2_sample_future(oracle, hist, cond, n_mc=n_mc, seed=seed, posterior=posterior)
    return oracle.sample_future_conditional(hist, cond, n_mc=n_mc, seed=seed, posterior=posterior)


def _compute_posterior_any(oracle: Any, histories: np.ndarray) -> np.ndarray:
    if isinstance(oracle, StationaryGARCHOracle):
        return oracle.compute_posterior_with_method(histories, method="stationary_marginal")
    if isinstance(oracle, HistoryStateOracle):
        return compute_state_posterior(oracle, histories)
    return oracle.compute_posterior(histories)


def _pairwise_dist_matrix(
    mc_futures: np.ndarray,
    scales: np.ndarray,
    backend: str = "exact_lsa",
    device: Optional[torch.device] = None,
) -> np.ndarray:
    """Compute symmetric [N, N] pairwise W1 matrix from [N, M, T, D] clouds."""
    n, m, T, D = mc_futures.shape
    inv_s = (1.0 / np.maximum(scales, 1e-6))[None, None, None, :]
    flat = (mc_futures * inv_s).reshape(n, m, T * D).astype(np.float32)
    pi, pj = np.triu_indices(n, k=1)
    if backend == "exact_lsa":
        vals = exact_w1_pairs(flat, pi, pj, normalize_dim=True, max_workers=12)
    else:
        vals = sinkhorn_w1_pairs(flat, pi, pj, reg=0.05, n_iters=45, device=device, normalize_dim=True)
    mat = np.zeros((n, n), dtype=np.float32)
    mat[pi, pj] = vals.astype(np.float32)
    mat[pj, pi] = vals.astype(np.float32)
    return mat


def build_v22_uncertainty_bundle(
    oracle_name: str,
    dependency_mode: str = "joint",
    n_train_groups: int = 20,
    n_val_groups: int = 6,
    n_test_groups: int = 8,
    anchors_per_group: int = 12,
    mc_train: int = 64,
    mc_val: int = 64,
    mc_test: int = 128,
    n_train_reps: int = 20,
    n_val_reps: int = 10,
    seed: int = 42,
    cache_dir: Optional[Path] = None,
) -> V22UncertaintyBundle:
    """Build (or load cached) V2.2 bundle with strictly isolated Train/Val/Test MC streams and R replicates.

    Uses Exact LSA for N <= 512 and GPU Sinkhorn (explicitly tagged 'sinkhorn_gpu') only when N > 512.
    """
    oracle = build_v22_oracle(oracle_name, dependency_mode=dependency_mode)
    n_train = int(n_train_groups) * int(anchors_per_group)
    n_val = int(n_val_groups) * int(anchors_per_group)
    n_test = int(n_test_groups) * int(anchors_per_group)
    backend = "exact_lsa" if (n_train <= 256 and mc_train <= 128) else "sinkhorn_gpu"
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    key_payload = {
        "v": "v2_2_unc_v1",
        "oracle_name": oracle_name,
        "dependency_mode": dependency_mode,
        "n_train_groups": int(n_train_groups),
        "n_val_groups": int(n_val_groups),
        "n_test_groups": int(n_test_groups),
        "anchors_per_group": int(anchors_per_group),
        "mc_train": int(mc_train),
        "mc_val": int(mc_val),
        "mc_test": int(mc_test),
        "n_train_reps": int(n_train_reps),
        "n_val_reps": int(n_val_reps),
        "backend": backend,
        "seed": int(seed),
    }
    ckey = config_hash(key_payload)
    croot = cache_dir or (PROJECT_ROOT / "outputs/cache_v2_2")
    croot.mkdir(parents=True, exist_ok=True)
    cpath = croot / f"{oracle_name}_{dependency_mode}_N{n_train}_M{mc_train}_{ckey[:10]}.npz"

    def _gen_split_inputs(n_groups: int, rng_s: np.random.Generator):
        n_tot = n_groups * anchors_per_group
        hs = np.zeros((n_tot, oracle.H, oracle.D), dtype=np.float32)
        cs = np.zeros((n_tot, oracle.q), dtype=np.float32)
        us = np.full((n_tot, 1), 0.5, dtype=np.float32)
        gids = np.zeros(n_tot, dtype=np.int64)
        sts = np.zeros(n_tot, dtype=np.int64)
        futs = np.zeros((n_tot, oracle.T, oracle.D), dtype=np.float32)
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
        post = _compute_posterior_any(oracle, hs).astype(np.float32)
        return hs, cs, us, gids, sts, futs, post

    if cpath.exists():
        z = np.load(cpath, allow_pickle=False)
        tr_h, tr_c, tr_u, tr_g, tr_s, tr_f, tr_p = z["tr_h"], z["tr_c"], z["tr_u"], z["tr_g"], z["tr_s"], z["tr_f"], z["tr_p"]
        va_h, va_c, va_u, va_g, va_s, va_f, va_p = z["va_h"], z["va_c"], z["va_u"], z["va_g"], z["va_s"], z["va_f"], z["va_p"]
        te_h, te_c, te_u, te_g, te_s, te_f, te_p = z["te_h"], z["te_c"], z["te_u"], z["te_g"], z["te_s"], z["te_f"], z["te_p"]
        w1_scales = z["w1_scales"]
        tr_reps = z["tr_reps"]
        va_reps = z["va_reps"]
        te_w1 = z["te_w1"]
        te_eval_mc = z["te_eval_mc"]
        tr_descs = {k: z[f"tr_desc_{k}"] for k in ("location", "temporal", "coupling", "tail_mode")}
        va_descs = {k: z[f"va_desc_{k}"] for k in ("location", "temporal", "coupling", "tail_mode")}
        te_descs = {k: z[f"te_desc_{k}"] for k in ("location", "temporal", "coupling", "tail_mode")}
    else:
        rng_tr = np.random.default_rng(int(seed) + 101)
        rng_va = np.random.default_rng(int(seed) + 202)
        rng_te = np.random.default_rng(int(seed) + 303)
        tr_h, tr_c, tr_u, tr_g, tr_s, tr_f, tr_p = _gen_split_inputs(n_train_groups, rng_tr)
        va_h, va_c, va_u, va_g, va_s, va_f, va_p = _gen_split_inputs(n_val_groups, rng_va)
        te_h, te_c, te_u, te_g, te_s, te_f, te_p = _gen_split_inputs(n_test_groups, rng_te)

        # Draw MC-A rep 0 for train scales + descriptors
        tr_mc0 = np.stack(
            [_sample_future_any(oracle, tr_h[i], tr_c[i], mc_train, 100_000 + i * 31, tr_p[i]) for i in range(n_train)],
            axis=0,
        )
        w1_scales = np.maximum(tr_mc0.reshape(-1, oracle.D).std(axis=0), 1e-4).astype(np.float32)

        # Independent MC-A-desc stream for training descriptors
        tr_mc_desc = np.stack(
            [_sample_future_any(oracle, tr_h[i], tr_c[i], mc_train, 1_500_000 + i * 31, tr_p[i]) for i in range(n_train)],
            axis=0,
        )
        tr_descs = compute_batch_oracle_descriptors(tr_mc_desc, scales=w1_scales)

        # R strictly independent MC-A distance replicates for training (rep 0 = tr_mc0 used by single-draw Hard baseline!)
        tr_reps = np.zeros((int(n_train_reps), n_train, n_train), dtype=np.float32)
        tr_reps[0] = _pairwise_dist_matrix(tr_mc0, w1_scales, backend=backend, device=device)
        for r in range(1, int(n_train_reps)):
            offset = 100_000 + r * 50_000
            mc_r = np.stack(
                [_sample_future_any(oracle, tr_h[i], tr_c[i], mc_train, offset + i * 31, tr_p[i]) for i in range(n_train)],
                axis=0,
            )
            tr_reps[r] = _pairwise_dist_matrix(mc_r, w1_scales, backend=backend, device=device)

        # Strictly independent MC-B validation replicates + descriptors
        va_mc_desc = np.stack(
            [_sample_future_any(oracle, va_h[i], va_c[i], mc_val, 2_900_000 + i * 31, va_p[i]) for i in range(n_val)],
            axis=0,
        )
        va_descs = compute_batch_oracle_descriptors(va_mc_desc, scales=w1_scales)
        va_reps = np.zeros((int(n_val_reps), n_val, n_val), dtype=np.float32)
        for r in range(int(n_val_reps)):
            offset = 2_000_000 + r * 50_000
            mc_r = np.stack(
                [_sample_future_any(oracle, va_h[i], va_c[i], mc_val, offset + i * 31, va_p[i]) for i in range(n_val)],
                axis=0,
            )
            va_reps[r] = _pairwise_dist_matrix(mc_r, w1_scales, backend="exact_lsa", device=device)

        # Strictly independent high-precision MC-C test reference (ALWAYS Exact LSA!) + MC-C2 eval clouds
        te_mc_ref = np.stack(
            [_sample_future_any(oracle, te_h[i], te_c[i], mc_test, 4_000_000 + i * 31, te_p[i]) for i in range(n_test)],
            axis=0,
        )
        te_w1 = _pairwise_dist_matrix(te_mc_ref, w1_scales, backend="exact_lsa", device=device)
        te_eval_mc = np.stack(
            [_sample_future_any(oracle, te_h[i], te_c[i], mc_test, 5_000_000 + i * 31, te_p[i]) for i in range(n_test)],
            axis=0,
        )
        te_descs = compute_batch_oracle_descriptors(te_eval_mc, scales=w1_scales)

        save_dict = dict(
            tr_h=tr_h, tr_c=tr_c, tr_u=tr_u, tr_g=tr_g, tr_s=tr_s, tr_f=tr_f, tr_p=tr_p,
            va_h=va_h, va_c=va_c, va_u=va_u, va_g=va_g, va_s=va_s, va_f=va_f, va_p=va_p,
            te_h=te_h, te_c=te_c, te_u=te_u, te_g=te_g, te_s=te_s, te_f=te_f, te_p=te_p,
            w1_scales=w1_scales, tr_reps=tr_reps, va_reps=va_reps, te_w1=te_w1, te_eval_mc=te_eval_mc,
        )
        for k in ("location", "temporal", "coupling", "tail_mode"):
            save_dict[f"tr_desc_{k}"] = tr_descs[k]
            save_dict[f"va_desc_{k}"] = va_descs[k]
            save_dict[f"te_desc_{k}"] = te_descs[k]
        np.savez_compressed(cpath, **save_dict)

    stdz = V2Standardizer().fit(tr_h, tr_c, tr_f)
    desc_stdz = DescriptorStandardizer().fit(tr_descs)

    def _split(h, c, u, g, s, f, p, w1_m, d_raw, mc_ev, seeds_d) -> V2SplitData:
        return V2SplitData(
            history_raw=h,
            condition_raw=c,
            time_position=u,
            future_observed_raw=f,
            history_norm=stdz.transform_history(h),
            condition_norm=stdz.transform_condition(c),
            future_observed_norm=stdz.transform_future(f),
            true_state=s,
            state_posterior=p,
            group_id=g,
            anchor_id=np.arange(len(h), dtype=np.int64),
            mc_futures_eval=mc_ev,
            descriptors_raw=d_raw,
            descriptors_norm=desc_stdz.transform(d_raw),
            w1_matrix=w1_m,
            posterior_diagnostics=compute_posterior_calibration_metrics(p, s),
            mc_seeds=seeds_d,
        )

    tr_w1_single = tr_reps[0]
    va_w1_single = va_reps[0]
    iu = np.triu_indices(n_train, k=1)
    w1_norm = float(np.median(tr_w1_single[iu]))

    class _ShimSpec:
        def __init__(self) -> None:
            self.mechanism = oracle_name
            self.dependency_mode = dependency_mode
            self.history_length = oracle.H
            self.prediction_length = oracle.T
            self.num_variables = oracle.D
            self.condition_dim = oracle.q

        def to_dict(self) -> Dict[str, Any]:
            return dict(key_payload)

    dummy_eval = np.zeros((1, 1, oracle.T, oracle.D), dtype=np.float32)
    bundle = V2GroupedBundle(
        cache_key=ckey,
        cache_path=cpath,
        spec=_ShimSpec(),  # type: ignore[arg-type]
        metadata=key_payload,
        w1_scales=w1_scales,
        w1_norm_factor=max(w1_norm, 1e-4),
        standardizer=stdz,
        desc_standardizer=desc_stdz,
        train=_split(tr_h, tr_c, tr_u, tr_g, tr_s, tr_f, tr_p, tr_w1_single, tr_descs, dummy_eval, {"mc_train": 100_000}),
        validation=_split(va_h, va_c, va_u, va_g, va_s, va_f, va_p, va_w1_single, va_descs, dummy_eval, {"mc_val": 2_000_000}),
        test=_split(te_h, te_c, te_u, te_g, te_s, te_f, te_p, te_w1, te_descs, te_eval_mc, {"mc_test": 4_000_000}),
    )
    return V22UncertaintyBundle(
        oracle_name=oracle_name,
        dependency_mode=dependency_mode,
        n_train=n_train,
        mc_train=int(mc_train),
        mc_test=int(mc_test),
        n_reps=int(n_train_reps),
        bundle=bundle,
        train_dist_reps=tr_reps,
        val_dist_reps=va_reps,
        dist_backend=backend,
        provenance=key_payload,
    )


def run_v22_model(
    u_bundle: V22UncertaintyBundle,
    cfg: Dict[str, Any],
    method_name: str,
    seed: int,
    run_dir: Union[str, Path],
    method_override: Optional[Dict[str, Any]] = None,
    use_ensemble_mean_for_hard: bool = False,
    n_reps_override: Optional[int] = None,
    resume: bool = True,
) -> Dict[str, Any]:
    """Train & evaluate one V2.2 DGCE model (M1-M5) with full provenance, best+last checkpoints, and resume."""
    run_path = Path(run_dir)
    metrics_path = run_path / "metrics.json"
    pairs_path = run_path / "test_group_pairs.npz"
    if resume and metrics_path.exists() and pairs_path.exists():
        return json.loads(metrics_path.read_text(encoding="utf-8"))

    t0 = time.perf_counter()
    set_seed(int(seed))
    run_path.mkdir(parents=True, exist_ok=True)

    bundle = u_bundle.bundle
    device = resolve_device(cfg.get("project", {}).get("device", "cuda"))
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)

    m_spec = dict(V22_METHOD_SPECS[method_name]) if method_name in V22_METHOD_SPECS else {}
    if method_override:
        m_spec.update(method_override)

    save_config({"cfg": cfg, "method_name": method_name, "method_spec": m_spec, "seed": int(seed)}, run_path / "config.yaml")

    tr_ds = V2TorchDataset(bundle.train, ablation="full", ablation_seed=int(seed) + 11)
    va_ds = V2TorchDataset(bundle.validation, ablation="full", ablation_seed=int(seed) + 22)
    te_ds = V2TorchDataset(bundle.test, ablation="full", ablation_seed=int(seed) + 33)

    model_cfg = cfg["model"]
    train_cfg = cfg["training"]
    desc_dims = {k: int(v.shape[1]) for k, v in bundle.train.descriptors_norm.items()}

    # Strictly reuse V1/V2.1 DGCE backbone without rewriting architecture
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

    n_params = count_trainable_parameters(model)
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

    criterion = UncertaintyAwareFDARLoss(
        ranking_mode=str(m_spec.get("ranking_mode", "soft")),
        lambda_token=float(m_spec.get("lambda_token", 1.0)),
        lambda_rank=float(m_spec.get("lambda_rank", 1.0)),
        lambda_dist=float(m_spec.get("lambda_dist", 0.0)),
        weight_mode=str(m_spec.get("weight_mode", "linear")),
        soft_temperature=float(m_spec.get("soft_temperature", 0.25)),
        ranking_margin=float(m_spec.get("ranking_margin", 0.15)),
        ranking_min_gap=float(m_spec.get("ranking_min_gap", 0.10)),
        triplets_per_batch=int(m_spec.get("triplets_per_batch", 256)),
        normalize_scales=bool(m_spec.get("normalize_scales", True)),
        smooth_q=bool(m_spec.get("smooth_q", True)),
    ).to(device)

    nf = max(float(bundle.w1_norm_factor), 1e-4)
    r_use = min(int(n_reps_override), u_bundle.train_dist_reps.shape[0]) if n_reps_override else u_bundle.train_dist_reps.shape[0]
    tr_reps_t = torch.as_tensor(u_bundle.train_dist_reps[:r_use] / nf, dtype=torch.float32, device=device)
    va_reps_t = torch.as_tensor(u_bundle.val_dist_reps / nf, dtype=torch.float32, device=device)

    if use_ensemble_mean_for_hard:
        tr_w1_t = tr_reps_t.mean(dim=0)
        va_w1_t = va_reps_t.mean(dim=0)
    else:
        tr_w1_t = tr_reps_t[0]
        va_w1_t = va_reps_t[0]

    csv_logger = CSVLogger(run_path / "train_history.csv")
    best_ckpt = run_path / "best_model.pt"
    last_ckpt = run_path / "last_model.pt"

    best_val_loss = float("inf")
    best_epoch = 0
    no_improve = 0
    epoch_times = []

    for epoch in range(1, epochs + 1):
        ep_t0 = time.perf_counter()
        model.train()
        tr_losses = []
        for batch in tr_loader:
            h = batch["history"].to(device)
            c = batch["condition"].to(device)
            u = batch["time_position"].to(device)
            idx = batch["index"].to(device)
            descs = {k: v.to(device) for k, v in batch["descriptors"].items()}

            optimizer.zero_grad(set_to_none=True)
            out = model.encode(h, c, u)
            w1_sub = tr_w1_t[idx][:, idx]
            reps_sub = tr_reps_t[:, idx][:, :, idx]
            loss = criterion(out, descs, w1_sub, dist_reps_batch=reps_sub)["total_loss"]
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
                idx = batch["index"].to(device)
                descs = {k: v.to(device) for k, v in batch["descriptors"].items()}
                out = model.encode(h, c, u)
                w1_sub = va_w1_t[idx][:, idx]
                reps_sub = va_reps_t[:, idx][:, :, idx]
                va_l = criterion(out, descs, w1_sub, dist_reps_batch=reps_sub)["total_loss"]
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

    save_checkpoint(last_ckpt, model, cfg, epoch, -va_m)
    if best_ckpt.exists():
        load_checkpoint(best_ckpt, model, device=device)

    tr_enc = encode_v2_dataset(model, tr_ds, device, batch_size=batch_size * 2)
    va_enc = encode_v2_dataset(model, va_ds, device, batch_size=batch_size * 2)
    te_enc = encode_v2_dataset(model, te_ds, device, batch_size=batch_size * 2)

    val_m, _ = _evaluate_v2_1_split(
        va_enc["embedding"], bundle.validation, bundle.w1_scales, pred_descriptors=va_enc["descriptors"], compute_local_w1=False, seed=seed
    )
    test_m, test_pairs = _evaluate_v2_1_split(
        te_enc["embedding"], bundle.test, bundle.w1_scales, pred_descriptors=te_enc["descriptors"], compute_local_w1=True, seed=seed
    )
    # Add Pooled Within-C Kendall tau
    gids = sorted({int(k.split("_")[0][1:]) for k in test_pairs if k.endswith("_z")})
    if gids:
        z_all = np.concatenate([test_pairs[f"g{g}_z"] for g in gids])
        o_all = np.concatenate([test_pairs[f"g{g}_o"] for g in gids])
        test_m["pooled_within_c_kendall"] = safe_kendall(z_all, o_all)
    else:
        test_m["pooled_within_c_kendall"] = float("nan")

    peak_gpu_mb = float(torch.cuda.max_memory_allocated(device) / (1024.0 * 1024.0)) if device.type == "cuda" else 0.0
    elapsed = time.perf_counter() - t0
    runtime_info = {
        "total_sec": round(elapsed, 4),
        "epochs_run": len(epoch_times),
        "mean_epoch_sec": round(float(np.mean(epoch_times)), 4) if epoch_times else 0.0,
        "peak_gpu_mb": round(peak_gpu_mb, 2),
    }

    np.save(run_path / "train_embeddings.npy", tr_enc["embedding"])
    np.save(run_path / "test_embeddings.npy", te_enc["embedding"])
    np.savez_compressed(pairs_path, **test_pairs)
    save_json(runtime_info, run_path / "runtime.json")

    summary = {
        "method": method_name,
        "method_spec": m_spec,
        "oracle_name": u_bundle.oracle_name,
        "dependency_mode": u_bundle.dependency_mode,
        "n_train": u_bundle.n_train,
        "mc_train": u_bundle.mc_train,
        "mc_test": u_bundle.mc_test,
        "n_reps_used": int(r_use),
        "dist_backend": u_bundle.dist_backend,
        "seed": int(seed),
        "best_epoch": int(best_epoch),
        "best_val_loss": float(best_val_loss),
        "git_commit": _git_commit(),
        "dataset_hash": bundle.cache_key,
        "oracle_hash": config_hash(u_bundle.provenance),
        "model_hash": config_hash({"method": method_name, "m_spec": m_spec, "model_cfg": model_cfg}),
        "trainable_params": int(n_params),
        "embedding_dim": int(te_enc["embedding"].shape[1]),
        "validation": val_m,
        "test": test_m,
        "runtime": runtime_info,
    }
    save_json(summary, metrics_path)
    return summary
