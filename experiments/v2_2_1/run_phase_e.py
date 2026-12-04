"""Phase E runner: Non-leakage Future Conditional Distribution Retrieval (Raw, MSE, SSL, M1, M2, M5, Oracle Reference)."""

from __future__ import annotations

import json
import time
from typing import Any, Dict, List

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, TensorDataset
import yaml

from fdgnet.models.mse_encoder import MSEEncoder
from fdgnet.models.ssl_encoder import SSLEncoder, augment_time_series, nt_xent_loss
from fdgnet.training.trainer import resolve_device
from fdgnet.utils.config import PROJECT_ROOT
from fdgnet.utils.seed import set_seed
from fdgnet.v2_2.retrieval.future_distribution_retrieval import (
    build_retrieved_distribution,
    retrieve_topk_from_distance_matrix,
    retrieve_topk_neighbors,
)
from fdgnet.v2_2_1.evaluation.retrieval_metrics import evaluate_retrieval_predictions
from fdgnet.v2_2_1.oracle.distance_estimation import debiased_sinkhorn_pairs
from fdgnet.v2_2_1.oracle.posterior_sampling import (
    build_v221_oracle,
    sample_posterior_mixture_futures,
)
from fdgnet.v2_2_1.training.v221_trainer import build_v221_dataset_bundle, train_and_eval_v221


def _train_baseline_history_only(bundle, cfg: dict, kind: str, seed: int, device: torch.device) -> tuple[np.ndarray, np.ndarray]:
    """Train MSE or SSL baseline strictly under History-Only mode (Z_i = f(X_i), zero Condition ID shortcut)."""
    set_seed(seed)
    tr_h = torch.from_numpy(bundle.train.history_norm.astype(np.float32))
    te_h = torch.from_numpy(bundle.test.history_norm.astype(np.float32))
    tr_c = torch.zeros((len(tr_h), bundle.condition_dim), dtype=torch.float32)
    te_c = torch.zeros((len(te_h), bundle.condition_dim), dtype=torch.float32)
    tr_u = torch.from_numpy(bundle.train.time_position.astype(np.float32))
    te_u = torch.from_numpy(bundle.test.time_position.astype(np.float32))
    tr_y = torch.from_numpy(bundle.train.future_observed_raw.astype(np.float32))

    if kind == "raw_history_knn":
        return tr_h.numpy().reshape(len(tr_h), -1), te_h.numpy().reshape(len(te_h), -1)

    mc = cfg["model"]
    tc = cfg["training"]
    if kind == "mse_knn":
        model = MSEEncoder(
            num_variables=bundle.num_variables, history_length=bundle.history_length,
            prediction_length=bundle.prediction_length, condition_dim=bundle.condition_dim,
            hidden_dim=mc["hidden_dim"], num_heads=mc["num_heads"], num_layers=mc["num_layers"],
            patch_size=mc["patch_size"], patch_stride=mc["patch_stride"], dropout=mc["dropout"],
        ).to(device)
    else:
        model = SSLEncoder(
            num_variables=bundle.num_variables, history_length=bundle.history_length,
            condition_dim=bundle.condition_dim, hidden_dim=mc["hidden_dim"], projection_dim=128,
            num_heads=mc["num_heads"], num_layers=mc["num_layers"],
            patch_size=mc["patch_size"], patch_stride=mc["patch_stride"], dropout=mc["dropout"],
        ).to(device)

    opt = torch.optim.AdamW(model.parameters(), lr=float(tc["lr"]), weight_decay=float(tc["weight_decay"]))
    ds = TensorDataset(tr_h, tr_c, tr_u, tr_y)
    loader = DataLoader(ds, batch_size=int(tc["batch_size"]), shuffle=True, drop_last=(kind == "ssl_knn"))
    for _ in range(int(tc["epochs"])):
        model.train()
        for h, c, u, y in loader:
            h, c, u, y = h.to(device), c.to(device), u.to(device), y.to(device)
            opt.zero_grad(set_to_none=True)
            if kind == "mse_knn":
                loss = F.mse_loss(model(h, c, u)["prediction"], y)
            else:
                h1, c1 = augment_time_series(h, c)
                h2, c2 = augment_time_series(h, c)
                loss = nt_xent_loss(model(h1, c1, u)["projection"], model(h2, c2, u)["projection"], temperature=float(tc["ssl_temperature"]))
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), float(tc["grad_clip"]))
            opt.step()

    model.eval()
    with torch.no_grad():
        tr_e = model(tr_h.to(device), tr_c.to(device), tr_u.to(device))["embedding"].cpu().numpy()
        te_e = model(te_h.to(device), te_c.to(device), te_u.to(device))["embedding"].cpu().numpy()
    return tr_e.astype(np.float32), te_e.astype(np.float32)


def _compute_oracle_cross_dist(bundle, device: torch.device) -> np.ndarray:
    """Compute [N_test, N_train] Oracle Distribution Reference distances (strictly independent MC-C3 stream)."""
    oracle = build_v221_oracle(bundle.mechanism, dependency_mode=bundle.dependency_mode, history_length=bundle.history_length)
    inv_s = (1.0 / np.maximum(bundle.w1_scales, 1e-6))[None, None, :]
    m_ref = 64
    tr_c = np.stack(
        [(sample_posterior_mixture_futures(oracle, bundle.train.history_raw[i], bundle.train.condition_raw[i], m_ref, 9_100_000 + i * 29, bundle.train.posterior[i]) * inv_s).reshape(m_ref, -1) for i in range(len(bundle.train.history_raw))],
        axis=0,
    )
    te_c = np.stack(
        [(sample_posterior_mixture_futures(oracle, bundle.test.history_raw[i], bundle.test.condition_raw[i], m_ref, 9_500_000 + i * 29, bundle.test.posterior[i]) * inv_s).reshape(m_ref, -1) for i in range(len(bundle.test.history_raw))],
        axis=0,
    )
    # Concatenate [te, tr] and evaluate cross pairs via GPU Debiased Sinkhorn
    n_te, n_tr = len(te_c), len(tr_c)
    both = np.concatenate([te_c, tr_c], axis=0)
    pi = np.repeat(np.arange(n_te, dtype=np.int64), n_tr)
    pj = np.tile(np.arange(n_te, n_te + n_tr, dtype=np.int64), n_te)
    vals = debiased_sinkhorn_pairs(both, pi, pj, reg=0.05, n_iters=45, device=device)
    return vals.reshape(n_te, n_tr)


def main() -> None:
    cfg = yaml.safe_load((PROJECT_ROOT / "configs/v2_2_1/retrieval.yaml").read_text(encoding="utf-8"))
    rep_dir = PROJECT_ROOT / "reports/v2_2_1/phase_e"
    rep_dir.mkdir(parents=True, exist_ok=True)
    device = resolve_device(cfg["project"]["device"])

    hp_path = PROJECT_ROOT / "reports/v2_2_1/phase_c/selected_hyperparams.json"
    sel_hp = json.loads(hp_path.read_text(encoding="utf-8")) if hp_path.exists() else {}

    t0 = time.perf_counter()
    seeds = [int(s) for s in cfg["seeds"]]
    k_vals = [int(k) for k in cfg["k_values"]]
    wmode = str(cfg["weighting"])
    imode = str(cfg["input_mode"])

    raw_rows: List[Dict[str, Any]] = []
    agg_rows: List[Dict[str, Any]] = []

    for mech in cfg["mechanisms"]:
        print(f"[Phase E | Retrieval] Mechanism={mech} (K={k_vals}, {wmode}-weighted, strictly non-leakage)...", flush=True)
        ub = build_v221_dataset_bundle(mechanism=mech, dependency_mode=cfg["dependency_mode"], **cfg["dataset"], seed=42)
        lib_f = ub.train.future_observed_raw  # Strictly from training library!
        te_obs = ub.test.future_observed_raw
        te_eval = ub.test.mc_futures_eval
        assert te_eval is not None
        scales = ub.w1_scales

        oracle_cross = _compute_oracle_cross_dist(ub, device=device)

        # Collect embeddings across seeds for all 6 learned/baseline methods
        emb_bank: Dict[str, List[tuple[np.ndarray, np.ndarray]]] = {
            m: [] for m in ("raw_history_knn", "mse_knn", "ssl_knn", "v22_global_fdar_M1", "v221_within_fdar_M2", "v221_selective_fdar_M5")
        }
        tau = float(sel_hp.get(mech, {}).get("selective_tau", 0.80))
        c_cfg = yaml.safe_load((PROJECT_ROOT / "configs/v2_2_1/ranking.yaml").read_text(encoding="utf-8"))

        for s in seeds:
            for bm in ("raw_history_knn", "mse_knn", "ssl_knn"):
                emb_bank[bm].append(_train_baseline_history_only(ub, cfg, bm, seed=s, device=device))
            for tag, mkey in [
                ("v22_global_fdar_M1", "M1_global_hard"),
                ("v221_within_fdar_M2", "M2_within_hard"),
                ("v221_selective_fdar_M5", "M5_selective_within"),
            ]:
                p_dir = PROJECT_ROOT / "checkpoints/v2_2_1/phase_c/runs" / mech / imode / mkey / f"seed_{s}"
                train_and_eval_v221(ub, c_cfg, mkey, seed=s, run_dir=p_dir, input_mode=imode, selective_tau=tau, resume=True)
                emb_bank[tag].append((np.load(p_dir / "train_embeddings.npy"), np.load(p_dir / "test_embeddings.npy")))

        for k in k_vals:
            for meth in ("raw_history_knn", "mse_knn", "ssl_knn", "v22_global_fdar_M1", "v221_within_fdar_M2", "v221_selective_fdar_M5"):
                per_s = []
                for s_idx, (tr_e, te_e) in enumerate(emb_bank[meth]):
                    nbr_i, nbr_w = retrieve_topk_neighbors(te_e, tr_e, k=k, weighting=wmode)
                    ret_f, ret_w = build_retrieved_distribution(nbr_i, nbr_w, lib_f)
                    ev = evaluate_retrieval_predictions(
                        ret_f, ret_w, te_eval, te_obs, scales, retrieved_indices=nbr_i, oracle_cross_dist=oracle_cross, seed=42 + s_idx
                    )
                    per_s.append(ev)
                    raw_rows.append({"mechanism": mech, "method": meth, "k": k, "seed": seeds[s_idx], **ev})
                agg_rows.append(
                    {"mechanism": mech, "method": meth, "k": k, **{kk: float(np.mean([x[kk] for x in per_s])) for kk in per_s[0]}}
                )

            # Oracle Distribution Retrieval Reference (explicitly labeled Reference, NOT theoretical upper bound!)
            nbr_i, nbr_w = retrieve_topk_from_distance_matrix(oracle_cross, k=k, weighting=wmode)
            ret_f, ret_w = build_retrieved_distribution(nbr_i, nbr_w, lib_f)
            ev_o = evaluate_retrieval_predictions(
                ret_f, ret_w, te_eval, te_obs, scales, retrieved_indices=nbr_i, oracle_cross_dist=oracle_cross, seed=42
            )
            agg_rows.append({"mechanism": mech, "method": "oracle_retrieval_reference", "k": k, **ev_o})

        df_k10 = pd.DataFrame([r for r in agg_rows if r["mechanism"] == mech and r["k"] == 10])
        print(
            f"  [{mech} K=10] CondW1: " + ", ".join(f"{r['method']}={r['conditional_w1']:.4f}" for _, r in df_k10.iterrows()),
            flush=True,
        )

    df_raw = pd.DataFrame(raw_rows)
    df_agg = pd.DataFrame(agg_rows)
    df_raw.to_csv(rep_dir / "retrieval_raw_per_seed.csv", index=False)
    df_agg.to_csv(rep_dir / "retrieval_summary.csv", index=False)

    k10 = df_agg[df_agg["k"] == 10]
    lines = [
        f"| `{r['mechanism']}` | `{r['method']}` | {r['conditional_w1']:.4f} | {r['conditional_sliced_w1']:.4f} | {r['conditional_energy_distance']:.4f} | {r['energy_score']:.4f} | {r['variogram_score']:.4f} | {r['crps']:.4f} | {r['coordinate_marginal_coverage_90']:.3f} | {r['topk_retrieval_accuracy']:.3f} |"
        for _, r in k10.iterrows()
    ]
    md = f"""# Phase E — Non-Leakage Future Conditional Distribution Retrieval Report

## 1. Strict Protocol Notes
- 检索库严格仅使用独立生成的训练集轨迹（无窗口重叠，无测试未来泄漏），统一 `History-Only` 编码器（禁止离散工况 ID 泄漏）。
- `oracle_retrieval_reference` 仅作为参考方法，不称为理论上界。
- `coordinate_marginal_coverage_90` 为逐坐标边际覆盖率，不等同于整条 120 维多变量轨迹的联合覆盖率。

## 2. Headline Results ($K = 10$, Distance-Weighted Retrieval, 3 Seeds)

| Mechanism | Method | Cond $W_1$ (↓) | Cond $SW_1$ (↓) | Cond Energy (↓) | Energy Score (↓) | Variogram (↓) | CRPS (↓) | Coord Marg Cov90 | Top-10 Ret Acc |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
{chr(10).join(lines)}

完整 $K \\in \\{{5, 10, 20\\}}$ 及逐 Seed 原始数据见 `retrieval_summary.csv` 与 `retrieval_raw_per_seed.csv`。
"""
    (rep_dir / "retrieval_report.md").write_text(md.strip() + "\n", encoding="utf-8")
    print(f"[Phase E] Complete in {time.perf_counter()-t0:.1f}s! Reports saved in {rep_dir}", flush=True)


if __name__ == "__main__":
    main()
