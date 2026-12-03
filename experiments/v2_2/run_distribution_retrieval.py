"""Phase 4 runner: Future conditional distribution retrieval & strictly proper probabilistic scoring."""

from __future__ import annotations

import json
import time
from typing import Any, Dict, List

import numpy as np
import pandas as pd
import torch
import yaml

from fdgnet.utils.config import PROJECT_ROOT
from fdgnet.v2.data.grouped_dataset import V2TorchDataset
from fdgnet.v2.training.evaluation import encode_v2_dataset
from fdgnet.v2_1.training.confirmatory_trainer import run_v2_1_model
from fdgnet.v2_2.metrics.finite_sample_distance import exact_w1_pair
from fdgnet.v2_2.oracle.finite_sample_oracle import build_v22_oracle
from fdgnet.v2_2.retrieval.future_distribution_retrieval import (
    build_retrieved_distribution,
    retrieve_topk_from_distance_matrix,
    retrieve_topk_neighbors,
)
from fdgnet.v2_2.retrieval.probabilistic_evaluation import (
    compute_conditional_distribution_metrics,
    compute_probabilistic_forecast_scores,
)
from fdgnet.v2_2.training.v22_trainer import (
    _sample_future_any,
    build_v22_uncertainty_bundle,
    run_v22_model,
)


def _compute_cross_oracle_w1(oracle_name: str, ub, seed: int = 42) -> np.ndarray:
    """Compute [N_test, N_train] Oracle W1 matrix (independent MC-C stream) for Oracle Neighbor upper bound."""
    oracle = build_v22_oracle(oracle_name, dependency_mode=ub.dependency_mode)
    tr = ub.bundle.train
    te = ub.bundle.test
    inv_s = (1.0 / np.maximum(ub.bundle.w1_scales, 1e-6))[None, None, :]
    m_ref = 32
    tr_clouds = np.stack(
        [(_sample_future_any(oracle, tr.history_raw[i], tr.condition_raw[i], m_ref, 7_000_000 + i * 29, tr.state_posterior[i]) * inv_s).reshape(m_ref, -1) for i in range(len(tr.history_raw))],
        axis=0,
    )
    te_clouds = np.stack(
        [(_sample_future_any(oracle, te.history_raw[i], te.condition_raw[i], m_ref, 7_500_000 + i * 29, te.state_posterior[i]) * inv_s).reshape(m_ref, -1) for i in range(len(te.history_raw))],
        axis=0,
    )
    dmat = np.zeros((len(te_clouds), len(tr_clouds)), dtype=np.float64)
    for q in range(len(te_clouds)):
        for i in range(len(tr_clouds)):
            dmat[q, i] = exact_w1_pair(te_clouds[q], tr_clouds[i], normalize_dim=True)
    return dmat


def _encode_v21_baseline_train_test(ub, cfg: dict, method: str, seed: int, run_dir) -> tuple[np.ndarray, np.ndarray]:
    """Run (or load) Raw / MSE / SSL baseline and return (train_embeddings, test_embeddings)."""
    run_cfg = {
        "project": cfg["project"],
        "model": cfg["model"],
        "training": cfg["training"],
        "loss": {"lambda_token": 1.0, "lambda_rank": 1.0, "lambda_dist": 0.0, "normalize_scales": True},
        "evaluation": {"precision_ks": [1, 3, 5], "local_w1_ks": [3]},
    }
    run_v2_1_model(ub.bundle, run_cfg, method=method, ablation="full", seed=seed, run_dir=run_dir, resume=True)
    te_emb = np.load(run_dir / "test_embeddings.npy")
    tr_emb_path = run_dir / "train_embeddings.npy"
    if tr_emb_path.exists():
        return np.load(tr_emb_path), te_emb

    if method == "raw_euclidean":
        tr_emb = np.concatenate(
            [ub.bundle.train.history_norm.reshape(len(ub.bundle.train.history_norm), -1), ub.bundle.train.condition_norm], axis=1
        ).astype(np.float32)
        te_emb_c = np.concatenate(
            [ub.bundle.test.history_norm.reshape(len(ub.bundle.test.history_norm), -1), ub.bundle.test.condition_norm], axis=1
        ).astype(np.float32)
        np.save(tr_emb_path, tr_emb)
        return tr_emb, te_emb_c

    # Reload best checkpoint to encode training library embeddings cleanly
    from fdgnet.models.mse_encoder import MSEEncoder
    from fdgnet.models.ssl_encoder import SSLEncoder
    from fdgnet.training.checkpoint import load_checkpoint
    from fdgnet.training.trainer import resolve_device

    dev = resolve_device(cfg["project"]["device"])
    mc = cfg["model"]
    sp = ub.bundle.spec
    if method == "mse_encoder":
        model = MSEEncoder(
            num_variables=sp.num_variables, history_length=sp.history_length, prediction_length=sp.prediction_length,
            condition_dim=sp.condition_dim, hidden_dim=mc["hidden_dim"], num_heads=mc["num_heads"],
            num_layers=mc["num_layers"], patch_size=mc["patch_size"], patch_stride=mc["patch_stride"], dropout=mc["dropout"],
        ).to(dev)
    else:
        model = SSLEncoder(
            num_variables=sp.num_variables, history_length=sp.history_length, condition_dim=sp.condition_dim,
            hidden_dim=mc["hidden_dim"], projection_dim=128, num_heads=mc["num_heads"],
            num_layers=mc["num_layers"], patch_size=mc["patch_size"], patch_stride=mc["patch_stride"], dropout=mc["dropout"],
        ).to(dev)
    load_checkpoint(run_dir / "best_model.pt", model, device=dev)
    tr_ds = V2TorchDataset(ub.bundle.train, ablation="full", ablation_seed=seed + 11)
    tr_emb = encode_v2_dataset(model, tr_ds, dev, batch_size=128)["embedding"]
    np.save(tr_emb_path, tr_emb)
    return tr_emb, te_emb


def main() -> None:
    cfg = yaml.safe_load((PROJECT_ROOT / "configs/v2_2/retrieval.yaml").read_text(encoding="utf-8"))
    rep_dir = PROJECT_ROOT / "reports/v2_2/phase_4"
    rep_dir.mkdir(parents=True, exist_ok=True)
    out_dir = PROJECT_ROOT / "outputs/v2_2/phase_4"
    out_dir.mkdir(parents=True, exist_ok=True)

    t0 = time.perf_counter()
    seeds = [int(s) for s in cfg["seeds"]]
    k_vals = [int(k) for k in cfg["retrieval_k"]]
    weightings = list(cfg["weightings"])

    ret_rows: List[Dict[str, Any]] = []
    prob_rows: List[Dict[str, Any]] = []
    cal_rows: List[Dict[str, Any]] = []

    for o_name in cfg["oracles"]:
        print(f"[Phase 4] Evaluating Conditional Distribution Retrieval on {o_name}...", flush=True)
        ub = build_v22_uncertainty_bundle(oracle_name=o_name, dependency_mode=cfg["dependency_mode"], **cfg["dataset"], seed=42)
        lib_futures = ub.bundle.train.future_observed_raw      # [N_train, T, D] strictly from training split!
        test_obs = ub.bundle.test.future_observed_raw          # [N_test, T, D]
        test_eval_mc = ub.bundle.test.mc_futures_eval          # [N_test, M_eval, T, D] independent Oracle test clouds
        scales = ub.bundle.w1_scales

        oracle_cross_w1 = _compute_cross_oracle_w1(o_name, ub, seed=42)

        # Collect per-seed embeddings for all 7 methods (including validated M2b_hard_ens_mean!)
        emb_bank: Dict[str, List[tuple[np.ndarray, np.ndarray]]] = {
            m: [] for m in ("raw_euclidean", "mse_encoder", "ssl_encoder", "v21_fdar_hard", "v22_fdar_ens_hard", "v22_fdar_wsoft")
        }
        for s in seeds:
            for bm in ("raw_euclidean", "mse_encoder", "ssl_encoder"):
                rdir = out_dir / "baselines" / o_name / bm / f"seed_{s}"
                emb_bank[bm].append(_encode_v21_baseline_train_test(ub, cfg, bm, seed=s, run_dir=rdir))
            # Reuse Phase 3 checkpoints directly (zero redundant training!)
            for tag, mkey, use_ens in [
                ("v21_fdar_hard", "M2_token_hard_rank", False),
                ("v22_fdar_ens_hard", "M2b_hard_ens_mean", True),
                ("v22_fdar_wsoft", "M4_token_wsoft_rank", False),
            ]:
                p3_dir = PROJECT_ROOT / "outputs/v2_2/phase_3/runs" / o_name / mkey / f"seed_{s}"
                run_v22_model(
                    ub,
                    cfg,
                    mkey if mkey != "M2b_hard_ens_mean" else "M2_token_hard_rank",
                    seed=s,
                    run_dir=p3_dir,
                    use_ensemble_mean_for_hard=use_ens,
                    resume=True,
                )
                emb_bank[tag].append((np.load(p3_dir / "train_embeddings.npy"), np.load(p3_dir / "test_embeddings.npy")))

        for k in k_vals:
            for wmode in weightings:
                # 1. Learned & baseline methods (mean across seeds)
                for meth in ("raw_euclidean", "mse_encoder", "ssl_encoder", "v21_fdar_hard", "v22_fdar_ens_hard", "v22_fdar_wsoft"):
                    dist_acc, prob_acc = [], []
                    for s_idx, (tr_e, te_e) in enumerate(emb_bank[meth]):
                        nbr_idx, nbr_w = retrieve_topk_neighbors(te_e, tr_e, k=k, weighting=wmode)
                        ret_f, ret_w = build_retrieved_distribution(nbr_idx, nbr_w, lib_futures)
                        dm = compute_conditional_distribution_metrics(ret_f, ret_w, test_eval_mc, scales, n_projections=64, seed=42 + s_idx)
                        pm = compute_probabilistic_forecast_scores(ret_f, ret_w, test_obs, scales)
                        dist_acc.append(dm)
                        prob_acc.append(pm)
                    d_mean = {kk: float(np.mean([x[kk] for x in dist_acc])) for kk in dist_acc[0]}
                    p_mean = {kk: float(np.mean([x[kk] for x in prob_acc])) for kk in prob_acc[0]}
                    ret_rows.append({"oracle": o_name, "method": meth, "k": k, "weighting": wmode, **d_mean})
                    prob_rows.append({"oracle": o_name, "method": meth, "k": k, "weighting": wmode, "energy_score": p_mean["energy_score"], "variogram_score": p_mean["variogram_score"], "crps": p_mean["crps"]})
                    cal_rows.append({"oracle": o_name, "method": meth, "k": k, "weighting": wmode, "coverage_80": p_mean["coverage_80"], "width_80": p_mean["width_80"], "cal_error_80": p_mean["cal_error_80"], "coverage_90": p_mean["coverage_90"], "width_90": p_mean["width_90"], "cal_error_90": p_mean["cal_error_90"]})

                # 2. Oracle Neighbor upper bound
                nbr_idx, nbr_w = retrieve_topk_from_distance_matrix(oracle_cross_w1, k=k, weighting=wmode)
                ret_f, ret_w = build_retrieved_distribution(nbr_idx, nbr_w, lib_futures)
                dm = compute_conditional_distribution_metrics(ret_f, ret_w, test_eval_mc, scales, n_projections=64, seed=42)
                pm = compute_probabilistic_forecast_scores(ret_f, ret_w, test_obs, scales)
                ret_rows.append({"oracle": o_name, "method": "oracle_neighbor", "k": k, "weighting": wmode, **dm})
                prob_rows.append({"oracle": o_name, "method": "oracle_neighbor", "k": k, "weighting": wmode, "energy_score": pm["energy_score"], "variogram_score": pm["variogram_score"], "crps": pm["crps"]})
                cal_rows.append({"oracle": o_name, "method": "oracle_neighbor", "k": k, "weighting": wmode, "coverage_80": pm["coverage_80"], "width_80": pm["width_80"], "cal_error_80": pm["cal_error_80"], "coverage_90": pm["coverage_90"], "width_90": pm["width_90"], "cal_error_90": pm["cal_error_90"]})

        # Log headline K=10 distance-weighted summary
        df_tmp = pd.DataFrame([r for r in ret_rows if r["oracle"] == o_name and r["k"] == 10 and r["weighting"] == "distance"])
        print(f"  [{o_name} K=10 distance-weighted] Conditional W1: " + ", ".join(f"{r['method']}={r['conditional_w1']:.4f}" for _, r in df_tmp.iterrows()), flush=True)

    df_ret = pd.DataFrame(ret_rows)
    df_prob = pd.DataFrame(prob_rows)
    df_cal = pd.DataFrame(cal_rows)

    df_ret.to_csv(rep_dir / "retrieval_metrics.csv", index=False)
    df_prob.to_csv(rep_dir / "probabilistic_scores.csv", index=False)
    df_cal.to_csv(rep_dir / "calibration_results.csv", index=False)
    (out_dir / "phase_4_summary.json").write_text(
        json.dumps({"total_sec": round(time.perf_counter() - t0, 2)}, indent=2), encoding="utf-8"
    )

    # Markdown report (focus on K=10 distance-weighted + full K sensitivity)
    m_k10 = df_ret[(df_ret["k"] == 10) & (df_ret["weighting"] == "distance")].merge(
        df_prob[(df_prob["k"] == 10) & (df_prob["weighting"] == "distance")], on=["oracle", "method", "k", "weighting"]
    ).merge(
        df_cal[(df_cal["k"] == 10) & (df_cal["weighting"] == "distance")], on=["oracle", "method", "k", "weighting"]
    )
    lines = [
        f"| `{r['oracle']}` | `{r['method']}` | {r['conditional_w1']:.4f} | {r['conditional_sliced_w1']:.4f} | {r['conditional_energy_distance']:.4f} | {r['energy_score']:.4f} | {r['variogram_score']:.4f} | {r['crps']:.4f} | {r['coverage_90']:.3f} (err {r['cal_error_90']:.3f}) |"
        for _, r in m_k10.iterrows()
    ]
    md = f"""# Phase 4 — Future Conditional Distribution Retrieval & Probabilistic Evaluation

## 1. Non-Leakage Retrieval Protocol
- 检索库严格仅来自训练集（`library = train.future_observed_raw`），测试查询绝不访问验证或测试未来轨迹。
- 比较 `K in {{3, 5, 10, 20, 50}}` 与 `uniform` / `distance` 两种核加权估计。
- Oracle 分布指标（Conditional $W_1$、Sliced $W_1$、Energy Distance）严格仅在具备独立高精 Oracle 测试云的合成基准上报告；严格适当概率评分（Energy Score、Variogram Score、CRPS、90% Coverage）对照单条真实未来轨迹计算。

## 2. Headline Comparison ($K=10$, Distance-Weighted Retrieval, 3 Seeds)

| Oracle | Method | Cond $W_1$ (↓) | Cond $SW_1$ (↓) | Cond Energy Dist (↓) | Energy Score (↓) | Variogram (↓) | CRPS (↓) | 90% Cov (Cal Err) |
|---|---|---:|---:|---:|---:|---:|---:|---:|
{chr(10).join(lines)}

完整 $K \\in \\{{3,5,10,20,50\\}}$ 与均匀/距离加权结果见 `retrieval_metrics.csv`、`probabilistic_scores.csv` 与 `calibration_results.csv`。
"""
    (rep_dir / "retrieval_results.md").write_text(md.strip() + "\n", encoding="utf-8")
    print(f"[Phase 4] Complete in {time.perf_counter()-t0:.1f}s! Reports written to {rep_dir}", flush=True)


if __name__ == "__main__":
    main()
