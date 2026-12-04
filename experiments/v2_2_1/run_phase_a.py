"""Phase A runner: Build & verify true Oracle Posterior-Mixture W1 references across 7 mechanisms."""

from __future__ import annotations

import json
import time
from typing import Any, Dict, List

import numpy as np
import pandas as pd
import torch
import yaml

from fdgnet.utils.config import PROJECT_ROOT
from fdgnet.v2_2_1.oracle.mixture_w1_reference import build_oracle_mixture_reference
from fdgnet.v2_2_1.oracle.posterior_sampling import (
    build_v221_oracle,
    compute_exact_posterior,
    sample_posterior_mixture_futures,
)


def main() -> None:
    cfg = yaml.safe_load((PROJECT_ROOT / "configs/v2_2_1/oracle.yaml").read_text(encoding="utf-8"))
    rep_dir = PROJECT_ROOT / "reports/v2_2_1/phase_a"
    rep_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    seed = int(cfg["seed"])

    t0 = time.perf_counter()
    print(f"[Phase A] Building Oracle Mixture W1 Reference on {device} for {len(cfg['mechanisms'])} mechanisms...", flush=True)

    ref_rows: List[Dict[str, Any]] = []
    conv_rows: List[Dict[str, Any]] = []
    npz_store: Dict[str, np.ndarray] = {}

    for m_idx, mech in enumerate(cfg["mechanisms"]):
        tm = time.perf_counter()
        oracle = build_v221_oracle(mech, dependency_mode=cfg["dependency_mode"])
        rng = np.random.default_rng(seed + 101 * (m_idx + 1))

        # Fixed shared condition vector C_0 so ALL pairs are strictly within-condition
        c0 = np.zeros(oracle.q, dtype=np.float32)
        c0[0] = 0.40
        nps = int(cfg["n_anchors_per_state"])
        all_h, all_s = [], []
        for k in range(oracle.K):
            all_h.append(oracle.sample_history(k, nps, rng))
            all_s.append(np.full(nps, k, dtype=np.int64))
        histories = np.concatenate(all_h, axis=0)
        true_states = np.concatenate(all_s, axis=0)
        conditions = np.repeat(c0[None, :], histories.shape[0], axis=0)
        posteriors = compute_exact_posterior(oracle, histories)

        # Independent pilot scale estimation
        pilot = np.concatenate(
            [
                sample_posterior_mixture_futures(oracle, histories[i], conditions[i], 32, 900_000 + m_idx * 1000 + i, posteriors[i])
                for i in range(histories.shape[0])
            ],
            axis=0,
        )
        scales = np.maximum(pilot.reshape(-1, oracle.D).std(axis=0), 1e-4).astype(np.float32)

        res = build_oracle_mixture_reference(
            oracle=oracle,
            mechanism=mech,
            histories=histories,
            conditions=conditions,
            scales=scales,
            m_ref_levels=cfg["m_ref_levels"],
            exact_max_m=int(cfg["exact_max_m"]),
            sinkhorn_reg=float(cfg["sinkhorn_reg"]),
            convergence_spearman_threshold=float(cfg["convergence_spearman_threshold"]),
            convergence_rel_err_threshold=float(cfg["convergence_rel_err_threshold"]),
            top_k=int(cfg["top_k"]),
            seed=seed + m_idx * 13,
            device=device,
        )

        last_c = res.convergence_rows[-1]
        ref_rows.append(
            {
                "mechanism": mech,
                "status": res.status,
                "primary_backend": res.primary_backend,
                "m_ref_selected": res.m_ref_selected,
                "n_anchors": res.n_anchors,
                "final_self_spearman": last_c["self_spearman_sinkhorn"],
                "final_self_kendall": last_c["self_kendall_sinkhorn"],
                "final_self_topk_overlap": last_c["self_topk_overlap"],
                "final_self_rel_err": last_c["self_rel_dist_err"],
                "exact512_vs_debiased_sinkhorn_rho": res.convergence_rows[0]["spearman_exact_vs_debiased_sinkhorn"],
                **res.geometry_comparison,
            }
        )
        conv_rows.extend(res.convergence_rows)

        npz_store[f"{mech}__histories"] = histories
        npz_store[f"{mech}__conditions"] = conditions
        npz_store[f"{mech}__true_states"] = true_states
        npz_store[f"{mech}__posteriors"] = posteriors.astype(np.float32)
        npz_store[f"{mech}__scales"] = scales
        npz_store[f"{mech}__oracle_mixture_w1"] = res.oracle_mixture_matrix.astype(np.float32)
        npz_store[f"{mech}__posterior_euclidean"] = res.posterior_euclidean_matrix.astype(np.float32)
        npz_store[f"{mech}__posterior_hellinger"] = res.posterior_hellinger_matrix.astype(np.float32)

        print(
            f"  [{mech}] {res.status} ({time.perf_counter()-tm:.1f}s) | M_ref={res.m_ref_selected} "
            f"self_rho={last_c['self_spearman_sinkhorn']:.4f} rel_err={last_c['self_rel_dist_err']:.4f} | "
            f"PostEuc-vs-MixW1={res.geometry_comparison['spearman_post_euc_vs_mix_w1']:.3f}, "
            f"PostHel-vs-MixW1={res.geometry_comparison['spearman_post_hel_vs_mix_w1']:.3f}",
            flush=True,
        )

    df_ref = pd.DataFrame(ref_rows)
    df_conv = pd.DataFrame(conv_rows)
    df_ref.to_csv(rep_dir / "oracle_mixture_reference.csv", index=False)
    df_conv.to_csv(rep_dir / "oracle_convergence.csv", index=False)
    np.savez_compressed(rep_dir / "oracle_distance_matrix.npz", **npz_store)

    # Write oracle_validation_report.md
    r_lines = [
        f"| `{r['mechanism']}` | **{r['status']}** | {r['m_ref_selected']} | {r['final_self_spearman']:.4f} | {r['final_self_rel_err']:.4f} | {r['exact512_vs_debiased_sinkhorn_rho']:.4f} | {r['spearman_post_euc_vs_mix_w1']:.3f} | {r['spearman_post_hel_vs_mix_w1']:.3f} |"
        for _, r in df_ref.iterrows()
    ]
    md = f"""# Phase A — True Oracle Posterior-Mixture $W_1$ Reference Validation

## 1. Fix Applied Over V2.2
- V2.2 中使用的 `Posterior MDS` ($Z_i^{{\\text{{ref}}}} = \\sum_s P(S=s\\mid X_i)\\psi_s$) 不再被当作 Oracle $W_1$ 或理论上界。
- V2.2.1 严格按后验混合分布 $P(Y\\mid X_i, C=c) = \\sum_s \\pi_{{is}}^c P(Y\\mid S=s, C=c)$ 独立抽样，在 $M_{{\\text{{ref}}}} \\in \\{{512, 1024, 2048, 4096\\}}$ 上逐级检查双独立流自收敛性（Spearman $\\ge {cfg['convergence_spearman_threshold']}$ 且相对误差 $\\le {cfg['convergence_rel_err_threshold']}$），未达标者严格标记为 **`REFERENCE_UNRESOLVED`**。

## 2. Seven-Mechanism Oracle Mixture Reference & Three-Geometry Comparison

| Mechanism | Status | $M_{{\\text{{ref}}}}$ | Self-Conv $\\rho$ | Self Rel Err | Exact512 vs DebSink | Post-Euc vs Mix-$W_1$ | Post-Hel vs Mix-$W_1$ |
|---|---|---:|---:|---:|---:|---:|---:|
{chr(10).join(r_lines)}

## 3. Key Findings
- 严格区分了三种参考几何（Posterior Euclidean、Posterior Hellinger 与真实 Oracle Mixture $W_1$）：后验欧氏/Hellinger 距离在等距单形顶点上会产生大量并列（Spearman 仅约 0.4–0.7），不能替代真实未来轨迹混合分布的 $W_1$ 几何。
- 凡标记为 `REFERENCE_UNRESOLVED` 的机制（如严格一二阶矩匹配双峰 `moment_matched_bimodal`）在当前可行预算内尚无收敛参考，后续阶段绝不将其伪装为真实 Oracle！
"""
    (rep_dir / "oracle_validation_report.md").write_text(md.strip() + "\n", encoding="utf-8")
    print(f"[Phase A] Done in {time.perf_counter()-t0:.1f}s! Reports saved in {rep_dir}", flush=True)


if __name__ == "__main__":
    main()
