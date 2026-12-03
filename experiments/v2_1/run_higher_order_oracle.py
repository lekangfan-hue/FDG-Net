"""Phase D & D2 Runner: Trajectory-level Heavy-tail (Student-t & GARCH) and Moment-Matched Multimodal experiments."""

from __future__ import annotations

import json
from pathlib import Path
import time
from typing import Any, Dict, List

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression, Ridge

from fdgnet.data.preprocessing import DescriptorStandardizer
from fdgnet.oracle.descriptors import compute_batch_oracle_descriptors
from fdgnet.oracle.empirical_w1 import compute_pairwise_w1_matrix
from fdgnet.oracle.path_metric import compute_variable_scales
from fdgnet.utils.config import PROJECT_ROOT, config_hash, load_yaml, merge_configs
from fdgnet.utils.logger import setup_logger
from fdgnet.v2.data.grouped_dataset import V2GroupedBundle, V2SplitData
from fdgnet.v2.data.preprocessing import V2Standardizer
from fdgnet.v2.oracle.oracle_metrics import compute_posterior_diagnostics
from fdgnet.v2_1.metrics import (
    hierarchical_bootstrap_group_metric,
    hierarchical_bootstrap_pooled_spearman,
)
from fdgnet.v2_1.oracle import (
    HeavyTailOracleSpec,
    TrajectoryHeavyTailOracle,
    TrajectoryMultimodalOracle,
    TrajectoryMultimodalSpec,
    compute_heavy_tail_diagnostics,
    get_mc_stream_seed,
    verify_moment_matching,
)
from fdgnet.v2_1.training import load_group_pair_tables, run_v2_1_model


def _build_higher_order_bundle(
    oracle: Any,
    name: str,
    cfg: Dict[str, Any],
    seed: int,
    cache_dir: Path,
) -> V2GroupedBundle:
    """Build or cache a Condition-Group bundle for any Phase D/D2 Higher-Order Oracle."""
    data_cfg = cfg["data"]
    oracle_cfg = cfg["oracle"]
    sig = {
        "v2_1_higher_order": name,
        "spec": oracle.spec.to_dict(),
        "seed": int(seed),
        "train_groups": int(data_cfg["train_groups"]),
        "validation_groups": int(data_cfg["validation_groups"]),
        "test_groups": int(data_cfg["test_groups"]),
        "trajectories_per_state": int(data_cfg.get("trajectories_per_state", 4)),
        "mc_a": int(oracle_cfg["mc_samples_w1"]),
        "mc_b": int(oracle_cfg["mc_samples_eval"]),
        "mc_c": int(oracle_cfg["mc_samples_descriptor"]),
    }
    key = config_hash(sig)
    cache_dir.mkdir(parents=True, exist_ok=True)
    npz_path = cache_dir / f"v21_ho_{name}_s{seed}_{key}.npz"
    meta_path = cache_dir / f"v21_ho_{name}_s{seed}_{key}.meta.json"

    def _gen_raw(n_groups: int, g_off: int, a_off: int, s_seed: int) -> Dict[str, np.ndarray]:
        rng = np.random.default_rng(s_seed)
        tps = int(data_cfg.get("trajectories_per_state", 4))
        per_g = oracle.K * tps
        tot = n_groups * per_g
        h_arr = np.zeros((tot, oracle.H, oracle.D), dtype=np.float32)
        c_arr = np.zeros((tot, oracle.q), dtype=np.float32)
        u_arr = np.full((tot, 1), oracle.spec.constant_time_position, dtype=np.float32)
        y_arr = np.zeros((tot, oracle.T, oracle.D), dtype=np.float32)
        s_arr = np.zeros((tot,), dtype=np.int64)
        g_arr = np.zeros((tot,), dtype=np.int64)
        aid = np.arange(a_off, a_off + tot, dtype=np.int64)

        for g in range(n_groups):
            c1 = float(rng.uniform(-1.0, 1.0))
            cvec = np.zeros((oracle.q,), dtype=np.float32)
            cvec[0] = c1
            g_states = rng.permutation(np.repeat(np.arange(oracle.K, dtype=np.int64), tps))
            for lj in range(per_g):
                i = g * per_g + lj
                st = int(g_states[lj])
                hi = oracle.sample_history(st, 1, rng)[0]
                yi = oracle.sample_observed_future(hi, cvec, st, rng)
                h_arr[i] = hi
                c_arr[i] = cvec
                y_arr[i] = yi
                s_arr[i] = st
                g_arr[i] = g_off + g
        post = oracle.compute_posterior(h_arr).astype(np.float32)
        return {
            "history_raw": h_arr,
            "condition_raw": c_arr,
            "time_position": u_arr,
            "future_observed_raw": y_arr,
            "true_state": s_arr,
            "state_posterior": post,
            "group_id": g_arr,
            "anchor_id": aid,
        }

    # Check cache hit
    if npz_path.exists() and meta_path.exists():
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
        if meta.get("signature") == sig:
            from fdgnet.v2.data.grouped_dataset import _unpack_v2_split

            with np.load(npz_path, allow_pickle=False) as npz:
                std = V2Standardizer.from_state_dict(
                    {k: npz[f"std_{k}"] for k in ("x_mean", "x_std", "y_mean", "y_std", "c_mean", "c_std")}
                )
                dk = ["location", "temporal", "coupling", "tail_mode"]
                dstd = DescriptorStandardizer.from_state_dict(
                    {"means": {k: npz[f"desc_mean_{k}"] for k in dk}, "stds": {k: npz[f"desc_std_{k}"] for k in dk}}
                )
                return V2GroupedBundle(
                    cache_key=key,
                    cache_path=npz_path,
                    spec=oracle.spec,
                    metadata=meta,
                    w1_scales=npz["w1_scales"],
                    w1_norm_factor=float(npz["w1_norm_factor"]),
                    standardizer=std,
                    desc_standardizer=dstd,
                    train=_unpack_v2_split("train", npz, meta["posterior_diagnostics"]["train"], meta["mc_seeds"]["train"]),
                    validation=_unpack_v2_split("val", npz, meta["posterior_diagnostics"]["validation"], meta["mc_seeds"]["validation"]),
                    test=_unpack_v2_split("test", npz, meta["posterior_diagnostics"]["test"], meta["mc_seeds"]["test"]),
                )

    g_tr, g_va, g_te = int(data_cfg["train_groups"]), int(data_cfg["validation_groups"]), int(data_cfg["test_groups"])
    per_g = oracle.K * int(data_cfg.get("trajectories_per_state", 4))
    tr_raw = _gen_raw(g_tr, 0, 0, seed + 100003)
    va_raw = _gen_raw(g_va, g_tr, g_tr * per_g, seed + 200003)
    te_raw = _gen_raw(g_te, g_tr + g_va, (g_tr + g_va) * per_g, seed + 300007)

    std = V2Standardizer().fit(tr_raw["history_raw"], tr_raw["condition_raw"], tr_raw["future_observed_raw"])
    w1_scales = compute_variable_scales(tr_raw["future_observed_raw"])
    tr_y_mean = tr_raw["future_observed_raw"].mean(axis=(0, 1)).astype(np.float64)

    m_a, m_b, m_c = int(oracle_cfg["mc_samples_w1"]), int(oracle_cfg["mc_samples_eval"]), int(oracle_cfg["mc_samples_descriptor"])

    def _sample_pool(raw: Dict[str, np.ndarray], n_mc: int, pool_name: str, split_idx: int) -> tuple[np.ndarray, int]:
        s_seed = get_mc_stream_seed(pool_name, seed, index=split_idx * 50)
        n = len(raw["history_raw"])
        out = np.zeros((n, n_mc, oracle.T, oracle.D), dtype=np.float32)
        for i in range(n):
            out[i] = oracle.sample_future_conditional(
                raw["history_raw"][i],
                raw["condition_raw"][i],
                n_mc=n_mc,
                seed=s_seed + i * 7919,
                posterior=raw["state_posterior"][i],
            )
        return out, s_seed

    def _build_sp(raw: Dict[str, np.ndarray], split_idx: int):
        mc_a, sa = _sample_pool(raw, m_a, "MC-A", split_idx)
        mc_b, sb = _sample_pool(raw, m_b, "MC-B", split_idx)
        mc_c, sc = _sample_pool(raw, m_c, "MC-C", split_idx)
        w1m = compute_pairwise_w1_matrix(mc_a, scales=w1_scales, method="exact_lsa")
        dr = compute_batch_oracle_descriptors(mc_c, scales=w1_scales, means=tr_y_mean)
        pd_d = compute_posterior_diagnostics(raw["state_posterior"], raw["true_state"], num_states=oracle.K)
        return w1m, mc_b, dr, pd_d, {"mc_a": sa, "mc_b": sb, "mc_c": sc}

    tr_w1, tr_b, tr_dr, tr_pd, tr_ms = _build_sp(tr_raw, 1)
    va_w1, va_b, va_dr, va_pd, va_ms = _build_sp(va_raw, 2)
    te_w1, te_b, te_dr, te_pd, te_ms = _build_sp(te_raw, 3)

    dstd = DescriptorStandardizer().fit(tr_dr)
    tr_dn, va_dn, te_dn = dstd.transform(tr_dr), dstd.transform(va_dr), dstd.transform(te_dr)

    triu = np.triu_indices(tr_w1.shape[0], k=1)
    pos = tr_w1[triu][tr_w1[triu] > 1e-6]
    nf = max(float(np.median(pos)) if pos.size > 0 else 1.0, 1e-4)

    def _asm(raw, mcb, dr, dn, w1m, pd_d, ms):
        return V2SplitData(
            history_raw=raw["history_raw"],
            condition_raw=raw["condition_raw"],
            time_position=raw["time_position"],
            future_observed_raw=raw["future_observed_raw"],
            history_norm=std.transform_history(raw["history_raw"]),
            condition_norm=std.transform_condition(raw["condition_raw"]),
            future_observed_norm=std.transform_future(raw["future_observed_raw"]),
            true_state=raw["true_state"],
            state_posterior=raw["state_posterior"],
            group_id=raw["group_id"],
            anchor_id=raw["anchor_id"],
            mc_futures_eval=mcb,
            descriptors_raw=dr,
            descriptors_norm=dn,
            w1_matrix=w1m,
            posterior_diagnostics=pd_d,
            mc_seeds=ms,
        )

    tr_s = _asm(tr_raw, tr_b, tr_dr, tr_dn, tr_w1, tr_pd, tr_ms)
    va_s = _asm(va_raw, va_b, va_dr, va_dn, va_w1, va_pd, va_ms)
    te_s = _asm(te_raw, te_b, te_dr, te_dn, te_w1, te_pd, te_ms)

    meta = {
        "cache_key": key,
        "signature": sig,
        "w1_norm_factor": nf,
        "posterior_diagnostics": {"train": tr_pd, "validation": va_pd, "test": te_pd},
        "mc_seeds": {"train": tr_ms, "validation": va_ms, "test": te_ms},
    }
    from fdgnet.v2.data.grouped_dataset import _pack_v2_split

    store = {
        "w1_scales": w1_scales.astype(np.float32),
        "w1_norm_factor": np.asarray(nf, dtype=np.float32),
        "std_x_mean": std.x_mean,
        "std_x_std": std.x_std,
        "std_y_mean": std.y_mean,
        "std_y_std": std.y_std,
        "std_c_mean": std.c_mean,
        "std_c_std": std.c_std,
    }
    for k in dstd.means:
        store[f"desc_mean_{k}"] = dstd.means[k]
        store[f"desc_std_{k}"] = dstd.stds[k]
    _pack_v2_split("train", tr_s, store)
    _pack_v2_split("val", va_s, store)
    _pack_v2_split("test", te_s, store)
    np.savez_compressed(npz_path, **store)
    meta_path.write_text(json.dumps(meta, indent=2), encoding="utf-8")

    return V2GroupedBundle(
        cache_key=key,
        cache_path=npz_path,
        spec=oracle.spec,
        metadata=meta,
        w1_scales=w1_scales.astype(np.float32),
        w1_norm_factor=nf,
        standardizer=std,
        desc_standardizer=dstd,
        train=tr_s,
        validation=va_s,
        test=te_s,
    )


def _linear_probe_multimodal_metrics(
    emb_train: np.ndarray,
    emb_test: np.ndarray,
    bundle: V2GroupedBundle,
    oracle: TrajectoryMultimodalOracle,
) -> Dict[str, float]:
    """Post-hoc linear probe evaluating Mode Classification Acc, Mixture Weight MAE, & Mode Separation MAE."""
    clf = LogisticRegression(max_iter=500)
    clf.fit(emb_train, bundle.train.true_state)
    mode_acc = float(np.mean(clf.predict(emb_test) == bundle.test.true_state))

    # Mode separation regression (gamma_s)
    seps = np.asarray(oracle.spec.mode_separations, dtype=np.float64)
    reg_sep = Ridge(alpha=1.0).fit(emb_train, seps[bundle.train.true_state])
    sep_mae = float(np.mean(np.abs(reg_sep.predict(emb_test) - seps[bundle.test.true_state])))

    # Mixture weight error (for 3-mode variant: P(M | S))
    if oracle.spec.variant == "three_mode_mixture":
        w_tr = oracle.three_mode_weights[bundle.train.true_state]
        w_te = oracle.three_mode_weights[bundle.test.true_state]
        reg_w = Ridge(alpha=1.0).fit(emb_train, w_tr)
        weight_mae = float(np.mean(np.abs(reg_w.predict(emb_test) - w_te)))
    else:
        weight_mae = float("nan")

    return {
        "mode_classification_acc": mode_acc,
        "mode_separation_mae": sep_mae,
        "mixture_weight_mae": weight_mae,
    }


def main() -> None:
    base = load_yaml(PROJECT_ROOT / "configs/default.yaml")
    conf = load_yaml(PROJECT_ROOT / "configs/v2_1/confirmatory.yaml")
    d_cfg = load_yaml(PROJECT_ROOT / "configs/v2_1/higher_order_oracle.yaml")
    cfg = merge_configs(merge_configs(base, conf), d_cfg)

    logger = setup_logger("v2_1_phase_d", PROJECT_ROOT / "outputs/v2_1/logs/phase_d_higher_order.log")
    t0 = time.time()

    out_root = PROJECT_ROOT / cfg["project"]["output_dir"]
    report_dir = PROJECT_ROOT / cfg["project"]["report_dir"]
    cache_dir = PROJECT_ROOT / cfg["project"]["cache_dir"]
    out_root.mkdir(parents=True, exist_ok=True)
    report_dir.mkdir(parents=True, exist_ok=True)

    exp = cfg["experiment"]
    seeds = [int(s) for s in exp["seeds"]]
    methods = list(exp["methods"])
    fdar_ablations = list(exp["fdar_ablations"])

    # 1. Oracle statistical diagnostics for Phase D & D2
    ht_oracles = {
        v: TrajectoryHeavyTailOracle(HeavyTailOracleSpec(variant=v, dependency_mode="joint"))
        for v in exp["heavy_tail_variants"]
    }
    mm_oracles = {
        v: TrajectoryMultimodalOracle(TrajectoryMultimodalSpec(variant=v, dependency_mode="joint"))
        for v in exp["multimodal_variants"]
    }
    oracle_diags = {
        "heavy_tail": {v: compute_heavy_tail_diagnostics(o, n_per_state=150, seed=42) for v, o in ht_oracles.items()},
        "multimodal": {v: verify_moment_matching(o, n_mc=6000, seed=42) for v, o in mm_oracles.items()},
    }

    all_tasks = [
        ("heavy_tail", v, ht_oracles[v]) for v in exp["heavy_tail_variants"]
    ] + [
        ("multimodal", v, mm_oracles[v]) for v in exp["multimodal_variants"]
    ]

    rows: List[Dict[str, Any]] = []
    for family, vname, oracle in all_tasks:
        # Attach a compatible `.mechanism` attribute on spec for trainer logging
        bundles = {s: _build_higher_order_bundle(oracle, f"{family}_{vname}", cfg, s, cache_dir) for s in seeds}
        # Monkey-patch spec.mechanism cleanly onto a tiny attribute? Better: spec is frozen, so pass a wrapper via SimpleNamespace only if needed.
        # Check confirmatory_trainer: accesses bundle.spec.mechanism -> let's ensure compatible wrapper!
        for s, b in bundles.items():
            if not hasattr(b.spec, "mechanism"):
                from types import SimpleNamespace

                b.spec = SimpleNamespace(**b.spec.to_dict(), mechanism=f"{family}_{vname}", to_dict=b.spec.to_dict)

        post_acc = float(np.mean([b.test.posterior_diagnostics["accuracy"] for b in bundles.values()]))
        logger.info("HigherOrder [%s/%s] Test Posterior Acc=%.4f across %d seeds", family, vname, post_acc, len(seeds))

        # Run baselines (Full) + FDAR-DGCE (ablations)
        combos = [(m, "full") for m in methods if m != "fdar_dgce"] + [("fdar_dgce", ab) for ab in fdar_ablations]
        for meth, ab in combos:
            runs, tabs, probes = [], [], []
            for s in seeds:
                rdir = out_root / f"{family}_{vname}" / meth / ab / f"seed_{s}"
                res = run_v2_1_model(bundles[s], cfg, meth, ab, s, rdir, resume=True)
                runs.append(res)
                tabs.append(load_group_pair_tables(rdir / "test_group_pairs.npz"))
                if family == "multimodal" and ab == "full":
                    # Linear probe on test vs train embeddings? Use test cross-val / split-half or train embeddings
                    te_emb = np.load(rdir / "test_embeddings.npy")
                    half = len(te_emb) // 2
                    clf = LogisticRegression(max_iter=500).fit(te_emb[:half], bundles[s].test.true_state[:half])
                    m_acc = float(np.mean(clf.predict(te_emb[half:]) == bundles[s].test.true_state[half:]))
                    seps = np.asarray(oracle.spec.mode_separations, dtype=np.float64)
                    reg_s = Ridge(alpha=1.0).fit(te_emb[:half], seps[bundles[s].test.true_state[:half]])
                    s_mae = float(np.mean(np.abs(reg_s.predict(te_emb[half:]) - seps[bundles[s].test.true_state[half:]])))
                    if oracle.spec.variant == "three_mode_mixture":
                        w_tr = oracle.three_mode_weights[bundles[s].test.true_state[:half]]
                        w_te = oracle.three_mode_weights[bundles[s].test.true_state[half:]]
                        w_mae = float(np.mean(np.abs(Ridge(alpha=1.0).fit(te_emb[:half], w_tr).predict(te_emb[half:]) - w_te)))
                    else:
                        w_mae = float("nan")
                    probes.append({"mode_acc": m_acc, "sep_mae": s_mae, "weight_mae": w_mae})

            h_sp = hierarchical_bootstrap_pooled_spearman(tabs, repetitions=2000, seed=42)
            h_p3 = hierarchical_bootstrap_group_metric(
                [{int(g): float(v) for g, v in r["test"]["per_group"]["within_c_precision@3"].items()} for r in runs],
                repetitions=2000,
                seed=43,
            )
            h_lw3 = hierarchical_bootstrap_group_metric(
                [{int(g): float(v) for g, v in r["test"]["per_group"]["within_c_local_w1@3"].items()} for r in runs],
                repetitions=2000,
                seed=44,
            )
            tm_r2 = float(np.nanmean([r["test"].get("desc_tail_mode_r2", float("nan")) for r in runs]))
            rows.append(
                {
                    "family": family,
                    "variant": vname,
                    "method": meth,
                    "ablation": ab,
                    "n_seeds": len(seeds),
                    "posterior_acc": post_acc,
                    "global_spearman": float(np.nanmean([r["test"]["global_spearman"] for r in runs])),
                    "pooled_within_c_point": h_sp["point"],
                    "pooled_within_c_ci_low": h_sp["ci_low"],
                    "pooled_within_c_ci_high": h_sp["ci_high"],
                    "within_c_p3": h_p3["point"],
                    "within_c_lw1_3": h_lw3["point"],
                    "oracle_within_c_lw1_3": float(np.nanmean([r["test"]["oracle_within_c_local_w1@3"] for r in runs])),
                    "desc_tail_mode_r2": tm_r2,
                    "mode_probe_acc": float(np.nanmean([p["mode_acc"] for p in probes])) if probes else float("nan"),
                    "mode_sep_mae": float(np.nanmean([p["sep_mae"] for p in probes])) if probes else float("nan"),
                    "mixture_weight_mae": float(np.nanmean([p["weight_mae"] for p in probes])) if probes else float("nan"),
                }
            )
            logger.info(
                "HigherOrder [%s/%-22s | %-13s | %-14s] PooledWithinC=%.4f [%.4f, %.4f] P@3=%.4f TailModeR2=%.3f",
                family,
                vname,
                meth,
                ab,
                h_sp["point"],
                h_sp["ci_low"],
                h_sp["ci_high"],
                h_p3["point"],
                tm_r2,
            )

    df = pd.DataFrame(rows)
    df.to_csv(report_dir / "higher_order_results.csv", index=False)
    with open(out_root / "phase_d_summary.json", "w", encoding="utf-8") as f:
        json.dump(
            {"elapsed_sec": round(time.time() - t0, 2), "oracle_diagnostics": oracle_diags, "results": rows},
            f,
            indent=2,
        )

    # Write heavy_tail_analysis.md and multimodal_analysis.md
    ht_df = df[df["family"] == "heavy_tail"]
    ht_lines = [
        f"| `{r['variant']}` | `{r['method']}` | `{r['ablation']}` | {r['pooled_within_c_point']:.4f} [{r['pooled_within_c_ci_low']:.4f}, {r['pooled_within_c_ci_high']:.4f}] | "
        f"{r['within_c_p3']:.4f} | {r['within_c_lw1_3']:.4f} (Ora {r['oracle_within_c_lw1_3']:.4f}) | {r['desc_tail_mode_r2']:.3f} |"
        for _, r in ht_df.iterrows()
    ]
    (report_dir / "heavy_tail_analysis.md").write_text(
        f"""# Phase D — Trajectory-Level Heavy-Tail & GARCH Clustering Analysis

Separates pure innovation tail heaviness (`student_t`, $\\nu \\in \\{{4.5, 8, 25\\}}$) from unit-unconditional-variance volatility clustering (`garch_clustering`, $\\omega = 1 - \\alpha - \\beta$, 5 seeds).

| Variant | Method | Ablation | Pooled Within-C ρ [95% Hier. CI] | Within-C P@3 | Within-C Local $W_1@3$ | Tail-Mode $R^2$ |
|---|---|---|---:|---:|---:|---:|
{chr(10).join(ht_lines)}
""".strip() + "\n",
        encoding="utf-8",
    )

    mm_df = df[df["family"] == "multimodal"]
    mm_lines = [
        f"| `{r['variant']}` | `{r['method']}` | `{r['ablation']}` | {r['pooled_within_c_point']:.4f} [{r['pooled_within_c_ci_low']:.4f}, {r['pooled_within_c_ci_high']:.4f}] | "
        f"{r['within_c_p3']:.4f} | {r['within_c_lw1_3']:.4f} (Ora {r['oracle_within_c_lw1_3']:.4f}) | {r['desc_tail_mode_r2']:.3f} | "
        f"{r['mode_probe_acc']:.3f} | {r['mode_sep_mae']:.3f} |"
        for _, r in mm_df.iterrows()
    ]
    (report_dir / "multimodal_analysis.md").write_text(
        f"""# Phase D2 — Moment-Matched Trajectory-Level Multimodal Analysis

Evaluates coherent trajectory-level multimodality (`moment_matched_bimodal` with EXACT $\\mathbb{{E}}[Y]=0$ and $\\operatorname{{Cov}}(Y)=\\Sigma$ across all 3 states, plus `three_mode_mixture` with state-dependent $P(M\\mid S)$, 5 seeds).

| Variant | Method | Ablation | Pooled Within-C ρ [95% Hier. CI] | Within-C P@3 | Within-C Local $W_1@3$ | Tail-Mode $R^2$ | Mode Probe Acc | Mode Sep MAE |
|---|---|---|---:|---:|---:|---:|---:|---:|
{chr(10).join(mm_lines)}
""".strip() + "\n",
        encoding="utf-8",
    )
    logger.info("Phase D & D2 finished cleanly in %.2fs", time.time() - t0)


if __name__ == "__main__":
    main()
