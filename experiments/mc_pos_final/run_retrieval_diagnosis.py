"""Phase 4: explain geometry and retrieval with frozen historical and MC-POS models."""

import argparse
import json
from time import perf_counter

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.spatial.distance import cdist, pdist
from scipy.stats import skew

from fdgnet.mc_pos.distances import TRAJECTORY
from fdgnet.mc_pos.evaluation import safe_rho, within_geometry
from fdgnet.mc_pos.mc_sampling import draw, split_anchors, stream_seed
from fdgnet.ucogl.distances import trajectory_energy_distance_cross, transform_trajectories
from fdgnet.ucogl.retrieval import evaluate_ucogl_retrieval
from fdgnet.v2_2.metrics.finite_sample_distance import exact_w1_pairs
from fdgnet.v2_2.retrieval.future_distribution_retrieval import (
    build_retrieved_distribution, retrieve_topk_from_distance_matrix,
)
from .common import ROOT, REPORT, add_arguments, check_history, effective, metadata, read_config, timestamp, write_csv, write_json, write_npz
from .stats import table


def _select_anchors(anchors, index):
    return {k: v[index] for k, v in anchors.items()}


def cross_energy(oracle, train, test, scales, samples, device, stream):
    references = []
    for r in range(2):
        lib = draw(oracle, train, samples, *stream, "cross_energy", "train", r)
        qry = draw(oracle, test, samples, *stream, "cross_energy", "test", r)
        references.append(trajectory_energy_distance_cross(transform_trajectories(qry, scales, TRAJECTORY),
                                                           transform_trajectories(lib, scales, TRAJECTORY), device=device))
    return references


def cross_w1(oracle, train, test, scales, samples, stream):
    lib = draw(oracle, train, samples, *stream, "cross_w1", "train")
    qry = draw(oracle, test, samples, *stream, "cross_w1", "test")
    all_clouds = np.concatenate([qry, lib]) / scales
    clouds = all_clouds.reshape(len(all_clouds), samples, -1)
    i, j = np.indices((len(qry), len(lib)))
    flat = exact_w1_pairs(clouds, i.ravel(), j.ravel() + len(qry), max_workers=6)
    return flat.reshape(len(qry), len(lib))


def geometry(zdist, edist, k):
    align = {"global_spearman": safe_rho(zdist.ravel(), edist.ravel())}
    align["mean_query_spearman"] = float(np.mean([safe_rho(a, b) for a, b in zip(zdist, edist)]))
    near = np.argsort(edist, axis=1)[:, :k]
    align["top_k_region_spearman"] = float(np.mean([safe_rho(a[j], b[j]) for a, b, j in zip(zdist, edist, near)]))
    ordered = np.argsort(edist, axis=1)
    for no, ranks in enumerate(np.array_split(ordered, 4, axis=1), 1):
        align[f"oracle_distance_q{no}_spearman"] = float(np.mean([
            safe_rho(a[j], b[j]) for a, b, j in zip(zdist, edist, ranks)
        ]))
    return align


def neighbors(zdist, edist, k):
    z = np.argsort(zdist, axis=1)[:, :k]
    o = np.argsort(edist, axis=1)[:, :k]
    count = (z[..., None] == o[:, None, :]).any(axis=-1).sum(axis=1)
    return {
        "precision_at_k": float((count / k).mean()), "recall_at_k": float((count / k).mean()),
        "jaccard_overlap": float((count / (2*k - count)).mean()),
        "mean_neighbor_energy": float(np.take_along_axis(edist, z, axis=1).mean()),
        "oracle_neighbor_energy": float(np.take_along_axis(edist, o, axis=1).mean()),
    }


def embedding_health(lib, query, cross, k):
    z = np.concatenate([lib, query])
    eigen = np.linalg.svd(z - z.mean(axis=0), compute_uv=False)**2
    spectrum = eigen / max(eigen.sum(), 1e-12)
    effective_rank = float(np.exp(-np.sum(spectrum[spectrum > 0]*np.log(spectrum[spectrum > 0])))) if eigen.sum() > 0 else 0.0
    d = pdist(z)
    indices = np.argsort(cross, axis=1)[:, :k]
    hubs = np.bincount(indices.ravel(), minlength=len(lib))
    return {
        "embedding_variance_total": float(z.var(axis=0).sum()), "embedding_effective_rank": effective_rank,
        "distance_p10": float(np.quantile(d, .1)), "distance_p50": float(np.median(d)),
        "distance_p90": float(np.quantile(d, .9)), "distance_concentration_cv": float(d.std()/max(d.mean(), 1e-12)),
        "mean_k_radius": float(np.take_along_axis(cross, indices, axis=1)[:, -1].mean()),
        "mean_inverse_k_radius": float(np.mean(1.0 / np.maximum(np.take_along_axis(cross, indices, axis=1)[:, -1], 1e-8))),
        "hubness_skew": float(skew(hubs)) if np.ptp(hubs) else 0.0,
        "maximum_neighbor_share": float(hubs.max() / len(query)),
        "near_duplicate_pair_rate": float(np.mean(d < 1e-7)),
    }


def load_historical(mechanism, mode, stage):
    reports = ROOT / "reports/ucogl_final_validation/e5_partitioned"
    manifest = json.loads((reports / mode / "manifest_e5.json").read_text())
    seed, ts = stage["historical_data_seed"], stage["historical_train_seed"]
    paths = ROOT / manifest["raw_input_shards"] / mode / mechanism / f"ds_{seed}"
    variants = ("DGCE_FDAR", "M1_global_hard", "M2_within_hard", "UCOGL")
    embeddings = {}
    for method in variants:
        directory = paths / method / f"ts_{ts}"
        embeddings[method] = tuple(np.load(directory / f"{split}_embeddings.npy") for split in ("train", "test"))
    dataset_hash = json.loads((paths / "DGCE_FDAR" / f"ts_{ts}" / "metrics.json").read_text())["dataset_hash"]
    caches = list((ROOT / "outputs/ucogl_final_validation/cache").glob(f"{mechanism}_{mode}_ds{seed}_*_{dataset_hash[:10]}.npz"))
    if len(caches) != 1:
        raise FileNotFoundError(f"Expected one original E5 cache for {mechanism}/{mode}, got {caches}")
    with np.load(caches[0]) as data:
        train, test = ({k: data[f"{prefix}_{k}"] for k in ("history_raw", "condition_raw", "group_id",
                       "future_observed_raw", "posterior")} for prefix in ("tr", "te"))
        scales, test_eval = data["scales"], data["te_eval_mc"]
    with np.load(paths / "retrieval_inputs.npz") as stored:
        energy = stored["primary_reference"], stored["independent_reference"]
    from fdgnet.ucogl.oracle import build_ucogl_oracle
    oracle = build_ucogl_oracle(mechanism, mode, train["history_raw"].shape[1], train["future_observed_raw"].shape[1])
    return oracle, train, test, scales, embeddings, energy, test_eval, None


def collect_case(case, source, stage, device, destination):
    oracle, train, test, scales, embeddings, energy, eval_cloud, geometry_reference = source
    a, b = energy
    reference = a if case["source"] == "historical_e5" else (a + b) / 2
    stream = (case["source"], case["mechanism"], case["task_mode"], case["data_seed"])
    rand = np.random.default_rng(stream_seed(*stream, stage["sample_seed"]))
    ii = np.sort(rand.choice(len(test["history_raw"]), min(stage["metric_comparison_query_size"], len(test["history_raw"])), replace=False))
    jj = np.sort(rand.choice(len(train["history_raw"]), min(stage["metric_comparison_library_size"], len(train["history_raw"])), replace=False))
    ed = reference[np.ix_(ii, jj)]
    wd = cross_w1(oracle, _select_anchors(train, jj), _select_anchors(test, ii), scales, stage["w1_draws"], stream)
    spectral, local, metric, forecast = [], [], [], []
    data = {"energy_reference_1": a, "energy_reference_2": b, "w1_reference_subset": wd, "query_ids": ii, "library_ids": jj}
    for method, (lib, qry) in embeddings.items():
        distances = cdist(qry, lib)
        data[f"embedding_distance_{method}"] = distances
        detail = {**case, "method": method}
        spectral.append({**detail, **embedding_health(lib, qry, distances, max(stage["K"]))})
        inner = within_geometry(qry, geometry_reference, test["group_id"]) if geometry_reference is not None else {}
        for k in stage["K"]:
            query_order, weights = retrieve_topk_from_distance_matrix(distances, k, weighting="distance")
            futures, weights = build_retrieved_distribution(query_order, weights, train["future_observed_raw"])
            metrics = evaluate_ucogl_retrieval(futures, weights, query_order, reference, eval_cloud,
                                               test["future_observed_raw"], scales, seed=stage["sample_seed"])
            forecast.append({**detail, "k": k, **inner, **geometry(distances, reference, k), **metrics})
            local.append({**detail, "k": k, **neighbors(distances, reference, k)})
            zd = distances[np.ix_(ii, jj)]
            ew = neighbors(ed, wd, k)
            ez, wz = neighbors(zd, ed, k), neighbors(zd, wd, k)
            w1_on_energy = neighbors(wd, ed, k)
            metric.append({**detail, "k": k, "energy_vs_w1_global": safe_rho(ed.ravel(), wd.ravel()),
                           "z_vs_energy_global": safe_rho(zd.ravel(), ed.ravel()),
                           "z_vs_w1_global": safe_rho(zd.ravel(), wd.ravel()),
                           "energy_vs_w1_jaccard": ew["jaccard_overlap"], "z_vs_energy_jaccard": ez["jaccard_overlap"],
                           "z_vs_w1_jaccard": wz["jaccard_overlap"],
                           "energy_regret_of_w1_neighbors": w1_on_energy["mean_neighbor_energy"] - w1_on_energy["oracle_neighbor_energy"],
                           "energy_regret_of_z_neighbors_same_subset": ez["mean_neighbor_energy"] - ez["oracle_neighbor_energy"]})
    name = "_".join(str(case[k]) for k in ("source", "task_mode", "mechanism", "data_seed"))
    write_npz(destination / "evidence" / f"{name}.npz", **data)
    return forecast, local, metric, spectral


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    add_arguments(parser)
    args = parser.parse_args()
    cfg, output, device = effective(args)
    stage = read_config("retrieval_diagnosis")
    if args.smoke:
        stage.update(K=[3, 5], cross_energy_draws=16, w1_draws=8)
    check_history()
    started, clock = timestamp(), perf_counter()
    destination = output / "retrieval_diagnosis"
    confirm = json.loads((output / "confirmatory/manifest.json").read_text())
    results = [[], [], [], []]
    for mechanism in cfg["mechanisms"]:
        cases = []
        if not args.smoke:
            for mode in stage["historical_modes"]:
                cases.append(({"source": "historical_e5", "mechanism": mechanism, "task_mode": mode,
                               "data_seed": stage["historical_data_seed"], "train_seed": stage["historical_train_seed"]},
                              load_historical(mechanism, mode, stage)))
        for seed in (confirm["studied_seeds"][:1] if args.smoke else stage["current_data_seeds"]):
            oracle, anchors, scales = split_anchors(mechanism, seed, cfg)
            train, test = anchors["train"], anchors["test"]
            evidence = output / confirm["evidence"] / f"{mechanism}_{seed}.npz"
            with np.load(evidence) as data:
                geometry_reference = data["reference"]
                emb = {method: (data[f"train_{method}"], data[f"test_{method}"]) for method in stage["current_methods"]} if not args.smoke else {
                    "raw_smoke": tuple(a["history_raw"].reshape(len(a["history_raw"]), -1) for a in (train, test))
                }
            stream = ("current_retrieval", mechanism, seed)
            energy = cross_energy(oracle, train, test, scales, stage["cross_energy_draws"], device, stream)
            evaluation = draw(oracle, test, stage["w1_draws"], *stream, "forecast_eval")
            cases.append(({"source": "mc_pos_confirmation", "mechanism": mechanism, "task_mode": cfg["task_mode"],
                           "data_seed": seed, "train_seed": stage["current_train_seed"]},
                          (oracle, train, test, scales, emb, energy, evaluation, geometry_reference)))
        for case, data in cases:
            for target, current in zip(results, collect_case(case, data, stage, device, destination)):
                target.extend(current)
            print(f"[retrieval] {case['source']} {case['mechanism']}/{case['task_mode']}/{case['data_seed']}", flush=True)
    stems = ("retrieval_geometry_diagnosis", "neighborhood_analysis", "retrieval_metric_comparison", "embedding_diagnostics")
    for stem, rows in zip(stems, results):
        write_csv(destination / f"{stem}.csv", rows)
    raw = pd.DataFrame(results[0])
    comp = pd.DataFrame(results[2])
    if not args.smoke:
        current = raw[(raw.source == "mc_pos_confirmation") & (raw.k == 10)]
        cols = ["within_spearman", "global_spearman", "top_k_region_spearman", "retrieval_regret", "energy_score", "marginal_crps"]
        means = current.groupby("method", as_index=False)[cols].mean()
        ordered = means.set_index("method")
        mc, strong = ordered.loc["mc_pos"], ordered.loc["fdar"]
        gaps = (mc[["within_spearman", "retrieval_regret"]] - ordered[["within_spearman", "retrieval_regret"]]).drop("mc_pos").reset_index()
        historical = raw[(raw.source == "historical_e5") & (raw.k == 10)].groupby(["task_mode", "method"], as_index=False)[
            ["global_spearman", "top_k_region_spearman", "retrieval_regret", "energy_score"]].mean()
        same_panel = comp[(comp.source == "mc_pos_confirmation") & (comp.k == 10)]
        mnames = ["energy_vs_w1_jaccard", "z_vs_energy_jaccard", "energy_regret_of_w1_neighbors",
                  "energy_regret_of_z_neighbors_same_subset"]
        metric_means = same_panel.groupby("method", as_index=False)[mnames].mean()
        health = pd.DataFrame(results[3])
        health_cols = ["embedding_effective_rank", "distance_concentration_cv", "hubness_skew", "near_duplicate_pair_rate"]
        health_means = health[health.source == "mc_pos_confirmation"].groupby("method", as_index=False)[health_cols].mean()
        fig, ax = plt.subplots(figsize=(6, 4.2), layout="constrained")
        for method, group in current.groupby("method"):
            ax.scatter(group.within_spearman, group.retrieval_regret, label=method, s=15)
        ax.set(xlabel="Within-condition Spearman", ylabel="Cross-split Retrieval Regret (K=10)")
        ax.legend(ncol=2, fontsize=7)
        figures = output / "figures"
        figures.mkdir(exist_ok=True)
        fig.savefig(figures / "retrieval_geometry.pdf")
        fig.savefig(figures / "retrieval_geometry.png", dpi=175)
        plt.close(fig)
        (REPORT / "retrieval_diagnosis.md").write_text(
            "# 几何学习与未来分布检索诊断\n\n"
            "历史 E5 使用两个任务模式，每机制重用一个冻结面板和模型种子。直接的 MC-POS 下游证据来自本轮每机制两个"
            "已训练确认性数据种子与一个模型种子。没有新增训练。以下为小样本描述。\n\n"
            + table(means, ["method", *cols]) + "\n\n"
            f"MC-POS 的全局与真前十候选内部相关分别为 {mc.global_spearman:.3f} 和 {mc.top_k_region_spearman:.3f}。"
            f"FDAR 的相应值为 {strong.global_spearman:.3f} 和 {strong.top_k_region_spearman:.3f}。"
            "下表以 MC-POS 减基线显示组内相关和跨集合遗憾，遗憾为正时表现下降。\n\n"
            + table(gaps, ["method", "within_spearman", "retrieval_regret"]) + "\n\n"
            "## 历史 E5 冻结面板\n\n"
            + table(historical, ["task_mode", "method", "global_spearman", "top_k_region_spearman", "retrieval_regret", "energy_score"]) + "\n\n"
            "## 同候选集度量检查\n\n"
            "重复使用同一候选子库比较 Energy、64×64 经验 W1 和嵌入欧氏排序。W1 使用 LSA 与归一化欧氏地面代价，"
            "它有自己的有限样本噪声。Energy 与 W1 的 Jaccard 差异估计度量改变所带来的邻居差异，"
            "嵌入对同一 Energy 目标的非零遗憾说明度量一致仍可看到学习与近邻覆盖损失。\n\n"
            + table(metric_means, ["method", *mnames]) + "\n\n"
            "## 表征健康\n\n"
            + table(health_means, ["method", *health_cols]) + "\n\n"
            "校准评分基于隔离测试未来观测。检索池由训练集观测轨迹构成，距离排序只决定邻居和权重。"
            "Hubness、距离集中、有效秩、局部半径和近零距离比例另列。跨组几何误差、候选库覆盖和估计度量差异可同时存在，"
            "本诊断没有随机干预来唯一分解它们的因果作用。\n\n"
            "[全部诊断数据](../../outputs/mc_pos_final/retrieval_diagnosis/) · "
            "[几何与检索散点](../../outputs/mc_pos_final/figures/retrieval_geometry.pdf)\n", encoding="utf-8")
    check_history()
    write_json(destination / "manifest.json", metadata({"method": cfg, "retrieval": stage}, device, started, perf_counter()-clock,
                                                       records={k: len(v) for k, v in zip(stems, results)}, status="completed"))


if __name__ == "__main__":
    main()
