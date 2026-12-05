"""Phase 2: clone no data, regroup the same independent draws at equal B."""

import argparse
import json
from time import perf_counter

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from fdgnet.mc_pos.calibration import probability_metrics
from fdgnet.mc_pos.evaluation import test_reference, within_geometry
from fdgnet.mc_pos.mc_sampling import Allocation, draw, pooled_matrix, repeat_matrices
from fdgnet.mc_pos.soft_ordinal import half_vote, repeat_probability, triplet_margins, within_triplets
from fdgnet.mc_pos.trainer import encode, features, fit
from .common import (REPORT, add_arguments, check_history, effective, fingerprint, make_fit, metadata, read_config,
                     select_on_validation, timestamp, write_csv, write_json, write_npz)
from .stats import paired, table


def pilot(cfg, device, path, allocation, tag):
    ordinal = cfg["ordinal"]
    rows = []
    for mechanism in cfg["mechanisms"]:
        for seed in ordinal["pilot_seeds"]:
            o, data, s, fit_data, _ = make_fit(mechanism, seed, cfg, device, test=False)
            train = data["train"]
            cloud = draw(o, train, allocation.B, mechanism, seed, "train_pool")
            repeats = repeat_matrices(cloud, train["group_id"], s, allocation, device)
            points = pooled_matrix(cloud, train["group_id"], s, allocation.B, device, within=True)
            fixed = {"gamma": ordinal["gamma"], "delta": ordinal["delta"]}
            for tau in ordinal["tau_grid"]:
                params = {**fixed, "tau": tau, "epsilon": 0.1}
                _, result = fit(fit_data, points, repeats, method="mc_pos", params=params, cfg=cfg,
                                seed=ordinal["pilot_train_seed"], directory=path / "pilot_runs" / mechanism / str(seed) / f"tau_{tau}",
                                run_key=f"{tag}/tau/{tau}")
                rows.append({"mechanism": mechanism, "data_seed": seed, "tau": tau, "validation_spearman": result["validation_spearman"]})
            for epsilon in ordinal["smoothing_grid"]:
                for tau in ordinal["tau_grid"]:
                    params = {**fixed, "tau": tau, "epsilon": epsilon}
                    _, result = fit(fit_data, points, repeats, method="smoothing", params=params, cfg=cfg,
                                    seed=ordinal["pilot_train_seed"],
                                    directory=path / "pilot_runs" / mechanism / str(seed) / f"eps_{epsilon}_tau_{tau}",
                                    run_key=f"{tag}/eps/{epsilon}/{tau}")
                    rows.append({"mechanism": mechanism, "data_seed": seed, "tau": tau, "epsilon": epsilon,
                                 "validation_spearman": result["validation_spearman"]})
    frame = pd.DataFrame(rows)
    base = frame[frame.epsilon.isna()][["mechanism", "data_seed", "tau", "validation_spearman"]]
    tau = select_on_validation(base, "tau")
    smooth = frame[frame.epsilon.notna() & (frame.tau == tau)][["mechanism", "data_seed", "epsilon", "validation_spearman"]]
    return frame, {"tau": tau, "epsilon": select_on_validation(smooth, "epsilon"),
                   "gamma": ordinal["gamma"], "delta": ordinal["delta"]}


def panel(mechanism, seed, cfg, stage, allocations, params, device, run_root):
    t0 = perf_counter()
    stream = (mechanism, seed)
    oracle, data, scales, fit_data, std = make_fit(mechanism, seed, cfg, device, test=True)
    train, test = data["train"], data["test"]
    tr_group, te_group = train["group_id"], test["group_id"]
    test_features = features(test, std, device)
    test_triplets = within_triplets(te_group)
    reference, both, quality = test_reference(oracle, test, scales, cfg, device, stream)
    target = half_vote(triplet_margins(reference, test_triplets))
    decisive = target != 0.5
    maximum = max(a.B for a in allocations)
    tr_cloud = draw(oracle, train, maximum, *stream, "train_pool")
    te_cloud = draw(oracle, test, maximum, *stream, "budget_evaluation_pool")
    r_ref = stage["same_m_reference_repeats"]
    ref_signs = {}
    for M in sorted({a.M for a in allocations}):
        pool = draw(oracle, test, r_ref * M, *stream, "same_M_probability_reference", M)
        matrices = repeat_matrices(pool, te_group, scales, Allocation(r_ref, M), device)
        ref_signs[M] = half_vote(triplet_margins(matrices, test_triplets))
    rows = []
    evidence = {"reference_distances": both, "triplets": test_triplets, "oracle_direction": target,
                **{f"same_M_signs_{M}": s for M, s in ref_signs.items()}}
    points_by_b = {}
    for a in allocations:
        begin = perf_counter()
        repeats = repeat_matrices(tr_cloud, tr_group, scales, a, device)
        if a.B not in points_by_b:
            points_by_b[a.B] = pooled_matrix(tr_cloud, tr_group, scales, a.B, device, within=True)
        pooled = points_by_b[a.B]
        raw = triplet_margins(repeat_matrices(te_cloud, te_group, scales, a, device), test_triplets)
        labels = repeat_probability(raw)
        vote_majority = half_vote(labels - 0.5)
        evidence[f"p_R{a.R}_M{a.M}"] = labels
        metrics = probability_metrics(labels, ref_signs[a.M])
        metrics["single_repeat_accuracy"] = float(np.where(target[None, decisive] == 1, half_vote(raw[:, decisive]), 1 - half_vote(raw[:, decisive])).mean())
        metrics["majority_oracle_agreement"] = float(np.where(target[decisive] == 1, vote_majority[decisive], 1 - vote_majority[decisive]).mean())
        cost = perf_counter() - begin
        for method in ("mc_pos", "hard"):
            for ts in stage["train_seeds"]:
                model, run = fit(fit_data, pooled, repeats, method=method, params=params, cfg=cfg, seed=ts,
                                 directory=run_root / mechanism / str(seed) / f"R{a.R}_M{a.M}" / method / str(ts),
                                 run_key=f"{run_root.name}/{mechanism}/{seed}/{a.R}/{a.M}/{method}/{ts}")
                rows.append({"mechanism": mechanism, "data_seed": seed, "train_seed": ts, "R": a.R, "M": a.M, "B": a.B,
                             "method": method, "train_ordinal_draws": a.B * len(tr_group),
                             "train_descriptor_draws": cfg["dataset"]["descriptor_draws"] * len(tr_group),
                             "calibration_draws_per_test_anchor": r_ref * a.M,
                             "distance_seconds": cost, "validation_spearman": run["validation_spearman"],
                             "training_seconds": run["training_seconds"], **quality,
                             **{k: v if method == "mc_pos" else None for k, v in metrics.items()},
                             **within_geometry(encode(model, test_features), reference, te_group)})
    print(f"[budget] {mechanism}/{seed}, {len(rows)} runs, {perf_counter()-t0:.1f}s", flush=True)
    return rows, evidence


def choose_allocation(raw, stage):
    fallback = Allocation(*stage["default"])
    valid = raw[(raw.method == "mc_pos") & (raw.B == 640)]
    means = valid.groupby(["R", "M"]).validation_spearman.mean()
    best = Allocation(*map(int, means.idxmax()))
    by_seed = valid.groupby(["data_seed", "R", "M"]).validation_spearman.mean().unstack(["R", "M"])
    others = [column for column in by_seed if column != (best.R, best.M)]
    margin = min((by_seed[(best.R, best.M)] - by_seed[other]).mean() for other in others) if others else 0.0
    eligible = bool(others) and margin >= stage["minimum_validation_gain"] and all(
        (by_seed[(best.R, best.M)] > by_seed[other]).all() for other in others)
    selected = best if eligible else fallback
    return {"R": selected.R, "M": selected.M, "B": selected.B, "rule": "validation" if eligible else "frozen fallback",
            "best_validation_margin_vs_any_alternative": float(margin)}


def summarize(raw, stage, destination):
    outcomes = ["single_repeat_accuracy", "probability_mae", "brier_score", "ece", "majority_oracle_agreement",
                "within_spearman", "within_kendall", "local_energy", "training_seconds"]
    valid = raw[raw.reference_passed]
    macro = valid.groupby(["data_seed", "train_seed", "R", "M", "B", "method"], as_index=False)[outcomes].mean()
    macro["mechanism"] = "macro"
    summary = pd.concat([valid, macro]).groupby(["mechanism", "method", "R", "M", "B"])[outcomes].mean().reset_index()
    comparisons = []
    for (mechanism, r, m), block in pd.concat([valid, macro]).groupby(["mechanism", "R", "M"]):
        linked = block.pivot(index=["data_seed", "train_seed"], columns="method", values="within_spearman")
        panel = (linked.mc_pos - linked.hard).unstack().to_numpy()
        if len(panel) >= 2:
            record, _ = paired(panel, n_boot=2000)
            comparisons.append({"mechanism": mechanism, "R": r, "M": m, **record})
    write_csv(destination / "budget_allocation_summary.csv", summary)
    write_csv(destination / "budget_allocation_statistics.csv", comparisons)
    figures = destination / "budget_allocation_figures"
    figures.mkdir(exist_ok=True)
    for axis, points in stage["axes"].items():
        fig, subplot = plt.subplots(1, 3, figsize=(10, 3.2), layout="constrained")
        main = summary[(summary.mechanism == "macro") & (summary.method == "mc_pos")].set_index(["R", "M"])
        rows = main.reindex([tuple(k) for k in points])
        for ax, metric in zip(subplot, ("single_repeat_accuracy", "probability_mae", "within_spearman")):
            ax.plot(range(len(rows)), rows[metric], "o-", label="MC-POS")
            if metric == "within_spearman":
                hard = summary[(summary.mechanism == "macro") & (summary.method == "hard")].set_index(["R", "M"])
                ax.plot(range(len(rows)), hard.reindex(rows.index)[metric], "s--", label="Hard pooled")
                ax.legend(fontsize=8)
            ax.set(xticks=range(len(rows)), xticklabels=[f"{r}×{m}" for r, m in rows.index], title=metric.replace("_", " "))
            ax.tick_params(axis="x", labelrotation=30)
        fig.savefig(figures / f"{axis}.pdf")
        fig.savefig(figures / f"{axis}.png", dpi=170)
        plt.close(fig)
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    add_arguments(parser)
    args = parser.parse_args()
    cfg, output, device = effective(args)
    stage = read_config("budget_allocation")
    if args.smoke:
        stage.update(data_seeds=[11901, 11902], train_seeds=[21901], same_m_reference_repeats=4,
                     default=[2, 8], axes={"smoke": [[2, 8], [4, 4]]})
    check_history()
    started, clock = timestamp(), perf_counter()
    destination = output / "budget_allocation"
    destination.mkdir(parents=True, exist_ok=True)
    tag = fingerprint({"method": cfg, "budget": stage})
    run_root = output / "runs/budget" / tag
    ordered = sorted({Allocation(*p) for group in stage["axes"].values() for p in group}, key=lambda a: (a.B, a.R))
    pilot_path = destination / "pilot_validation.csv"
    settings = destination / "pilot_selection.json"
    if settings.is_file() and json.loads(settings.read_text())["fingerprint"] == tag:
        params = json.loads(settings.read_text())["parameters"]
    else:
        frame, params = pilot(cfg, device, run_root, Allocation(*stage["default"]), tag)
        write_csv(pilot_path, frame)
        write_json(settings, {"fingerprint": tag, "parameters": params, "test_split_created": False})
    panels = []
    for mechanism in cfg["mechanisms"]:
        for seed in stage["data_seeds"]:
            file = destination / "shards" / tag / f"{mechanism}_{seed}.csv"
            if not file.is_file():
                rows, evidence = panel(mechanism, seed, cfg, stage, ordered, params, device, run_root)
                write_npz(file.with_suffix(".npz"), **evidence)
                write_csv(file, rows)
            panels.append(pd.read_csv(file))
    raw = pd.concat(panels, ignore_index=True)
    write_csv(destination / "budget_allocation_raw.csv", raw)
    summary = summarize(raw, stage, destination)
    allocation = choose_allocation(raw, stage) if not args.smoke else {"R": 2, "M": 8, "B": 16, "rule": "smoke"}
    write_json(destination / "selection.json", {"allocation": allocation, "parameters": params, "source": "validation_only"})
    check_history()
    write_json(destination / "manifest.json", metadata({"method": cfg, "budget": stage}, device, started, perf_counter()-clock,
                                                       runs=len(raw), panel_count=len(panels), reference_panels_passed=int(raw[["mechanism", "data_seed", "reference_passed"]].drop_duplicates().reference_passed.sum()),
                                                       selection=allocation, status="completed"))
    if not args.smoke:
        cols = ["R", "M", "single_repeat_accuracy", "probability_mae", "brier_score", "ece", "within_spearman"]
        main = summary[(summary.mechanism == "macro") & (summary.method == "mc_pos") & (summary.B == 640)]
        (REPORT / "budget_analysis.md").write_text(
            "# M/R 预算分配\n\n"
            f"四种机制各用 {len(stage['data_seeds'])} 个新数据种子，实际运行 {len(raw)} 个训练。表中宏平均给每个机制相同权重。"
            f"独立同 M 参考用 {stage['same_m_reference_repeats']} 个重复，经验概率参考仍有有限 R 误差。Brier 对独立重复半票事件计分，ECE 以独立参考的每箱平均为标准。\n\n"
            + table(main, cols) + "\n\n"
            + f"确认性配置由验证集冻结为 R={allocation['R']}、M={allocation['M']}，规则为 {allocation['rule']}。\n\n"
            + "[原始结果](../../outputs/mc_pos_final/budget_allocation/budget_allocation_raw.csv) · "
              "[分机制与宏平均](../../outputs/mc_pos_final/budget_allocation/budget_allocation_summary.csv) · "
              "[配对差值](../../outputs/mc_pos_final/budget_allocation/budget_allocation_statistics.csv) · "
              "[图件](../../outputs/mc_pos_final/budget_allocation/budget_allocation_figures/)\n",
            encoding="utf-8",
        )


if __name__ == "__main__":
    main()
