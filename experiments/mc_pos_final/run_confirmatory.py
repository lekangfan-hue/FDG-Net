"""Phase 3: paired nine-arm confirmation, with exact seed-level inference."""

import argparse
import json
from time import perf_counter

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from fdgnet.mc_pos.evaluation import test_reference, within_geometry
from fdgnet.mc_pos.mc_sampling import Allocation, draw, pooled_matrix, repeat_matrices
from fdgnet.mc_pos.trainer import encode, features, fit
from .common import (REPORT, add_arguments, check_history, effective, fingerprint, make_fit, metadata, read_config,
                     timestamp, write_csv, write_json, write_npz)
from .stats import holm_by, paired, pivot_panel, table


METRICS = ("within_spearman", "within_kendall", "pairwise_accuracy", "local_energy",
           "precision_at_3", "neighborhood_overlap_at_3")


def execute_panel(mechanism, seed, cfg, stage, allocation, params, device, run_root, evidence_path):
    start = perf_counter()
    oracle, arrays, scales, fit_data, std = make_fit(mechanism, seed, cfg, device, test=True)
    train, test = arrays["train"], arrays["test"]
    tr_group, te_group = train["group_id"], test["group_id"]
    pool = draw(oracle, train, allocation.B, mechanism, seed, "train_pool")
    point = pooled_matrix(pool, tr_group, scales, allocation.B, device)
    repeats = repeat_matrices(pool, tr_group, scales, allocation, device)
    reference, reference_streams, quality = test_reference(oracle, test, scales, cfg, device, (mechanism, seed))
    test_features = features(test, std, device)
    rows, embeddings = [], {}
    followup = read_config("retrieval_diagnosis")
    for method in stage["methods"]:
        for ts in stage["train_seeds"]:
            run_path = run_root / mechanism / str(seed) / method / str(ts)
            model, result = fit(fit_data, point, repeats, method=method, params=params, cfg=cfg, seed=ts, directory=run_path,
                                run_key=f"{run_root.name}/{mechanism}/{seed}/{method}/{ts}")
            z_test = encode(model, test_features)
            if seed in followup["current_data_seeds"] and ts == followup["current_train_seed"] and method in followup["current_methods"]:
                embeddings[f"train_{method}"] = encode(model, fit_data.train)
                embeddings[f"test_{method}"] = z_test
            rows.append({"mechanism": mechanism, "data_seed": seed, "train_seed": ts, "method": method,
                         "R": allocation.R, "M": allocation.M, "B": allocation.B, **quality,
                         "tau": params["tau"], "epsilon": params["epsilon"], **result, **within_geometry(z_test, reference, te_group)})
    write_npz(evidence_path, dual_reference_distances=reference_streams, reference=reference, test_groups=te_group, **embeddings)
    print(f"[confirmatory] {mechanism}/{seed}: {len(rows)} models, ref={quality['reference_passed']}, {perf_counter()-start:.1f}s", flush=True)
    return rows


def analyze(cfg, stage, raw, destination, smoke):
    valid = raw[raw.reference_passed]
    if valid.empty:
        raise RuntimeError("No confirmatory panel passed the reference gate")
    mechanisms = list(cfg["mechanisms"])
    valid_seeds = {m: set(valid[valid.mechanism == m].data_seed) for m in mechanisms}
    shared = set.intersection(*valid_seeds.values())
    macro = valid[valid.data_seed.isin(shared)].groupby(["method", "data_seed", "train_seed"], as_index=False)[list(METRICS)].mean()
    scopes = pd.concat([valid, macro.assign(mechanism="macro")], ignore_index=True)
    result, summaries, bootstraps = [], [], []
    metric = stage["primary_metric"]
    n_boot, boot_seed = stage["bootstrap_replicates"], stage["bootstrap_seed"]
    for (mech, method), block in scopes.groupby(["mechanism", "method"]):
        row = {"mechanism": mech, "method": method, "n_data_seeds": block.data_seed.nunique(),
               "n_models": len(block), **{k: float(block[k].mean()) for k in METRICS}}
        if row["n_data_seeds"] > 1:
            interval, _ = paired(pivot_panel(block, metric), n_boot, boot_seed)
            row.update(sd=interval["sd_cluster"], ci_low=interval["ci_low"], ci_high=interval["ci_high"])
        summaries.append(row)
    for mech, block in scopes.groupby("mechanism"):
        if block.data_seed.nunique() < 2:
            continue
        targets = block.pivot(index=["data_seed", "train_seed"], columns="method", values=metric).sort_index()
        for baseline in stage["methods"]:
            if baseline == "mc_pos":
                continue
            matrices = (targets.mc_pos - targets[baseline]).unstack().to_numpy()
            comparison, bootstrap = paired(matrices, n_boot, boot_seed)
            result.append({"mechanism": mech, "baseline": baseline, "metric": metric, **comparison})
            bootstraps.extend({"mechanism": mech, "baseline": baseline, "replicate": i, "difference": value}
                              for i, value in enumerate(bootstrap))
    results = holm_by(pd.DataFrame(result), ["mechanism", "metric"]) if result else pd.DataFrame()
    summary = pd.DataFrame(summaries)
    write_csv(destination / "confirmatory_summary.csv", summary)
    write_csv(destination / "confirmatory_paired_tests.csv", results)
    write_csv(destination / "confirmatory_cluster_bootstrap.csv", bootstraps)
    figures = destination / "confirmatory_figures"
    figures.mkdir(exist_ok=True)
    if not results.empty:
        macro_tests = results[results.mechanism == "macro"].sort_values("difference")
        yy = np.arange(len(macro_tests))
        fig, ax = plt.subplots(figsize=(7.8, 4.5), layout="constrained")
        ax.axvline(0, color="0.5", linewidth=1)
        ax.errorbar(macro_tests.difference, yy, xerr=[np.maximum(0, macro_tests.difference - macro_tests.ci_low),
                                                      np.maximum(0, macro_tests.ci_high - macro_tests.difference)],
                    fmt="o", color="#245785", capsize=3)
        ax.set(yticks=yy, yticklabels=macro_tests.baseline, xlabel="MC-POS minus baseline, within-condition Spearman")
        fig.savefig(figures / "paired_effects.pdf")
        fig.savefig(figures / "paired_effects.png", dpi=180)
        plt.close(fig)
    status = "complete" if len(shared) >= 20 else ("preliminary" if len(shared) >= stage["minimum_new_seeds"] else "underpowered")
    if not smoke:
        block = results[results.mechanism == "macro"]
        cols = ["baseline", "difference", "ci_low", "ci_high", "p_paired_t_holm", "p_sign_flip_holm"]
        (REPORT / "confirmatory_report.md").write_text(
            "# MC-POS 确认性实验\n\n"
            f"状态 **{status}**。完成 {len(raw)} 个模型训练，共用 {len(shared)} 个通过参考门槛的数据种子，"
            f"各机制分别为 {', '.join(f'{m} {len(valid_seeds[m])}' for m in mechanisms)}。每数据种子有 "
            f"{len(stage['train_seeds'])} 个配对模型种子。旧实验的种子未计入。下表只以 Within-Condition Spearman 为主指标。\n\n"
            f"{table(block, cols) if not block.empty else '当前数据不足以估计配对差值。'}\n\n"
            "四机制宏平均先在相同的数据种子和模型训练种子内等权，随后按数据种子分簇。"
            "95% 区间用两阶段配对自举。每个机制及宏平均各有八个预定比较，分别做 Holm 校正。"
            "精确符号翻转检验假定零假设下独立数据种子级差值具有符号对称性。\n\n"
            "[主统计和效应量](../../outputs/mc_pos_final/confirmatory/confirmatory_paired_tests.csv) · "
            "[逐方法与机制均值](../../outputs/mc_pos_final/confirmatory/confirmatory_summary.csv) · "
            "[功效情景](../../outputs/mc_pos_final/statistics/prospective_power.csv)\n", encoding="utf-8")
    return status, {m: len(s) for m, s in valid_seeds.items()}, len(shared)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    add_arguments(parser)
    parser.add_argument("--limit", type=int)
    parser.add_argument("--mechanism", choices=("gaussian_var", "gaussian_coupling", "student_t_var", "garch"))
    parser.add_argument("--collect", action="store_true")
    args = parser.parse_args()
    cfg, output, device = effective(args)
    stage = read_config("confirmatory")
    if args.smoke:
        stage.update(data_seeds=[11801, 11802], train_seeds=[21801], bootstrap_replicates=100, minimum_new_seeds=2)
    check_history()
    selection = json.loads((output / "budget_allocation/selection.json").read_text())
    a = Allocation(selection["allocation"]["R"], selection["allocation"]["M"])
    params = selection["parameters"]
    tag = fingerprint({"method": cfg, "confirmation": stage, "allocation": selection})
    destination = output / "confirmatory"
    shards = destination / "shards" / tag
    run_root = output / "runs/confirmatory" / tag
    started, clock = timestamp(), perf_counter()
    chosen = stage["data_seeds"][:args.limit]
    mechanisms = [args.mechanism] if args.mechanism else cfg["mechanisms"]
    if not args.collect:
        for seed in chosen:
            for mechanism in mechanisms:
                shard = shards / f"{mechanism}_{seed}.csv"
                if shard.is_file():
                    continue
                rows = execute_panel(mechanism, seed, cfg, stage, a, params, device, run_root, shard.with_suffix(".npz"))
                write_csv(shard, rows)
    if args.mechanism and not args.collect:
        check_history()
        write_json(shards / f"manifest_{args.mechanism}.json",
                   metadata({"method": cfg, "confirmatory": stage}, device, started, perf_counter()-clock,
                            mechanism=args.mechanism, studied_seeds=chosen, allocation=selection, status="worker_complete"))
        return
    panel_files = [shards / f"{m}_{s}.csv" for s in chosen for m in cfg["mechanisms"]]
    if not all(p.is_file() for p in panel_files):
        raise RuntimeError("At least one requested paired panel has not finished")
    raw = pd.concat(map(pd.read_csv, panel_files), ignore_index=True)
    check_history()
    write_csv(destination / "confirmatory_raw.csv", raw)
    status, counts, macro_seeds = analyze(cfg, stage, raw, destination, args.smoke)
    write_json(destination / "manifest.json", metadata(
        {"method": cfg, "confirmatory": stage}, device, started, perf_counter()-clock, allocation=selection,
        runs=len(raw), studied_seeds=chosen, resolved_seeds_per_mechanism=counts, resolved_macro_seeds=macro_seeds,
        checkpoints=str(run_root.relative_to(output)), evidence=str(shards.relative_to(output)), status=status))
    print(f"[confirmatory] {status}: {len(raw)} models, {macro_seeds} paired resolved data seeds", flush=True)


if __name__ == "__main__":
    main()
