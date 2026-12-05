"""Build the paper tables and conclusions from completed, locally saved experiment results."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import re
import subprocess

import numpy as np
import pandas as pd

from fdgnet.ucogl.statistics import hierarchical_paired_comparison, holm_adjust
from fdgnet.utils.config import PROJECT_ROOT


ROOT = PROJECT_ROOT / "reports/ucogl_final_validation"
SPEARMAN = "within_c_spearman"
LOCAL = "within_c_local_dist@3"
PRIMARY = [("UCOGL", baseline) for baseline in ("M1_global_hard", "M2_within_hard", "A2_soft_bce", "A3_weighted_hard")]
ABLATIONS = [
    ("A2_soft_bce", "A1_repeat_hard_bce", "Soft labels from the same repeats"),
    ("A1_hard_bce", "M2_within_hard", "BCE versus hinge on pooled labels"),
    ("UCOGL", "A3_weighted_hard", "Soft labels with identical lower-bound weights"),
    ("UCOGL", "A2_soft_bce", "Lower-bound continuous weighting"),
    ("A4_weighted_soft_emp", "A2_soft_bce", "Empirical continuous weighting"),
    ("UCOGL", "A4_weighted_soft_emp", "Lower-bound versus empirical weights"),
    ("A5_selective_thresh", "A4_weighted_soft_emp", "Threshold versus continuous weights from q-hat"),
    ("M2_within_hard", "M2_within_hard_ensemble", "Pooling versus mean-of-distances"),
]
DOWNSTREAM = [("UCOGL", baseline) for baseline in ("Raw_History", "DGCE_FDAR", "M1_global_hard", "M2_within_hard")]


def paired_table(raw: pd.DataFrame, comparisons, metrics, family: str, *, labels=None) -> pd.DataFrame:
    rows = []
    strata = list(raw.groupby("mechanism", sort=False))
    strata.append(("macro", raw.groupby(["method", "data_seed", "train_seed"], as_index=False)[metrics].mean()))
    for stratum, data in strata:
        for (left, right) in comparisons:
            aa, bb = data[data.method == left], data[data.method == right]
            if aa.empty or bb.empty:
                continue
            for metric in metrics:
                result = hierarchical_paired_comparison(aa, bb, metric, n_boot=2500, seed=42)
                rows.append({"stratum": stratum, "family": family, "method": left, "baseline": right, "metric": metric,
                             "contrast": labels.get((left, right), left + " vs " + right) if labels else left + " vs " + right,
                             **result})
    frame = pd.DataFrame(rows)
    for _, group in frame.groupby(["stratum", "metric"]):
        for original, corrected in (("p_ttest_cluster", "p_holm_t"), ("p_sign_flip_cluster", "p_holm_sign_flip")):
            frame.loc[group.index, corrected] = holm_adjust(group[original].tolist())
    return frame


def mean_table(frame: pd.DataFrame, groups: list[str], cols: list[str]) -> pd.DataFrame:
    rows = []
    rng = np.random.default_rng(42)
    for group, sub in frame.groupby(groups, sort=False):
        keys = dict(zip(groups, group if isinstance(group, tuple) else (group,)))
        for metric in cols:
            panel = sub.pivot(index="data_seed", columns="train_seed", values=metric).to_numpy()
            n, m = panel.shape
            outer = rng.integers(0, n, size=(2500, n, 1))
            inner = rng.integers(0, m, size=(2500, n, m))
            boot = np.nanmean(panel[outer, inner], axis=(1, 2))
            lo, hi = np.quantile(boot, (0.025, 0.975))
            rows.append({**keys, "metric": metric, "mean": float(np.nanmean(np.nanmean(panel, axis=1))),
                         "sd_total": float(np.nanstd(panel, ddof=1)),
                         "sd_data_seed": float(np.nanstd(np.nanmean(panel, axis=1), ddof=1)),
                         "lo": lo, "hi": hi, "n_data_seeds": n, "n_runs": len(sub)})
    return pd.DataFrame(rows)


def precision_table(frame: pd.DataFrame, label: str) -> str:
    head = [f"| {label} | 配对差值 | 95% CI | 数据种子级 $d_z$ | Holm $p$（配对 $t$） | Holm $p$（符号翻转） |",
            "|---|---:|---:|---:|---:|---:|"]
    for row in frame.itertuples():
        contrast = row.baseline if label == "基线" else row.contrast
        head.append(f"| {contrast} | {row.mean_diff:+.4f} | [{row.ci_low_cluster_boot:+.4f}, {row.ci_high_cluster_boot:+.4f}] | "
                    f"{row.cohens_dz_cluster:+.2f} | {row.p_holm_t:.4f} | {row.p_holm_sign_flip:.4f} |")
    return "\n".join(head)


def read_inputs(preview: bool):
    runs = ROOT / "e3_partitioned"
    names = ["gaussian_var", "gaussian_coupling", "student_t_var", "garch"]
    modes = ["condition_aware", "history_only"]
    if preview:
        e3 = pd.read_csv(ROOT / "e3_comparison/e3_confirmatory_raw.csv")
        e5 = pd.read_csv(ROOT / "e5_retrieval/e5_retrieval_raw.csv")
    else:
        for name in names:
            assert json.loads((runs / f"manifest_{name}.json").read_text())["runs"] == 250
        e3 = pd.concat([pd.read_csv(runs / f"{name}.csv") for name in names], ignore_index=True)
        e3 = e3.rename(columns={"active_fraction_mean": "active_fraction"})
        assert len(e3) == 1000 and set(e3.total_mc_budget) == {640}
        downstream = ROOT / "e5_partitioned"
        for mode in modes:
            assert json.loads((downstream / mode / "manifest_e5.json").read_text())["status"] == "completed"
        e5 = pd.concat([pd.read_csv(downstream / mode / "e5_retrieval_raw.csv") for mode in modes], ignore_index=True)
        assert len(e5) == 1920
    e4 = pd.read_csv(ROOT / "e4_generalization/e4_generalization_raw.csv")
    if not preview:
        corrected = ROOT / "e4_fixed_A"
        assert json.loads((corrected / "manifest.json").read_text())["runs"] == 270
        focused = ROOT / "e4_independent_sweeps"
        stems = ("gaussian_var", "gaussian_coupling")
        for name in stems:
            assert json.loads((focused / f"manifest_{name}.json").read_text())["runs"] == 225
        anchors = pd.read_csv(corrected / "raw.csv")
        alternates = pd.concat([pd.read_csv(focused / f"{name}.csv") for name in stems], ignore_index=True)
        baseline = anchors[anchors.A == 12]
        e4 = pd.concat([anchors, alternates, *[baseline.assign(sweep=axis) for axis in alternates.sweep.unique()]], ignore_index=True)
    return e3, e4, e5


def verify_legacy() -> dict:
    snapshot = json.loads((ROOT / "v1_to_v221_protection_snapshot.json").read_text())["sha256"]
    failures = [name for name, digest in snapshot.items()
                if not (PROJECT_ROOT / name).is_file() or hashlib.sha256((PROJECT_ROOT / name).read_bytes()).hexdigest() != digest]
    historical_paths = ["fdgnet", "tests", "configs", "experiments", "reports", "outputs"]
    current_paths = ["fdgnet/ucogl", "tests/ucogl", *[f"{parent}/ucogl_final_validation" for parent in historical_paths[2:]]]
    exclusions = [f":(exclude){path}" for path in current_paths]
    tracked_changes = subprocess.check_output(["git", "diff", "--name-only", "HEAD", "--", *historical_paths, *exclusions],
                                              cwd=PROJECT_ROOT, text=True).splitlines()
    return {"snapshot_files": len(snapshot), "sha256_failures": failures, "tracked_historical_changes": tracked_changes}


def verify_e1_reproduction() -> dict:
    filenames = "e1_oracle_distance_matrices.npz"
    reproduced = ROOT / "e1_reproduction"
    manifest = json.loads((reproduced / "manifest_e1.json").read_text())
    assert manifest["status"] == "completed"
    with np.load(ROOT / "e1_oracle" / filenames) as original, np.load(reproduced / filenames) as current:
        assert set(original.files) == set(current.files)
        differences = {key: float(np.abs(original[key] - current[key]).max()) for key in original.files}
        for key in original.files:
            np.testing.assert_allclose(original[key], current[key], rtol=1e-5, atol=1e-7)
    return {"arrays": len(differences), "maximum_absolute_difference": max(differences.values()),
            "converged_cells": manifest["converged_cells"], "manifest": "e1_reproduction/manifest_e1.json"}


def optimization_ledger(e3: pd.DataFrame) -> pd.DataFrame:
    entries = []
    columns = ["mechanism", "method", "data_seed", "train_seed"]
    archive = ROOT / "statistics/e3_optimization_budget.csv"
    archived = pd.read_csv(archive).set_index(columns, verify_integrity=True) if archive.is_file() else None
    for mechanism, part in e3.groupby("mechanism"):
        manifest = json.loads((ROOT / "e3_partitioned" / f"manifest_{mechanism}.json").read_text())
        root = PROJECT_ROOT / manifest["run_directory"] / mechanism
        for row in part.itertuples():
            directory = root / f"ds_{row.data_seed}" / row.method / f"ts_{row.train_seed}"
            history = directory / "train_history.csv"
            if history.is_file():
                epochs = int(pd.read_csv(history).epoch.max())
            elif archived is not None:
                record = archived.loc[(mechanism, row.method, row.data_seed, row.train_seed)]
                if record.validation_selected_epoch != row.best_epoch:
                    raise ValueError(f"Archived training ledger disagrees with the selected checkpoint in {directory}")
                epochs = int(record.epochs_executed)
            else:
                raise FileNotFoundError(history)
            entries.append({"mechanism": mechanism, "method": row.method, "data_seed": row.data_seed,
                            "train_seed": row.train_seed, "epochs_executed": epochs,
                            "validation_selected_epoch": row.best_epoch})
    return pd.DataFrame(entries)


def fixed_epochs_results(names) -> tuple[pd.DataFrame, pd.DataFrame]:
    runs, reference = ROOT / "e3_fixed_epochs", ROOT / "e3_fixed_epochs_reference"
    trained = pd.concat([pd.read_csv(runs / f"{name}.csv") for name in names], ignore_index=True)
    assert len(trained) == 300 and set(trained.epochs_executed) == {35} and set(trained.total_mc_budget) == {640}
    gates = pd.concat([pd.read_csv(reference / f"{name}_gate.csv") for name in names], ignore_index=True)
    assert len(gates) == 20
    eligible = gates.groupby("mechanism").reference_status.apply(lambda group: (group == "CONVERGED").all())
    accepted = eligible[eligible].index
    assert len(accepted), "All fixed-epoch mechanisms have unresolved test references."
    scored = pd.concat([pd.read_csv(reference / f"{name}_metrics.csv") for name in accepted], ignore_index=True)
    return paired_table(scored, PRIMARY, [SPEARMAN, LOCAL], "fixed_epochs"), gates


def oracle_summary_match(e1: pd.DataFrame) -> pd.DataFrame:
    records = []
    with np.load(ROOT / "e1_oracle/e1_oracle_distance_matrices.npz") as archive:
        for cell in e1.itertuples():
            prefix = f"{cell.task_mode}__{cell.mechanism}__"
            histories = archive[prefix + "history_raw"] / archive[prefix + "scales"]
            centered = histories - histories.mean(axis=1, keepdims=True)
            std = np.maximum(histories.std(axis=1), 1e-8)
            corr1 = (centered[:, :-1] * centered[:, 1:]).mean(axis=1) / std**2
            descriptors = np.concatenate([histories.mean(axis=1), std, corr1], axis=1)
            i, j = np.triu_indices(len(histories), 1)
            gap = np.linalg.norm(descriptors[i] - descriptors[j], axis=1)
            future = archive[prefix + "trajectory_energy"][i, j]
            states = archive[prefix + "true_state"]
            closest = set(np.argsort(gap)[:len(gap)//4])
            records.extend({"mechanism": cell.mechanism, "task_mode": cell.task_mode, "reference_status": cell.status,
                            "i": a, "j": b, "same_state": states[a] == states[b], "history_summary_gap": x,
                            "reference_distance": y, "closest_quartile": row in closest}
                           for row, (a, b, x, y) in enumerate(zip(i, j, gap, future)))
    return pd.DataFrame(records)


def reports(out: Path, e3, e4, e5, e1, budget, reliability, primary, ablation, downstream, e3_means, e5_means, gates, e4_effects, reproduction, optimization, fixed, fixed_gates, matches_e1):
    pooled = budget[(budget.experiment == "fixed_total_budget_B640") & (budget.R == 16)]
    valid = set(e1[(e1.status == "CONVERGED") & (e1.task_mode == "condition_aware")].mechanism)
    po = pooled[pooled.mechanism.isin(valid)].groupby("strategy").ranking_error_rate.mean()
    ordinal = reliability[reliability.R_mean == 16]
    selected = ordinal[ordinal.q_lower > 0.5]
    majority = ordinal[ordinal.empirical_majority_decisive]
    macro = primary[(primary.stratum == "macro") & (primary.metric == SPEARMAN)]
    macro_local = primary[(primary.stratum == "macro") & (primary.metric == LOCAL)]
    endpoint = downstream[(downstream.stratum == "macro") & (downstream.metric == "retrieval_regret")]
    exact_possible = macro.p_holm_sign_flip.lt(0.05).any()
    t_positive = macro[(macro.p_holm_t < 0.05) & (macro.mean_diff > 0)]
    t_negative = macro[(macro.p_holm_t < 0.05) & (macro.mean_diff < 0)]
    mechanisms = e3_means[(e3_means.method == "UCOGL") & (e3_means.metric == SPEARMAN)]
    scores = e5_means[(e5_means.k == 10) & (e5_means.mechanism == "macro")]
    e4_a = e4[e4.sweep == "sweep_A"].groupby(["method", "A"])[SPEARMAN].mean().unstack()
    metric_ref = pd.read_csv(ROOT / "e2_independent_check/matched_metric_summary.csv")
    metric_count = metric_ref.drop_duplicates(["mechanism", "metric"]).groupby("metric").reference_status.apply(lambda x: int((x == "CONVERGED").sum()))
    mean_error_by_r = reliability.groupby("R_mean").held_out_error.mean()
    bad = e1[e1.status != "CONVERGED"]

    lines = ["# UCOGL 最终实验报告", "", "## E1　未来条件分布几何与参考精度", "",
             f"轨迹 Energy Distance 在 {len(e1)-len(bad)}/{len(e1)} 个机制与任务模式组合通过最终预算门槛。每个参考为两个独立经验距离矩阵的平均，每条流使用 4096 条轨迹。阈值为双流 Spearman ≥ 0.95 且平均相对误差 ≤ 0.05。", "",
             "| 任务模式 | 未通过机制 | 最终双流 Spearman | 相对误差 |", "|---|---|---:|---:|"]
    for row in bad.itertuples():
        lines.append(f"| {row.task_mode} | {row.mechanism} | {row.final_self_spearman:.4f} | {row.final_self_rel_err:.4f} |")
    if reproduction:
        lines += ["", f"独立运行目录复现了相同门槛状态。归档的 {reproduction['arrays']} 个数组最大绝对差为 {reproduction['maximum_absolute_difference']:.3g}。[复跑 Manifest](e1_reproduction/manifest_e1.json)"]
    accepted_matches = matches_e1[(matches_e1.reference_status == "CONVERGED") & matches_e1.closest_quartile]
    match_means = accepted_matches.groupby(["task_mode", "mechanism", "same_state"]).reference_distance.agg(["mean", "size"]).unstack()
    lines += ["", "使用历史窗口每变量均值、标准差和一阶自相关的距离，按同一规则取每个面板距离最近的四分之一对作为探索性描述。状态标签和未来距离用于选后比较，同一历史可出现在多对中。", "",
              "| 任务 | 机制 | 同状态平均距离（对数） | 异状态平均距离（对数） |", "|---|---|---:|---:|"]
    for (mode, name), row in match_means.iterrows():
        if pd.isna(row[("mean", True)]) or pd.isna(row[("mean", False)]):
            continue
        lines.append(f"| {mode} | {name} | {row[('mean', True)]:.4f} ({int(row[('size', True)])}) | {row[('mean', False)]:.4f} ({int(row[('size', False)])}) |")
    lines += ["", "[历史统计匹配明细](statistics/e1_history_summary_match.csv) · [参考收敛曲线](figures/supplement_e1_oracle_convergence.pdf)"]
    lines += ["", "参考收敛是局部几何可评估的前提。状态分组距离比和后验准确率见 E1 原始表。每个组合只有一个工况面板，潜在状态的可恢复性仍需结合历史统计匹配的难例判断。矩阵为高预算经验参考。", "",
              "## E2　有限样本误差与重复可靠性", "",
              f"在通过 E1 门槛的工况可见机制，固定 $B=640$、$R=16$ 时，Pooled 的平均全局配对排序错误为 {po['Pooled_B']:.3f}，Ensemble 为 {po['Ensemble_RxM']:.3f}。排序错误、偏差和方差使用各自的定义和单位。", "",
              "同度量的参考通过数（每种六个面板）为 " + "，".join(f"{name} {count}/6" for name, count in metric_count.items()) + "。未通过的度量与机制组合仅保留作诊断。经验 W1、Sinkhorn 与 MMD 对应不同统计对象，绝对偏差只在各自度量内解释。", "",
              f"在独立重复中，$q^L>0.5$ 的接受率为 {len(selected)/len(ordinal):.1%}。接受样本的历史多数方向与高预算参考一致率为 {selected.empirical_majority_correct.mean():.1%}，全部有多数方向样本为 {majority.empirical_majority_correct.mean():.1%}。接受样本的多数方向在下一批独立重复上的平均一致率为 {selected.held_out_majority_agreement.mean():.1%}。三元组共享锚点，以上比例是面板描述统计。", "",
              "均值间隔的独立评估排序错误率为 " + "，".join(f"$R={r}$ 为 {val:.3f}" for r, val in mean_error_by_r.items()) + "。图 7 的正态尾与指数形状由独立校准流的样本均值及方差代入，可用于比较趋势。正式指数界仍要求事先控制偏差及 sub-Gaussian 代理。", "",
              "## E3　等预算几何学习", "",
              f"独立流复核共完成 {len(e3)} 个模型运行。四个机制各用五个数据种子和五个模型种子，所有方法使用相同 640 条 MC 轨迹、DGCE、划分和最大训练轮数。验证集用于选取检查点。", "",
              "UCOGL 的机制级 Within-Condition Spearman 均值和 95% CI 为 " + "，".join(f"{r.mechanism} {r.mean:.4f} [{r.lo:.4f}, {r.hi:.4f}]" for r in mechanisms.itertuples()) + "。", "",
              f"纳入主汇总的 {len(mechanisms)} 个机制等权后按数据种子配对。表中差值为 UCOGL 减基线。两阶段自举先重采样数据种子再重采样训练种子。符号翻转在五个数据簇的最小双侧 $p$ 为 0.0625，配对 $t$ 的推断依赖小样本分布假设。各端点的四个基线分别接受 Holm 校正。", "", precision_table(macro, "基线"), "",
              "同样的比较使用 Local Distribution Distance@3。负差表示 UCOGL 的平均局部分布距离更小。", "", precision_table(macro_local, "基线"), "",
              "## E4　训练样本量与泛化", "",
              "宽网格原始扫描有三个数据种子和三个训练种子，保留作探索，因为存在已查明的 MC 流重叠。新随机流复核使用五个数据种子和三个训练种子，覆盖 G、A、H、M、固定 M 下的 R 和固定 B 下的 R–M 配对。验证/测试每组 12 锚点。相同 H 的对照共用原始评估面板和评分几何。H 对照独立生成不同长度历史，固定 Patch Size 4 和 Stride 2，不能单独识别对完全相同前缀轨迹的截断效应。", "",
              "| 方法 | A=6 | A=12 | A=24 |", "|---|---:|---:|---:|"]
    if not gates.empty:
        accepted = gates[gates.reference_status == "CONVERGED"]
        at = next(i for i, line in enumerate(lines) if line.startswith("UCOGL 的机制级"))
        lines[at:at] = [f"双独立 4096 样本参考在 {len(accepted)}/{len(gates)} 个测试面板通过原 E1 门槛。通过面板用于高预算复评分，以下主汇总只纳入五个数据种子全部通过的机制。每个模型的训练、验证及 512 样本测试分数仍保留。通过面板的 512 与 4096 排序相关范围为 {accepted.rho_512_vs_4096.min():.4f} 至 {accepted.rho_512_vs_4096.max():.4f}。[参考门槛和各面板原始指标](e3_reference_sensitivity/)", ""]
        by_method = optimization.groupby("method").epochs_executed.mean()
        lines[at + 2:at + 2] = [f"此消融矩阵各方法使用相同 35 轮上限和验证早停规则。实际训练轮数分方法均值为 {by_method.min():.1f}–{by_method.max():.1f}，UCOGL 为 {by_method['UCOGL']:.1f}。[逐运行训练轮数](statistics/e3_optimization_budget.csv)", ""]
    if not fixed.empty:
        at = lines.index("## E4　训练样本量与泛化")
        high_count = int((fixed_gates.reference_status == "CONVERGED").sum())
        strict = fixed[(fixed.stratum == "macro") & (fixed.metric == SPEARMAN)]
        lines[at:at] = ["### 主比较的固定 35 轮复验", "",
                        f"以全新的五个数据种子和三个训练种子运行 300 个模型。每个方法实际执行 35 轮，并用相同规则选取验证检查点。{high_count}/20 个测试面板通过双流 4096 样本门槛。表中的方向仍为 UCOGL 减基线。", "",
                        precision_table(strict, "基线"), "", "[固定轮数原始数据](e3_fixed_epochs/) · [固定轮数配对统计](statistics/e3_fixed_epochs_paired.csv)", ""]
    for method, row in e4_a.iterrows():
        lines.append(f"| {method} | {row[6]:.4f} | {row[12]:.4f} | {row[24]:.4f} |")
    if not e4_effects.empty:
        lines += ["", "UCOGL 的独立轴向配对结果。全部方法、机制和单因素配置见统计表。", "",
                  precision_table(e4_effects[(e4_effects.method == "UCOGL") & (e4_effects.stratum == "macro")], "样本量对照"), "",
                  "[E4 独立配对差值](statistics/e4_paired.csv) · [E4 原始宽网格](e4_generalization/) · [E4 独立轴向实验](e4_independent_sweeps/)"]
    lines += ["", "## E5　未来分布检索与概率预测", "",
              f"保存 {len(e5)} 个方法、K 和种子组合。两种任务均使用训练库的实际未来轨迹形成加权经验预测分布。跨集合参考使用两条各 256 样本的独立流。Local W1 为 64 对 64 等质量经验样本上的 LSA，预测评分使用一条独立观察轨迹。Variogram Score 采用固定的至多 24 个轨迹坐标和 $p=0.5$，CRPS 对各坐标求平均。", "",
              "| 任务 | 方法 | K=10 Regret | 第二流 Regret | Energy Score | Variogram | Marginal CRPS | 90% 边际 / 轨迹矩形覆盖 |",
              "|---|---|---:|---:|---:|---:|---:|---:|"]
    for (mode, method), sub in scores.groupby(["task_mode", "method"], sort=False):
        val = sub.set_index("metric")["mean"]
        lines.append(f"| {mode} | {method} | {val.retrieval_regret:.4f} | {val.stream_b_retrieval_regret:.4f} | "
                     f"{val.energy_score:.4f} | {val.variogram_score:.4f} | {val.marginal_crps:.4f} | "
                     f"{val.coordinate_marginal_coverage_90:.1%} / {val.joint_rectangle_coverage_90:.1%} |")
    lines += ["", "轨迹矩形覆盖要求所有坐标同时落在各自的边际预测区间内。区间按坐标边际分位数构造，因此 90% 是各坐标的名义水平。Oracle 行只表征当前经验距离下的检索参照，第二流用于观察参考误差的影响。", ""]
    for mode, group in endpoint.groupby("task_mode", sort=False):
        lines += [f"### K=10 Retrieval Regret 配对结果（{mode}）", "", precision_table(group, "基线"), ""]
    lines += ["## 数据与图表", "", "[E1 参考](e1_oracle/) · [E2 预算](e2_distance/) · [E2 独立复核](e2_independent_check/) · [E3 独立流](e3_partitioned/) · [E4 原始扫描](e4_generalization/) · [E4 固定锚点](e4_fixed_A/) · [E5 独立下游](e5_partitioned/) · [统计表](statistics/) · [图注与复现](paper_figures.md)"]
    (out / "final_experiment_report.md").write_text("\n".join(lines) + "\n", encoding="utf-8")

    a = ablation[(ablation.stratum == "macro") & (ablation.metric == SPEARMAN)]
    text = ["# UCOGL 方法消融", "", "所有比较在相同编码器、训练/验证/测试划分和 $B=640$ 下完成。图 4 和下表在数据种子内配对，差值为第一个方法减第二个方法。", "",
            precision_table(a, "受控因素"), "",
            "软标签对照使用同一份重复样本，硬化多数标签时保留 0.5 的平票。A3 和 UCOGL 共用由 $q^L$ 产生的权重。A4 和 A5 都直接使用经验 $\hat q$，分别实施连续加权和阈值筛选。UCOGL 与 A4 的比较考察 Hoeffding 下界引入的权重变化，包括它对覆盖率和权重总量的影响。Pooled 与 Ensemble 在同一批轨迹下计算。", "",
            "早期的相同预算比较使用按权重和归一化及首批损失缩放，且硬与软标签采用不同点估计来源。分区种子复跑改用固定乘数、固定三元组分母和同源硬标签对照。旧数据用于研究审计。", "",
            "[按机制的配对差值](statistics/e3_ablation_paired.csv) · [方法指标和权重统计](statistics/e3_means.csv) · [图 4](figures/figure_04_ablation.pdf)"]
    (out / "ablation_report.md").write_text("\n".join(text) + "\n", encoding="utf-8")

    exact_statement = "至少有一项达到校正后的双侧符号翻转显著性。" if exact_possible else "四项主比较均未达到校正后的双侧符号翻转显著性。"
    conclusion = ["# UCOGL 研究结论", "", "1. **方法贡献。** 提出的组合将同一 MC 总预算下的池化点估计和独立批次排序分开，使用重复排序概率与一致性下界训练未来分布几何。轨迹 Energy Distance、Hoeffding 和概率三元组学习都有先行工作。新颖性主张应限于这套组合及其在未来条件分布上的实证检验。[Energy statistics](https://doi.org/10.1016/j.jspi.2013.03.018) · [Stochastic Triplet Embedding](https://lvdmaaten.github.io/ste/Stochastic_Triplet_Embedding.html)",
                  f"2. **有效性。** 已在独立重复中验证参考门槛通过面板的经验一致性。接受比例为 {len(selected)/len(ordinal):.1%}，接受排序与经验参考方向一致率 {selected.empirical_majority_correct.mean():.1%}。此结果属于有限样本可靠性诊断。",
                  f"3. **主指标。** {exact_statement} 参数检验经 Holm 修正后出现 {len(t_positive)} 项正向差异、{len(t_negative)} 项负向差异。固定 35 轮的独立复验、完整效应量和区间见实验报告。",
                  "4. **跨机制。** 测试覆盖 Gaussian VAR、Gaussian Coupling、Student-t VAR 和 GARCH，并对各测试面板复核高预算参考。各机制均在自身的生成训练集内拟合，这些实验衡量结果在不同机制上的可重复性。跨未见机制的直接迁移没有得到检验。",
                  "5. **下游。** 已使用独立数据种子、训练未来库与测试未来观测测量检索和概率预测。表中分别提供几何、W1、正当评分和覆盖指标，解读时应考虑两个经验参考流之间的差异。[概率评分规则](https://doi.org/10.1198/016214506000001437)",
                  "6. **理论。** 四个统计命题及证明已整理。E2 对均值间隔和重复排序执行独立样本诊断，指数曲线的量化验证仍需要可证明的代理方差与偏差控制。共享锚点和训练样本归一化的依赖边界见理论文档。",
                  "7. **论文定位。** 可以按方法、理论及各机制实证结果正式写作。普遍优越性、未见机制迁移和真实数据概率预测仍缺证据。两组 mixture_var 面板的参考状态为 REFERENCE_UNRESOLVED。", "",
                  "[最终实验报告](final_experiment_report.md) · [方法消融](ablation_report.md) · [完整理论](theoretical_analysis.md)"]
    (out / "research_conclusion.md").write_text("\n".join(conclusion) + "\n", encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--preview-dir", type=Path)
    args = parser.parse_args()
    preview = args.preview_dir is not None
    out = args.preview_dir or ROOT
    tables = out / "statistics"
    tables.mkdir(parents=True, exist_ok=True)
    e3, e4, e5 = read_inputs(preview)
    scored = e3
    gates = pd.DataFrame()
    optimization = pd.DataFrame()
    reproduction = {}
    fixed = pd.DataFrame()
    fixed_gates = pd.DataFrame()
    if not preview:
        reproduction = verify_e1_reproduction()
        optimization = optimization_ledger(e3)
        optimization.to_csv(tables / "e3_optimization_budget.csv", index=False)
        references = ROOT / "e3_reference_sensitivity"
        names = e3.mechanism.unique()
        gates = pd.concat([pd.read_csv(references / f"{name}_gate.csv") for name in names], ignore_index=True)
        assert len(gates) == 20
        eligible = gates.groupby("mechanism").reference_status.apply(lambda group: (group == "CONVERGED").all())
        accepted = eligible[eligible].index
        assert len(accepted) > 0, "No mechanism had a resolved reference on every dataset seed."
        ref_results = pd.concat([pd.read_csv(references / f"{name}_metrics.csv") for name in accepted], ignore_index=True)
        keys = ["mechanism", "method", "data_seed", "train_seed"]
        metrics = [SPEARMAN, LOCAL]
        scored = e3.drop(columns=metrics).merge(ref_results[keys + metrics], on=keys, validate="1:1")
        paired_table(e3, PRIMARY, metrics, "primary_512_sensitivity").to_csv(tables / "e3_primary_paired_512.csv", index=False)
        fixed, fixed_gates = fixed_epochs_results(names)
        fixed.to_csv(tables / "e3_fixed_epochs_paired.csv", index=False)
    e1 = pd.read_csv(ROOT / "e1_oracle/e1_oracle_summary.csv")
    e1_curves = pd.read_csv(ROOT / "e1_oracle/e1_oracle_convergence.csv")
    matches_e1 = oracle_summary_match(e1)
    matches_e1.to_csv(tables / "e1_history_summary_match.csv", index=False)
    budget = pd.read_csv(ROOT / "e2_distance/e2_budget_comparison.csv")
    reliability = pd.read_csv(ROOT / "e2_independent_check/held_out_ordinal_raw.csv")
    primary = paired_table(scored, PRIMARY, [SPEARMAN, LOCAL], "primary")
    contrasts = {(a, b): label for a, b, label in ABLATIONS}
    ablation = paired_table(scored, list(contrasts), [SPEARMAN], "ablation", labels=contrasts)
    e3_means = mean_table(scored, ["mechanism", "method"], [SPEARMAN, LOCAL, "within_c_kendall", "within_c_pairwise_acc", "within_c_precision@3", "within_c_precision@5", "active_fraction", "mean_weight"])
    e5_metrics = ["retrieval_regret", "top_k_local_energy", "local_w1", "energy_score", "variogram_score", "marginal_crps",
                  "stream_b_retrieval_regret", "stream_b_top_k_local_energy", "coordinate_marginal_coverage_80",
                  "coordinate_marginal_coverage_90", "joint_rectangle_coverage_80", "joint_rectangle_coverage_90"]
    e5_macro = e5.groupby(["task_mode", "method", "data_seed", "train_seed", "k"], as_index=False)[e5_metrics].mean().assign(mechanism="macro")
    e5_means = mean_table(pd.concat([e5, e5_macro], ignore_index=True), ["task_mode", "mechanism", "k", "method"], e5_metrics)
    downstream = pd.concat([
        paired_table(sub, DOWNSTREAM, ["retrieval_regret", "top_k_local_energy", "energy_score", "stream_b_retrieval_regret"], "downstream").assign(task_mode=mode)
        for mode, sub in e5[e5.k == 10].groupby("task_mode", sort=False)
    ], ignore_index=True)
    e4_effects = pd.DataFrame()
    if not preview:
        e4_rows = []
        params = ["G", "A", "H", "R", "M"]
        standard = (16, 12, 48, 16, 40)
        for axis, data in e4.groupby("sweep"):
            for method, model in data.groupby("method"):
                macro = model.groupby(params + ["data_seed", "train_seed"], as_index=False)[SPEARMAN].mean()
                for stratum, sub in [*model.groupby("mechanism"), ("macro", macro)]:
                    reference = sub[(sub[params].to_numpy() == standard).all(axis=1)]
                    for candidate, alt in sub.groupby(params):
                        if candidate == standard:
                            continue
                        label = ", ".join(f"{k} {v0}→{v1}" for k, v0, v1 in zip(params, standard, candidate) if v0 != v1)
                        result = hierarchical_paired_comparison(alt, reference, SPEARMAN, n_boot=2500, seed=42)
                        e4_rows.append({"stratum": stratum, "axis": axis, "method": method, "contrast": label, **result})
        e4_effects = pd.DataFrame(e4_rows)
        for _, group in e4_effects.groupby(["stratum", "method"]):
            e4_effects.loc[group.index, "p_holm_t"] = holm_adjust(group.p_ttest_cluster.tolist())
            e4_effects.loc[group.index, "p_holm_sign_flip"] = holm_adjust(group.p_sign_flip_cluster.tolist())
        e4_effects.to_csv(tables / "e4_paired.csv", index=False)
    for name, frame in {"e3_primary_paired": primary, "e3_ablation_paired": ablation, "e3_means": e3_means,
                        "e5_paired": downstream, "e5_means": e5_means}.items():
        frame.to_csv(tables / f"{name}.csv", index=False)
    reports(out, e3, e4, e5, e1, budget, reliability, primary, ablation, downstream, e3_means, e5_means,
            gates, e4_effects, reproduction, optimization, fixed, fixed_gates, matches_e1)

    from experiments.ucogl_final_validation.plot_final_validation import render_figures
    render_figures(out / "figures", e3_means, ablation, e4, e5_means, budget, reliability, e1, e1_curves)
    legacy = verify_legacy()
    pytest_log = PROJECT_ROOT / "outputs/ucogl_final_validation/logs/final_pytest.log"
    matches = re.findall(r"(\d+) passed", pytest_log.read_text(encoding="utf-8")) if pytest_log.exists() else []
    assert not legacy["sha256_failures"] and not legacy["tracked_historical_changes"], legacy
    manifest = {"status": "preview" if preview else "reported", "legacy": legacy,
                "e1_reproduction": reproduction,
                "oracle_converged": int((e1.status == "CONVERGED").sum()), "oracle_cells": len(e1),
                "e3_rows": len(e3), "e3_rows_in_primary_geometry": len(scored), "e4_rows": len(e4), "e5_rows": len(e5),
                "e3_fixed_epochs_rows": 0 if preview else 300,
                "regression_tests_passed": int(matches[-1]) if matches else None,
                "reports": ["final_experiment_report.md", "final_method_specification.md", "theoretical_analysis.md",
                            "final_experiment_protocol.md", "ablation_report.md", "research_conclusion.md", "legacy_evidence_audit.md", "paper_figures.md"],
                "figures": sorted(path.name for path in (out / "figures").glob("*.pdf"))}
    if not preview:
        manifest["experiment_manifests"] = sorted(str(path.relative_to(ROOT)) for path in ROOT.glob("**/manifest*.json"))
        manifest["configuration_sha256"] = {path.name: hashlib.sha256(path.read_bytes()).hexdigest()
                                            for path in sorted((PROJECT_ROOT / "configs/ucogl_final_validation").glob("*.yaml"))}
    (out / "research_manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
