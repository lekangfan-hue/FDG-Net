"""Derive paper conclusions and provenance from completed experiment artifacts."""

from dataclasses import asdict, is_dataclass
import hashlib
import json
import re

import numpy as np
import pandas as pd

from fdgnet.mc_pos.calibration import probability_metrics
from fdgnet.mc_pos.soft_ordinal import half_vote
from fdgnet.ucogl.oracle import build_ucogl_oracle
from .common import OUTPUT, REPORT, ROOT, check_history, git, read_config, timestamp, write_csv, write_json
from .stats import table


def _get_summary(root, phase, file):
    return pd.read_csv(root / phase / file)


def extra_budget(output, report):
    path = output / "budget_allocation"
    summary = pd.read_csv(path / "budget_allocation_summary.csv")
    raw = pd.read_csv(path / "budget_allocation_raw.csv")
    select = json.loads((path / "selection.json").read_text())
    macro = summary[(summary.method == "mc_pos") & (summary.mechanism == "macro")].set_index(["R", "M"])
    probes = []
    tagged = json.loads((path / "manifest.json").read_text())["source_fingerprint"]
    eps = select["parameters"]["epsilon"]
    R, M = select["allocation"]["R"], select["allocation"]["M"]
    for filename in sorted((path / "shards" / tagged).glob("*.npz")):
        name, seed = filename.stem.rsplit("_", 1)
        with np.load(filename) as data:
            p = data[f"p_R{R}_M{M}"]
            same_m = data[f"same_M_signs_{M}"]
        hard = half_vote(p - .5)
        smooth = eps + (1.0 - 2.0*eps)*hard
        for method, q in (("mc_pos", p), ("smoothing", smooth), ("majority", hard)):
            probes.append({"mechanism": name, "data_seed": int(seed), "method": method, "R": R, "M": M,
                           **probability_metrics(q, same_m)})
    probe = pd.DataFrame(probes)
    write_csv(path / "same_m_smoothing_probe.csv", probe)
    candidates = summary[(summary.method == "mc_pos") & (summary.B == 640)]
    winners = candidates.loc[candidates.groupby("mechanism").within_spearman.idxmax(),
                             ["mechanism", "R", "M", "within_spearman"]]
    write_csv(path / "fixed_budget_descriptive_winners.csv", winners)
    hard_low = summary[(summary.method == "hard") & (summary.B == 160) & (summary.mechanism == "macro")].iloc[0]
    low = float(macro.loc[(4, 40), "within_spearman"] - hard_low.within_spearman)
    stats = probe.groupby("method")[["probability_mae", "brier_score", "ece"]].mean().reset_index()
    strip = macro.loc[[(4, 160), (8, 80), (16, 40), (32, 20)]].reset_index()
    fixed_m = macro.loc[[(4, 40), (8, 40), (16, 40), (32, 40), (64, 40)]].reset_index()
    fixed_r = macro.loc[[(16, 20), (16, 40), (16, 80), (16, 160)]].reset_index()
    best = strip.loc[strip.within_spearman.idxmax()]
    cols = ["R", "M", "B", "single_repeat_accuracy", "probability_mae", "brier_score", "ece", "within_spearman"]
    report.write_text(
        "# M/R 预算分配\n\n"
        f"四种机制依各两个数据种子完成 {len(raw)} 个主训练。比较复用相同历史、三元组、预算前缀、编码器和训练更新数。"
        "下表等权合并机制。高预算参考估计总体方向，同 M 概率参考由独立 128 个重复构成。\n\n"
        "## 固定 B=640\n\n" + table(strip, cols) + "\n\n"
        "较大的 M 提高单次排序正确率。平均学习几何的排序与单次排序质量并不一致。"
        f"R={int(best.R)}、M={int(best.M)} 的测试宏平均几何最高，这个测试结果未参与选择。预算分配的独立数据簇只有两个，"
        f"验证排序没有满足在两个数据种子上一致领先所有候选的规则，故确认实验采用 R={R}、M={M}。"
        "分机制的测试优胜分配仅作描述。\n\n"
        + table(winners, list(winners.columns)) + "\n\n"
        "## 固定 M=40，改变 R\n\n" + table(fixed_m, cols) + "\n\n"
        f"R 从 4 增至 64 时，同 M 概率 MAE 从 {fixed_m.probability_mae.iloc[0]:.4f} 降至 "
        f"{fixed_m.probability_mae.iloc[-1]:.4f}，单次排序准确率约为 {fixed_m.single_repeat_accuracy.mean():.3f}。"
        f"最低 B=160 下，MC-POS 减 Hard-BCE 的测试 Spearman 为 {low:+.4f}，只属于预算面板的探索证据。\n\n"
        "## 固定 R=16，改变 M\n\n" + table(fixed_r, cols) + "\n\n"
        "M 控制单次排序的目标偏差与噪声，并可改变有限 M 概率本身的分散程度。"
        "R 控制给定 M 时对该概率的抽样误差。Brier 包含参考事件本身的随机性，跨 M 比较时应与 MAE 和方向准确率一起读。\n\n"
        "## 同源固定平滑对照\n\n"
        f"在最终 R/M 处，以验证选定的 epsilon={eps:.2f} 平滑同一多数标签，并与同 M 独立重复符号比较。"
        "所以这个诊断区分相同方向下的概率幅度信息与表示训练后收益。\n\n"
        + table(stats, ["method", "probability_mae", "brier_score", "ece"]) + "\n\n"
        "[原始表](../../outputs/mc_pos_final/budget_allocation/budget_allocation_raw.csv) · "
        "[分机制与宏平均](../../outputs/mc_pos_final/budget_allocation/budget_allocation_summary.csv) · "
        "[配对差值](../../outputs/mc_pos_final/budget_allocation/budget_allocation_statistics.csv) · "
        "[图件](../../outputs/mc_pos_final/budget_allocation/budget_allocation_figures/)\n",
        encoding="utf-8")
    return stats.set_index("method"), low


def finish():
    check_history()
    result = OUTPUT / "confirmatory"
    manifest = json.loads((result / "manifest.json").read_text())
    e5 = json.loads((OUTPUT / "retrieval_diagnosis/manifest.json").read_text())
    pulse = json.loads((OUTPUT / "budget_allocation/manifest.json").read_text())
    if manifest["resolved_macro_seeds"] < 10 or e5["status"] != "completed":
        raise RuntimeError("The minimum paired confirmation and retrieval stage must finish before the final verdict")
    prob, low = extra_budget(OUTPUT, REPORT / "budget_analysis.md")
    statistics = pd.read_csv(result / "confirmatory_paired_tests.csv")
    macro = statistics[statistics.mechanism == "macro"].set_index("baseline")
    primary = macro.loc[["hard", "majority", "smoothing"]]
    mechanism = statistics[statistics.mechanism != "macro"]
    direction_count = (mechanism.assign(positive=mechanism.difference > 0)
                       .groupby("baseline").positive.sum())
    wins = (primary.difference > 0) & (primary.p_sign_flip_holm < .05) & (direction_count.reindex(primary.index) >= 3)
    trending = (primary.difference > 0) & (primary.ci_low > 0)
    verdict = "A" if wins.all() and manifest["status"] == "complete" else ("B" if trending.any() else "C")
    label = {"A": "MC-POS 获得充分支持，可以作为论文核心方法",
             "B": "MC-POS 具有部分支持，应定位为有限样本概率化序关系监督的统计学习研究",
             "C": "MC-POS 尚未显示独立几何学习优势，需要重新审视方法创新性"}[verdict]
    retrieval = _get_summary(OUTPUT, "retrieval_diagnosis", "retrieval_geometry_diagnosis.csv")
    performance = retrieval[(retrieval.source == "mc_pos_confirmation") & (retrieval.k == 10)].groupby("method")[
        ["within_spearman", "top_k_region_spearman", "retrieval_regret", "energy_score"]].mean()
    metric = _get_summary(OUTPUT, "retrieval_diagnosis", "retrieval_metric_comparison.csv")
    mc_metric = metric[(metric.source == "mc_pos_confirmation") & (metric.method == "mc_pos") & (metric.k == 10)].mean(numeric_only=True)
    power = pd.read_csv(OUTPUT / "statistics/prospective_power.csv")
    design_power = power[(power.data_seeds == manifest["resolved_macro_seeds"]) &
                         (power.effect_spearman == .02) & (power.cluster_sd == .05) &
                         (power.alpha == .05/8)]
    power_note = f"若簇差标准差为 0.05、真效应为 0.02，保守校正下配对 t 功效约 {design_power.paired_t_power.iloc[0]:.1%}。" if len(design_power) else ""
    model_seconds = float(pd.read_csv(result / "confirmatory_raw.csv").training_seconds.sum())
    panel_seconds = [
        float(x) for log in sorted(result.glob("*batch.log"))
        for x in re.findall(r"(?m)^\[confirmatory\] .*models, ref=[^,]+, ([\d.]+)s$", log.read_text())
    ]
    resources = {"budget_stage_seconds": pulse["duration_seconds"], "confirmatory_model_training_seconds": model_seconds,
                 "confirmatory_sum_logged_panel_seconds": sum(panel_seconds) if panel_seconds else None,
                 "retrieval_stage_seconds": e5["duration_seconds"],
                 "confirmatory_cuda_peak_allocated_bytes": manifest["environment"]["cuda_peak_allocated_bytes"],
                 "confirmatory_gpu": manifest["environment"]["gpu"]}
    gpu_note = (f"确认性阶段使用 {resources['confirmatory_gpu']}，PyTorch 记录的峰值分配为 "
                f"{resources['confirmatory_cuda_peak_allocated_bytes']/2**30:.2f} GiB。"
                if resources["confirmatory_gpu"] else "确认性阶段在 CPU 执行。")
    cols = ["baseline", "difference", "ci_low", "ci_high", "p_paired_t_holm", "p_sign_flip_holm"]
    conclusion = (
        f"# MC-POS 最终研究结论\n\n**{verdict}．{label}。**\n\n"
        f"1. **统计意义。** 概率标签估计给定 M 和固定耦合的半票排序概率。在独立同 M 参考中，MC-POS 与固定平滑的概率 MAE 分别为 "
        f"{prob.loc['mc_pos','probability_mae']:.4f} 和 {prob.loc['smoothing','probability_mae']:.4f}。概率估计质量与下游几何收益分别验证。\n"
        "2. **M 与 R。** M 控制单次排序的随机误差和相对总体方向的偏移，R 控制给定 M 时排序频率的抽样误差。\n"
        f"3. **固定预算。** 验证规则冻结了 {manifest['allocation']['allocation']['R']}×{manifest['allocation']['allocation']['M']}。"
        f"在最低总预算 B=160 的探索面板，MC-POS 减 Hard-BCE 的 Spearman 为 {low:+.4f}。没有找到统一的最优分配。\n"
        f"4. **普通 Hard-BCE。** 四机制主指标配对差为 {macro.loc['hard','difference']:+.4f}。\n"
        f"5. **固定平滑。** 四机制主指标配对差为 {macro.loc['smoothing','difference']:+.4f}。\n"
        f"6. **可重复性。** 有 {manifest['resolved_macro_seeds']} 个共同通过门槛的数据种子。"
        + "各机制方向和八项 Holm 检验见确认报告。" + power_note + "\n"
        f"7. **检索。** MC-POS 与 FDAR 在冻结诊断子集的 K=10 遗憾为 {performance.loc['mc_pos','retrieval_regret']:.4f} 和 "
        f"{performance.loc['fdar','retrieval_regret']:.4f}。同候选子集 Energy–W1 邻域 Jaccard 为 {mc_metric.energy_vs_w1_jaccard:.3f}，"
        f"嵌入–Energy Jaccard 为 {mc_metric.z_vs_energy_jaccard:.3f}。从组内排序到跨集合最近邻仍有同度量的误差，"
        "概率评分还受训练库覆盖与未来观测误差影响。\n"
        "8. **理论。** 有限 M 的方向错误界，有限 R 的 Hoeffding 估计界，BCE 软目标误差和组依赖风险界均已给出。"
        "重尾情形的方向界使用有限矩。\n"
        "9. **结论边界。** 未纳入未过历史门槛的 mixture_var。跨未见机制迁移、真实数据重叠窗口及跨数据条件预测尚无确认性证据。\n"
        f"10. **投稿定位。** {'按上述主张整理投稿材料。' if verdict == 'A' else '可以准备以有限样本统计监督和受控边界为主题的稿件。通用模型改进主张仍缺独立证据。'}\n\n"
        + table(primary.reset_index(), cols) + "\n\n"
        f"预算阶段耗时 {resources['budget_stage_seconds']:.1f} 秒，确认性模型训练累计 {model_seconds:.1f} 秒，"
        f"冻结检索诊断耗时 {resources['retrieval_stage_seconds']:.1f} 秒。{gpu_note}\n\n"
        "[方法](method_specification.md) · [理论](theoretical_analysis.md) · [预算](budget_analysis.md) · "
        "[确认](confirmatory_report.md) · [检索](retrieval_diagnosis.md) · [基线审计](baseline_audit.md)\n"
    )
    (REPORT / "final_research_conclusion.md").write_text(conclusion, encoding="utf-8")
    method = read_config("method")
    generation = {}
    for m in method["mechanisms"]:
        oracle = build_ucogl_oracle(m, method["task_mode"], method["dataset"]["history_length"], method["dataset"]["prediction_length"])
        spec = getattr(oracle, "spec", None)
        generation[m] = asdict(spec) if is_dataclass(spec) else {"H": oracle.H, "T": oracle.T, "D": oracle.D, "states": oracle.K}
    write_json(OUTPUT / "oracle_generation_parameters.json", generation)
    paths = [p for root in ("configs/mc_pos_final", "fdgnet/mc_pos", "experiments/mc_pos_final", "tests/mc_pos")
             for p in (ROOT / root).rglob("*") if p.is_file() and p.suffix in (".py", ".yaml")]
    write_json(OUTPUT / "research_manifest.json", {
        "git_commit": git("rev-parse", "HEAD"), "branch": git("branch", "--show-current"),
        "recorded_utc": timestamp(), "conclusion": verdict, "completed": ["historical_audit", "methods", "budget",
                            "confirmation", "retrieval", "theory"], "confirmation_status": manifest["status"],
        "budget_training_runs": pulse["runs"], "confirmation_training_runs": manifest["runs"],
        "shared_data_seeds": manifest["resolved_macro_seeds"], "retrieval_records": e5["records"],
        "resources": resources,
        "source_sha256": {str(p.relative_to(ROOT)): hashlib.sha256(p.read_bytes()).hexdigest() for p in sorted(paths)},
        "history_protected": True,
    })


if __name__ == "__main__":
    finish()
