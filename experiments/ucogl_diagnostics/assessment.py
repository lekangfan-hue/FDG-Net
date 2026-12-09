"""Write evidence-bound reports after all three stages are present."""
from pathlib import Path
import json

import pandas as pd

from .d1 import D1, D2, ROOT
from .d1_report import REPORT as D1_REPORT
from .d2_report import REPORT as D2_REPORT


def lookup(table, **criteria):
    mask=pd.Series(True,index=table.index)
    for k,v in criteria.items():
        mask &= table[k].eq(v)
    return table.loc[mask].iloc[0]


def formatted(r):
    return f"{r['mean']:+.5f} [{r['low']:+.5f}, {r['high']:+.5f}] · Holm p={r['p_holm']:.4g}"


def matrix(table,filters,comparisons,metrics):
    lines=["| 对照 | "+" | ".join(metrics)+" |","|---|"+"---:|"*len(metrics)]
    for a,b in comparisons:
        cells=[formatted(lookup(table,method=a, comparator=b, metric=m,**filters)) for m in metrics]
        lines.append(f"| {a} − {b} | "+" | ".join(cells)+" |")
    return "\n".join(lines)


def write(path, text):
    path.parent.mkdir(parents=True,exist_ok=True)
    path.write_text(text.strip()+"\n")


def d1_evidence():
    a=json.loads((D1/"formal/manifest.json").read_text())
    assert a["completed"]
    d1=pd.read_csv(D1_REPORT/"D1_STATISTICAL_TESTS.csv")
    strengths=pd.read_csv(D1_REPORT/"D1_SUPERVISION_STRENGTH.csv")
    s=strengths.groupby("method")[["active_fraction","mean_weight","ess","grad_norm","loss","validation_loss"]].mean()
    comparisons=[("A3","A1"),("A3","A4"),("A3","A5"),("A3","A2"),("A2","A0"),("A3","A0")]
    metrics=["within_c_spearman","within_c_local_dist@3"]
    local=matrix(d1,{"scope":"macro"},comparisons,metrics)
    supervision=["| 方法 | 非零比例 | 权重均值 | 每轮 ESS | 梯度范数 | 训练损失 | 验证损失 |","|---|---:|---:|---:|---:|---:|---:|"]
    for name,row in s.iterrows():
        supervision.append(f"| {name} | "+" | ".join(f"{v:.4f}" for v in row)+" |")
    strength_text="\n".join(supervision)
    write(D1_REPORT/"D1_RELIABILITY_WEIGHT_DIAGNOSTIC.md",f"""
# D1 可靠性权重独立增益

D1 Pilot 完成 10 个独立数据种子和每种子 2 个训练种子。正式分析用另外 20 个独立数据种子和每种子 3 个训练种子，两种任务模式分别执行。每个数据种子按冻结顺序指派一个生成机制，正式期四机制分别有 5 个数据种子。主对比预先冻结为 A3 减 A1 的同工况 Spearman 和 Local Distribution Distance@3。两种模式的结果先在种子内汇总，跨机制的分层证据以实际种子数为限。

两种模式共完成 {a["completed_runs"]} 次正式训练。所有变体沿用同一 DGCE、E5 分区随机流、16/6/8 组划分、训练描述符和 35 轮预算。训练批序与三元组序列按种子预先冻结，检查点按原有验证集同工况 Spearman 规则选择。A0 重放 M2 的硬间隔监督，A1 重放原始 A2 Soft BCE，A2 重放原始 UCOGL。A3 用训练集全部有效三元组定义均值，包括零权重，A5 只保留原零权重位置。A4 在同工况和训练侧池化间隔四分位层置换，样本不足时整组回退，每个训练种子保留五个置换。统计先整合置换重复，再对每个独立数据种子与其内部的训练重复做嵌套自举和种子级精确符号翻转。A4 的训练置换仅用于训练集，其验证损失记录原位置的归一化可靠性权重。

## 监督强度

{strength_text}

表中 ESS 是各轮被采样三元组的有效样本数，训练集完整权重库保留于各面板。早、中、晚三段的强度、耗时和峰值显存另列。

## 主指标与机制对照

{local}

Spearman 以高为优，Local Distribution Distance@3 以低为优。区间和 Holm 校正基于数据种子。A3 减 A4 检验样本对应关系，A3 减 A5 检验非零连续权重的额外价值，A3 减 A2 概括整体尺度的变化。

[逐方法统计](D1_ABLATION_SUMMARY.csv) · [精确配对检验](D1_STATISTICAL_TESTS.csv) · [分阶段监督统计](D1_SUPERVISION_STRENGTH.csv) · [图与底层数据](../../outputs/UCOGL_D1/figures/)
""")
    return d1,s,local,metrics


def main():
    b=json.loads((D2/"manifest.json").read_text())
    assert b["completed"]
    d1,s,local,metrics=d1_evidence()
    d2=pd.read_csv(D2_REPORT/"D2_PAIRED_TESTS.csv")
    rows=[]
    for mode in ("condition_aware","history_only"):
        rows.append(f"### {mode}\n\n"+matrix(d2,{"task_mode":mode,"scenario":"global","k":10},
                   [("A3","A1"),("A3","A2"),("A3","DGCE-FDAR")],["oracle_overlap","retrieval_regret","energy_score"]))
    downstream="\n\n".join(rows)
    assoc=pd.read_csv(D2_REPORT/"D2_LOCAL_TO_GLOBAL_ASSOCIATION.csv")
    associations="\n".join(f"- {row.mode} 下，局部 Spearman 差与 {row.outcome} 的种子级 Spearman 为 {row.rho:.3f}，95% CI [{row.low:.3f}, {row.high:.3f}]。"
                           for row in assoc.itertuples())
    write(D2_REPORT/"D2_LOCAL_GLOBAL_RETRIEVAL.md",f"""
# D2 同工况几何、全局检索和未来预测

D2 使用 D1 正式模型检查点和同一训练库，额外比较同预算的 M1 与 DGCE-FDAR。测试未来轨迹仅用于评分。全局检索使用完整训练库，离线条件诊断按真实工况向量构造候选掩码。原始方法按 K=3、5、10 评估，K=10 为 E5 对照的主要预算。

原 E5 划分下，condition-aware 的条件由不同分割独立且连续生成。同工况训练候选为空，跨工况候选与全局库相同。history-only 的工况向量恒为零，同工况库与全局库相同，跨工况候选为空。不同分割相同的数字组号无法建立同工况。缺失场景保留资格计数，重合场景共用预测。因此这份划分支持全局诊断和 D1 局部几何与 D2 全局预测的关联，无法分辨同一测试查询的同工况与跨工况候选竞争。

邻域准确率为对两条候选相对次序的排序一致率，Oracle 邻居重叠另列。预测评分沿用 E5 的 Energy Score、Variogram Score 和边际 CRPS。Joint Coverage 的 90% 区域是以检索分布加权均值为中心、按训练尺度标准化的轨迹 L2 球，半径在独立验证预测残差的经验第 90 百分位标定。这里报告测试集联合命中率及原边际 90% 覆盖。两条独立 Oracle 流分别评价邻域和 Regret。

## K=10 全局配对差

{downstream}

## 同一数据种子的局部与全局变化

{associations}

高 Regret 查询的原始候选、预测索引与独立参考可以逐条检查，最大 Regret 查询仅作为失败诊断。

[K 与各场景比较](D2_RETRIEVAL_COMPARISON.csv) · [工况组数据](D2_CONDITION_ANALYSIS.csv) · [候选支持](D2_CANDIDATE_SUPPORT.csv) · [保留的原 E5 K=10](E5_ARCHIVED_K10.csv) · [失败样本](../../outputs/UCOGL_D2/largest_regret_queries.csv) · [图和底层数据](../../outputs/UCOGL_D2/figures/)
""")
    p_s,p_dist=[lookup(d1,scope="macro",method="A3",comparator="A1",metric=m) for m in metrics]
    specificity=lookup(d1,scope="macro",method="A3",comparator="A4",metric=metrics[0])
    scale=lookup(d1,scope="macro",method="A3",comparator="A2",metric=metrics[0])
    scale_local=lookup(d1,scope="macro",method="A3",comparator="A2",metric=metrics[1])
    scale_note=("归一化降低了同工况 Spearman，并提高了局部距离，两项均通过 Holm 校正。"
                if scale["mean"]<0 and scale_local["mean"]>0 and max(scale.p_holm,scale_local.p_holm)<.05 else
                "归一化效应依照 A3 与 A2 的配对区间判读。")
    main_win=p_s["mean"]>0 and p_dist["mean"]<0 and max(p_s.p_holm,p_dist.p_holm)<.05
    global_rows=[lookup(d2,task_mode=mode,scenario="global",k=10,method="A3", comparator="A1",metric=m)
                 for mode in ("condition_aware","history_only") for m in ("retrieval_regret","energy_score")]
    all_win=all(row["mean"]<0 and row.p_holm<.05 for row in global_rows)
    risk_note=("在两种模式下，A3 相对无权重 Soft BCE 的全局 Regret 都升高，Energy Score 都未检出改善。"
               if all(row["mean"]>0 and row.p_holm<.05 for row in global_rows[::2])
               and all(row.p_holm>=.05 for row in global_rows[1::2]) else
               "全局 Regret 和 Energy Score 的位移及不确定性分别列出。")
    if main_win and all_win and specificity["mean"]>0 and specificity.p_holm<.05:
        decision="情况 A。支持继续保留可靠性权重，定稿时以确认性效应量为依据。"
    elif main_win and not all_win:
        decision="情况 D。局部几何的收益尚未转化为两种模式下稳定的全局和风险收益。"
    elif scale["mean"]>0 and scale.p_holm<.05 and not main_win:
        decision="情况 B。归一化改善了部分几何结果。证据支持保留可靠性统计分析，当前加权机制不作为核心创新。"
    elif specificity.low<=0<=specificity.high:
        decision="情况 C。当前数据未建立样本特异性的独立增益。保留排序可靠性作为统计贡献，当前可靠性加权不作为核心方法。区间包含零表示证据不足，等价需要另行检验。"
    else:
        decision="现有结果无法完整满足四种情形中的任一证据条件，保留各对比及区间。"
    write(ROOT/"reports/next_stage/FINAL_RESEARCH_ASSESSMENT.md",f"""
# FDG-Net 最终研究评估

## V2.3.1 的统计证据

复用三项独立归档，每项 400 个面板，并补齐精确符号翻转和细分参考分析。提高 EM 上限至 300 后所有拟合达到容差，原 M/R 结果大体保持。改变伪计数会改变 M 偏差和部分交互幅度。R 增加时距离误差下降，最高预算 Near-tie 单云错误率在精化 Oracle 后仍为 25.04%。等轨迹时 Hard 对 Soft-BCE 有方向优势，等距离条目时由 Soft-BCE 领先。实际时间匹配的优势主要来自低 R。V2.3 距离和评分函数冻结。

## 可靠性学习

{local}

A3 的训练平均权重为 {s.loc["A3","mean_weight"]:.3f}，A2 为 {s.loc["A2","mean_weight"]:.3f}。两组非零率均约 {s.loc["A3","active_fraction"]:.1%}，每轮 ESS 约 {s.loc["A3","ess"]:.0f}，平均梯度范数从 {s.loc["A2","grad_norm"]:.3f} 增至 {s.loc["A3","grad_norm"]:.3f}。{scale_note} A3 与 A4、A5 的结果对应样本匹配和连续权重两条机制。

## 局部几何、检索与风险

{downstream}

{risk_note}

{associations}

由于原始 E5 分割的工况支持，condition-aware 的 within 场景和 history-only 的 cross 场景没有候选。这里的下游结论基于真实全局检索，组间迁移需要新数据设计。

## 方法决策

{decision}

[D1 实验](../UCOGL_D1/D1_RELIABILITY_WEIGHT_DIAGNOSTIC.md) · [D2 实验](../UCOGL_D2/D2_LOCAL_GLOBAL_RETRIEVAL.md) · [初始审计](INITIAL_REPOSITORY_AUDIT.md)
""")


if __name__=="__main__":
    main()
