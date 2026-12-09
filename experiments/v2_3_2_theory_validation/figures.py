"""Paper figures with independent-seed intervals and exported source tables."""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from .common import OUT, done, require, write_csv
from .statistical_tests import summaries


def save(name,data,fig):
    folder=OUT/"figures"
    folder.mkdir(exist_ok=True)
    write_csv(folder/f"{name}.csv",data)
    fig.savefig(folder/f"{name}.pdf")
    fig.savefig(folder/f"{name}.png",dpi=210)
    plt.close(fig)


def graph(name,data,x,xlabel,ylabel,show_legend=True):
    fig,ax=plt.subplots(figsize=(5.9,3.75),layout="constrained")
    colors=["#235688","#bd592b","#2d8068","#7865a5","#43484d"]
    for idx,(series,rows) in enumerate(data.groupby("series",sort=False)):
        measures=np.maximum(0.,[rows["mean"]-rows.low,rows.high-rows["mean"]])
        ax.errorbar(rows[x],rows["mean"],yerr=measures,label=series,fmt="o-",markersize=3.7,
                    color=colors[idx%len(colors)],capsize=3,linewidth=1.25)
    ax.set(xlabel=xlabel,ylabel=ylabel)
    ax.grid(axis="y",alpha=.25)
    if show_legend:
        ax.legend(frameon=False,fontsize=8)
    if x in ("M","R","absolute_gap"):
        ax.set_xscale("log",base=2 if x in ("M","R") else 10)
    if x in ("M","R"):
        ticks=sorted(data[x].unique())
        ax.set_xticks(ticks,labels=ticks)
    save(name,data,fig)


def evidence_chain():
    points=[("Finite history M",.21,.92),("Future samples R",.80,.92),
            ("Fitted mixture and conditional geometry",.21,.77),("Finite-R V bias",.66,.77),
            ("History variance",.21,.62),("Future variance",.87,.62),
            ("Oriented effective gap and total variance",.50,.45),("Cantelli ranking-error bound",.50,.31),
            ("Five archived trajectory laws",.50,.19),("Light- and heavy-tail applicability",.50,.07)]
    edges=[(0,2),(1,3),(1,5),(2,4),(2,6),(3,6),(4,6),(5,6),(6,7),(7,8),(8,9)]
    fig,ax=plt.subplots(figsize=(8,6.5),layout="constrained")
    ax.set_axis_off()
    for a,b in edges:
        _,x,y=points[a]
        _,u,v=points[b]
        ax.annotate("",xy=(u,v+.035),xytext=(x,y-.033),
                    arrowprops=dict(arrowstyle="-|>",color="#748396",lw=1.2))
    for label,x,y in points:
        ax.text(x,y,label,ha="center",va="center",fontsize=10,
                bbox=dict(boxstyle="round,pad=.43",facecolor="#f0f4f8",edgecolor="#6e869e",lw=.85))
    save("07_evidence_chain",pd.DataFrame([dict(source=points[a][0],target=points[b][0]) for a,b in edges]),fig)


def figures():
    require("analysis")
    plt.rcParams.update({"font.size":10,"axes.spines.top":False,"axes.spines.right":False,"pdf.fonttype":42})
    b=pd.read_csv(OUT/"finite_R_bias.csv")
    m=summaries(b,["R"],["pair_correction","heldout_v_bias","heldout_u_bias"])
    m["series"]=m.metric.map(dict(pair_correction="Expected V increment",heldout_v_bias="Held-out V shift",
                                  heldout_u_bias="Held-out U shift"))
    graph("01_finite_R_bias",m,"R","Future trajectories R","Squared Energy shift")
    var=pd.read_csv(OUT/"variance_decomposition.csv")
    for idx,axis,fixed in ((2,"M","R"),(3,"R","M")):
        p=summaries(var.loc[var[fixed]==128],[axis],["history_variance","future_variance"])
        p["series"]=p.metric.map(dict(history_variance="History",future_variance="Future sampling"))
        graph(f"0{idx}_{axis}_variance",p,axis,f"{axis} ({fixed}=128)","Squared-gap variance")
    p=pd.read_csv(OUT/"gap_probability.csv")
    x=p[p.metric=="absolute_true_gap"][["bin","mean"]].rename(columns={"mean":"absolute_gap"})
    q=p.merge(x,on="bin")
    selected=q[q.metric.isin(["archived_half_error","weak_error","plugin_bound","split_error","split_bound"])].copy()
    selected["series"]=selected.metric.map(dict(archived_half_error="Archived half-tie error",weak_error="Weak error",
                                              plugin_bound="Plug-in Cantelli",split_error="Held-out weak error",
                                              split_bound="First-half plug-in"))
    graph("04_gap_error",selected[selected.metric=="archived_half_error"],"absolute_gap","Absolute Oracle squared gap","Error rate",False)
    graph("05_gap_bound",selected[selected.metric.isin(["weak_error","plugin_bound"])],"absolute_gap",
          "Absolute Oracle squared gap","Probability")
    t=pd.read_csv(OUT/"tail_analysis.csv")
    t=summaries(t[t.M==128],["mechanism"],["norm_q99_to_median","norm_q999_to_median"])
    t["series"]=t.metric.map(dict(norm_q99_to_median="Q99 / median",norm_q999_to_median="Q99.9 / median"))
    graph("06_tail_ratios",t,"mechanism","Oracle mechanism","Transformed norm ratio")
    evidence_chain()
    done("figures",figures=7)
