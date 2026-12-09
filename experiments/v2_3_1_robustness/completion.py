"""Complete the archived V2.3.1 evidence without regenerating experimental data."""
from itertools import combinations
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from experiments.v2_3_finite_sample_geometry.analysis import SeedIntervals
from experiments.v2_3_finite_sample_geometry.estimation import margins
from experiments.v2_3_finite_sample_geometry.metrics import BUCKETS, _acc, _tau
from fdgnet.mc_pos.soft_ordinal import half_vote
from fdgnet.ucogl.statistics import holm_adjust
from .analysis import METRICS, new_references, stable_gaps
from .common import ALLOCATIONS, BASE, CFG_PATH, KEY, METHODS, OLD_CONFIG, OUT, REPORT, destination, git, metadata, panels, json_write, utc
from .exact import exact_sign_flip


def check_baseline():
    assert git("rev-parse", "v2.3-finite-sample-geometry")==BASE
    assert git("branch","--show-current")=="v2.3.1-robustness-completion"
    assert git("diff","--name-only",BASE,"--","fdgnet","outputs/V2.3","configs/V2.3","reports/V2.3")==""


def statistics(values, ci):
    return dict(**ci.summary(values,test=True), p_exact=exact_sign_flip(values))


def factors(data, scenario, metrics, ci):
    x, y = np.log2(ALLOCATIONS.T)
    design = np.stack((np.ones_like(x), x-x.mean(), y-y.mean(), (x-x.mean())*(y-y.mean())),axis=-1)
    fit = np.linalg.pinv(design)
    cols = pd.MultiIndex.from_tuples(map(tuple, ALLOCATIONS.tolist()), names=["M","R"])
    rows = []
    for label, selection in data.groupby(scenario):
        for keys in ([],["mechanism"],["dimension"],["gap"]):
            if keys and keys[0] not in selection:
                continue
            groups = selection.groupby(keys[0]) if keys else [("all",selection)]
            for level, group in groups:
                for metric in metrics:
                    v = group.groupby(["data_seed","M","R"])[metric].mean().unstack(["M","R"]).reindex(columns=cols).dropna()
                    slopes = v.to_numpy() @ fit.T
                    for j,t in enumerate(("M","R","M×R"),1):
                        rows.append(dict(scenario=label,stratum=keys[0] if keys else "macro",level=level,metric=metric,
                                         term=t,**statistics(slopes[:,j],ci)))
    return rows


def reference_detail():
    rows = []
    for path in panels():
        ident = metadata(path)
        with np.load(path) as raw:
            ref = raw["reference_distance"]
            left,right = raw["triplet_left"],raw["triplet_right"]
            estimated = margins(raw["distance"][-1],left,right)
        latest = list(new_references(destination("oracle",path),ref))
        _, target, streams = latest[-1]
        base_gap, _, buckets = stable_gaps(dict(triplet_left=left,triplet_right=right),target,streams)
        for label, d, _ in [("V2.3",ref,None),*latest]:
            g = margins(d,left,right)
            for idx,gap in enumerate(("all",*BUCKETS),-1):
                use = buckets==idx if idx>=0 else np.ones(len(buckets),dtype=bool)
                dist_pairs = np.r_[left[use],right[use]]
                error = np.abs(d[dist_pairs]-target[dist_pairs])
                truth = half_vote(g[use])
                rows.append(dict(**ident, reference=label, gap=gap, M=128,R=128,
                                 distance_absolute_difference=error.mean(),
                                 distance_relative_difference=error.mean()/max(target[dist_pairs].mean(),1e-12),
                                 pairwise_accuracy=_acc(half_vote(estimated[...,use]),truth),
                                 rank_flip=(truth!=half_vote(base_gap[use])).mean(),
                                 kendall=_tau(estimated[...,use].reshape(-1,int(use.sum())),g[use])))
    return pd.DataFrame(rows)


def save(frame, name):
    frame.to_csv(OUT/"completion"/(name+".csv"),index=False)


def plot(frame, name, x, y, lo, hi, label, ylabel):
    save(frame,name)
    fig,ax=plt.subplots(figsize=(5.7,3.5),layout="constrained")
    for value, group in frame.groupby(label,sort=False):
        ax.errorbar(group[x],group[y],yerr=np.maximum(0,[group[y]-group[lo],group[hi]-group[y]]),marker="o",capsize=3,label=value)
    ax.set_ylabel(ylabel)
    ax.grid(axis="y",alpha=.25)
    if frame[label].nunique()>1:
        ax.legend(frameon=False,fontsize=8)
    for fmt in ("pdf","png"):
        fig.savefig(OUT/"completion"/f"{name}.{fmt}",dpi=180)
    plt.close(fig)


def main():
    check_baseline()
    start=utc()
    (OUT/"completion").mkdir(parents=True,exist_ok=True)
    ci=SeedIntervals(OLD_CONFIG)
    d=pd.read_csv(OUT/"em/distance_by_seed.csv.gz")
    d=d[d.scope=="all"]
    w=pd.read_csv(OUT/"em/convergence_by_seed.csv")
    detail=reference_detail()
    save(detail,"oracle_reference_gap_by_seed")
    o=pd.read_csv(OUT/"oracle/ranking_by_seed.csv.gz")
    g=pd.read_csv(OUT/"em/gap_by_seed.csv.gz")
    tests=factors(d,"variant",METRICS+[f"delta_{m}" for m in METRICS],ci)
    tests+=factors(g,"variant",["delta_pairwise_accuracy"],ci)
    tests+=factors(o[o.gap=="all"],"level",METRICS,ci)
    tests+=factors(o[o.gap!="all"],"level",["pairwise_accuracy"],ci)
    exact=pd.DataFrame(tests)
    exact["p_exact_holm"]=exact.groupby(["scenario","stratum"])["p_exact"].transform(holm_adjust)
    save(exact,"exact_factorial_tests")
    budgets=pd.read_csv(OUT/"budget/ranking_by_seed.csv.gz")
    matching=pd.read_json(OUT/"budget/allocation.json")
    shared=budgets[budgets.protocol.eq("A") & budgets.method.ne(METHODS[0])]
    rows=[]
    for mode in ("A","B","C"):
        part=pd.concat([shared,budgets[budgets.protocol.eq(mode)&budgets.method.eq(METHODS[0])]])
        if mode=="C":
            part=part.merge(matching[matching.match_all_C][["dimension","M","R"]],on=["dimension","M","R"])
        for gap, group in part.groupby("gap"):
            for metric in ("pairwise_accuracy","kendall","brier_score","ece"):
                p=group.groupby(["data_seed","method"])[metric].mean().unstack()
                for a,b in combinations(METHODS,2):
                    rows.append(dict(protocol=mode,gap=gap,metric=metric,method=a,comparator=b,**statistics(p[a]-p[b],ci)))
    stats=pd.DataFrame(rows)
    stats["p_exact_holm"]=stats.groupby(["protocol","metric"])["p_exact"].transform(holm_adjust)
    save(stats,"exact_budget_tests")
    rrows=[]
    for (family,level,gap), group in detail.groupby(["mechanism","reference","gap"]):
        for metric in ("rank_flip","pairwise_accuracy","kendall","distance_absolute_difference","distance_relative_difference"):
            rrows.append(dict(mechanism=family,reference=level,gap=gap,metric=metric,**ci.summary(group.groupby("data_seed")[metric].mean())))
    rs=pd.DataFrame(rrows)
    save(rs,"oracle_reference_gap_intervals")
    points=[]
    for name, sub in w.groupby("variant"):
        seed=sub.groupby("data_seed").convergence_rate.mean()
        points.append(dict(variant=name,group="EM",**ci.summary(seed)))
    points.insert(0,dict(variant="V2.3",group="EM",**ci.summary(w[w.variant=="cap300"].groupby("data_seed").baseline_convergence_rate.mean())))
    plot(pd.DataFrame(points),"em_convergence","variant","mean","ci_low","ci_high","group","EM convergence rate")
    rr=rs[(rs.metric=="rank_flip") & (rs.gap=="all") & rs.reference.str.startswith("N")].copy()
    rr["N"]=rr.reference.str[1:].astype(int)
    plot(rr.sort_values("N"),"reference_rank_flips","N","mean","ci_low","ci_high","mechanism","Rank flip relative to highest budget")
    s=pd.read_csv(OUT/"budget/macro_averages.csv")
    s=s[(s.gap=="all") & (s.metric=="pairwise_accuracy") & ((s.protocol!="C") | (s.scope=="within_time_tolerance"))]
    plot(s,"budget_accuracy","protocol","mean","ci_low","ci_high","method","Pairwise accuracy")
    for phase in ("em","oracle","budget"):
        folder=OUT/phase
        workers=[json.loads(p.read_text()) for p in sorted(folder.glob("worker_*.json"))]
        json_write(folder/"manifest.json",dict(experiment_id=f"V2.3.1-{phase}",git_commit="1edc81f63e893e3632a04d5786a372b69ca3fdc9",
                   base_commit=BASE,branch=git("branch","--show-current"),config_path=str(CFG_PATH.relative_to(OUT.parents[1])),
                   random_seeds=list(range(2036,2056)),data_split="400 original V2.3 fixed Oracle panels",
                   model_config=None,oracle_config="configs/V2.3/factorial.yaml",runtime=workers,device="RTX 4090 CUDA",
                   completed=len(list((folder/"panels").glob("*.npz")))==400,failed_runs=sum(len(x["failures"]) for x in workers),
                   output_files=[str(p.relative_to(folder)) for p in sorted(folder.rglob("*")) if p.is_file()]))
    json_write(OUT/"completion/manifest.json",dict(experiment_id="V2.3.1 archived analysis completion",
                git_commit=git("rev-parse","HEAD"),branch=git("branch","--show-current"),random_seeds=list(range(2036,2056)),
                start=start,stop=utc(),completed=True,failed_runs=0))


if __name__=="__main__":
    main()
