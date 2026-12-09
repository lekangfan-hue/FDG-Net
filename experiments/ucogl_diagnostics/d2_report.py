"""Report D2 candidate support, paired scores, and the local/global association."""
import json
import platform

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

from .d1 import BASE, CONFIG, D1,D2,E5,PLAN,ROOT,data_cells,git,save_json
from .d1_report import figure
from .statistics import adjust, paired, seed_statistics


REPORT=ROOT/"reports/UCOGL_D2"
METRICS=["oracle_overlap","retrieval_regret","local_w1","top_k_local_energy","energy_distance","rank_correlation",
         "neighborhood_rank_correlation","rank_accuracy","energy_score","variogram_score","crps","coverage_90",
         "joint_coverage_90","stream_b_retrieval_regret","stream_b_overlap"]


def read_queries():
    shards=[]
    for ds,mech,mode in data_cells("formal"):
        folder=D2/f"{ds}_{mode}"
        if not (folder/"manifest.json").exists():
            raise RuntimeError(f"Incomplete D2 cell {folder.name}")
        shards.append(pd.read_csv(folder/"queries.csv.gz"))
    return pd.concat(shards,ignore_index=True)


def figures(mode,table,condition,associations):
    mask=(table.task_mode==mode)&(table.method.isin(["A0","A1","A2","A3","M1","DGCE-FDAR"]))
    for i,(metric,k,x) in enumerate([("oracle_overlap",10,"scenario"),("retrieval_regret",None,"k")],1):
        selected=table[mask & table.metric.eq(metric) & (table.k.eq(k) if k else table.scenario.eq("global"))]
        figure(selected,f"D2_{i}_{mode}",x,"mean","method",folder=D2/"figures")
    sample=associations.loc[associations.task_mode==mode].sort_values("local_spearman_delta")
    figure(sample,f"D2_3_{mode}","local_spearman_delta","regret_delta",folder=D2/"figures",connect=False)
    pick=condition[condition.task_mode.eq(mode)&condition.k.eq(10)&condition.scenario.eq("global")]
    rows=[]
    for (group,method),part in pick.groupby(["query_group","method"]):
        rows.append(dict(ordinal_group=group,method=method,**seed_statistics(part,"retrieval_regret")))
    figure(pd.DataFrame(rows),f"D2_4_{mode}","ordinal_group","mean","method",folder=D2/"figures")


def associations(raw, d1):
    rows=[]
    for mode,g in raw[(raw.scenario=="global")&(raw.k==10)].groupby("task_mode"):
        local=d1[d1.task_mode.eq(mode)].groupby(["data_seed","method"]).within_c_spearman.mean().unstack()
        scores=g.groupby(["data_seed","method"])[["retrieval_regret","energy_score"]].mean().unstack()
        for ds in local.index:
            rows.append(dict(task_mode=mode,data_seed=ds,local_spearman_delta=local.loc[ds,"A3"]-local.loc[ds,"A1"],
                        regret_delta=scores.loc[ds,("retrieval_regret","A3")]-scores.loc[ds,("retrieval_regret","A1")],
                        energy_score_delta=scores.loc[ds,("energy_score","A3")]-scores.loc[ds,("energy_score","A1")]))
    result=pd.DataFrame(rows)
    result.to_csv(D2/"local_global_paired_by_seed.csv",index=False)
    rng=np.random.default_rng(4319)
    estimates=[]
    for mode,g in result.groupby("task_mode"):
        for y in ("regret_delta","energy_score_delta"):
            val=g[["local_spearman_delta",y]].to_numpy()
            draws=rng.integers(len(val),size=(2000,len(val)))
            bootstrap=[spearmanr(val[i,0],val[i,1]).statistic for i in draws]
            lo,hi=np.nanquantile(bootstrap,[.025,.975])
            estimates.append(dict(mode=mode,outcome=y,n=len(val),rho=spearmanr(val[:,0],val[:,1]).statistic,low=lo,high=hi))
    pd.DataFrame(estimates).to_csv(REPORT/"D2_LOCAL_TO_GLOBAL_ASSOCIATION.csv",index=False)
    return result


def main():
    REPORT.mkdir(parents=True,exist_ok=True)
    queries=read_queries()
    support=queries.groupby(["task_mode","scenario","k"],as_index=False).agg(
        query_records=("query","size"),eligible_records=("eligible","sum"),min_candidates=("candidate_count","min"),
        max_candidates=("candidate_count","max"))
    support.to_csv(REPORT/"D2_CANDIDATE_SUPPORT.csv",index=False)
    e=queries[queries.eligible].copy()
    grouping=["task_mode","mechanism","scenario","k","method","data_seed","train_seed"]
    aggregate=e.groupby(grouping,as_index=False)[METRICS].mean()
    aggregate.to_csv(D2/"retrieval_by_seed.csv",index=False)
    condition=e.groupby([*grouping,"query_group"],as_index=False)[METRICS].mean()
    condition.to_csv(REPORT/"D2_CONDITION_ANALYSIS.csv",index=False)
    estimates,tests=[],[]
    for keys,g in aggregate.groupby(["task_mode","scenario","k"]):
        detail=dict(zip(("task_mode","scenario","k"),keys))
        for metric in METRICS:
            for m,part in g.groupby("method"):
                estimates.append(dict(**detail,method=m,metric=metric,**seed_statistics(part,metric)))
            for b in ("A1","A2","A0","M1","DGCE-FDAR"):
                tests.append(dict(**detail,method="A3",comparator=b,metric=metric,
                                  **paired(g,("A3",b),metric)))
    table=pd.DataFrame(estimates)
    table.to_csv(REPORT/"D2_RETRIEVAL_COMPARISON.csv",index=False)
    adjust(pd.DataFrame(tests),["task_mode","scenario","k"]).to_csv(REPORT/"D2_PAIRED_TESTS.csv",index=False)
    d1=pd.read_csv(D1/"formal/raw_metrics.csv")
    related=associations(aggregate,d1)
    for mode in PLAN["task_modes"]:
        figures(mode,table,condition,related)
    fail=e[(e.scenario=="global")&(e.k==10)].sort_values("retrieval_regret",ascending=False)
    fail.groupby(["method","task_mode"]).head(10).to_csv(D2/"largest_regret_queries.csv",index=False)
    workers=[json.loads(p.read_text()) for p in sorted(D2.glob("worker_*.json"))]
    p=ROOT/"reports/ucogl_final_validation/e5_partitioned"
    orig=[]
    for mode in PLAN["task_modes"]:
        frame=pd.read_csv(p/mode/"e5_retrieval_summary.csv")
        orig.append(frame[frame.k==10])
    pd.concat(orig,ignore_index=True).to_csv(REPORT/"E5_ARCHIVED_K10.csv",index=False)
    save_json(D2/"manifest.json",dict(experiment_id="UCOGL-D2",git_commit=git("rev-parse","HEAD"),branch=git("branch","--show-current"),
              config_path=str(CONFIG.relative_to(ROOT)),random_seeds=PLAN["formal_seeds"],train_seeds=PLAN["formal_train_seeds"],
              data_split=E5["dataset"],model_config=BASE["model"],oracle_config={"cross_reference_m":PLAN["cross_reference_m"],
                  "reference_streams":PLAN["cross_reference_streams"]},runtime=workers,device=workers[0]["device"],completed=True,
              failed_runs=sorted(str(x) for x in (D2/"failures").glob("*.json")),environment=dict(python=platform.python_version(),numpy=np.__version__),
              output_files=sorted(str(x.relative_to(D2)) for x in D2.rglob("*") if x.is_file())))


if __name__=="__main__":
    main()
