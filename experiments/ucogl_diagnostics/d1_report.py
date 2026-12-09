"""Verify Pilot completeness and summarize the prespecified D1 analysis."""
import argparse
import hashlib
import json
from pathlib import Path
import platform

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch

from .d1 import BASE, CONFIG, D1, E5, HP, PLAN, ROOT, cases, cell_path, data_cells, git, run_path, save_json
from .statistics import adjust, paired, seed_statistics


PRIMARY=PLAN["primary_metrics"]
SECONDARY=["within_c_kendall","within_c_pairwise_acc","within_c_precision@3","within_c_local_w1@3","within_c_local_regret@3"]
COMPARISONS=[tuple(PLAN["primary_comparison"]),("A3","A4"),("A3","A5"),("A3","A2"),("A2","A0"),("A3","A0")]
REPORT=ROOT/"reports/UCOGL_D1"


def completed(stage):
    records, histories=[],[]
    expected=[]
    for seed,mech,mode in data_cells(stage):
        cell=cell_path(stage,seed,mode)
        for ts in PLAN[f"{stage}_train_seeds"]:
            for a,p in cases():
                path=run_path(cell,ts,a,p)
                expected.append(path)
                if not (path/"metrics.json").is_file():
                    continue
                row=json.loads((path/"metrics.json").read_text())
                assert row["trained_steps"]==PLAN["epochs"]*(E5["dataset"]["n_train_groups"]//BASE["training"]["groups_per_batch"])
                assert (path/"best_model.pt").is_file() and np.isfinite([row[k] for k in PRIMARY]).all()
                records.append(row)
                hist=pd.read_csv(path/"train_history.csv")
                for col in ("data_seed","train_seed","task_mode","mechanism","method","permutation"):
                    hist[col]=row[col]
                histories.append(hist)
    return expected,pd.DataFrame(records),pd.concat(histories,ignore_index=True) if histories else pd.DataFrame()


def figure(table,name,x,y,series=None,*,folder=None,connect=True):
    folder=folder or D1/"figures"
    folder.mkdir(exist_ok=True)
    table.to_csv(folder/f"{name}.csv",index=False)
    fig,ax=plt.subplots(figsize=(6,3.7),layout="constrained")
    groups=table.groupby(series) if series else [(None,table)]
    for label,group in groups:
        if {"low","high"}<=set(group.columns):
            yerr=np.maximum(0,[group[y]-group.low,group.high-group[y]])
        else:
            yerr=None
        ax.errorbar(group[x],group[y],yerr=yerr,capsize=2,marker="o",markersize=2.5,label=label,
                    linestyle="-" if connect else "none")
    ax.set(xlabel=x,ylabel=y)
    ax.grid(axis="y",alpha=.25)
    if series:
        ax.legend(fontsize=7,ncol=2)
    for fmt in ("png","pdf"):
        fig.savefig(folder/f"{name}.{fmt}",dpi=180)
    plt.close(fig)


def manifest(stage, expected, raw):
    folder=D1/stage
    failures=list((folder/"failures").glob("*.json"))
    workers=[json.loads(p.read_text()) for p in sorted(folder.glob("worker_*.json"))]
    source_paths=[CONFIG,*sorted((ROOT/"experiments/ucogl_diagnostics").glob("*.py"))]
    fingerprints={str(p.relative_to(ROOT)):hashlib.sha256(p.read_bytes()).hexdigest() for p in source_paths}
    cpu_info=Path("/proc/cpuinfo")
    cpu_names=(ln.split(":",1)[1].strip() for ln in cpu_info.read_text().splitlines()
               if ln.startswith("model name")) if cpu_info.is_file() else iter(())
    save_json(folder/"manifest.json",dict(experiment_id=f"UCOGL-D1-{stage}",git_commit=git("rev-parse","HEAD"),
             branch=git("branch","--show-current"),config_path=str(CONFIG.relative_to(ROOT)),runtime=workers,
             data_split=E5["dataset"],random_seeds={k:PLAN[k] for k in (f"{stage}_seeds",f"{stage}_train_seeds","permutation_seeds")},
             model_config=BASE["model"],oracle_config=dict(mechanisms=PLAN["mechanisms_by_seed"],hyperparameters=HP,reference=E5["dataset"]["mc_test_ref"]),
             device=raw.device.unique().tolist() if len(raw) else [],environment=dict(python=platform.python_version(),
                 torch=torch.__version__,numpy=np.__version__,pandas=pd.__version__,cuda=torch.version.cuda,
                 machine=platform.machine(),cpu_model=next(cpu_names,platform.processor())),
             completed=len(raw)==len(expected),completed_runs=len(raw),expected_runs=len(expected),failed_runs=[str(p) for p in failures],
             output_files=[str(p.relative_to(folder)) for p in sorted(folder.rglob("*")) if p.is_file()],
             sha256=fingerprints))


def main(stage):
    expected,raw,history=completed(stage)
    folder=D1/stage
    raw.to_csv(folder/"raw_metrics.csv",index=False)
    history.to_csv(folder/"epoch_telemetry.csv.gz",index=False)
    if len(raw)!=len(expected):
        manifest(stage,expected,raw)
        raise RuntimeError(f"{stage}: completed {len(raw)} of {len(expected)} runs")
    assert raw.groupby(["data_seed","task_mode","train_seed"]).size().eq(10).all()
    ref=raw.groupby(["data_seed","task_mode"]).dataset_hash.nunique()
    assert ref.eq(1).all()
    if stage=="pilot":
        pilot=raw.groupby(["method","task_mode"])[["runtime",*PRIMARY]].agg(["mean","std","median"])
        pilot.to_csv(folder/"pilot_cost_and_variance.csv")
        manifest(stage,expected,raw)
        return
    REPORT.mkdir(parents=True,exist_ok=True)
    keys=["data_seed","task_mode","train_seed","method"]
    raw=raw.merge(history.groupby(keys,as_index=False).ess.mean(),on=keys,validate="many_to_one")
    summary,tests=[],[]
    modes=[("macro",raw), *list(raw.groupby("task_mode"))]
    for label,part in modes:
        for metric in [*PRIMARY,*SECONDARY,"ess"]:
            for method,group in part.groupby("method"):
                summary.append(dict(scope=label,metric=metric,method=method,**seed_statistics(group,metric)))
            for a,b in COMPARISONS:
                is_primary=label=="macro" and (a,b)==tuple(PLAN["primary_comparison"]) and metric in PRIMARY
                tests.append(dict(scope=label,metric=metric,method=a,comparator=b,family="primary" if is_primary else "mechanistic",
                                  **paired(part,(a,b),metric)))
    summaries=pd.DataFrame(summary)
    summaries.to_csv(REPORT/"D1_ABLATION_SUMMARY.csv",index=False)
    adjust(pd.DataFrame(tests),["scope","family"]).to_csv(REPORT/"D1_STATISTICAL_TESTS.csv",index=False)
    for i,(metric,name) in enumerate(zip(PRIMARY,("spearman","local_distance"))):
        plot=summaries[(summaries.scope=="macro")&(summaries.metric==metric)]
        figure(plot,f"0{i+1}_{name}","method","mean")
    for i,metric in enumerate(("active_fraction","ess","grad_norm","loss"),3):
        points=[]
        for (epoch,method),part in history.groupby(["epoch","method"]):
            points.append(dict(epoch=epoch,method=method,**seed_statistics(part,metric)))
        figure(pd.DataFrame(points),f"0{i}_{metric}","epoch","mean","method")
    weights=[]
    for seed,mech,mode in data_cells(stage):
        with np.load(cell_path(stage,seed,mode)/"weights.npz") as z:
            w=z["original"]
            unit={"A0":np.ones_like(w),"A1":np.ones_like(w),"A2":w,"A3":w/w.mean(),
                  "A4":z[f"shuffle_{PLAN['permutation_seeds'][0]}"]/w.mean(),"A5":(w>0)/(w>0).mean()}
            for a,values in unit.items():
                h, edges=np.histogram(values,bins=np.linspace(0,8,41))
                weights.extend(dict(data_seed=seed,task_mode=mode,method=a,bin_left=v,fraction=n/len(values))
                               for n,v in zip(h,edges[:-1]))
    hist=pd.DataFrame(weights)
    hist.to_csv(D1/"figures/07_weight_distribution_by_seed.csv",index=False)
    figure(hist.groupby(["method","bin_left"],as_index=False).fraction.mean(),"07_weight_distribution","bin_left","fraction","method")
    early=history.assign(period=pd.cut(history.epoch,[0,11,23,35],labels=["early","middle","late"]))
    early.groupby(["data_seed","task_mode","train_seed","method","period"],observed=True)[
        ["active_fraction","mean_weight","weight_variance","ess","loss","grad_norm","validation_loss","runtime","gpu_memory"]
    ].mean().to_csv(REPORT/"D1_SUPERVISION_STRENGTH.csv")
    manifest(stage,expected,raw)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("stage",choices=("pilot","formal"))
    main(p.parse_args().stage)
