"""Average model seeds first, resample adjacent blocks, separate primary and extension."""
from .forecast_data import *
from fdgnet.ucogl.statistics import holm_adjust
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

def effects(block):
    order=np.random.default_rng(126306).integers(0,30,(10000,10,1))
    indices=((order+np.arange(3))%30).reshape(10000,30)
    rows=[]
    for (dataset,task),g in block[block.task!="direct"].groupby(["dataset","task"]):
        w=g.pivot(index="period",columns="method",values="es")
        assert w.shape==(30,9) and not w.isna().any().any()
        for method in w:
            if method=="M8":
                continue
            d=(w[method]-w.M8).to_numpy()
            samples=d[indices].mean(1)
            low,high=np.quantile(samples,[.025,.975])
            p=(1+(abs(samples-d.mean())>=abs(d.mean())).sum())/(len(samples)+1)
            rows.append(dict(dataset=dataset,task=task,control=method,mean=d.mean(),sd=d.std(ddof=1),
                       n_periods=30,positive=(d>0).sum(),low=low,high=high,p=p,
                       dz=d.mean()/d.std(ddof=1),primary=dataset!="traffic"))
    frame=pd.DataFrame(rows)
    for key,g in frame.groupby("primary"):
        frame.loc[g.index,"holm"]=holm_adjust(g.p)
    write_csv(ST/"forecast.csv",frame)
    print(frame.query("control=='M2'").to_string(index=False))


def main():
    src=[]
    data=[]
    runs=[]
    for name in NAMES:
        loc=REAL/name
        receipt=verify(loc/"teacher.json")
        assert digest(REAL/(name+".csv"))==receipt["file_sha256"]
        assert all(end<start for end,start,_,_ in receipt["folds"])
        src.append(receipt)
        all_records=sorted(loc.glob("*_126*.json"))
        assert len(all_records)==41
        for p in all_records:
            row=verify(p)
            frame=pd.read_csv(p.with_suffix(".csv"))
            assert len(frame)==(receipt["splits"][2]+receipt["splits"][3])*(3 if row["method"]=="Supervised" else 2)
            assert (frame.groupby(["split","task"]).origin.diff().dropna()>=8).all()
            frame["period"]=frame.groupby(["split","task"]).origin.transform(
                lambda col:np.floor(30*np.arange(len(col))/len(col)).astype(int))
            data.append(frame)
            row.pop("files")
            runs.append(row)
    write_json(DEST/"manifests/real_sources.json",src)
    write_csv(AGG/"real_cost.csv",pd.DataFrame(runs))
    d=pd.concat(data)
    d.to_csv(AGG/"forecast_origins.csv.gz",index=False,compression={"method":"gzip","mtime":0})
    metrics=["es","es_biased","crps","crps_biased","mae","mse","coverage","width","encoder_us","query_us"]
    keys=["dataset","split","task","method"]
    paired=d.groupby(keys+["period","origin"])[metrics].mean().reset_index()
    block=paired.groupby(keys+["period"])[metrics].mean().reset_index()
    write_csv(AGG/"forecast_blocks.csv",block)
    out=block.groupby(keys)[metrics].mean().reset_index()
    out["rmse"]=np.sqrt(out.pop("mse"))
    write_csv(AGG/"forecast_summary.csv",out)
    effects(block[block.split=="test"])
    fig,axes=plt.subplots(1,3,figsize=(12,4.5),layout="constrained")
    for ax,name in zip(axes,NAMES):
        sub=out.query("dataset==@name and split=='test' and task!='direct'")
        wide=sub.pivot(index="method",columns="task",values="es")
        print(name,wide.round(4))
        for j,(task,color) in enumerate([("head","#245a87"),("retrieval","#bd5623")]):
            ax.scatter(wide[task],np.arange(len(wide))+.22*j,s=32,label=task,color=color)
        ax.set_yticks(np.arange(len(wide))+.11,wide.index)
        ax.set_title(name.title(),loc="left",weight="bold")
        ax.spines[["top","right","left"]].set_visible(False)
        ax.grid(axis="x",alpha=.2)
        ax.set_xlabel("Fair Energy Score (lower is better)")
    axes[0].legend(ncol=2,fontsize=8,loc="lower left",bbox_to_anchor=(0,1.08))
    for ext in ("png","pdf"):
        fig.savefig(FIG/("forecast."+ext),dpi=170,bbox_inches="tight")

if __name__=="__main__":
    main()
