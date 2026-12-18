from .metrics import *
from .stats import *
import matplotlib
matplotlib.use("Agg")
from matplotlib import pyplot as plt


def perform():
    rows,curves,charts,checks=[],[],[],[]
    for s in SEEDS:
        folder=path(s)
        verify(folder/"A32_32.json")
        receipt=verify(folder/"oracle.json")
        for i,c in enumerate(receipt["checks"]):
            check=c.pop("attempts")
            checks.append(dict(seed=s,split="train" if i<120 else "val" if i<125 else "test",
                               **c,attempts=len(check),rho=check[-1]["spearman"],
                               rel=check[-1]["relative_l1"],budget=check[-1]["budget"]))
        ref=read(folder/"oracle.npz")
        d=read(folder/"A32_32.npz")
        err=d["y"]!=np.sign(ref["oracle_gap"])
        assert not (d["y"]==0).any() and not (ref["oracle_gap"]==0).any()
        for n,metric in enumerate(scores(d,stream_seed(s,"risk"))):
            for f in ["all",*F]:
                sel=np.arange(125,145)
                if f!="all":
                    sel=sel[np.array(MECH)[sel]==f]
                y,x=err[sel],metric[sel]
                stats,rc=risk(y,x)
                anchor=auc(y.reshape(-1,21),x.reshape(-1,21))
                valid=np.isfinite(anchor)
                rows.append(dict(seed=s,method="R"+str(n),mechanism=f,**stats,
                                 anchor_auc=np.nanmean(anchor),anchors=valid.size,valid=valid.sum(),
                                 anchor_coverage=valid.mean()))
                if f=="all":
                    for k in range(1,101):
                        curves.append(dict(seed=s,method="R"+str(n),coverage=k,error=rc[int(np.ceil(k*len(rc)/100))-1]))
        for field,x in (("variance",d['variance'][125:]),("margin",abs(d['mean'][125:]))):
            for k,g in enumerate(np.array_split(np.argsort(x.ravel()),10)):
                charts.append(dict(seed=s,field=field,decile=k+1,score=x.ravel()[g].mean(),
                                   error=err[125:].ravel()[g].mean()))
    checks=pd.DataFrame(checks)
    write_csv(AGG/"oracle_checks.csv",checks)
    df=pd.DataFrame(rows)
    write_csv(AGG/"risk_seeds.csv",df)
    tab=mean_table("risk",df,["mechanism","method"],["auroc","auprc","aurc","rer","anchor_auc","anchor_coverage"])
    print(tab[tab.mechanism=="all"].round(5).to_string(index=False))
    print(checks.groupby(["split","passed"]).size())
    print(checks.query("split=='test'").groupby("mechanism")[["low_disagreement","high_disagreement"]].mean())
    group=df.query("method=='R7' and mechanism!='all'").groupby("seed").auroc.mean()
    full=df.query("method=='R7' and mechanism=='all'").set_index("seed")
    print(family("risk",dict(global_auc=full.auroc-.5,mechanism_auc=group-.5,anchor_auc=full.anchor_auc-.5)))
    fig,ax=plt.subplots(1,3,figsize=(12,3.8),layout="constrained")
    rc=mean_table("risk_coverage",pd.DataFrame(curves),["method","coverage"],["error"])
    for method,g in rc.groupby("method"):
        ax[0].plot(g.coverage,g.error*100,label=method,lw=1.6,ls="--" if method in ["R7","R6"] else "-")
    ax[0].legend(ncol=2,fontsize=7)
    ax[0].set(xlabel="Coverage (%)",ylabel="Wrong directions (%)",title="Selective risk")
    bins=mean_table("risk_bins",pd.DataFrame(charts),["field","decile"],["score","error"])
    for a,(k,g) in zip(ax[1:],bins.groupby("field")):
        a.plot(g.decile,g.error*100,"o-",color="#097c72")
        a.set(xlabel="Within-seed decile",ylabel="Wrong directions (%)",title=k.title())
    FIG.mkdir(parents=True,exist_ok=True)
    fig.savefig(FIG/"risk.png",dpi=170)
    plt.close(fig)


if __name__=="__main__":
    perform()
