"""Nine-cell evaluation. Mechanism associations use resampled independent seed blocks."""
from .evaluate import *
from .transfer import summarize as transfer_summary


def collect():
    rows,tests=[],[]
    for s in SEEDS:
        folder=path(s)
        ref=read(folder/"oracle.npz")
        test=SL["test"]
        truth=np.sign(ref["oracle_gap"][test])
        for m in P["grid"]:
            for r in P["grid"]:
                name=f"A{m}_{r}"
                verify(folder/(name+".json"))
                d=read(folder/(name+".npz"))
                y=d["y"][test]
                assert (y!=0).all()
                forecasts={}
                for method in P["four"]:
                    scoreset=[]
                    for model in P["models"]:
                        tag=folder/name/f"{method}_{model}"
                        rec=verify(tag.with_suffix(".json"))
                        out=read(tag.with_suffix(".npz"))
                        prediction=ranking(out["z"][test])[1]
                        forecasts[method,model]=prediction
                        tests.append(dict(seed=s,M=m,R=r,method=method,model=model,updates=rec["updates"],
                             seconds=rec["train_seconds"],gpu_mb=rec["peak_gpu_mb"],rss_mb=rec["peak_rss_mb"],
                             accuracy=score_sign(truth,prediction).mean(),**correction(truth,y,prediction)))
                for f in ["all",*F]:
                    sel=((np.asarray(MECH[125:])==f)|(f=="all"))[:,None]
                    for level,mask in [("all",np.ones_like(truth,dtype=bool)),("unstable",~ref['stable'][test]),
                                       ("stable",ref["stable"][test])]+[
                        (k,ref["bins"][test]==j) for j,k in enumerate(["near","small","medium","large"])]:
                        valid=mask&sel
                        if not valid.any():
                            continue
                        err=truth[valid]!=y[valid]
                        stats,_=risk(err,-d["w"][test][valid])
                        for method in P["four"]:
                            for model in P["models"]:
                                pred=forecasts[method,model][valid]
                                rows.append(dict(seed=s,M=m,R=r,method=method,model=model,mechanism=f,stratum=level,
                                    accuracy=score_sign(truth[valid],pred).mean(),auroc=stats["auroc"],aurc=stats["aurc"],
                                    z_auc=auc(err,-d["z"][test][valid]).item(),
                                    **correction(truth[valid],y[valid],pred)))
        print("Audit",s,flush=True)
    results=pd.DataFrame(rows)
    write_csv(AGG/"boundary_raw.csv",results)
    write_csv(AGG/"boundary_runs.csv",pd.DataFrame(tests))


def association(group):
    # Each block contains 5 mechanisms x 9 cells. Absorb fixed effects by centering.
    wide=group.pivot(index=["seed","mechanism","M","R"],columns="method",values="accuracy")
    x=group[group.method=="M8"].set_index(["seed","mechanism","M","R"]).sort_index()
    x["gain"]=wide.M8-wide.M2
    assert x.index.is_unique and len(x)==30*45
    x=x.reset_index()
    x["cell"]=x.M.astype(str)+"_"+x.R.astype(str)
    x["interaction"]=(x.rer-x.rer.mean())*(x.auroc-x.auroc.mean())
    write_csv(AGG/"joint.csv",x)
    y=x.gain.to_numpy()
    assert np.isfinite(x.auroc).all()
    var=["rer","auroc","interaction"]
    design=np.column_stack([np.ones(len(x)),x[var].to_numpy(),
                            pd.get_dummies(x[["mechanism","cell"]],drop_first=True,dtype=float).to_numpy()])
    a=design.reshape(30,45,-1)
    b=y.reshape(30,45)
    xx=np.einsum('sni,snj->sij',a,a)
    xy=np.einsum('sni,sn->si',a,b)
    coef=np.linalg.solve(xx.sum(0),xy.sum(0))
    np.testing.assert_allclose(coef,np.linalg.lstsq(design,y,rcond=None)[0],atol=1e-9)
    draws=[]
    for indices in np.array_split(BOOT,100):
        draws.append(np.linalg.solve(xx[indices].sum(1),xy[indices].sum(1)[...,None])[...,0])
    sims=np.concatenate(draws)
    rows=[]
    for j,name in enumerate(var,1):
        lo,hi=np.percentile(sims[:,j],[2.5,97.5])
        p=(1+(np.abs(sims[:,j]-coef[j])>=abs(coef[j])).sum())/(1+len(sims))
        rows.append(dict(term=name,n=30,estimate=coef[j],sd=sims[:,j].std(ddof=1),low=lo,high=hi,p=p))
    out=pd.DataFrame(rows)
    out["holm"]=holm_adjust(out.p)
    write_csv(ST/"joint.csv",out)
    print(out)


def report():
    raw=pd.read_csv(AGG/"boundary_raw.csv")
    cols=["accuracy","rer","ncr","ndr","net","auroc","aurc","z_auc","n","errors"]
    group=mean_table("boundary_seed",raw,["seed","M","R","method","mechanism","stratum"],cols)
    mean_table("boundary_summary",group,["M","R","mechanism","stratum","method"],cols)
    cut=group.query("stratum=='all' and mechanism=='all'")
    effects={}
    strata=[]
    for (m,r),block in cut.groupby(["M","R"]):
        w=block.pivot(index="seed",columns="method",values="accuracy")
        effects[f"{m}_{r}"]=w.M8-w.M2
        for k,g in group.query("M==@m and R==@r and mechanism!='all' and stratum=='all'").groupby("mechanism"):
            z=g.pivot(index="seed",columns="method",values="accuracy")
            strata.append(dict(M=m,R=r,mechanism=k,**estimate(z.M8-z.M2)))
    df=family("grid",effects)
    print(df.round(5))
    strata=pd.DataFrame(strata)
    strata["holm"]=holm_adjust(strata.p)
    write_csv(ST/"grid_by_mechanism.csv",strata)
    association(group.query("stratum=='all' and mechanism!='all'"))
    mean_table("grid_cost",pd.read_csv(AGG/"boundary_runs.csv"),["M","R","method"],["seconds","gpu_mb","rss_mb","updates"])
    meta=[]
    for s in SEEDS:
        for t in path(s).glob("*.json"):
            obj=json.loads(t.read_text())
            if "world" in obj:
                obj.pop("files")
                meta.append(obj)
    write_csv(AGG/"simulation_cost.csv",pd.DataFrame(meta))


if __name__=="__main__":
    collect()
    report()
    transfer_summary()
