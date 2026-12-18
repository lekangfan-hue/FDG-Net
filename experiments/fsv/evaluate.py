"""Complete-set accuracy plus matched corrections and cross-world stability."""
from itertools import combinations
from .metrics import *
from .stats import *
from experiments.v2_3_finite_sample_geometry.metrics import _topk,_corr
from .train import balance,plan


def panel_metrics(z,ref,indices):
    d,pred=ranking(z)
    a=ref['reference_distance'][indices]
    t=np.sign(ref['oracle_gap'][indices])
    stable=ref["stable"][indices]
    near=ref["bins"][indices]==0
    score=score_sign(t,pred)
    er,var=spread(z,d)
    recall=np.array([_topk(x[None],y,I0,I1,8,P["recall"]) for x,y in zip(d,a)])
    return dict(accuracy=score.mean(1),spearman=_corr(d,a),recall2=recall,
                near=(score*near).sum(1)/near.sum(1),effective_rank=er,dist_var=var,
                stable_acc=(score*stable).sum(1)/stable.sum(1))


def weighted_signals(s,ref,ds):
    y=np.stack([v['y'][:120] for v in ds])
    native=np.stack([v["w"][:120] for v in ds])
    truth=np.sign(ref["oracle_gap"][:120])
    ok=y==truth[None]
    assert (y!=0).all() and (truth!=0).all()
    # Training exposures in each balanced batch, normalized to unit mean, then averaged.
    weights=dict(A=np.ones_like(native),B=np.zeros_like(native),C=np.zeros_like(native),D=native.copy())
    for model in P["models"]:
        order=balance(model)
        ix=order.reshape(20,8,5,3)
        w=native[:,ix,:]
        means=w.mean((4,5),keepdims=True)
        for arm,values in (("B",np.broadcast_to(means,w.shape)),("C",w/means)):
            for j in range(20):
                weights[arm][:,ix[j].ravel(),:]+=values[:,j].reshape(3,120,168)/40
    bucket=ref["bins"][:120]
    res=[]
    fields={}
    for arm,w in weights.items():
        good=(w*ok).mean(0)
        bad=(w*~ok).mean(0)
        wss=(good-bad)/(good+bad)
        mixed=ok.any(0)&(~ok).any(0)
        a=good[mixed]/ok.mean(0)[mixed]
        b=bad[mixed]/(~ok).mean(0)[mixed]
        cond=np.full_like(wss,np.nan)
        cond[mixed]=(a-b)/(a+b)
        fields[arm]=wss
        fields[arm+"_A"]=good
        fields[arm+"_B"]=bad
        for sel,f in [(np.ones_like(truth,dtype=bool),"all")]+[
                (np.broadcast_to(np.repeat(F,24)[:,None]==k,truth.shape),k) for k in F]:
            for name,mask in [("overall",sel)]+[(f"gap{i}",sel&(bucket==i)) for i in range(4)]+[
                    (f"anchor{i}",sel&(Q[0]==i)) for i in range(8)]:
                res.append(dict(seed=s,arm=arm,mechanism=f,stratum=name,n=mask.sum(),
                          wss=wss[mask].mean(),delta=(wss-fields["A"])[mask].mean(),
                          mixed=(mask&mixed).sum(),conditional=np.nanmean(cond[mask]) if (mask&mixed).any() else np.nan))
    save(path(s)/"signals.npz",**fields)
    return res


def structure(s,data):
    w=data["w"][:120]
    rows=[]
    for model in P["models"]:
        for arm in ["A","B","C","D","M8"]:
            ix=plan(model,120,arm)
            x=w[ix]
            if arm!="M8":
                g=x.reshape(160,5,3,168)
                mean=g.mean((2,3),keepdims=True)
                x=dict(A=np.ones_like(g),B=np.broadcast_to(mean,g.shape),C=g/mean,D=g)[arm]
                if arm=="C":
                    x=x/x.max((1,2,3),keepdims=True)
                x=x.reshape(160,15,168)
            mass=x.sum((1,2))
            sq=(x*x).sum((1,2))
            for f in F:
                group=np.repeat(F,24)[ix]==f
                total=(x.sum(2)*group).sum(1)
                values=x[group]
                rows.append(dict(seed=s,model=model,method=arm,mechanism=f,share=(total/mass).mean(),
                                 total=total.sum(),mean=values.mean(),sd=values.std(),minimum=values.min(),
                                 maximum=values.max(),batch_mass=mass.mean(),ess=(mass**2/sq).mean(),
                                 ess_fraction=(mass**2/sq).mean()/np.prod(x.shape[1:])))
    return rows


def evaluate_core():
    panels,accuracy,stability,logs,noise,wss,signals=[],[],[],[],[],[],[]
    for s in SEEDS:
        root=path(s)
        ref=read(root/"oracle.npz")
        ds=[]
        Z={}
        for world in P["worlds"]:
            tag=world+"32_32"
            verify(root/(tag+".json"))
            data=read(root/(tag+".npz"))
            ds.append(data)
            for model in P["models"]:
                initial=set()
                for method in ([f"M{i}" for i in range(10)]+list("ABCD") if world=="A" else P["four"]):
                    key=dict(seed=s,world=world,model=model,method=method)
                    name=root/tag/f"{method}_{model}"
                    record=verify(name.with_suffix(".json"))
                    record.pop("files")
                    initial.add(record["initialization"])
                    output=read(name.with_suffix(".npz"))
                    assert np.array_equal(output["order"],plan(model,120,method))
                    z=output["z"]
                    assert np.isfinite(z).all()
                    logs.append(dict(seed=s,world=world,**record))
                    _,pred=ranking(z)
                    truth=np.sign(ref["oracle_gap"])
                    if method in P["four"]:
                        Z[world,model,method]=z[125:]
                    for split in ["train","test"]:
                        ix=SL[split]
                        score=score_sign(truth[ix],pred[ix])
                        accuracy.append(dict(**key,split=split,accuracy=score.mean()))
                        if method in P["four"]:
                            for mode in (["U","vote"] if method=="M3" else ["U"]):
                                teacher=data["y"] if mode=="U" else np.sign(data["votes"])
                                for f in ["all",*F]:
                                    sel=np.arange(145)[ix]
                                    if f!="all":
                                        sel=sel[np.array(MECH)[sel]==f]
                                    noise.append(dict(**key,teacher=mode,split=split,mechanism=f,
                                        **correction(truth[sel],teacher[sel],pred[sel])))
                    metrics=panel_metrics(z[125:],ref,SL["test"])
                    panels.append(pd.DataFrame(dict(**key,panel=np.arange(20),mechanism=MECH[125:],**metrics)))
                assert len(initial)==1
        assert all(not np.array_equal(ds[0]["U"],d["U"]) for d in ds[1:])
        wss.extend(weighted_signals(s,ref,ds))
        signals.extend(structure(s,ds[0]))
        for model in P["models"]:
            for m in P["four"]:
                for a,b in combinations(P["worlds"],2):
                    x,v=ranking(Z[a,model,m])
                    y,w=ranking(Z[b,model,m])
                    stability.append(pd.DataFrame(dict(seed=s,model=model,method=m,pair=a+b,
                        agreement=(v==w).mean(1),rho=_corr(x,y),mechanism=MECH[125:])))
        print("Read",s,flush=True)
    for k,t in dict(core_panels=pd.concat(panels),consistency=pd.concat(stability),model_cost=pd.DataFrame(logs),
              correction=pd.DataFrame(noise),fit_accuracy=pd.DataFrame(accuracy),wss=pd.DataFrame(wss),
              weights=pd.DataFrame(signals)).items():
        write_csv(AGG/(k+".csv"),t)


def summarize_core():
    def get(k):
        return pd.read_csv(AGG/(k+".csv"))
    panels=get("core_panels")
    columns=["accuracy","spearman","recall2","near","effective_rank","dist_var","stable_acc"]
    paired=mean_table("core_mechanism_seeds",panels,["seed","world","method","mechanism"],columns)
    seed=mean_table("core_replications",paired,["seed","world","method"],columns)
    seed["worst"]=paired.groupby(["seed","world","method"]).accuracy.min().values
    write_csv(AGG/"core_replications.csv",seed)
    a=seed[seed.world=="A"]
    out=mean_table("main",a,["method"],columns+["worst"])
    print(out.round(5).to_string(index=False))
    x=a.pivot(index="seed",columns="method",values="accuracy")
    defs={"M8-"+m:{"M8":1,m:-1} for m in P["primary"]}
    factorial={"B-A":{"B":1,"A":-1},"C-A":{"C":1,"A":-1},"D-B":{"D":1,"B":-1},
               "D-C":{"D":1,"C":-1},"interaction":{"D":1,"B":-1,"C":-1,"A":1}}
    for key,co in (("geometry",defs),("factorial",factorial)):
        effects=family(key,{k:sum(x[m]*v for m,v in c.items()) for k,c in co.items()})
        print(effects.round(6).to_string(index=False))
        by_mechanism(key,paired.query("world=='A'"),co)
    mean_table("core_mechanisms",paired[paired.world=="A"],["mechanism","method"],columns)
    delta=x.M9-x.M2
    ref=family("ideal",{"M9-M2":delta})
    if ref.low.iloc[0]>P["meaningful"]:
        u=(x.M8-x.M2).to_numpy()
        den=delta.to_numpy()
        ratio=u[BOOT].mean(1)/den[BOOT].mean(1)
        write_json(ST/"oracle_gap.json",dict(ratio=u.mean()/den.mean(),ci=np.quantile(ratio,[.025,.975]).tolist()))
    stability=get("consistency")
    mean_table("consistency_summary",stability,["method"],["agreement","rho"])
    allw=seed[seed.method.isin(P["four"])]
    mean_table("worlds",allw,["method"],columns)
    t=allw.groupby(["seed","method"]).accuracy.mean().unstack()
    measures={"accuracy":t.M8-t.M2}
    for metric in ("agreement","rho"):
        z=stability.groupby(["seed","method"])[metric].mean().unstack()
        measures[metric]=z.M8-z.M2
    print(family("noise",measures).round(6))
    for k,col in (("accuracy",paired),("agreement",stability),("rho",stability)):
        by_mechanism("noise_"+k,col,{"M8-M2":{"M8":1,"M2":-1}},k)
    noise=get("correction")
    mean_table("noise_summary",noise,["split","mechanism","method","teacher"],["rer","ncr","ndr","net","excluded"])
    w=get("wss")
    mean_table("wss_summary",w,["mechanism","arm","stratum"],["wss","delta","conditional","mixed"])
    c=w.query("mechanism=='all' and stratum=='overall'").pivot(index="seed",columns="arm",values="delta")
    print(family("signal",{arm+"-A":c[arm] for arm in "BCD"}))
    by_mechanism("signal",w[w.stratum=="overall"].rename(columns={"arm":"method"}),
                 {arm+"-A":{arm:1,"A":-1} for arm in "BCD"},"wss")
    mean_table("weight_summary",get("weights"),["mechanism","method"],["share","ess_fraction","mean","sd","total"])
    costs=get("model_cost")
    mean_table("cost_summary",costs,["method"],[v for v in costs if v.startswith(("grad_","peak_"))]+[
         "validation_loss","train_seconds","updates"])
    mean_table("fit_summary",get("fit_accuracy"),["method","split","world"],["accuracy"])


if __name__=="__main__":
    evaluate_core()
    summarize_core()
