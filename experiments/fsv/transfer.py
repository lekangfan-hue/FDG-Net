"""Whole-family holdout. No fitted training quantity is shared with omitted data."""
from .teacher import *
from .train import one


def transfer(s,ctx,dev):
    panels=banks(s)
    b=path(s)
    ix=np.asarray(MECH)
    folds={}
    for f in F:
        keep=np.flatnonzero(ix[:120]!=f)
        test=np.flatnonzero((ix==f)&(np.arange(145)>=125))
        assert len(keep)==96 and len(test)==4
        x,c=ctx["raw_x"],ctx["raw_c"]
        source=dict(x=(x-x[keep].mean((0,1,2)))/x[keep].std((0,1,2)).clip(1e-5),
                    c=(c-c[keep].mean((0,1)))/c[keep].std((0,1)).clip(1e-5))
        folds[f]=(keep,test,source)
    if not (b/"folds.json").exists():
        start=time.time()
        draws=np.stack([np.concatenate([p.draw(i,OLD["normalization_draws"],"normalization")
                                        for i in range(8)]) for p in panels[:120]])
        scales={f:draws[keep].reshape(-1,4).std(0).clip(1e-5) for f,(keep,_,_) in folds.items()}
        del draws
        inputs={f:[] for f in F}
        central=read(b/"A32_32.npz")
        for i,p in enumerate(panels[:125]):
            fit=fit_weights(historical_likelihoods(p,32,B),CFG["em"])
            assert fit.converged.all()
            cloud=future_clouds(p,fit.weights,C,32)
            if i%24==0:
                np.testing.assert_array_equal(estimate(cloud,ctx["scale"],dev)[1],central["U"][i])
            for f in F:
                if ix[i]==f:
                    continue
                v,u=estimate(cloud,scales[f],dev)
                inputs[f].append(summaries(v,u,stream_seed("fold",s,i)))
        saved=[]
        for f,(keep,test,source) in folds.items():
            target,checks=make_targets([replace(panels[i],scales=scales[f]) for i in test],dev)
            assert target["reference_passed"].all()
            rows=inputs[f]
            # Empty non-source slots are never used in any update.
            data={}
            for key in ("y","variance","rel","votes","pairs"):
                values=np.stack([row[key] for row in rows])
                data[key]=np.zeros((145,values.shape[1]))
                data[key][np.flatnonzero(ix[:125]!=f)]=values
            cv=np.median(data["variance"][keep])
            data["w"]=cv/(cv+data["variance"])
            dest=b/("omit_"+f)
            save(dest/"teacher.npz",**data,keep=keep,test=test,cv=cv,scale=scales[f])
            save(dest/"ref.npz",**target)
            saved.extend([dest/"teacher.npz",dest/"ref.npz"])
        seal(b/"folds.json",saved,seconds=time.time()-start,draws=125*8*B*C*32)
    verify(b/"folds.json")
    for f,(keep,test,source) in folds.items():
        dest=b/("omit_"+f)
        d=read(dest/"teacher.npz")
        assert np.array_equal(d["keep"],keep)
        for model in P["models"]:
            for m in P["four"]:
                one(dest,source,d,m,model,dev,keep,diagnose=False)


def summarize():
    rows=[]
    for s in SEEDS:
        verify(path(s)/"folds.json")
        for f in F:
            b=path(s)/("omit_"+f)
            ref=read(b/"ref.npz")
            test=read(b/"teacher.npz")["test"]
            for model in P["models"]:
                for m in P["four"]:
                    key=b/f"{m}_{model}"
                    rec=verify(key.with_suffix(".json"))
                    data=read(key.with_suffix(".npz"))
                    assert not (np.array(MECH)[data["order"]]==f).any()
                    from .metrics import ranking
                    _,pred=ranking(data["z"][test])
                    score=score_sign(np.sign(ref['oracle_gap']),pred)
                    rows.append(dict(seed=s,model=model,method=m,mechanism=f,accuracy=score.mean(),
                                     train_seconds=rec["train_seconds"],updates=rec["updates"]))
    from .stats import mean_table,by_mechanism,family
    out=pd.DataFrame(rows)
    write_csv(AGG/"transfer.csv",out)
    print(mean_table("transfer_summary",out,["mechanism","method"],["accuracy"]))
    wide=out.groupby(["seed","method"]).accuracy.mean().unstack()
    by_mechanism("transfer",out,{"M8-"+m:{"M8":1,m:-1} for m in P["four"][:3]})
    print(family("transfer",{"M8-"+m:wide.M8-wide[m] for m in P["four"][:3]}))

if __name__=="__main__":
    summarize()
