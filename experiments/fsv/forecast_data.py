"""Chronological, cross-fitted residual trajectory teacher for the four-channel task."""
from .teacher import *
from numpy.lib.stride_tricks import sliding_window_view
REAL=DEST/"raw/real"
NAMES=["electricity","weather","traffic"]
GEOM=["M1","M2","M3","M6","M8"]
MODELS=[126001,126002,126003,126004,126005]


def get_series(name):
    file=REAL/(name+".csv")
    cols=[0,1,2,5,12] if name=="weather" else [0,1,2,3,4]
    df=pd.read_csv(file,usecols=cols,encoding="latin-1")
    times=pd.to_datetime(df.pop('date'))
    assert times.is_monotonic_increasing
    valid=~times.duplicated(keep="first")
    table=df[valid].replace(-9999,np.nan)
    table.index=times[valid]
    table=table.asfreq("10min" if name=="weather" else "h")
    n=len(table)
    cut=[int(x*n/100) for x in (0,30,36,42,48,54,60,70,80,100)]
    x=table.to_numpy()
    mu,sd=np.nanmean(x[:cut[1]],0),np.nanstd(x[:cut[1]],0)
    assert (sd>0).all()
    x=(x-mu)/sd
    valid=np.isfinite(sliding_window_view(x,16,axis=0)).all((1,2))
    def windows(lo,hi,stride=1):
        choices=np.arange(lo,hi-15,stride)
        ix=choices[valid[choices]]
        return ix
    folds=[]
    for j in range(1,6):
        pool=windows(cut[j],cut[j+1])
        assert len(pool)>192
        selected=pool[np.linspace(0,len(pool)-1,192,dtype=int)]
        past=windows(0,cut[j])
        assert past.max()+15<selected.min()
        folds.append((past,selected))
    train=np.concatenate([v for _,v in folds])
    cal,val,test=[windows(cut[j],cut[j+1],8) for j in (6,7,8)]
    assert train.max()+15<cal.min() and cal.max()+15<val.min() and val.max()+15<test.min()
    meta=dict(dataset=name,columns=list(df),start=str(table.index[0]),end=str(table.index[-1]),
              rows=len(df),regular_rows=n,missing_rows=int(table.isna().any(axis=1).sum()),
              file_sha256=digest(file),url=f"https://huggingface.co/datasets/dunzane/time-series-dataset/resolve/main/LSF/{name}/{name}.csv",
              segments=cut,folds=[[int(a.max()+15),int(b.min()),int(b.max()+15),len(a)] for a,b in folds],
              splits=[len(t) for t in (train,cal,val,test)],mean=mu.tolist(),std=sd.tolist())
    windows_arr=sliding_window_view(x,16,axis=0).transpose(0,2,1)
    return windows_arr,folds,windows(0,cut[6]),[train,cal,val,test],meta


def ridge(x,y,test):
    """Standardize only the head fit partition and use a fixed penalty."""
    x,y,test=(v.reshape(len(v),-1).astype(float) for v in (x,y,test))
    mu=x.mean(0)
    scale=x.std(0).clip(1e-6)
    z=(x-mu)/scale
    m=y.mean(0)
    coef=np.linalg.solve(z.T@z+np.eye(z.shape[-1]),z.T@(y-m))
    return ((test-mu)/scale@coef+m).reshape(-1,8,4)


def prepare(name,dev):
    path=REAL/name
    if (path/"teacher.json").exists():
        verify(path/"teacher.json")
        return
    clock=time.time()
    windows,folds,library,indices,meta=get_series(name)
    x,y=windows[:,:8],windows[:,8:]
    full=np.concatenate(indices)
    pooled=ridge(x[library],y[library],x[full])
    rng=np.random.default_rng(stream_seed("FSV-forecast",name))
    rows=[]
    for k,(past,ix) in enumerate(folds):
        draws=np.empty((B,C,192,32,8,4),dtype=np.float32)
        starts=past[np.isin(past+7,past)]
        # Only allow a full block of observed windows. Never bridge missing data.
        starts=starts[np.isin(starts[:,None]+np.arange(8),past).all(1)]
        for j in range(B):
            selected=(rng.choice(starts,size=(len(past)+7)//8)[:,None]+np.arange(8)).ravel()[:len(past)]
            pred=ridge(x[selected],y[selected],x[np.r_[selected,ix]])
            residuals=y[selected]-pred[:-192]
            draws[j]=pred[None,-192:,None]+residuals[rng.integers(len(residuals),size=(C,192,32))]
        for t in range(24):
            v,u=estimate(draws[:,:,8*t:8*(t+1)],np.ones(4),dev)
            rows.append(dict(**summaries(v,u,stream_seed("forecast",name,k,t)),V=v,U=u))
        del draws
    info={key:np.stack([v[key] for v in rows]) for key in rows[0]}
    cv=np.median(info["variance"])
    info.update(cv=cv,w=(info["y"]!=0)*cv/(cv+info["variance"]))
    save(path/"samples.npz",x=x[full].astype("f"),observed_targets=y[full].astype("f"),teacher=pooled,
         index=full,counts=np.array(meta["splits"]),**info)
    seal(path/"teacher.json",[path/"samples.npz"],seconds=time.time()-clock,draws=960*B*C*32,**meta)
    print(name,meta["splits"],meta["missing_rows"],flush=True)


if __name__=="__main__":
    import sys
    dev=device()
    for name in sys.argv[1:] or NAMES:
        prepare(name,dev)
