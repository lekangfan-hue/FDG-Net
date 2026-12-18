"""Independent replication is the only inferential unit."""
from experiments.v2_3_1_robustness.exact import exact_sign_flip
from fdgnet.ucogl.statistics import holm_adjust
from .base import *

BOOT=np.random.default_rng(P["rng"]).integers(30,size=(P["resamples"],30))

def estimate(d):
    assert isinstance(d,pd.Series) and list(d.index)==list(SEEDS)
    x=d.to_numpy(float)
    assert np.isfinite(x).all()
    x[np.abs(x)<1e-14]=0
    # Integer half-credit lattice for 20 panels x 168 triplets x two models
    # and one or three worlds. Avoid splitting exact sign-flip boundary ties.
    lattice=x*40320
    counts=np.rint(lattice)
    statistic=x
    if np.max(np.abs(lattice-counts))<1e-9:
        statistic=counts
        x=counts/40320
    low,high=np.quantile(x[BOOT].mean(1),[.025,.975])
    sd=x.std(ddof=1)
    return dict(n=len(x),mean=x.mean(),sd=sd,low=low,high=high,dz=x.mean()/sd if sd else np.nan,
                p=exact_sign_flip(statistic),positive=(x>0).sum(),ties=(x==0).sum(),win_rate=(x>0).mean())


def family(key,deltas):
    df=pd.DataFrame([dict(contrast=name,**estimate(d.copy())) for name,d in deltas.items()])
    df["holm"]=holm_adjust(df.p)
    df["supported"]=(df.low>0)&(df.holm<P["alpha"])&(df.positive>=P["minimum_wins"])
    write_csv(ST/(key+".csv"),df)
    write_csv(ST/(key+"_pairs.csv"),pd.DataFrame(deltas).rename_axis("seed").reset_index())
    return df


def mean_table(name,frame,keys,cols):
    out=frame.groupby(keys,as_index=False)[cols].mean()
    write_csv(AGG/(name+".csv"),out)
    return out


def by_mechanism(name,frame,contrasts,metric="accuracy"):
    rows=[]
    for f,part in frame.groupby("mechanism"):
        a=part.groupby(["seed","method"])[metric].mean().unstack()
        for key,coeffs in contrasts.items():
            rows.append(dict(mechanism=f,contrast=key,**estimate(sum(a[m]*k for m,k in coeffs.items()))))
    out=pd.DataFrame(rows)
    out["holm"]=holm_adjust(out.p)
    write_csv(ST/(name+"_by_mechanism.csv"),out)
