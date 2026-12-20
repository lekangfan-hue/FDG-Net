from .audit import *
from experiments.fsv import stats as prior
from fdgnet.ucogl.statistics import holm_adjust
PLAN=yaml.safe_load(Path(__file__).with_name('plan.yaml').read_text())
BOOT=prior.BOOT
assert BOOT.shape==(10000,30)
def collapse(frame,keys,fields):
    assert set(frame.model)==set(PLAN['models'])
    assert not frame.duplicated(['seed','model',*keys]).any()
    block=frame.groupby(['seed',*keys])
    assert block.size().eq(2).all()
    return block[fields].mean().reset_index()

def infer(d):
    assert list(d.index)==list(SEEDS)
    x=d.to_numpy(copy=True)
    return prior.estimate(pd.Series(x,index=prior.SEEDS))

def family(key,values,where=OUT):
    df=pd.DataFrame(values)
    assert df.notna().all().all()
    out=pd.DataFrame([dict(contrast=k,**infer(df[k])) for k in df])
    out['holm']=holm_adjust(out.p)
    out['supported']=(out['mean']>=.005)&(out.low>0)&(out.holm<.05)&(out.positive>=24)
    write_csv(where/(key+'_statistics.csv'),out)
    write_csv(where/(key+'_pairs.csv'),df.rename_axis('seed').reset_index())
    return out

def contrasts(w,names):
    return {k:(w.I-w.G-w.H+w.A if k=='interaction' else w[k.split('-')[0]]-w[k.split('-')[1]]) for k in names}

def ci(x):
    a=np.asarray(x)
    assert a.size==30 and np.isfinite(a).all()
    lo,hi=np.quantile(a[BOOT].mean(1),[.025,.975])
    return a.mean(),lo,hi
