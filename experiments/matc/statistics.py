"""Prespecified paired families. Never treat panels, triplets, or initializations as units."""
from .common import *
from experiments.fsv.stats import estimate,holm_adjust

def family(stage,key,contrasts,practical=True):
    table=pd.DataFrame(contrasts)
    expected=SEEDS if stage=='followup' else NEW
    assert list(table.index)==list(expected) and table.notna().all().all()
    rows=[]
    for name,d in table.items():
        # FSV expects SEEDS as an index. Relabel only after checking the actual keys.
        row=estimate(pd.Series(d.to_numpy(copy=True),index=SEEDS))
        rows.append(dict(contrast=name,**row))
    d=pd.DataFrame(rows)
    d['holm']=holm_adjust(d.p)
    d['positive_support']=(d.low>0)&(d.holm<PLAN['alpha'])&(d.positive>=PLAN['min_wins'])
    d['negative_support']=(d.high<0)&(d.holm<PLAN['alpha'])&((d.n-d.positive-d.ties)>=PLAN['min_wins'])
    if practical:
        d['meaningful']=(d['mean'].abs()>=PLAN['minimum'])&(d.positive_support|d.negative_support)
    write_csv(OUT/f'{stage}_{key}_pairs.csv',table.rename_axis('seed').reset_index())
    write_csv(OUT/f'{stage}_{key}_stats.csv',d)
    print(key,d[['contrast','mean','low','high','positive','holm']].to_string(index=False))
    return d

def wide_scores(data,metric='accuracy'):
    idx=['seed','arm','mechanism']
    test=data.query("split=='test'")
    assert (test.groupby(idx).model.nunique()==2).all()
    assert not test.duplicated(idx+['model']).any()
    t=test.groupby(idx)[metric].mean().unstack('mechanism')
    restricted={'G1'} if list(t.index.unique(0))==list(SEEDS) else {'G2'}
    for arm,part in t.groupby(level='arm'):
        assert part.notna().sum(1).eq(1 if arm in restricted else 5).all()
        if arm in restricted:
            assert part.gaussian_mixture.notna().all()
    wide=t.mean(axis=1).unstack()
    g=t['gaussian_mixture'].unstack()
    for k in ('A','C','N'):
        if k in g:
            wide[k+'_gmm']=g[k]
    # All single-model arms in the GMM family must restrict both sides to GMM.
    for k in ('G2','SingleU','SingleN'):
        if k in g:
            wide[k]=g[k]
    return wide

def contrasts(w,names):
    output={}
    for name in names:
        if name=='interaction':
            output[name]=(w.D-w.C)-(w.B-w.A)
        else:
            a,b=name.split('-')
            output[name]=w[a]-w[b]
    return output

def report(stage,df,only_scale=False):
    w=wide_scores(df)
    if stage=='confirmation':
        family(stage,'primary',contrasts(w,PLAN['confirmation_family']))
        return
    family(stage,'scale',contrasts(w,PLAN['scale']))
    if only_scale:
        return
    family(stage,'gmm',contrasts(w,PLAN['gmm']))
    for metric in ('accuracy','stable_acc'):
        wt=wide_scores(df,metric)
        for mask in (False,True):
            x=pd.DataFrame({a:wt[a+('m' if mask else '')] for a in 'ABCDEF'})
            key='factorial'+('_masked' if mask else '')+('_stabletest' if metric=='stable_acc' else '')
            family(stage,key,contrasts(x,PLAN['factorial']))
