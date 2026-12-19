"""Collect training budgets, probe terms, matched reference scores, and per-mechanism effects."""
import sys
from experiments.fsv.evaluate import panel_metrics
from .scale import *
from .statistics import report
from .train import schedule,reverse_map

def scale_arms(s):
    for arm in ('S0','S2','S3','S4','S5','S6'):
        folder,name=location(s,arm)
        yield arm,folder/name,None

def arms(s,only_scale=False):
    yield from scale_arms(s)
    if only_scale:
        return
    dest=work(s)/'fit'
    if s in NEW:
        for arm in 'CD':
            yield arm,dest/arm,None
        yield 'G2',dest/'O1',1
        return
    yield 'B',source(s)/'A32_32/B',None
    for arm in ['A','N','C','D','E','F']+[k+'m' for k in 'ABCDEF']:
        yield arm,dest/arm,None
    for i in range(5):
        for k,tag in [('U','SingleU'),('N','SingleN'),('O','G2')]:
            yield tag,dest/f'{k}{i}',i
    yield 'G1',dest/'G11',1

def scales(s,model,arm,d,w,rec,order):
    ww=w[order].reshape(160,-1)
    eff=ww.sum(1)**2/np.square(ww).sum(1)/ww.shape[1]
    group=np.repeat(np.asarray(MECH[:120])[order],168,axis=1)
    assert np.allclose(ww.sum(1),np.sum(ww,axis=1))
    factors=PLAN['factors'].get(arm,[1]*5)
    reverse=reverse_map(d['w'][:120])
    for j,f in enumerate(F):
        sl=slice(24*j,24*(j+1))
        scale=np.sqrt(np.mean(d['pairs'][sl]**2))
        var=np.median(d['variance'][sl])
        p=(ww*(group==f)).sum(1)/ww.sum(1)
        yield dict(seed=s,model=model,arm=arm,mechanism=f,rms_distance=scale,median_var=var,
                multiplier=factors[j],transformed_rms=scale*factors[j],transformed_var=var*factors[j]**2,
                mean_weight=w[sl].mean(),mass=p.mean(),mass_sd=p.std(ddof=1),ess_fraction=eff.mean(),
                grad=rec.get('grad_'+f,0.),grad_all=rec['grad_all'],probe_present=(group[0]==f).any(),
                reversed_from=F[reverse[j]])

def collect(seeds,only_scale=False):
    rows,cost,weight=[],[],[]
    for s in seeds:
        x,d,r=load(s)
        ws=weights(d)
        for model in PLAN['models']:
            initials=set()
            for arm,prefix,idx in arms(s,only_scale):
                path=str(prefix)+f'_{model}'
                rec=verify(Path(path+'.json'))
                data=read(path+'.npz')
                order=data['order']
                assert rec['updates']==160 and np.isfinite(data['loss']).all() and len(data['loss'])==160
                assert data['z'].shape==(145,8,32)
                if arm!='G1':
                    initials.add(rec['initialization'])
                if arm.startswith('S') and not arm.startswith('Single'):
                    np.testing.assert_array_equal(order,plan(model,120,'M8'))
                    weight.extend(scales(s,model,arm,d,ws[arm],rec,order))
                else:
                    np.testing.assert_array_equal(order,schedule(model,idx))
                assert order.max()<120
                cost.append(dict(seed=s,model=model,arm=arm,train_mechanism=F[idx] if idx!=None else 'all',
                    parameters=rec.get('parameters',72736),panels=np.unique(order).size,
                    exposures=order.size,updates=rec['updates'],seconds=rec['train_seconds'],
                    probe=rec.get('probe_seconds',0.),gpu_mb=rec['peak_gpu_mb'],rss_mb=rec['peak_rss_mb'],
                    initial=rec['initialization'],state=rec['final_state'],schedule=rec['schedule'],
                    reused=not prefix.is_relative_to(RAW)))
                for split in ('train','test'):
                    ix=np.arange(145)[SL[split]]
                    if idx!=None:
                        ix=ix[np.array(MECH)[ix]==F[idx]]
                    met=panel_metrics(data['z'][ix],r,ix)
                    for f in (F if idx is None else [F[idx]]):
                        part=np.array(MECH)[ix]==f
                        row={k:v[part].mean() for k,v in met.items()}
                        rows.append(dict(seed=s,model=model,arm=arm,mechanism=f,split=split,**row))
            assert len(initials)==1
    return [pd.DataFrame(x) for x in (rows,cost,weight)]

def run(stage,only_scale=False):
    seeds=SEEDS if stage=='followup' else NEW
    df,cost,w=collect(seeds,only_scale)
    prefix='early' if only_scale else stage
    for label,data in [('scores',df),('cost',cost),('weights',w)]:
        write_csv(OUT/f'{prefix}_{label}.csv',data)
    inv=pd.concat([pd.read_csv(work(s)/'invariants.csv') for s in seeds])
    write_csv(OUT/f'{prefix}_invariants.csv',inv)
    metrics=['accuracy','spearman','stable_acc','near','effective_rank','dist_var']
    by=df.groupby(['seed','arm','split','mechanism'])[metrics].mean().reset_index()
    summary=by.groupby(['arm','split','mechanism'])[metrics].mean().reset_index()
    write_csv(OUT/f'{prefix}_mechanisms.csv',summary)
    overall=by.groupby(['arm','split','seed'])[metrics].mean()
    table=overall.groupby(['arm','split']).mean()
    table['sd']=overall.groupby(['arm','split']).accuracy.std()
    write_csv(OUT/f'{prefix}_summary.csv',table.reset_index())
    write_csv(OUT/f'{prefix}_weight_summary.csv',w.groupby(['arm','mechanism']).mean(numeric_only=True).reset_index())
    report(stage,df,only_scale)
if __name__=='__main__':
    run('confirmation' if 'confirm' in sys.argv else 'followup','scale' in sys.argv)
