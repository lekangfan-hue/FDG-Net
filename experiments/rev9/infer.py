from .base import *
from fdgnet.ucogl.statistics import holm_adjust
def table(base,name):
    files=sorted(base.glob(name))
    if not files:return pd.DataFrame()
    return pd.concat([pd.read_csv(f) for f in files],ignore_index=True)
def aggregate():
    p=root()
    g=p/'G'
    qual=table(g,'*/*/quality.csv')
    results=table(g,'*/*/scores.csv')
    margin=table(g,'*/*/margin.csv')
    eff=table(g,'*/*/effects.csv')
    main=qual.query("tag=='main' and design=='km8'").set_index('dataset')
    effects=[]
    for n in NAMES:
        for k in C['primary']:
            sub=eff[(eff.dataset==n)&(eff.tag=='main')&(eff.design=='km8')&(eff.contrast==k)] if len(eff) else []
            if len(sub):
                effects.append(sub.iloc[0].to_dict())
            else:
                effects.append(dict(dataset=n,contrast=k,confirm=False,p=np.nan,reason='K<4' if n in main.index else 'missing job',
                                    estimate=np.nan,low=np.nan,high=np.nan))
    core=pd.DataFrame(effects)
    assert len(core)==36
    core['holm']=holm_adjust(core.p.fillna(1.))
    core['supported']=core.confirm&core.holm.lt(.05)&core.estimate.ge(.01)
    core['category']=core.dataset.map(family)
    for field in ['estimate','low','high']:core[field+'_pp']=core[field]*100
    grouped=[]
    for contrast,part in core.groupby('contrast'):
        for cohort,sub,den in [('all9',part,9),('new6',part[~part.dataset.isin(OLD)],6),
                               ('old3',part[part.dataset.isin(OLD)],3),('classes',part,5)]:
            values=sub.groupby('category').estimate_pp.mean() if cohort=='classes' else sub.estimate_pp
            grouped.append(dict(contrast=contrast,group=cohort,available=values.count(),planned=den,
                     datasets=sub.estimate_pp.count(),confirmable=sub.confirm.sum(),supported=sub.supported.sum(),pp=values.mean()))
    for n in NAMES:
        if n not in main.index:continue
        record=main.loc[n]
        if record.K<4:
            absent=[dict(dataset=n,tag='main',design='km8',arm=a,seed=s,RGA=np.nan,reason='K<4')
                for a in ARMS+['Raw','Stats'] for s in (SEEDS if a in ARMS else [0])]
            results=pd.concat([results,pd.DataFrame(absent)],ignore_index=True)
    raw=table(g,'*/main/budgets.csv')
    if len(raw):
        fields=['mae','disagreement','q0','q1','q2','q3']
        for f in fields:
            if f not in raw:raw[f]=np.nan
        stats=raw.groupby(['dataset','R','subset','K','coverage','status'],as_index=False)[fields].mean()
    else:stats=pd.DataFrame()
    for n in NAMES:
        if n not in main.index or main.loc[n].K<4:
            stats=pd.concat([stats,pd.DataFrame([dict(dataset=n,R=r,subset=z,K=main.loc[n].K if n in main.index else 0,
                status='NA',reason='K<4 or unavailable') for r in C['R'] for z in ['available','common32']])])
    local=table(g,'*/main/local.csv')
    lc=local.groupby(['dataset','arm','origin'])[['es','crps']].mean().groupby(level=[0,1]).mean().reset_index()
    for by in ('Raw','A','H'):
        for m in ('es','crps'):
            lc[m+'_vs_'+by]=lc[m]-lc.dataset.map(lc[lc.arm==by].set_index('dataset')[m])
    if len(margin):
        margin=margin.groupby(['dataset','tag','design','arm','quartile','direction'],as_index=False).agg(
            count=('count','first'),accuracy=('accuracy','mean')).groupby(['dataset','tag','design','arm','quartile'],as_index=False).agg(
                evaluations=('count','sum'),accuracy=('accuracy','mean'))
    costs=[]
    for path in sorted(g.glob('*/*/*/*/done.json'))+sorted((p/'scale').glob('*/*/*/done.json')):
        row=verify(path)
        row.pop('files')
        stage=path.parents[2].name if path.parents[3].name!='scale' else 'scale'
        costs.append(dict(dataset=path.parents[3].name if stage!='scale' else path.parents[2].name,tag=stage,**row))
    teachers=[]
    for path in g.glob('*/*/teacher.json'):
        v=verify(path)
        v.pop('files')
        teachers.append(dict(tag=path.parent.name,**v))
    replay=[json.loads(f.read_text()) for f in (p/'scale').glob('*/*.json') if f.stem in 'BFGI']
    output=dict(sources=pd.read_csv(O/'sources.csv'),reference_quality=qual,budget=stats,geometry_by_seed=results,
         contrasts=core,comparisons=eff,cohorts=grouped,margin=margin,local_aggregate=lc,geometry_cost=costs,
         teacher_cost=teachers,scale_audit=table(p/'scale','*/scale.csv'),scale_replay=replay)
    for name,frame in output.items():
        if name!='sources':csv(O/(name+'.csv'),frame)
    return core

def p_infer():
    rows=[]
    task=[]
    effects=[]
    cols=['dataset','horizon','arm','seed','mse','mae','origins','parameters','train_seconds','inference_seconds','gpu_mb','epochs','init']
    for n in NAMES:
        for h in horizons(n):
            wide={}
            orig=None
            for a in C['P']['models']:
                vals=[]
                for seed in SEEDS[:3]:
                    loc=root()/'P'/n/str(h)/a/str(seed)
                    if not (loc/'done.json').exists():continue
                    meta=verify(loc/'done.json')
                    rows.append({k:meta[k] for k in cols})
                    x=read(loc/'origins.npz')
                    if orig is None:orig=x['origin']
                    np.testing.assert_array_equal(x['origin'],orig)
                    vals.append(np.stack([x['mse'],x['mae']],1))
                if len(vals)==3:wide[a]=np.mean(vals,0)
                task.append(dict(dataset=n,horizon=h,arm=a,finished=len(vals),planned=3,
                      mse=wide[a][:,0].mean() if a in wide else np.nan,mae=wide[a][:,1].mean() if a in wide else np.nan))
            for a,b in [('DistDF','DF'),('I','DF'),('I','A'),('I','H'),('I',STRONG),('I','Random')]:
                if a not in wide or b not in wide:continue
                d=wide[b]-wide[a]
                # Moving block means from prefix sums without treating overlapping origins as independent.
                t=len(d)
                acc=np.vstack([np.zeros(2),d.cumsum(0)])
                rng=np.random.default_rng(C['seed_boot'])
                idx=rng.integers(0,t-h+1,(10000,math.ceil(t/h)))
                size=np.full(idx.shape[1],h)
                size[-1]=t-(len(size)-1)*h
                draws=(acc[idx+size]-acc[idx]).sum(1)/t
                for j,k in enumerate(['MSE','MAE']):
                    lo,hi=np.quantile(draws[:,j],[.025,.975])
                    effects.append(dict(dataset=n,horizon=h,metric=k,contrast=b+' minus '+a,gain=d[:,j].mean(),low=lo,high=hi,block=h))
    csv(O/'forecast_seeds.csv',pd.DataFrame(rows,columns=cols))
    frame=pd.DataFrame(task)
    csv(O/'forecast_by_horizon.csv',frame)
    summary=frame.groupby(['dataset','arm']).agg(tasks=('mse','count'),mse=('mse','mean'),mae=('mae','mean')).reset_index()
    summary.loc[summary.tasks!=4,['mse','mae']]=np.nan
    csv(O/'forecast_by_dataset.csv',summary)
    csv(O/'forecast_exploratory.csv',pd.DataFrame(effects,columns=['dataset','horizon','metric','contrast','gain','low','high','block']))
