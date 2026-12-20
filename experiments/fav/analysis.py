"""All frozen families. All inputs to synthetic inference have one row per seed."""
from .evaluate import *
from .stats import family,ci,contrasts,BOOT

def load(name):
    return pd.read_csv(OUT/(name+'.csv'),float_precision='round_trip')

def export(name,frame):
    write_csv(OUT/(name+'.csv'),frame.reset_index(drop=True))

def summaries(data,keys,fields):
    rows=[]
    for key,part in data.groupby(keys):
        assert sorted(part.seed)==list(SEEDS)
        row=dict(zip(keys,key if isinstance(key,tuple) else (key,)))
        part=part.sort_values('seed')
        for col in fields:
            if part[col].isna().all():
                continue
            row[col],row[col+'_low'],row[col+'_high']=ci(part[col])
        rows.append(row)
    return pd.DataFrame(rows)

def wide(frame):
    return frame.pivot(index='seed',columns='arm',values='accuracy')

def core(center):
    w=wide(center)
    assert w.shape==(30,15)
    res={key:family(key,contrasts(w,PLAN[key])) for key in ['primary','components','external']}
    factorial=pd.concat(res.values()).set_index('contrast').loc[['G-A','I-H','H-A','I-G','interaction']]
    export('factorial_results',factorial.reset_index())
    ni=[]
    for name,d in contrasts(w,PLAN['ni']).items():
        lo=np.quantile(d.to_numpy()[BOOT].mean(1),.01)
        ni.append(dict(contrast=name,mean=d.mean(),simultaneous_lower=lo,margin=-.005,noninferior=lo>-.005))
    export('noninferiority_statistics',pd.DataFrame(ni))
    out=summaries(center,['arm'],METRICS+['gap','worst'])
    export('main_results',out)

def mechanism(allrows):
    d=allrows.query("key=='center' and scale=='S0'").copy()
    q=d.pivot(index=['seed','arm','mechanism'],columns='split',values='accuracy').reset_index()
    q['gap']=q.train-q.test
    q=q.merge(d.query("split=='test'"),on=['seed','arm','mechanism'])
    res=summaries(q,['arm','mechanism'],METRICS+['gap','train','val'])
    res=res.merge(q.groupby(['arm','mechanism']).accuracy.min().rename('min_seed').reset_index())
    export('mechanism_summary',res)
    effects={}
    for f,part in q.groupby('mechanism'):
        effects.update({f+'/'+k:v for k,v in contrasts(wide(part),PLAN['primary']).items()})
    family('mechanism',effects)
    avg=q.groupby(['seed','arm'])[METRICS+['gap']].mean()
    avg['worst']=q.groupby(['seed','arm']).accuracy.min()
    core(avg.reset_index())

def budgets(test):
    part=test[test.key.isin(GRID)&(test.scale=='S0')&test.arm.isin(PLAN['four'])]
    g=part.groupby(['seed','arm','key'])[METRICS].mean().reset_index()
    g['teacher_error']=1-g.teacher
    export('sample_budget_results',g)
    export('budget_summary',summaries(g,['key','arm'],METRICS+['teacher_error']))
    eff={}
    for key,x in g.groupby('key'):
        eff.update({key+'/'+k:v for k,v in contrasts(wide(x),PLAN['boundary']).items()})
    a,b,c,d=[eff[k+'/I-A'] for k in GRID[1:]]
    eff.update(M=(c+d-a-b)/2,R=(b+d-a-c)/2,MR=d-c-b+a)
    family('budget',eff)

def transfer(test):
    rows=test[test.key.isin(F)]
    keep=METRICS[:-1]
    g=rows.groupby(['seed','arm'])[keep]
    macro=g.mean().reset_index().assign(key='macro')
    worst=rows.loc[rows.groupby(['seed','arm']).accuracy.idxmin()].copy()
    worst['key']='worst'
    full=pd.concat([rows,macro,worst],ignore_index=True)
    export('leave_one_mechanism_out',full)
    export('transfer_summary',summaries(full,['key','arm'],keep))
    effects={}
    for key,part in full.groupby('key'):
        effects.update({key+'/'+k:v for k,v in contrasts(wide(part),PLAN['boundary']).items()})
    family('transfer',effects)

def margin():
    data=load('margin_stratified_results')
    data['teacher_error']=1-data.teacher
    effects={}
    for lab in BINS+['stable','unstable']:
        group=data.query("margin==@lab and mask=='full'") if lab in BINS else data.query("margin=='all' and mask==@lab")
        assert group['count'].min()>0
        effects.update({lab+'/'+k:v for k,v in contrasts(wide(group),['I-A','I-H']).items()})
    family('margin',effects)
    out=data.groupby(['arm','mask','margin']).agg(n=('count','sum'),seeds=('accuracy','count'),
                accuracy=('accuracy','mean'),teacher_error=('teacher_error','mean')).reset_index()
    for i,row in out.iterrows():
        if row.seeds==30:
            part=data[(data.arm==row.arm)&(data['mask']==row['mask'])&(data.margin==row.margin)]
            for col in ['accuracy','teacher_error']:
                _,lo,hi=ci(part.sort_values('seed')[col])
                out.loc[i,col+'_low']=lo
                out.loc[i,col+'_high']=hi
    export('margin_summary',out)

def interventions(test):
    iv=load('invariants')
    assert len(iv)==1200 and iv.groupby('seed').teacher_errors.nunique().max()==1
    scores=test.query("key=='center' and arm in ['B','E','G','I']")
    keys=['seed','arm','scale']
    acc=scores.groupby(keys)[METRICS].mean().reset_index()
    rec=iv.merge(load('trajectory'),on=keys+['model'],how='left')
    res=rec.merge(acc[keys+['accuracy','spearman']],on=keys,how='left')
    res=res.rename(columns={'accuracy':'seed_accuracy','spearman':'seed_spearman'})
    per_init=load('scores').query("key=='center' and split=='test'").groupby(keys+['model'])[['accuracy','spearman']].mean()
    export('scale_intervention',res.merge(per_init.reset_index(),on=keys+['model'],how='left'))
    effects={}
    rows=[]
    for arm,g in acc.groupby('arm'):
        w=g.pivot(index='seed',columns='scale',values='accuracy').dropna()
        n=len(w)
        assert n==(30 if arm in 'BE' else 5)
        delta=w.subtract(w.S0,axis=0)
        if n==30:
            for scale in PLAN['interventions']:
                effects[arm+'/'+scale]=delta[scale]
        for scale in ['S0',*PLAN['interventions'],'worst']:
            vals=w.min(axis=1) if scale=='worst' else w[scale]
            diff=vals-w.S0
            # First five replay seeds are descriptive only.
            rows.append(dict(arm=arm,scale=scale,n=n,accuracy=vals.mean(),change=diff.mean(),
                 max_change=abs(diff).max(),max_drop=max(0,-diff.min()),
                 low=ci(vals)[1] if n==30 else np.nan,high=ci(vals)[2] if n==30 else np.nan,
                 spearman=g[(g.scale==scale)&g.seed.isin(w.index)].spearman.mean()))
    export('scale_summary',pd.DataFrame(rows))
    family('scale',effects)

def cost():
    a=load('fit_cost')
    b=load('real_cost')
    c=load('construction')
    a['stage']='synthetic'
    b['stage']='real'
    c['stage']='construction'
    c['unique_future']=c.draws.fillna(0)+c.shared_draws.where(c.R==128,0)
    c['unique_history']=c.histories.fillna(0)+c.history_windows.where(c.R==128,0)
    c['unique_seconds']=c.seconds.fillna(0)+c.shared_seconds.where(c.R==128,0)
    assert c.unique_future.sum()==30*(4454400+2*17817600)
    export('compute_cost',pd.concat([a,b,c],ignore_index=True))
    export('cost_summary',a.query("key=='center' and scale=='S0'").groupby('arm').agg(
        runs=('seed','size'),params=('parameters','max'),seconds=('train_seconds','mean'),
        gpu_mb=('gpu_mb','max'),rss_mb=('rss_mb','max')).reset_index())

if __name__=='__main__':
    data=load('mechanism_results')
    test=data.query("split=='test'")
    mechanism(data)
    budgets(test)
    transfer(test)
    margin()
    interventions(test)
    cost()
    print('Frozen analyses complete.')
