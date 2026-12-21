from .infer import *
from .protocol import joblist
def locate(j):
    n,a,s=j.dataset,j.arm,str(j.seed)
    if j.stage in ('main','mid'):return root()/'G'/n/j.stage/a/s
    if j.stage=='scale':return root()/'scale'/n/a/s
    if j.stage=='pretrain':return root()/'pretrain'/n/str(j.group)/a/s
    return root()/'P'/n/str(j.horizon)/a/s
def statuses(strict=False):
    df=joblist()
    states=[]
    for j in df.itertuples():
        p=locate(j)
        f=p/'done.json'
        state='PENDING'
        if f.exists():
            state='COMPLETE'
            if strict:
                row=verify(f)
                assert row['seed']==j.seed and row['arm']==j.arm
                if j.stage not in ['P1','P2']:assert row['updates']==160
        elif (p/'errors.log').exists() or (j.stage=='pretrain' and (p.parents[1]/'errors.log').exists()):state='FAILED'
        elif (p/'progress.json').exists():state='IN_PROGRESS'
        states.append(state)
    df['status']=states
    csv(O/'job_status.csv',df)
    return df
def summarize():
    core=aggregate()
    p_infer()
    jobs=statuses()
    from .render import render
    render(core,jobs)
    target=root()/'summary'
    target.mkdir(parents=True,exist_ok=True)
    import shutil
    for src in [*O.glob('*.csv'),*RPT.glob('*.md'),*FIG.glob('*.png'),*FIG.glob('*.pdf')]:
        if src.name!='split_manifest.csv':shutil.copy2(src,target/src.name)
    dump(target/'hashes.json',{s.name:digest(s) for s in target.iterdir() if s.is_file() and s.suffix!='.json'})
def check(strict):
    jobs=statuses(True)
    counts=jobs.groupby(['stage','status']).size()
    print(counts)
    for n in NAMES:
        for tag in (['main','mid'] if n in C['channels_sensitivity'] else ['main']):
            b=root()/'G'/n/tag
            verify(b/'complete.json')
            verify(b/'teacher.json')
            for s in SEEDS:
                arms=ARMS if tag=='main' else ['A','H','I']
                records={a:verify(b/a/str(s)/'done.json') for a in arms}
                assert len({v['schedule'] for v in records.values()})==len({v['labels'] for v in records.values()})==1
                if tag=='main':
                    assert records['I']['init']==records[STRONG]['init'] and records['F']['weights']==records[STRONG]['weights']
    z=pd.read_csv(O/'scale_audit.csv')
    assert len(z)==315 and z[~z.arm.isin(['B','E'])].passed.all()
    c=pd.read_csv(O/'contrasts.csv')
    assert len(c)==36 and not c.duplicated(['dataset','contrast']).any()
    assert np.allclose(holm_adjust(c.p.fillna(1)),c.holm)
    assert not c.loc[~c.confirm,'supported'].any()
    assert len(pd.read_csv(O/'scale_replay.csv'))==36
    assert len(list(FIG.glob('*.pdf')))>=6 and len(list(FIG.glob('*.png')))>=6
    assert len(pd.read_csv(O/'forecast_by_horizon.csv'))==252
    status='COMPLETE' if (jobs.status=='COMPLETE').all() else 'INCOMPLETE'
    dump(O/'check.json',dict(protocol=lock()['hash'],status=status,strict=strict,complete=int((jobs.status=='COMPLETE').sum()),
          planned=len(jobs),G_checks='passed',P_remaining=int((jobs.status!='COMPLETE').sum())))
    if strict and status!='COMPLETE':raise SystemExit('INCOMPLETE: pending or failed jobs retained in job_status.csv')
