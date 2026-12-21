from .data import *
import shutil,platform

def config_p(n,h):
    model='Fredformer' if family(n)=='ETT' else 'TimeBridge'
    script=(OFF/f'scripts/{model}.sh').read_text()
    section=re.split('^dst=',script,flags=re.M)
    raw=next(s for s in section if s.startswith(n+'\n'))
    def cast(v):
        try:return int(v)
        except ValueError:
            try:return float(v)
            except ValueError:return v
    params={k:cast(v) for k,v in re.findall(r'^([a-z_]+)=([a-z0-9.e-]+)$',raw,re.M)}
    for line in re.findall(r'^\s*'+str(h)+r'\)\s+(.+?);;',raw,re.M):
        params.update({k:cast(v) for k,v in re.findall(r'(\w+)=([\w.-]+)',line)})
    for k,v in re.findall(r'--(\w+)\s+([\d.]+)\s',raw):
        params[k]=cast(v)
    assert 'alpha' in params and 'var_weight' in params and params['seq_len']==96
    params.update(model=model,data_id=n,features='M',pred_len=h,auxi_mode='fft_ot',test_drop_last=False,
              optimizer='adam',revin=1,activation='gelu',mean_weight=1.,freq='h',test_batch_size=1)
    if model=='Fredformer':
        for k,v in dict(e_layers=2,n_heads=8,affine=0,subtract_last=0,padding_patch='end',head_dropout=0.,
                        cf_drop=.2,ablation=0,mlp_hidden=64,mlp_drop=.3,pct_start=.2).items():
            params.setdefault(k,v)
    return params

def joblist():
    rows=[]
    def add(stage,n,arm,seed,h=8,group=-1):
        rows.append(dict(stage=stage,dataset=n,arm=arm,seed=seed,horizon=h,group=group))
    for n in NAMES:
        for arm in ARMS:
            for s in SEEDS:add('main',n,arm,s)
        if n in C['channels_sensitivity']:
            for arm in 'AHI':
                for s in SEEDS:add('mid',n,arm,s)
        for arm in 'BFGI':add('scale',n,arm,SEEDS[0])
    for i in range(4):
        for n in NAMES:
            for s in SEEDS[:3]:
                for a in C['P']['models']:
                    add('P1' if a in ['DF','DistDF'] else 'P2',n,a,s,horizons(n)[i])
    for n in NAMES:
        for j in range(len(groupcols(config_p(n,horizons(n)[0])['enc_in']))):
            for a in ['A','H','I',STRONG]:
                for s in SEEDS[:3]:add('pretrain',n,a,s,group=j)
    return pd.DataFrame(rows)
def audit():
    assert git('rev-parse','HEAD')==C['fav'] and not git('diff',C['fav'],'--','experiments/fav','experiments/fsv','fdgnet')
    assert git('rev-parse','HEAD',where=OFF)==C['official'] and not git('diff',where=OFF)
    assert not (O/'freeze.json').exists()
    meta=dict(git=git('status','-sb'),head=git('rev-parse','HEAD'),history=git('log','-3','--oneline'),
        remote=git('ls-remote','origin','refs/heads/fav-final-algorithm-validation'),
        official=C['official'],hardware=subprocess.check_output(['nvidia-smi','--query-gpu=name,memory.free,utilization.gpu','--format=csv'],text=True),
        memory=subprocess.check_output(['free','-h'],text=True),disk_free=shutil.disk_usage(ROOT).free,
        python=platform.python_version(),torch=torch.__version__,cuda=torch.version.cuda,numpy=np.__version__,pandas=pd.__version__,
        read={str(p.relative_to(ROOT)):digest(p) for p in [*(ROOT/'reports/fav').glob('*.md'),*(ROOT/'experiments/fav').glob('*.py'),
             *(ROOT/'experiments/fsv').glob('*.py'),*(OFF/'scripts').glob('*.sh'),OFF/'data_provider/data_loader.py',OFF/'data_provider/data_factory.py']})
    dump(O/'baseline.json',meta)
    audit_data()
    recipes={n:{h:config_p(n,h) for h in horizons(n)} for n in NAMES}
    textfile(PFILE,yaml.safe_dump(dict(**C['P'],official=C['official'],tasks=recipes,
        preprocessing='standardized training only, valid contiguous windows, duplicate first, no gap fills',
        infer='seed paired then time blocks at horizon length, macro per dataset, exploratory'),sort_keys=False))
    jobs=joblist()
    csv(O/'jobs.csv',jobs)
    pre=[]
    for n in NAMES:
        a=read(cache(n,'all'))
        assert a['x'].shape[1]==recipes[n][horizons(n)[0]]['enc_in']
        for h,c in recipes[n].items():
            pre.append(dict(dataset=n,h=h,steps=len(a['train'+str(h)])//c['batch_size'],epochs=c['train_epochs']))
    steps=sum(row['steps']*row['epochs']*21 for row in pre)
    dump(O/'estimate.json',dict(tasks=jobs.groupby('stage').size().to_dict(),P_max_steps=steps,
        hypothetical_gpu_hours_at_10ms=steps*.01/3600,G_teacher_draws=13*3686400,
        P_teacher_draws=len(jobs.query("stage=='pretrain'"))//12*3686400,P_table=pre))
    print(jobs.groupby('stage').size(),steps)
def fingerprint():
    return {**codehash(),**{str(p.relative_to(ROOT)):digest(p) for p in [O/'sources.csv',O/'split_manifest.csv',O/'jobs.csv',
              *sorted((RAW/'prepared').glob('*/*.npz'))]}}
def freeze():
    assert not (O/'freeze.json').exists()
    assert (O/'smoke/OK.json').exists() and (O/'logs/tests.log').read_text().find('100%')>=0
    files=fingerprint()
    name=sha(json.dumps(files,sort_keys=True).encode())
    stamp=dict(hash=name,files=files,fav=C['fav'],official=C['official'],time=time.strftime('%F %T %z'))
    dump(O/'freeze.json',stamp)
    path=root()/'protocol'
    path.mkdir(parents=True,exist_ok=True)
    for p in [CFG,PFILE,SPEC,O/'sources.csv',O/'jobs.csv',O/'split_manifest.csv',O/'estimate.json',O/'baseline.json',O/'freeze.json',*D.glob('*.py')]:
        shutil.copy2(p,path/p.name)
    print('LOCKED',name)
def guard():
    f=lock()
    assert f['files']==fingerprint(),'protocol drift, create a separate version before resuming'
    assert git('rev-parse','HEAD',where=OFF)==C['official'] and git('diff',where=OFF)==''
    assert not git('diff',C['fav'],'--','fdgnet','experiments/fav','experiments/fsv')
    for n in NAMES:
        path,_,_=source(n)
        assert digest(path)==pd.read_csv(O/'sources.csv').set_index('dataset').loc[n,'sha256']
