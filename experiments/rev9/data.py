from .base import *
from numpy.lib.stride_tricks import sliding_window_view
def source(n):
    if n in OLD:
        k=OLD[n]
        meta=verify(FS/'real'/k/'teacher.json')
        path=FS/'real'/(k+'.csv')
        assert digest(path)==meta['file_sha256']
        return path,meta['url'],'FSV '+meta['file_sha256'][:12]
    if n.startswith('ETT'):
        path=OFF/f'dataset/ETT-small/{n}.csv'
        return path,f"https://github.com/Master-PLC/DistDF/blob/{C['official']}/dataset/ETT-small/{n}.csv",C['official']
    path=RAW/(n+'.npz')
    url=f"https://huggingface.co/datasets/dunzane/time-series-dataset/resolve/{C['mirror']}/LSF/PEMS/{n}.npz"
    if not path.exists():
        atomic(path,lambda t:subprocess.run(['curl','-fsSL','--retry','3',url,'-o',str(t)],check=True))
    return path,url,C['mirror']

def spans(mask):
    e=np.diff(np.r_[False,mask,False].astype(int))
    return [[int(i),int(j)] for i,j in zip(np.where(e==1)[0],np.where(e==-1)[0])]
def read_source(n):
    path,url,version=source(n)
    pems=family(n)=='PEMS'
    freq='5min' if pems else ('15min' if n.startswith('ETTm') else '10min' if n=='Weather' else 'h')
    if pems:
        raw=read(path)['data']
        assert raw.shape==((26208,358,1) if n=='PEMS03' else (17856,170,3))
        shape=raw.shape
        frame=pd.DataFrame(raw[:,:,0],columns=[str(i) for i in range(raw.shape[1])])
        dup=reverse=gaps=0
        dates=np.arange(len(frame))
    else:
        frame=pd.read_csv(path,encoding='latin-1')
        assert frame.columns[0]=='date'
        shape=frame.shape
        idx=pd.DatetimeIndex(pd.to_datetime(frame.pop('date')))
        dup=int(idx.duplicated().sum())
        reverse=int((np.diff(idx.asi8)<0).sum())
        assert reverse==0
        frame.index=idx
        frame=frame[~idx.duplicated(keep='first')]
        size=len(frame)
        frame=frame.asfreq(freq)
        gaps=len(frame)-size
        dates=frame.index.asi8
    sentinel=int((frame==-9999).sum().sum())
    frame=frame.replace([-9999,np.inf,-np.inf],np.nan)
    x=frame.to_numpy(dtype=float)
    cols=[0,1,4,11] if n=='Weather' else [0,1,2,3]
    if family(n)=='ETT':
        assert frame.columns[:4].tolist()==['HUFL','HULL','MUFL','MULL']
    m=dict(dataset=n,category=family(n),cohort='previous' if n in OLD else 'new',status='READY',
        path=str(path),url=url,version=version,sha256=digest(path),license='data redistribution rights unverified; local use only',
        raw_shape=str(shape),rows=len(x),width=x.shape[1],frequency=freq,axis='sample index' if pems else 'timestamp',
        start=str(frame.index[0]),end=str(frame.index[-1]),duplicates=dup,reverse=reverse,gaps=gaps,
        missing=int(np.isnan(x).sum()),sentinel=sentinel,constants=json.dumps(np.where(np.nanstd(x,0)==0)[0].tolist()),
        abnormal=json.dumps(spans(~np.isfinite(x).all(1))),fields=json.dumps(frame.columns.tolist()),
        primary_fields=json.dumps(frame.columns[cols].tolist()))
    return x,dates,cols,m
def valid_starts(x,lo,hi,width,stride=1):
    ix=np.arange(lo,hi-width+1,stride,dtype=int)
    bad=np.r_[0,np.cumsum(~np.isfinite(x).all(1))]
    return ix[bad[ix]==bad[ix+width]]
def folds(x,end=None):
    n=len(x)
    limit=int(.6*n) if end is None else end
    cuts=[int(n*k/100) for k in C['G']['splits']] if end is None else [int(limit*k/60) for k in C['G']['splits'][:7]]
    out=[]
    for j in range(1,6):
        pool=valid_starts(x,cuts[j],cuts[j+1],16)
        past=valid_starts(x,0,cuts[j],16)
        if len(pool)<192 or not len(past):
            raise ValueError(f'insufficient training support fold {j} n={len(pool)}')
        selected=pool[np.linspace(0,len(pool)-1,192,dtype=int)]
        assert past.max()+15<selected.min() and len(set(selected))==192
        out.append((past,selected))
    return cuts,out
def p_bounds(n,N):
    if n.startswith('ETT'):
        a=4 if n.startswith('ETTm') else 1
        return [0,8640*a,11520*a,14400*a]
    if family(n)=='PEMS':
        return [0,int(N*.6),int(N*.8),N]
    return [0,int(N*.7),N-int(N*.2),N]
def roles(x,lo,hi,block):
    ix=valid_starts(x,lo,hi,16,16)
    # Use the nominal time grid even at gaps. Never move later blocks across roles.
    number=((ix-lo)//16)//block
    return ix,number,number%3
def prepare(n):
    x,dates,cols,meta=read_source(n)
    assert np.nanstd(x[:int(len(x)*.3),cols],axis=0).min()>0
    info=[]
    path=cache(n,'all')
    bounds=p_bounds(n,len(x))
    pdata=dict(x=x.astype('f'),dates=dates,bounds=bounds)
    def add(tag,split,ix,span,fold=-1,block=0,number=-1,role=-1,cutoff=-1,h=8):
        info.append(pd.DataFrame(dict(dataset=n,track=tag,split=split,fold=fold,block=block,
          block_id=number,role=role,start=ix,target=ix+span-h,stop=ix+span,cutoff=cutoff,horizon=h)))
    for h in horizons(n):
        for j,part in enumerate(['train','val','test']):
            lo=bounds[j]-(96 if j and family(n)!='PEMS' else 0)
            if j==0 and n in OLD and bounds[2]%2:lo+=1
            ix=valid_starts(x,lo,bounds[j+1],96+h)
            assert len(ix) and (ix+96>=bounds[j]).all()
            pdata[f'{part}{h}']=ix
            add('P',part,ix,96+h,h=h)
    save(path,**pdata)
    tags={'main':cols}
    if n in C['channels_sensitivity']:
        tags['mid']=[int(i[len(i)//2]) for i in np.array_split(np.arange(x.shape[1]),4)]
        meta['mid']=str(tags['mid'])
    for tag,ch in tags.items():
        z=x[:,ch]
        cuts,blocks=folds(z)
        data=dict(x=z,cols=ch,cuts=cuts)
        for j,(past,train) in enumerate(blocks):
            data[f'past{j}']=past
            data[f'train{j}']=train
            add(tag,'past',past,16,j,cutoff=cuts[j+1])
            add(tag,'train',train,16,j,cutoff=cuts[j+1])
        meta[tag+'_overlap']=np.mean(np.concatenate([np.diff(t)<16 for _,t in blocks]))
        for j,part in [(6,'cal'),(7,'val'),(8,'test')]:
            lo,hi=cuts[j:j+2]
            for block in ([8] if part=='cal' else [8,16]):
                ix,num,role=roles(z,lo,hi,block)
                data[f'{part}{block}']=ix
                data[f'{part}{block}num']=num
                add(tag,part,ix,16,block=block,number=num,role=role if part!='cal' else -1)
        save(cache(n,tag),**data)
    meta['p_bounds']=str(bounds)
    return meta,pd.concat(info,ignore_index=True)
def audit_data():
    allmeta=[]
    frames=[]
    for n in NAMES:
        try:
            m,f=prepare(n)
            frames.append(f)
            print(n,m['raw_shape'],m['missing'],m['gaps'],m['primary_fields'],flush=True)
        except Exception as e:
            traceback.print_exc()
            m=dict(dataset=n,status='BLOCKED',error=str(e),restore='python -m experiments.rev9.run audit --config configs/rev9.yaml')
        allmeta.append(m)
    csv(O/'sources.csv',allmeta)
    csv(O/'split_manifest.csv',pd.concat(frames,ignore_index=True))
    assert len(frames)==9
