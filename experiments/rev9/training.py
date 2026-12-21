"""Only train-side windows enter teacher, scaling and optimization."""
from .data import *
from experiments.fav.engine import STEPS
from experiments.fsv.train import plan
from scipy.spatial.distance import pdist

def train_arrays(data):
    cut=data['cuts']
    z=np.asfortranarray(data['x'][:cut[6]])
    mu=np.nanmean(z[:cut[1]],0)
    sd=np.nanstd(z[:cut[1]],0)
    assert np.all(sd>0)
    windows=sliding_window_view(z,16,axis=0).transpose(0,2,1)
    values=(windows-mu)/sd
    ids=np.concatenate([data[f'train{i}'] for i in range(5)])
    return mu,sd,windows,values,ids

def teacher(data,n,dev):
    mu,sd,windows,values,ids=train_arrays(data)
    x,y=values[:,:8],values[:,8:]
    rg=np.random.default_rng(stream_seed('FSV-forecast',OLD.get(n,n)))
    pool=[]
    for j in range(5):
        past=data[f'past{j}']
        ix=data[f'train{j}']
        assert past.max()+15<data['cuts'][j+1]<=ix.min() and ix.max()+16<=data['cuts'][j+2]
        starts=past[np.isin(past[:,None]+np.arange(8),past).all(1)]
        assert len(starts)>0
        draws=np.empty((24,5,192,32,8,4),'f')
        for b in range(24):
            selected=(rg.choice(starts,size=(len(past)+7)//8)[:,None]+np.arange(8)).ravel()[:len(past)]
            pred=ridge(x[selected],y[selected],x[np.r_[selected,ix]])
            residual=y[selected]-pred[:-192]
            draws[b]=pred[None,-192:,None]+residual[rg.integers(len(residual),size=(5,192,32))]
        for t in range(24):
            v,u=estimate(draws[:,:,8*t:8*t+8],np.ones(4),dev)
            item=summaries(v,u,stream_seed('forecast',OLD.get(n,n),j,t))
            pool.append(dict(U=u,**{k:item[k] for k in ['pairs','variance','mean','y']}))
    return {k:np.stack([row[k] for row in pool]) for k in pool[0]}

def supervise(data,n,base,dev):
    p=base/'teacher.json'
    if p.exists():
        verify(p)
        return read(base/'teacher.npz')
    t=time.perf_counter()
    d=teacher(data,n,dev)
    if n in OLD and base.name=='main':
        legacy=read(FS/'real'/OLD[n]/'samples.npz')
        for k in ('pairs','mean','variance','y'):
            np.testing.assert_allclose(d[k],legacy[k],atol=1e-10,rtol=1e-8)
    file=base/'teacher.npz'
    save(file,**d)
    scale,v,c,u,m=fav.terms(d['pairs'],d['variance'],d['y']!=0)
    seal(p,[file],dataset=n,seconds=time.perf_counter()-t,B=24,C=5,R=32,draws=3686400,
         zero_scale=int((scale==0).sum()),zero_median=bool(c==0),invalid=int((d['y']==0).sum()),
         rss_mb=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1024)
    return d

def features(data,ix):
    mu,sd,w,v,tr=train_arrays(data)
    full=sliding_window_view(data['x'],8,axis=0).transpose(0,2,1)
    hist=full[np.r_[tr,ix]]
    x=((hist-mu)/sd).astype('f')
    h,j,loc,scale=fav.channels(hist,x,960)
    assert np.isfinite(x).all() and np.isfinite(h).all()
    return dict(x=x,c=np.zeros((len(x),4),'f'),stats=h.astype('f'),placebo=j.astype('f'),
                loc=loc,sd=scale,indices=np.r_[tr,ix],mu=mu,sigma=sd)

def branch(a):
    return fav.kind('I' if a==STRONG else a)
def coef(a,d,order):
    return fav.inputs('F' if a==STRONG else a,d,order)
def schedule(seed):
    return plan(seed,120,'M2')
def mult(k):
    return {'base':np.ones(120),'uniform':np.full(120,10.),'cycle':np.tile([.1,1,10],40),
        'wide':np.tile([.01,1,100],40),'random':np.exp(np.random.default_rng(C['seed_scale']).uniform(np.log(.01),np.log(100),120))}[k]
def rescale(d,k):
    a=mult(k)[:,None]
    return dict(pairs=d['pairs']*a,variance=d['variance']*a**2,mean=d['mean']*a,y=d['y'].copy())
def tensors(ctx,arm,dev,typ=torch.float32):
    return [torch.as_tensor(ctx[k],dtype=typ,device=dev) for k in ['x','c','placebo' if arm=='J' else 'stats']]
def fit(a,seed,d,ctx,dev):
    # FAV graph semantics with independent choice of coefficient and encoder.
    t=time.perf_counter()
    torch.cuda.reset_peak_memory_stats()
    order=schedule(seed)
    y,w=coef(a,d,order)
    tr=torch.tensor(order,device=dev)
    net=fav.initialize(branch(a),seed,dev)
    init=state_digest(net)
    fields=tensors(ctx,a,dev)
    args=[z[:960].reshape(120,8,*z.shape[1:])[tr] for z in fields]
    args+=[torch.tensor(y,dtype=torch.float32,device=dev)[tr],torch.tensor(w,dtype=torch.float32,device=dev)]
    key=(branch(a),12)
    if key not in STEPS:
        import copy
        STEPS[key]=Step(copy.deepcopy(net),[z[0] for z in args],torch.as_tensor(fav.Q,device=dev),True,False)
    engine=STEPS[key]
    engine.reset(net,seed)
    out=torch.empty(160,device=dev)
    for i,batch in enumerate(zip(*args)):
        out[i]=engine(batch)
    series=out.cpu().numpy()
    assert np.isfinite(series).all() and all(int(s['step'].item())==160 for s in engine.opt.state.values())
    model=engine.net.eval()
    train=time.perf_counter()-t
    begin=time.perf_counter()
    with torch.no_grad():
        z=torch.cat([model(*[x[i:i+512] for x in fields]) for i in range(0,len(fields[0]),512)]).cpu().numpy()
    assert z.shape==(len(ctx['x']),32) and np.allclose(np.linalg.norm(z,axis=1),1,atol=2e-5)
    meta=dict(arm=a,seed=seed,init=init,final=state_digest(model),schedule=pack(order),weights=pack(w),labels=pack(y),
              parameters=sum(p.numel() for p in model.parameters()),train_seconds=train,infer_seconds=time.perf_counter()-begin,
              updates=160,gpu_mb=torch.cuda.max_memory_allocated()/2**20)
    return model,z,series,meta

def checkpoint(base,a,s,d,ctx,dev):
    b=base/a/str(s)
    p=b/'done.json'
    if p.exists():
        meta=verify(p)
        assert meta['weights']==pack(coef(a,d,schedule(s))[1]) and meta['labels']==pack(d['y'])
        return read(b/'out.npz')['z']
    model,z,series,meta=fit(a,s,d,ctx,dev)
    save(b/'out.npz',z=z,loss=series,order=schedule(s),ix=ctx['indices'])
    atomic(b/'model.pt',lambda f:torch.save(model.state_dict(),f))
    seal(p,[b/'out.npz',b/'model.pt'],**meta)
    return z

def fit_bank(n,tag,base,dev,smoke=False):
    data=read(cache(n,tag))
    part='val' if smoke else 'test'
    ix=data[part+'8']
    ctx=features(data,ix)
    save(base/'norm.npz',**{k:ctx[k] for k in ['mu','sigma','loc','sd','indices']})
    d=supervise(data,n,base,dev)
    arms=['I',STRONG] if smoke else ARMS if tag=='main' else list('AHI')
    z={}
    for a in arms:
        z[a]=np.stack([checkpoint(base,a,s,d,ctx,dev) for s in (SEEDS[:1] if smoke else SEEDS)])
    if tag=='main':
        for s in (SEEDS[:1] if smoke else SEEDS):
            rec=lambda a:verify(base/a/str(s)/'done.json')
            assert rec('I')['init']==rec(STRONG)['init']
            if not smoke:
                assert rec('F')['weights']==rec(STRONG)['weights']
    z['Raw']=ctx['x'].reshape(1,len(ctx['x']),32)
    z['Stats']=ctx['stats'][None]
    return data,ctx,d,z

def scale_audit(n,dev):
    data=read(cache(n))
    ctx=features(data,data['test8'])
    center=root()/'G'/n/'main'
    d=supervise(data,n,center,dev)
    out=root()/'scale'/n
    rows=[]
    seed=SEEDS[0]
    order=schedule(seed)
    ix=order[0]
    for a in ['A','B','E','F','G','I',STRONG]:
        net=fav.initialize(branch(a),seed,torch.device('cpu')).double().eval()
        x,c,h=[v[:960].reshape(120,8,*v.shape[1:])[ix] for v in tensors(ctx,a,'cpu',torch.double)]
        z=fav.encode(net,x,c,h)
        for k in ('base','uniform','cycle','wide','random'):
            altered=rescale(d,k)
            y,w=coef(a,altered,order)
            assert np.array_equal(np.sign(altered['mean']),y)
            l=fav.loss(z,torch.tensor(fav.Q),torch.tensor(y[ix]),torch.tensor(w[0]))
            grad=torch.cat([g.flatten() for g in torch.autograd.grad(l,net.parameters(),retain_graph=True)]).numpy()
            val=l.item()
            if k=='base':
                l0,g0,w0=val,grad,w
            check=all(np.allclose(i,j,atol=1e-10,rtol=1e-8) for i,j in [(val,l0),(grad,g0),(w,w0)])
            if a not in ('B','E') or k=='uniform':
                assert check,(n,a,k)
            rows.append(dict(dataset=n,arm=a,scale=k,loss_diff=abs(val-l0),gradient_abs=np.max(abs(grad-g0)),
                 gradient_relative=np.linalg.norm(grad-g0)/max(np.linalg.norm(g0),1e-30),
                 weights_abs=np.max(abs(w-w0)),mass_abs=np.max(abs(w.sum(2)-w0.sum(2))),passed=check))
    csv(out/'scale.csv',rows)
    from .geometry import replay
    for a in 'BFGI':
        z=checkpoint(out,a,seed,rescale(d,'random'),ctx,dev)
        ref=read(center/a/str(seed)/'out.npz')['z']
        replay(n,a,data,ref[960:],z[960:],out)
