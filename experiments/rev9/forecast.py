"""P track. Import only the specified upstream models, outside the all-model registry."""
from .training import *
from .protocol import config_p
from types import SimpleNamespace
from torch import nn
import importlib,fcntl,random
def official():
    for p in [OFF,OFF/'models',RAW/'deps']:
        if str(p) not in sys.path:sys.path.insert(0,str(p))
def backbone(n,h,seed,dev):
    official()
    cfg=config_p(n,h)
    module=importlib.import_module(cfg['model'])
    torch.manual_seed(seed)
    random.seed(seed)
    np.random.seed(seed)
    model=module.Model(SimpleNamespace(**cfg)).float().to(dev)
    return model,cfg
def dataset(n,h,dev):
    official()
    data=read(cache(n,'all'))
    x=data['x'].astype(float)
    cut=data['bounds'][1]
    mu=np.nanmean(x[:cut],axis=0)
    sd=np.nanstd(x[:cut],axis=0)
    if (sd==0).any():raise ValueError('constant channel')
    x=torch.tensor((x-mu)/sd,dtype=torch.float32,device=dev)
    if family(n)=='PEMS':stamp=None
    else:
        from utils.timefeatures import time_features
        stamp=torch.tensor(time_features(pd.to_datetime(data['dates']),freq='h').T,device=dev,dtype=torch.float32)
    return data,x,stamp
def batch(x,stamp,ix,h):
    ids=ix[:,None]+torch.arange(96+h,device=x.device)
    u=x[ids]
    return u[:,:96],u[:,96:],None if stamp is None else stamp[ids[:,:96]]
def objective(arm,pred,y,x,cfg):
    loss=(pred-y).square().mean()
    if arm!='DistDF':return loss
    from utils.fft_ot import cal_wasserstein
    aux=cal_wasserstein(torch.cat([x,pred],1),torch.cat([x,y],1),'wasserstein_empirical_per_dim',
        ot_type='upper_bound',normalize=1,mask_factor=0.,reg_sk=.005,stopThr=1e-4,numItermax=10000,
        var_weight=cfg['var_weight'],mean_weight=1.)
    return (1-cfg['alpha'])*loss+cfg['alpha']*aux
def validate(n,dev):
    h=horizons(n)[0]
    model,cfg=backbone(n,h,SEEDS[0],dev)
    data,x,stamp=dataset(n,h,dev)
    ix=torch.tensor(data['val'+str(h)][:4],device=dev)
    u,y,mark=batch(x,stamp,ix,h)
    pred=model(u,mark,None,None)
    assert pred.shape==y.shape and torch.isfinite(pred).all()
    obj=objective('DistDF',pred,y,u,cfg)
    obj.backward()
    assert torch.isfinite(obj)
    print(n,'official validation shapes',tuple(y.shape),flush=True)

def pgroup(data,cols):
    end=int(data['bounds'][1])
    x=data['x'][:end,cols].astype(float)
    cuts,blocks=folds(x,end)
    assert cuts[-1]==end
    d=dict(x=x,cuts=cuts)
    for j,(past,ix) in enumerate(blocks):
        d['past'+str(j)]=past
        d['train'+str(j)]=ix
    return d
def grouped(n,idx,dev):
    data=read(cache(n,'all'))
    cols=groupcols(data['x'].shape[1])[idx]
    d=pgroup(data,cols)
    b=root()/'pretrain'/n/str(idx)
    if (b/'complete.json').exists():
        verify(b/'complete.json')
        return
    t=time.perf_counter()
    ctx=features(d,np.array([],dtype=int))
    pool=supervise(d,n,b,dev)
    files=[]
    for s in SEEDS[:3]:
        for a in ['A','H','I',STRONG]:
            checkpoint(b,a,s,pool,ctx,dev)
            files.append(b/a/str(s)/'done.json')
    save(b/'train.npz',cols=cols,**d,**{k:ctx[k] for k in ['mu','sigma','loc','sd']})
    seal(b/'complete.json',[b/'train.npz',b/'teacher.json',*files],seconds=time.perf_counter()-t,group=idx,cutoff=int(d['cuts'][-1]))
def frozen_features(data,n,arm,seed,dev):
    out=[]
    for j,cols in enumerate(groupcols(data['x'].shape[1])):
        b=root()/'pretrain'/n/str(j)
        verify(b/'complete.json')
        meta=read(b/'train.npz')
        assert np.array_equal(cols,meta['cols']) and meta['cuts'][-1]==data['bounds'][1]
        a=arm if arm!='Random' else 'I'
        net=fav.initialize(branch(a),seed,dev).eval()
        if arm!='Random':
            verify(b/arm/str(seed)/'done.json')
            net.load_state_dict(torch.load(b/arm/str(seed)/'model.pt',map_location=dev,weights_only=True))
        raw=sliding_window_view(data['x'][:,cols],8,axis=0).transpose(0,2,1)
        # Feature row j corresponds to a forecast beginning at j+8. No target access.
        valid=np.isfinite(raw).all((1,2))
        raw=raw.astype(float)
        raw[~valid]=meta['mu']
        x=torch.tensor((raw-meta['mu'])/meta['sigma'],dtype=torch.float32,device=dev)
        h=torch.tensor((fav.statistics(raw)-meta['loc'])/meta['sd'],dtype=torch.float32,device=dev)
        with torch.no_grad():
            z=torch.cat([net(x[i:i+512],torch.zeros(len(x[i:i+512]),4,device=dev),h[i:i+512]) for i in range(0,len(x),512)])
        out.append(z.cpu())
    return torch.stack(out,1)
class Extended(nn.Module):
    def __init__(self,net,width,h):
        super().__init__()
        self.net=net
        self.width=width
        self.h=h
        self.w=nn.Parameter(torch.zeros((width+3)//4,32,4*h))
        self.b=nn.Parameter(torch.zeros((width+3)//4,4*h))
    def forward(self,u,mark,z):
        v=self.net(u,mark,None,None)
        delta=torch.einsum('bgd,gdh->bgh',z,self.w)+self.b
        return v+delta.view(len(v),-1,self.h,4).transpose(1,2).flatten(2)[:,:,:self.width]

def fit_task(n,h,arm,seed,dev):
    path=root()/'P'/n/str(h)/arm/str(seed)
    path.mkdir(parents=True,exist_ok=True)
    receipt=path/'done.json'
    if receipt.exists():
        verify(receipt)
        return
    torch.cuda.reset_peak_memory_stats()
    start=time.perf_counter()
    data,x,stamp=dataset(n,h,dev)
    extra=arm not in ('DistDF','DF')
    features=frozen_features(data,n,arm,seed,dev) if extra else None
    net,cfg=backbone(n,h,seed,dev)
    init=state_digest(net)
    if extra:net=Extended(net,x.shape[1],h).to(dev)
    bs=cfg['batch_size']
    train,val,test=[data[part+str(h)] for part in ['train','val','test']]
    opt=torch.optim.Adam(net.parameters(),lr=cfg['lr'])
    epochs=cfg['train_epochs']
    adj=cfg['lradj']
    if adj=='TST':
        scheduler=torch.optim.lr_scheduler.OneCycleLR(opt,steps_per_epoch=len(train)//bs,epochs=epochs,max_lr=cfg['lr'],pct_start=cfg['pct_start'])
    else:
        assert adj in ['type1','type3']
        scheduler=torch.optim.lr_scheduler.LambdaLR(opt,lambda e:.5**e if adj=='type1' else .9**max(0,e-3))
    def forward(idx):
        u,y,mark=batch(x,stamp,torch.tensor(idx,device=dev),h)
        pred=net(u,mark,features[idx+88].to(dev)) if extra else net(u,mark,None,None)
        return pred,y,u
    def batches(ids,e,kind):
        indices=np.random.default_rng(stream_seed('rev9',seed,e,kind)).permutation(ids)
        return indices[:len(ids)//bs*bs].reshape(-1,bs)
    resume=path/'resume.pt'
    history=[]
    best=np.inf
    stale=0
    elapsed=0.
    if resume.exists():
        prev=torch.load(resume,map_location='cpu',weights_only=False)
        net.load_state_dict(prev['state'])
        opt.load_state_dict(prev['opt'])
        scheduler.load_state_dict(prev['scheduler'])
        history,best,stale,elapsed=prev['history'],prev['best'],prev['stale'],prev['elapsed']
        del prev
    for e in range(len(history),epochs):
        if stale>=cfg['patience']:break
        torch.manual_seed(seed+e)
        net.train()
        tick=time.perf_counter()
        losses=[]
        for i,ix in enumerate(batches(train,e,'train')):
            opt.zero_grad(set_to_none=True)
            pr,y,u=forward(ix)
            val_loss=objective(arm,pr,y,u,cfg)
            losses.append(val_loss.detach())
            val_loss.backward()
            opt.step()
            if adj=='TST':scheduler.step()
            if i%100==0:
                dump(path/'progress.json',dict(epoch=e+1,batch=i+1,batches=len(train)//bs,seconds=time.perf_counter()-tick))
        net.eval()
        with torch.no_grad():
            validation=[]
            for ix in batches(val,e,'val'):
                pr,y,_=forward(ix)
                validation.append((pr-y).square().mean())
        loss=float(torch.stack(losses).mean())
        score_val=float(torch.stack(validation).mean())
        if not np.isfinite([loss,score_val]).all():raise ValueError('nonfinite P optimization')
        if score_val<=best:
            stale=0
            best=score_val
            atomic(path/'best.pt',lambda f:torch.save(net.state_dict(),f))
        else:stale+=1
        history.append(dict(epoch=e+1,train=loss,val=score_val,seconds=time.perf_counter()-tick,lr=opt.param_groups[0]['lr']))
        csv(path/'epochs.csv',history)
        if adj!='TST':scheduler.step()
        atomic(resume,lambda f:torch.save(dict(state=net.state_dict(),opt=opt.state_dict(),scheduler=scheduler.state_dict(),
            history=history,best=best,stale=stale,elapsed=elapsed+time.perf_counter()-start),f))
    seconds=elapsed+time.perf_counter()-start
    net.load_state_dict(torch.load(path/'best.pt',map_location=dev,weights_only=True))
    net.eval()
    tick=time.perf_counter()
    rows=[]
    with torch.no_grad():
        for i in range(0,len(test),bs):
            ix=test[i:i+bs]
            pr,y,_=forward(ix)
            diff=pr-y
            rows.append(torch.stack([diff.square().mean((1,2)),diff.abs().mean((1,2))],-1))
    values=torch.cat(rows).cpu().numpy()
    assert len(values)==len(test) and np.isfinite(values).all()
    save(path/'origins.npz',origin=test+96,mse=values[:,0],mae=values[:,1])
    seal(receipt,[path/'origins.npz',path/'epochs.csv',path/'best.pt'],dataset=n,arm=arm,seed=seed,horizon=h,
        init=init,epochs=len(history),train_seconds=seconds,inference_seconds=time.perf_counter()-tick,
        gpu_mb=torch.cuda.max_memory_allocated()/2**20,parameters=sum(p.numel() for p in net.parameters()),
        origins=len(test),mse=float(values[:,0].mean()),mae=float(values[:,1].mean()))
    resume.unlink(missing_ok=True)

def worker(stage,index):
    dev=env()
    jobs=pd.read_csv(O/'jobs.csv')
    work=jobs[jobs.stage==stage].copy()
    if stage=='pretrain':
        work=work.drop_duplicates(['dataset','group'])
    for j in work.itertuples():
        n,h,seed,arm=j.dataset,j.horizon,j.seed,j.arm
        path=root()/'pretrain'/n/str(j.group) if stage=='pretrain' else root()/'P'/n/str(h)/arm/str(seed)
        path.mkdir(parents=True,exist_ok=True)
        with (path/'job.lock').open('w') as stream:
            try:fcntl.flock(stream,fcntl.LOCK_EX|fcntl.LOCK_NB)
            except BlockingIOError:continue
            receipt=path/('complete.json' if stage=='pretrain' else 'done.json')
            if receipt.exists():continue
            print('running',stage,n,h,arm,seed,j.group,time.strftime('%F %T'),flush=True)
            try:
                if stage=='pretrain':grouped(n,j.group,dev)
                else:fit_task(n,h,arm,seed,dev)
            except Exception:
                with (path/'errors.log').open('a') as err:traceback.print_exc(file=err)
                traceback.print_exc()
                torch.cuda.empty_cache()
            else:print('done',path,flush=True)
def launch():
    jobs=[]
    for stage in ['P1','pretrain','P2']:
        for index in range(2):
            log=root()/f'{stage}_gpu{index}.log'
            cmd=[sys.executable,'-u','-m','experiments.rev9.forecast',stage,str(index)]
            with log.open('a') as f:
                jobs.append(subprocess.Popen(cmd,stdout=f,stderr=subprocess.STDOUT,env=dict(os.environ,CUDA_VISIBLE_DEVICES=str(index))))
        if any(code for code in [q.wait() for q in jobs]):raise RuntimeError(stage)
        jobs=[]
    from .report import summarize,check
    summarize()
    check(True)
if __name__=='__main__':
    worker(sys.argv[1],int(sys.argv[2]))
