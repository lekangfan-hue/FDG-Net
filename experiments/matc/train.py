"""Orthogonal labels, shared balanced schedules and exact optimizer trajectory diagnostics."""
from .common import *
from experiments.fsv.train import (fresh, embeddings, predicted_gaps, ranking_loss, factorial,
                                    state_digest, update)
from torch import nn
from torch.nn import functional as fn

class StatNet(nn.Module):
    def __init__(self,n):
        super().__init__()
        self.net=nn.Sequential(nn.Linear(n,64),nn.GELU(),nn.Linear(64,32))

    def forward(self,x,c):
        z=self.net(x)
        return z/(torch.linalg.vector_norm(z,dim=-1,keepdim=True)+1e-8)

def features(raw):
    x=raw.astype(float)
    avg=lambda a:a.mean((-2,-1))
    values=[avg(t*t) for t in [x[:,:,:1],x[:,:,-1:],x[:,:,1:-1],x[:,:,:-1],x[:,:,1:]]]
    for lag in (1,2):
        a,b=x[:,:,:-lag],x[:,:,lag:]
        l,r=a-a.mean(-2,keepdims=True),b-b.mean(-2,keepdims=True)
        cov=avg(l*r)
        values.extend([avg(a*b),cov,cov/np.maximum(np.sqrt(avg(l*l)*avg(r*r)),1e-12)])
    z=np.stack(values,-1)
    train=z[24:48]
    return (z-train.mean((0,1)))/train.std((0,1)).clip(1e-8)

def reverse_map(w):
    order=np.argsort(w.reshape(5,-1).mean(1),kind='stable')
    reverse=np.empty_like(order)
    reverse[order]=order[::-1]
    return reverse

def batch_weights(w,arm,reverse):
    if arm in ('A','C','U','O','G1'):
        return torch.ones_like(w)
    if arm in ('N','E'):
        return w
    assert arm in ('B','D','F')
    group=factorial(w,'B')
    if arm=='F':
        return group.reshape(5,-1)[reverse].reshape_as(w)
    return group

def targets(arm,teacher_y,oracle_y=None):
    privileged=arm in ['C','D','E','F','O','G1']
    if privileged!=(oracle_y is not None):
        raise ValueError('Privileged labels must be explicitly isolated')
    return oracle_y if privileged else teacher_y

def schedule(model,single=None):
    order=balance(model)
    return order if single is None else order[:,single*3:single*3+3].copy()

def flat(xs):
    return torch.cat([x.detach().flatten() for x in xs])

def snapshot(net,x,c,q,y,w,idx):
    """No optimizer mutation or stochastic operations on the probe."""
    mode=net.training
    net.eval()
    try:
        z=embeddings(net,x[idx],c[idx])
        g=predicted_gaps(z,q)
        vectors=[]
        for j in range(5):
            sl=slice(j*3,j*3+3)
            loss=ranking_loss(g[sl],y[idx][sl],w[sl],H['temperature'])
            vectors.append(flat(torch.autograd.grad(loss,tuple(net.parameters()),retain_graph=j!=4)))
        score=fn.softplus(-y[idx]*g[:,None]/H['temperature'])
        mass=w.reshape(5,-1).sum(1)
        risk=(score*w).reshape(5,-1).sum(1)/mass
        return dict(grad=torch.stack(vectors).cpu().numpy(),share=(mass/mass.sum()).cpu().numpy(),
                    probe_loss=risk.detach().cpu().numpy(),probe_z=z.detach().cpu().numpy())
    finally:
        net.train(mode)

def solve(s,model,arm,ctx,y,w,dev,single=None,mask=None,probe=False):
    label=arm if single is None else f'{arm}{single}'
    if mask is not None:
        label+='m'
    dest=work(s)/'fit'/f'{label}_{model}'
    receipt=dest.with_suffix('.json')
    if receipt.exists():
        verify(receipt)
        return
    start=time.perf_counter()
    torch.cuda.reset_peak_memory_stats()
    def tens(a):
        return torch.as_tensor(a,dtype=torch.float32,device=dev)
    x=tens(ctx['x'] if arm!='G1' else features(ctx['raw_x']))
    c=tens(ctx['c'])
    q=torch.as_tensor(Q,device=dev)
    rev=torch.as_tensor(reverse_map(w),device=dev)
    y=tens(y[:,None])
    w=tens(w[:,None])
    valid=tens(mask[:,None]) if mask is not None else None
    order=schedule(model,single)
    if arm=='G1':
        torch.manual_seed(model)
        net=StatNet(x.size(-1)).to(dev)
    else:
        net=fresh(x,c,model)
    init=state_digest(net)
    opt=torch.optim.AdamW(net.parameters(),**H['optimizer'])
    losses=[]
    samples=[]
    updates=[]
    probe_time=0.
    indices=torch.as_tensor(order,device=dev)
    def weights_at(idx):
        ww=batch_weights(w[idx],arm,rev)
        return ww if valid is None else ww*valid[idx]
    def measure():
        nonlocal probe_time
        torch.cuda.synchronize()
        t=time.perf_counter()
        samples.append(snapshot(net,x,c,q,y,weights_at(indices[0]),indices[0]))
        probe_time+=time.perf_counter()-t
    if probe:
        measure()
    for t,idx in enumerate(indices,1):
        delta=probe and (t==1 or t in PLAN['diagnostics'])
        if delta:
            before=flat(net.parameters())
        z=embeddings(net,x[idx],c[idx])
        loss=ranking_loss(predicted_gaps(z,q),y[idx],weights_at(idx),H['temperature'])
        assert update(opt,loss)
        losses.append(loss.item())
        if delta:
            updates.append((flat(net.parameters())-before).cpu().numpy())
            if t!=1:
                measure()
    torch.cuda.synchronize()
    elapsed=time.perf_counter()-start
    net.eval()
    state=state_digest(net)
    if s in SEEDS and arm in ['A','N'] and single is None and mask is None:
        old=verify(source(s)/'A32_32'/f'{"A" if arm=="A" else "D"}_{model}.json')
        assert init==old['initialization'] and state==old['final_state'],(s,label,state,old['final_state'])
    with torch.no_grad():
        z=embeddings(net,x,c).cpu().numpy()
    out=dest.with_suffix('.npz')
    save(out,z=z,loss=losses,order=order)
    pt=dest.with_suffix('.pt')
    torch.save(net.state_dict(),pt)
    files=[out,pt]
    if probe:
        vec=dest.with_suffix('.vectors.npz')
        assert len(samples)==len(updates)==6
        save(vec,**{k:np.stack([v[k] for v in samples]) for k in samples[0]},delta=updates,
             theta_names=np.array([n for n,_ in net.named_parameters()]),
             theta_sizes=np.array([p.numel() for p in net.parameters()]))
        files.append(vec)
    seal(receipt,files,arm=label,model=model,seed=s,parameters=sum(p.numel() for p in net.parameters()),
         initialization=init,final_state=state,schedule=pack(order),updates=160,train_seconds=elapsed,
         probe_seconds=probe_time,peak_gpu_mb=torch.cuda.max_memory_allocated()/2**20,
         peak_rss_mb=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1024)

def study(s,x,d,r,dev):
    w=d['w'][:120]
    y=d['y'][:120]
    truth=np.sign(r['oracle_gap'][:120])
    for model in PLAN['models']:
        def train(arm,single=None,masked=False,probe=False):
            privileged=truth if arm in ['C','D','E','F','O','G1'] else None
            target=targets(arm,y,privileged)
            solve(s,model,arm,x,target,w,dev,single,r['stable'][:120] if masked else None,probe)
        if s in NEW:
            train('C')
            train('D')
            train('O',1)
        else:
            for arm in ('A','N','C','D','E','F'):
                train(arm,probe=arm in ('A','N','C','D'))
            verify(source(s)/'A32_32'/f'B_{model}.json')
            for arm in 'ABCDEF':
                train(arm,masked=True)
            for family in range(5):
                for arm in ('U','N','O'):
                    train(arm,family)
            train('G1',1)
        print(s,model,'fit complete',time.strftime('%T'),flush=True)
