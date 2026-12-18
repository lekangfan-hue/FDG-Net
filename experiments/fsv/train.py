"""Frozen native fitting. Only balanced schedules and listwise control use a separate loop."""
from torch.nn import functional as nnf
from fdgnet.rag_net.model import RAGNet,predicted_gaps
from fdgnet.rag_net.training import embeddings,fit,state_digest,update
from fdgnet.rag_net.losses import ranking_loss
from .base import *


def balance(seed,n=120):
    assert n==120
    rng=np.random.default_rng(seed)
    return np.stack([np.concatenate([rng.permutation(24).reshape(8,3)+24*j
                                      for j in range(5)],axis=1) for _ in range(20)]).reshape(160,15)


def factorial(w,arm):
    """15 complete panels in five ordered groups. Preserve native weights exactly for D."""
    group=w.reshape(5,-1)
    means=group.mean(1,keepdim=True)
    if arm=='A':
        return torch.ones_like(w)
    if arm=='B':
        return means.expand_as(group).reshape_as(w)
    if arm=='C':
        within=group/means
        return (within/within.max()).reshape_as(w)
    assert arm=='D'
    return w


def rnc(z,pairs):
    # For each candidate j compare against all k with teacher distance >= d_ij.
    n=z.shape[1]
    dist=torch.zeros((len(z),n,n),device=z.device,dtype=pairs.dtype)
    i,j=torch.triu_indices(n,n,1,device=z.device)
    dist[:,i,j]=pairs
    dist[:,j,i]=pairs
    mask=~torch.eye(n,device=z.device,dtype=torch.bool)
    target=dist[:,mask].view(len(z),n,n-1)
    sim=-torch.cdist(z,z)[:,mask].view_as(target)/H["temperature"]
    allowed=target.unsqueeze(-2)>=target.unsqueeze(-1)
    logits=sim.unsqueeze(-2).expand_as(allowed).masked_fill(~allowed,-torch.inf)
    return (torch.logsumexp(logits,-1)-sim).mean()


def labels(data,method,oracle_y=None):
    y=data["y"]
    w=np.ones_like(y)
    if method=="M1":
        y=data["vy"]
    elif method=="M3":
        y=np.sign(data["votes"])
    elif method=="M4":
        return (np.stack([np.ones_like(y),-np.ones_like(y)],1),
                np.stack([1+data['votes'],1-data['votes']],1)*.5)
    elif method=="M6":
        w=data["rel"]
    elif method=="M7":
        w=data["boot"]
    elif method in ("M8","A","B","C","D"):
        w=data["w"]
    elif method=="M9":
        assert oracle_y is not None
        y=oracle_y
    else:
        assert method in ("M0","M2","M5")
    return y[:,None],(w*(y!=0))[:,None]


def fresh(x,c,seed):
    torch.manual_seed(seed)
    return RAGNet(x.size(-1),x.size(-2),c.size(-1),H["embedding_dim"],H["encoder"]).to(x.device)


def custom(x,c,q,y,w,model,method,order,pairs):
    net=fresh(x,c,model)
    start=state_digest(net)
    opt=torch.optim.AdamW(net.parameters(),**H["optimizer"])
    history=[]
    for row in order:
        idx=torch.as_tensor(row,device=x.device)
        z=embeddings(net,x[idx],c[idx])
        if method=="M5":
            loss=rnc(z,pairs[idx])
        else:
            assert (y[idx]!=0).all()
            loss=ranking_loss(predicted_gaps(z,q),y[idx],factorial(w[idx],method),H["temperature"])
        assert update(opt,loss)
        history.append(dict(loss=loss.item()))
    return net.eval(),dict(initialization=start,schedule=pack(order),updates=len(order),
                            final_state=state_digest(net),skipped=0),history


def plan(model,n,method):
    if method in ("A","B","C","D"):
        return balance(model,n)
    rng=np.random.default_rng(model)
    assert 1920%n==0
    return np.stack([rng.permutation(n) for _ in range(1920//n)]).reshape(160,12)


def gradients(x,c,q,y,w,seed,method,ix,families,pairs):
    # Reference gradient on one common initial batch for each schedule, dropout disabled.
    net=fresh(x,c,seed).eval()
    z=embeddings(net,x[ix],c[ix])
    ww=factorial(w[ix],method) if method in ("A","B","C","D") else w[ix]
    out={}
    for k in ["all",*F]:
        chosen=torch.as_tensor((families[ix]==k) if k!="all" else np.ones(len(ix),bool),device=x.device)
        if not chosen.any():
            continue
        if method=="M5":
            loss=rnc(z[chosen],pairs[ix][chosen])*chosen.float().mean()
        else:
            loss=ranking_loss(predicted_gaps(z[chosen],q),y[ix][chosen],ww[chosen],H["temperature"])
            loss=loss*(ww[chosen].sum()/ww.sum())
        grads=torch.autograd.grad(loss,tuple(net.backbone.parameters()),retain_graph=True)
        out["grad_"+k]=float(torch.linalg.vector_norm(torch.cat([g.reshape(-1) for g in grads])))
    return out


def one(folder,ctx,data,method,model,dev,keep=None,oracle_y=None,diagnose=True):
    p=folder/f"{method}_{model}"
    receipt=p.with_suffix(".json")
    if receipt.exists():
        verify(receipt)
        return
    start=time.time()
    idx=np.arange(120) if keep is None else np.asarray(keep)
    def tensor(a):
        return torch.as_tensor(a,dtype=torch.float32,device=dev)
    x,c=map(tensor,[ctx["x"],ctx["c"]])
    q=torch.as_tensor(Q,device=dev)
    y,w=map(tensor,labels(data,method,oracle_y))
    pairs=torch.as_tensor(data["pairs"],device=dev)
    order=plan(model,len(idx),method)
    xx,cc,yy,ww=x[idx],c[idx],y[idx],w[idx]
    torch.cuda.reset_peak_memory_stats()
    if method=="M0":
        net=fresh(x,c,model).eval()
        history=[]
        meta=dict(initialization=state_digest(net),updates=0,skipped=0,final_state=state_digest(net))
    elif method in ("M5","A","B","C","D"):
        net,meta,history=custom(xx,cc,q,yy,ww,model,method,order,pairs[idx])
    else:
        net,meta,history=fit(xx,cc,q,yy,ww,model,dict(H,epochs=1920//len(idx)))
    torch.cuda.synchronize()
    elapsed=time.time()-start
    if method!="M0":
        assert meta["schedule"]==pack(order) and meta["updates"]==160 and meta["skipped"]==0
    assert sum(t.numel() for t in net.parameters())==72736
    with torch.no_grad():
        vectors=embeddings(net,x,c)
        gap=predicted_gaps(vectors,q)
        valid=SL["val"]
        target=tensor(data["y"][valid,None])
        val=ranking_loss(gap[valid],target,torch.ones_like(target),.15).item()
    stats=dict(model=model,method=method,train_seconds=elapsed,validation_loss=val,
               peak_gpu_mb=torch.cuda.max_memory_allocated()/2**20,
               peak_rss_mb=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1024)
    if diagnose and method!="M0":
        stats.update(gradients(xx,cc,q,yy,ww,model,method,order[0],np.array(MECH)[idx],pairs[idx]))
    out=p.with_suffix(".npz")
    save(out,z=vectors.cpu().numpy(),loss=[row["loss"] for row in history],order=idx[order])
    checkpoint=p.with_suffix(".pt")
    torch.save(net.state_dict(),checkpoint)
    net.load_state_dict(torch.load(checkpoint,map_location=dev,weights_only=True))
    assert state_digest(net)==meta["final_state"]
    with torch.no_grad():
        assert torch.equal(vectors,embeddings(net,x,c))
    seal(receipt,[checkpoint,out],**stats,**meta)
