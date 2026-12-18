"""Fixed inputs, independent nested samples, disjoint evaluation oracle."""
from scipy.special import erf
from experiments.v2_3_finite_sample_geometry.estimation import historical_likelihoods,fit_weights,future_clouds
from experiments.v2_3_finite_sample_geometry.oracle import _mc_unbiased_squared
from experiments.rag_net_v1.evaluate import make_targets
from fdgnet.rag_net.estimators import estimate
from fdgnet.rag_net.variance_attribution import components
from .base import *


def context(s,panels,dev):
    folder=path(s)
    if (folder/"context.json").exists():
        verify(folder/"context.json")
        return read(folder/"context.npz")
    x,c=raw_features(panels)
    norm=np.concatenate([p.draw(i,OLD["normalization_draws"],"normalization")
                         for p in panels[:120] for i in range(8)])
    scale=norm.reshape(-1,4).std(0).clip(1e-5)
    info=dict(x_mean=x[:120].mean((0,1,2)),x_std=x[:120].std((0,1,2)).clip(1e-5),
              c_mean=c[:120].mean((0,1)),c_std=c[:120].std((0,1)).clip(1e-5))
    xx,cc=normalize(x,c,info)
    ctx=dict(x=xx,c=cc,raw_x=x,raw_c=c,scale=scale,keys=np.array([p.key for p in panels]),**info)
    save(folder/"context.npz",**ctx)
    seal(folder/"context.json",[folder/"context.npz"],scale_draws=len(norm),seed=s)
    return ctx


def oracle(s,panels,ctx,dev):
    folder=path(s)
    if (folder/"oracle.json").exists():
        verify(folder/"oracle.json")
        return
    start=time.time()
    banks_scaled=[replace(p,scales=ctx["scale"]) for p in panels]
    refs,checks=make_targets(banks_scaled,dev)
    # Additional independent low-budget draws check convergence against selected high-precision values.
    for i,(p,check) in enumerate(zip(banks_scaled,checks)):
        if i>=125 and p.key[0] in F[2:]:
            small=np.sqrt(np.maximum(0,_mc_unbiased_squared(p,1024,dev)))
            high=refs['reference_streams'][i]
            check.update(low_disagreement=float(np.abs(small[0]-small[1]).mean()),
                         high_disagreement=float(np.abs(high[0]-high[1]).mean()))
    save(folder/"oracle.npz",**refs)
    seal(folder/"oracle.json",[folder/"oracle.npz"],checks=checks,seconds=time.time()-start)
    assert refs['reference_passed'][125:].all(),s


def pool(p,world,m,r,dev):
    # The target panel is never regenerated. Only the simulation stream key changes.
    if world!="A" or (m,r)!=(32,32):
        p=replace(p,key=(*p.key,"FSV",world,m,r))
    fit=fit_weights(historical_likelihoods(p,m,B),CFG["em"])
    assert fit.converged.all(),(p.key,fit.final_change.max())
    clouds=future_clouds(p,fit.weights,C,r)
    v,u=estimate(clouds,p.scales,dev)
    return v,u,fit.iterations,fit.final_change


def summaries(v,u,seed):
    g=margins(u,J,K)
    stat=components(g)
    mean,var=stat['mean'],stat['mean_variance']
    se=np.sqrt(var)
    y=np.sign(mean)
    pair=u.mean(1).var(0,ddof=1)/B
    naive=pair[J]+pair[K]
    votes=np.sign(g).mean((0,1))
    # Whole historical blocks, including all C coupled futures and common anchors.
    counts=np.random.default_rng(seed).multinomial(B,np.ones(B)/B,P["bootstrap_vote"])
    stability=np.abs(np.sign(counts@g.mean(1)).mean(0))
    z=np.divide(np.abs(mean),se,out=np.zeros_like(mean),where=se>1e-14)
    rel=np.where(se>1e-14,erf(z/np.sqrt(2)),1.)
    return dict(y=y,variance=var,naive=naive,z=z,rel=rel,boot=stability,votes=votes,
                vy=np.sign(margins(v,J,K).mean(1).mean(0)),pairs=u.mean(1).mean(0),
                mean=mean,history=stat["h"],future=stat["f"])


def teach(s,panels,ctx,dev,world="A",m=32,r=32):
    tag=f"{world}{m}_{r}"
    folder=path(s)
    receipt=folder/(tag+".json")
    if receipt.exists():
        verify(receipt)
        return
    start=time.time()
    rows=[]
    for i,bank in enumerate(panels):
        p=replace(bank,scales=ctx["scale"])
        v,u,it,residual=pool(p,world,m,r,dev)
        t=time.time()
        item=summaries(v,u,stream_seed("bootstrap",s,world,m,r,i))
        rows.append(dict(**item,U=u,V=v,iterations=it,residual=residual,score_time=time.time()-t))
    data={k:np.stack([x[k] for x in rows]) for k in rows[0]}
    cv=np.median(data["variance"][:120])
    assert cv>0
    data.update(cv=cv,w=np.where(data["y"]!=0,cv/(cv+data["variance"]),0.))
    save(folder/(tag+".npz"),**data)
    seal(receipt,[folder/(tag+".npz")],s=s,world=world,M=m,R=r,panels=len(rows),
         samples=len(rows)*8*B*C*r,history_windows=len(rows)*8*B*m,train_draws=120*8*B*C*r,
         wall=time.time()-start,score_seconds=float(data['score_time'].sum()),
         em_max=int(data['iterations'].max()),em_residual=float(data["residual"].max()),
         rss_mb=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1024,
         gpu_mb=torch.cuda.max_memory_allocated()/2**20)
