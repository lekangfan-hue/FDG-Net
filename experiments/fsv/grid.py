"""Nested R prefixes with a per-M simulation cache. Only the center cell comes from FSV-2."""
from .teacher import *
from .run import execute


def make_grid(s,dev,m):
    b=path(s)
    rs=[r for r in P["grid"] if (m,r)!=(32,32)]
    if all((b/f"A{m}_{r}.json").exists() for r in rs):
        for r in rs:
            verify(b/f"A{m}_{r}.json")
        return
    panels=banks(s)
    ctx=read(b/"context.npz")
    started=time.time()
    rows={r:[] for r in rs}
    torch.cuda.reset_peak_memory_stats()
    for i,p in enumerate(panels):
        bank=replace(p,key=(*p.key,"FSV-grid",m),scales=ctx["scale"])
        fit=fit_weights(historical_likelihoods(bank,m,B),CFG["em"])
        assert fit.converged.all(),(bank.key,fit.final_change.max())
        samples=future_clouds(bank,fit.weights,C,128)
        for r in rs:
            t=time.time()
            v,u=estimate(samples[:,:,:,:r],bank.scales,dev)
            t1=time.time()
            item=summaries(v,u,stream_seed("bootstrap",s,"grid",m,r,i))
            rows[r].append(dict(**item,U=u,V=v,iterations=fit.iterations,residual=fit.final_change,
                                score_time=time.time()-t1,energy_time=t1-t))
    seconds=time.time()-started
    for r in rs:
        name=f"A{m}_{r}"
        if (b/(name+".json")).exists():
            verify(b/(name+".json"))
            continue
        data={k:np.stack([v[k] for v in rows[r]]) for k in rows[r][0]}
        cv=np.median(data["variance"][:120])
        data.update(cv=cv,w=(data["y"]!=0)*cv/(cv+data["variance"]))
        dest=b/(name+".npz")
        save(dest,**data)
        seal(b/(name+".json"),[dest],s=s,world="grid",M=m,R=r,panels=145,
             samples=145*8*B*C*r,history_windows=145*8*B*m,train_draws=120*8*B*C*r,
             shared_draws=145*8*B*C*128,shared_seconds=seconds,
             score_seconds=float(data['score_time'].sum()),energy_seconds=float(data["energy_time"].sum()),
             em_max=int(data['iterations'].max()),em_residual=float(data["residual"].max()),
             rss_mb=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1024,
             gpu_mb=torch.cuda.max_memory_allocated()/2**20)
    print("Grid ready",s,m,round(seconds,1),flush=True)


def main():
    import sys
    dev=device()
    for raw in sys.argv[1:]:
        s=int(raw)
        for m in P["grid"]:
            make_grid(s,dev,m)
            for r in P["grid"]:
                if (m,r)!=(32,32):
                    execute(s,f"{m}_{r}",dev)
        execute(s,"lomo",dev)

if __name__=="__main__":
    main()
