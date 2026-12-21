from .metrics import *

def cycle_weights(num,seed,reps=10000):
    ids=num//3
    count=ids.max()+1
    starts=np.random.default_rng(seed).integers(0,count,(reps,(count+1)//2))
    cycles=np.stack([starts,(starts+1)%count],axis=-1).reshape(reps,-1)[:,:count]
    weights=np.zeros((reps,count),float)
    np.add.at(weights,(np.arange(reps)[:,None],cycles),1)
    return weights
def contrast(x,name):
    if name=='interaction':return x['I']-x['G']-x['H']+x['A']
    a,b=name.split('-')
    return x[a]-x[b]

def boot(n,num,mask,dist,bank,block):
    # Collapse per-cycle sufficient sums, exactly rebuilding the U matrices.
    cycles=num//3
    weights=cycle_weights(num,C['seed_boot'])
    h=np.eye(weights.shape[1])[cycles].T
    q,a,b=[g.astype(float) for g in mask]
    counts=[weights@(h@g.T) for g in (q,a,b)]
    ok=(counts[0]>0).all(1)&(counts[1]>1).all(1)&(counts[2]>1).all(1)
    refs=[]
    for g,c in zip((a,b),counts[1:]):
        m=(g[:,None]*h[None]).reshape(-1,len(num))
        tensor=(m@dist@m.T).reshape(len(q),len(h),len(q),len(h)).transpose(0,2,1,3)
        w=weights[ok]
        pair=(w[:,:,None]*w[:,None,:]).reshape(len(w),len(h)**2)
        sums=(pair@tensor.reshape(len(q)**2,-1).T).reshape(len(w),len(q),len(q))
        refs.append(energy(sums,c[ok]))
    ref=(refs[0]+refs[1])/2
    names=C['primary']+C['secondary']
    use=[a for a in ARMS if a!='B']
    fields=np.stack([bank[a][:,960:].astype(float) for a in use])
    zz=fields.transpose(2,0,1,3).reshape(len(num),-1)
    total=(h[:,None]*q[None]).reshape(len(h)*len(q),-1)@zz
    total=total.reshape(len(h),-1)
    result=np.full((len(ok),len(names)),np.nan)
    ids=np.flatnonzero(ok)
    for pos in range(0,len(ids),128):
        take=ids[pos:pos+128]
        means=(weights[take]@total).reshape(len(take),len(q),len(use),5,32)
        means=(means/counts[0][take,:,None,None,None]).transpose(0,2,3,1,4)
        d=np.sum(means**2,-1)
        ds=np.sqrt(np.maximum(0,d[...,None]+d[...,None,:]-2*means@means.swapaxes(-2,-1)))
        vals=rga(ref[pos:pos+len(take),None,None],ds).mean(2)
        mapping=dict(zip(use,vals.T))
        result[take]=np.stack([contrast(mapping,k) for k in names],1)
    return result,weights

def geometry(n,tag,dev,smoke=False,base=None):
    base=base or root()/'G'/n/tag
    if (base/'complete.json').exists():
        verify(base/'complete.json')
        return
    data,ctx,d,bank=fit_bank(n,tag,base,dev,smoke)
    part='val' if smoke else 'test'
    start=time.perf_counter()
    quality=[]
    results=[]
    strata=[]
    pairs=[]
    jobfiles=[]
    designs=[('km',8)] if smoke or tag!='main' else [('km',8),('pc',8),('km',16)]
    for kind,block in designs:
        key=kind+str(block)
        row=dict(dataset=n,tag=tag,design=key,split=part)
        info,mask,dist,refs,num,s,param=geometry_arrays(data,part,kind,block)
        record=dict(states=s,parameters=param,num=num,ix=data[part+'8'],mask=mask)
        quality.append(dict(**row,**info))
        if tag=='main' and key=='km8':
            csv(base/'local.csv',local(n,data,part,bank))
            jobfiles.append(base/'local.csv')
        if refs is not None:
            main,A,B=refs
            record.update(mean=main,RefA=A,RefB=B,kernel=dist)
            means={}
            for arm,z in bank.items():
                matrices=[]
                for seed,mat in zip(SEEDS if arm in ARMS else [0],z):
                    p=pred_matrix(mat[960:],mask[0])
                    matrices.append(p)
                    values=metrics(main,p)
                    results.append(dict(**row,arm=arm,seed=seed,**values,refA=rga(A,p),refB=rga(B,p)))
                    for direction,(a,b) in enumerate([(A,B),(B,A)]):
                        for q,size,acc in margin_values(a,b,p):
                            strata.append(dict(**row,arm=arm,seed=seed,direction=direction,quartile=q+1,count=size,accuracy=acc))
                record[arm]=np.stack(matrices)
                means[arm]=np.mean(rga(main,record[arm]))
            if not smoke and tag=='main':
                if key=='km8':
                    csv(base/'budgets.csv',budgets(n,dist,mask,refs))
                    jobfiles.append(base/'budgets.csv')
                if kind=='km':
                    vals,w=boot(n,num,mask,dist,bank,block)
                    record.update(bootstrap=vals,weights=w)
                    for j,k in enumerate(C['primary']+C['secondary']):
                        obs=contrast(means,k)
                        x=vals[np.isfinite(vals[:,j]),j]
                        enough=(len(x)>=9000 and info['cycles']>=8)
                        confirm=enough and info['eligible'] and key=='km8' and k in C['primary']
                        lo,hi=np.quantile(x,[.025,.975]) if enough else (np.nan,np.nan)
                        prob=(1+(abs(x-obs)>=abs(obs)).sum())/(1+len(x)) if confirm else np.nan
                        pairs.append(dict(**row,contrast=k,estimate=obs,low=lo,high=hi,p=prob,confirm=confirm,valid=len(x)/10000,
                            reason=info['reason'] if enough else 'insufficient cycles or resamples'))
                else:
                    for k in C['primary']+C['secondary']:
                        pairs.append(dict(**row,contrast=k,estimate=contrast(means,k),confirm=False,reason='PCA sensitivity'))
            elif tag=='mid':
                for k in ['I-A','I-H','H-A']:
                    pairs.append(dict(**row,contrast=k,estimate=contrast(means,k),confirm=False,reason='channel sensitivity'))
        save(base/(key+'.npz'),**record)
        jobfiles.append(base/(key+'.npz'))
    for key,v in [('quality',quality),('scores',results),('margin',strata),('effects',pairs)]:
        if v:
            csv(base/(key+'.csv'),v)
            jobfiles.append(base/(key+'.csv'))
    seal(base/'complete.json',jobfiles,elapsed=time.perf_counter()-start,trained=sum(len(bank[a]) for a in bank if a in ARMS),
         dataset=n,tag=tag,split=part)

def replay(n,arm,data,original,new,base):
    info,mask,_,refs,*_=geometry_arrays(data,'test','km',8)
    def value(z):
        return float(rga(refs[0],pred_matrix(z,mask[0]))) if refs is not None else None
    seed=SEEDS[0]
    rec=lambda p:verify(p/arm/str(seed)/'done.json')
    old=rec(root()/'G'/n/'main')
    cur=rec(base)
    assert old['init']==cur['init'] and old['schedule']==cur['schedule']
    dump(base/(arm+'.json'),dict(dataset=n,arm=arm,original=value(original),rescaled=value(new),
        same_state=old['final']==cur['final'],weights_match=old['weights']==cur['weights'],
        max_distance=float(abs(pdist(original)-pdist(new)).max())))
