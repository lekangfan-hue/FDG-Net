"""Chronological FSV tasks. Preserve each prediction origin for paired inference."""
from .run import *
from experiments.fsv.forecast import forecasts,NAMES
from fdgnet.ucogl.statistics import holm_adjust
from experiments.fsv import forecast_data as source
source.REAL=FS/'real'
NEW=list('ABGHI')
METHODS=NEW+['Supervised','Teacher']

def teacher(name):
    path=source.REAL/name
    meta=verify(path/'teacher.json')
    assert digest(source.REAL/(name+'.csv'))==meta['file_sha256']
    assert all(end<start for end,start,_,_ in meta['folds'])
    data=read(path/'samples.npz')
    windows,_,_,parts,info=source.get_series(name)
    assert info['folds']==meta['folds'] and info['splits']==meta['splits']
    np.testing.assert_array_equal(data['index'],np.concatenate(parts))
    x=windows[data['index'],:8]
    np.testing.assert_array_equal(x.astype('f'),data['x'])
    raw=x*np.array(meta['std'])+np.array(meta['mean'])
    return data,raw,meta

def location(name,seed,arm):
    if arm in NEW:
        return RAW/'real'/name/str(seed)/arm/'complete.json'
    return source.REAL/name/f'{arm}_{seed}.json'

def run_real(seed):
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    assert seed in PLAN['real']['seeds']
    for name in NAMES:
        data,raw,meta=teacher(name)
        x=data['x']
        c=np.zeros((len(x),4),'f')
        h,_,mu,sd=channels(raw,x,960)
        ctx={k:v[:960].reshape(120,8,*v.shape[1:]) for k,v in zip(['x','c','stats'],[x,c,h])}
        for arm in NEW:
            receipt=location(name,seed,arm)
            if receipt.exists():
                verify(receipt)
                continue
            base=receipt.parent
            order=plan(seed,120,'M2')
            net,z,history,rec=fit(arm,seed,ctx,data,order,torch.device('cpu'))
            with torch.no_grad():
                t=time.perf_counter()
                z=net(torch.tensor(x),torch.tensor(c),torch.tensor(h,dtype=torch.float32)).numpy()
                latency=1e6*(time.perf_counter()-t)/len(x)
            assert np.isfinite(z).all()
            tables=[]
            for split,task,ix,us,metrics in forecasts(data,z,None,arm):
                tables.append(pd.DataFrame(dict(dataset=name,seed=seed,method=arm,split=split,task=task,
                    origin=data['index'][ix]+8,encoder_us=latency,query_us=us,**metrics)))
            out=base/'outputs.npz'
            save(out,z=z,loss=history,mean=mu,std=sd,order=order)
            write_csv(base/'tmp.csv',pd.concat(tables))
            os.replace(base/'tmp.csv',base/'complete.csv')
            torch.save(net.state_dict(),base/'tmp.pt')
            os.replace(base/'tmp.pt',base/'model.pt')
            seal(receipt,[out,base/'complete.csv',base/'model.pt'],dataset=name,**rec)
            print(name,seed,arm,flush=True)

def summarize():
    frames=[]
    costs=[]
    inherited=[]
    for name in NAMES:
        _,_,meta=teacher(name)
        inherited.append(meta)
        for arm in METHODS:
            for model in PLAN['real']['seeds'][:1 if arm=='Teacher' else 5]:
                loc=location(name,model,arm)
                rec=verify(loc)
                if arm not in NEW:
                    inherited.append(rec)
                vals={k:v for k,v in rec.items() if k!='files'}
                vals.update(model=model,arm=arm,reused=arm not in NEW)
                costs.append(vals)
                frame=pd.read_csv(loc.with_suffix('.csv'))
                assert len(frame)==sum(meta['splits'][2:])*(3 if arm=='Supervised' else 2)
                part=frame.groupby(['split','task']).origin
                assert (part.diff().dropna()>=8).all()
                frame['period']=part.transform(lambda a:np.floor(30*np.arange(len(a))/len(a)).astype(int))
                frames.append(frame)
    write_json(OUT/'real_sources.json',inherited)
    write_csv(OUT/'real_cost.csv',pd.DataFrame(costs))
    d=pd.concat(frames,ignore_index=True)
    d.to_csv(OUT/'downstream_origins.csv.gz',index=False,compression={'method':'gzip','mtime':0})
    keys=['dataset','split','task','method']
    metrics=['es','es_biased','crps','crps_biased','mae','mse','coverage','width','encoder_us','query_us']
    group=d.groupby(keys+['period','origin'])
    assert not d.duplicated(keys+['origin','seed']).any()
    assert (group.size().reset_index(name='n').eval("n==5 or method=='Teacher'")).all()
    paired=group[metrics].mean().reset_index()
    assert paired.query("task!='direct'").groupby(['dataset','split','task','origin']).size().eq(7).all()
    block=paired.groupby(keys+['period'])[metrics].mean().reset_index()
    write_csv(OUT/'downstream_blocks.csv',block)
    order=np.random.default_rng(126306).integers(0,30,(10000,10,1))
    idx=((order+np.arange(3))%30).reshape(10000,30)
    summary=[]
    effects=[]
    for key,g in block.groupby(keys):
        assert list(g.period)==list(range(30))
        lo,hi=np.quantile(g.es.to_numpy()[idx].mean(1),[.025,.975])
        summary.append(dict(**dict(zip(keys,key)),**g[metrics].mean().to_dict(),low=lo,high=hi))
    write_csv(OUT/'downstream_results.csv',pd.DataFrame(summary))
    test=block.query("split=='test' and task!='direct'")
    for (name,task),g in test.groupby(['dataset','task']):
        wide=g.pivot(index='period',columns='method',values='es')
        assert wide.shape==(30,7) and not wide.isna().any().any()
        for method in ['A','B','G','H','Supervised']:
            x=(wide[method]-wide.I).to_numpy()
            boot=x[idx].mean(1)
            low,high=np.quantile(boot,[.025,.975])
            p=(1+np.sum(abs(boot-x.mean())>=abs(x.mean())))/10001
            effects.append(dict(dataset=name,task=task,control=method,mean=x.mean(),low=low,high=high,
                                dz=x.mean()/x.std(ddof=1),positive=(x>0).sum(),periods=30,p=p))
    res=pd.DataFrame(effects)
    assert len(res)==30
    res['holm']=holm_adjust(res.p)
    res['supported']=(res.low>0)&(res.holm<.05)
    write_csv(OUT/'downstream_statistics.csv',res)

if __name__=='__main__':
    if len(sys.argv)>1:
        run_real(int(sys.argv[1]))
    else:
        summarize()
