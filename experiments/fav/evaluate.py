"""Rebuild every score from archived test embeddings. Never called by fitting."""
from .run import *
from experiments.fsv.evaluate import ranking,spread,_corr
from .stats import collapse
BINS=['near','small','medium','large']
METRICS=['accuracy','spearman','stable_acc','near','effective_rank','dist_var','teacher']
GRID=['center',*[f'A{m}_{r}' for m,r in PLAN['corners']]]

def evaluate(s):
    costs=[]
    scores=[]
    margins=[]
    traces=[]
    construction=[]
    b=folder(s)
    ref=read(b/'oracle.npz')
    assert ref['reference_passed'].all()
    for key in ['context','oracle',*GRID]:
        rec=verify(b/(key+'.json'))
        rec.pop('files')
        rec.pop('checks',None)
        rec.pop('seed',None)
        construction.append(dict(seed=s,key=key,**rec))
    last=None
    for key,arm,scale in tasks(s):
        central=key=='center'
        transfer=key in F
        if key!=last:
            last=key
            r=read(b/key/'ref.npz') if transfer else ref
            assert r['reference_passed'].all()
            truth=np.sign(r['oracle_gap'])
            assert (truth!=0).all()
            if not transfer:
                finite=pool(s,key)['y']
                teacher=score_sign(truth,finite)
        for model in PLAN['models']:
            loc=dest(s,model,key,arm,scale)
            rec=verify(loc/'complete.json')
            rec.pop('files')
            assert rec['arm']==arm and rec['model']==model and rec['updates']==160
            out=read(loc/'outputs.npz')
            assert np.array_equal(out['order'],schedule(model,4 if transfer else 5))
            assert pack(out['order'])==rec['schedule']
            costs.append(dict(seed=s,key=key,**rec))
            if scale!='S0':
                original=loc.parent.parent/'S0'/arm
                meta=verify(original/'complete.json')
                base=read(original/'outputs.npz')
                assert rec['initialization']==meta['initialization'] and rec['schedule']==meta['schedule']
                traces.append(dict(seed=s,model=model,arm=arm,scale=scale,same_state=meta['final_state']==rec['final_state'],
                    loss_path_max=np.abs(base['loss']-out['loss']).max(),z_max=np.abs(base['z']-out['z']).max()))
            detailed=central and scale=='S0'
            z=out['z'][-4:] if transfer else out['z']
            ix=np.arange(len(z)) if detailed or transfer else np.arange(125,145)
            z=z[ix]
            d,pred=ranking(z)
            a=score_sign(truth[ix],pred)
            assert np.isfinite(a).all()
            er,var=spread(z,d)
            bins=r['bins'][ix]
            stable=r['stable'][ix].astype(bool)
            values=dict(accuracy=a.mean(1),spearman=_corr(d,r['reference_distance'][ix]),
                 stable_acc=(a*stable).sum(1)/stable.sum(1),near=(a*(bins==0)).sum(1)/(bins==0).sum(1),
                 effective_rank=er,dist_var=var)
            assert all(np.isfinite(v).all() for v in values.values())
            if not transfer:
                values['teacher']=teacher[ix].mean(1)
            for split in (SL if detailed else ['test']):
                for mech in ([key] if transfer else F):
                    chosen=np.ones(4,bool) if transfer else (np.array(MECH)[ix]==mech)&np.isin(ix,np.arange(145)[SL[split]])
                    assert chosen.sum()==dict(test=4,train=24,val=1)[split]
                    scores.append(dict(seed=s,model=model,key=key,arm=arm,scale=scale,split=split,mechanism=mech,
                        **{k:float(v[chosen].mean()) for k,v in values.items()}))
            if detailed and arm in PLAN['four']:
                for i,label in enumerate(BINS+['all']):
                    group=(bins==i) if i<4 else np.ones_like(stable)
                    for mask,take in [('full',group),('stable',group&stable),('unstable',group&~stable)]:
                        sel=take[125:]
                        n=int(sel.sum())
                        avg=lambda x:float(x[125:][sel].mean()) if n else np.nan
                        margins.append(dict(seed=s,model=model,arm=arm,margin=label,mask=mask,count=n,
                            accuracy=avg(a),teacher=avg(teacher)))
    return costs,scores,margins,traces,construction

def main():
    allrows=[[] for _ in range(5)]
    for s in SEEDS:
        key,arm,scale=list(tasks(s))[-1]
        for _ in range(1200):
            if (dest(s,126002,key,arm,scale)/'complete.json').exists():
                break
            time.sleep(3)
        for dst,part in zip(allrows,evaluate(s)):
            dst.extend(part)
        print(s,'evaluated',flush=True)
    cost,scores,margin,trace,prep=map(pd.DataFrame,allrows)
    assert len(cost)==3480 and len(trace)==420
    assert cost.groupby(['seed','key','model']).schedule.nunique().max()==1
    assert cost.groupby(['model',cost.arm.map(kind)]).initialization.nunique().max()==1
    for key,data in zip(['fit_cost','scores','margin_raw','trajectory','construction'],[cost,scores,margin,trace,prep]):
        write_csv(OUT/(key+'.csv'),data)
    mech=collapse(scores,['key','arm','scale','split','mechanism'],METRICS)
    write_csv(OUT/'mechanism_results.csv',mech)
    write_csv(OUT/'margin_stratified_results.csv',collapse(margin,['arm','margin','mask'],['accuracy','teacher','count']))

if __name__=='__main__':
    main()
