"""Execute the frozen schedule. No test labels enter fitting or method choice."""
import sys
from .audit import *
from .engine import *
from .stats import PLAN

def context(s,f=None):
    b=folder(s)
    ctx=read(b/'context.npz')
    n=120
    if f is not None:
        pool=read(b/f/'pool.npz')
        keep,test=pool['keep'],pool['test']
        assert len(keep)==96 and (np.array(MECH)[keep]!=f).all()
        assert (np.array(MECH)[test]==f).all()
        n=len(keep)
        ix=np.r_[keep,test]
        ctx={k:ctx[k][ix] for k in ('raw_x','raw_c')}
        for k,axes in [('x',(0,1,2)),('c',(0,1))]:
            z=ctx['raw_'+k]
            ctx[k]=(z-z[:n].mean(axes))/z[:n].std(axes).clip(1e-5)
    ctx['stats'],ctx['placebo'],ctx['psi_mean'],ctx['psi_std']=channels(ctx['raw_x'],ctx['x'],n)
    return ctx

def pool(s,key):
    if key in F:
        return read(folder(s)/key/'pool.npz')
    return read(folder(s)/('center.npz' if key=='center' else key+'.npz'))

def tasks(s):
    for arm in ARMS:
        yield 'center',arm,'S0'
    for arm in ('B','E','G','I'):
        if arm in 'BE' or s in PLAN['replay']:
            for scale in PLAN['interventions']:
                yield 'center',arm,scale
    for key in [*F,*[f'A{m}_{r}' for m,r in PLAN['corners']]]:
        for arm in PLAN['four']:
            yield key,arm,'S0'

def dest(s,m,key,arm,scale):
    return folder(s)/'trained'/str(m)/key/scale/arm

def run(s,dev):
    b=folder(s)
    for name in ['context','center',*[f'A{m}_{r}' for m,r in PLAN['corners']]]:
        for _ in range(1200):
            if (b/(name+'.json')).is_file():
                break
            time.sleep(3)
        verify(b/(name+'.json'))
    mainctx=context(s)
    prev=None
    for key,arm,scale in tasks(s):
        if prev!=key:
            prev=key
            ctx=context(s,key) if key in F else mainctx
            data=pool(s,key)
            save(b/'normalized'/f'{key}.npz',mean=ctx['psi_mean'],std=ctx['psi_std'])
            print(s,key,time.strftime('%T'),flush=True)
        for seed in PLAN['models']:
            order=schedule(seed,4 if key in F else 5)
            checkpoint(dest(s,seed,key,arm,scale),arm,seed,ctx,data,order,dev,scale)
    print(s,'training complete',time.strftime('%T'),flush=True)

if __name__=='__main__':
    dev=device()
    assert PLAN['core']==ARMS and PLAN['encoder']==H['encoder'] and PLAN['optimizer']==H['optimizer']
    for s in sys.argv[1:]:
        run(int(s),dev)
