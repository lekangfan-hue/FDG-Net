from .audit import *
from .engine import *
from experiments.fsv.train import one
from experiments.matc.common import load as legacy
from experiments.matc.train import solve
from experiments.matc import train as archive

def main():
    dev=device()
    s=1501
    ctx,d,r=legacy(s)
    temp=RAW/'smoke'
    d0=FS/'1501/A32_32'
    for arm in ('M8','A'):
        one(temp/'fs',ctx,d,arm,126001,dev,diagnose=False)
        a=verify(temp/'fs'/f'{arm}_126001.json')
        b=verify(d0/f'{arm}_126001.json')
        assert a['final_state']==b['final_state']
    print('FSV original states matched')
    archive.work=lambda s:temp
    solve(s,126001,'U',ctx,d['y'][:120],d['w'][:120],dev,1)
    assert verify(temp/'fit/U1_126001.json')['final_state']==verify(MAT/'1501/fit/U1_126001.json')['final_state']
    print('MATC single U matched')
    ctx['stats'],ctx['placebo'],_,_=channels(ctx['raw_x'],ctx['x'],120)
    for n in [5,4]:
        order=schedule(126001,n)
        for arm in (ARMS if n==5 else list('AGHI')):
            first=fit(arm,126001,ctx,d,order,dev)
            print(n,arm,first[-1]['parameters'],round(first[-1]['train_seconds'],3),flush=True)
            if arm in ('G','I'):
                rec=first[-1]
                other=fit(arm,126001,ctx,d,order,dev)
                assert rec['final_state']==other[-1]['final_state']
                if n==5:
                    alt=fit(arm,126001,ctx,d,order,dev,'S3')
                    assert rec['final_state']==alt[-1]['final_state']
    print('SMOKE PASS')
if __name__=='__main__':
    main()
