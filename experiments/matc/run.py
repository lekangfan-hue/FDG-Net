import sys
from .scale import *

def main():
    task=sys.argv[1]
    dev=device()
    for arg in sys.argv[2:]:
        s=int(arg)
        print(s,task,'start',time.strftime('%T'),flush=True)
        if task=='prepare':
            prepare(s,dev)
            x,d,r=load(s)
            audit(s,d,r)
        elif task=='scale':
            x,d,r=load(s)
            fit_scale(s,x,d,dev)
        elif task in ['diagnosis','confirm']:
            from .train import study
            x,d,r=load(s)
            if task=='confirm':
                assert s in NEW
                fit_scale(s,x,d,dev)
            study(s,x,d,r,dev)
        else:
            raise ValueError(task)
        print(s,task,'done',time.strftime('%T'),flush=True)
if __name__=='__main__':
    main()
