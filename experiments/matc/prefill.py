"""Use spare device capacity only for the first initialization of future shards."""
import sys
from . import train

def main(s):
    assert s in (1523,1525,1527,1529)
    dev=train.device()
    train.PLAN={**train.PLAN,'models':[126001]}
    original=train.solve
    def run(*args,**kwargs):
        # Keep a whole initialization of separation from the primary queue.
        if (train.work(s-10)/'fit'/'G11_126001.json').exists():
            print('yield to primary queue',s,flush=True)
            raise SystemExit(0)
        return original(*args,**kwargs)
    train.solve=run
    train.study(s,*train.load(s),dev)
if __name__=='__main__':
    main(int(sys.argv[1]))
