from .protocol import *
import argparse
def main():
    p=argparse.ArgumentParser()
    p.add_argument('stage',choices=['audit','smoke','freeze','geometry','scale','forecast','summarize','check'])
    p.add_argument('--config',default='configs/rev9.yaml')
    p.add_argument('--datasets',nargs='+',choices=NAMES)
    for flag in ['all','strict','resume','validation-only']:p.add_argument('--'+flag,action='store_true')
    args=p.parse_args()
    assert Path(args.config).resolve()==CFG
    s=args.stage
    if s=='audit':return audit()
    if s=='freeze':return freeze()
    if s=='smoke':
        from .geometry import geometry
        from .forecast import validate
        assert args.validation_only
        dev=env()
        for n in args.datasets:
            geometry(n,'main',dev,True,O/'smoke'/n/'main')
            validate(n,dev)
            print(n,'validation only passed',flush=True)
        dump(O/'smoke/OK.json',dict(validation_only=True,datasets=args.datasets))
        return
    guard()
    if s in ['geometry','scale']:
        from .geometry import geometry,scale_audit
        dev=env()
        failures=[]
        for n in args.datasets or NAMES:
            try:
                if s=='geometry':
                    geometry(n,'main',dev)
                    if n in C['channels_sensitivity']:geometry(n,'mid',dev)
                else:scale_audit(n,dev)
                print(n,s,'complete',time.strftime('%T'),flush=True)
            except Exception:
                traceback.print_exc()
                failures.append(n)
        if failures:raise RuntimeError(failures)
    if s=='forecast':
        from .forecast import launch
        launch()
    if s in ['summarize','check']:
        from .report import summarize,check
        if s=='summarize':summarize()
        else:check(args.strict)
if __name__=='__main__':main()
