"""Resumable seed-level runs. References never enter an ordinary training call."""
import argparse
from .teacher import *
from .train import one

def execute(s,stage,dev):
    folder=path(s)
    def ordinary(tag,methods,diagnose=False):
        verify(folder/(tag+".json"))
        data=read(folder/(tag+".npz"))
        for model in P["models"]:
            for method in methods:
                one(folder/tag,ctx,data,method,model,dev,diagnose=diagnose)
    if stage=="risk":
        panels=banks(s)
        ctx=context(s,panels,dev)
        teach(s,panels,ctx,dev)
        oracle(s,panels,ctx,dev)
    else:
        verify(folder/"context.json")
        ctx=read(folder/"context.npz")
        if stage=="main":
            tag="A32_32"
            ordinary(tag,[f"M{i}" for i in range(9)]+list("ABCD"),True)
            data=read(folder/(tag+".npz"))
            ref=read(folder/"oracle.npz")
            assert ref["reference_passed"][:120].all()
            y=np.zeros_like(data["y"])
            y[:120]=np.sign(ref["oracle_gap"][:120])
            for model in P["models"]:
                one(folder/tag,ctx,data,"M9",model,dev,oracle_y=y)
        elif stage in ("B","C"):
            teach(s,banks(s),ctx,dev,stage)
            ordinary(stage+"32_32",P["four"])
        elif stage=="lomo":
            from .transfer import transfer
            transfer(s,ctx,dev)
        else:
            m,r=map(int,stage.split("_"))
            assert (m,r)!=(32,32) and m in P["grid"] and r in P["grid"]
            teach(s,banks(s),ctx,dev,"A",m,r)
            ordinary("A"+stage,P["four"])
    print(s,stage,"complete",time.strftime("%T"),flush=True)


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("stages")
    parser.add_argument("--seeds",type=int,nargs="+",default=list(SEEDS))
    args=parser.parse_args()
    dev=device()
    for s in args.seeds:
        for stage in args.stages.split(","):
            execute(s,stage,dev)

if __name__=="__main__":
    main()
