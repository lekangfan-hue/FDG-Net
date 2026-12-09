"""Ordered phase driver for the frozen V2.3.2 experiment."""
import argparse
import json

import torch

from .common import OUT, guard


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("phase",choices=("audit","reproduce","smoke","reconstruct","decomposition","bounds","tails","analysis","figures"))
    parser.add_argument("--device",default="cuda:0")
    parser.add_argument("--worker",type=int,default=0)
    parser.add_argument("--workers",type=int,default=1)
    parser.add_argument("--finalize",action="store_true")
    a=parser.parse_args()
    guard()
    if not 0<=a.worker<a.workers:
        parser.error("worker must be within the sharding range")
    previous=OUT/"phases"/f"{a.phase}.json"
    if previous.is_file() and json.loads(previous.read_text())["completed"]:
        print(f"Reusing completed phase {a.phase}.",flush=True)
        return
    if a.phase=="audit":
        from .archive_loader import audit
        audit()
    elif a.phase=="reproduce":
        from .reference_loader import reproduce
        reproduce()
    elif a.phase in ("smoke","reconstruct"):
        from .trajectory_reconstruction import finalize,reconstruct,smoke
        if a.phase=="smoke":
            smoke(torch.device(a.device))
        elif a.finalize:
            finalize()
        else:
            reconstruct(torch.device(a.device),a.worker,a.workers)
    else:
        from . import analysis,figures
        getattr(figures if a.phase=="figures" else analysis,a.phase)()


if __name__=="__main__":
    main()
