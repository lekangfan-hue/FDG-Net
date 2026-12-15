"""Read only the V1.1 training arrays. No test metrics or model outputs."""
import json
from pathlib import Path
import numpy as np
import pandas as pd
from experiments.rag_net_v1.common import ROOT, digest, write_csv
from fdgnet.rag_net.hierarchical_attribution import (
    LEVELS, COMPONENTS, hierarchical_shuffle, decompose, validate)
from fdgnet.rag_net.variance_attribution import statistics
from .design import DEST, PLAN


def main():
    rows, means = [], []
    old = ROOT.parent/"FDG-Net-rag-net-v1.1"/"outputs/RAG-Net/V1.1/u_variance_attribution/replicates"
    for seed in range(1301,1331):
        path = old/str(seed)/"train.npz"
        if not path.exists():
            print("Missing", path)
            continue
        assert digest(path)==json.loads((path.parent/"run.json").read_text())["train_sha"]
        with np.load(path) as data:
            w = data["U-Variance"][:,0]
            valid = data["labels"][:,0]!=0
            ids = data["keys"][:,0,None], data["keys"][:,2,None], data["triples"][0]
        ss, groups = decompose(w,valid,ids)
        rows.append(dict(seed=seed,level="native",**ss,**statistics(w.ravel())))
        for key,(n,value) in groups.items():
            means.append(dict(seed=seed,level=COMPONENTS[len(key)-1],group="/".join(map(str,key)),
                              n=n,mean=value))
        for level in LEVELS:
            x, index, _ = hierarchical_shuffle(w,valid,*ids,level,(PLAN["shuffle_seed"],seed))
            check = validate(w,x,index,valid,ids,level)
            rows.append(dict(seed=seed,level=level,**decompose(x,valid,ids)[0],**check,
                             **statistics(x.ravel())))
    write_csv(DEST/"exploratory_v11.csv",pd.DataFrame(rows))
    write_csv(DEST/"exploratory_v11_means.csv",pd.DataFrame(means))
    print(len(rows),len(means))


if __name__=="__main__":
    main()
