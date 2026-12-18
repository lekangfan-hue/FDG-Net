"""Rebuild prior metrics from archived predictions, without refitting."""
import json
from pathlib import Path
import numpy as np
import pandas as pd
from experiments.rag_net_v1.common import ROOT, digest,write_csv
from experiments.rag_net_variance_attribution.crosscheck import exact_probability
from fdgnet.ucogl.statistics import holm_adjust

def main():
    rows = []
    for version,work,folder in [('V1.1','rag-net-v1.1','V1.1/u_variance_attribution'),
                                 ('P6','phase6','Phase6/hierarchical_attribution')]:
        loc=Path("outputs/RAG-Net")/folder
        source=ROOT.parent/("FDG-Net-"+work)/loc
        effects=pd.read_csv(loc/"effects.csv")
        results=[]
        for base in sorted((source/"replicates").glob("*/")):
            rec=json.loads((base/"run.json").read_text())
            for name in ["embeddings.npz","reference.npz","train.npz"]:
                assert digest(base/name)==rec["files"][name]
            with np.load(base/"reference.npz") as ref,np.load(base/"embeddings.npz") as z:
                i,j,k=ref['triplets']
                truth=np.sign(ref['oracle_gap'])
                for key in z:
                    x=z[key].astype(float)
                    gap=np.linalg.norm(x[:,i]-x[:,k],axis=-1)-np.linalg.norm(x[:,i]-x[:,j],axis=-1)
                    results.append([rec['seed'],key.rsplit('_',1)[0],int((1+np.sign(gap)*truth).sum())])
        frame=pd.DataFrame(results,columns=['seed','method','count']).pivot_table(index='seed',columns='method',values='count',aggfunc='sum')
        assert frame.shape[0]==30
        verified=[]
        for row in effects.itertuples():
            delta=(frame[row.method]-frame[row.control]).values
            p=exact_probability(delta)
            assert np.isclose(delta.mean()/13440,row.mean,rtol=0,atol=1e-14)
            assert (delta>0).sum()==row.positive
            verified.append(dict(archive=version,method=row.method,control=row.control,
                                 pp=delta.mean()/134.4,wins=int((delta>0).sum()),p=p))
        adj=holm_adjust([v['p'] for v in verified])
        np.testing.assert_allclose(adj,effects.p_holm,atol=1e-14)
        rows.extend(dict(**v,holm=h) for v,h in zip(verified,adj))
    df=pd.DataFrame(rows)
    write_csv(ROOT/"results/fsv/manifests/historical_recheck.csv",df)
    print(df.to_string(index=False))

if __name__=="__main__":
    main()
