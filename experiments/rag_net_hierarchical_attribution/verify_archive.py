"""Read-only audit of the published hashes, scales and batch shares."""
import json
import numpy as np
import pandas as pd

from experiments.rag_net_v1.common import OLD,digest
from fdgnet.rag_net.hierarchical_attribution import METHODS
from .design import PLAN, DEST, SOURCE, PILOT, SEEDS, split
from .verify_run import verify_receipt


def main():
    if not __debug__:
        raise RuntimeError("Enable assertions")
    m = json.loads((DEST/"manifest.json").read_text())
    result = json.loads((DEST/"crosscheck.json").read_text())
    assert m["completed"] and result["verified"]
    assert result["manifest_sha256"]==digest(DEST/"manifest.json")
    for folder,key,suffix in ((SOURCE,"analysis_sources",""),(DEST,"preflight",""),
                              (DEST,"tables",".csv"),(DEST/"figures","figures","")):
        for name,sha in m[key].items():
            assert digest(folder/(name+suffix))==sha
    keys = ["data_replication","model_seed","method","step"]
    def read(name):
        table = pd.read_csv(DEST/("batch_"+name+".csv")).set_index(keys).sort_index()
        assert table.index.is_unique and len(table)==57600
        return table
    panels,mechs,stats = map(read,("panel_shares","mechanism_shares","weight_statistics"))
    for seed in [PILOT,*SEEDS]:
        pilot = seed==PILOT
        base = DEST/("pilot" if pilot else "replicates")/str(seed)
        expected = m["pilot_receipt"] if pilot else m["receipts"][str(seed)]
        assert digest(base/"run.json")==expected
        rec,_ = verify_receipt(base)
        assert pilot or rec["commit"]==m["training_commit"]
        train,_,_ = split(seed)
        draws = np.concatenate([p.draw(i,OLD["normalization_draws"],"normalization")
                                for p in train for i in range(8)])
        with np.load(base/"train.npz") as archive:
            np.testing.assert_array_equal(archive["scales"],draws.reshape(-1,4).std(0).clip(1e-5))
            if pilot:
                continue
            membership = np.array([archive["mechanism"]==m for m in PLAN["mechanisms"]]).T
            for model,order in zip(PLAN["model_seeds"],archive["schedule"]):
                for method in METHODS:
                    key = (seed,model,method)
                    p = panels.loc[key]
                    assert list(p.index)==list(range(1,161))
                    np.testing.assert_array_equal(p.filter(regex="^panel_").to_numpy(),order)
                    w = archive[method][:,0].astype("f").astype(float)[order]
                    mass = w.sum((1,2))
                    fractions = w.sum(2)/mass[:,None]
                    np.testing.assert_allclose(p.filter(regex="^slot_"),fractions,rtol=0,atol=1e-14)
                    rho = np.einsum("ij,ijk->ik",fractions,membership[order])
                    np.testing.assert_allclose(mechs.loc[key][PLAN["mechanisms"]],rho,rtol=0,atol=1e-14)
                    moments = stats.loc[key]
                    np.testing.assert_allclose(moments.total,mass,rtol=1e-14)
                    np.testing.assert_allclose(moments.ess,1/np.square(w/mass[:,None,None]).sum((1,2)),
                                               rtol=1e-14)
    print("Verified archives, training-only scales, all 57600 batches and output hashes.")


if __name__=="__main__":
    main()
