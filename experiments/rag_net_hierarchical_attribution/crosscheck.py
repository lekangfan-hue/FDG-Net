"""Hold-out audit with direct triplet comparisons and integer sign-sum counting."""
import json
from collections import Counter
import numpy as np
import pandas as pd

from experiments.rag_net_v1.common import digest, write_json
from fdgnet.rag_net.hierarchical_attribution import METHODS
from .design import DEST, SEEDS, PLAN, SPEC


def exact_probability(difference):
    frequencies = Counter({0:1})
    for value in difference:
        updated = Counter()
        for score,count in frequencies.items():
            updated[score+int(value)] += count
            updated[score-int(value)] += count
        frequencies = updated
    assert sum(frequencies.values())==2**30
    boundary = abs(sum(difference))
    return sum(n for x,n in frequencies.items() if abs(x)>=boundary)/2**30


def main():
    manifest = json.loads((DEST/"manifest.json").read_text())
    assert manifest["config_sha"]==digest(SPEC) and manifest["reference_passed"]==600
    for filename,checksum in manifest["tables"].items():
        assert digest(DEST/(filename+".csv"))==checksum
    for filename,checksum in manifest["figures"].items():
        assert digest(DEST/"figures"/filename)==checksum
    raw = pd.read_csv(DEST/"by_replication.csv").set_index(["data_replication","method"])
    totals = {name:[] for name in METHODS}
    max_err = 0
    for seed in SEEDS:
        folder = DEST/"replicates"/str(seed)
        assert digest(folder/"run.json")==manifest["receipts"][str(seed)]
        with np.load(folder/"embeddings.npz") as emb, np.load(folder/"reference.npz") as ref:
            assert ref["reference_passed"].all()
            i,j,k = ref["triplets"]
            left,right = ref["pair_i"],ref["pair_j"]
            target = np.zeros((20,8,8))
            target[:,left,right] = ref["reference_distance"]
            target[:,right,left] = ref["reference_distance"]
            truth = np.sign(target[:,i,k]-target[:,i,j])
            for method in METHODS:
                score = 0
                for model_seed in PLAN["model_seeds"]:
                    z = emb[f"{method}_{model_seed}"].astype(float)
                    d = np.linalg.norm(z[:,i]-z[:,k],axis=-1)-np.linalg.norm(z[:,i]-z[:,j],axis=-1)
                    score += int((1+truth*np.sign(d)).sum())
                error = abs(score/13440-raw.loc[(seed,method),PLAN["primary_metric"]])
                assert error<1e-13
                max_err = max(max_err,error)
                totals[method].append(score)
    effects = pd.read_csv(DEST/"effects.csv")
    probs = []
    for row in effects.itertuples():
        d = np.subtract(totals[row.method],totals[row.control])
        assert np.count_nonzero(d>0)==row.positive
        assert np.count_nonzero(d==0)==row.ties and np.count_nonzero(d<0)==row.negative
        rng = np.random.default_rng(PLAN["bootstrap_seed"])
        bounds = np.percentile(rng.choice(d,(10000,30)).mean(1)/13440,[2.5,97.5])
        np.testing.assert_allclose(bounds,[row.low,row.high],atol=1e-14,rtol=0)
        assert np.isclose(np.mean(d)/13440,row.mean,rtol=0,atol=1e-14)
        p = exact_probability(d)
        assert abs(p-row.p_exact)<1e-14
        probs.append(p)
    order = np.argsort(probs)
    corrected = np.minimum(1,np.maximum.accumulate(np.array(probs)[order]*np.arange(6,0,-1)))
    np.testing.assert_allclose(corrected,effects.p_holm.to_numpy()[order],atol=1e-14,rtol=0)
    data = dict(verified=True,comparisons=len(probs),exact_permutations_per_comparison=2**30,
                max_accuracy_error=float(max_err),raw_panel_predictions=30*6*2*20,
                manifest_sha256=digest(DEST/"manifest.json"))
    write_json(DEST/"crosscheck.json",data)
    print(data)


if __name__=="__main__":
    main()
