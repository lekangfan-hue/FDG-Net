"""Phase 3: comparable direction terms and a common-label sensitivity analysis."""
import argparse
import hashlib
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

from fdgnet.rag_net.evaluation import evaluate
from fdgnet.rag_net.reliability import Scale
from fdgnet.rag_net.supervision import build, estimated_gaps
from experiments.v2_3_finite_sample_geometry.estimation import margins
from experiments.v2_3_finite_sample_geometry.design import save_archive
from .common import (OUT, REL, CFG, SPEC, SOURCE, OLD, ALLOC, NAMES, digest, git,
                     utc, write_json, signature)


def process(job):
    name, checksum, smoke = job
    ident = NAMES[name]
    path = SOURCE/"panels"/(name+".npz")
    fresh = REL/"repeat"/path.name
    assert digest(path) == checksum
    scales = json.loads((REL/"scales.json").read_text())
    assert scales["config_sha"] == digest(SPEC) and scales["seed"] == CFG["scale_seed"]
    dest = REL / ("smoke" if smoke else "panels")
    dest.mkdir(parents=True, exist_ok=True)
    with np.load(path) as ar, np.load(fresh) as other:
        assert ar["em_converged"].all() and other["em_converged"].all()
        assert np.array_equal(ar["allocation"], ALLOC) and np.array_equal(other["allocation"], ALLOC)
        assert all(not set(ar[k].ravel()).intersection(other[k].ravel())
                   for k in ("history_stream_roots","future_stream_roots"))
        ids = list(map(tuple, ar["future_stream_roots"]))
        assert len(ids) == len(set(ids)) == CFG["B"]
        raw, within, diag = (ar[k] for k in ("V_raw","within_offdiag","diagonal"))
        bins, stable, ref = (ar[k] for k in ("bins","stable","reference_distance"))
        rep, triples = other["means"], other["triplets"]
    n = OLD["contexts"]
    idx = np.zeros((n,n),dtype=int)
    pairs = np.triu_indices(n,1)
    idx[pairs] = idx[pairs[::-1]] = np.arange(len(pairs[0]))
    i,j,k = triples
    truth_gap = margins(ref**2,idx[i,j],idx[i,k])
    truth = np.sign(truth_gap)
    assert (truth != 0).all()
    records, detail, errors = [], [], []
    arrays = {}
    for pos,(m,r) in enumerate(ALLOC):
        if smoke and (m not in CFG["smoke"]["M"] or r not in CFG["smoke"]["R"]):
            continue
        t, vgap, g = estimated_gaps(raw[pos],within[pos],diag[pos],n,r)
        np.testing.assert_array_equal(t, triples)
        assert g.shape == (CFG["B"],CFG["C"],168)
        moments, bank = build(g,triples,Scale(**scales["scales"][pos]),(name,m,r),CFG["shuffle_seed"],ids)
        full, first, second = moments
        y, w = bank["cantelli_cross_fitted"]
        shuffled = bank["shuffled_reliability"][1]
        assert np.array_equal(np.sort(w.sum(0)),np.sort(shuffled.sum(0)))
        assert not np.any(w[:,y[0]*y[1]<=0])
        # A fresh history and all its C clouds are the unit of this repeat-risk diagnostic.
        risk = (np.sign(rep[pos]) != truth).mean(0)
        independent_mean = rep[pos].mean(0)
        bias = independent_mean - truth_gap
        flipped = (np.sign(independent_mean) != truth) & (np.sign(full.mean) != truth)
        high_wrong = (w>=CFG["high_weight"]) & (y!=truth)
        for direction,q in zip(*np.nonzero(high_wrong)):
            errors.append(dict(**ident,M=m,R=r,q=q,direction=direction+1,weight=w[direction,q],
                        label=y[direction,q],truth=truth[q],gap=truth_gap[q],bucket=bins[q],stable=stable[q],
                        independent_bias=bias[q],both_reversed=flipped[q]))
        for method,(labels,weights) in bank.items():
            # Common-direction scores remove the confounding effect of using two half-size labels.
            views = [("native",labels,weights)]
            if len(labels) > 1:
                views.append(("common",bank["uniform"][0],weights.mean(0,keepdims=True)))
            for view, y0, w0 in views:
                for row in evaluate(y0,w0,truth,risk,bias,bins,stable):
                    records.append(dict(**ident,M=m,R=r,method=method,view=view,**row))
        detail.append(dict(**ident,M=m,R=r,sign_conflict=(y[0]*y[1]<0).mean(),
                           tie_terms=(y==0).sum(),negative_history=(full.history<0).mean(),
                           repeated_reversal=flipped.mean(),independent_abs_bias=np.abs(bias).mean(),
                           v_u_flip=(np.sign(vgap.mean((0,1)))!=np.sign(full.mean)).mean(),
                           high_error_triplets=high_wrong.any(0).sum(),
                           high_weight_triplets=(w>=CFG["high_weight"]).any(0).sum(),
                           negative_u=int((raw[pos]+diag[pos][...,pairs[0]]+diag[pos][...,pairs[1]]
                               -(within[pos][...,pairs[0]]+within[pos][...,pairs[1]])/r<0).sum())))
        values = dict(allocation=(m,r), means_by_history=g.mean(1), full_label=bank["uniform"][0],
                      split_labels=y, weights=np.stack([np.broadcast_to(vals[1], y.shape) for vals in bank.values()]),
                      v_mean=vgap.mean((0,1)))
        for tag,moment in zip(("full","half1","half2"),moments):
            for key,x in moment._asdict().items():
                if key not in ("b","c"):
                    values[tag+"_"+key] = x
        for field,value in values.items():
            arrays.setdefault(field,[]).append(value)
    # This training-format archive has no evaluation labels, reference gaps or stratum masks.
    supervision = dest if smoke else OUT/"supervision"
    save_archive(supervision/path.name, **{key:np.stack(x) for key,x in arrays.items()},
                 triples=triples, methods=np.array(list(bank)), history_ids=np.arange(CFG["B"]))
    save_archive(dest/(name+"_diagnostics.npz"),truth_gap=truth_gap,stable=stable,bins=bins,
                 independent_bias=rep.mean(1)-truth_gap,repeat_risk=(np.sign(rep)!=truth).mean(1))
    pd.DataFrame(records).to_csv(dest/(name+".csv.gz"),index=False,compression={"method":"gzip","compresslevel":1})
    pd.DataFrame(detail).to_csv(dest/(name+"_details.csv"),index=False)
    if errors:
        pd.DataFrame(errors).to_csv(dest/(name+"_high.csv"),index=False)
    return dict(name=name,input_sha256=checksum,repeat_sha256=digest(fresh),
                supervision_sha256=digest(supervision/path.name),rows=len(records),cells=len(detail))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--smoke",action="store_true")
    parser.add_argument("--workers",type=int,default=8)
    args = parser.parse_args()
    audit = json.loads((OUT/"audit/r1_audit.json").read_text())
    assert audit["failed_cap300"] == 0 and audit["panels"] == 400
    assert audit["manifest_sha256"] == digest(OUT/"audit/r1_panels.csv")
    indices = pd.read_csv(OUT/"audit/r1_panels.csv").set_index("name")
    smoke = CFG["smoke"]
    jobs = [(name,indices.loc[name,"sha256"],args.smoke) for name,ident in NAMES.items()
            if not args.smoke or (ident["dimension"] in smoke["dimensions"] and
            ident["mechanism"] in smoke["mechanisms"] and ident["data_seed"] == smoke["data_seed"])]
    if not args.smoke:
        check = json.loads((REL/"smoke.json").read_text())
        assert check["cells"] == 24 and check["config_sha"] == digest(SPEC)
    started = utc()
    outputs = []
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        for index, info in enumerate(pool.map(process,jobs),1):
            outputs.append(info)
            if index%20==0 or index == len(jobs):
                print(index,len(jobs),info["name"],flush=True)
    total = sum(x["cells"] for x in outputs)
    assert total == (24 if args.smoke else 8000)
    split_hash = hashlib.sha256(json.dumps([CFG["scale_seed"],CFG["split"],[x[0] for x in jobs]]).encode()).hexdigest()
    write_json(REL/("smoke.json" if args.smoke else "validation.json"),
               dict(started=started,ended=utc(),git_sha=git("rev-parse","HEAD"),config_sha=digest(SPEC),
                    sources=signature(),data_seeds=sorted(set(NAMES[x[0]]["data_seed"] for x in jobs)),
                    training_seeds=[],split_hash=split_hash,scale_sha=digest(REL/"scales.json"),
                    panels=outputs,cells=total,completed=True))


if __name__ == "__main__":
    main()
