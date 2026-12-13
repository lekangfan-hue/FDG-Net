"""One training archive shared by every Phase 4 smoke-test method."""
from dataclasses import replace
import hashlib
import numpy as np

from experiments.v2_3_finite_sample_geometry.oracle import (
    Panel, build as make_oracle, compute_exact_posterior, role_seed,
)
from experiments.v2_3_finite_sample_geometry.estimation import (
    historical_likelihoods, fit_weights, future_clouds,
)
from fdgnet.rag_net.estimators import estimate, gap_arrays
from fdgnet.rag_net.nested_variance import nested
from fdgnet.rag_net.reliability import fit_scale
from fdgnet.rag_net.supervision import build
from .common import OLD, SMOKE as S, CFG

METHODS = {"U-Hard":"uniform", "U-Gap":"gap_only", "U-Cantelli":"cantelli_plugin",
           "RAG-Net":"cantelli_cross_fitted", "U-Shuffled":"shuffled_reliability"}


def make_panel(family, seed):
    key = (family,S["dimension"],seed)
    oracle = make_oracle(family, S["dimension"], OLD)
    rng = np.random.default_rng(role_seed(key,"context"))
    n = S["contexts_per_panel"]
    states = rng.permutation(np.arange(n) % oracle.K)
    h = np.stack([oracle.sample_history(int(state),1,rng)[0] for state in states])
    c = np.repeat(rng.normal(size=(1,oracle.q)).astype(np.float32), n, axis=0)
    return Panel(key, oracle, h, c, compute_exact_posterior(oracle,h),
                 np.ones(S["dimension"]), np.triu_indices(n,1))


def panels(role):
    if role not in ("train","test"):
        raise ValueError(role)
    return [make_panel(f,s) for f in S["mechanisms"] for s in S[role+"_seeds"]]


def raw_features(banks):
    return (np.stack([b.histories for b in banks]),np.stack([b.conditions for b in banks]))


def normalize(x,c,stats):
    return ((x-stats["x_mean"])/stats["x_std"], (c-stats["c_mean"])/stats["c_std"])


def split_signature(train, test):
    def hashes(banks):
        return [hashlib.sha256(h.tobytes()).hexdigest() for b in banks for h in b.histories]
    if ({b.key for b in train} & {b.key for b in test} or set(hashes(train)) & set(hashes(test))
        or {b.key[-1] for b in train} & {b.key[-1] for b in test}):
        raise ValueError("Train/test overlap")
    h = hashlib.sha256()
    for group, banks in [("train",train),("test",test)]:
        for bank in banks:
            h.update(repr((group,bank.key)).encode())
            h.update(bank.histories.tobytes())
            h.update(bank.conditions.tobytes())
    return h.hexdigest()


def training_archive(train,device):
    if {b.key[-1] for b in train}!=set(S["train_seeds"]):
        raise ValueError("Unexpected training seed")
    n,m,r,b,c = [S[key] for key in ("contexts_per_panel","M","R","B","C")]
    assert (b,c)==(CFG["B"],CFG["C"]) and list(METHODS)==S["methods"]
    assert m in OLD["M"] and r in OLD["R"] and n==OLD["contexts"]
    draws = OLD["normalization_draws"]
    pilot = np.concatenate([bank.draw(i,draws,"normalization") for bank in train for i in range(n)])
    scales = np.maximum(pilot.reshape(-1,S["dimension"]).std(0),1e-5)
    x,cond = raw_features(train)
    stats = dict(scales=scales,x_mean=x.mean((0,1,2)),x_std=x.std((0,1,2)).clip(1e-5),
                 c_mean=cond.mean((0,1)),c_std=cond.std((0,1)).clip(1e-5))
    archive = dict(**stats,x=x,conditions=cond)
    values, moments, roots = [], [], set()
    for bank in train:
        fixed = replace(bank,scales=scales)
        fit = fit_weights(historical_likelihoods(fixed,m,b),CFG["em"])
        if not fit.converged.all():
            raise RuntimeError("EM did not converge")
        clouds = future_clouds(fixed,fit.weights,c,r)
        v,u = estimate(clouds,scales,device)
        triples,vg,g = gap_arrays(v,u,n)
        history = [str(role_seed(bank.key,"finite_history",i)) for i in range(n)]
        future = [[str(role_seed(bank.key,"finite_future",rep,i)) for i in range(n)] for rep in range(b)]
        roots.update(history)
        roots.update(np.ravel(future))
        values.append(dict(u=u,v=v,gaps=g,em_iterations=fit.iterations,history_roots=history,
                           future_roots=future))
        moments.append(nested(g))
    assert len(roots)==n*len(train)*(b+1)
    scale = fit_scale(np.stack([item.mean for item in moments]),
                      np.stack([item.mean_variance for item in moments]),CFG["eps_factor"])
    for bank,row in zip(train,values):
        moments, strategies = build(row["gaps"],triples,scale,(*bank.key,m,r),CFG["shuffle_seed"],
                                    list(map(tuple,row["future_roots"])))
        for tag,moment in zip(("full","half1","half2"),moments):
            for field in ("mean","history","future","single","mean_variance"):
                row[tag+"_"+field] = getattr(moment,field)
        for method,key in METHODS.items():
            row[method+"_y"],row[method+"_w"] = strategies[key]
    archive.update({key:np.stack([v[key] for v in values]) for key in values[0]})
    archive.update(triples=triples,keys=np.array([a.key for a in train]))
    anchors = n*len(train)
    budget = dict(M=m,R=r,B=b,C=c,anchors=anchors,train_panels=len(train),
                  triplets=len(train)*triples.shape[-1],history_windows=anchors*b*m,
                  future_trajectories=anchors*b*c*r,future_draw_calls=anchors*b,
                  normalization_trajectories=anchors*draws,normalization_draw_calls=anchors)
    return archive,vars(scale),budget
