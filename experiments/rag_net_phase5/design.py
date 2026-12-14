"""Frozen design and one source of finite samples for U and V."""
from dataclasses import replace
from itertools import product
import numpy as np
import yaml

from experiments.rag_net_v1.build_supervision import make_panel, raw_features, split_signature
from experiments.rag_net_v1.common import CFG, CONFIG, OLD, OUT, ROOT, SMOKE, digest
from experiments.rag_net_v1.evaluate import make_targets
from experiments.v2_3_finite_sample_geometry.estimation import (
    historical_likelihoods, fit_weights, future_clouds,
)
from experiments.v2_3_finite_sample_geometry.oracle import role_seed
from fdgnet.rag_net.estimators import estimate, gap_arrays
from fdgnet.rag_net.nested_variance import nested
from fdgnet.rag_net.reliability import fit_scale
from fdgnet.rag_net.supervision import build


SPEC = CONFIG / "phase5_a1_a3.yaml"
PLAN = yaml.safe_load(SPEC.read_text())
DEST = OUT / "phase5_a1_a3"
METHODS = PLAN["methods"]
SEEDS = range(PLAN["data_seeds"][0], PLAN["data_seeds"][1] + 1)
PILOT = PLAN["pilot_data_seed"]
TRAINING = {**SMOKE, **PLAN}


def fingerprint():
    sources = [SPEC, CONFIG / "smoke.yaml", CONFIG / "reliability.yaml",
               *(ROOT / "experiments/rag_net_phase5" / f"{name}.py"
                 for name in ("design","run"))]
    return {str(path.relative_to(ROOT)): digest(path) for path in sources}


def make_split(seed, pilot=False):
    assert seed == PILOT if pilot else seed in SEEDS
    assert SMOKE["dimension"] == PLAN["dimension"]
    assert SMOKE["contexts_per_panel"] == PLAN["contexts_per_panel"] == OLD["contexts"]
    assert PLAN["reference_draws_per_stream"] == SMOKE["reference_draws_per_stream"]
    stride = PLAN["panel_seed_stride"]
    train, test = [
        [make_panel(family, seed * stride + off)
         for family, off in product(PLAN["mechanisms"], range(lo, hi + 1))]
        for lo, hi in (PLAN["train_panel_offsets"], PLAN["test_panel_offsets"])
    ]
    return train, test, split_signature(train,test)


def training_supervision(train, device):
    """Make signed U/V supervision and fit numerical scales before test reference."""
    m,r,b,c = (PLAN[name] for name in ("M","R","B","C"))
    n = PLAN["contexts_per_panel"]
    assert m in OLD["M"] and r in OLD["R"] and (b,c)==(CFG["B"],CFG["C"])
    draws = OLD["normalization_draws"]
    x, cond = raw_features(train)
    normalizing = np.concatenate([
        bank.draw(i,draws,"normalization") for bank in train for i in range(n)
    ])
    scales = np.maximum(normalizing.reshape(-1,PLAN["dimension"]).std(axis=0),1e-5)
    del normalizing
    archive = dict(x=x,conditions=cond,scales=scales,
                   x_mean=x.mean((0,1,2)),x_std=x.std((0,1,2)).clip(1e-5),
                   c_mean=cond.mean((0,1)),c_std=cond.std((0,1)).clip(1e-5))
    terms, roots, em = [], [], []
    for bank in train:
        fixed = replace(bank, scales=scales)
        fit = fit_weights(historical_likelihoods(fixed,m,b),CFG["em"])
        if not fit.converged.all():
            raise RuntimeError(f"Unconverged EM on {bank.key}")
        v,u = estimate(future_clouds(fixed,fit.weights,c,r),scales,device)
        q,vg,ug = gap_arrays(v,u,n)
        history = [str(role_seed(bank.key,"finite_history",i)) for i in range(n)]
        future = [[str(role_seed(bank.key,"finite_future",j,i)) for i in range(n)] for j in range(b)]
        roots.append((history,future))
        em.append((fit.iterations,fit.final_change))
        terms.append(dict(V=vg,U=ug))
    all_roots = [root for history,future in roots for root in (*history,*np.ravel(future))]
    assert len(all_roots)==len(set(all_roots))==len(train)*n*(1+b)
    moments = [nested(item["U"]) for item in terms]
    scale = fit_scale(np.stack([item.mean for item in moments]),
                      np.stack([item.mean_variance for item in moments]),CFG["eps_factor"])
    # Both estimators use the same epsilon, frozen on training-only U moments.
    labs, ws = {name:[] for name in METHODS}, {name:[] for name in METHODS}
    for bank, gaps, (_,future) in zip(train,terms,roots):
        scores = {est:build(g,q,scale,(*bank.key,m,r),CFG["shuffle_seed"],
                            list(map(tuple,future)))[1] for est,g in gaps.items()}
        for name,(est, strategy) in METHODS.items():
            y,w = scores[est][strategy]
            labs[name].append(y)
            ws[name].append(w)
    archive.update(triples=q,keys=np.array([p.key for p in train]),
                   U=np.stack([item["U"] for item in terms]),V=np.stack([item["V"] for item in terms]),
                   history_roots=np.stack([row[0] for row in roots]),
                   future_roots=np.stack([row[1] for row in roots]),
                   em_iterations=np.stack([row[0] for row in em]),
                   em_residual=np.stack([row[1] for row in em]))
    for name in METHODS:
        archive[name+"_y"] = np.stack(labs[name])
        archive[name+"_w"] = np.stack(ws[name])
    for stem in ("V","U"):
        rag = "V-RAG" if stem=="V" else "RAG-Net"
        assert np.array_equal(archive[rag+"_y"]*archive[rag+"_w"],
                              archive[stem+"-Hard_y"]*archive[rag+"_w"])
    assert np.array_equal(archive["RAG-Net_y"],archive["U-Shuffled_y"])
    assert np.array_equal(np.sort(archive["RAG-Net_w"].sum(1),axis=-1),
                          np.sort(archive["U-Shuffled_w"].sum(1),axis=-1))
    anchors = len(train)*n
    budget = dict(M=m,R=r,B=b,C=c,train_panels=len(train),anchors=anchors,
                  triplets=len(train)*q.shape[1],history_windows=anchors*b*m,
                  future_trajectories=anchors*b*c*r,future_draw_calls=anchors*b,
                  normalization_draws=anchors*draws)
    return archive,vars(scale),budget


def test_reference(test, archive, device):
    return make_targets([replace(bank,scales=archive["scales"]) for bank in test],device)
