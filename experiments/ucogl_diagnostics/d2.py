"""Cross-split retrieval and held-out prediction from frozen D1 checkpoints."""
import argparse
import json
from time import perf_counter
import traceback

import numpy as np
import pandas as pd
from scipy.spatial.distance import cdist
from scipy.stats import kendalltau, rankdata
import torch

from fdgnet.ucogl.distances import TrajectoryMapConfig, transform_trajectories
from fdgnet.ucogl.oracle import build_ucogl_oracle
from fdgnet.ucogl.retrieval import compute_oracle_cross_energy, retrieve_topk_from_distance_matrix
from fdgnet.ucogl.trainer import _UCOGLTorchDataset, _encode_split
from fdgnet.v2_2.metrics.finite_sample_distance import exact_w1_pair
from fdgnet.v2_2.retrieval.probabilistic_evaluation import compute_probabilistic_forecast_scores
from .d1 import D1, D2, E5, PLAN, ROOT, cases, cell_path, data_cells, load_bundle, make_model, run_path, save_json


PROTOCOLS=("within_condition","cross_condition","global")
SCORES=("energy_score","variogram_score","crps","coverage_90","joint_coverage_90","local_w1","energy_distance")


def same_condition(query,train):
    # Group numbers are independent local counters. Real observational conditions identify criteria offline.
    return np.all(query.condition_raw[:,None,:]==train.condition_raw[None,:,:],axis=-1)


def candidates(query,train,scenario):
    if scenario=="global":
        return np.ones((len(query.group_id),len(train.group_id)),dtype=bool)
    same=same_condition(query,train)
    return same if scenario=="within_condition" else ~same


def neighbors(distance,mask,eligible,k):
    return retrieve_topk_from_distance_matrix(np.where(mask[eligible],distance[eligible],np.inf),k,weighting=E5["weighting"])


def marginal_and_risk(pred,w,obs,scales):
    """Vectorized per-query versions of the unchanged E5 proper score formulas."""
    n,k,t,d=pred.shape
    x=(pred/scales).reshape(n,k,-1).astype(np.float64)
    y=(obs/scales).reshape(n,-1).astype(np.float64)
    dim=x.shape[-1]
    err=np.abs(x-y[:,None])
    paired=np.abs(x[:,:,None,:]-x[:,None,:,:])
    pair_w=w[:,:,None]*w[:,None,:]
    es=(np.einsum("nk,nk->n",w,np.linalg.norm(err,axis=-1))-
        .5*np.einsum("nkl,nkl->n",pair_w,np.linalg.norm(paired,axis=-1)))/np.sqrt(dim)
    crps=(np.einsum("nk,nkd->nd",w,err)-.5*np.einsum("nkl,nkld->nd",pair_w,paired)).mean(axis=-1)
    coord=np.linspace(0,dim-1,min(24,dim),dtype=int)
    i,j=np.triu_indices(len(coord),1)
    vx=np.sqrt(np.abs(x[...,coord[i]]-x[...,coord[j]]))
    vy=np.sqrt(np.abs(y[...,coord[i]]-y[...,coord[j]]))
    var=np.square(vy-np.einsum("nk,nkp->np",w,vx)).mean(axis=-1)
    order=np.argsort(x,axis=1)
    order_x=np.take_along_axis(x,order,axis=1)
    wcdf=np.cumsum(np.take_along_axis(np.broadcast_to(w[...,None],x.shape),order,axis=1),axis=1)
    low=np.take_along_axis(order_x,np.minimum((wcdf<.05).sum(axis=1,keepdims=True),k-1),axis=1)[:,0]
    high=np.take_along_axis(order_x,np.minimum((wcdf<.95).sum(axis=1,keepdims=True),k-1),axis=1)[:,0]
    return dict(energy_score=es,variogram_score=var,crps=crps,coverage_90=((low<=y)&(y<=high)).mean(axis=-1))


def radius(pred,w,obs,scales):
    center=np.einsum("nk,nktd->ntd",w,pred)
    return np.sqrt(np.square((obs-center)/scales).mean(axis=(1,2)))


def ordering(emb,target):
    rho=kendalltau(emb,target).statistic
    n=len(emb)
    pairs=n*(n-1)/2
    tx,ty=(np.unique(x,return_counts=True)[1] for x in (emb,target))
    untied_x=pairs-(tx*(tx-1)/2).sum()
    untied_y=pairs-(ty*(ty-1)/2).sum()
    acc=.5*(1+rho*np.sqrt(untied_x*untied_y)/pairs) if np.isfinite(rho) else .5
    sx,sy=rankdata(emb),rankdata(target)
    spearman=float(np.corrcoef(sx,sy)[0,1]) if sx.std() and sy.std() else np.nan
    return acc,spearman


def precompute_test_geometry(bundle, traj):
    n=len(bundle.test.group_id)
    clouds=bundle.test.mc_futures_eval[:,:64]
    target=transform_trajectories(clouds,bundle.scales,cfg=traj)
    library=transform_trajectories(bundle.train.future_observed_raw,bundle.scales,cfg=traj)
    intra=np.stack([cdist(cloud,cloud).mean() for cloud in target])
    between=np.stack([cdist(library,cloud).mean(axis=1) for cloud in target])
    return clouds,cdist(library,library),intra,between


def reference(bundle):
    oracle=build_ucogl_oracle(bundle.mechanism,task_mode=bundle.task_mode,history_length=bundle.history_length,
                             prediction_length=bundle.prediction_length)
    traj=TrajectoryMapConfig(alphas=bundle.traj_alphas)
    matrices=[compute_oracle_cross_energy(oracle,bundle,traj_cfg=traj,device=torch.device("cuda"),
                           m_ref=PLAN["cross_reference_m"],stream=stream) for stream in PLAN["cross_reference_streams"]]
    return matrices,precompute_test_geometry(bundle,traj)


def evaluate(bundle, test, validation, matrix, matrix_b, test_geometry, scenario, k, seed, verify=False):
    te_emb,tr_emb=test
    va_emb=validation
    dm=cdist(te_emb,tr_emb)
    vm=cdist(va_emb,tr_emb)
    allowable=candidates(bundle.test,bundle.train,scenario)
    va_allowed=candidates(bundle.validation,bundle.train,scenario)
    n_candidates=allowable.sum(axis=1)
    eligible=np.flatnonzero(n_candidates>=k)
    val=np.flatnonzero(va_allowed.sum(axis=1)>=k)
    forecasts=bundle.train.future_observed_raw
    idx=np.full((len(dm),k),-1,dtype=np.int32)
    weights=np.full((len(dm),k),np.nan)
    rows=[dict(query=i,query_group=int(group),candidate_count=int(n_candidates[i]),eligible=bool(n_candidates[i]>=k))
          for i,group in enumerate(bundle.test.group_id)]
    if not len(eligible):
        return rows,idx,weights
    selected,w=neighbors(dm,allowable,eligible,k)
    idx[eligible],weights[eligible]=selected,w
    pred=forecasts[selected]
    observed=bundle.test.future_observed_raw[eligible]
    risk=marginal_and_risk(pred,w,observed,bundle.scales)
    if verify:
        old=compute_probabilistic_forecast_scores(pred,w,observed,bundle.scales)
        for key, value in risk.items():
            if not np.isclose(value.mean(),old[key],atol=1e-7):
                raise RuntimeError(f"E5 {key} equivalence failed: {value.mean()}, {old[key]}")
    joint=np.full(len(eligible),np.nan)
    cutoff=np.nan
    if len(val):
        va_i,va_w=neighbors(vm,va_allowed,val,k)
        residual=radius(forecasts[va_i],va_w,bundle.validation.future_observed_raw[val],bundle.scales)
        cutoff=float(np.quantile(residual,.90,method="higher"))
        joint=(radius(pred,w,observed,bundle.scales)<=cutoff).astype(float)
    all_clouds,train_intra,test_intra,cross=test_geometry
    for position,query in enumerate(eligible):
        ref=matrix[query]
        ref_b=matrix_b[query]
        scope=np.flatnonzero(allowable[query])
        nb=selected[position]
        best=scope[np.argsort(ref[scope])[:k]]
        best_b=scope[np.argsort(ref_b[scope])[:k]]
        weight=w[position]
        a,b=ordering(dm[query,scope],ref[scope])
        local_rng=np.random.default_rng(int(rng_seed(seed,query)))
        draws=local_rng.choice(k,64,p=weight)
        v1=pred[position,draws]/bundle.scales
        v2=all_clouds[query]/bundle.scales
        ed=2*(weight@cross[query,nb])-weight@train_intra[np.ix_(nb,nb)]@weight-test_intra[query]
        rows[query].update(**{key:float(vals[position]) for key,vals in risk.items()},
                            joint_coverage_90=float(joint[position]),joint_radius=cutoff,joint_validation_queries=len(val),
                            local_w1=exact_w1_pair(v1.reshape(64,-1),v2.reshape(64,-1)),
                            energy_distance=float(np.sqrt(max(ed,0.))),top_k_local_energy=float(ref[nb].mean()),
                            oracle_overlap=float(np.isin(nb,best).mean()),retrieval_regret=float(ref[nb].mean()-ref[best].mean()),
                            stream_b_retrieval_regret=float(ref_b[nb].mean()-ref_b[best_b].mean()),
                            stream_b_overlap=float(np.isin(nb,best_b).mean()),rank_accuracy=float(a),rank_correlation=b,
                            neighborhood_rank_correlation=ordering(dm[query,nb],ref[nb])[1])
    return rows,idx,weights


def rng_seed(seed,query):
    return np.random.SeedSequence([seed,query,9141]).generate_state(1,dtype=np.uint64)[0]


def eligible_methods():
    manifest=json.loads((D1/"formal/manifest.json").read_text())
    if not manifest["completed"]:
        raise RuntimeError("D1 formal must be complete before D2")
    tests=pd.read_csv(ROOT/"reports/UCOGL_D1/D1_STATISTICAL_TESTS.csv")
    primary=tests[tests.family.eq("primary")].set_index("metric")
    signal=(primary.loc["within_c_spearman","mean"]>0 and primary.loc["within_c_local_dist@3","mean"]<0
            and (primary.p_holm<.05).all())
    return [("A0",None),("A1",None),("A2",None),("A3",None),*cases(True),
            *[(a,p) for a,p in cases() if signal and a in ("A4","A5")]],bool(signal)


def encode_checkpoint(run,bundle,method):
    device=torch.device("cuda")
    state=torch.load(run/"best_model.pt",map_location="cpu",weights_only=True)
    if state["dataset_hash"]!=bundle.cache_key or state["method"]!=method:
        raise RuntimeError(f"Checkpoint provenance mismatch: {run}")
    model=make_model(bundle).to(device)
    model.load_state_dict(state["model_state_dict"])
    embeddings=[]
    for name in ("train","test","validation"):
        values=_encode_split(model,_UCOGLTorchDataset(getattr(bundle,name),bundle.task_mode),device)
        previous=np.load(run/f"{name}_embeddings.npy")
        if not np.allclose(values,previous,atol=2e-5,rtol=1e-5):
            raise RuntimeError(f"Checkpoint embedding mismatch: {run} / {name}")
        embeddings.append(values)
    return embeddings


def capture(identity,methods):
    seed,mechanism,mode=identity
    dest=D2/f"{seed}_{mode}"
    dest.mkdir(parents=True,exist_ok=True)
    completion=dest/"manifest.json"
    if completion.exists():
        return
    clock=perf_counter()
    source=cell_path("formal",seed,mode)
    bundle=load_bundle(seed,mechanism,mode)
    assert bundle.cache_key==json.loads((source/"split.json").read_text())["dataset_hash"]
    assert not {row.tobytes() for row in bundle.train.history_raw}&{row.tobytes() for row in bundle.test.history_raw}
    conf=candidates(bundle.test,bundle.train,"within_condition")
    (a,b),geometry=reference(bundle)
    rows=[]
    neighbors_out={}
    verified=False
    for ts in PLAN["formal_train_seeds"]:
        for method,p in methods:
            run=run_path(source,ts,method,p)
            assert (run/"best_model.pt").is_file()
            assert json.loads((run/"metrics.json").read_text())["dataset_hash"]==bundle.cache_key
            train,test,val=encode_checkpoint(run,bundle,method)
            for k in PLAN["retrieval_k"]:
                # Identical masks imply identical outputs; reuse the entire diagnostic without changing input.
                cache={}
                for scenario in PROTOCOLS:
                    mask=candidates(bundle.test,bundle.train,scenario)
                    val_mask=candidates(bundle.validation,bundle.train,scenario)
                    key=(mask.tobytes(),val_mask.tobytes())
                    if key not in cache:
                        cache[key]=evaluate(bundle,(test,train),val,a,b,geometry,scenario,k,seed,verify=not verified)
                        verified=verified or mask.any()
                    data,idx,w=cache[key]
                    cols=dict(data_seed=seed,train_seed=ts,method=method,permutation=p,mechanism=mechanism,
                              task_mode=mode,scenario=scenario,k=k)
                    rows.extend(dict(**cols,**row) for row in data)
                    section=f"{ts}_{method}_{p}_{scenario}_{k}"
                    neighbors_out[f"{section}_indices"],neighbors_out[f"{section}_weights"]=idx,w
    pd.DataFrame(rows).to_csv(dest/"queries.csv.gz",index=False)
    np.savez_compressed(dest/"reference_and_neighbors.npz",reference=a,reference_b=b,within_mask=conf,
                        test_condition=bundle.test.condition_raw,train_condition=bundle.train.condition_raw,**neighbors_out)
    save_json(completion,dict(completed=True,data_seed=seed,mechanism=mechanism,task_mode=mode,dataset_hash=bundle.cache_key,
              matches=int(conf.sum()),independent_reference_streams=PLAN["cross_reference_streams"],runtime=perf_counter()-clock))


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("--worker",type=int,default=0)
    parser.add_argument("--workers",type=int,default=1)
    args=parser.parse_args()
    methods,gate=eligible_methods()
    torch.set_num_threads(1)
    fail=[]
    for identity in data_cells("formal")[args.worker::args.workers]:
        try:
            capture(identity,methods)
            print("D2",identity,flush=True)
        except Exception:
            d=dict(cell=identity,traceback=traceback.format_exc())
            save_json(D2/"failures"/f"{identity[0]}_{identity[2]}.json",d)
            fail.append(d)
            print(d,flush=True)
    save_json(D2/f"worker_{args.worker}.json",dict(completed=not fail,failed_runs=fail,method_gate=gate,
              device=torch.cuda.get_device_name(),methods=methods))
    if fail:
        raise RuntimeError(f"D2 saved {len(fail)} failed cells")


if __name__=="__main__":
    main()
