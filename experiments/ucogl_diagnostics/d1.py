"""Paired fixed-step DGCE training with an audited, fixed reliability bank."""
from itertools import combinations, product
import argparse
import hashlib
import json
from pathlib import Path
import platform
import subprocess
from time import perf_counter
import traceback

import numpy as np
import pandas as pd
from scipy.spatial.distance import cdist
import torch
from torch.nn import functional as F
from torch.utils.data._utils.collate import default_collate

from fdgnet.losses.fdar_loss import FDARLoss
from fdgnet.models.dgce import DGCE
from fdgnet.ucogl.losses import _embedding_distances
from fdgnet.ucogl.mc_supervision import estimate_triplet_reliability
from fdgnet.ucogl.trainer import _UCOGLTorchDataset, _encode_split, build_ucogl_dataset_bundle
from fdgnet.utils.config import PROJECT_ROOT, load_yaml
from fdgnet.utils.seed import set_seed
from fdgnet.v2_2.metrics.finite_sample_distance import exact_w1_pairs
from fdgnet.v2_2_1.evaluation.geometry_metrics import compute_v221_geometry_metrics
from fdgnet.v2_2_1.sampling.condition_triplet_sampler import ConditionGroupBatchSampler, sample_global_triplets, sample_within_condition_triplets


ROOT = PROJECT_ROOT
CONFIG = ROOT/"configs/next_stage/diagnostic.yaml"
PLAN = load_yaml(CONFIG)
BASE_DIR = ROOT/"configs/ucogl_final_validation"
BASE = load_yaml(BASE_DIR/"e3_comparison.yaml")
E5 = load_yaml(BASE_DIR/"e5_retrieval.yaml")
E5["dataset"].update(load_yaml(BASE_DIR/"e5_partitioned.yaml")["dataset"])
HP = json.loads((ROOT/"reports/ucogl_final_validation/e3_comparison/e3_selected_hyperparams_val_only.json").read_text())
D1 = ROOT/"outputs/UCOGL_D1"
D2 = ROOT/"outputs/UCOGL_D2"


def save_json(path, value):
    path.parent.mkdir(parents=True,exist_ok=True)
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(value,indent=2,default=str)+"\n")
    temporary.replace(path)


def git(*args):
    return subprocess.check_output(["git",*args],cwd=ROOT,text=True).strip()


def data_cells(stage):
    return [(ds, PLAN["mechanisms_by_seed"][i%4], mode)
            for i,ds in enumerate(PLAN[f"{stage}_seeds"]) for mode in PLAN["task_modes"]]


def cell_path(stage,seed,mode):
    return D1/stage/f"{seed}_{mode}"


def load_bundle(seed, mechanism, mode):
    return build_ucogl_dataset_bundle(mechanism=mechanism,task_mode=mode,metric=E5["primary_metric"],
                traj_alphas=tuple(E5["traj_alphas"]),data_seed=seed,cache_dir=D1/"datasets",**E5["dataset"])


def cases(controls=False):
    if controls:
        return [("M1",None),("DGCE-FDAR",None)]
    return [(a,None) for a in ("A0","A1","A2","A3","A5")]+[("A4",p) for p in PLAN["permutation_seeds"]]


def run_path(cell, ts, method, permutation):
    return cell/str(ts)/(method if permutation is None else f"{method}_{permutation}")


def supervision(split, scale, device, permute):
    gid = split.group_id
    rows = [(i,j,k) for g in np.unique(gid) for ix in [np.flatnonzero(gid==g)] for i in ix
            for j,k in combinations(ix[ix!=i],2)]
    canonical = np.asarray(rows)
    i,j,k = torch.as_tensor(canonical,device=device).T
    reps = torch.as_tensor(split.dist_reps/scale,device=device)
    rel = estimate_triplet_reliability(reps,i,j,k,delta=HP["delta"],gamma=HP["gamma"])
    w = rel["w_ucogl"].cpu().numpy()
    p = rel["p_hat"].cpu().numpy()
    dense = np.full((len(gid),)*3,-1,dtype=np.int32)
    a,b,c = canonical.T
    dense[a,b,c] = dense[a,c,b] = np.arange(len(a))
    group = gid[a]
    gaps = np.abs(split.dist_pooled[a,c]-split.dist_pooled[a,b])/scale
    permutations, diagnostics = {}, []
    for ps in PLAN["permutation_seeds"] if permute else []:
        rng = np.random.default_rng(ps)
        out = w.copy()
        for g in np.unique(group):
            idx = np.flatnonzero(group==g)
            levels = np.array_split(idx[np.argsort(gaps[idx],kind="stable")],4)
            fallback = min(map(len,levels)) < PLAN["permutation_min_stratum"]
            for subset in [idx] if fallback else levels:
                out[subset] = rng.permutation(w[subset])
            diagnostics.append(dict(permutation=ps,group=int(g),fallback=fallback,count=len(idx)))
            assert np.array_equal(np.sort(out[idx]),np.sort(w[idx]))
        permutations[ps] = out
    return dense,w,p,permutations,canonical,diagnostics


def tensors(split, mode, scale, device):
    ds=_UCOGLTorchDataset(split,mode)
    raw=default_collate([ds[i] for i in range(len(ds))])
    x=tuple(raw[k].to(device) for k in ("history","condition","time_position"))
    descriptors={k:v.to(device) for k,v in raw["descriptors"].items()}
    return x,descriptors,torch.as_tensor(split.dist_pooled/scale,device=device)


def schedule(gids, seed, epochs, *, training, global_triplets=False):
    sampler=ConditionGroupBatchSampler(gids,BASE["training"]["groups_per_batch"],shuffle=training,seed=seed)
    result=[]
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(seed+(0 if training else 100000))
        for epoch in range(1,epochs+1):
            sampler.set_epoch(epoch)
            batches=[]
            for batch in sampler:
                ids=np.asarray(batch)
                sc=BASE["loss"]["triplets_per_batch"]
                trip=(sample_global_triplets(len(ids),sc,torch.device("cpu")) if global_triplets else
                      sample_within_condition_triplets(torch.as_tensor(gids[ids]),sc))
                batches.append((ids,np.array([x.numpy() for x in trip])))
            result.append(batches)
    return result


def make_model(bundle):
    m=BASE["model"]
    return DGCE(num_variables=bundle.num_variables,history_length=bundle.history_length,condition_dim=bundle.condition_dim,
                descriptor_dims={k:v.shape[1] for k,v in bundle.train.descriptors_norm.items()},
                hidden_dim=m["hidden_dim"],num_heads=m["num_heads"],num_layers=m["num_layers"],
                patch_size=m["patch_size"],patch_stride=m["patch_stride"],dropout=m["dropout"])


def prepare(timetable, bank, method, ps, mean, fraction, device):
    lookup,raw,p,permutations,*_=bank
    weights = (permutations.get(ps,raw)/mean if method in ("A3","A4") else
               (raw>0)/fraction if method=="A5" else np.ones_like(raw) if method=="A1" else raw)
    epochs=[]
    for epoch in timetable:
        batches=[]
        for idx,(i,j,k) in epoch:
            ids=lookup[idx[i],idx[j],idx[k]]
            if method not in ("M1","DGCE-FDAR") and np.any(ids<0):
                raise RuntimeError("Schedule contains a non-within triplet")
            labels=np.where(j<k,p[ids],1-p[ids])
            if method not in ("M1","DGCE-FDAR"):
                labels=np.where(idx[j]<idx[k],p[ids],1-p[ids])
            values=(idx,i,j,k,labels,weights[ids])
            batches.append(tuple(torch.as_tensor(val,device=device) for val in values))
        epochs.append(batches)
    return epochs


def compute_loss(model, token, fdar, data, record, method):
    x, descriptors, dense = data
    idx,i,j,k,labels,w=record
    output=model.encode(*(v[idx] for v in x))
    ds={key:v[idx] for key,v in descriptors.items()}
    pt=dense[idx][:,idx]
    if method=="DGCE-FDAR":
        return fdar(output,ds,pt)["total_loss"],torch.ones_like(w)
    ltok=token(output,ds,pt)["token_loss"]
    z=_embedding_distances(output["embedding"])
    delta=z[i,k]-z[i,j]
    if method in ("A0","M1"):
        diff=pt[i,k]-pt[i,j]
        valid=diff.abs()>BASE["loss"]["hinge_min_gap"]
        loss=(F.relu(BASE["loss"]["hinge_margin"]-torch.sign(diff)*delta)*valid).sum()/valid.sum().clamp_min(1)
        return ltok+loss,valid.to(torch.float32)
    rank=(w*F.binary_cross_entropy_with_logits(delta/HP["tau_temp"],labels,reduction="none")).mean()
    return ltok+rank,w


def geometry(embedding,split,w1=None):
    result=compute_v221_geometry_metrics(embedding,split.dist_pooled,split.group_id,compute_local_w1=False)
    z=cdist(embedding,embedding)
    np.fill_diagonal(z,np.inf)
    same=split.group_id[:,None]==split.group_id
    o=np.where(same,split.dist_pooled,np.inf)
    np.fill_diagonal(o,np.inf)
    pick=np.argsort(np.where(same,z,np.inf),axis=1)[:,:3]
    truth=np.argsort(o,axis=1)[:,:3]
    local=np.take_along_axis(o,pick,axis=1).mean()
    result["within_c_local_dist@3"]=float(local)
    result["within_c_local_regret@3"]=float(local-np.take_along_axis(o,truth,axis=1).mean())
    if w1 is not None:
        result["within_c_local_w1@3"]=float(np.take_along_axis(w1,pick,axis=1).mean())
    return result


def w1_table(bundle):
    raw=bundle.test.mc_futures_eval[:,:64]
    norm=(raw/bundle.scales).reshape(len(raw),64,-1)
    a,b=np.triu_indices(len(norm),1)
    same=bundle.test.group_id[a]==bundle.test.group_id[b]
    a,b=a[same],b[same]
    dd=np.zeros((len(norm),len(norm)))
    dd[a,b]=dd[b,a]=exact_w1_pairs(norm,a,b,max_workers=4)
    return dd


def train(bundle,case,ts,path,device,tr,va,train_plan,val_plan,tr_bank,va_bank,wt):
    if (path/"metrics.json").is_file() and (path/"best_model.pt").is_file():
        return
    method,permutation=case
    path.mkdir(parents=True,exist_ok=True)
    torch.cuda.synchronize(device)
    torch.cuda.reset_peak_memory_stats(device)
    clock=perf_counter()
    set_seed(ts)
    mean=float(tr_bank[1].mean())
    fraction=float((tr_bank[1]>0).mean())
    if mean<=0 or fraction<=0:
        raise RuntimeError("Training reliability has no active entries")
    tr_plan=prepare(train_plan,tr_bank,method,permutation,mean,fraction,device)
    va_plan=prepare(val_plan,va_bank,method,None,mean,fraction,device)[0]
    model=make_model(bundle).to(device)
    token=FDARLoss(lambda_token=1.,lambda_rank=0.,lambda_dist=0.).to(device)
    fdar=FDARLoss(lambda_dist=.2,ranking_margin=.15,ranking_min_gap=.10,ranking_triplets_per_batch=256).to(device)
    tc=BASE["training"]
    opt=torch.optim.AdamW(model.parameters(),lr=tc["lr"],weight_decay=tc["weight_decay"])
    sch=torch.optim.lr_scheduler.CosineAnnealingLR(opt,PLAN["epochs"],eta_min=tc["min_lr"])
    ds=_UCOGLTorchDataset(bundle.validation,bundle.task_mode)
    best,epoch_best,state=-np.inf,None,None
    records=[]
    for epoch,batches in enumerate(tr_plan,1):
        torch.cuda.synchronize(device)
        torch.cuda.reset_peak_memory_stats(device)
        tic=perf_counter()
        model.train()
        logs=[]
        for batch in batches:
            opt.zero_grad(set_to_none=True)
            loss,weight=compute_loss(model,token,fdar,tr,batch,method)
            loss.backward()
            grad=torch.nn.utils.clip_grad_norm_(model.parameters(),tc["grad_clip"])
            opt.step()
            logs.append((loss.detach(),grad.detach(),weight.detach()))
        sch.step()
        model.eval()
        with torch.no_grad():
            vl=torch.stack([compute_loss(model,token,fdar,va,x,method)[0] for x in va_plan]).mean()
            ve=_encode_split(model,ds,device)
        score=geometry(ve,bundle.validation)["within_c_spearman"]
        if score>best+1e-5:
            best,epoch_best=score,epoch
            state={key:v.detach().cpu().clone() for key,v in model.state_dict().items()}
        all_w=torch.cat([w for _,_,w in logs]).float()
        sw=all_w.sum()
        ess=float(sw**2/all_w.square().sum().clamp_min(1e-12))
        torch.cuda.synchronize(device)
        records.append(dict(epoch=epoch,steps=len(batches),active_fraction=float((all_w>0).float().mean()),
            mean_weight=float(all_w.mean()),weight_variance=float(all_w.var(unbiased=False)),ess=ess,
            loss=float(torch.stack([l for l,_,_ in logs]).mean()),grad_norm=float(torch.stack([g for _,g,_ in logs]).mean()),
            validation_loss=float(vl),validation_spearman=score,runtime=perf_counter()-tic,
            gpu_memory=torch.cuda.max_memory_allocated(device)))
    if state is None:
        raise RuntimeError("No valid validation checkpoint")
    model.load_state_dict(state)
    for part in ("train","validation","test"):
        emb=_encode_split(model,_UCOGLTorchDataset(getattr(bundle,part),bundle.task_mode), device)
        np.save(path/f"{part}_embeddings.npy",emb)
    test=geometry(emb,bundle.test,wt)
    torch.save({"model_state_dict":state,"epoch":epoch_best,"dataset_hash":bundle.cache_key,"method":method},path/"best_model.pt")
    pd.DataFrame(records).to_csv(path/"train_history.csv",index=False)
    save_json(path/"metrics.json",dict(method=method,permutation=permutation,train_seed=ts, data_seed=bundle.data_seed,
                mechanism=bundle.mechanism,task_mode=bundle.task_mode,dataset_hash=bundle.cache_key,trained_steps=sum(x["steps"] for x in records),
                best_epoch=epoch_best,training_weight_mean=mean,training_active_fraction=fraction,
                runtime=perf_counter()-clock,device=torch.cuda.get_device_name(device),git_commit=git("rev-parse","HEAD"),**test))


def capture(stage,ident,device,controls, only_train_seed=None):
    seed,mechanism,mode=ident
    cell=cell_path(stage,seed,mode)
    bundle=load_bundle(seed,mechanism,mode)
    scale=bundle.dist_norm_factor
    tr,va=(tensors(split,mode,scale,device) for split in (bundle.train,bundle.validation))
    tr_bank=supervision(bundle.train,scale,device,True)
    va_bank=supervision(bundle.validation,scale,device,False)
    cell.mkdir(parents=True,exist_ok=True)
    if not (cell/"weights.npz").exists():
        _,w,p,sh,rows,fallback=tr_bank
        np.savez_compressed(cell/"weights.npz",triplets=rows,original=w,p_hat=p,**{f"shuffle_{k}":v for k,v in sh.items()})
        save_json(cell/"split.json",dict(dataset=bundle.provenance,dataset_hash=bundle.cache_key,
                    split_sizes={k:len(getattr(bundle,k).group_id) for k in ("train","validation","test")},
                    permutation_diagnostics=fallback))
    wt=w1_table(bundle)
    for ts in PLAN[f"{stage}_train_seeds"]:
        if only_train_seed is not None and ts!=only_train_seed:
            continue
        original=schedule(bundle.train.group_id,ts,PLAN["epochs"],training=True)
        valid=schedule(bundle.validation.group_id,ts,1,training=False)
        for case in cases(controls):
            method,ps=case
            gl=method=="M1"
            tp=schedule(bundle.train.group_id,ts,PLAN["epochs"],training=True,global_triplets=True) if gl else original
            vp=schedule(bundle.validation.group_id,ts,1,training=False,global_triplets=True) if gl else valid
            path=run_path(cell,ts,*case)
            train(bundle,case,ts,path,device,tr,va,tp,vp,tr_bank,va_bank,wt)
            print(stage,mechanism,mode,seed,ts,method,ps,flush=True)


def main():
    p=argparse.ArgumentParser()
    p.add_argument("stage",choices=("pilot","formal","controls"))
    p.add_argument("--worker",type=int,default=0)
    p.add_argument("--workers",type=int,default=1)
    a=p.parse_args()
    assert git("branch","--show-current")=="ucogl-d1-d2-diagnostic"
    assert git("diff","--name-only",PLAN["baseline"],"--","fdgnet","reports/ucogl_final_validation","outputs/ucogl_final_validation")==""
    stage="formal" if a.stage=="controls" else a.stage
    torch.set_num_threads(1)
    device=torch.device("cuda:0")
    torch.empty(1,device=device)
    started=perf_counter()
    failures=[]
    selected=data_cells(stage)[a.worker::a.workers]
    for ident in selected:
        try:
            capture(stage,ident,device,a.stage=="controls")
        except Exception:
            failure=dict(cell=ident,traceback=traceback.format_exc())
            failures.append(failure)
            save_json(D1/a.stage/f"failures/{ident[0]}_{ident[2]}_{a.worker}.json",failure)
            print(failure,flush=True)
    save_json(D1/a.stage/f"worker_{a.worker}.json",dict(completed=not failures,processed=len(selected),failed_runs=failures,
             runtime=perf_counter()-started,device=torch.cuda.get_device_name(device),python=platform.python_version(),torch=torch.__version__))
    if failures:
        raise RuntimeError(f"{len(failures)} failed cells")


if __name__=="__main__":
    main()
