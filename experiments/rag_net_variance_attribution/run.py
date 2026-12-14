"""Pilot and formal training. A failed reference stops inference and preserves its evidence."""
import argparse
import json
import os
from time import perf_counter
import numpy as np
import pandas as pd
import torch
from torch.optim.optimizer import register_optimizer_step_pre_hook

from experiments.rag_net_v1.build_supervision import normalize,raw_features
from experiments.rag_net_v1.common import digest,git,utc,write_csv,write_json
from experiments.rag_net_v1.train import require_gate
from experiments.rag_net_phase5.design import test_reference
from experiments.rag_net_v1.evaluate import metrics
from experiments.v2_3_finite_sample_geometry.design import save_archive
from fdgnet.rag_net.training import fit,embeddings
from fdgnet.rag_net.variance_attribution import METHODS
from .design import (DEST, PILOT, PLAN, SPEC, SEEDS, training_data, split, sample_roots,
                     reference_roots, signature, label_hash)
from .verify_run import verify_runs,verify_receipt,verify_metrics,recover,validate_reference


def train_once(x,c,q,y,w,seed,settings):
    first = []
    def observe(optimizer,args,kwargs):
        if not first:
            first.append(torch.cat([p.grad.detach().flatten() for group in optimizer.param_groups
                                    for p in group["params"] if p.grad is not None]).cpu().numpy())
    handle = register_optimizer_step_pre_hook(observe)
    try:
        net,meta,log = fit(x,c,q,y,w,seed,settings)
    finally:
        handle.remove()
    gradient = first[0]
    assert len(gradient)==meta["parameters"] and np.isfinite(gradient).all()
    return net,meta,log,gradient


def execute(seed,device,commit):
    pilot = seed==PILOT
    base = DEST/("pilot" if pilot else "replicates")/str(seed)
    base.mkdir(parents=True,exist_ok=True)
    if (base/"run.json").exists():
        record,_ = verify_receipt(base)
        assert record["commit"]==commit
        print(seed,"verified existing",flush=True)
        return
    clock,started = perf_counter(),utc()
    sources = signature()
    train,test,split_hash = split(seed)
    data,budget = training_data(train,device,seed)
    assert sample_roots(data).isdisjoint(reference_roots(test))
    save_archive(base/"train.npz",**data)
    train_sha = digest(base/"train.npz")
    print(seed,"supervision ready",round(perf_counter()-clock,1),flush=True)
    def tensor(a):
        return torch.as_tensor(a,dtype=torch.float32,device=device)
    x,c = map(tensor,normalize(data["x"],data["conditions"],data))
    q = torch.as_tensor(data["triples"],device=device)
    y = tensor(data["labels"])
    rows,steps,models,gradients = [],[],{},{}
    replay = []
    for model_seed in PLAN["model_seeds"]:
        for method in METHODS:
            tag = f"{method}_{model_seed}"
            w = tensor(data[method])
            net,meta,history,grad = train_once(x,c,q,y,w,model_seed,PLAN)
            if pilot:
                _,other,repeat,g = train_once(x,c,q,y,w,model_seed,PLAN)
                assert meta==other and history==repeat
                np.testing.assert_array_equal(grad,g)
                replay.append(tag)
            path = base/(tag+".pt")
            torch.save(net.state_dict(),path)
            gradients[tag] = grad
            models[tag] = net
            identity = dict(data_seed=seed,method=method,model_seed=model_seed)
            rows.append(dict(**identity,**meta,**budget,train_sha=train_sha,split_hash=split_hash,
                             label_sha=label_hash(data),checkpoint_sha=digest(path)))
            steps.extend(dict(**identity,**row) for row in history)
    runs = pd.DataFrame(rows)
    verify_runs(runs,budget)
    write_csv(base/"runs.csv",runs)
    write_csv(base/"steps.csv",pd.DataFrame(steps))
    save_archive(base/"gradients.npz",**gradients)
    if pilot:
        write_json(base/"replay.json",dict(identical_steps_states_and_gradients=replay))
    targets,checks = test_reference(test,data,device)
    write_json(base/"reference.json",checks)
    save_archive(base/"reference.npz",**targets,reference_roots=sorted(reference_roots(test)))
    validate_reference(targets)
    x,c = map(tensor,normalize(*raw_features(test),data))
    scores,vectors = [],{}
    with torch.no_grad():
        for row in runs.itertuples():
            tag = f"{row.method}_{row.model_seed}"
            z = embeddings(models[tag],x,c).cpu().numpy()
            np.testing.assert_allclose(np.linalg.norm(z,axis=-1),1,atol=1e-5)
            np.testing.assert_array_equal(z,recover(base/(tag+".pt"),x,c,row.final_state))
            vectors[tag] = z
            scores.extend(dict(data_replication=seed,method=row.method,model_seed=row.model_seed,
                               **item) for item in metrics(z,targets))
    save_archive(base/"embeddings.npz",**vectors)
    write_csv(base/"panel_metrics.csv",pd.DataFrame(scores))
    verify_metrics(base,runs)
    assert sources==signature()
    write_json(base/"run.json",dict(complete=True,pilot=pilot,seed=seed,commit=commit,
        sources=sources,config_sha=digest(SPEC),train_sha=train_sha,split_hash=split_hash,
        started=started,finished=utc(),seconds=perf_counter()-clock,
        device=torch.cuda.get_device_name(device),physical_gpu=os.environ.get("CUDA_VISIBLE_DEVICES"),
        torch=torch.__version__,numpy=np.__version__,model_seeds=PLAN["model_seeds"],budget=budget,
        updates=int(runs.updates.sum()),models=len(rows),checkpoints_reloaded=len(rows),
        train_keys=[p.key for p in train],test_keys=[p.key for p in test],
        em_fits=data["em_iterations"].size,max_steps=int(data["em_iterations"].max()),
        max_residual=float(data["em_residual"].max()),cv=data["cv"],
        reference_passed=int(targets["reference_passed"].sum()),
        files={p.name:digest(p) for p in sorted(base.iterdir()) if p.is_file()}))
    print(seed,"complete",round(perf_counter()-clock,1),flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pilot",action="store_true")
    parser.add_argument("--shard",type=int,default=0)
    parser.add_argument("--shards",type=int,default=1)
    args = parser.parse_args()
    if not __debug__ or not 0<=args.shard<args.shards<=len(SEEDS):
        parser.error("Check assertions and shard range")
    require_gate()
    commit = git("rev-parse","HEAD")
    assert not git("diff","--name-only","HEAD","--","fdgnet","experiments","tests","configs")
    assert not git("diff","--name-only",PLAN["base"],"HEAD","--","fdgnet","experiments","configs",
                   ":(exclude)fdgnet/rag_net/variance_attribution.py",
                   ":(exclude)experiments/rag_net_variance_attribution",
                   ":(exclude)configs/RAG-Net/u_variance_attribution.yaml")
    audit = json.loads((DEST/"seed_audit.json").read_text())
    assert audit["hits"]==0 and audit["base"]==PLAN["base"]
    if not args.pilot:
        base = DEST/"pilot"/str(PILOT)
        record,_ = verify_receipt(base)
        assert record["reference_passed"]==20
        assert len(json.loads((base/"replay.json").read_text())["identical_steps_states_and_gradients"])==14
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG",":4096:8")
    torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.benchmark = False
    torch.backends.cuda.matmul.allow_tf32 = torch.backends.cudnn.allow_tf32 = False
    torch.set_num_threads(1)
    device = torch.device("cuda:0")
    assert "4090" in torch.cuda.get_device_name(device)
    for seed in ([PILOT] if args.pilot else list(SEEDS)[args.shard::args.shards]):
        execute(seed,device,commit)


if __name__=="__main__":
    main()
