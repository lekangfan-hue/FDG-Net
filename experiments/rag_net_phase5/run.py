"""Repeat the complete training and held-out evaluation, paired within each data seed."""
import argparse
import json
import os
from time import perf_counter

import numpy as np
import pandas as pd
import torch

from experiments.rag_net_v1.build_supervision import normalize, raw_features
from experiments.rag_net_v1.common import digest, git, utc, write_csv, write_json
from experiments.rag_net_v1.evaluate import metrics
from experiments.rag_net_v1.train import GATE, require_gate
from experiments.v2_3_finite_sample_geometry.design import save_archive
from fdgnet.rag_net.training import embeddings, fit
from .design import (DEST, METHODS, PILOT, PLAN, SEEDS, SPEC, TRAINING, fingerprint,
                     make_split, test_reference, training_supervision)


def check_runs(runs, budget):
    expected = len(METHODS)*len(PLAN["model_seeds"])
    updates = PLAN["epochs"] * ((budget["train_panels"]+PLAN["panels_per_batch"]-1)
                                //PLAN["panels_per_batch"])
    assert len(runs)==expected
    assert set(runs.model_seed)==set(PLAN["model_seeds"])
    for _, data in runs.groupby("model_seed"):
        assert set(data.method)==set(METHODS) and data.method.is_unique
        assert data[["initialization","schedule","parameters"]].nunique().eq(1).all()
    assert runs.updates.eq(updates).all() and runs.skipped.eq(0).all()
    assert runs.train_sha.nunique()==runs.split_hash.nunique()==1
    for key,value in budget.items():
        assert runs[key].eq(value).all()


def execute(seed, is_pilot, device, sources):
    base = DEST / ("pilot" if is_pilot else "replicates") / str(seed)
    receipt = base / "run.json"
    parameters = dict(data_replication=seed, pilot=is_pilot, sources=sources,
                      config_sha=digest(SPEC),gate_sha=digest(GATE))
    if receipt.exists():
        record = json.loads(receipt.read_text())
        assert all(record[k]==v for k,v in parameters.items()) and record["complete"]
        for name, checksum in record["files"].items():
            assert digest(base/name)==checksum
        print(seed,"verified existing",flush=True)
        return
    base.mkdir(parents=True,exist_ok=True)
    clock, started = perf_counter(), utc()
    train,test,split_hash = make_split(seed,is_pilot)
    archive,scale,budget = training_supervision(train,device)
    save_archive(base/"train.npz",**archive)
    train_sha = digest(base/"train.npz")
    torch.cuda.reset_peak_memory_stats(device)
    print(seed,"supervision ready",round(perf_counter()-clock,1),"seconds",flush=True)

    def tensor(a):
        return torch.as_tensor(a,dtype=torch.float32,device=device)

    x,c = map(tensor,normalize(archive["x"],archive["conditions"],archive))
    q = torch.as_tensor(archive["triples"],device=device)
    rows, models, step_records = [], {}, []
    for model_seed in PLAN["model_seeds"]:
        for method in METHODS:
            tag = f"{method}_{model_seed}"
            y,w = (tensor(archive[method+s]) for s in ("_y","_w"))
            model,meta,steps = fit(x,c,q,y,w,model_seed,TRAINING)
            if is_pilot and method=="RAG-Net" and model_seed==PLAN["model_seeds"][0]:
                _, again, log = fit(x,c,q,y,w,model_seed,TRAINING)
                assert meta==again and steps==log
            models[tag] = model
            path = base/(tag+".pt")
            torch.save(model.state_dict(),path)
            pooled = w.detach().double().sum(1)
            ess = pooled.sum(-1).square()/pooled.square().sum(-1).clamp_min(1e-20)
            key = dict(data_replication=seed,method=method,model_seed=model_seed)
            rows.append(dict(**key,**meta,**budget,split_hash=split_hash,train_sha=train_sha,
                             ess=ess.mean().item(),coverage=(pooled>0).double().mean().item(),
                             checkpoint_sha=digest(path)))
            step_records.extend(dict(**key,**r) for r in steps)
    runs = pd.DataFrame(rows)
    check_runs(runs,budget)
    write_csv(base/"runs.csv",runs)
    write_csv(base/"steps.csv",pd.DataFrame(step_records))
    print(seed,"models ready",round(perf_counter()-clock,1),"seconds",flush=True)
    # Keep the held-out reference out of the entire optimization and model selection.
    targets, reference_reports = test_reference(test,archive,device)
    save_archive(base/"reference.npz",**targets)
    write_json(base/"reference.json",reference_reports)
    x,c = map(tensor,normalize(*raw_features(test),archive))
    results, vectors = [], {}
    with torch.no_grad():
        for row,(tag,model) in zip(rows,models.items()):
            z = embeddings(model,x,c).cpu().numpy()
            np.testing.assert_allclose(np.linalg.norm(z,axis=-1),1,atol=1e-5)
            vectors[tag] = z
            results.extend(dict(data_replication=seed,method=row["method"],
                                model_seed=row["model_seed"],**panel) for panel in metrics(z,targets))
    scores = pd.DataFrame(results)
    assert len(scores)==len(rows)*len(test)
    assert scores[PLAN["primary_metric"]].notna().all()
    write_csv(base/"panel_metrics.csv",scores)
    save_archive(base/"embeddings.npz",**vectors)
    reference_fails = int((~targets["reference_passed"]).sum())
    write_json(receipt,dict(**parameters,complete=True,started=started,ended=utc(),
        elapsed_seconds=perf_counter()-clock,commit=git("rev-parse","HEAD"),torch=torch.__version__,
        numpy=np.__version__,gpu=torch.cuda.get_device_name(device),cuda_device=os.getenv("CUDA_VISIBLE_DEVICES"),
        model_seeds=PLAN["model_seeds"],split_hash=split_hash,
        train_keys=[bank.key for bank in train],test_keys=[bank.key for bank in test],
        budget=budget,scale=scale,models=len(rows),em_fits=archive["em_iterations"].size,
        em_max_steps=int(archive["em_iterations"].max()),em_failures=0,reference_failures=reference_fails,
        peak_bytes=torch.cuda.max_memory_allocated(device),
        files={p.name:digest(p) for p in sorted(base.iterdir()) if p.is_file() and p!=receipt}))
    print(seed,"complete",round(perf_counter()-clock,1),"seconds","reference failures",reference_fails,flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pilot", action="store_true")
    parser.add_argument("--shard", type=int, default=0)
    parser.add_argument("--shards", type=int, default=1)
    args = parser.parse_args()
    if not 0<=args.shard<args.shards<=len(SEEDS):
        parser.error("Invalid shard")
    if not __debug__:
        raise RuntimeError("Run without Python optimization")
    require_gate()
    sources = fingerprint()
    if not args.pilot:
        pilot = json.loads((DEST/"pilot"/str(PILOT)/"run.json").read_text())
        assert pilot["complete"] and pilot["sources"]==sources and pilot["gate_sha"]==digest(GATE)
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG",":4096:8")
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    torch.backends.cuda.matmul.allow_tf32 = torch.backends.cudnn.allow_tf32 = False
    device = torch.device("cuda:0")
    if "4090" not in torch.cuda.get_device_name(device):
        raise RuntimeError("This run requires an RTX 4090")
    jobs = [PILOT] if args.pilot else list(SEEDS)[args.shard::args.shards]
    for seed in jobs:
        execute(seed,args.pilot,device,sources)


if __name__ == "__main__":
    main()
