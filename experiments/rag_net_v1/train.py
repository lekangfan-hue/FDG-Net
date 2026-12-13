"""Five-method integration test only. Run after statistical_analysis."""
from dataclasses import replace
import json
import os
import time
import numpy as np
import pandas as pd
import torch

from experiments.v2_3_finite_sample_geometry.design import save_archive
from fdgnet.rag_net.training import embeddings, fit
from .common import (CONFIG, SPEC, REL, OUT, SMOKE as S, digest, utc, git, write_json,
                     write_csv, signature)
from .build_supervision import (METHODS, panels, training_archive, raw_features, normalize,
                                split_signature)

DEST = OUT/"smoke"
CKPT = OUT/"checkpoints"
GATE = OUT/"statistics/gate_a.json"


def require_gate():
    gate = json.loads(GATE.read_text())
    sources = signature()
    if not (gate["passed"] and gate["config_sha"] == digest(SPEC)
            and gate["validation_sha"] == digest(REL/"validation.json")
            and gate["tests_sha"] == digest(OUT/"audit/pre_gate_pytest.txt")
            and gate["effects_sha"] == digest(OUT/"statistics/effects.csv")
            and all(sources.get(k)==v for k,v in gate["sources"].items())):
        raise RuntimeError("Gate A failed or its inputs have changed")


def verify_runs(frame):
    if set(frame.method) != set(METHODS) or set(frame.model_seed)!=set(S["model_seeds"]):
        raise ValueError("Incomplete test")
    shared = ["initialization","schedule","parameters","updates","skipped","train_sha256",
              "split_hash","M","R","B","C","anchors","triplets","history_windows","train_panels",
              "future_trajectories","future_draw_calls","normalization_trajectories","normalization_draw_calls"]
    for _,group in frame.groupby("model_seed"):
        if len(group)!=len(METHODS) or not group.method.is_unique or not group[shared].nunique().eq(1).all():
            raise ValueError("Unmatched methods")
    if frame.train_sha256.nunique()!=1 or frame.split_hash.nunique()!=1 or frame.skipped.sum()!=0:
        raise ValueError("Inconsistent data or skipped optimizer steps")


def train_all(archive, budget, device, split_hash):
    def tensor(a):
        return torch.as_tensor(a,dtype=torch.float32,device=device)
    x,c = map(tensor,normalize(archive["x"],archive["conditions"],archive))
    q = torch.as_tensor(archive["triples"],device=device)
    data_sha = digest(DEST/"train.npz")
    runs, logs, models = [], [], []
    for seed in S["model_seeds"]:
        for method in METHODS:
            y,w = (tensor(archive[method+suffix]) for suffix in ("_y","_w"))
            net,meta,log = fit(x,c,q,y,w,seed,S)
            if method=="RAG-Net" and seed==S["model_seeds"][0]:
                _,other,repeat = fit(x,c,q,y,w,seed,S)
                if other!=meta or log!=repeat:
                    raise AssertionError("Training replay mismatch")
                write_json(DEST/"replay.json",dict(method=method,model_seed=seed,identical=True,**meta))
            name = f"{method}_{seed}"
            checkpoint = CKPT/(name+".pt")
            torch.save(net.state_dict(),checkpoint)
            key = dict(method=method,model_seed=seed)
            pooled = w.detach().double().sum(1)
            ess = (pooled.sum(-1).square()/pooled.square().sum(-1).clamp_min(1e-20)).mean().item()
            runs.append(dict(**key,**meta,**budget,train_sha256=data_sha,split_hash=split_hash,
                             checkpoint_sha256=digest(checkpoint),ess=ess,
                             coverage=(pooled>0).double().mean().item()))
            logs.extend(dict(**key,**row) for row in log)
            models.append((key,name,net))
            print(name,meta["updates"],meta["mean_loss"],flush=True)
    runs = pd.DataFrame(runs)
    verify_runs(runs)
    write_csv(DEST/"runs.csv",runs)
    write_csv(DEST/"training_log.csv",pd.DataFrame(logs))
    return models


def main():
    require_gate()
    start,clock = utc(),time.perf_counter()
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG",":4096:8")
    device = torch.device("cuda:0")
    gpu = torch.cuda.get_device_name(device)
    if "4090" not in gpu:
        raise RuntimeError(gpu)
    torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.benchmark = False
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.cuda.reset_peak_memory_stats(device)
    DEST.mkdir(exist_ok=True,parents=True)
    CKPT.mkdir(exist_ok=True,parents=True)
    train = panels("train")
    archive,scale,budget = training_archive(train,device)
    save_archive(DEST/"train.npz",**archive)
    test = [replace(b,scales=archive["scales"]) for b in panels("test")]
    split_hash = split_signature(train,test)
    write_json(DEST/"split.json",dict(train=[b.key for b in train],test=[b.key for b in test],
                                     scale=scale,budget=budget,split_hash=split_hash))
    models = train_all(archive,budget,device,split_hash)
    # No test targets are created until all ten runs and the replay are finished.
    from .evaluate import make_targets, metrics
    targets,info = make_targets(test,device)
    save_archive(DEST/"test_reference.npz",**targets)
    write_json(DEST/"references.json",info)
    x,c = [torch.as_tensor(a,dtype=torch.float32,device=device)
           for a in normalize(*raw_features(test),archive)]
    rows, zs = [], {}
    with torch.no_grad():
        for key,name,model in models:
            z = embeddings(model,x,c).cpu().numpy()
            np.testing.assert_allclose(np.linalg.norm(z,axis=-1),1,atol=1e-5)
            zs[name] = z
            rows.extend(dict(**key,**record) for record in metrics(z,targets))
    save_archive(DEST/"embeddings.npz",**zs)
    frame = pd.DataFrame(rows)
    assert len(frame) == len(models)*len(test) and frame[S["primary_metric"]].notna().all()
    write_csv(DEST/"panel_metrics.csv",frame)
    columns = [S["primary_metric"],"within_condition_spearman","kendall_tau","near_tie_error",
               "stable_near_tie_error","small_gap_error","medium_gap_error","large_gap_error"]
    # Average model repeats inside each data seed. No inferential tests in this smoke run.
    data = frame.groupby(["method","data_seed"])[columns].mean().reset_index()
    write_csv(DEST/"data_seed_metrics.csv",data)
    result = data.groupby("method")[columns].mean().loc[list(METHODS)].reset_index()
    write_csv(DEST/"summary.csv",result)
    print(result.to_string(index=False))
    write_json(DEST/"run.json",dict(completed=True,git_sha=git("rev-parse","HEAD"),started=start,
        ended=utc(),elapsed_seconds=time.perf_counter()-clock,sources=signature(),gpu=gpu,
        physical_gpu=os.getenv("CUDA_VISIBLE_DEVICES"),torch=torch.__version__,numpy=np.__version__,
        gate_sha=digest(GATE),config_sha=digest(CONFIG/"smoke.yaml"),split_hash=split_hash,
        train_seeds=S["train_seeds"],test_seeds=S["test_seeds"],training_seeds=S["model_seeds"],
        runs=len(models),replays=1,matching_passed=True,peak_bytes=torch.cuda.max_memory_allocated(device),
        reference_passed=np.asarray(targets["reference_passed"]).tolist(),budget=budget,
        metrics_sha=digest(DEST/"panel_metrics.csv")))


if __name__=="__main__":
    main()
