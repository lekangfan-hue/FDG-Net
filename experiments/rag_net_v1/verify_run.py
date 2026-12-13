"""Post-run evidence check. Load every checkpoint without optimizing."""
import json
import os
import hashlib
import platform
import subprocess
from pathlib import Path
import numpy as np
import pandas as pd
import torch

from fdgnet.rag_net.model import RAGNet
from fdgnet.rag_net.training import embeddings, state_digest
from .build_supervision import panels, normalize, raw_features, split_signature
from .common import (SMOKE as S, OUT, REL, CFG, ROOT, SPEC, CONFIG, SOURCE, NAMES, digest, git, utc,
                     write_csv, write_json)
from .evaluate import metrics
from .train import DEST, GATE, CKPT, require_gate, verify_runs


def load(path):
    return json.loads(path.read_text())


def check_sources(record,commit):
    for path,sha in record["sources"].items():
        code = subprocess.check_output(["git","show",commit+":"+path],cwd=ROOT)
        if digest(ROOT/path)!=sha or hashlib.sha256(code).hexdigest()!=sha:
            raise RuntimeError("Source mismatch for "+path)


def check_inputs(validation):
    roots = set()
    selection = []
    for panel in validation["panels"]:
        name = panel["name"]+".npz"
        for source,sha in [(SOURCE/"panels"/name,"input_sha256"),(REL/"repeat"/name,"repeat_sha256"),
                           (OUT/"supervision"/name,"supervision_sha256")]:
            assert digest(source)==panel[sha]
            with np.load(source) as f:
                if sha=="supervision_sha256":
                    assert not set(f.files) & {"truth_gap","stable","bins","oracle_weights","reference_distance"}
                    assert f["weights"].shape==(20,11,2,168)
                    weights = f["weights"]
                    assert ((weights>=0)&(weights<=1)).all()
                    w = weights[:,list(f["methods"]).index("cantelli_cross_fitted")]
                    full = f["full_label"]
                    split = f["split_labels"]
                    # When the halves agree, both labels equal the full-mean sign.
                    # Otherwise neither term contributes. This is an equality for every model.
                    assert np.array_equal(w*split,w*full)
                    rejected = w.sum(1)==0
                    assert np.array_equal(rejected,split[:,0]*split[:,1]<=0)
                    with np.load(REL/"panels"/(panel["name"]+"_diagnostics.npz")) as diag:
                        truth = np.sign(diag["truth_gap"])
                        near = diag["bins"]==0
                        stable = diag["stable"]
                    right = (full[:,0]==truth)
                    for scope,mask in (("all",truth!=0),("Near-tie",near),("Stable Near-tie",stable & near)):
                        for pos,(m,r) in enumerate(f["allocation"]):
                            dropped = rejected[pos] & mask
                            selection.append(dict(**NAMES[panel["name"]],M=m,R=r,scope=scope,
                                n=mask.sum(),rejected=dropped.sum(),pooled_correct=(right[pos]&mask).sum(),
                                rejected_pooled_correct=(right[pos]&dropped).sum(),
                                pooled_ties=((full[pos,0]==0)&mask).sum()))
                else:
                    assert f["em_converged"].all()
                    for k in ("history_stream_roots","future_stream_roots"):
                        roots.update(f[k].ravel())
    assert len(roots)==160000
    write_csv(OUT/"statistics/selection.csv",pd.DataFrame(selection))
    return len(roots)


def check_network():
    runs = pd.read_csv(DEST/"runs.csv")
    verify_runs(runs)
    training, test = panels("train"), panels("test")
    assert runs.split_hash.eq(split_signature(training,test)).all()
    assert runs.train_sha256.eq(digest(DEST/"train.npz")).all()
    assert load(DEST/"replay.json")["identical"]
    with np.load(DEST/"train.npz") as src:
        x,c = [torch.as_tensor(a,dtype=torch.float32,device="cuda:0")
               for a in normalize(*raw_features(test),src)]
        for v,k in zip(raw_features(training),("x","conditions")):
            np.testing.assert_array_equal(v,src[k])
    actual = []
    with np.load(DEST/"embeddings.npz") as saved, np.load(DEST/"test_reference.npz") as targets, torch.no_grad():
        for row in runs.itertuples():
            stem = f"{row.method}_{row.model_seed}"
            path = CKPT/(stem+".pt")
            assert digest(path)==row.checkpoint_sha256
            net = RAGNet(x.shape[-1],x.shape[-2],c.shape[-1],S["embedding_dim"],S["encoder"])
            net.load_state_dict(torch.load(path,weights_only=True,map_location="cpu"))
            assert state_digest(net)==row.final_state
            z = embeddings(net.to("cuda:0").eval(),x,c).cpu().numpy()
            np.testing.assert_array_equal(z,saved[stem])
            actual.extend(dict(method=row.method,model_seed=row.model_seed,**rec) for rec in metrics(z,targets))
    pd.testing.assert_frame_equal(pd.DataFrame(actual),pd.read_csv(DEST/"panel_metrics.csv"),atol=1e-12,rtol=1e-12)
    return len(runs),len(actual)


def main():
    if not __debug__:
        raise RuntimeError("Run without Python optimization")
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG",":4096:8")
    torch.use_deterministic_algorithms(True)
    torch.backends.cuda.matmul.allow_tf32 = torch.backends.cudnn.allow_tf32 = False
    assert "4090" in torch.cuda.get_device_name(0)
    require_gate()
    gate,run,valid = map(load,[GATE,DEST/"run.json",REL/"validation.json"])
    assert run["gate_sha"]==digest(GATE) and run["config_sha"]==digest(CONFIG/"smoke.yaml")
    assert run["metrics_sha"]==digest(DEST/"panel_metrics.csv")
    assert valid["split_hash"]==gate["split_hash"] and run["split_hash"]==load(DEST/"split.json")["split_hash"]
    for record in [gate,valid,run]:
        check_sources(record,run["git_sha"])
    assert "47 passed" in (OUT/"audit/all_pytest.txt").read_text()
    n_roots = check_inputs(valid)
    models,rows = check_network()
    excluded = {"manifest.json","artifact_index.csv"}
    files = [dict(path=str(p.relative_to(OUT)),size=p.stat().st_size,sha256=digest(p))
             for p in sorted(OUT.rglob("*")) if p.is_file() and not (p.parent==OUT and p.name in excluded)]
    write_csv(OUT/"artifact_index.csv",pd.DataFrame(files))
    config = {str(p.relative_to(ROOT)):digest(p) for p in (SPEC,CONFIG/"smoke.yaml",
              ROOT/"configs/trusted_r1/plan.json",ROOT/"configs/V2.3/factorial.yaml",
              ROOT/"configs/V2.3.2/theory_validation.yaml")}
    manifest = dict(project="RAG-Net V1.0",verified=utc(),phase_0_to_4="complete",gate_A="pass",
        branch=git("branch","--show-current"),theory_sha=CFG["theory_sha"],r1_sha=CFG["base_sha"],
        implementation_sha=run["git_sha"],precommit_stats_head=gate["git_sha"],
        archived_source_hashes_match_implementation=True,config_sha256=config,
        python=platform.python_version(),gpu=run["gpu"],torch=run["torch"],numpy=run["numpy"],
        scale_seed=CFG["scale_seed"],shuffle_seed=CFG["shuffle_seed"],statistics_seeds=gate["data_seeds"],
        statistics_split_hash=gate["split_hash"],training_seeds=S["model_seeds"],train_seeds=S["train_seeds"],
        test_seeds=S["test_seeds"],smoke_split_hash=run["split_hash"],statistical_cells=valid["cells"],
        unique_random_roots=n_roots,tests_passed=47,checkpoints_verified=models,
        panel_metrics_recomputed=rows,reference_checks=run["reference_passed"],smoke="completed",
        ablations={x:"not_run" for x in ("A1","A2","A3","A4")},gate_B_C_D="not_evaluated",
        figure_script="experiments/rag_net_v1/figures.py",file_count=len(files),
        artifact_index_sha256=digest(OUT/"artifact_index.csv"),gate_sha256=digest(GATE),
        r1_input_manifest_sha256=digest(OUT/"audit/r1_panels.csv"))
    write_json(OUT/"manifest.json",manifest)
    print("Verified",models,"checkpoints,",rows,"test rows,",n_roots,"distinct roots,",len(files),"files")


if __name__=="__main__":
    main()
