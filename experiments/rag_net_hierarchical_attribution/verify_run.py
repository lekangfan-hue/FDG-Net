"""Reconstruct each prediction from checkpoint and check evaluation output."""
import json
import numpy as np
import pandas as pd
import torch
from experiments.rag_net_v1.common import digest
from experiments.rag_net_v1.evaluate import metrics
from fdgnet.rag_net.model import RAGNet
from fdgnet.rag_net.training import embeddings, state_digest
from fdgnet.rag_net.hierarchical_attribution import METHODS
from .design import PLAN, signature, schedule
from hashlib import sha256


def verify_runs(frame,budget):
    assert set(frame.model_seed)==set(PLAN["model_seeds"])
    assert len(frame)==len(METHODS)*len(PLAN["model_seeds"])
    assert frame.updates.eq(PLAN["updates"]).all() and frame.skipped.eq(0).all()
    assert frame.parameters.eq(PLAN["parameters"]).all()
    for key,value in budget.items():
        assert frame[key].eq(value).all()
    assert frame[["data_seed","split_hash","train_sha","label_sha"]].nunique().eq(1).all()
    for s,g in frame.groupby("model_seed"):
        assert set(g.method)==set(METHODS) and g.method.is_unique
        assert g[["initialization","schedule"]].nunique().eq(1).all()
        assert g.schedule.eq(sha256(schedule(s).tobytes()).hexdigest()).all()


def recover(path,x,c,expected):
    model = RAGNet(x.shape[-1],x.shape[-2],c.shape[-1],PLAN["embedding_dim"],PLAN["encoder"])
    model.load_state_dict(torch.load(path,weights_only=True,map_location="cpu"))
    assert state_digest(model)==expected
    with torch.no_grad():
        return embeddings(model.to(x.device).eval(),x,c).cpu().numpy()


def validate_reference(targets):
    if not np.all(targets["reference_passed"]):
        raise RuntimeError("Reference check failed. Formal inference blocked.")


def verify_metrics(base,runs):
    recomputed = []
    with np.load(base/"embeddings.npz") as saved, np.load(base/"reference.npz") as targets:
        validate_reference(targets)
        for row in runs.itertuples():
            key = f"{row.method}_{row.model_seed}"
            assert digest(base/(key+".pt"))==row.checkpoint_sha
            recomputed.extend(dict(data_replication=row.data_seed,method=row.method,
                                   model_seed=row.model_seed,**item) for item in metrics(saved[key],targets))
    recorded = pd.read_csv(base/"panel_metrics.csv")
    pd.testing.assert_frame_equal(pd.DataFrame(recomputed),recorded,atol=1e-12,rtol=1e-12)
    assert recorded.groupby(["model_seed","method","mechanism"]).size().eq(4).all()
    return recorded


def verify_receipt(base):
    record = json.loads((base/"run.json").read_text())
    assert record["complete"] and record["sources"]==signature()
    for name,checksum in record["files"].items():
        assert digest(base/name)==checksum
    runs = pd.read_csv(base/"runs.csv")
    verify_runs(runs,record["budget"])
    assert runs.train_sha.eq(digest(base/"train.npz")).all()
    assert runs.split_hash.eq(record["split_hash"]).all()
    return record,runs
