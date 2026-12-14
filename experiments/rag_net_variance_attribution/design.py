"""Phase 5 sampling and optimisation with one immutable supervision archive."""
from hashlib import sha256
from itertools import product
import numpy as np
import yaml

from experiments.rag_net_phase5 import design as previous
from experiments.rag_net_v1.build_supervision import make_panel, split_signature
from experiments.rag_net_v1.common import CONFIG, ROOT, digest
from experiments.v2_3_finite_sample_geometry.oracle import role_seed
from fdgnet.rag_net.variance_attribution import METHODS, components, weights

SPEC = CONFIG / "u_variance_attribution.yaml"
PLAN = yaml.safe_load(SPEC.read_text())
DEST = ROOT/"outputs/RAG-Net/V1.1/u_variance_attribution"
PILOT = PLAN["pilot_data_seed"]
SEEDS = range(PLAN["data_seeds"][0], PLAN["data_seeds"][1]+1)
SOURCE = ROOT/"experiments/rag_net_variance_attribution"
TEST = ROOT/"tests/test_rag_variance_attribution.py"


def signature():
    files = [SPEC, TEST, ROOT/"fdgnet/rag_net/variance_attribution.py",
             *(SOURCE/f"{module}.py" for module in ("design","run","verify_run","seed_audit"))]
    return {str(p.relative_to(ROOT)):digest(p) for p in files}


def split(seed):
    if seed not in SEEDS and seed!=PILOT:
        raise ValueError("Seed outside frozen protocol")
    for key in ("M","R","B","C","panel_seed_stride","train_panel_offsets","test_panel_offsets",
                "dimension","contexts_per_panel","mechanisms","encoder","embedding_dim","optimizer",
                "epochs","panels_per_batch","temperature","model_selection","reference_draws_per_stream"):
        assert PLAN[key]==previous.TRAINING[key]
    def generate(role):
        lo,hi = PLAN[role+"_panel_offsets"]
        return [make_panel(mechanism,seed*PLAN["panel_seed_stride"]+offset)
                for mechanism,offset in product(PLAN["mechanisms"],range(lo,hi+1))]
    train,test = generate("train"),generate("test")
    assert len(train)==120 and len(test)==20
    return train,test,split_signature(train,test)


def reference_roots(test):
    return {str(role_seed(bank.key,"distance_reference",draws,rep,i))
            for bank in test for draws in PLAN["reference_draws_per_stream"]
            for rep in range(2) for i in range(PLAN["contexts_per_panel"])}


def sample_roots(data):
    return {str(root) for field in ("history_roots","future_roots","shuffle_roots")
            for root in data[field].ravel()}


def training_data(train,device,seed):
    allowed = {(family,seed*100+i) for family in PLAN["mechanisms"] for i in range(24)}
    if len(train)!=120 or {(p.key[0],p.key[2]) for p in train}!=allowed:
        raise ValueError("Unexpected training data")
    base,scale,budget = previous.training_supervision(train,device)
    fields = ("x","conditions","scales","x_mean","x_std","c_mean","c_std","U","triples","keys",
              "history_roots","future_roots","em_iterations","em_residual")
    data = {key:base[key] for key in fields}
    parts = [components(g) for g in data["U"]]
    for key in parts[0]:
        data[key] = np.stack([item[key] for item in parts])
    cv = float(np.median(data["mean_variance"]))
    assert cv==scale["variance"]
    labels,ws,roots = zip(*(weights(row,data["triples"][0],cv,PLAN["shuffle_seed"],bank.key)
                            for row,bank in zip(parts,train)))
    data.update(cv=cv,labels=np.stack(labels)[:,None,:],shuffle_roots=np.stack(roots))
    for method in METHODS:
        data[method] = np.stack([item[method] for item in ws])[:,None,:]
    np.testing.assert_array_equal(data["labels"],base["U-Hard_y"])
    np.testing.assert_array_equal(data["U-Variance"],base["U-Variance_w"])
    assert len(sample_roots(data))==len(train)*(8*25+3)
    assert data["em_residual"].max()<=previous.CFG["em"]["tolerance"]
    return data,budget


def label_hash(data):
    return sha256(data["labels"].tobytes()).hexdigest()
