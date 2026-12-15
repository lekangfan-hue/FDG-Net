"""Phase 5 sampling and optimisation with one immutable supervision archive."""
from hashlib import sha256
from itertools import product
import numpy as np
import yaml

from experiments.rag_net_phase5 import design as previous
from experiments.rag_net_v1.build_supervision import make_panel, split_signature
from experiments.rag_net_v1.common import CONFIG, ROOT, digest
from experiments.v2_3_finite_sample_geometry.oracle import role_seed
from fdgnet.rag_net.variance_attribution import components
from fdgnet.rag_net.hierarchical_attribution import METHODS, LEVELS, hierarchical_shuffle, validate

SPEC = CONFIG / "phase6_hierarchical_attribution.yaml"
PLAN = yaml.safe_load(SPEC.read_text())
DEST = ROOT/"outputs/RAG-Net/Phase6/hierarchical_attribution"
PILOT = PLAN["pilot_data_seed"]
SEEDS = range(PLAN["data_seeds"][0], PLAN["data_seeds"][1]+1)
SOURCE = ROOT/"experiments/rag_net_hierarchical_attribution"
TEST = ROOT/"tests/test_hierarchical_attribution.py"


def signature():
    files = [SPEC, TEST, ROOT/"fdgnet/rag_net/hierarchical_attribution.py",
             *(SOURCE/f"{module}.py" for module in ("design","run","verify_run","audit","inference","crosscheck","diagnostics","gate"))]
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
    data.update(cv=cv, labels=np.sign(data["mean"])[:,None,:])
    data["mechanism"] = data["keys"][:,0]
    data["panel"] = data["keys"][:,2].astype(int)
    data["anchor"] = data["triples"][0]
    data.update(assign(data,seed))
    np.testing.assert_array_equal(data["labels"],base["U-Hard_y"])
    np.testing.assert_array_equal(data["U-Variance"],base["U-Variance_w"])
    assert len(sample_roots(data))==len(train)*8*25+len(data["shuffle_roots"])
    assert data["em_residual"].max()<=previous.CFG["em"]["tolerance"]
    data["schedule"] = np.stack([schedule(s) for s in PLAN["model_seeds"]])
    return data,budget


def grouping(data):
    return data["mechanism"][:,None], data["panel"][:,None], data["anchor"]


def assign(data,seed):
    valid = data["labels"][:,0]!=0
    cv = data["cv"]
    assert np.isfinite(cv) and cv>0 and cv==np.median(data["mean_variance"])
    native = np.where(valid,cv/(cv+data["mean_variance"]),0.)
    ids = grouping(data)
    out = {"U-Hard":valid[:,None].astype(float),"U-Variance":native[:,None]}
    roots = []
    for method,level in zip(METHODS[2:],LEVELS):
        w,index,streams = hierarchical_shuffle(native,valid,*ids,level,(PLAN["shuffle_seed"],seed))
        validate(native,w,index,valid,ids,level)
        out[method] = w[:,None]
        out[level+"_source"] = index
        roots.extend(streams)
    out["shuffle_roots"] = np.array(roots)
    return out


def schedule(model_seed):
    rng = np.random.default_rng(model_seed)
    return np.stack([rng.permutation(120) for _ in range(PLAN["epochs"])]).reshape(
        PLAN["updates"],PLAN["panels_per_batch"])


def label_hash(data):
    return sha256(data["labels"].tobytes()).hexdigest()
