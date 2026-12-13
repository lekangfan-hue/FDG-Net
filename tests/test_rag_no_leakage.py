import inspect
import numpy as np
from fdgnet.rag_net.supervision import build
from fdgnet.rag_net.reliability import Scale
from fdgnet.mc_pos.soft_ordinal import within_triplets
from experiments.rag_net_v1.common import CFG, SMOKE


def test_no_reference_in_supervision():
    assert list(inspect.signature(build).parameters) == [
        "gaps","triples","scale","key","shuffle_seed","history_ids"]
    triples = within_triplets(np.zeros(8))
    g = np.random.default_rng(17).normal(size=(24,5,168))
    _,methods = build(g, triples, Scale(.1,.2,1e-10), (4,16,8), 17, range(24))
    assert len(methods) == 11


def test_disjoint_scale_and_smoke_seeds():
    groups = [set(range(CFG["seeds"][0],CFG["seeds"][1]+1)),{CFG["scale_seed"]},
              set(SMOKE["train_seeds"]),set(SMOKE["test_seeds"]),set(SMOKE["model_seeds"])]
    assert len(set.union(*groups)) == sum(map(len,groups))
