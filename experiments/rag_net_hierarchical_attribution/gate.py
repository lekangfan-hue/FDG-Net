"""Release formal training only for an audited deterministic pilot."""
import json
import re
import numpy as np
from .design import DEST,PILOT,PLAN,signature,split,sample_roots,reference_roots
from .verify_run import verify_metrics,verify_receipt
from .inference import aggregate,gradient_rows
from .diagnostics import supervise
from experiments.rag_net_v1.common import digest,write_json


def main():
    if not __debug__:
        raise RuntimeError("Enable assertions")
    log = DEST/"regression.log"
    for name,minimum in (("regression.log",85),("new_tests.log",22)):
        text = (DEST/name).read_text()
        assert int(re.findall(r"(\d+) passed",text)[-1])>=minimum
        assert not re.search(r"\d+ (failed|skipped|errors?)",text)
    path = DEST/"pilot"/str(PILOT)
    rec,runs = verify_receipt(path)
    assert rec["pilot"] and rec["reference_passed"]==20 and rec["checkpoints_reloaded"]==12
    assert rec["updates"]==1920
    replay = json.loads((path/"replay.json").read_text())["identical_steps_states_and_gradients"]
    assert sorted(replay)==sorted(f"{r.method}_{r.model_seed}" for r in runs.itertuples())
    train,test,h = split(PILOT)
    assert rec["split_hash"]==h
    with np.load(path/"train.npz") as z:
        data = dict(z)
    assert sample_roots(data).isdisjoint(reference_roots(test))
    np.testing.assert_array_equal(data["x"],np.stack([p.histories for p in train]))
    tables = supervise(data,PILOT)
    scores = verify_metrics(path,runs)
    agg,_ = aggregate(scores,[PILOT])
    assert len(agg)==6 and len(list(gradient_rows(path,PILOT)))==12
    assert len(tables["batch_weight_statistics"])==1920
    write_json(DEST/"gate_a.json",dict(passed=True,pilot=digest(path/"run.json"),
               sources=signature(),tests=digest(log),new_tests=digest(DEST/"new_tests.log"),
               identical_replays=len(replay),references=rec["reference_passed"],
               verified_rows={k:len(v) for k,v in tables.items()},pilot_excluded=PILOT))
    print("Gate A passed")


if __name__=="__main__":
    main()
