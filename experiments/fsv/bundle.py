"""Build a read-only verifier or index of all FSV outputs, including local large artifacts."""
import sys,platform
from .base import *


def files():
    locs=[DEST/"raw",DEST/"aggregated",ST,FIG,REPORT,ROOT/"experiments/fsv",ROOT/"tests/fsv",
          DEST/"log",DEST/"manifests",DEST/"pre_integer_audit"]
    for folder in locs:
        for p in sorted(folder.rglob("*")):
            if (not p.is_file() or p.name in {"artifacts.csv","complete.json"}
                    or "__pycache__" in p.parts):
                continue
            yield p


def run(verify_only):
    index=DEST/"manifests/artifacts.csv"
    manifest=DEST/"manifests/complete.json"
    if verify_only:
        meta=json.loads(manifest.read_text())
        assert digest(index)==meta["index_sha256"]
        data=pd.read_csv(index)
        for r in data.itertuples():
            p=ROOT/r.path
            assert p.stat().st_size==r.size_bytes and digest(p)==r.sha256,p
        print("Verified",len(data),"files")
        return
    assert (DEST/"manifests/core_audit.json").is_file()
    assert len(pd.read_csv(AGG/"integer_confirmation.csv"))==420
    assert len(pd.read_csv(AGG/"real_cost.csv"))==123
    assert len(pd.read_csv(AGG/"boundary_runs.csv"))==2160
    assert len(pd.read_csv(AGG/"transfer.csv"))==1200
    assert len(pd.read_csv(AGG/"model_cost.csv"))==1320
    entries=[]
    for file in files():
        entries.append(dict(path=str(file.relative_to(ROOT)),size_bytes=file.stat().st_size,sha256=digest(file),
                            local=(DEST/"raw") in file.parents))
    data=pd.DataFrame(entries)
    write_csv(index,data)
    counts={k:int(v) for k,v in data.groupby("local").size().items()}
    write_json(manifest,dict(base=P["baseline"],core_freeze="bfcc4eeae7df854c994eb50aefae21efb7d4e3d4",
      core_stage="3b17e44aa96e63cb04396c1c18601e93a85fdc11",integer_fix="4ab8d5f8ffd81e3a0c4c2a66b13d720f29705f81",
      python=platform.python_version(),numpy=np.__version__,torch=torch.__version__,devices=["RTX 4090","RTX 4090"],
      real_device="CPU 1 thread per process",seeds=list(SEEDS),model_seeds=P["models"],pilot_excluded=1500,
      trained_models=dict(core=1260,grid_additional=1920,transfer=1200,downstream=120),
      frozen_random_controls=60,formal_optimizer_steps=4500*160,
      raw_files=counts[True],indexed_files=len(data),local_bytes=int(data[data.local].size_bytes.sum()),
      index_sha256=digest(index)))
    print("Indexed",len(data))


if __name__=="__main__":
    run("--verify" in sys.argv)
