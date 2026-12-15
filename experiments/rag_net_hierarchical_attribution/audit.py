"""Scan the frozen checkout and existing experiment manifests for reused seeds."""
import csv
import gzip
import json
import re
import subprocess
from collections import Counter
from pathlib import Path

import yaml

from experiments.rag_net_v1.common import ROOT, write_json

BASE = "f804f3f9f1e81865c06bc237a6043545f848ed02"
OUT = ROOT/"outputs/RAG-Net/Phase6/hierarchical_attribution"
candidates = set(range(1400,1431))
candidates.update(seed*100+i for seed in range(1400,1431) for i in (*range(24),*range(60,64)))
hits = []
counts = Counter()


def check(value, path, field):
    try:
        number = int(value)
    except (ValueError,TypeError,OverflowError):
        return
    if number in candidates:
        hits.append((str(path),field,number))


def inspect(obj,path,field=""):
    if isinstance(obj,dict):
        for name,value in obj.items():
            inspect(value,path,str(name))
        for lo,hi in [("first_seed","last_seed"),("seed_start","seed_end")]:
            if lo in obj and hi in obj and isinstance(obj[lo],int) and isinstance(obj[hi],int):
                for num in candidates:
                    if obj[lo]<=num<=obj[hi]:
                        check(num,path,lo)
    elif isinstance(obj,list):
        if field in ("data_seeds","panel_seeds") and len(obj)==2 and all(isinstance(x,int) for x in obj):
            for num in candidates:
                if obj[0]<=num<=obj[1]:
                    check(num,path,field)
        for value in obj:
            inspect(value,path,field)
    elif re.search("seed|train_keys|test_keys|replication|replicate_id",field,re.I):
        check(obj,path,field)


def scan(p):
    if not p.is_file():
        return
    suffix = p.suffix.lower()
    if suffix==".json":
        counts["json"]+=1
        inspect(json.loads(p.read_text()),p)
    elif suffix in (".yaml",".yml"):
        counts["yaml"]+=1
        inspect(yaml.safe_load(p.read_text()),p)
    elif suffix==".csv" or p.name.endswith(".csv.gz"):
        counts["csv"]+=1
        with (gzip.open if suffix==".gz" else open)(p,"rt") as handle:
            reader=csv.reader(handle)
            fields=next(reader,[])
            indices=[i for i,k in enumerate(fields) if re.search("seed|replication|replicate_id",k,re.I)]
            if indices:
                for row in reader:
                    for i in indices:
                        if i<len(row):
                            check(row[i],p,fields[i])
    elif suffix in (".py",".sh",".md",".txt",".toml",".log",".jsonl"):
        counts["source_or_text"]+=1
        for line in p.read_text(errors="replace").splitlines():
            if re.search("seed|replication|种子",line,re.I):
                for value in re.findall(r"(?<![.0-9])(?:14[0-3][0-9](?:[0-9]{2})?)(?![.0-9])",line):
                    check(value,p,"text")


def main():
    assert Path.cwd()==ROOT
    files = subprocess.check_output(["git","ls-tree","-r","--name-only",BASE],text=True).splitlines()
    for name in files:
        scan(Path(name))
    extra = []
    for root in ROOT.parent.glob("FDG-Net*"):
        if root==ROOT or not root.is_dir():
            continue
        for folder in ("outputs","configs"):
            for path in (root/folder).rglob("*"):
                if path.is_file() and (path.suffix in (".json",".yaml",".yml") or "manifest" in path.name):
                    extra.append(path)
                    scan(path)
    summary=dict(base=BASE,tracked_paths=len(files),additional_files=len(extra),counts=dict(counts),
                 data_seeds=[1400,1430],seed_and_panel_keys=len(candidates),
                 hits=len(hits),examples=hits[:20])
    write_json(OUT/"seed_audit.json",summary)
    print(summary)


if __name__=="__main__":
    main()
