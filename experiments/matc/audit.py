"""Run before preparing any new confirmation sample."""
import hashlib
from experiments.fsv import seeds as scan
from experiments.fsv.base import *
from experiments.v2_3_finite_sample_geometry.oracle import role_seed

OUT=ROOT/"results/matc"
BASE="d3cddb6c967d6498a9d779f9332daa5edeb017d1"
NEW=range(1601,1631)
OFF=(*range(24),40,*range(60,64))
def roots(s):
    for f in F:
        for i in OFF:
            key=(f,4,100*s+i)
            yield role_seed(key,"context")
            for j in range(8):
                yield role_seed(key,"normalization",j)
                yield role_seed(key,"finite_history",j)
                for b in range(24):
                    yield role_seed(key,"finite_future",b,j)
                for r in [1024,4096,8192]:
                    for v in range(2):
                        yield role_seed(key,"distance_reference",r,v,j)
    for i in range(145):
        yield stream_seed("bootstrap",s,"A",32,32,i)

def main():
    scan.BASE=BASE
    scan.OUT=OUT
    scan.candidates=set(NEW)|{s*100+i for s in NEW for i in OFF}
    scan.main()
    for file in scan.subprocess.check_output(["git","ls-tree","-r","--name-only",BASE],text=True).splitlines():
        if file.endswith((".py",".sh",".md",".txt",".toml",".log")):
            for line in Path(file).read_text(errors="replace").splitlines():
                if scan.re.search("seed|replication|种子",line,scan.re.I):
                    for num in scan.re.findall(r"(?<![.0-9])16[0-3][0-9](?:[0-9]{2})?(?![.0-9])",line):
                        scan.check(num,file,"text")
    x=json.loads((OUT/"seed_audit.json").read_text())
    x.update(data_seeds=[1601,1630],hits=len(scan.hits),examples=scan.hits[:50])
    write_json(OUT/"seed_audit.json",x)
    new=set()
    manifest=[]
    for s in NEW:
        seq=list(roots(s))
        new.update(seq)
        manifest.append(dict(seed=s,roots=len(seq),sha256=hashlib.sha256(b"".join(r.to_bytes(16,'big') for r in seq)).hexdigest()))
    assert len(new)==sum(r['roots'] for r in manifest)
    prev=[]
    for start in (1300,1400,1500):
        for s in range(start,start+31):
            prev.extend(n for n in roots(s) if n in new)
    write_json(OUT/"stream_audit.json",dict(roots=manifest,unique=len(new),old_ranges=[[1300,1330],[1400,1430],[1500,1530]],collisions=prev))
    assert not prev
    print(x,len(new))
if __name__=="__main__":
    main()
