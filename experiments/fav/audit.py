"""Freeze new streams before fitting. Keep legacy output trees read-only."""
from experiments.matc.audit import roots as central, OFF, role_seed
from experiments.fsv import seeds as scanner
from experiments.fsv.base import *
import re,subprocess
BASE='eae263dc031284bac40db891b83a5b2eec5febd8'
OUT=ROOT/'results/fav'
SEEDS=range(1701,1731)
RAW=OUT/'raw'
FS=Path(os.getenv('FSV_RAW',ROOT.parent/'FDG-Net-fsv/results/fsv/raw'))
MAT=Path(os.getenv('MATC_RAW',ROOT.parent/'FDG-Net-matc/results/matc/raw'))

def folder(s):
    return RAW/str(s)
def banks(s):
    assert s in SEEDS
    p=[make_panel(f,s*100+i) for offsets in (range(24),[40],range(60,64)) for f in F for i in offsets]
    for a,b in [('train','val'),('val','test'),('train','test')]:
        split_signature(p[SL[a]],p[SL[b]])
    return p

def streams(s,old=False):
    yield from central(s)
    if old and s not in range(1501,1531):
        return
    for f in F:
        for i in OFF:
            key=(f,4,s*100+i)
            variants=[(*key,'FSV-grid',m) for m in ([8,32,128] if old else [8,128])]
            if old:
                variants.extend([(*key,'FSV',world,32,32) for world in 'BC'])
            for k in variants:
                for j in range(8):
                    yield role_seed(k,'finite_history',j)
                    for b in range(24):
                        yield role_seed(k,'finite_future',b,j)
    for i in range(145):
        for m in ([8,32,128] if old else [8,128]):
            for r in ([8,32,128] if old else [8,128]):
                yield stream_seed('bootstrap',s,'grid',m,r,i)
        if i<125:
            yield stream_seed('fold',s,i)

def histories(x):
    return {pack(z) for z in x.reshape(-1,8,4)}
def main():
    scanner.BASE=BASE
    scanner.OUT=OUT
    scanner.candidates=set(SEEDS)|{s*100+i for s in SEEDS for i in OFF}
    scanner.main()
    files=subprocess.check_output(['git','ls-tree','-r','--name-only',BASE],text=True).splitlines()
    for f in files:
        if f.endswith(('.py','.md','.sh','.jsonl','.log','.txt')):
            for line in Path(f).read_text(errors='ignore').splitlines():
                if re.search('seed|replication|种子',line,re.I):
                    for n in re.findall(r'(?<![.0-9])17[0-3][0-9](?:[0-9]{2})?(?![.0-9])',line):
                        scanner.check(n,f,'text')
    x=json.loads((OUT/'seed_audit.json').read_text())
    x.update(data_seeds=[1701,1730],hits=len(scanner.hits),examples=scanner.hits[:30])
    write_json(OUT/'seed_audit.json',x)
    print(x,flush=True)
    manifest=[]
    modern=set()
    for s in SEEDS:
        v=list(streams(s))
        modern.update(v)
        manifest.append(dict(seed=s,roots=len(v),sha256=hashlib.sha256(b''.join(i.to_bytes(16,'big') for i in v)).hexdigest()))
    assert len(modern)==sum(a['roots'] for a in manifest)
    n=0
    for start in [1300,1400,1500,1600]:
        for s in range(start,start+31):
            for root in streams(s,True):
                assert root not in modern,(s,root)
                n+=1
    print('No root collision',len(modern),n,flush=True)
    old=set()
    for s in [*range(1500,1531),*range(1601,1631)]:
        src=FS/str(s) if s<1600 else MAT/str(s)/'sample'
        verify(src/'context.json')
        old.update(histories(read(src/'context.npz')['raw_x']))
    fresh=set()
    for row in manifest:
        s=row['seed']
        x,c=raw_features(banks(s))
        row.update(raw_x=pack(x),raw_c=pack(c))
        hashes=histories(x)
        assert len(hashes)==1160 and not (hashes&old or hashes&fresh)
        fresh.update(hashes)
    write_json(OUT/'streams.json',dict(new_roots=len(modern),compared_roots=n,old_histories=len(old),
        fresh_histories=len(fresh),collisions=0,manifest=manifest))
    assert not scanner.hits
    print('Verified histories',len(old),len(fresh))
if __name__=='__main__':
    main()
