"""Build and independently re-check the MATC index. Never modify FSV artifacts."""
import sys
import platform
from .common import *
from .evaluate import arms
from .scale import location

def external():
    for s in SEEDS:
        base=source(s)
        for tag in ('context','A32_32','oracle'):
            for suffix in ('.npz','.json'):
                yield base/(tag+suffix)
        for arm in ('A','B','D','M2','M8'):
            for m in PLAN['models']:
                for suffix in ('.npz','.json','.pt'):
                    yield base/'A32_32'/(f'{arm}_{m}'+suffix)

def build_index():
    assert (OUT/'confirmation_audit.json').is_file()
    assert len(pd.read_csv(OUT/'gradient_diagnostics.csv'))==7200
    total=0
    entries=[]
    for folder in ('experiments/matc','tests/matc','reports/matc','figures/matc','results/matc'):
        for p in sorted((ROOT/folder).rglob('*')):
            if not p.is_file() or '__pycache__' in p.parts or p in [OUT/'artifacts.csv',OUT/'complete.json']:
                continue
            assert not p.name.endswith('.tmp'),p
            total+=int(p.suffix=='.pt')
            entries.append(dict(root='MATC',path=str(p.relative_to(ROOT)),local=p.is_relative_to(RAW),
                                size=p.stat().st_size,sha256=digest(p)))
    assert total==2460,total
    inventory=pd.read_csv(ROOT/'results/fsv/manifests/artifacts.csv').set_index('path')
    for p in external():
        key='results/fsv/raw/'+str(p.relative_to(OLD_RAW))
        checksum=digest(p)
        assert checksum==inventory.loc[key,'sha256']
        entries.append(dict(root='FSV_RAW',path=str(p.relative_to(OLD_RAW)),local=True,
                            size=p.stat().st_size,sha256=checksum))
    df=pd.DataFrame(entries)
    assert not df.duplicated(['root','path']).any()
    write_csv(OUT/'artifacts.csv',df)
    summary=dict(baseline=PLAN['baseline'],protocol_freeze='d3176d5b2e86d98b1d9adce21e69bb3576e7d5eb',
        files=len(df),inherited=int((df.root=='FSV_RAW').sum()),executed_models=total,optimizer_updates=total*160,
        followup=1920,confirmation=540,trajectory_replays=120,reused_records=180,
        local_matc_bytes=int(df[(df.root=='MATC')&df.local]['size'].sum()),
        sha256=digest(OUT/'artifacts.csv'),python=platform.python_version(),numpy=np.__version__,
        torch=str(torch.__version__),cuda=torch.version.cuda,gpus=['RTX 4090','RTX 4090'])
    write_json(OUT/'complete.json',summary)
    print(summary)

def check():
    summary=json.loads((OUT/'complete.json').read_text())
    assert summary['sha256']==digest(OUT/'artifacts.csv')
    df=pd.read_csv(OUT/'artifacts.csv')
    for row in df.itertuples():
        root=ROOT if row.root=='MATC' else OLD_RAW
        p=root/row.path
        assert p.stat().st_size==row.size and digest(p)==row.sha256,p
    print('Verified',len(df),'files')
if __name__=='__main__':
    check() if '--verify' in sys.argv else build_index()
