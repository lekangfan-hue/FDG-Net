"""Index local raw output, inherited real artifacts and tracked evidence separately."""
from .analysis import *
from .real import location,NAMES,source
FREEZE='f264a68bc86afce91b91333641859d1cc2fda340'

def areas():
    for sub in ['experiments/fav','results/fav','reports/fav','figures/fav','tests/fav']:
        for p in sorted((ROOT/sub).rglob('*')):
            if p.is_file() and '__pycache__' not in p.parts and p not in (OUT/'complete.json',OUT/'artifact_manifest.csv'):
                assert not p.suffix=='.tmp'
                yield ('local' if RAW in p.parents else 'repository'),ROOT,p
    yield 'repository',ROOT,ROOT/'README.md'
    for name in NAMES:
        yield 'inherited',FS,source.REAL/(name+'.csv')
        for p in [source.REAL/name/'teacher.json',location(name,126001,'Teacher'),
                  *[location(name,s,'Supervised') for s in PLAN['real']['seeds']]]:
            yield 'inherited',FS,p
            for f in verify(p)['files']:
                yield 'inherited',FS,p.parent/f

def build():
    assert json.loads((OUT/'independent_audit.json').read_text())['passed']
    assert len(list(RAW.glob('17*/trained/**/complete.json')))==3480
    assert len(list(RAW.glob('real/**/complete.json')))==75
    assert len(list((ROOT/'figures/fav').glob('figure_*')))==27
    assert len(list((ROOT/'reports/fav').glob('*.md')))>=18
    data=pd.DataFrame([dict(area=a,path=str(p.relative_to(b)),size=p.stat().st_size,sha256=digest(p))
                       for a,b,p in areas()])
    assert not data.duplicated(['area','path']).any()
    dest=OUT/'artifact_manifest.csv'
    export('artifact_manifest',data)
    receipt=dict(status='complete',base=BASE,protocol=FREEZE,data_seeds=list(SEEDS),initializations=PLAN['models'],
        synthetic=dict(center=900,rescaled=420,grid=960,transfer=1200),real_new=75,real_supervised_reused=15,
        trained=3555,updates=568800,figures=9,files=len(data),manifest_sha256=digest(dest),
        areas=data.groupby('area').size().to_dict(),workspace=str(ROOT),local=str(RAW),inherited=str(FS),
        decision=(ROOT/'reports/fav/FINAL_RESEARCH_DECISION.md').read_text().splitlines()[0])
    write_json(OUT/'complete.json',receipt)

def inspect(tracked_only=False):
    meta=json.loads((OUT/'complete.json').read_text())
    assert digest(OUT/'artifact_manifest.csv')==meta['manifest_sha256']
    df=load('artifact_manifest')
    n=0
    for row in df.itertuples():
        if tracked_only and row.area!='repository':
            continue
        p=(FS if row.area=='inherited' else ROOT)/row.path
        assert p.stat().st_size==row.size and digest(p)==row.sha256,p
        n+=1
    print('Verified',n,'files.')

if __name__=='__main__':
    if 'build' in sys.argv:
        build()
    inspect('tracked' in sys.argv)
