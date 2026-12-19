"""FSV artifacts are read-only. All MATC receipts are rooted separately."""
from experiments.fsv.base import *
from experiments.fsv.train import balance, plan, one
from experiments.fsv import teacher
from experiments.rag_net_v1.build_supervision import role_seed
PLAN=yaml.safe_load(Path(__file__).with_name('plan.yaml').read_text())
OUT=ROOT/'results/matc'
RAW=OUT/'raw'
OLD_RAW=Path(os.getenv('FSV_RAW',ROOT.parent/'FDG-Net-fsv/results/fsv/raw'))
NEW=range(1601,1631)
def work(s):
    assert s in SEEDS or s in NEW
    return RAW/str(s)
def source(s):
    return OLD_RAW/str(s) if s in SEEDS else work(s)/'sample'
def prepare(s,dev):
    assert s in NEW
    assert not json.loads((OUT/'seed_audit.json').read_text())['hits']
    audit=json.loads((OUT/'stream_audit.json').read_text())
    assert not audit['collisions']
    from .audit import roots
    seq=b''.join(k.to_bytes(16,'big') for k in roots(s))
    assert hashlib.sha256(seq).hexdigest()==audit['roots'][s-1601]['sha256']
    panels=[make_panel(f,s*100+i) for offsets in (range(24),[40],range(60,64))
            for f in F for i in offsets]
    split_signature(panels[:120],panels[120:])
    split_signature(panels[120:125],panels[125:])
    # Only rebind the output path inside this dedicated generation process.
    teacher.path=source
    ctx=teacher.context(s,panels,dev)
    teacher.teach(s,panels,ctx,dev)
    teacher.oracle(s,panels,ctx,dev)
def load(s):
    src=source(s)
    for t in ('context','A32_32','oracle'):
        verify(src/(t+'.json'))
    x,d,r=[read(src/(t+'.npz')) for t in ('context','A32_32','oracle')]
    assert r['reference_passed'].all() and np.all(r['mechanism']==MECH)
    assert (d['y'][:120]!=0).all() and (r['oracle_gap'][:120]!=0).all()
    assert len({pack(h) for h in x['raw_x'].reshape(-1,8,4)})==145*8
    return x,d,r
