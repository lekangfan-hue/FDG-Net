"""Memory-aware queue for the locked REV9 protocol. All statistical code stays frozen."""
from experiments.rev9 import forecast
from experiments.rev9.protocol import guard
from experiments.rev9.report import check, summarize, locate
from experiments.rev9.base import *
from .memory import apply_memory_policy
import fcntl
import shutil

HERE=Path(__file__).resolve().parent
POLICY=O/'runtime_v1.json'
def manifest():
    files=[HERE/'memory.py',HERE/'runtime.py',HERE/'launch.sh',ROOT/'tests/rev9/resource_check.py',
           ROOT/'tests/rev9/verify_memory.py',O/'Traffic_memory_equivalence.csv',O/'P_training_batch_check.csv']
    return dict(protocol=lock()['hash'],sha256={str(p.relative_to(ROOT)):digest(p) for p in files},
        difference='Traffic only: rematerialize TimeBridge encoder blocks and attention mixers, preserve_rng_state=True. CUDA allocator expandable segments. No batch or method changes.')
def register():
    assert not POLICY.exists()
    eq=pd.read_csv(O/'Traffic_memory_equivalence.csv')
    assert len(eq)==12 and eq.equal.all()
    assert len(pd.read_csv(O/'P_training_batch_check.csv'))==36
    meta=manifest()
    target=root()/'runtime_v1'
    for name in meta['sha256']:
        dst=target/name
        dst.parent.mkdir(parents=True,exist_ok=True)
        shutil.copy2(ROOT/name,dst)
    dump(POLICY,meta)
    shutil.copy2(POLICY,target/POLICY.name)
def drain():
    # Reserve all unstarted jobs. The existing CLI workers finish their own jobs
    # normally, skip reservations via LOCK_NB and release the GPU before restart.
    held=[]
    for j in pd.read_csv(O/'jobs.csv').itertuples():
        if j.stage not in ('pretrain','P1','P2'):continue
        if j.stage=='pretrain' and (j.arm!='A' or j.seed!=SEEDS[0]):continue
        path=locate(j)
        if j.stage=='pretrain':path=path.parents[1]
        if (path/('complete.json' if j.stage=='pretrain' else 'done.json')).exists():continue
        path.mkdir(parents=True,exist_ok=True)
        f=(path/'job.lock').open('a')
        try:fcntl.flock(f,fcntl.LOCK_EX|fcntl.LOCK_NB)
        except BlockingIOError:
            print('Allow current job to finish',path,flush=True)
            f.close()
        else:held.append(f)
    print('Reserved',len(held),'queue entries until existing workers exit',flush=True)
    while subprocess.run(['tmux','has-session','-t','=rev9_external'],stderr=subprocess.DEVNULL).returncode==0:
        time.sleep(8)
    for f in held:f.close()
    print('Old queue drained',time.ctime(),flush=True)

def run_worker(stage,index):
    original=forecast.backbone
    def backbone(n,h,seed,dev):
        net,cfg=original(n,h,seed,dev)
        if n=='Traffic':apply_memory_policy(net)
        return net,cfg
    forecast.backbone=backbone
    forecast.worker(stage,index)

def snapshot(final=False):
    print('Summary',time.ctime(),flush=True)
    summarize()
    try:check(True)
    except SystemExit as e:
        if final or not str(e).startswith('INCOMPLETE:'):raise
        print(e,flush=True)

def launch():
    for stage in ('P1','pretrain','P2'):
        guard()
        assert manifest()==json.loads(POLICY.read_text())
        workers=[]
        for index in range(2):
            with (root()/f'{stage}_gpu{index}.log').open('a') as stream:
                cmd=[sys.executable,'-u','-m','scripts.rev9.runtime','worker',stage,str(index)]
                workers.append(subprocess.Popen(cmd,stdout=stream,stderr=subprocess.STDOUT,
                    env=dict(os.environ,CUDA_VISIBLE_DEVICES=str(index))))
        previous=None
        while any(proc.poll() is None for proc in workers):
            now=time.monotonic()
            if previous is None or now-previous>=1800:
                previous=now
                try:snapshot()
                except Exception:traceback.print_exc()
            time.sleep(20)
        if any(p.wait()!=0 for p in workers):raise RuntimeError(stage)
        snapshot(final=stage=='P2')
    subprocess.run([sys.executable,'tests/rev9/recheck.py'],check=True)

if __name__=='__main__':
    action=sys.argv[1]
    if action=='register':
        guard()
        register()
    elif action=='worker':
        assert manifest()==json.loads(POLICY.read_text())
        run_worker(sys.argv[2],int(sys.argv[3]))
    elif action in ('handover','resume'):
        guard()
        assert manifest()==json.loads(POLICY.read_text())
        with (O/'runtime.lock').open('a') as f:
            fcntl.flock(f,fcntl.LOCK_EX|fcntl.LOCK_NB)
            if action=='handover':drain()
            launch()
    else:raise ValueError(action)
