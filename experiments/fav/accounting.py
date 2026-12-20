"""Recover fold reference budgets from deterministic archive matches, without scoring models."""
from .analysis import *
from experiments.v2_3_finite_sample_geometry.oracle import _mc_unbiased_squared

def main():
    dev=device()
    rows=[]
    for s in SEEDS:
        b=folder(s)
        panels=banks(s)
        checks=verify(b/'oracle.json')['checks']
        def count(key,n):
            rows.append(dict(seed=s,role=key,trajectories=n))
        count('center_teacher',verify(b/'center.json')['draws'])
        for m in (8,128):
            count('grid_M'+str(m),verify(b/f'A{m}_128.json')['shared_draws'])
        count('scale',verify(b/'context.json')['scale_draws'])
        count('scale_replay',rows[-1]['trajectories'])
        count('reference',sum(16*t['budget'] for c in checks for t in c['attempts'] if 'Monte Carlo' in t['method']))
        count('reference_check',sum(16*1024 for c in checks if 'low_disagreement' in c))
        total=0
        for f in F[2:]:
            ref=read(b/f/'ref.npz')
            data=pool(s,f)
            for j,i in enumerate(data['test']):
                panel=replace(panels[i],scales=data['scale'])
                for n in [4096,8192]:
                    total+=16*n
                    recovered=_mc_unbiased_squared(panel,n,dev)
                    if np.array_equal(recovered,ref['reference_squared_streams'][j]):
                        break
                else:
                    raise AssertionError((s,f,i))
        count('fold_reference',total)
        print(s,total,flush=True)
    frame=pd.DataFrame(rows)
    export('trajectory_counts',frame)
    print(frame.groupby('role').trajectories.sum(),frame.trajectories.sum())

if __name__=='__main__':
    main()
