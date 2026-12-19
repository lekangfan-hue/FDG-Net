"""Descriptive mechanism contrasts, compute costs and prespecified split coverage."""
import sys
from .common import *
from experiments.fsv.stats import estimate,holm_adjust

def run(stage):
    seeds=SEEDS if stage=='followup' else NEW
    data=pd.read_csv(OUT/f'{stage}_scores.csv')
    cost=pd.read_csv(OUT/f'{stage}_cost.csv')
    contrasts=[('S0','S2'),('S0','S3'),('S4','S6'),('S5','S6'),('D','C')]
    if stage=='followup':
        contrasts+=[('B','A'),('E','D'),('D','F'),('SingleU','A'),('SingleN','N'),('G2','C')]
    comparisons=[]
    for f in F:
        g=data[(data.mechanism==f)&(data.split=='test')]
        per=g.groupby(['seed','arm']).accuracy.mean().unstack()
        if f==F[1] and stage=='confirmation':
            contrasts.append(('G2','C'))
        for left,right in contrasts:
            if left not in per:
                assert left=='G2' and stage=='confirmation'
                continue
            delta=per[left]-per[right]
            assert list(delta.index)==list(seeds)
            rec=estimate(pd.Series(delta.to_numpy(copy=True),index=SEEDS))
            comparisons.append(dict(mechanism=f,contrast=left+'-'+right,**rec))
    tests=pd.DataFrame(comparisons)
    tests['holm_exploratory']=holm_adjust(tests.p)
    write_csv(OUT/f'{stage}_secondary.csv',tests)
    costs=cost.groupby(['seed','model','arm']).agg(
        networks=('model','size'),parameters=('parameters','sum'),train_panels=('panels','sum'),
        exposures=('exposures','sum'),updates=('updates','sum'),total_seconds=('seconds','sum'),
        probe_seconds=('probe','sum'),peak_gpu_mb=('gpu_mb','max'),peak_rss_mb=('rss_mb','max'))
    assert costs.index.is_unique
    write_csv(OUT/f'{stage}_cost_summary.csv',costs.groupby('arm').mean().reset_index())
    if stage=='confirmation':
        records=[]
        for s in NEW:
            src=source(s)
            teacher=verify(src/'A32_32.json')
            refs=verify(src/'oracle.json')
            records.append(dict(seed=s,teacher_seconds=teacher['wall'],all_draws=teacher['samples'],
                train_draws=teacher['train_draws'],oracle_seconds=refs['seconds'],
                histories=teacher['history_windows'],max_em_residual=teacher['em_residual'],
                passed=sum(r['passed'] for r in refs['checks'])))
        write_csv(OUT/'confirmation_simulation.csv',pd.DataFrame(records))
    print(stage,len(tests),'descriptive comparisons')
if __name__=='__main__':
    run('confirmation' if 'confirm' in sys.argv else 'followup')
