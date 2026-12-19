"""Reconstruct the actual 160-batch loss fractions from training supervision only."""
from .train import reverse_map
from .common import *

def run():
    rows=[]
    for s in [*SEEDS,*NEW]:
        x,d,r=load(s)
        w=d['w'][:120]
        rev=reverse_map(w)
        for model in PLAN['models']:
            ix=balance(model)
            groups=w[ix].reshape(160,5,-1).mean(2)
            share=groups/groups.sum(1,keepdims=True)
            for j,f in enumerate(F):
                rows.append(dict(seed=s,model=model,mechanism=f,mean_native=w[24*j:24*(j+1)].mean(),
                    share=share[:,j].mean(),share_sd=share[:,j].std(ddof=1),
                    reverse_share=share[:,rev[j]].mean() if s in SEEDS else np.nan,
                    reversed_from=F[rev[j]] if s in SEEDS else ''))
    t=pd.DataFrame(rows)
    write_csv(OUT/'group_shares.csv',t)
    for part in (t.query('seed<1600'),t.query('seed>1600')):
        print(part.groupby('mechanism')[['share','share_sd','reverse_share']].mean())
if __name__=='__main__':
    run()
