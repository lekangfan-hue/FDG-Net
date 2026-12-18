"""Descriptive checks of between-group ranking and reference ambiguity."""
from scipy.stats import spearmanr
from .metrics import *
from .stats import *

def main():
    rows=[]
    for s in SEEDS:
        data=read(path(s)/"A32_32.npz")
        ref=read(path(s)/"oracle.npz")
        for f in F:
            select=(ref["mechanism"]==f)&(np.arange(145)>=125)
            bad=data["y"][select]!=np.sign(ref["oracle_gap"][select])
            for k,mask in [("all",np.ones_like(bad)),("stable",ref["stable"][select]),("unstable",~ref["stable"][select])]:
                if not mask.any():
                    continue
                w=data["w"][select][mask]
                rows.append(dict(seed=s,mechanism=f,subset=k,n=w.size,errors=bad[mask].sum(),rer=bad[mask].mean(),
                                 weight=w.mean(),native_auc=auc(bad[mask],-w).item(),std_auc=auc(bad[mask],-data["z"][select][mask]).item()))
    d=pd.DataFrame(rows)
    write_csv(AGG/"risk_stability.csv",d)
    vals=pd.Series({s:spearmanr(-g.weight,g.rer).statistic for s,g in d.query("subset=='all'").groupby("seed")})
    print(estimate(vals))
    print(d.query("subset=='all'").groupby("mechanism")[["weight","rer","std_auc"]].mean())
    print(d.groupby("subset")[["n","errors"]].sum())
    print(d.query("subset=='stable'").groupby("mechanism").native_auc.mean())
    write_csv(AGG/"risk_between.csv",vals.rename("rho").rename_axis("seed").reset_index())

if __name__=="__main__":
    main()
