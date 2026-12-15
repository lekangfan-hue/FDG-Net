"""Paper figures drawn from archived formal CSVs only."""
import matplotlib
matplotlib.use("Agg")
from matplotlib import pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
import numpy as np
import pandas as pd
from fdgnet.rag_net.hierarchical_attribution import METHODS, COMPONENTS
from .design import DEST, PLAN

OUT = DEST/"figures"
NAMES = ["H0   Uniform","H1   U-Variance","H2   Anchor shuffle","H3   Panel shuffle",
         "H4   Mechanism shuffle","H5   Global shuffle"]
COLORS = ["#576b80","#006c64","#1679ae","#3852a0","#80529d","#c26229"]
CMAP = LinearSegmentedColormap.from_list("marine",["#f3f6fa","#8fd2c5","#006560","#123954"])


def read(key):
    return pd.read_csv(DEST/(key+".csv"))


def canvas(title,note,width=9,height=4.8,n=1):
    fig,axes = plt.subplots(1,n,figsize=(width,height),squeeze=False)
    fig.text(.035,.93,title,size=16,weight="bold",color="#122f45")
    fig.text(.035,.86,note,size=10,color="#415566")
    fig.subplots_adjust(left=.275 if n==1 else .19,bottom=.15,top=.79,right=.96,wspace=.25)
    return fig,axes[0]


def save(fig,key):
    for ext in ("png","pdf"):
        fig.savefig(OUT/(key+"."+ext),dpi=220,bbox_inches="tight",pad_inches=.16,
                    metadata={"Creator":"FDG-Net Phase 6"})
    plt.close(fig)


def forest(key,title,note,rows,names,colors,label,zero):
    fig,(ax,) = canvas(title,note)
    values = rows[["mean","low","high"]].to_numpy()*100
    lo,hi = values[:,1].min(),values[:,2].max()
    if zero:
        ax.axvline(0,color="#608097",lw=1,ls="--")
        lo,hi = min(0,lo),max(0,hi)
    for i,((v,a,b),c) in enumerate(zip(values,colors)):
        ax.errorbar(v,i,xerr=[[v-a],[b-v]],fmt="o",color=c,lw=2,capsize=4,ms=8)
        ax.text(hi+.08*(hi-lo),i,f"{v:+.3f}" if zero else f"{v:.3f}",va="center",color=c,weight="bold")
    ax.set_xlim(lo-.08*(hi-lo),hi+.30*(hi-lo))
    ax.set_yticks(range(len(names)),names)
    ax.set_ylim(len(names)-.5,-.5)
    ax.set_xlabel(label)
    ax.grid(axis="x",color="#e1e8ed")
    ax.set_axisbelow(True)
    save(fig,key)


def heat(key,title,note,values,rows,cols,decimals):
    fig,(ax,) = canvas(title,note,height=4.6)
    ax.imshow(values,aspect="auto",cmap=CMAP)
    for (i,j),value in np.ndenumerate(values):
        color = "white" if value>values.min()+.56*np.ptp(values) else "#152d3f"
        ax.text(j,i,f"{value:.{decimals}f}",ha="center",va="center",color=color,weight="bold")
    ax.set_xticks(range(len(cols)),cols)
    ax.set_yticks(range(len(rows)),rows)
    save(fig,key)


def render():
    OUT.mkdir(exist_ok=True)
    plt.rcParams.update({"font.size":10,"axes.spines.top":False,"axes.spines.right":False,
                         "axes.spines.left":False,"axes.spines.bottom":False,
                         "xtick.major.size":0,"ytick.major.size":0,"xtick.major.pad":8,
                         "text.color":"#183144","axes.labelcolor":"#183144","pdf.fonttype":42})
    summary = read("summary").set_index("method").loc[list(METHODS)]
    effects = read("effects").sort_values("comparison").iloc[1:]
    forest("01_accuracy","Full-test ranking accuracy",
           "30 independent replications  /  95% bootstrap intervals  /  all test triplets",
           summary.rename(columns={PLAN["primary_metric"]:"mean"}),NAMES,COLORS,"Accuracy (%)",False)
    forest("02_hierarchy","Paired differences along the shuffle hierarchy",
           "95% bootstrap intervals for each contrast. The five differences sum to H1 − H0.",
           effects,["Triplet   H1 − H2","Anchor   H2 − H3","Panel   H3 − H4","Mechanism   H4 − H5",
                    "Global   H5 − H0"],COLORS[1:],"Accuracy difference (percentage points)",True)
    ss = read("hierarchy_variance_summary")
    levels = [x.title() for x in COMPONENTS]
    native = ss[ss.method==METHODS[1]].set_index("level").loc[list(COMPONENTS)]
    fig,(ax,) = canvas("Sources of variance in original weights",
        "Mean share of within-replication sums of squares. Whiskers show 95% bootstrap intervals.")
    for i,row in enumerate(native.itertuples()):
        ax.barh(i,100*row.mean,color=COLORS[i+1],height=.54)
        ax.errorbar(100*row.mean,i,xerr=[[100*(row.mean-row.low)],[100*(row.high-row.mean)]],
                    fmt="none",color="#122f45",capsize=4)
        ax.text(100*row.high+1,i,f"{100*row.mean:.2f}%",va="center",weight="bold")
    ax.set_xlim(0,120*native.high.max())
    ax.set_yticks(range(4),levels)
    ax.invert_yaxis()
    ax.set_xlabel("Weight variation (%)")
    save(fig,"03_variance")
    h = ss.pivot(index="method",columns="level",values="mean").loc[list(METHODS[1:]),list(COMPONENTS)]
    heat("04_permutations","Weight structure after permutation",
         "Each row partitions total weight variation across the four levels (%).",
         h.to_numpy()*100,NAMES[1:],levels,2)
    b = read("batch_differences")
    b = b[b.control==METHODS[1]].set_index("method").loc[list(METHODS[2:])]
    fig,axes = canvas("Redistribution within training batches",
        "Changes from H1 across 9,600 paired steps per method. TV denotes total variation distance.",
        width=11,n=3)
    for i,(key,label) in enumerate([("total_mad","Mean |Δ weight sum|"),("ess_mad","Mean |Δ ESS|"),
                                     ("mechanism_tv","Mechanism share TV (%)")]):
        ax = axes[i]
        v = b[key].to_numpy()*(100 if i==2 else 1)
        ax.barh(range(4),v,color=COLORS[2:],height=.54)
        for j,x in enumerate(v):
            ax.text(x+.02*v.max(),j,f"{x:.2f}",va="center")
        ax.set_yticks(range(4),NAMES[2:] if i==0 else [""]*4)
        ax.set_xlim(0,1.37*v.max())
        ax.invert_yaxis()
        ax.set_xlabel(label)
    save(fig,"05_batches")
    mech = read("by_mechanism").pivot(index="method",columns="mechanism",values=PLAN["primary_metric"])
    heat("06_mechanisms","Accuracy by distribution mechanism",
         "Descriptive averages over 30 independent replications (%). No subgroup significance tests.",
         mech.loc[list(METHODS),PLAN["mechanisms"]].to_numpy()*100,NAMES,
         ["Gaussian","Gaussian mix","Student-t","GARCH","RS-VAR"],2)


if __name__=="__main__":
    render()
