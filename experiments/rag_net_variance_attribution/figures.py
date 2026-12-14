"""Publication figures exported from the verified V1.1 replicates."""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter
from matplotlib.colors import LinearSegmentedColormap
import numpy as np

from fdgnet.rag_net.variance_attribution import METHODS
from .design import DEST, PLAN

NAVY,TEAL,GRAY,INK,ORANGE = "#193754","#007869","#8495a4","#182c3e","#ab4b21"
COLORS = [NAVY,TEAL,GRAY,TEAL,GRAY,TEAL,GRAY]
SHORT = ["Hard","Full","Full shuffle","History","History shuffle","Future","Future shuffle"]
plt.rcParams.update({"font.family":"DejaVu Sans","font.size":10.5,"text.color":INK,
                     "axes.labelcolor":INK,"xtick.color":INK,"ytick.color":INK,
                     "pdf.fonttype":42,"axes.spines.top":False,"axes.spines.right":False})


def export(fig,name,title,subtitle):
    fig.text(.035,.945,title,fontsize=16,weight="bold",va="top")
    fig.text(.035,.865,subtitle,fontsize=10,color="#41586d",va="top")
    folder = DEST/"figures"
    folder.mkdir(exist_ok=True)
    for suffix in ("pdf","png"):
        fig.savefig(folder/f"{name}.{suffix}",dpi=210,facecolor="white")
    plt.close(fig)


def intervals(ax,frame,labels,colors):
    ax.set_axisbelow(True)
    ax.grid(axis="x",color="#dce4e9")
    ax.set_yticks(range(len(frame)),labels)
    ax.set_ylim(len(frame)-.5,-.5)
    ax.spines["left"].set_visible(False)
    ax.tick_params(axis="y",length=0,pad=8)
    for i,(row,color) in enumerate(zip(frame.itertuples(),colors)):
        ax.plot([100*row.low,100*row.high],[i,i],color=color,lw=2.6,solid_capstyle="round")
        ax.scatter(100*row.mean,i,color=color,s=55,zorder=3,edgecolor="white",lw=.8)
        ax.text(1.03,i,f"{100*row.mean:.3f}",transform=ax.get_yaxis_transform(),va="center",weight="bold")


def render(tables,samples):
    summary = tables["summary"].set_index("method").loc[list(METHODS)].copy()
    summary["mean"] = summary[PLAN["primary_metric"]]
    fig = plt.figure(figsize=(9.6,5.2))
    ax = fig.add_axes([.265,.145,.605,.615])
    intervals(ax,summary,METHODS,COLORS)
    ax.set_xlabel("Within-condition pairwise accuracy (%)",labelpad=9)
    export(fig,"01_accuracy","Held-out accuracy across seven weighting methods",
           "30 independent data replications   /   Point estimates and 95% seed bootstrap intervals")

    pairs = tables["effects"].query("comparison in [2,4,5]")
    fig = plt.figure(figsize=(9.8,4.8))
    ax = fig.add_axes([.16,.18,.70,.56])
    for i,row in enumerate(pairs.itertuples()):
        d = tables["paired_seed_effects"]
        values = d[d.comparison==row.comparison].delta.to_numpy()*100
        ax.scatter(values,i+np.linspace(-.24,.24,len(values)),s=18,color=GRAY,alpha=.6,edgecolor="none")
    ax.axvline(0,ls="--",color=NAVY,lw=1)
    intervals(ax,pairs,["Full","History","Future"],[TEAL]*3)
    ax.set_xlabel("Native minus shuffled accuracy (percentage points)",labelpad=8)
    export(fig,"02_matching","Effect of assigning weights to individual triplets",
           "Each gray dot represents a data replication. Teal segments show 95% paired bootstrap intervals.")

    fig,axes = plt.subplots(1,3,figsize=(11,4.9))
    fig.subplots_adjust(left=.08,bottom=.18,right=.97,top=.68,wspace=.31)
    for ax,key,title in zip(axes,("h","f","mean_variance"),("History / B","Future / (BC)","Full mean variance")):
        x = samples[key]
        # Invertible scale includes negative estimates and the entire upper tail.
        transformed = np.arcsinh(x*1e6)
        ax.hist(transformed,bins=58,weights=np.full(len(x),1/len(x)),color=TEAL)
        if x.min()<0:
            ax.axvline(0,color=ORANGE,lw=1.4)
        ticks = np.array([-10000,-100,-1,0,1,10,100,1000,10000,100000])
        ticks = ticks[(np.arcsinh(ticks)>=ax.get_xlim()[0]) & (np.arcsinh(ticks)<=ax.get_xlim()[1])]
        ticks = ticks[::max(1,int(np.ceil(len(ticks)/6)))]
        ax.set_xticks(np.arcsinh(ticks),[f"{v:g}" for v in ticks],rotation=30)
        ax.set_title(title,fontsize=11,weight="bold")
        ax.yaxis.set_major_formatter(PercentFormatter(1,decimals=0))
    fig.text(.52,.035,"Variance in units of 10⁻⁶   /   inverse hyperbolic sine axis",ha="center")
    export(fig,"03_variance","Raw components of mean-gap variance",
           "All training triplets   /   Orange line marks zero in the history estimate   /   Vertical axis shows share per bin")

    fig,(left,right) = plt.subplots(1,2,figsize=(10.8,5.4))
    fig.subplots_adjust(left=.17,bottom=.17,right=.95,top=.77,wspace=.20)
    for i,name in enumerate(METHODS):
        x = samples[name]
        lo,q1,med,q3,hi = np.percentile(x,[5,25,50,75,95])
        left.plot([lo,hi],[i,i],color=COLORS[i],lw=1.3)
        left.plot([q1,q3],[i,i],color=COLORS[i],lw=8,solid_capstyle="butt")
        left.scatter(med,i,s=27,color="white",edgecolor=NAVY,zorder=5)
        ess = summary.loc[name,"ess"]
        right.barh(i,ess,height=.54,color=COLORS[i])
        right.text(ess+2,i,f"{ess:.1f}",va="center",fontsize=9)
    for ax in (left,right):
        ax.set_ylim(6.5,-.5)
        ax.grid(axis="x",color="#dce4e9")
        ax.set_axisbelow(True)
    left.set_yticks(range(7),SHORT)
    left.set_xlim(-.025,1.025)
    right.set_yticks([])
    right.set_xlim(0,190)
    left.set_xlabel("Training weight",labelpad=8)
    right.set_xlabel("Mean ESS per panel (out of 168)",labelpad=8)
    export(fig,"04_weights","Weight distribution and effective sample size",
           "Lines show the 5th to 95th percentiles. Thick bars show the interquartile range. Circles mark medians.")

    data = tables["by_mechanism"].pivot(index="method",columns="mechanism",values=PLAN["primary_metric"])
    x = data.loc[list(METHODS),PLAN["mechanisms"]].to_numpy()*100
    fig = plt.figure(figsize=(10.2,5.9))
    ax = fig.add_axes([.23,.125,.73,.63])
    ax.imshow(x,aspect="auto",cmap=LinearSegmentedColormap.from_list("sea",["#f1f5f7","#99d0c5","#006258"]))
    for i,j in np.ndindex(x.shape):
        ax.text(j,i,f"{x[i,j]:.2f}%",ha="center",va="center",
                color="white" if x[i,j]>x.min()+.73*np.ptp(x) else INK)
    ax.set_xticks(range(5),["Gaussian","Gaussian mix.","Student-t","GARCH","RS-VAR"])
    ax.set_yticks(range(7),METHODS)
    ax.tick_params(length=0,pad=7)
    for spine in ax.spines.values():
        spine.set_visible(False)
    export(fig,"05_mechanisms","Within-condition accuracy by mechanism",
           "Descriptive means across 30 data replications   /   Each mechanism appears in training and evaluation")


if __name__=="__main__":
    from .analyze import main
    main()
