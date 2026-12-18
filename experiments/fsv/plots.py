from .base import *
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import TwoSlopeNorm

BLUE="#245a87"
GREEN="#00776e"
RED="#b34226"
DARK="#153047"
plt.rcParams.update({"font.size":10,"axes.titleweight":"bold","axes.titlecolor":DARK,
                     "axes.spines.top":False,"axes.spines.right":False,"axes.spines.left":False,
                     "ytick.major.size":0,"pdf.fonttype":42})


def emit(fig,name):
    for ext in ["png","pdf"]:
        fig.savefig(FIG/(name+"."+ext),dpi=190,bbox_inches="tight")
    plt.close(fig)


def forest(ax,source,title,labels):
    tab=pd.read_csv(ST/(source+".csv"))
    ax.axvline(0,color="#718696",ls="--",lw=1)
    for i,r in enumerate(tab.itertuples()):
        color=GREEN if r.supported else BLUE
        ax.plot([r.low*100,r.high*100],[i,i],lw=2.5,color=color)
        ax.scatter(100*r.mean,i,c=color,s=42,zorder=3)
        ax.text(1.03,i,f"{100*r.mean:+.3f}",transform=ax.get_yaxis_transform(),va="center",color=color)
    ax.set_yticks(range(len(tab)),labels)
    ax.set_ylim(len(tab)-.5,-.5)
    ax.set_xlabel("Accuracy difference (pp)")
    ax.set_title(title,loc="left",pad=13)


def core():
    fig,axs=plt.subplots(1,2,figsize=(11,3.7),layout="constrained")
    forest(axs[0],"geometry","Frozen candidate vs. controls",
           ["U-Hard","U-MultiSample","Rank-N-Contrast","Relative MMD","Bootstrap"])
    forest(axs[1],"factorial","Balanced weight ablation",
           ["Group only − Hard","Within only − Hard","Native − Group only","Native − Within only","Interaction"])
    fig.supxlabel("Paired 95% bootstrap intervals over 30 data seeds   •   Green indicates full support",fontsize=9)
    emit(fig,"effects")
    fig,axs=plt.subplots(1,2,figsize=(10,4),layout="constrained")
    noise=pd.read_csv(AGG/"noise_summary.csv")
    for ax,role in zip(axs,["train","test"]):
        sub=noise.query("mechanism=='all' and teacher=='U' and split==@role")
        x=np.arange(len(sub))
        for j,(metric,label,col) in enumerate([("rer","Teacher",BLUE),("net","Network",RED)]):
            values=sub.rer if not j else sub.rer-sub.net
            bars=ax.bar(x+(j-.5)*.36,values*100,.34,label=label,color=col)
            ax.bar_label(bars,fmt="%.1f",fontsize=8,padding=3)
        ax.set_xticks(x,["U-Hard","Vote","Relative MMD","Native"],rotation=12)
        ax.set_title(role.title()+" triplets",loc="left")
        ax.set_ylabel("Oracle ranking error (%)")
        ax.margins(y=.23)
    axs[0].legend(ncol=2,frameon=False,loc="upper left")
    emit(fig,"noise")


def boundaries():
    tab=pd.read_csv(AGG/"joint.csv")
    fig,(a,b)=plt.subplots(1,2,figsize=(11,4),layout="constrained")
    values=tab.groupby(["M","R"]).gain.mean().unstack().to_numpy()*100
    im=a.imshow(values,cmap="GnBu",vmin=min(0,values.min()),vmax=values.max()*1.2)
    for (i,j),v in np.ndenumerate(values):
        a.text(j,i,f"{v:+.2f}",ha="center",va="center",weight="bold",color="white" if v>values.max()*.85 else DARK)
    a.set_xticks(range(3),P["grid"])
    a.set_yticks(range(3),P["grid"])
    a.set(xlabel="Future samples R",ylabel="Auxiliary histories M")
    a.set_title("Native − U-Hard (pp)",loc="left")
    mx=tab.gain.abs().quantile(.98)*100
    for marker, (name,g) in zip(["o","s","^","D","P"],tab.groupby("mechanism")):
        sc=b.scatter(g.rer*100,g.auroc,c=g.gain*100,s=17,alpha=.65,marker=marker,
                     cmap="RdBu",vmin=-mx,vmax=mx,lw=0,label=name)
    b.legend(frameon=False,fontsize=7,ncol=2)
    b.set(xlabel="Teacher ranking error (%)",ylabel="Within-mechanism risk AUROC")
    b.set_title("Mechanism × budget × seed",loc="left")
    fig.colorbar(sc,ax=b,label="Gain (pp)",extend="both")
    emit(fig,"boundary")


if __name__=="__main__":
    import sys
    boundaries() if "boundary" in sys.argv else core()
