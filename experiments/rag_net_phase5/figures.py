"""Export paired effects on the held-out ranking accuracy."""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import MultipleLocator
import numpy as np
import pandas as pd

from .analyze import PRIMARY
from .design import DEST


def main():
    table = pd.read_csv(DEST/"effects.csv").query("metric == @PRIMARY and family == 'primary'")
    if len(table)!=8:
        raise ValueError("Expected the eight unique primary comparisons")
    labels = [f"{row.method} vs {row.control}" for row in table.itertuples()]
    y = np.arange(len(table))[::-1]
    fig, ax = plt.subplots(figsize=(8.6,4.35),layout="constrained")
    ax.axvline(0,color="#657988",ls="--",lw=1)
    for index,row in enumerate(table.itertuples()):
        color = "#146b78" if row.p_holm < .05 else "#4f6172"
        ax.errorbar(row.mean*100,y[index],
                    xerr=[[100*(row.mean-row.low)],[100*(row.high-row.mean)]],
                    color=color,fmt="o",markersize=5,capsize=3,lw=1.7)
    ax.set_yticks(y,labels)
    ax.set_title("RAG-Net A1 and A3  |  Paired held-out accuracy",loc="left",pad=11,weight="bold")
    ax.set_xlabel("Accuracy difference (percentage points) with seed-level 95% bootstrap intervals")
    ax.xaxis.set_minor_locator(MultipleLocator(.5))
    ax.grid(axis="x",alpha=.19)
    ax.spines[["top","right","left"]].set_visible(False)
    ax.tick_params(axis="y",length=0,pad=10)
    for suffix in ("pdf","png"):
        fig.savefig(DEST/f"paired_accuracy.{suffix}",dpi=220)


if __name__=="__main__":
    main()
