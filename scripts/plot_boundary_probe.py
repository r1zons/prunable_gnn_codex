"""Display the final query replacement and its measured gap to the oracle."""

import csv
from pathlib import Path
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


def plot(source, output):
    with source.open(newline="") as stream:
        rows=list(csv.DictReader(stream))
    baseline,boundary=rows[::2],rows[1::2]
    fig,(ax,text)=plt.subplots(1,2,figsize=(11,3.8),gridspec_kw={"width_ratios":[1.,1.15]})
    for i,(before,after) in enumerate(zip(baseline,boundary)):
        first,last=(float(row["gap_pct"]) for row in (before,after))
        ax.plot([first,last],[i,i],color="#84929d",lw=1.5)
        ax.scatter(first,i,s=75,facecolors="white",edgecolors="#815025",zorder=4,label="Исходный" if i==0 else None)
        ax.scatter(last,i,s=29,color="#176b5b",zorder=5,label="Граничный" if i==0 else None)
        text.text(0,i,f'{before["probe16"]}  →  {after["probe16"]}',va="center",fontsize=10)
    ax.set(yticks=list(range(len(baseline))),yticklabels=[r["grid"] for r in baseline],
           ylim=(len(baseline)-.42,-.57),xlabel="Отставание от допустимого минимума, %")
    ax.grid(axis="x",alpha=.22)
    ax.legend(loc="lower right",frameon=False)
    text.set(ylim=ax.get_ylim(),xlim=(0,1))
    text.axis("off")
    text.set_title("Проба 16 · ранги L1/L2 и cap L1/L2")
    fig.tight_layout()
    fig.savefig(output,dpi=180)


if __name__=="__main__":
    plot(Path(sys.argv[1]),Path(sys.argv[2]))
