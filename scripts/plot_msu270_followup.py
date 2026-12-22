"""Generate Russian figures from independently verified test and timing CSV files."""

import argparse
import csv
from pathlib import Path
from statistics import median

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

DATASETS=(("arxiv","ogbn-arxiv"),("products","ogbn-products"))
CONDITIONS=(("cold","Холодный кэш"),("prepared","Готовый кэш"))
ARMS=(("dense","Dense","#6c7788"),("transfer","Перенос","#338065"),
      ("original","13 + 3","#315ba8"),("symmetric","Симметричный","#d17d2e"),("greedy","Жадный","#8752a5"))
POINTS=(1,10,100,1000,10000,100000)


def records(path):
    with path.open(newline="") as stream:
        return list(csv.DictReader(stream))


def test_plot(rows, output):
    labels=dict((name,(label,color)) for name,label,color in ARMS)
    labels.update(boundary=("Граничный 13 + 2 + 1","#b83833"),relaxed=("Ослабленный 13 + 3","#6c9842"),
                  svd_only=("Только SVD","#8a6246"),cap_only=("Только cap","#393d54"))
    figure,axes=plt.subplots(1,2,figsize=(11,4.2),sharex=True,sharey=True,constrained_layout=True)
    for ax,(ds,title) in zip(axes,DATASETS):
        for i,(name,(label,color)) in enumerate(labels.items()):
            group=[r for r in rows if r["dataset"]==ds and r["method"]==name]
            ax.scatter([float(r["validation_loss_pp"]) for r in group],[float(r["test_loss_pp"]) for r in group],
                       marker=("o","x","+","^","s","d","v","1","2")[i],color=color,label=label,s=36,alpha=.83)
        ax.axhline(.5,lw=1,color="#333333",linestyle="--")
        ax.axvline(.5,lw=1,color="#333333",linestyle="--")
        ax.set_title(title)
        if not any(r["dataset"] == ds for r in rows):
            ax.text(.5, .47, "Тестовые оценки отсутствуют", transform=ax.transAxes,
                    ha="center", va="center", color="#3b4554")
        ax.set_xlabel("Потеря accuracy на validation, п.п.")
        ax.grid(alpha=.2)
    axes[0].set_ylabel("Потеря accuracy на test, п.п.")
    axes[1].legend(frameon=False,fontsize=7)
    figure.savefig(output/"validation_test.png",dpi=180)
    plt.close(figure)


def cost_plot(rows, output):
    figure,axes=plt.subplots(1,2,figsize=(11,4.2),constrained_layout=True)
    for ax,(ds,title) in zip(axes,DATASETS):
        for i,(arm,_,color) in enumerate(ARMS):
            for j,(condition,description) in enumerate(CONDITIONS):
                vals=[float(r["preparation_seconds"]) for r in rows if r["dataset"]==ds and
                      r["method"]==arm and r["condition"]==condition]
                m=median(vals)
                ax.errorbar(i+(j-.5)*.24,m,yerr=[[m-min(vals)],[max(vals)-m]],fmt=("o","s")[j],color=color,
                            capsize=3,label=description if i==0 else None)
        ax.set_title(title)
        ax.set_xticks(range(len(ARMS)),[a[1] for a in ARMS],rotation=16)
        ax.set_ylabel("Подготовка, с")
        ax.set_yscale("symlog",linthresh=1)
        ax.grid(axis="y",alpha=.2)
        ax.legend(frameon=False,fontsize=8)
    figure.suptitle("Медиана и диапазон времени подготовки по парным блокам")
    figure.savefig(output/"preparation_cost.png",dpi=180)
    plt.close(figure)


def total_plot(rows, output):
    figure,axes=plt.subplots(2,2,figsize=(10,7),sharex=True,constrained_layout=True)
    palette={"dense":"#6c7788","transfer":"#338065","original":"#315ba8"}
    for i,(ds,title) in enumerate(DATASETS):
        for j,(condition,description) in enumerate(CONDITIONS):
            ax=axes[i,j]
            g=[r for r in rows if r["dataset"]==ds and r["condition"]==condition and
               r["primary"]=="True" and r["scenario"]=="shared_inventory" and r["method"]=="original"]
            for baseline in ("dense","transfer"):
                r=[x for x in g if x["baseline"]==baseline]
                ax.plot(POINTS,[median(float(x[f"baseline_total_{n}_seconds"]) for x in r) for n in POINTS],
                        marker=".",label={"dense":"Dense","transfer":"Перенос"}[baseline],color=palette[baseline])
                if baseline=="dense":
                    ax.plot(POINTS,[median(float(x[f"method_total_{n}_seconds"]) for x in r) for n in POINTS],
                            marker=".",label="13 + 3",color=palette["original"])
                crosses=[int(x["first"]) for x in r if x["regime"]=="later" and x["unstable"]=="False"]
                visible=[v for v in crosses if min(POINTS)<=v<=max(POINTS)]
                if visible:
                    at=median(visible)
                    y=median(float(x["baseline_cost_seconds"])+at*float(x["baseline_forward_seconds"]) for x in r)
                    ax.scatter([at],[y],s=40,marker="D",edgecolors=palette[baseline],facecolors="white",zorder=4)
            ax.set_title(f"{title} · {description.lower()}")
            ax.set_xscale("log")
            ax.set_yscale("log")
            ax.grid(alpha=.2,which="both")
            if i==1:
                ax.set_xlabel("Число свежих проходов")
            if j==0:
                ax.set_ylabel("Подготовка + инференс, с")
    axes[0,0].legend(frameon=False,fontsize=8)
    figure.suptitle("Полное время и парные точки окупаемости")
    figure.savefig(output/"amortization.png",dpi=180)
    plt.close(figure)


def main(args):
    args.output.mkdir(exist_ok=True,parents=True)
    test_plot(records(args.test/"test_methods.csv"),args.output)
    cost_plot(records(args.cost/"cost_runs.csv"),args.output)
    total_plot(records(args.cost/"crossovers.csv"),args.output)


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("test",type=Path)
    cli.add_argument("cost",type=Path)
    cli.add_argument("output",type=Path)
    main(cli.parse_args())
