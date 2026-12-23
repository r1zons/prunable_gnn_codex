"""Russian figures and checkpoint-level summaries for order and profile transfer."""

import argparse
import csv
from pathlib import Path
from statistics import median

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from verify_msu270_followup_cost import emit

DS=("arxiv","products")
CACHE=("cold","prepared")
LABEL={"cold":"холодный","prepared":"готовый","fresh":"Свежий 13 + 3","profile_four":"Профиль + 4",
       "profile_zero":"Профиль + 0","transfer":"Перенос","top_two":"Исторический top‑2","cap_outer":"Симметричный"}
COLORS=dict(zip(tuple(LABEL)[2:],("#365a9d","#b64034","#a87e31","#378763","#72609a","#5b6779")))


def read(path):
    with path.open(newline="") as stream:
        return list(csv.DictReader(stream))


def stats(values):
    return dict(median=median(values),min=min(values),max=max(values))


def report(results,output):
    output.mkdir()
    ar=read(results/"order_runs.csv")
    br=read(results/"transfer_runs.csv")
    cr=read(results/"crossovers.csv")
    pair,index=[],{}
    for r in ar:
        k=tuple(r[t] for t in ("dataset","condition","seed","rep"))
        other=index.setdefault(k,{})
        other[r["arm"]]=r
    for (ds,c,seed,rep),arms in sorted(index.items()):
        a,b=arms["rank_outer"],arms["cap_outer"]
        old,new=(float(r["prep_seconds"]) for r in (a,b))
        pair.append(dict(dataset=ds,condition=c,seed=seed,rep=rep,rank_seconds=old,cap_seconds=new,
                         savings_seconds=old-new,savings_pct=100*(old-new)/old,rank_loads=int(a["cache_misses"]),
                         cap_loads=int(b["cache_misses"]),same_winner=a["selected"]==b["selected"]))
    emit(output/"order_pairs.csv",pair)
    summary=[]
    for ds in DS:
        for c in CACHE:
            group=[r for r in br if r["dataset"]==ds and r["condition"]==c]
            for arm in COLORS:
                main=[r for r in group if r["arm"]==arm and r["primary"]=="True"]
                all_obs=[r for r in group if r["arm"]==arm]
                if not main:
                    continue
                summary.append(dict(dataset=ds,condition=c,arm=arm,n=len(main),
                                    exact=sum(r["exact"]=="True" for r in main),within3=sum(r["within_three"]=="True" for r in main),
                                    prep_median_s=median(float(r["prep_seconds"]) for r in main),
                                    gap_median_pct=median(float(r["latency_gap_pct"]) for r in main),
                                    max_gap_pct=max(float(r["latency_gap_pct"]) for r in main),
                                    worst_repeat_gap_pct=max(float(r["latency_gap_pct"]) for r in all_obs),
                                    median_speedup=median(float(r["speedup"]) for r in main),
                                    repeat_count=len(all_obs)))
    emit(output/"transfer_summary.csv",summary)

    fig,axes=plt.subplots(2,2,figsize=(10,6),constrained_layout=True)
    for i,ds in enumerate(DS):
        for j,c in enumerate(CACHE):
            ax=axes[i,j]
            g=[r for r in pair if (r["dataset"],r["condition"])==(ds,c)]
            for r in g:
                ax.plot([0,1],[r["rank_seconds"],r["cap_seconds"]],color="#44658d",alpha=.72,marker="o")
            ax.set_xticks([0,1],["Ранг снаружи","Cap снаружи"])
            ax.set_ylabel("Подготовка, с")
            ax.set_title(f"{ds} · {LABEL[c]} кэш")
            ax.grid(axis="y",alpha=.22)
            if g:
                ax.text(.5,.94,f"Загрузки: {median(r['rank_loads'] for r in g):g} → {median(r['cap_loads'] for r in g):g}",
                        ha="center",va="top",transform=ax.transAxes,color="#29394b")
    fig.savefig(output/"order.png",dpi=180)
    plt.close(fig)

    fig,axes=plt.subplots(1,2,figsize=(10,4.7),constrained_layout=True)
    for ax,ds in zip(axes,DS):
        for a,color in COLORS.items():
            first=[r for r in br if r["dataset"]==ds and r["arm"]==a and r["primary"]=="True"]
            for c,marker in zip(CACHE,("o","s")):
                g=[r for r in first if r["condition"]==c]
                ax.scatter([float(r["prep_seconds"]) for r in g],[float(r["latency_gap_pct"]) for r in g],
                           color=color,marker=marker,label=LABEL[a] if c=="cold" else None,alpha=.86)
        ax.axhline(3,ls="--",lw=1,color="#444444")
        ax.set_xscale("log")
        if ds=="products":
            ax.set_yscale("symlog",linthresh=3)
            ax.set_ylim(bottom=-0.25)
            ax.set_yticks([0,1,3,10,30,100,230],["0","1","3","10","30","100","230"])
        ax.set_title(ds)
        ax.set_xlabel("Подготовка, с (● холодный, ■ готовый)")
        ax.set_ylabel("Отставание от минимума сетки, %")
        ax.grid(alpha=.22)
    axes[1].legend(frameon=False,fontsize=8)
    fig.savefig(output/"cost_gap.png",dpi=180)
    plt.close(fig)

    fig,axes=plt.subplots(2,2,figsize=(10,7),constrained_layout=True)
    passes=(1,10,100,1000,10000,100000)
    for i,ds in enumerate(DS):
        for j,c in enumerate(CACHE):
            ax=axes[i,j]
            for baseline,line in (("fresh","-"),("transfer","--")):
                rows=[r for r in cr if r["study"]=="B" and r["dataset"]==ds and r["condition"]==c and r["rep"]=="0"
                      and r["scenario"]=="shared" and r["primary_seed"]=="True" and r["a"]=="profile_four" and r["b"]==baseline]
                if not rows:
                    continue
                for role,label,colour in (("a","Профиль + 4",COLORS["profile_four"]),("b",LABEL[baseline],COLORS[baseline])):
                    if role=="a" and baseline!="fresh":
                        continue
                    ax.plot(passes,[median(float(r[f"{role}_total_{n}"]) for r in rows) for n in passes],
                            marker=".",label=label,color=colour,ls=line if role=="b" else "-")
                for r in rows:
                    if r["regime"]=="later" and r["unstable"]=="False" and int(r["first"])<=100000:
                        n=int(r["first"])
                        y=float(r["b_cost"])+n*float(r["b_ms"])/1000
                        ax.scatter([n],[y],marker="D",s=26,edgecolors=COLORS[baseline],
                                   facecolors="white",zorder=4)
            ax.set(xscale="log",yscale="log",title=f"{ds} · {LABEL[c]} кэш",
                   xlabel="Число свежих проходов",ylabel="Полное время, с")
            ax.grid(alpha=.2)
    axes[0,0].legend(frameon=False,fontsize=8)
    fig.suptitle("Медианы полного времени и точки окупаемости отдельных пар")
    fig.savefig(output/"amortization.png",dpi=180)
    plt.close(fig)


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("results",type=Path)
    cli.add_argument("output",type=Path)
    report(**vars(cli.parse_args()))
