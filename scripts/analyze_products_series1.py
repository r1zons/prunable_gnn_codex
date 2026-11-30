"""Create the Products results table and plots from verified POLUS records."""

import argparse
import csv
import json
from pathlib import Path
import statistics

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import Normalize
import numpy as np


def read(path):
    return json.loads(path.read_text())


def heatmaps(rows, out):
    """Draw separate budgets with a common scale for each metric."""
    rows = [r for r in rows if r["strategy"]=="top"]
    metrics = [("validation_delta_pp","Изменение accuracy, п.п.","RdYlGn"),
               ("speedup","Ускорение относительно Dense","Blues")]
    norms = [Normalize(vmin=min(r[key] for r in rows),vmax=max(r[key] for r in rows)) for key,_,_ in metrics]
    for budget in (2,4):
        series = [r for r in rows if sum(r["widths"])==256//budget]
        fig, axes = plt.subplots(2,1,figsize=(max(8,len(series)*1.08),3.4),sharex=True,layout="constrained")
        for i,(ax,(key,title,palette),norm) in enumerate(zip(axes,metrics,norms)):
            vals = [r[key] for r in series]
            im = ax.imshow([vals],aspect="auto",cmap=palette,norm=norm)
            fig.colorbar(im,ax=ax,pad=.02,shrink=.9)
            ax.set(yticks=[],title=title)
            for j,value in enumerate(vals):
                color = im.cmap(norm(value))
                luminance = sum(c*w for c,w in zip(color,(.213,.715,.072)))
                label = f"{value:+.2f}" if i==0 else f"{value:.2f}×"
                ax.text(j,0,label,ha="center",va="center",color="black" if luminance>.50 else "white")
        axes[-1].set_xticks(range(len(series)),[f"{r['widths'][0]}+{r['widths'][1]}" for r in series])
        axes[-1].set_xlabel("Ширина ветвей self + neighbor")
        fig.suptitle(f"Stage A · сжатие ширины в {budget} раза")
        fig.savefig(out/f"stage_a_{budget}x.png",dpi=160)
        plt.close(fig)


def matched_figures(grouped, dense, out):
    """Show the individual random pairs and accuracy trajectories for each architecture."""
    colors = dict(top="#0068a8",bottom="#c23b24",random="#656d76")
    fig_compare, compare = plt.subplots(2,3,figsize=(10,6),sharey=True,layout="constrained")
    fig_curves, curves = plt.subplots(2,3,figsize=(10,6),sharey=True,layout="constrained")
    for (pair,members),ax,curve in zip(grouped.items(),compare.flat,curves.flat):
        title = f"{pair[0]} self + {pair[1]} neighbor"
        ax.set_title(title)
        curve.set_title(title)
        for both in (ax,curve):
            both.axhline(dense["validation"]["accuracy"]*100,ls="--",lw=1,color="#97a0ae")
            both.grid(axis="y",alpha=.2)
        random_index = 0
        for row in members:
            method = row["strategy"]
            color = colors[method]
            alpha = .38 if method=="random" else 1.
            shift = {"top":-.13,"bottom":.13,"random":(random_index-2)*.04}[method]
            random_index += method=="random"
            scores = [100*h["validation"]["accuracy"] for h in row["history"]]
            ax.plot([shift,1+shift],[scores[0],scores[-1]],marker="o",markersize=4,color=color,alpha=alpha)
            curve.plot([h["update"] for h in row["history"]],scores,marker="o",markersize=3,color=color,alpha=alpha)
        ax.set(xticks=[0,1],xticklabels=["До", "160 обновлений"],xlim=(-.38,1.38))
        curve.set_xticks([0,10,25,50,100,160])
    for fig,name,title in [(fig_compare,"stage_b_c_masks","Сравнение масок при одинаковой архитектуре"),
                           (fig_curves,"stage_c_recovery","Восстановление validation accuracy")]:
        from matplotlib.lines import Line2D
        handles = [Line2D([],[],color=v) for v in colors.values()]
        handles.append(Line2D([],[],color="#97a0ae",ls="--"))
        fig.legend(handles,["Top","Bottom","Random, 5 масок","Dense"],loc="outside lower center",ncol=4)
        fig.suptitle(title)
        fig.supylabel("Validation accuracy, %")
        if fig is fig_curves:
            for ax in curves[-1]:
                ax.set_xlabel("Обновления оптимизатора")
        fig.savefig(out/(name+".png"),dpi=160)
        plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("artifact",type=Path)
    parser.add_argument("output",type=Path)
    args = parser.parse_args()
    root,out = args.artifact,args.output
    out.mkdir(parents=True,exist_ok=True)
    dense = read(root/"dense/result.json")
    masks = read(root/"masks/rows.json")
    runs = read(root/"masks/representative/rows.json")+read(root/"finetune/rows.json")
    traces = {r["id"]:r for r in runs}
    test = {(r["id"],r["role"]):r["test"] for r in read(root/"test/result.json")}
    records = [dict(id="dense",strategy="dense",self_width=128,neighbor_width=128,parameters=dense["parameters"],
                    parameter_reduction=0.,validation_zero=dense["validation"]["accuracy"],
                    median_ms=1000*dense["timing"]["median_seconds"],speedup=1,
                    peak_allocated_bytes=dense["timing"]["peak_allocated_bytes"],
                    test_best=test[("dense","best")]["accuracy"],best_update=dense["best_update"])]
    keys = map(tuple,dense["protocol"]["config"]["matched_pairs"])
    grouped = {key:[] for key in keys}
    dense_accuracy = dense["validation"]["accuracy"]
    for row in masks:
        pair = tuple(row["widths"])
        initial = row["validation"]["accuracy"]
        timing = row["timing"]
        record = dict(id=row["id"],self_width=pair[0],neighbor_width=pair[1],strategy=row["strategy"],seed=row["seed"],
                      parameters=row["parameters"],parameter_reduction=row["parameter_reduction"],validation_zero=initial,
                      median_ms=1000*timing["median_seconds"],stdev_ms=1000*timing["stdev_seconds"],
                      speedup=row["speedup"],peak_allocated_bytes=timing["peak_allocated_bytes"],
                      initial_loss_pp=100*(dense_accuracy-initial))
        if row["id"] in traces:
            trace = traces[row["id"]]
            grouped[pair].append(dict(row,history=trace["history"]))
            for role,details in trace["endpoints"].items():
                score = details["validation"]["accuracy"]
                record.update({f"validation_{role}":score,f"test_{role}":test[(row["id"],role)]["accuracy"],
                               f"{role}_update":details["update"],f"{role}_recovery_pp":100*(score-initial),
                               f"{role}_residual_loss_pp":100*(dense_accuracy-score)})
        records.append(record)
    fields = list(dict.fromkeys(k for r in records for k in r))
    with (out/"runs.csv").open("w",newline="") as stream:
        writer = csv.DictWriter(stream,fields,lineterminator="\n")
        writer.writeheader()
        writer.writerows(records)
    assert len(masks)==50 and len(runs)==42 and all(len(v)==7 for v in grouped.values())
    traces_export = dict(dense=dict(history=dense["history"],timing=dense["timing"]),
                         masks=[{k:r[k] for k in ("id","seed","kept_indices","checkpoint_sha256","timing")} for r in masks],
                         finetune=runs)
    (out/"TRACES.json").write_text(json.dumps(traces_export,indent=2,allow_nan=False)+"\n")
    heatmaps(masks,out)
    matched_figures(grouped,dense,out)
    summary = []
    for pair,members in grouped.items():
        top,bottom,*random = members
        get = lambda item,step:100*item["history"][step]["validation"]["accuracy"]
        summary.append(dict(widths=pair,initial_pp=[get(r,0) for r in members],
                            endpoint_pp=[get(r,-1) for r in members],
                            top_bottom_gap_zero_pp=get(top,0)-get(bottom,0),
                            top_bottom_gap_endpoint_pp=get(top,-1)-get(bottom,-1),
                            random_zero_spread_pp=max(get(r,0) for r in random)-min(get(r,0) for r in random),
                            random_endpoint_spread_pp=max(get(r,-1) for r in random)-min(get(r,-1) for r in random),
                            timing_median_spread_ms=1000*(max(r["timing"]["median_seconds"] for r in members)
                                                        -min(r["timing"]["median_seconds"] for r in members)),
                            median_within_stdev_ms=1000*statistics.median(r["timing"]["stdev_seconds"] for r in members)))
    (out/"SUMMARY.json").write_text(json.dumps(dict(dense=records[0],stage_b=summary),indent=2,allow_nan=False)+"\n")


if __name__=="__main__":
    main()
