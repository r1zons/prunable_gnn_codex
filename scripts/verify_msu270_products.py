"""Audit the A100 archive, replay the fixed search on both devices and draw comparisons."""
import argparse
import csv
from decimal import Decimal
import gzip
from hashlib import sha256
from itertools import combinations, product
import json
import math
from pathlib import Path
import statistics as stat

from analyze_zhou_rank_cap_offline import DENSE, Measurement, compare, execute, fastest, key

P100 = Path("research/experiments/zhou_rank_cap_20261202")
OFFLINE = Path("research/experiments/zhou_rank_cap_offline_20261205/RESULTS.json")
TRANSFER = (64,32,4,64)
RANKS = ("exact",64,32,16)
CAPS = ("all",64,16,4)


def read(path):
    return json.loads(path.read_text())


def sha(path):
    return sha256(path.read_bytes()).hexdigest()


def write_csv(path, rows):
    with path.open("x", newline="") as stream:
        writer=csv.DictWriter(stream,fieldnames=list(rows[0]),lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def validate_scores(scores):
    count = scores["count"]
    confusion = scores["confusion"]
    assert count == 39323 == sum(map(sum,confusion))
    correct = sum(row[i] for i,row in enumerate(confusion))
    assert correct == scores["correct"] and scores["accuracy"] == correct/count
    f1 = stat.mean(2*row[i]/(sum(row)+sum(col)) for i,(row,col) in
                   enumerate(zip(confusion,zip(*confusion))) if sum(row)+sum(col))
    assert math.isclose(f1,scores["macro_f1"],rel_tol=1e-12)


def check_timing(timing):
    times=timing["seconds"]
    assert len(times)==5 and min(times)>0 and all(math.isfinite(x) for x in times)
    assert timing["median_seconds"]==stat.median(times)
    assert timing["mean_seconds"]==stat.mean(times)
    assert math.isclose(timing["stdev_seconds"],stat.stdev(times),rel_tol=1e-12)
    assert timing["peak_reserved_bytes"]>=timing["peak_allocated_bytes"]>0


def load_a100(raw, out):
    source = read(raw/"stage-data.json")
    expected_raw = read(Path("research/experiments/msu270_products_rank_cap_20261213/PRODUCTS_RAW_SHA256.json"))
    assert source["raw_sha256"] == expected_raw
    assert source["split_sha256"] == "45d99cfa805038323238476e7a77f41d92d5cee25d314dc13040ec6d8e924e40"
    assert source["shapes"] == {"x":[2449029,100],"edge_index":[2,123718280],"y":[2449029,1]}
    pilot=read(raw/"results/pilot/PILOT.json")
    assert pilot["accepted"] and not pilot["mismatches"] and pilot["parity"]["verified"]
    assert pilot["parity"]["historical_correctness_mask_equal"]
    assert [r["validation"]["correct"] for r in pilot["rows"][:3]] == [36193,36093,35454]
    for row in pilot["rows"]:
        check_timing(row["timing"])
        validate_scores(row["validation"])
    directory=raw/"results/grid"
    frozen=read(directory/"selection.json")
    jobs=[read(path) for path in directory.glob("completed-*.json")]
    assert len(jobs)==1 and jobs[0]["selection_sha256"]==sha(directory/"selection.json")
    environments=[]
    for phase in ("pilot","grid"):
        manifest=raw/("pilot-source.sha256" if phase=="pilot" else "source.sha256")
        for path in (raw/"results"/phase).glob("environment-*.json"):
            record=read(path)
            assert record["source_sha256"]==sha(manifest)
            inputs=read(path.with_name(f"inputs-{record['job']}.json"))
            assert inputs["tensor_sha256"]=="a5250e0765ddacebfd27f0618e1d8784c0ad05a6daf76a7ae41df8253d2a0f76"
            assert inputs["cache_sha256"]==source["cache_sha256"] and inputs["split_sha256"]==source["split_sha256"]
            assert inputs["original_edges"]=={"full":123718152}
            environments.append(record)
    env_by_job={r["job"]:r for r in environments}
    assert all(not r["tf32"] and not r["amp"] and "A100" in r["gpu"] and not r["other_compute_processes"]
               for r in environments)
    assert len({(e["gpu"],e["torch"],e["cuda"]) for e in environments})==1
    old_edges, old_correct={},{}
    with (P100/"products_runs.csv").open() as stream:
        for record in csv.DictReader(stream):
            seed=int(record["seed"]) if record["seed"] else None
            old_edges[record["config"],seed]=[int(record[f"full_edges_{layer}"]) for layer in (1,2)]
            old_correct[record["config"],seed]=int(record["correct"])
    cases, identities={},{}
    for path in (directory/"grid").glob("*.json"):
        row=read(path)
        condition,seed=tuple(row["config"]),row["seed"]
        assert (condition,seed) not in cases and path.stem==f"{key(condition)}-{seed}"
        assert row["checkpoint_sha256"]=="4ec74c01a0b6f4f56aac69208174208aca81228d027efeb69833a178c2d6c56a"
        assert old_edges[key(condition),seed]==row["edges"]["full"]
        assert row["job"] in env_by_job
        for layer,cap in enumerate(condition[2:]):
            identity=("full",) if cap=="all" else (layer,cap,seed)
            assert identities.setdefault(identity,row["graph_sha256"][layer])==row["graph_sha256"][layer]
        validate_scores(row["validation"])
        check_timing(row["timing"])
        cases[condition,seed]=row
    assert len(cases)==736
    config_rows, run_rows = [], []
    points={}
    groups={}
    quality_changes=[]
    for point in product(RANKS,RANKS,CAPS,CAPS):
        seeds=[None] if point[2:]==DENSE[2:] else [101,202,303]
        observations=[cases[point,s] for s in seeds]
        acc=stat.mean(r["validation"]["accuracy"] for r in observations)
        sec=stat.median(r["timing"]["median_seconds"] for r in observations)
        average_f1=stat.mean(r["validation"]["macro_f1"] for r in observations)
        loss=100*(36193/39323-acc)
        total_correct=sum(r["validation"]["correct"] for r in observations)
        feasible=200*(len(seeds)*36193-total_correct)<=len(seeds)*39323
        prior_correct=[old_correct[key(point),s] for s in seeds]
        prior_feasible=200*(len(seeds)*36193-sum(prior_correct))<=len(seeds)*39323
        quality_changes.append(dict(config=key(point),old_correct=prior_correct,new_correct=[o["validation"]["correct"]
                                                                                          for o in observations],
                                    old_feasible=prior_feasible,new_feasible=feasible))
        config_rows.append(dict(name=key(point),config=repr(point),status="OK",accuracy=acc,macro_f1=average_f1,
                                median_seconds=sec,loss_pp=loss,within_tolerance=feasible))
        points[point]=Measurement(Decimal(str(acc)),Decimal(str(sec)))
        groups[key(point)]=dict(config=list(point),accuracy=acc,median_seconds=sec,macro_f1=average_f1,
                                seeds=seeds,correct=[o["validation"]["correct"] for o in observations])
        for r in observations:
            run_rows.append(dict(config=key(point),seed=r["seed"],job=r["job"],
                                 full_edges_l1=r["edges"]["full"][0],full_edges_l2=r["edges"]["full"][1],
                                 layer1_graph_sha256=r["graph_sha256"][0],layer2_graph_sha256=r["graph_sha256"][1],
                                 **{k:r["validation"][k] for k in ("accuracy","macro_f1","correct","count")},
                                 **r["timing"],row_seconds=r["row_seconds"],scoring_seconds=r["scoring_seconds"],
                                 graph_seconds=r["graph_seconds"],graph_evidence_seconds=r["graph_evidence_seconds"],
                                 transfer_seconds=r["transfer_seconds"]))
    assert groups==frozen["groups"]
    oracle=fastest(points,points[DENSE])
    assert key(oracle)==frozen["choices"]["oracle"]["result"]["configuration"]
    for method in ("sensitivity","symmetric","greedy","svd_only"):
        assert frozen["choices"][method]==execute(method,(RANKS,RANKS,CAPS,CAPS),points.__getitem__)
    write_csv(out/"a100_grid.csv",config_rows)
    write_csv(out/"a100_runs.csv",run_rows)
    write_csv(out/"validation_transfer.csv",quality_changes)
    pairs=[]
    finalists=list(dict.fromkeys(frozen["choices"][name]["result"]["configuration"]
                                  for name in ("transfer","sensitivity","oracle")))
    expected_pairs=set(combinations(finalists,2))
    seen_pairs=set()
    for path in sorted(directory.glob("paired-*.json")):
        evidence=read(path)
        first,second=(evidence[k] for k in ("first","second"))
        assert (first,second) in expected_pairs and (first,second) not in seen_pairs
        seen_pairs.add((first,second))
        pair_seeds=[None] if first.endswith("-all-all") and second.endswith("-all-all") else [101,202,303]
        assert [sample["seed"] for sample in evidence["samples"]]==pair_seeds
        for sample in evidence["samples"]:
            times=sample["timing"]
            blocks=sample["blocks"]
            for i, block in enumerate(blocks):
                expected_order=[first,second] if i%2==0 else [second,first]
                assert block["order"]==expected_order
            for name in (first,second):
                seq=[block["seconds"][name] for block in blocks]
                assert len(seq)==10 and times[name]["seconds"]==seq
                assert times[name]["median_seconds"]==stat.median(seq)
            differences=[1000*(b["seconds"][second]-b["seconds"][first]) for b in blocks]
            pairs.append(dict(first=first,second=second,seed=sample["seed"],
                              first_ms=1000*times[first]["median_seconds"],
                              second_ms=1000*times[second]["median_seconds"],
                              median_second_minus_first_ms=stat.median(differences),
                              minimum_ms=min(differences),maximum_ms=max(differences),
                              practical_tie=evidence["practical_tie"],all_deltas_ms=differences))
    if pairs:
        write_csv(out/"paired.csv",pairs)
    assert seen_pairs==expected_pairs
    profiles=[]
    for path in sorted(directory.glob("profile-*.json")):
        row=read(path)
        check_timing(row["ordinary"])
        accumulators=[sum(s["stage_ms"] for s in stages if s["operation"]=="sparse_aggregation")
                      for stages in row["passes"]]
        median=stat.median(accumulators)
        time=1000*row["ordinary"]["median_seconds"]
        profiles.append(dict(config=key(row["config"]),seed=row["seed"],ordinary_ms=time,
                             aggregation_ms=median,aggregation_fraction=median/time,
                             median_stages_ms={f"{layer}:{name}":stat.median(
                                 next(s["stage_ms"] for s in stages if (s["layer"],s["operation"])==(layer,name))
                                 for stages in row["passes"]) for layer,name in
                                 [(s["layer"],s["operation"]) for s in row["passes"][0]]}))
    expected_profiles={key(DENSE),"64-32-all-all","exact-exact-4-64",key(TRANSFER),key(oracle)}
    assert {row["config"] for row in profiles}==expected_profiles
    write_csv(out/"profiles.csv",profiles)
    return dict(pilot=pilot,environments=environments,input_provenance=source,deterministic_choices=frozen["choices"],
                case_count=len(cases),total_graph_seconds=sum(r["graph_seconds"] for r in run_rows),
                total_transfer_seconds=sum(r["transfer_seconds"] for r in run_rows),
                total_graph_evidence_seconds=sum(r["graph_evidence_seconds"] for r in run_rows),
                pairs=pairs,profiles=profiles)


def scatter_and_queries(out, metrics):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig,axes=plt.subplots(1,2,figsize=(11.5,5.0))
    fig.suptitle("ogbn-products · Парето-фронты на P100 и A100", fontsize=15, weight="bold")
    styles={"dense":("Dense","#222222","o"),"transfer":("Перенос P100","#AA5724","s"),
            "sensitivity":("Выбор 16 проб","#5D4090","D"),"exhaustive":("Минимум сетки","#136855","*")}
    for ax,(device,path) in zip(axes, (("P100",P100/"products_grid.csv"),("A100",out/"a100_grid.csv"))):
        with path.open() as stream:
            rows={r["name"]:(1000*float(r["median_seconds"]),100*float(r["accuracy"])) for r in csv.DictReader(stream)}
        ax.scatter(*zip(*rows.values()),s=10,color="#88A1AD",alpha=.7)
        frontier=[]
        best=-math.inf
        for time,acc in sorted(rows.values(),key=lambda value:(value[0],-value[1])):
            if acc>best:
                frontier.append((time,acc))
                best=acc
        ax.plot(*zip(*frontier),color="#126855",linewidth=1.2,label="Парето-фронт")
        ax.axhline(rows[key(DENSE)][1]-.5,color="#A55B2A",ls="--",lw=1,label="Допуск 0,5 п.п.")
        choices=metrics[device]
        for tag,(label,color,marker) in styles.items():
            ax.scatter(*rows[choices[tag]["configuration"]],marker=marker,s=90,color=color,
                       edgecolor="white",linewidth=.7,zorder=6,label=label)
        if device=="A100":
            inset=ax.inset_axes([.51,.10,.46,.39])
            local=rows[choices["sensitivity"]["configuration"]]
            oracle=rows[choices["exhaustive"]["configuration"]]
            cut=rows[key(DENSE)][1]-.5
            inset.scatter(*zip(*rows.values()),s=8,color="#88A1AD",alpha=.7)
            inset.plot(*zip(*frontier),color="#126855",linewidth=1)
            inset.axhline(cut,color="#A55B2A",ls="--",lw=.8)
            inset.scatter(*local,s=34,marker="D",color="#5D4090",edgecolor="white",linewidth=.4,zorder=4)
            inset.scatter(*oracle,s=50,marker="*",color="#136855",edgecolor="white",linewidth=.4,zorder=4)
            inset.set(xlim=(min(local[0],oracle[0])-3,max(local[0],oracle[0])+4),
                      ylim=(min(cut,local[1],oracle[1])-.02,max(local[1],oracle[1])+.04),
                      title="Финалисты A100")
            inset.grid(alpha=.22)
            inset.tick_params(labelsize=7)
            inset.title.set_fontsize(8)
        ax.set(title=device,xlabel="Полный проход, мс",ylabel="Точность на валидации, %")
        ax.grid(alpha=.22)
    handles,labels=axes[0].get_legend_handles_labels()
    fig.legend(handles,labels,ncol=3,loc="lower center",frameon=False)
    fig.subplots_adjust(bottom=.225,top=.86,wspace=.31)
    fig.savefig(out/"pareto.png",dpi=180)
    plt.close(fig)
    fig,axes=plt.subplots(1,2,figsize=(11.5,4.3))
    with gzip.open(out/"search_traces.jsonl.gz","rt") as stream:
        trials=[json.loads(line) for line in stream]
    for ax,device in zip(axes,("P100","A100")):
        lines=[r for r in trials if r["dataset"]==device and r["strategy"]=="sensitivity"]
        trace=lines[0]["trace"]
        times=[]
        chosen=math.inf
        dense=metrics[device]["dense"]["accuracy"]
        for query in trace:
            if not query["charged"]:
                continue
            if dense-query["accuracy"]<=.005:
                chosen=min(chosen,1000*query["median_seconds"])
            times.append(chosen)
        assert len(times)==16
        ax.step(range(1,17),times,where="post",color="#63469E",label="Чувствительность")
        ax.axhline(1000*metrics[device]["exhaustive"]["median_seconds"],color="#126855",ls="--",label="Минимум сетки")
        ax.set(title=device,xlabel="Число уникальных запросов",ylabel="Лучшее допустимое время, мс",xticks=[1,4,7,10,13,16])
        ax.grid(alpha=.22)
    axes[0].legend(frameon=False)
    fig.tight_layout()
    fig.savefig(out/"search_best_time.png",dpi=180)
    plt.close(fig)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("raw",type=Path)
    parser.add_argument("out",type=Path)
    args=parser.parse_args()
    args.out.mkdir(parents=True,exist_ok=True)
    evidence=load_a100(args.raw,args.out)
    with gzip.open(args.out/"search_traces.jsonl.gz","xb") as traces:
        p100=compare(P100/"products_grid.csv",traces,"P100")
        a100=compare(args.out/"a100_grid.csv",traces,"A100")
    old=read(OFFLINE)["datasets"]["products"]
    assert json.loads(json.dumps(p100))==old
    studies={"P100":p100,"A100":a100}
    results={}
    comparisons=[]
    for device,study in studies.items():
        picks={tag:study[tag] for tag in ("dense","exhaustive")}
        picks.update({name:row["result"] for name,row in study["strategies"].items()})
        if device=="P100":
            picks["transfer"]=dict(picks["exhaustive"])
            with (P100/"products_grid.csv").open() as stream:
                cap=min((r for r in csv.DictReader(stream) if r["family"]=="caps_only" and r["within_tolerance"]=="True"),
                        key=lambda r:(float(r["median_seconds"]),-float(r["accuracy"]),r["name"]))
            picks["cap_only"]=dict(configuration=cap["name"],accuracy=float(cap["accuracy"]),
                                   median_seconds=float(cap["median_seconds"]),loss_pp=float(cap["loss_pp"]),feasible=True)
        else:
            picks.update({name:evidence["deterministic_choices"][name]["result"] for name in ("transfer","cap_only")})
        picks["random_median"]=study["random"]["median_example"]
        ref=picks["exhaustive"]["median_seconds"]
        for name,row in picks.items():
            comparisons.append(dict(device=device,method=name,configuration=row["configuration"],
                                    validation_accuracy_pct=100*row["accuracy"],loss_pp=row["loss_pp"],feasible=row["feasible"],
                                    latency_ms=1000*row["median_seconds"],speedup=picks["dense"]["median_seconds"]/row["median_seconds"],
                                    gap_pct=100*(row["median_seconds"]/ref-1)))
        results[device]=picks
    write_csv(args.out/"comparison.csv",comparisons)
    with (args.out/"RESULTS.json").open("x") as stream:
        json.dump(dict(evidence=evidence,studies=studies,comparisons=comparisons),stream,indent=2)
    scatter_and_queries(args.out,results)
    print("Verified 736 A100 rows, historical replay and both comparisons")


if __name__=="__main__":
    main()
