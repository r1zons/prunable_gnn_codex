"""Independently replay raw timing medians, keys, predictions and acquisition costs."""

import argparse
from collections import Counter, defaultdict
import csv
from datetime import datetime
from hashlib import sha256
from itertools import product
import json
from math import isclose, isfinite
from pathlib import Path
import random
from statistics import median, mean

import yaml

from msu270_isolated_metrics import describe, percentile, selection


METRICS = ("delta", "raw", "full")


def read(path):
    """Read immutable JSON evidence."""
    return json.loads(path.read_text())


def sha(path):
    """Hash recorded file bytes."""
    with path.open("rb") as stream:
        return sha256(stream.read()).hexdigest()


def close(a,b):
    if not isclose(a,b,abs_tol=1e-10,rel_tol=1e-12):
        raise ValueError(f"Mismatch: {a} versus {b}")


def samples(row, cfg, copy=False):
    """Reconstruct the estimator from untrimmed samples and check complete recording."""
    warm, timed, copies = (row[k] for k in ("warmup_seconds","seconds","input_preparation_seconds"))
    assert len(warm)==cfg["warmup"] and len(timed)==cfg["repeats"]
    assert len(copies)==(len(warm)+len(timed) if copy else 0)
    assert all(isfinite(x) and x>0 for x in [*warm,*timed,*copies,row["wall_seconds"]])
    assert sum(warm)+sum(timed)+sum(copies)<=row["wall_seconds"]+1e-8
    assert 0<row["peak_allocated_bytes"]<=row["peak_reserved_bytes"]
    close(median(timed), row["median_seconds"])
    return 1000*median(timed)


def seed_set(config, states, seeds):
    return [None] if all(states[i][1]=="all" for i in config) else seeds


def write_csv(path, rows):
    """Write one complete reproducible table."""
    with path.open("x",newline="") as stream:
        writer=csv.DictWriter(stream,fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)


def acquisition(root, plan, cfg):
    """Validate all acquisition identities and actual order."""
    isolated,anchors = {},{}
    times=defaultdict(list)
    table=[]
    order_counts=defaultdict(Counter)
    assert len(list((root/"acquisition").glob("*.json")))==len(plan["acquisition"])
    for i,expected in enumerate(plan["acquisition"]):
        row=read(root/"acquisition"/f"{i:03d}.json")
        assert row["sequence"]==i and all(row[k]==v for k,v in expected.items())
        layer,state,seed=(row[k] for k in ("layer","state","seed"))
        first=row["first"]
        expected_order=[first, "full" if first=="isolated" else "isolated"] if state else ["isolated"]
        assert row["order"]==expected_order and set(row["timings"])==set(expected_order)
        if state:
            order_counts[layer,plan["states"][state][0]][first]+=1
        for method in expected_order:
            rec=row["timings"][method]
            value=samples(rec,cfg)
            dst=isolated if method=="isolated" else anchors
            assert (layer,state,seed) not in dst
            dst[layer,state,seed]=value
            times[method].append(rec)
            table.append(dict(depth=plan["depth"],layer=layer,state=state,seed=seed,method=method,
                              sequence=i,position=expected_order.index(method),median_ms=value,
                              warmup_seconds=json.dumps(rec["warmup_seconds"]),
                              seconds=json.dumps(rec["seconds"]),
                              warm_first_over_median=rec["warmup_seconds"][0]/rec["median_seconds"],
                              warm_last_over_median=rec["warmup_seconds"][-1]/rec["median_seconds"],
                              sample_first_over_median=rec["seconds"][0]/rec["median_seconds"],
                              peak_allocated_bytes=rec["peak_allocated_bytes"],
                              peak_reserved_bytes=rec["peak_reserved_bytes"]))
    assert all(abs(n["isolated"]-n["full"])<=1 for n in order_counts.values())
    assert len(isolated)==plan["counts"]["isolated"] and len(anchors)+1==plan["counts"]["anchors"]
    return isolated,anchors,times,table


def validate_predictions(root, plan, isolated, anchors, dense, tail):
    """Independently calculate each matched-seed estimate and verify the freeze hashes."""
    freeze=read(root/"FROZEN.json")
    series=root/"predictions-seed.json"
    combined=root/"predictions.json"
    assert sha(series)==freeze["seed_sha256"] and sha(combined)==freeze["aggregated_sha256"]
    raw,aggregates=read(series),read(combined)
    states,predicted=plan["states"],{}
    assert len(raw)==3*16**plan["depth"]-2*4**plan["depth"]
    assert len(aggregates)==16**plan["depth"]
    cursor=0
    for expected,row in zip(product(range(16),repeat=plan["depth"]),aggregates):
        seeds=seed_set(expected,states,plan["seeds"])
        numbers=defaultdict(list)
        assert tuple(row["config"])==expected and row["seeds"]==len(seeds)
        for seed in seeds:
            rec=raw[cursor]
            cursor+=1
            assert tuple(rec["config"])==expected and rec["seed"]==seed
            delta,raw_sum,full = dense,tail,dense
            for i,s in enumerate(expected):
                use=seed if states[s][1]!="all" else None
                layer_time=isolated[i,s,use]
                raw_sum+=layer_time
                delta+=layer_time-isolated[i,0,None]
                if s!=0:
                    full+=anchors[i,s,use]-dense
            for metric,value in zip(METRICS,(delta,raw_sum,full)):
                close(value,rec[metric])
                numbers[metric].append(value)
        predicted[expected]={metric:median(numbers[metric]) for metric in METRICS}
        for metric in METRICS:
            close(predicted[expected][metric],row[metric])
    assert cursor==len(raw)
    return predicted,freeze


def costs(root, plan, complete, dense, times, freeze):
    """Charge the same Dense reference and required shared preparation once to each method."""
    events=read(root/"graph-events.json")
    common_events=[r for r in events if r["phase"] in ("setup","acquisition")]
    graph_costs={f"graph_{name}_s":sum(r[name+"_seconds"] for r in common_events)
                 for name in ("build","read","hash","transfer")}
    graph_events=sum(graph_costs.values())
    shared=complete["setup_seconds"]+complete["factorization_seconds"]+graph_events
    dense_pass=sum(dense["seconds"])+sum(dense["warmup_seconds"])
    dense_wall=dense["wall_seconds"]+dense["model_seconds"]
    tail=read(root/"tail.json")
    acquisition_disk=sum(r["store_seconds"] for r in common_events)
    controls=[read(p)["timing"] for p in (root/"controls").glob("*.json")]
    control_wall=sum(r["wall_seconds"]+r["model_seconds"] for r in controls)
    graph_control=sum(sum(v for k,v in r.items() if k.endswith("_seconds"))
                      for r in events if r["phase"]=="control")
    result=[]
    for method,kind in (("isolated","delta"),("full","full")):
        selected=times[method]
        timing=dense_pass+sum(sum(r["seconds"])+sum(r["warmup_seconds"]) for r in selected)
        capture=sum(complete["capture_seconds"]) if method=="isolated" else 0
        assembly=freeze["assembly_seconds"][kind]
        end=shared+dense_wall+sum(r["wall_seconds"]+r["model_seconds"] for r in selected)+capture+assembly
        result.append(dict(depth=plan["depth"],method=kind,timing_only_s=timing,end_to_end_s=end,
                           shared_setup_s=shared,shared_graph_s=graph_events,dense_timer_s=dense_pass,
                           input_setup_s=complete["setup_seconds"],
                           factorization_s=complete["factorization_seconds"], **graph_costs,
                           activation_capture_s=capture,assembly_s=assembly,
                           optional_tail_s=tail["capture_seconds"]+tail["timing"]["wall_seconds"],
                           controls_s=control_wall+graph_control,cache_persistence_s=acquisition_disk,
                           parity_s=complete["parity_seconds"],integrity_s=complete["integrity_seconds"],
                           train_wall_s=read(root/"inputs.json")["training"]["training_wall_seconds"],
                           actual_elapsed_s=complete["wall_seconds"]))
    return result


def summarize_depth(root, plan, cfg):
    """Validate one single-session depth result without consulting historical controls."""
    complete=read(root/"completed.json")
    env=read(root/"environment.json")
    assert complete["job"]==env["job"] and complete["depth"]==plan["depth"]
    assert complete["counts"]==plan["counts"]
    assert "A100-SXM4-80GB" in env["gpu"] and env["other_compute_processes"]==0
    assert not env["amp"] and not env["tf32"]
    parity=[read(root/f"parity-{i}.json") for i in range(len(plan["diagnostics"])+1)]
    assert all(r["verified"] and r["all_disagreements"]==0 for r in parity)
    if plan["depth"]==2:
        assert parity[0]["legacy_mask_equal"]
        assert read(root/"graph-identities.json")==read(Path(cfg["bridge_matrices"]))
    start=read(root/"dense-start.json")
    end=read(root/"dense-end.json")
    dense=samples(start,cfg)
    end_ms=samples(end,cfg)
    tail=samples(read(root/"tail.json")["timing"],cfg,copy=True)
    isolated,anchors,times,table=acquisition(root,plan,cfg)
    predicted,freeze=validate_predictions(root,plan,isolated,anchors,dense,tail)
    actual=defaultdict(dict)
    for path in sorted((root/"controls").glob("*.json")):
        row=read(path)
        key=tuple(row["config"])
        seed=row["seed"]
        assert row["epoch"]>=freeze["epoch"] and seed not in actual[key]
        actual[key][seed]=samples(row["timing"],cfg)
    assert len(actual)==plan["counts"]["controls"]==len(plan["controls"])
    assert sum(map(len,actual.values()))==complete["controls_series"]
    for key in map(tuple,plan["controls"]):
        assert set(actual[key])==set(seed_set(key,plan["states"],plan["seeds"]))
    measured={k:median(actual[k].values()) for k in actual}
    errors,details=[],[]
    for metric in METRICS:
        pred={k:predicted[k][metric] for k in measured}
        ape=[100*abs(pred[k]-measured[k])/measured[k] for k in measured]
        rng=random.Random(cfg["design_seed"]+plan["depth"])
        draws=[mean(rng.choices(ape,k=len(ape))) for _ in range(cfg["bootstrap_draws"])]
        best=lambda table: set(sorted(table,key=lambda k:(table[k],k))[:5])
        summary=describe(pred,measured)
        chosen=selection(pred,measured,set(measured))
        errors.append(dict(depth=plan["depth"],method=metric,**summary,**chosen,
                           top5_overlap=len(best(pred)&best(measured)),
                           bootstrap_l95_pct=percentile(draws,.025),
                           bootstrap_u95_pct=percentile(draws,.975),
                           dense_start_ms=dense,dense_end_ms=end_ms,
                           dense_drift_pct=100*(end_ms/dense-1)))
        for key in measured:
            details.append(dict(depth=plan["depth"],method=metric,config=key,predicted_ms=pred[key],
                                measured_ms=measured[key],percentage_error=100*(pred[key]/measured[key]-1),
                                has_rank16=any(plan["states"][i][0]==16 for i in key)))
    return errors,details,costs(root,plan,complete,start,times,freeze),table


def plots(out,details,all_costs):
    """Render a measured-versus-predicted panel and a cost-versus-depth panel."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig,axes=plt.subplots(1,3,figsize=(11,3.8),layout="constrained")
    for dep,ax in zip((2,3,4),axes):
        source=[r for r in details if r["depth"]==dep]
        for kind in METRICS:
            rows=[r for r in source if r["method"]==kind]
            ax.scatter([r["measured_ms"] for r in rows],[r["predicted_ms"] for r in rows],
                       label=kind,s=10,alpha=.65)
        lim=[min(r[k] for r in source for k in ("measured_ms","predicted_ms")),
             max(r[k] for r in source for k in ("measured_ms","predicted_ms"))]
        ax.plot(lim,lim,"--",color="black",linewidth=1)
        ax.set(xlabel="Измерено, мс",ylabel="Прогноз, мс",title=f"L={dep}")
    axes[0].legend()
    fig.savefig(out/"predicted_vs_measured.png",dpi=150)
    fig,axes=plt.subplots(1,2,figsize=(8,4),layout="constrained")
    for ax,key,title in zip(axes,("timing_only_s","end_to_end_s"),("Таймеры","С подготовкой")):
        for method in ("delta","full"):
            rows=[r for r in all_costs if r["method"]==method]
            ax.plot([r["depth"] for r in rows],[r[key] for r in rows],marker="o",label=method)
        ax.set(xlabel="Глубина L",ylabel="Секунды",title=title,xticks=[2,3,4])
        ax.legend()
    fig.savefig(out/"cost_by_depth.png",dpi=150)


def slurm_sessions(path, sessions, source_manifest):
    """Match the completed attempts to distinct, sequential single-GPU allocations."""
    with path.open(newline="") as stream:
        rows = list(csv.DictReader(stream, delimiter="|"))
    result = []
    previous_end = None
    source_hash = sha(source_manifest)
    jobs = set()
    for depth, root in enumerate(sessions, 2):
        env = read(root / "environment.json")
        job = env["job"]
        matches = [r for r in rows if r["JobIDRaw"] == job]
        if len(matches) != 1 or job in jobs:
            raise ValueError(f"Expected one accounting record for L={depth}, job {job}")
        jobs.add(job)
        row = matches[0]
        resources = dict(kv.split("=", 1) for kv in row["AllocTRES"].split(","))
        if row["State"] != "COMPLETED" or row["ExitCode"] != "0:0":
            raise ValueError(f"Unsuccessful job {job}: {row}")
        if (row["NodeList"].split(".")[0] != env["host"].split(".")[0] or
                resources.get("node") != "1" or resources.get("gres/gpu") != "1" or
                env["source_sha256"] != source_hash):
            raise ValueError(f"Allocation or source mismatch for {job}: {row}")
        submitted, started, ended = (datetime.fromisoformat(row[k]) for k in ("Submit", "Start", "End"))
        if not submitted <= started <= ended or (previous_end is not None and started < previous_end):
            raise ValueError(f"Inconsistent or overlapping Slurm times for job {job}")
        previous_end = ended
        result.append(dict(depth=depth, job=job, node=row["NodeList"], gpu_uuid=env["gpu_uuid"],
                           submit=row["Submit"], start=row["Start"], end=row["End"],
                           submit_to_start_s=(started - submitted).total_seconds(),
                           slurm_elapsed_s=int(row["ElapsedRaw"]), allocated=row["AllocTRES"]))
    return result


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config",type=Path,required=True)
    parser.add_argument("--plan",type=Path,required=True)
    parser.add_argument("--output",type=Path,required=True)
    parser.add_argument("--slurm-accounting",type=Path,required=True)
    parser.add_argument("--source-manifest",type=Path,required=True)
    parser.add_argument("sessions",type=Path,nargs=3)
    args=parser.parse_args()
    cfg=yaml.safe_load(args.config.read_text())
    plan=read(args.plan)
    scheduler = slurm_sessions(args.slurm_accounting, args.sessions, args.source_manifest)
    combined=[[],[],[],[]]
    for depth,root in enumerate(args.sessions,2):
        env=read(root/"environment.json")
        assert env["plan_sha256"]==sha(args.plan) and env["config_sha256"]==sha(args.config)
        for group,rows in zip(combined,summarize_depth(root,plan[str(depth)],cfg)):
            group.extend(rows)
    errors,details,all_costs,measurement=combined
    args.output.mkdir()
    write_csv(args.output/"slurm.csv",scheduler)
    for name,rows in zip(("errors.csv","control-results.csv","costs.csv","measurements.csv"),combined):
        write_csv(args.output/name,rows)
    savings=[]
    for depth in (2,3,4):
        delta,full=[r for r in all_costs if r["depth"]==depth]
        savings.append(dict(depth=depth,timing_saving=1-delta["timing_only_s"]/full["timing_only_s"],
                            end_to_end_saving=1-delta["end_to_end_s"]/full["end_to_end_s"]))
    write_csv(args.output/"savings.csv",savings)
    training=[]
    for depth,root in enumerate(args.sessions,2):
        data=read(root/"inputs.json")["training"]
        training.append(dict(depth=depth,checkpoint_sha256=data["checkpoint_sha256"],
                             correct=data["validation"]["correct"],total=data["validation"]["count"],
                             validation_accuracy=data["validation"]["accuracy"],
                             selected_update=data.get("best_update"),training_seconds=data["training_seconds"],
                             training_wall_seconds=data["training_wall_seconds"]))
    write_csv(args.output/"training.csv",training)
    diagnostics=[]
    for depth in (2,3,4):
        for method in METRICS:
            for has16 in (False,True):
                group=[abs(r["percentage_error"]) for r in details
                       if (r["depth"],r["method"],r["has_rank16"])==(depth,method,has16)]
                if group:
                    diagnostics.append(dict(depth=depth,method=method,has_rank16=has16,controls=len(group),
                                            mape_pct=mean(group),p95_ape_pct=percentile(group,.95)))
    write_csv(args.output/"rank16-diagnostics.csv",diagnostics)
    plots(args.output,details,all_costs)


if __name__=="__main__":
    main()
