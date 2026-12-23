"""Independently verify traversals, profile plans, calibration grids and costs."""

import argparse
from collections import Counter
from decimal import Decimal
from fractions import Fraction
from itertools import product
import json
from pathlib import Path
from statistics import median

import yaml

from msu270_followup_protocol import DENSE, crossing, file_hash, key, parse, read, row_id, score_fractions, seeds_for
from msu270_order_transfer_policy import initial_points, symmetric
from verify_msu270_followup_cost import emit, timing
from verify_msu270_replication_boundary import picks
from msu270_replication_policy import CountMeasurement

STUDY=Path("research/experiments/msu270_order_timing_transfer_20261222")
CONFIG=Path("configs/experiments/msu270_order_timing_transfer.yaml")
CURRENT={"profile_four":"profile","profile_zero":"profile","transfer":"winner","top_two":"top-two"}


def mean_accuracy(cases):
    accuracy=sum(score_fractions(c["validation"])[0] for c in cases.values())/len(cases)
    return accuracy


def decide(arm, observed, ref, ds, leaf):
    """Recompute query order, exact selection and joint lock from raw assigned observations."""
    limit=Fraction(ref["tolerance_pp"])/100
    orders=(tuple(ref["ranks"]),)*2+(tuple(ref["caps"]),)*2
    acc={parse(k):mean_accuracy(rows) for k,rows in observed.items()}
    lat={parse(k):median(Decimal(str(c["timing"]["median_seconds"])) for c in rows.values())
         for k,rows in observed.items() if all("timing" in c for c in rows.values())}
    trace=[]

    def trace_queries(points, validation, timed, phase):
        trace.extend(dict(key=key(p),validation=validation,timing=timed,phase=phase) for p in points)

    def winner(points, times):
        return min((p for p in points if acc[DENSE]-acc[p]<=limit),key=lambda p:(times[p],-acc[p],key(p)))

    if arm in ("rank_outer","cap_outer"):
        seq=symmetric(ref,arm)
        trace_queries(seq,True,True,"initial")
        assert set(seq)==set(acc)==set(lat)
        return winner(seq,lat),trace,None
    if arm in ("transfer","top_two"):
        probes=[parse(k) for k in read(STUDY/f"{CURRENT[arm]}-{ds}.json")["keys"]]
        seq=[DENSE,*probes]
        timed=arm=="top_two"
        trace_queries(seq,True,timed,"initial")
        assert set(acc)==set(seq) and (set(lat)==set(seq) if timed else not lat)
        chosen=winner(seq,lat) if timed else (probes[0] if acc[DENSE]-acc[probes[0]]<=limit else DENSE)
        return chosen,trace,None
    singles=initial_points(orders)
    fresh=arm=="fresh"
    historical=lat if fresh else {parse(k):Decimal(v) for k,v in read(STUDY/f"profile-{ds}.json")["seconds"].items()}
    assert set(singles)<=set(historical)
    trace_queries(singles,True,fresh,"initial")
    predictions={}
    for point in set(product(*orders))-set(singles):
        one=[DENSE[:i]+(v,)+DENSE[i+1:] for i,v in enumerate(point) if v!=DENSE[i]]
        a=acc[DENSE]+sum(acc[x]-acc[DENSE] for x in one)
        t=historical[DENSE]+sum(historical[x]-historical[DENSE] for x in one)
        predictions[point]=(a,t)
    joint=sorted(predictions,key=lambda p:(max(0,acc[DENSE]-predictions[p][0]-limit),predictions[p][1],key(p)))[:3]
    starter=winner(singles,historical)
    lock=read(leaf/"plan.json")
    assert read(leaf/"plan_hash.json")["sha256"]==file_hash(leaf/"plan.json")
    assert lock["joint"]==list(map(key,joint)) and lock["starter"]==key(starter)
    assert lock["negative"]==sum(t<0 for a,t in predictions.values())
    assert lock["initial"]=={key(p):dict(accuracy=str(acc[p]),seconds=str(historical[p])) for p in singles}
    assert lock["predictions"]=={key(p):dict(accuracy=str(a),seconds=str(t)) for p,(a,t) in predictions.items()}
    trace_queries(joint,True,fresh,"joint")
    assert set(acc)==set(singles+joint)
    if arm=="profile_four":
        finalists=[starter,*joint]
        assert set(lat)==set(finalists)
        trace_queries(finalists,False,True,"finalists")
        return winner(finalists,lat),trace,lock
    if arm=="profile_zero":
        assert not lat
        return winner(singles+joint,{**historical,**{p:t for p,(a,t) in predictions.items()}}),trace,lock
    assert set(lat)==set(acc)
    return winner(singles+joint,lat),trace,lock


def replay_cache(touches,pins,capacity):
    """Use a flat access list to verify the worker's independently implemented LRU."""
    items=[]
    resident=0
    misses=Counter()
    for rec in touches:
        k,size=rec["matrix"],rec["bytes"]
        assert size==pins[k]["edges"]*20
        current=[i for i,t in enumerate(items) if t[0]==k]
        hit=bool(current) or k=="all"
        removed=[]
        if current:
            items.pop(current[0])
        elif k!="all":
            while items and resident+size>capacity:
                old,n=items.pop(0)
                removed.append(old)
                resident-=n
            resident+=size
            misses[rec["purpose"]]+=1
        if k!="all":
            items.append((k,size))
        assert rec["hit"]==hit and rec["evicted"]==removed and rec["resident_bytes"]==resident
    return misses


def audit_arm(leaf,ident,ref,cfg,model,graph_pins):
    worker=read(leaf/"result.json")
    ds=ident["dataset"]
    settings=ref["datasets"][ds]
    arm=leaf.name
    assert worker["arm"]==arm and worker["condition"]==ident["condition"]
    env=worker["environment"]
    assert all(env[k]==ident["environment"][k] for k in ("gpu_uuid","job","source_sha256"))
    assert not env["tf32"] and not env["amp"]
    assert worker["checkpoint"]==model["sha256"] and worker["weights"]==model["weights"]
    observed=worker["observations"]
    expected,trace,plan=decide(arm,observed,ref,ds,leaf)
    assert key(expected)==worker["selected"] and trace==worker["trace"]
    counts=Counter()
    fetch=[]
    for event in trace+[dict(key=key(expected),validation=False,timing=False,phase="deployment")]:
        p=parse(event["key"])
        jobs=([("validation","validation")] if event["validation"] else [])
        jobs+=([("timing","timing")] if event["timing"] else [])
        seeds=seeds_for(p,ref)
        if event["phase"]=="deployment":
            jobs=[("final",None)]
            seeds=[None if p[2:]==DENSE[2:] else cfg["deployment_seed"]]
        for edge in seeds:
            rec=observed[event["key"]][row_id(p,edge)]
            for purpose,field in jobs:
                if field=="validation":
                    assert rec["validation_phase"]==event["phase"] and rec["validation"]["count"]==settings["count"]
                    score_fractions(rec["validation"])
                    counts["validation"]+=1
                elif field=="timing":
                    assert rec["timing_phase"]==event["phase"]
                    timing(rec["timing"],settings["warmup"],settings["repeats"])
                    counts["warmups"]+=settings["warmup"]
                    counts["timed"]+=settings["repeats"]
                for i,k in enumerate(p[2:]):
                    name="all" if k=="all" else f"{i+1}-{k}-{edge}"
                    fetch.append((purpose,event["key"],name))
    accesses=worker["cache_accesses"]
    assert fetch==[(r["purpose"],r["point"],r["matrix"]) for r in accesses]
    misses=replay_cache(accesses,graph_pins,cfg["gpu_cap_cache_gib"]<<30)
    assert dict(counts)==worker["preparation"]["forward_counts"]
    prep=worker["preparation"]
    assert abs(prep["cost_seconds"]-sum(prep["stages"].values())-prep["residual_seconds"])<1e-8
    assert prep["residual_seconds"]>=0 and 0<=worker["final_seconds"]<=prep["cost_seconds"]
    assert prep["cost_seconds"]>=worker["search_seconds"]
    assert int(worker["peak_cached_bytes"])==max(r["resident_bytes"] for r in accesses)
    materialized={r["matrix"] for r in accesses if r["matrix"]!="all"}
    stats=dict(arm=arm,selected=worker["selected"],prep_seconds=prep["cost_seconds"],search_seconds=worker["search_seconds"],
               final_seconds=worker["final_seconds"],logical=len(observed),timed_keys=sum(e["timing"] for e in trace),
               **dict(counts),cache_misses=sum(misses.values()),final_misses=misses["final"],unique_matrices=len(materialized),
               evictions=sum(len(r["evicted"]) for r in accesses),array_bytes=sum(r["bytes"] for r in accesses if not r["hit"]),
               read_bytes=worker["cache_bytes_read"],peak_reserved_bytes=worker["memory"]["peak_reserved_bytes"],
               rss_kib=worker["memory"]["max_rss_kib"],plan=plan,
               stages=prep["stages"],residual=prep["residual_seconds"])
    return stats,worker


def verify_a(raw,summary):
    """Check equality of scientific observations and replay order under one timing table."""
    a,b=(raw[v]["observations"] for v in ("rank_outer","cap_outer"))
    assert set(a)==set(b)
    maximum=0.
    for p in a:
        assert set(a[p])==set(b[p])
        for r in a[p]:
            x,y=a[p][r],b[p][r]
            assert x["validation"]==y["validation"]
            for row_x,row_y in zip(x["sample"],y["sample"]):
                for v,w in zip(row_x,row_y):
                    err=abs(v-w)
                    maximum=max(maximum,err)
                    assert err<=0.00005+0.0001*abs(v)
    cutoff=Fraction(1,200)
    common={parse(p):CountMeasurement(mean_accuracy(cases),median(Decimal(str(r["timing"]["median_seconds"]))
                                                                    for r in cases.values()),cutoff) for p,cases in a.items()}
    for arm in ("rank_outer","cap_outer"):
        assert [summary["rank_outer"].get(k,0) for k in ("logical","validation","warmups","timed")]==[
                summary[arm].get(k,0) for k in ("logical","validation","warmups","timed")]
    ref=dict(ranks=["exact",64,32,16],caps=["all",64,16,4])
    winners=[picks(dict((p,common[p]) for p in symmetric(ref,arm)),common,cutoff) for arm in ("rank_outer","cap_outer")]
    assert winners[0]==winners[1]
    return maximum



def profile_stability(grid, history, ds):
    """Compare old profile and new independent timings on the same thirteen points."""
    profile=read(STUDY/f"profile-{ds}.json")["seconds"]
    keys=sorted(profile)
    old=[Decimal(profile[k]) for k in keys]
    new=[grid[parse(k)].seconds for k in keys]

    def ranks(samples):
        return [(sum(x<v for x in samples)+sum(x<=v for x in samples)-1)/2 for v in samples]

    x,y=ranks(old),ranks(new)
    center=(len(keys)-1)/2
    numerator=sum((a-center)*(b-center) for a,b in zip(x,y))
    denominator=(sum((a-center)**2 for a in x)*sum((b-center)**2 for b in y))**.5
    deltas=[100*float(grid[parse(k)].accuracy-Fraction(history["old_single_correct"][k])) for k in keys]
    return dict(single_time_spearman=numerator/denominator if denominator else None,
                single_time_drift_median_pct=median(100*float(n/o-1) for o,n in zip(old,new)),
                single_accuracy_change_min_pp=min(deltas),single_accuracy_change_max_pp=max(deltas))


def read_grid(run,ref,model,graph_pins):
    env=read(run/"grid/completed.json")
    assert env["weights"]==model["weights"] and env["checkpoint"]==model["sha256"]
    assert env["parity"]["verified"] and env["parity"]["validation_disagreements"]==0
    barrier={p.parent.name:file_hash(p) for p in run.glob("block-*/choices.json")}
    assert barrier==read(run/"grid/barrier.json") and len(barrier)==6
    grouped={}
    exact_validation={}
    ds=ref["datasets"][model["dataset"]]
    for path in (run/"grid/rows").glob("*.json"):
        row=read(path)
        p,s=parse(row["point"]),row["edge_seed"]
        assert path.stem==row_id(p,s) and row["validation"]["count"]==ds["count"]
        ps=[graph_pins["all" if k=="all" else f"{i+1}-{k}-{s}"] for i,k in enumerate(p[2:])]
        assert row["graph_pins"]==ps
        tt=timing(row["timing"],ds["warmup"],ds["repeats"])
        acc,f1=score_fractions(row["validation"])
        exact_validation[path.stem]=row["validation"]
        obs=grouped.setdefault(p,{})
        assert s not in obs
        obs[s]=(acc,tt,f1)
    assert len(grouped)==256 and sum(map(len,grouped.values()))==736
    for p,rows in grouped.items():
        assert set(rows)==set(seeds_for(p,ref))
    grid={p:CountMeasurement(sum(x[0] for x in rows.values())/len(rows),
                             median(x[1] for x in rows.values()),Fraction(ref["tolerance_pp"])/100)
          for p,rows in grouped.items()}
    return grid, exact_validation


def times_by_pair(confirmation,a,b,keys,seed):
    """Compute medians and sign stability within paired passes if available."""
    entry=confirmation["pairs"].get(f"{a}:{b}") or confirmation["pairs"].get(f"{b}:{a}")
    if entry and not entry["identical"]:
        row=next((x for x in entry["cases"] if x["seed"]==seed),None)
        if row:
            aa,bb=([s["seconds"][k] for s in row["measured"]] for k in (a,b))
            gaps=[y-x for x,y in zip(aa,bb)]
            return median(aa),median(bb),min(gaps)<0<max(gaps),"interleaved"
    x,y=(next(v for v in confirmation["independent"][keys[k]] if v["seed"] in (None,seed)) for k in (a,b))
    return x["median_seconds"],y["median_seconds"],False,"identical" if keys[a]==keys[b] else "separate"


def paired_rows(diag,selected,stats,info,ref,cfg,inventory):
    contrasts=(("cap_outer","rank_outer"),) if info["study"]=="A" else (
              ("profile_four","fresh"),("profile_four","profile_zero"),("profile_four","transfer"),
              ("fresh","transfer"),("fresh","dense"),("profile_four","dense"))
    for a,b in contrasts:
        seeds=[None] if all(parse(selected[x])[2:]==DENSE[2:] for x in (a,b)) else ref["edge_seeds"]
        ca,cb=(stats.get(x,{}).get("prep_seconds",0) for x in (a,b))
        for seed in seeds:
            ta,tb,unstable,origin=times_by_pair(diag,a,b,selected,seed)
            for scenario in ("shared","full_inventory"):
                if scenario=="full_inventory" and info["condition"]!="prepared":
                    continue
                x,y=ca,cb
                if scenario=="full_inventory":
                    x+=inventory if stats.get(a,{}).get("read_bytes",0) else 0
                    y+=inventory if stats.get(b,{}).get("read_bytes",0) else 0
                row=dict(**info,a=a,b=b,edge_seed=seed,primary_seed=seed in (None,cfg["deployment_seed"]),
                         a_key=selected[a],b_key=selected[b],scenario=scenario, latency_source=origin,
                         a_cost=x,b_cost=y,a_ms=1000*ta,b_ms=1000*tb,unstable=unstable,
                         **crossing(x,ta,y,tb))
                for n in cfg["inference_counts"]:
                    row[f"a_total_{n}"]=x+n*ta
                    row[f"b_total_{n}"]=y+n*tb
                yield row


def verify_confirmation(diag,ident,selected,ref):
    ds=ref["datasets"][ident["dataset"]]
    assert diag["environment"]["gpu_uuid"]==ident["environment"]["gpu_uuid"]==diag["dense_start"]["environment"]["gpu_uuid"]
    for end in ("dense_start","dense_end"):
        timing(diag[end],ds["warmup"],ds["repeats"])
    assert set(diag["independent"])==set(selected.values())
    for name,cases in diag["independent"].items():
        assert [r["seed"] for r in cases]==seeds_for(parse(name),ref)
        for row in cases:
            timing(row,ds["warmup"],ds["repeats"])
    fixed=[{"rank_outer","cap_outer"}] if ident["study"]=="A" else [
        {"profile_four","fresh"},{"profile_four","profile_zero"},{"profile_four","transfer"},
        {"fresh","dense"},{"fresh","transfer"},{"profile_four","dense"}]
    covered=[set(name.split(":")) for name in diag["pairs"]]
    assert all(pair in covered for pair in fixed)
    latencies={arm:median(row["median_seconds"] for row in diag["independent"][point])
               for arm,point in selected.items()}
    for a,b in product(selected,repeat=2):
        if a>=b:
            continue
        lo,hi=sorted((latencies[a],latencies[b]))
        required=hi<=lo*(1+float(ref["near_gap_pct"])/100) or {a,b} in fixed
        assert ({a,b} in covered)==required
    for name,pair in diag["pairs"].items():
        a,b=name.split(":")
        if pair["identical"]:
            assert selected[a]==selected[b] and not pair["cases"]
            continue
        assert selected[a]!=selected[b]
        ws=ref["edge_seeds"] if any(parse(selected[k])[2:]!=DENSE[2:] for k in (a,b)) else [None]
        assert [c["seed"] for c in pair["cases"]]==ws
        for row in pair["cases"]:
            assert len(row["warmup"])==ds["warmup"] and len(row["measured"])==ref["paired_repeats"]
            samples=row["warmup"]+row["measured"]
            order=samples[0]["order"]
            assert set(order)=={a,b}
            for i,sample in enumerate(samples):
                assert min(sample["seconds"].values())>0 and sample["order"]==order[::1 if i%2==0 else -1]


def verify(collected,output):
    import torch

    from gnn_pruning.experiments.flickr_dense import tensors_hash
    from gnn_pruning.experiments.products_series import reload_model

    cfg=yaml.safe_load(CONFIG.read_text())
    ref=yaml.safe_load(Path(cfg["reference"]).read_text())
    pins=read(STUDY/"INPUTS.json")
    history={r["dataset"]:r for r in read(STUDY/"HISTORY.json")}
    jobs={r["job"]:r for r in read(collected/"RUNS.json")}
    a_rows,b_rows,cross,models,coverage=[],[],[],[],{}
    seen=set()
    attempts=[]
    for run in sorted(collected.glob("[AB]-*-job-*")):
        s,ds,seed,_,job=run.name.split("-")
        unit=f"{s}-{ds}-{seed}"
        assert unit in pins["schedule"]
        states=jobs[job]
        if not (run/"completed.json").exists():
            attempts.append(dict(unit=unit,job=job,state=states["state"]))
            coverage.setdefault(unit,dict(state=states["state"],complete=False))
            continue
        assert unit not in seen
        seen.add(unit)
        assert states["state"]=="COMPLETED" and states["exit_code"]=="0:0"
        env=read(run/"completed.json")
        assert env["job"]==job and env["source_sha256"]==states["source_sha256"]
        data=pins["datasets"][ds]
        gp=data["graph_pins"]
        ready=collected/f"inputs-{ds}.ready.json"
        assert file_hash(ready)==data["ready_sha256"]
        inventory=read(ready)["prepared_seconds"]
        if s=="A":
            model=next(m for m in pins["models"] if (m["dataset"],m["seed"])==(ds,int(seed)))
            model_grid=None
        else:
            model=read(run/"model.json")
            training=read(run/"training.json")
            start=read(run/"training_start.json")
            if (run/"recovery.json").exists():
                recovery=read(run/"recovery.json")
                prior=recovery["source_training_job"]
                assert jobs[prior]["state"]=="FAILED"
                for name,pin in recovery["evidence_sha256"].items():
                    assert file_hash(run/name)==file_hash(collected/f"{unit}-job-{prior}"/name)==pin
            ckpt=run/"dense/best.pt"
            base,saved=reload_model(ckpt,torch.device("cpu"))
            assert file_hash(ckpt)==model["sha256"]==training["sha256"]
            assert tensors_hash(base.state_dict())==model["weights"]==training["weights"]
            assert model["dataset"]==ds and model["seed"]==int(seed) and saved["architecture"]==model["architecture"]
            old_pins={m["weights"] for m in pins["models"] if m["dataset"]==ds}
            assert model["weights"] not in old_pins and not any(m["weights"]==model["weights"] for m in models)
            hist=read(run/"dense/history.json")
            recipe=yaml.safe_load(Path(ref["datasets"][ds]["recipe"]).read_text())
            assert [r["update"] for r in hist]==recipe["dense"]["evaluate"]
            best=max(hist,key=lambda r:r["validation"]["correct"])
            assert best["update"]==saved["update"]==training["update"] and best["validation"]==saved["validation"]
            train=read(run/"identity.json")
            assert train["label_scope"]==["train","valid"] and train["provenance"]["labels_sha256"]==data["labels_sha256"]
            model_grid, grid_scores=read_grid(run,ref,model,gp)
            oracle=picks(model_grid,model_grid,Fraction(1,200))
            assert model_grid[DENSE].accuracy == Fraction(best["validation"]["correct"],best["validation"]["count"])
            old_two=[DENSE,*map(parse,history[ds]["old16_top_two"])]
            match=picks(old_two,model_grid,Fraction(1,200))
            models.append(dict(dataset=ds,seed=seed,job=job,weights=model["weights"],
                               initial_weights=start["initial_weights"],sampler_sha256=start["sampler_sha256"],
                               dense_accuracy_pct=100*float(model_grid[DENSE].accuracy),oracle=key(oracle),
                               old16_selected=key(match),old16_gap_pct=100*float(model_grid[match].seconds/model_grid[oracle].seconds-1),
                               grid_points=len(model_grid),grid_rows=736,**profile_stability(model_grid,history[ds],ds)))
        blocks=sorted(run.glob("block-*"))
        assert len(blocks)==6
        for block in blocks:
            ident=read(block/"identity.json")
            assert ident["environment"]["gpu_uuid"]==env["gpu_uuid"]
            condition,rep=ident["condition"],ident["rep"]
            assert ident["order"]==pins["schedule"][unit][f"{condition}-{rep}"]
            assert read(block/"completed.json")["job"]==job
            members=cfg["arms_"+s.lower()]
            stats,raw={},{}
            for arm in members:
                stats[arm],raw[arm]=audit_arm(block/arm,ident,ref,cfg,model,gp)
            selected=read(block/"choices.json")
            assert selected=={**{k:v["selected"] for k,v in stats.items()},"dense":key(DENSE)}
            diag=read(block/"confirmation.json")
            verify_confirmation(diag,ident,selected,ref)
            info=dict(study=s,dataset=ds,seed=seed,condition=condition,rep=rep,job=job)
            cross.extend(paired_rows(diag,selected,stats,info,ref,cfg,inventory))
            drift=100*(diag["dense_end"]["median_seconds"]/diag["dense_start"]["median_seconds"]-1)
            if s=="A":
                delta=verify_a(raw,stats)
                for arm in members:
                    a_rows.append(dict(**info,**stats[arm],sample_max_abs=delta,dense_drift_pct=drift))
            else:
                assert stats["profile_four"]["plan"]==stats["profile_zero"]["plan"]
                overlap=len(set(stats["profile_four"]["plan"]["joint"]) & set(stats["fresh"]["plan"]["joint"]))
                for arm in members:
                    rec=stats[arm]
                    point=parse(rec["selected"])
                    current=raw[arm]["observations"]
                    for cases in current.values():
                        for rid,item in cases.items():
                            assert item["validation"]==grid_scores[rid]
                    a=mean_accuracy(current[key(point)])
                    d=mean_accuracy(current[key(DENSE)])
                    f1s=[score_fractions(c["validation"])[1] for c in current[key(point)].values()]
                    f1=sum(f1s)/len(f1s)
                    assert d-a<=Fraction(1,200) and model_grid[point].feasible(model_grid[DENSE])
                    gap=100*float(model_grid[point].seconds/model_grid[oracle].seconds-1)
                    plan=rec.pop("plan")
                    proposed=next((v for k,v in current.items() if k!=key(DENSE)),None) if arm=="transfer" else None
                    transfer_loss=100*float(d-mean_accuracy(proposed)) if proposed else None
                    b_rows.append(dict(**info,**rec,dense_drift_pct=drift,primary=rep==0,oracle=key(oracle),
                                       latency_gap_pct=gap,within_three=gap<=3,exact=point==oracle,
                                       validation_loss_pp=100*float(d-a),validation_macro_f1=float(f1),
                                       transfer_candidate_loss_pp=transfer_loss,
                                       transfer_rejected=bool(proposed and rec["selected"]==key(DENSE)),
                                       oracle_time_ms=1000*float(model_grid[oracle].seconds),
                                       speedup= float(model_grid[DENSE].seconds/model_grid[point].seconds),
                                       joint=" ".join(plan["joint"]) if plan else "",negative_predictions=plan["negative"] if plan else 0,
                                       profile_joint_overlap_with_fresh=overlap))
        coverage[unit]=dict(state="COMPLETED",complete=True,blocks=len(blocks),job=job)
    output.mkdir()
    for name,rows in (("order_runs",a_rows),("transfer_runs",b_rows),("crossovers",cross),("models",models)):
        if rows:
            emit(output/f"{name}.csv",rows)
    (output/"coverage.json").write_text(json.dumps(dict(units=coverage,earlier_attempts=attempts),indent=2)+"\n")
    print(f"Verified A {len(a_rows)//2}/36 pairs, B {len(b_rows)//6}/36 blocks, {len(models)}/6 grids")


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("collected",type=Path)
    cli.add_argument("output",type=Path)
    verify(**vars(cli.parse_args()))
