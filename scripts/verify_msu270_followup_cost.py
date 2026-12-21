"""Recompute the cost experiment from its own validation-only records."""

import argparse
import csv
from collections import Counter
from decimal import Decimal
from fractions import Fraction
from itertools import product
from pathlib import Path
from statistics import median, mean, stdev

import yaml

from msu270_followup_protocol import (
    DENSE, arm_order, crossing, key, parse, read, row_id, score_fractions, seeds_for,
)
from msu270_replication_policy import CountMeasurement, chosen, secondary

STUDY = Path("research/experiments/msu270_test_amortization_20261221")


def emit(path, rows):
    fields = list(dict.fromkeys(k for row in rows for k in row))
    with path.open("x", newline="") as file:
        csv.DictWriter(file, fieldnames=fields, lineterminator="\n").writeheader()
        csv.DictWriter(file, fieldnames=fields, lineterminator="\n").writerows(rows)


def validation_mean(rows):
    scores = [score_fractions(c["validation"]) for c in rows]
    return (sum(x[0] for x in scores)/len(scores), sum(x[1] for x in scores)/len(scores))


def timing(row, warm, repeats):
    times = row["seconds"]
    assert len(times) == repeats and len(row["warmup_seconds"]) == warm
    assert min(times) > 0 and median(times) == row["median_seconds"]
    assert abs(mean(times) - row["mean_seconds"]) < 1e-12
    assert abs(stdev(times) - row["stdev_seconds"]) < 1e-12
    return Decimal(str(median(times)))


def decide(arm, observed, ref, folder, transfer):
    """Independently replay the actual query sequence, exact feasibility and tie priority."""
    limit = Fraction(ref["tolerance_pp"])/100
    obs = {}
    for name, cases in observed.items():
        seconds = [Decimal(str(r["latency"]["median_seconds"])) for r in cases if r["latency"]]
        obs[parse(name)] = CountMeasurement(validation_mean(cases)[0], median(seconds) if seconds else Decimal(0), limit)
    if arm == "dense":
        return key(DENSE), []
    if arm == "transfer":
        assert set(obs) == {DENSE, transfer}
        return key(transfer if obs[transfer].feasible(obs[DENSE]) else DENSE), [key(DENSE), key(transfer)]
    orders = (tuple(ref["ranks"]),)*2 + (tuple(ref["caps"]),)*2
    if arm in ("symmetric", "greedy"):
        lookup = secondary(arm, orders, obs)
        assert set(obs) == set(lookup.observed)
        return key(chosen(lookup)), [e["configuration"] for e in lookup.trace]
    initial = [DENSE]
    for i, levels in enumerate(orders):
        for level in levels[1:]:
            initial.append(DENSE[:i]+(level,)+DENSE[i+1:])
    dense = obs[DENSE]
    values = {}
    for p in set(product(*orders)) - set(initial):
        singles = [obs[DENSE[:i]+(v,)+DENSE[i+1:]] for i,v in enumerate(p) if v != DENSE[i]]
        loss = sum(dense.accuracy - m.accuracy for m in singles)
        estimate = dense.seconds + sum(m.seconds - dense.seconds for m in singles)
        values[p] = (max(0, loss - limit), estimate, key(p))
    joint = sorted(values, key=values.__getitem__)[:3]
    saved = read(folder / "plan.json")
    assert [key(p) for p in joint] == saved["proposals"]["original"]
    assert saved["negative_predicted_time"] == sum(t[1] < 0 for t in values.values())
    assert set(initial + joint) == set(obs)
    winner = min((p for p in obs if obs[p].feasible(dense)),key=lambda p:(obs[p].seconds,-obs[p].accuracy,key(p)))
    return key(winner), [key(p) for p in initial+joint]


def audit_arm(path, identity, model, data, cfg, ref):
    r = read(path / "result.json")
    env, arm, condition = identity["environment"], r["arm"], r["condition"]
    settings = ref["datasets"][identity["dataset"]]
    assert arm == path.name and condition == identity["condition"]
    assert r["checkpoint_sha256"] == model["sha256"] and r["weights_sha256"] == model["weights"]
    assert all(r["environment"][field] == env[field] for field in ("job","gpu_uuid","source_sha256"))
    assert not r["environment"]["tf32"] and not r["environment"]["amp"]
    for entry in r["graphs"]:
        assert entry["identity"] == data["graph_pins"][entry["key"]] and entry["origin"] == condition
    assert (r["prepared_bytes_read"] == 0) == (condition == "cold" or not r["graphs"])
    expected, trace = decide(arm, r["observed"], ref, path, parse(cfg["transfer"][identity["dataset"]]))
    assert r["selected"] == expected and [event["configuration"] for event in r["trace"]] == trace
    assert r["logical_queries"] == len(set(trace)) and r["logical_queries"] <= 16
    seen = set()
    for e in r["trace"]:
        assert e["charged"] == (e["configuration"] not in seen)
        seen.add(e["configuration"])
        assert e["distinct_so_far"] == len(seen)
        rows = r["observed"][e["configuration"]]
        latency = [c["latency"]["median_seconds"] for c in rows if c["latency"]]
        assert e["median_seconds"] == (median(latency) if latency else 0)
        assert e["accuracy"] == float(validation_mean(rows)[0])
    forwards = Counter()
    for name, rows in r["observed"].items():
        p = parse(name)
        assert [c["seed"] for c in rows] == seeds_for(p, ref)
        for c in rows:
            assert c["row"] == row_id(p, c["seed"]) and c["validation"]["count"] == settings["count"]
            if arm != "dense":
                forwards["validation"] += 1
            if c["latency"]:
                timing(c["latency"], settings["warmup"], settings["repeats"])
                forwards["warmups"] += settings["warmup"]
                forwards["timed"] += settings["repeats"]
    cost = r["preparation"]
    assert dict(forwards) == cost["forward_counts"]
    assert cost["cost_seconds"] >= 0 and cost["residual_seconds"] >= -1e-8
    assert abs(sum(cost["stages"].values()) + cost["residual_seconds"] - cost["cost_seconds"]) < 1e-8
    assert r["final_materialization_seconds"] <= cost["cost_seconds"]
    if arm == "dense":
        assert cost["cost_seconds"] == 0 and not cost["stages"] and not r["graphs"]
    assert r["memory"]["peak_reserved_bytes"] >= r["memory"]["peak_allocated_bytes"]
    assert read(path / "process.json")["wall_seconds"] >= cost["cost_seconds"]
    return r


def verify_confirmation(confirmation, env, choices, ref, ds):
    ds_cfg = ref["datasets"][ds]
    for k in ("gpu_uuid","source_sha256","job"):
        assert confirmation["environment"][k] == confirmation["dense_start"]["environment"][k] == env[k]
    for end in ("dense_start","dense_end"):
        timing(confirmation[end], ds_cfg["warmup"], ds_cfg["repeats"])
    independent = confirmation["independent"]
    assert set(independent) == set(choices.values())
    for name, rows in independent.items():
        assert [row["seed"] for row in rows] == seeds_for(parse(name), ref)
        for row in rows:
            timing(row, ds_cfg["warmup"], ds_cfg["repeats"])
    names=list(choices)
    assert "dense:original" in confirmation["pairs"] and "original:transfer" in confirmation["pairs"]
    for i,a in enumerate(names):
        for b in names[i+1:]:
            label=a+":"+b
            p,q=choices[a],choices[b]
            lm,hm=sorted(median(r["median_seconds"] for r in independent[k]) for k in (p,q))
            needed = p == q or hm <= lm*(1+float(ref["near_gap_pct"])/100) or {a,b} in ({"dense","original"},{"transfer","original"})
            assert (label in confirmation["pairs"]) == needed
            if not needed:
                continue
            pair = confirmation["pairs"][label]
            assert pair["identical"] == (p == q)
            seeds = [] if p == q else ([None] if parse(p)[2:] == parse(q)[2:] == DENSE[2:] else ref["edge_seeds"])
            assert [r["seed"] for r in pair["cases"]] == seeds
            for case in pair["cases"]:
                samples = case["warmup"] + case["measured"]
                assert len(case["warmup"]) == ds_cfg["warmup"] and len(case["measured"]) == ref["paired_repeats"]
                first = samples[0]["order"]
                assert set(first) == {a,b}
                for j, r in enumerate(samples):
                    assert r["order"] == first[::1 if j%2==0 else -1] and set(r["seconds"]) == {a,b} and min(r["seconds"].values()) > 0


def latency_by_seed(rows, seed):
    return next(row for row in rows if row["seed"] == seed or row["seed"] is None)


def cross_rows(block, runs, confirm, cfg, ref, inventory):
    names=read(block/"choices.json")
    for a,b in (("original","dense"),("original","transfer"),("original","symmetric"),("original","greedy"),
                ("transfer","dense"),("symmetric","dense"),("greedy","dense"),
                ("symmetric","transfer"),("greedy","transfer")):
        pa,pb=names[a],names[b]
        ca,cb=(runs[k]["preparation"]["cost_seconds"] for k in (a,b))
        pair=confirm["pairs"].get(a+":"+b) or confirm["pairs"].get(b+":"+a)
        seeds = [None] if parse(pa)[2:] == parse(pb)[2:] == DENSE[2:] else ref["edge_seeds"]
        for seed in seeds:
            raw=next((x for x in pair["cases"] if x["seed"]==seed), None) if pair else None
            if raw:
                times_a,times_b=([s["seconds"][k] for s in raw["measured"]] for k in (a,b))
                ta,tb=median(times_a),median(times_b)
                gains=[v-u for u,v in zip(times_a,times_b)]
                origin="interleaved"
            else:
                ma,mb=(latency_by_seed(confirm["independent"][p],seed) for p in (pa,pb))
                ta,tb=ma["median_seconds"],mb["median_seconds"]
                gains=([0.0] if pa==pb else [min(mb["seconds"])-max(ma["seconds"]),max(mb["seconds"])-min(ma["seconds"])])
                origin="identical" if pa==pb else "same_block_separate"
            drift = 100*(confirm["dense_end"]["median_seconds"]/confirm["dense_start"]["median_seconds"]-1)
            for scenario in ("shared_inventory","full_inventory"):
                if scenario=="full_inventory" and runs[a]["condition"]!="prepared":
                    continue
                extra_a=inventory if scenario=="full_inventory" and runs[a]["prepared_bytes_read"] else 0
                extra_b=inventory if scenario=="full_inventory" and runs[b]["prepared_bytes_read"] else 0
                c_a,c_b=ca+extra_a,cb+extra_b
                rec=dict(method=a,baseline=b,method_key=pa,baseline_key=pb,edge_seed=seed,
                         primary=seed in (None,cfg["deployment_seed"]), scenario=scenario, latency_origin=origin,
                         method_cost_seconds=c_a,baseline_cost_seconds=c_b,method_forward_seconds=ta,baseline_forward_seconds=tb,
                         benefit_ms=1000*(tb-ta),gain_min_ms=1000*min(gains),gain_max_ms=1000*max(gains),
                         unstable=min(gains)<0<max(gains),dense_drift_pct=drift,
                         **crossing(c_a,ta,c_b,tb))
                if b=="dense":
                    rec["late_dense_crossover"] = crossing(c_a,ta,c_b,confirm["dense_end"]["median_seconds"])["first"]
                for n in cfg["inference_counts"]:
                    rec[f"method_total_{n}_seconds"]=c_a+n*ta
                    rec[f"baseline_total_{n}_seconds"]=c_b+n*tb
                yield rec


def analyze(collected, output):
    cfg = yaml.safe_load(Path("configs/experiments/msu270_test_amortization.yaml").read_text())
    ref = yaml.safe_load(Path(cfg["reference"]).read_text())
    pins = read(STUDY / "INPUTS.json")
    events = read(collected / "RUNS.json")
    by_id = {r["job"]:r for r in events}
    data = pins["datasets"]
    out, cross, blocks, coverage = [], [], [], set()
    for path in sorted(collected.glob("cost-*-job-*")):
        identity = read(path/"identity.json")
        job = identity["environment"]["job"]
        if not (path/"completed.json").exists():
            continue
        event=by_id[job]
        assert event["state"]=="COMPLETED" and event["exit_code"]=="0:0"
        assert event["source_sha256"]==identity["environment"]["source_sha256"]
        ds, seed, condition, repetition=(identity[k] for k in ("dataset","seed","condition","repetition"))
        info=dict(dataset=ds,seed=seed,condition=condition,repetition=repetition,job=job)
        units=(ds,seed,condition,repetition)
        assert units not in coverage
        coverage.add(units)
        index,model=next((i,m) for i,m in enumerate(pins["models"]) if (m["dataset"],m["seed"])==(ds,seed))
        expected=arm_order(cfg["arms"],2*repetition+cfg["cache_conditions"].index(condition),index,cfg["order_seed"])
        assert identity["order"]==expected
        runs={a:audit_arm(path/a,identity,model,data[ds],cfg,ref) for a in cfg["arms"]}
        names=read(path/"choices.json")
        assert names=={a:r["selected"] for a,r in runs.items()}
        confirmation=read(path/"confirmation.json")
        verify_confirmation(confirmation,identity["environment"],names,ref,ds)
        base_acc = validation_mean(runs["dense"]["observed"][key(DENSE)])[0]
        ready = read(collected/f"inputs-{ds}"/"ready.json")
        assert identity["common_sha256"] == ready["common_sha256"]
        assert {k:r["pin"] for k,r in ready["prepared"].items()}=={k:v for k,v in data[ds]["graph_pins"].items() if k!="all"}
        for a,r in runs.items():
            name=r["selected"]
            acc,f1=validation_mean(r["observed"][name])
            cost=r["preparation"]
            loss=100*(base_acc-acc)
            samples=confirmation["independent"][name]
            assert loss <= Fraction(ref["tolerance_pp"])
            out.append(dict(**info, method=a, selected=name, validation_loss_pp=float(loss), validation_macro_f1=float(f1),
                            feasible_validation=True, preparation_seconds=cost["cost_seconds"], residual_seconds=cost["residual_seconds"],
                            final_materialization_seconds=r["final_materialization_seconds"], logical_queries=r["logical_queries"],
                            actual_forward_calls=sum(cost["forward_counts"].values()), measured_rows=sum(len(v) for v in r["observed"].values()),
                            deployment_forward_ms=1000*latency_by_seed(samples,cfg["deployment_seed"])["median_seconds"],
                            median_seed_forward_ms=1000*median(x["median_seconds"] for x in samples),
                            peak_allocated_bytes=r["memory"]["peak_allocated_bytes"], peak_reserved_bytes=r["memory"]["peak_reserved_bytes"],
                            max_rss_kib=r["memory"]["max_rss_kib"], cache_bytes_read=r["prepared_bytes_read"],
                            common_load_seconds=sum(r["setup"].values()), stage_seconds=cost["stages"]))
        cross.extend(dict(**info, **row) for row in cross_rows(path,runs,confirmation,cfg,ref,ready["prepared_seconds"]))
        blocks.append(dict(**info,gpu_uuid=identity["environment"]["gpu_uuid"],order=" ".join(expected),
                           dense_start_ms=1000*confirmation["dense_start"]["median_seconds"],
                           dense_end_ms=1000*confirmation["dense_end"]["median_seconds"]))
    expected = {(m["dataset"],m["seed"],c,i) for m in pins["models"]
                for c in cfg["cache_conditions"] for i in range(cfg["repetitions"])}
    assert coverage <= expected
    output.mkdir()
    for name,rows in (("cost_runs",out),("crossovers",cross),("blocks",blocks)):
        if rows:
            emit(output/f"{name}.csv",rows)
    (output/"coverage.txt").write_text(f"VERIFIED {len(coverage)}/{len(expected)} blocks, {len(out)} independent workers\n"
                                       f"Missing: {sorted(expected-coverage)}\n")
    print((output/"coverage.txt").read_text(),end="")


if __name__ == "__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("collected",type=Path)
    cli.add_argument("output",type=Path)
    analyze(**vars(cli.parse_args()))
