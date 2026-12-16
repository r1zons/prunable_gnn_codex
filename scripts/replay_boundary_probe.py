"""Replay a fixed 16-query boundary policy with isolated measurement access."""

import argparse
from ast import literal_eval
import csv
from collections import defaultdict
from decimal import Decimal
import gzip
from hashlib import sha256
from itertools import product
import json
from pathlib import Path

from analyze_zhou_rank_cap_offline import DENSE, Measurement, Lookup, execute, fastest, key, metrics, predict


def digest(path):
    return sha256(Path(path).read_bytes()).hexdigest()


def read_grid(path):
    """Validate keys, data coverage and units. Policy receives only measurements."""
    result = {}
    with Path(path).open(newline="") as stream:
        for row in csv.DictReader(stream):
            label = row.get("name", row["config"])
            if "name" in row:
                point = literal_eval(row["config"])
            else:
                point = tuple(int(level) if level.isdigit() else level for level in label.split("-"))
            measure = Measurement(Decimal(row["accuracy"]), Decimal(row["median_seconds"]))
            if (len(point) != 4 or label != key(point) or point in result
                    or not 0 <= measure.accuracy <= 1 or not 0 < measure.seconds < Decimal("Infinity")):
                raise ValueError(f"Invalid grid cell {label}")
            result[point] = measure
    orders = []
    for i, default in enumerate(DENSE):
        reduced = {point[i] for point in result} - {default}
        if len(reduced) != 3 or not all(type(level) is int and level > 0 for level in reduced):
            raise ValueError(f"Invalid reduced levels at coordinate {i}")
        orders.append((default, *sorted(reduced, reverse=True)))
    if set(result) != set(product(*orders)):
        raise ValueError("Incomplete grid")
    return result, orders


def lock_joint(estimates, dense, boundary, lower, upper):
    """Choose all joint queries from single-coordinate predictions."""
    def loss(point):
        return 100 * (dense.accuracy - estimates[point].accuracy)

    baseline = sorted(estimates, key=lambda p: (max(Decimal(0), loss(p)-lower), estimates[p].seconds, key(p)))[:3]
    eligible = [p for p in estimates if p not in baseline[:2] and lower < loss(p) <= upper]
    plan = baseline.copy()
    if boundary and eligible:
        plan[2] = min(eligible, key=lambda p: (estimates[p].seconds, loss(p), key(p)))
    return baseline, plan, len(eligible)


def replay(orders, measure, boundary, lower, upper, before_joint):
    """Lock the three queries before consulting the lookup again."""
    lookup = Lookup(measure)
    observations = []
    dense = lookup.query(DENSE, "dense")

    def snapshot(estimate=None):
        event = lookup.trace[-1]
        point = fastest(lookup.observed, dense)
        observed = next(m for p,m in lookup.observed.items() if key(p) == event["configuration"])
        observations.append(dict(**event, actual=metrics(observed, dense),
                                 predicted=metrics(estimate, dense) if estimate is not None else None,
                                 incumbent=key(point), incumbent_ms=float(1000*lookup.observed[point].seconds)))

    snapshot()
    for i, levels in enumerate(orders):
        for level in levels[1:]:
            lookup.query(DENSE[:i]+(level,)+DENSE[i+1:], "single")
            snapshot()
    estimates = {p: predict(p, lookup.observed) for p in product(*orders) if p not in lookup.observed}
    baseline, plan, band_count = lock_joint(estimates, dense, boundary, lower, upper)
    locked = dict(probes=[dict(configuration=key(p), **metrics(estimates[p],dense)) for p in plan],
                  old_third=key(baseline[2]), band_count=band_count,
                  negative_predicted_time=sum(m.seconds < 0 for m in estimates.values()),
                  changed=plan[2] != baseline[2])
    before_joint(locked)
    if len(set(plan)) != 3:
        raise ValueError("Duplicate joint query")
    for point in plan:
        lookup.query(point, "joint")
        snapshot(estimates[point])
    assert len(lookup.observed) == len(lookup.trace) == 16
    return fastest(lookup.observed, dense), locked, observations


def archive_trace(record):
    path = Path(record["trace"])
    if path.suffix != ".gz":
        return json.loads(path.read_text())["sensitivity"]
    with gzip.open(path, "rt") as stream:
        return next(x for line in stream if (x := json.loads(line)).get("dataset") == record["archive_label"]
                    and x["strategy"] == "sensitivity")


def acquisition_cost(record):
    """Sum only the archived blocks available at each model/seed row."""
    sums = defaultdict(Decimal)
    if "runs" in record:
        with Path(record["runs"]).open(newline="") as stream:
            for row in csv.DictReader(stream):
                sums[row["config"]] += sum(Decimal(row[name]) for name in record["cost_fields"])
    return sums


def run(settings, output):
    """Check baseline equivalence, run the frozen policy and open oracle evidence."""
    assert settings["budget"] == 16 and Decimal(settings["quality_loss_pp"]) == Decimal(".50")
    output.mkdir()
    comparison = []
    details = {}
    lower, upper = (Decimal(settings[k]) for k in ("quality_loss_pp", "boundary_upper_pp"))
    for i, record in enumerate(settings["grids"]):
        for field in ("grid", "trace", "runs"):
            if field in record:
                assert digest(record[field]) == record[f"{field}_sha256"]
        grid, orders = read_grid(record["grid"])
        original = execute("sensitivity", orders, grid.__getitem__)
        archived = archive_trace(record)
        outline = lambda row: [x["configuration"] for x in row["trace"]]
        assert outline(original) == outline(archived)
        assert original["result"]["configuration"] == archived["result"]["configuration"]
        results = {}
        for arm in ("baseline", "boundary"):
            def save_plan(plan):
                with (output/f"lock-{i}-{arm}.json").open("x") as stream:
                    json.dump(plan,stream,indent=2)
            results[arm] = replay(orders, grid.__getitem__, arm=="boundary", lower,upper,save_plan)
        assert [x["configuration"] for x in results["baseline"][2]] == outline(original)
        oracle = fastest(grid, grid[DENSE])
        costs = acquisition_cost(record)
        name = record["name"]
        details[name] = dict(oracle=key(oracle), arms={})
        for arm,(point,plan,trace) in results.items():
            value = grid[point]
            delta = value.seconds/grid[results["baseline"][0]].seconds-1
            comparison.append(dict(grid=name,arm=arm,winner=key(point),loss_pp=float(100*(grid[DENSE].accuracy-value.accuracy)),
                                   ms=float(1000*value.seconds),speedup=float(grid[DENSE].seconds/value.seconds),
                                   oracle=key(oracle),oracle_ms=float(1000*grid[oracle].seconds),
                                   gap_pct=float(100*(value.seconds/grid[oracle].seconds-1)),
                                   change_pct=float(100*delta),practically_close=abs(delta)<=Decimal(settings["practical_tie_fraction"]),
                                   probe16=plan["probes"][2]["configuration"],old_probe16=plan["old_third"],
                                   band_count=plan["band_count"],negative_predicted_time=plan["negative_predicted_time"],
                                   recorded_cost_s=float(sum(costs[x["configuration"]] for x in trace)) if costs else None,
                                   cost_fields="+".join(record.get("cost_fields",[]))))
            details[name]["arms"][arm] = dict(locked=plan,queries=trace,winner=key(point))
    with (output/"comparison.csv").open("x",newline="") as stream:
        writer=csv.DictWriter(stream,fieldnames=list(comparison[0]),lineterminator="\n")
        writer.writeheader()
        writer.writerows(comparison)
    (output/"traces.json").write_text(json.dumps(details,indent=2)+"\n")
    return comparison


if __name__ == "__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("settings",type=Path)
    parser.add_argument("output",type=Path)
    args=parser.parse_args()
    run(json.loads(args.settings.read_text()),args.output)
