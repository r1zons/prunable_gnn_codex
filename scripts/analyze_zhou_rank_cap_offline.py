"""Replay five budgeted searches against the frozen validation-only rank/cap grids."""

import argparse
from ast import literal_eval
import csv
from dataclasses import dataclass
from decimal import Decimal
import gzip
import hashlib
from itertools import product
import json
from pathlib import Path
import random
import statistics


DENSE = ("exact", "exact", "all", "all")
BUDGET = 16
TOLERANCE = Decimal(".005")
RANDOM_SEEDS = range(1000)
DATASETS = ("products", "flickr")


def key(point):
    """Use the same stable identity as the archived grid."""
    return "-".join(map(str, point))


@dataclass(frozen=True)
class Measurement:
    """The only two outcomes a strategy can observe."""

    accuracy: Decimal
    seconds: Decimal

    def feasible(self, dense):
        return dense.accuracy - self.accuracy <= TOLERANCE


def read_grid(path):
    """Validate identities, units, coverage, and the archived feasibility flags."""
    with path.open(newline="") as stream:
        rows = list(csv.DictReader(stream))
    measurements = {}
    for row in rows:
        point = literal_eval(row["config"])
        measure = Measurement(Decimal(row["accuracy"]), Decimal(row["median_seconds"]))
        if (len(point) != 4 or key(point) != row["name"] or row["status"] != "OK" or point in measurements
                or not 0 <= measure.accuracy <= 1 or not 0 < measure.seconds < Decimal("Infinity")):
            raise ValueError(f"Invalid or duplicate grid row: {row['name']}")
        measurements[point] = measure
    orders = []
    for i, dense_level in enumerate(DENSE):
        reduced = {point[i] for point in measurements} - {dense_level}
        if len(reduced) != 3 or not all(type(level) is int and level > 0 for level in reduced):
            raise ValueError(f"Invalid levels for {path.name}, coordinate {i}")
        orders.append((dense_level, *sorted(reduced, reverse=True)))
    if set(measurements) != set(product(*orders)):
        raise ValueError(f"Incomplete grid: {path}")
    dense = measurements[DENSE]
    for row in rows:
        measure = measurements[literal_eval(row["config"])]
        if (row["within_tolerance"] != str(measure.feasible(dense))
                or abs(Decimal(row["loss_pp"]) - 100*(dense.accuracy - measure.accuracy)) > Decimal("1e-12")):
            raise ValueError(f"Inconsistent dense reference: {row['name']}")
    return measurements, tuple(orders)


class Lookup:
    """Reveal only requested measurements, with an independent budget and trace."""

    def __init__(self, measure, budget=BUDGET):
        self._measure = measure
        self._budget = budget
        self.observed = {}
        self.trace = []

    @property
    def remaining(self):
        return self._budget - len(self.observed)

    def query(self, point, phase):
        """Charge a distinct measurement once and record every request."""
        if not self.observed and point != DENSE:
            raise ValueError("Dense must be the first request")
        charged = point not in self.observed
        if charged:
            if self.remaining == 0:
                raise ValueError("Distinct configuration budget exhausted")
            self.observed[point] = self._measure(point)
        measure = self.observed[point]
        self.trace.append(dict(configuration=key(point), phase=phase, charged=charged,
                               distinct_so_far=len(self.observed),
                               accuracy=float(measure.accuracy), median_seconds=float(measure.seconds)))
        return measure


def fastest(measurements, dense):
    """Choose the actual fastest feasible point, with exact deterministic ties."""
    return min((point for point, m in measurements.items() if m.feasible(dense)),
               key=lambda point: (measurements[point].seconds, -measurements[point].accuracy, key(point)))


def predict(point, measurements):
    """Add measured single-coordinate changes relative to Dense."""
    dense = measurements[DENSE]
    singles = [measurements[DENSE[:i] + (level,) + DENSE[i+1:]]
               for i, level in enumerate(point) if level != DENSE[i]]
    return Measurement(dense.accuracy + sum(m.accuracy-dense.accuracy for m in singles),
                       dense.seconds + sum(m.seconds-dense.seconds for m in singles))


def sensitivity(lookup, orders, before_joint=None):
    """Use the initial 13 observations to allocate three joint probes."""
    dense = lookup.observed[DENSE]
    for i, levels in enumerate(orders):
        for level in levels[1:]:
            lookup.query(DENSE[:i] + (level,) + DENSE[i+1:], "single")
    initial = fastest(lookup.observed, dense)
    estimates = {point: predict(point, lookup.observed)
                 for point in product(*orders) if point not in lookup.observed}

    def priority(point):
        estimate = estimates[point]
        violation = max(Decimal(0), dense.accuracy - estimate.accuracy - TOLERANCE)
        return violation, estimate.seconds, key(point)

    joint = sorted(estimates, key=priority)[:lookup.remaining]
    if before_joint is not None:
        before_joint(key(initial), [dict(configuration=key(point), predicted=metrics(estimates[point], dense))
                                    for point in joint])
    evidence = []
    for point in joint:
        estimate = estimates[point]
        measured = lookup.query(point, "joint")
        evidence.append(dict(configuration=key(point), predicted=metrics(estimate, dense),
                             measured=metrics(measured, dense),
                             feasibility_error=estimate.feasible(dense) != measured.feasible(dense)))
    return dict(initial=initial, joint=evidence)


def greedy(lookup, orders):
    """Search one-level reductions in fixed rank1/rank2/cap1/cap2 order."""
    current = DENSE
    dense = lookup.observed[DENSE]
    moves = [key(current)]
    stop = "budget"
    while lookup.remaining:
        neighbors = {current: lookup.observed[current]}
        for i, levels in enumerate(orders):
            j = levels.index(current[i]) + 1
            if j == len(levels):
                continue
            point = current[:i] + (levels[j],) + current[i+1:]
            if lookup.remaining == 0 and point not in lookup.observed:
                break
            neighbors[point] = lookup.query(point, "neighbor_of:" + key(current))
        candidate = fastest(neighbors, dense)
        if neighbors[candidate].seconds >= neighbors[current].seconds:
            stop = "local_optimum" if lookup.remaining else "budget"
            break
        current = candidate
        moves.append(key(current))
    return dict(moves=moves, stop=stop)


def metrics(measure, dense):
    return dict(accuracy=float(measure.accuracy), loss_pp=float(100*(dense.accuracy-measure.accuracy)),
                median_seconds=float(measure.seconds), feasible=measure.feasible(dense))


def outcome(point, seen, dense):
    selected = seen[point]
    return dict(configuration=key(point), **metrics(selected, dense),
                speedup=float(dense.seconds/selected.seconds), evaluations=len(seen))


def execute(strategy, orders, measure, seed=None, before_joint=None):
    """Run a strategy with its own lookup before opening any exhaustive evidence."""
    lookup = Lookup(measure)
    dense = lookup.query(DENSE, "dense")
    details = {}
    if strategy == "sensitivity":
        details = sensitivity(lookup, orders, before_joint=before_joint)
    elif strategy == "greedy":
        details = greedy(lookup, orders)
    else:
        if strategy == "svd_only":
            points = ((*ranks, "all", "all") for ranks in product(*orders[:2]))
        elif strategy == "symmetric":
            points = ((rank, rank, cap, cap) for rank, cap in product(orders[0], orders[2]))
        elif strategy == "random":
            points = random.Random(seed).sample(sorted(set(product(*orders)) - {DENSE}, key=key), BUDGET-1)
        else:
            raise ValueError(f"Unknown strategy {strategy}")
        for point in points:
            if point != DENSE:
                lookup.query(point, strategy)
    selected = fastest(lookup.observed, dense)
    result = outcome(selected, lookup.observed, dense)
    if strategy == "sensitivity":
        initial = details.pop("initial")
        result["initial"] = outcome(initial, {initial: lookup.observed[initial]}, dense)
        result["initial"]["evaluations"] = 13
        result["joint_improvement_seconds"] = float(lookup.observed[initial].seconds - lookup.observed[selected].seconds)
    return dict(strategy=strategy, seed=seed, trace=lookup.trace, result=result, **details)


def verify_execution(record, grid):
    """Replay budget, cache, revealed data and return value against the actual input."""
    dense = grid[DENSE]
    by_key = {key(point): point for point in grid}
    seen = {}
    assert record["trace"][0]["configuration"] == key(DENSE)
    for event in record["trace"]:
        point = by_key[event["configuration"]]
        assert event["charged"] == (point not in seen)
        seen[point] = grid[point]
        assert event["distinct_so_far"] == len(seen)
        assert (event["accuracy"], event["median_seconds"]) == (float(seen[point].accuracy), float(seen[point].seconds))
    assert 1 <= len(seen) <= BUDGET
    if record["strategy"] != "greedy":
        assert len(seen) == BUDGET
    feasible = sorted((m.seconds, -m.accuracy, key(point)) for point, m in seen.items() if m.feasible(dense))
    selected = record["result"]
    assert selected["configuration"] == feasible[0][2] and selected["evaluations"] == len(seen)
    assert selected["feasible"] and selected["median_seconds"] == float(feasible[0][0])


def diagnostics(grid):
    """Describe additive prediction error without feeding it back into any policy."""
    dense = grid[DENSE]
    matched = {"same_layer": [], "different_layers": []}
    strata = {i: {"same_layer": [], "different_layers": []} for i in (2, 3, 4)}
    for point, actual in grid.items():
        changed = [i for i in range(4) if point[i] != DENSE[i]]
        if len(changed) < 2:
            continue
        prediction = predict(point, grid)
        in_same_layer = any(i in changed and i+2 in changed for i in (0, 1))
        group = "same_layer" if in_same_layer else "different_layers"
        evidence = dict(configuration=key(point), predicted=metrics(prediction, dense),
                        measured=metrics(actual, dense),
                        signed_loss_error_pp=float(100*(prediction.accuracy-actual.accuracy)),
                        signed_time_error_ms=float(1000*(actual.seconds-prediction.seconds)))
        strata[len(changed)][group].append(evidence)
        if len(changed) == 2 and changed[0] < 2 <= changed[1]:
            matched[group].append(evidence)

    def summarize(rows):
        return dict(count=len(rows), accuracy_mae_pp=statistics.mean(abs(r["signed_loss_error_pp"]) for r in rows),
                    time_mae_ms=statistics.mean(abs(r["signed_time_error_ms"]) for r in rows),
                    false_feasible=sum(r["predicted"]["feasible"] and not r["measured"]["feasible"] for r in rows),
                    false_infeasible=sum(not r["predicted"]["feasible"] and r["measured"]["feasible"] for r in rows))

    return dict(by_changed_coordinates={i: {name: summarize(rows) for name, rows in groups.items() if rows}
                                        for i, groups in strata.items()},
                one_rank_one_cap={name: dict(**summarize(rows), rows=rows) for name, rows in matched.items()})


def distribution(runs, reference):
    """Summarize 1,000 search outcomes with linear percentile interpolation."""
    points = [run["result"] for run in runs]
    fields = ("median_seconds", "loss_pp", "speedup", "gap_percent")
    out = {}
    for field in fields:
        samples = [p[field] for p in points]
        quantiles = statistics.quantiles(samples, n=10, method="inclusive")
        out[field] = dict(p10=quantiles[0], p50=statistics.median(samples), p90=quantiles[8])
    median = out["median_seconds"]["p50"]
    representative = min(runs, key=lambda run: (abs(run["result"]["median_seconds"]-median), run["seed"]))
    return dict(percentiles=out, trials=len(runs),
                dense_only=sum(p["configuration"] == key(DENSE) for p in points),
                exact_winner_hits=sum(p["configuration"] == key(reference) for p in points),
                median_example=dict(seed=representative["seed"], **representative["result"]))


def compare(path, trace_stream, dataset):
    grid, orders = read_grid(path)
    if orders[0] != orders[1] or orders[2] != orders[3]:
        raise ValueError("Symmetric search requires shared layer levels")
    methods = ("sensitivity", "svd_only", "symmetric", "greedy")
    runs = [execute(method, orders, grid.__getitem__) for method in methods]
    random_runs = [execute("random", orders, grid.__getitem__, seed) for seed in RANDOM_SEEDS]

    dense = grid[DENSE]
    reference = fastest(grid, dense)
    reference_time = grid[reference].seconds
    by_key = {key(point): point for point in grid}
    for record in runs + random_runs:
        verify_execution(record, grid)
        actual = grid[by_key[record["result"]["configuration"]]].seconds
        record["result"]["gap_percent"] = float(100*(actual/reference_time-1))
        trace_stream.write((json.dumps(dict(dataset=dataset, **record), separators=(",", ":")) + "\n").encode())

    return dict(source_sha256=hashlib.sha256(path.read_bytes()).hexdigest(), grid_points=len(grid), levels=orders,
                feasible_points=sum(m.feasible(dense) for m in grid.values()),
                dense=outcome(DENSE, {DENSE: dense}, dense), exhaustive=outcome(reference, grid, dense),
                strategies={run["strategy"]: {k:v for k,v in run.items() if k not in ("trace", "strategy", "seed")} for run in runs},
                random=distribution(random_runs, reference), diagnostics=diagnostics(grid))


def main():
    """Reproduce the offline comparison from the two existing grid CSV files."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("grid_directory", type=Path)
    parser.add_argument("output_directory", type=Path)
    args = parser.parse_args()
    args.output_directory.mkdir(parents=True, exist_ok=True)
    with (args.output_directory / "queries.jsonl.gz").open("xb") as stream:
        with gzip.GzipFile(filename="", mode="wb", fileobj=stream, mtime=0) as compressed:
            results = {dataset: compare(args.grid_directory / f"{dataset}_grid.csv", compressed, dataset)
                       for dataset in DATASETS}
    with (args.output_directory / "RESULTS.json").open("x") as stream:
        json.dump(dict(distinct_budget=BUDGET, tolerance_pp=float(100*TOLERANCE), datasets=results), stream, indent=2)
        stream.write("\n")


if __name__ == "__main__":
    main()
