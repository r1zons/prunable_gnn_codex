"""Check the budgeted policies and independently audit the frozen grid minima."""

from ast import literal_eval
from collections import defaultdict
import csv
from decimal import Decimal
from fractions import Fraction
import gzip
import json
import math
from pathlib import Path
import statistics

import pytest

from scripts.analyze_zhou_rank_cap_offline import DENSE, Lookup, Measurement, execute, fastest, key, read_grid


ROOT = Path(__file__).resolve().parents[1] / "research/experiments"
SOURCE = ROOT / "zhou_rank_cap_20261202"
OUTPUT = ROOT / "zhou_rank_cap_offline_20261205"
ORDERS = (("exact", 3, 2, 1),)*2 + (("all", 3, 2, 1),)*2


def test_lookup_caches_and_rejects_budget_overruns():
    called = []

    def measure(point):
        called.append(point)
        return Measurement(Decimal(".9"), Decimal("1"))

    lookup = Lookup(measure, budget=1)
    with pytest.raises(ValueError, match="Dense"):
        lookup.query((3, *DENSE[1:]), "early")
    first = lookup.query(DENSE, "dense")
    assert lookup.query(DENSE, "cached") == first
    assert called == [DENSE] and lookup.remaining == 0
    assert [event["charged"] for event in lookup.trace] == [True, False]
    with pytest.raises(ValueError, match="budget"):
        lookup.query((3, *DENSE[1:]), "over")


def test_ties_and_sensitivity_fallback():
    dense = Measurement(Decimal(".9"), Decimal("10"))
    slow = Measurement(Decimal(".903"), Decimal("11"))
    a, b, c = (1, *DENSE[1:]), (2, *DENSE[1:]), (3, *DENSE[1:])
    assert fastest({DENSE: dense, a: dense, b: Measurement(Decimal(".901"), dense.seconds), c: slow}, dense) == b
    assert fastest({DENSE: dense, b: dense, a: dense}, dense) == a

    def measure(point):
        depths = [levels.index(level) for levels, level in zip(ORDERS, point)]
        return Measurement(Decimal(".9") - Decimal(".01")*sum(depths), Decimal(10-sum(depths)))

    result = execute("sensitivity", ORDERS, measure)
    assert result["result"]["configuration"] == key(DENSE)
    assert len(result["trace"]) == 16 and len(result["joint"]) == 3
    assert all(probe["predicted"]["loss_pp"] == 2 for probe in result["joint"])


def test_greedy_partial_neighborhood_has_fixed_coordinate_order():
    def measure(point):
        depths = [levels.index(level) for levels, level in zip(ORDERS, point)]
        speedup = sum(weight + depth - 1 for depth, weight in zip(depths, (8, 6, 4, 2)) if depth)
        return Measurement(Decimal(".9"), Decimal(100-speedup))

    result = execute("greedy", ORDERS, measure)
    last = result["trace"][-3:]
    assert result["stop"] == "budget" and len(result["trace"]) == 16
    assert [step["configuration"] for step in last] == ["2-3-3-all", "3-2-3-all", "3-3-2-all"]
    assert {step["phase"] for step in last} == {"neighbor_of:3-3-3-all"}


@pytest.mark.parametrize("dataset", ["products", "flickr"])
def test_grid_and_all_returned_points_from_seed_rows(dataset):
    with (SOURCE / f"{dataset}_runs.csv").open(newline="") as stream:
        grouped = defaultdict(list)
        for row in csv.DictReader(stream):
            assert row["status"] == "OK"
            assert float(row["median_seconds"]) == statistics.median(literal_eval(row["seconds"]))
            grouped[row["config"]].append(row)
    assert len(grouped) == 256 and sum(map(len, grouped.values())) == 736
    source = {}
    for name, rows in grouped.items():
        assert sorted(row["seed"] for row in rows) == ([""] if name.endswith("-all-all") else ["101", "202", "303"])
        value = sum(Fraction(int(row["correct"]), int(row["count"])) for row in rows) / len(rows)
        seconds = statistics.median(Decimal(row["median_seconds"]) for row in rows)
        source[name] = (value, seconds)
    dense = source[key(DENSE)][0]
    feasible = {name for name, (accuracy, _) in source.items() if dense - accuracy <= Fraction(1, 200)}

    table, _ = read_grid(SOURCE / f"{dataset}_grid.csv")
    for point, measurements in table.items():
        accuracy, seconds = source[key(point)]
        assert math.isclose(float(measurements.accuracy), float(accuracy), abs_tol=1e-15, rel_tol=0)
        assert measurements.seconds == seconds
        assert measurements.feasible(table[DENSE]) == (key(point) in feasible)

    def ordering(name):
        accuracy, seconds = source[name]
        return seconds, -accuracy, name

    expected = min(feasible, key=ordering)
    result = json.loads((OUTPUT / "RESULTS.json").read_text())["datasets"][dataset]
    assert result["exhaustive"]["configuration"] == expected
    with gzip.open(OUTPUT / "queries.jsonl.gz", "rt") as stream:
        records = [record for record in map(json.loads, stream) if record["dataset"] == dataset]
    assert len(records) == 1004
    assert sorted(record["seed"] for record in records if record["strategy"] == "random") == list(range(1000))
    for record in records:
        trace = record["trace"]
        seen = set()
        assert trace[0]["configuration"] == key(DENSE)
        for step in trace:
            name = step["configuration"]
            assert step["charged"] == (name not in seen)
            seen.add(name)
            assert step["distinct_so_far"] == len(seen)
            assert math.isclose(step["accuracy"], float(source[name][0]), abs_tol=1e-15, rel_tol=0)
            assert step["median_seconds"] == float(source[name][1])
        assert len(seen) <= 16 and len(seen) == record["result"]["evaluations"]
        if record["strategy"] != "greedy":
            assert len(seen) == 16
        assert record["result"]["configuration"] == min(seen & feasible, key=ordering)
