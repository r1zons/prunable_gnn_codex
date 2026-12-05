"""Audit collected Arxiv measurements and replay Random after the prospective lock."""

import argparse
import csv
from decimal import Decimal
import gzip
from itertools import product
import json
import math
from pathlib import Path
import statistics

from analyze_zhou_rank_cap_offline import DENSE, RANDOM_SEEDS, distribution, execute, fastest, key, outcome
from gnn_pruning.experiments.flickr_dense import sha, tensors_hash, write
from gnn_pruning.experiments.products_series import reload_model
from run_arxiv_rank_cap import STRATEGIES, observed_measurement, read


def elapsed(path):
    """Read totals attributable to each first completed physical measurement."""
    samples = read(path)["cases"]
    return {name: sum(row[name] for row in samples)
            for name in ("validation_seconds", "preparation_seconds", "timing_seconds")}


def check_stats(scores, count):
    """Check split metrics against recorded confusion counts."""
    matrix = scores["confusion"]
    diagonal = [matrix[i][i] for i in range(len(matrix))]
    support = [sum(matrix[i]) + sum(row[i] for row in matrix) for i in range(len(matrix))]
    assert scores["count"] == count == sum(map(sum, matrix))
    assert scores["correct"] == sum(diagonal)
    assert scores["accuracy"] == sum(diagonal)/count
    f1 = statistics.mean(2*d/s for d, s in zip(diagonal, support) if s)
    assert math.isclose(scores["macro_f1"], f1, rel_tol=1e-12)


def report_rows(path, rows):
    with path.open("x", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def verify(raw, output):
    """Recompute eligibility, exhaustive optimum, and every prospective decision independently of the GPU."""
    import torch

    folder = raw / "run"
    done = read(folder / "completed.json")
    identity = read(folder / "identity.json")
    checkpoint = read(folder / "checkpoint.json")
    assert done["status"] == "DONE"
    assert identity["source_sha256"] == sha(raw / "source.sha256")
    path = folder / "dense/best.pt"
    assert sha(path) == checkpoint["sha256"]
    model, payload = reload_model(path, torch.device("cpu"))
    assert checkpoint["weights_sha256"] == tensors_hash(model.state_dict())
    assert checkpoint["architecture"] == payload["architecture"]
    assert model.branch_widths == ((128, 128), (128, 128))
    cfg = identity["config"]
    val_size = identity["inputs"]["split_counts"]["valid"]
    history = read(folder / "dense/history.json")
    best_dense = max(history, key=lambda row: row["validation"]["correct"])
    assert [row["update"] for row in history] == cfg["dense"]["evaluate"]
    assert payload["update"] == checkpoint["update"] == best_dense["update"]
    assert payload["validation"] == checkpoint["validation"] == best_dense["validation"]
    parity = read(folder / "dense_parity.json")
    check_stats(parity["stats"], val_size)
    assert parity["stats"]["correct"] == checkpoint["validation"]["correct"]
    orders = (tuple(cfg["ranks"]),)*2 + (tuple(cfg["caps"]),)*2
    points = {key(point): point for point in product(*orders)}
    paths = {path.stem: path for path in (folder / "measurements").glob("*.json")}
    assert set(points) == set(paths) and len(points) == 256
    records = {name: read(paths[name]) for name in points}
    grid = {}
    csv_seed = []
    edges = {}
    for name, point in points.items():
        row = records[name]
        assert row["config"] == list(point) and row["checkpoint_sha256"] == checkpoint["sha256"]
        seeds = [None] if point[2:] == ("all", "all") else cfg["graph_seeds"]
        assert [case["seed"] for case in row["cases"]] == seeds
        for case in row["cases"]:
            scores, timing = case["validation"], case["timing"]
            check_stats(scores, val_size)
            times = timing["seconds"]
            assert len(times) == 20 and min(times) > 0
            assert timing["median_seconds"] == statistics.median(times)
            assert math.isclose(timing["stdev_seconds"], statistics.stdev(times), rel_tol=1e-12)
            for i, (cap, nnz) in enumerate(zip(point[2:], case["retained_edges"])):
                assert 0 < nnz <= identity["inputs"]["after_edges"]
                assert edges.setdefault((i, cap), nnz) == nnz
                if cap == "all":
                    assert nnz == identity["inputs"]["after_edges"]
                else:
                    assert nnz <= identity["inputs"]["nodes"]*cap
            csv_seed.append(dict(config=name, seed=case["seed"], job=row["job"], phase=row["measured_in"],
                                 kept_edges_l1=case["retained_edges"][0], kept_edges_l2=case["retained_edges"][1],
                                 correct=scores["correct"], count=scores["count"], accuracy=scores["accuracy"],
                                 macro_f1=scores["macro_f1"], median_seconds=timing["median_seconds"],
                                 stdev_seconds=timing["stdev_seconds"], samples_seconds=timing["seconds"],
                                 peak_allocated_bytes=timing["peak_allocated_bytes"],
                                 preparation_seconds=case["preparation_seconds"],
                                 validation_seconds=case["validation_seconds"], timing_seconds=case["timing_seconds"]))
        assert row["accuracy"] == statistics.mean(case["validation"]["accuracy"] for case in row["cases"])
        assert row["median_seconds"] == statistics.median(case["timing"]["median_seconds"] for case in row["cases"])
        grid[point] = observed_measurement(row)
    assert len(csv_seed) == 736
    for i in (0, 1):
        assert [edges[i, cap] for cap in cfg["caps"]] == sorted((edges[i, cap] for cap in cfg["caps"]), reverse=True)
    dense = grid[DENSE]
    assert dense.accuracy == Decimal(str(checkpoint["validation"]["accuracy"]))
    # Verify the integer-count tolerance independently of the float means.
    def eligible(row):
        correct = sum(case["validation"]["correct"] for case in row["cases"])
        n = len(row["cases"])
        return 200*(n*checkpoint["validation"]["correct"]-correct) <= n*val_size

    for name, row in records.items():
        assert eligible(row) == grid[points[name]].feasible(dense)
    reference = fastest(grid, dense)
    oracle = min((name for name, row in records.items() if eligible(row)),
                 key=lambda name: (records[name]["median_seconds"], -records[name]["accuracy"], name))
    assert key(reference) == oracle
    selection_file = folder / "selection.json"
    selection = read(selection_file)
    assert sha(selection_file) == done["selection_sha256"]
    assert list(selection) == list(STRATEGIES)
    search_points = set()
    for name, saved in selection.items():
        assert saved == read(folder / f"{name}.json")
        seen = {step["configuration"] for step in saved["trace"]}
        assert saved["measurement_sha256"] == {p: sha(paths[p]) for p in seen}
        assert all(records[p]["measured_in"] != "grid" for p in seen)
        replay = execute(name, orders, {points[p]: grid[points[p]] for p in seen}.__getitem__)
        replay["trace"] = [dict(step, **{k: saved_step[k] for k in ("cache_hit", "evaluated_in", "measurement_seconds")})
                           for step, saved_step in zip(replay["trace"], saved["trace"])]
        assert all(saved[field] == value for field, value in replay.items())
        assert saved["result"]["evaluations"] == len(seen) <= 16
        assert saved["trace"][0]["configuration"] == key(DENSE)
        physical = [event for event in saved["trace"] if not event["cache_hit"]]
        assert len(physical) == saved["physical_evaluations"]
        assert all(records[event["configuration"]]["measured_in"] == name for event in physical)
        search_points.update(seen)
    assert search_points == {name for name, row in records.items() if row["measured_in"] != "grid"}
    assert len(search_points) == done["search_physical_points"]
    joint = read(folder / "joint_plan.json")
    recorded = selection["sensitivity"]["joint"]
    assert joint["plan"]["initial"] == selection["sensitivity"]["result"]["initial"]["configuration"]
    assert joint["plan"]["ordered_predictions"] == [{k: point[k] for k in ("configuration", "predicted")}
                                                     for point in recorded]
    assert all(joint["committed_at_ns"] <= records[point["configuration"]]["completed_at_ns"] for point in recorded)
    scope = read(folder / "test_scope.json")
    expected_scope = list(dict.fromkeys([key(DENSE), *(r["result"]["configuration"] for r in selection.values())]))
    assert scope == dict(selection_sha256=done["selection_sha256"], configurations=expected_scope)
    test_file = folder / "test_results.json"
    assert sha(test_file) == done["test_sha256"]
    tested = read(test_file)
    assert list(tested) == expected_scope
    for name, entries in tested.items():
        assert [row["seed"] for row in entries] == [row["seed"] for row in records[name]["cases"]]
        for item in entries:
            check_stats(item, identity["inputs"]["split_counts"]["test"])

    def with_gap(result):
        point = points[result["configuration"]]
        result["gap_percent"] = float(100*(grid[point].seconds/grid[reference].seconds - 1))

    for strategy in selection.values():
        with_gap(strategy["result"])
        strategy["validation_seed_accuracy"] = [case["validation"]["accuracy"]
                                                for case in records[strategy["result"]["configuration"]]["cases"]]
    report_rows(output / "runs.csv", csv_seed)
    report_rows(output / "grid.csv", [dict(config=name, accuracy=row["accuracy"], median_seconds=row["median_seconds"],
                                          macro_f1=statistics.mean(case["validation"]["macro_f1"] for case in row["cases"]),
                                          eligible=eligible(row), phase=row["measured_in"])
                                      for name, row in records.items()])
    random_runs = [execute("random", orders, grid.__getitem__, seed) for seed in RANDOM_SEEDS]
    for record in random_runs:
        with_gap(record["result"])
    with (output / "random_queries.jsonl.gz").open("xb") as stream:
        with gzip.GzipFile(filename="", fileobj=stream, mode="wb", mtime=0) as archive:
            for record in random_runs:
                archive.write((json.dumps(record, separators=(",", ":"))+"\n").encode())
    test_dense = tested[key(DENSE)][0]["accuracy"]
    for rows in tested.values():
        for row in rows:
            row.pop("confusion")
            row["loss_pp"] = 100*(test_dense-row["accuracy"])
    phases = {phase: dict(seconds=sum(row["seconds"] for row in records.values() if row["measured_in"] == phase),
                          **{field: sum(elapsed(paths[name])[field] for name, row in records.items()
                                        if row["measured_in"] == phase)
                             for field in ("validation_seconds", "preparation_seconds", "timing_seconds")})
              for phase in (*STRATEGIES, "grid")}
    return dict(done=done, identity=identity, checkpoint=checkpoint, history=history,
                dense=outcome(DENSE, {DENSE: dense}, dense), exhaustive=outcome(reference, grid, dense),
                feasible_points=sum(eligible(row) for row in records.values()), selection=selection,
                planned_joint=joint, test=tested, phases=phases, paired=read(folder / "paired_timings.json"),
                random=distribution(random_runs, reference), verified_seed_rows=len(csv_seed))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("raw", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    write(args.output / "RESULTS.json", verify(args.raw, args.output))
