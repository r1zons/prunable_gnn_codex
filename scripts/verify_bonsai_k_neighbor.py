"""Audit collected Bonsai selection/timing evidence without loading a model or graph."""

import argparse
import csv
from hashlib import sha256
import json
import math
from pathlib import Path
import statistics as stat


EXPERIMENT = Path("research/experiments/bonsai_k_neighbor_20261207")
DENSE = "exact-exact-all-all"


def load(path):
    return json.loads(path.read_text())


def sha(path):
    return sha256(path.read_bytes()).hexdigest()


def write_csv(path, rows):
    with path.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def score(row, count):
    assert row["correct"] <= row["count"] == count
    assert row["accuracy"] == row["correct"]/count
    cube = row.get("confusion")
    if cube:
        assert sum(map(sum, cube)) == count and sum(cube[i][i] for i in range(len(cube))) == row["correct"]
        totals = [sum(line) + sum(col) for line, col in zip(cube, zip(*cube))]
        expected = stat.mean(2*line[i]/total for i, (line, total) in enumerate(zip(cube, totals)) if total)
        assert math.isclose(row["macro_f1"], expected, rel_tol=1e-12)


def check_timing(row, count):
    times = row["seconds"]
    assert len(times) == count and min(times) > 0
    assert row["median_seconds"] == stat.median(times)
    assert math.isclose(row["stdev_seconds"], stat.stdev(times), rel_tol=1e-12)


def examine(dataset, root, archived):
    out = root/"run"/dataset
    done = load(out/"completed.json")
    dense = load(out/"dense.json")
    lock = load(out/"selection.json")
    points = load(out/"points.json")
    paired = load(out/"paired.json")
    results = load(out/"test.json")
    for field in ("selection", "test", "paired"):
        assert sha(out/f"{field}.json") == done[f"{field}_sha256"]
    assert sha(out/"points.json") == lock["points_sha256"]
    assert (out/"selection.json").stat().st_mtime <= (out/"test.json").stat().st_mtime
    seeds = [101, 202, 303]
    split = archived["identity"]["split_counts"]
    total_edges = archived["identity"]["edges"]
    original = archived["points"][DENSE]["cases"][0]
    score(dense["validation"], split["valid"])
    assert dense["parity"]["verified"] and dense["validation"]["correct"] == original["validation"]["correct"]
    if dataset == "products":
        assert dense["parity"]["historical_correctness_mask_equal"]
    repeats = 20 if dataset == "arxiv" else 5
    check_timing(dense["timing"], repeats)
    assert len(points) == 16 and len(done["graphs"]) == 9
    graph_manifest = {(row["seed"], row["cap"]):row for row in done["graphs"]}
    assert set(graph_manifest) == {(seed, cap) for seed in seeds for cap in (4,16,64)}
    for seed in seeds:
        graph_rows = [graph_manifest[seed,cap] for cap in (4,16,64)]
        counts = [row["edges"] for row in graph_rows]
        assert counts == sorted(counts) and 0 < counts[0] <= counts[-1] <= total_edges
        assert all(row["isolated"] == done["topology"]["isolated"] for row in graph_rows)
        assert all(row["above_k"] > 0 for row in graph_rows)
    matches = []
    for key, row in points.items():
        rank1, rank2, cap, duplicate = key.split("-")
        assert rank1 == rank2 and cap == duplicate
        assert [x["seed"] for x in row["cases"]] == ([None] if cap == "all" else seeds)
        for case in row["cases"]:
            score(case["validation"], split["valid"])
            if cap == "all":
                assert row == archived["points"][key]
                continue
            check_timing(case["timing"], repeats)
            graph = graph_manifest[case["seed"],int(cap)]
            assert case["graph_sha256"] == graph["sha256"]
            assert case["edges"] == [graph["edges"]]*2
            assert case == load(out/"new"/f"{key}-{case['seed']}.json")
        assert row["median_seconds"] == stat.median(case["timing"]["median_seconds"] for case in row["cases"])
        assert row["accuracy"] == stat.mean(case["validation"]["accuracy"] for case in row["cases"])
        control = archived["points"][key]
        retained = lambda p: [stat.mean(case["edges"][i] for case in p["cases"]) for i in range(2)]
        kn, own = retained(row), retained(control)
        matches.append(dict(dataset=dataset, config=key, k_neighbor_edges_l1=kn[0], k_neighbor_edges_l2=kn[1],
                            internal_edges_l1=own[0], internal_edges_l2=own[1], parent_edges=total_edges,
                            k_neighbor_latency_ms=1000*row["median_seconds"], internal_latency_ms=1000*control["median_seconds"],
                            k_neighbor_accuracy_pct=100*row["accuracy"], internal_accuracy_pct=100*control["accuracy"],
                            kn_origin=row["origin"], internal_origin="archive"))
    feasible = []
    for key, row in points.items():
        length = len(row["cases"])
        correct = sum(case["validation"]["correct"] for case in row["cases"])
        if 200*(length*original["validation"]["correct"]-correct) <= length*split["valid"]:
            feasible.append(key)
    methods, ids = lock["methods"], lock["fixed"]
    assert ids == list(dict.fromkeys(entry["identity"] for entry in methods.values())) == list(results)
    for name in ("kn_only", "kn_svd"):
        shortlist = [k for k in feasible if name == "kn_svd" or k.startswith("exact-exact-")]
        expected = min(shortlist, key=lambda k: (points[k]["median_seconds"], -points[k]["accuracy"], k))
        family = "cap" if expected.endswith("-all-all") else "kn"
        assert methods[name]["identity"] == f"{family}/{expected}"
        assert methods[name]["logical"] == (4 if name == "kn_only" else 16)
    for name, old in archived["methods"].items():
        assert methods[name] == dict(identity="cap/"+old["configuration"], logical=old["evaluations"])
    assert [row["seed"] for row in paired] == (seeds if any(not id.endswith("-all-all") for id in ids) else [None])
    seconds = {}
    for pair in paired:
        assert set(pair["timing"]) == set(ids)
        assert len(pair["rounds"]) == 10
        for i, round_ in enumerate(pair["rounds"]):
            assert round_["order"] == ids[i%len(ids):] + ids[:i%len(ids)]
            assert set(round_["seconds"]) == set(ids)
        for identity, timing in pair["timing"].items():
            check_timing(timing, 10)
            assert timing["seconds"] == [round_["seconds"][identity] for round_ in pair["rounds"]]
            seconds.setdefault(identity, []).append(timing["median_seconds"])
    baseline = results["cap/"+DENSE]["cases"][0]["accuracy"]
    baseline_time = stat.median(seconds["cap/"+DENSE])
    sums, per_seed = [], []
    for method, entry in methods.items():
        identity = entry["identity"]
        family, key = identity.split("/")
        row = points[key] if family == "kn" else archived["points"][key]
        cases = results[identity]["cases"]
        expected_seeds = [None] if key.endswith("-all-all") else seeds
        assert [case["seed"] for case in cases] == expected_seeds
        if results[identity]["origin"] == "archive":
            assert family == "cap" and cases == archived["test"][key]
        for test, val in zip(cases, row["cases"]):
            score(test, split["test"])
            assert test["seed"] == val["seed"]
            if "edges" in test:
                assert test["edges"] == val["edges"]
            per_seed.append(dict(dataset=dataset, method=method, config=key, seed=test["seed"],
                                 graph_rule=family, edges_l1=val["edges"][0], edges_l2=val["edges"][1],
                                 validation_accuracy_pct=100*val["validation"]["accuracy"],
                                 test_accuracy_pct=100*test["accuracy"], test_loss_pp=100*(baseline-test["accuracy"]),
                                 test_macro_f1_pct=100*test["macro_f1"], test_origin=results[identity]["origin"]))
        accuracy = stat.mean(case["accuracy"] for case in cases)
        loss = 100*(baseline-accuracy)
        timing = stat.median(seconds[identity])
        val_loss = 100*(original["validation"]["accuracy"]-row["accuracy"])
        result = dict(dataset=dataset, method=method, config=key, graph_rule=family, logical=entry["logical"],
                      mean_edges_pct_l1=100*stat.mean(x["edges"][0] for x in row["cases"])/total_edges,
                      mean_edges_pct_l2=100*stat.mean(x["edges"][1] for x in row["cases"])/total_edges,
                      raw_median_ms=1000*row["median_seconds"], raw_origin=row["origin"],
                      common_median_ms=1000*timing, speedup=baseline_time/timing,
                      common_max_gpu_gib=max(x["timing"][identity]["peak_allocated_bytes"] for x in paired)/2**30,
                      validation_accuracy_pct=100*row["accuracy"], validation_loss_pp=val_loss,
                      test_accuracy_pct=100*accuracy, test_loss_pp=loss,
                      test_macro_f1_pct=100*stat.mean(case["macro_f1"] for case in cases),
                      test_origin=results[identity]["origin"], test_pass=loss<=.5)
        sums.append(result)
    contrasts = []
    for comparator in ("kn_svd", "symmetric"):
        label = f"{comparator}_minus_sensitivity"
        a, b = methods[comparator]["identity"], methods["sensitivity"]["identity"]
        for pair in paired:
            deltas = [1000*(block["seconds"][a]-block["seconds"][b]) for block in pair["rounds"]]
            contrasts.append(dict(dataset=dataset, contrast=label, seed=pair["seed"], median_ms=stat.median(deltas),
                                  minimum_ms=min(deltas), maximum_ms=max(deltas),
                                  faster=sum(t<0 for t in deltas), total=len(deltas), all_deltas_ms=deltas))
    return dict(summaries=sums, per_seed=per_seed, matched=matches, contrasts=contrasts, receipts=done,
                dense=dense, feasible=feasible, selection=lock)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path)
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    historical = load(EXPERIMENT/"ARCHIVE.json")
    env = load(args.archive/"run/environment.json")
    assert env["source_sha256"] == sha(args.archive/"source.sha256")
    assert "P100" in env["gpu"]
    outputs = {}
    for dataset in ("arxiv", "products"):
        path = (Path("research/experiments/ogbn_arxiv_rank_cap_20261205/runs.csv") if dataset == "arxiv"
                else Path("research/experiments/zhou_rank_cap_20261202/products_runs.csv"))
        assert sha(path) == historical[dataset]["runs_sha256"]
        outputs[dataset] = examine(dataset, args.archive, historical[dataset])
    args.out.mkdir(parents=True, exist_ok=True)
    for key in ("summaries","per_seed","matched","contrasts"):
        write_csv(args.out/f"{key}.csv", [row for result in outputs.values() for row in result[key]])
    (args.out/"RESULTS.json").write_text(json.dumps(dict(environment=env, **outputs), indent=2)+"\n")
    print("Both datasets verified; 32 configurations, 72 new graph-seed evaluations")
