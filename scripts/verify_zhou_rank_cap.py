"""Verify collected graph inference grids and write compact tables and frontier figures."""

import argparse
import csv
from itertools import combinations
import math
from pathlib import Path
import statistics

from gnn_pruning.config import load_yaml
from gnn_pruning.experiments.flickr_dense import sha, write
from analyze_zhou_rank_cap import choose, close_groups, collect_grid, frontier
from run_zhou_rank_cap import CFG, DENSE, key, read


def csv_rows(path, rows):
    """Write a compact table including columns for both graph views."""
    fields = list(dict.fromkeys(field for row in rows for field in row))
    with path.open("x", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields, lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def scores(stats, length):
    """Verify counts and macro-F1 directly from the archived confusion matrix."""
    matrix = stats["confusion"]
    counts = [sum(row) for row in matrix]
    support = [counts[i] + sum(row[i] for row in matrix) for i in range(len(matrix))]
    correct = sum(row[i] for i, row in enumerate(matrix))
    f1 = statistics.mean(2*matrix[i][i]/value for i, value in enumerate(support) if value > 0)
    assert sum(counts) == stats["count"] == length
    assert correct == stats["correct"] and correct/length == stats["accuracy"]
    assert math.isclose(f1, stats["macro_f1"], rel_tol=1e-12)


def comparison_pairs(groups, parents, width, cfg):
    """Find measured 3% width-vs-neighborhood contrasts and layer swaps."""
    valid = [g for g in groups.values() if g["status"] == "OK"]
    buckets = {name: [] for name in ("joint", "layer1", "layer2", "swap")}

    def num(value, identity):
        return identity if isinstance(value, str) else value

    def append(label, narrow, wide):
        buckets[label].append(dict(first=list(narrow["config"]), second=list(wide["config"]),
                                   first_accuracy=narrow["accuracy"], second_accuracy=wide["accuracy"],
                                   difference_pp=100*(narrow["accuracy"]-wide["accuracy"]),
                                   first_ms=1000*narrow["median_seconds"], second_ms=1000*wide["median_seconds"],
                                   first_edge_fraction={v: [x/parents[v] for x in c] for v, c in narrow["edges"].items()},
                                   second_edge_fraction={v: [x/parents[v] for x in c] for v, c in wide["edges"].items()}))

    for first, second in combinations(valid, 2):
        speed = first["median_seconds"], second["median_seconds"]
        if max(speed)/min(speed)-1 > cfg["close_fraction"]:
            continue
        a, b = first["config"], second["config"]
        if a == (b[1], b[0], b[3], b[2]):
            append("swap", first, second)
        for narrow, wide in ((first, second), (second, first)):
            a, b = narrow["config"], wide["config"]
            ranks_a, ranks_b = ([num(rank, width) for rank in item[:2]] for item in (a, b))
            caps_a, caps_b = ([num(cap, math.inf) for cap in item[2:]] for item in (a, b))
            if (all(x <= y for x, y in zip(ranks_a, ranks_b)) and ranks_a != ranks_b
                    and all(x >= y for x, y in zip(caps_a, caps_b)) and caps_a != caps_b):
                if not any(n > w for n, w in zip(narrow["edges"]["full"], wide["edges"]["full"])):
                    continue
                append("joint", narrow, wide)
                for i, j in ((0, 1), (1, 0)):
                    if ranks_a[j] == ranks_b[j] and caps_a[j] == caps_b[j]:
                        append(f"layer{i+1}", narrow, wide)
    result = {}
    for kind, bucket in buckets.items():
        bucket.sort(key=lambda row: (-max(row["first_accuracy"], row["second_accuracy"]),
                                     max(row["first_ms"], row["second_ms"])))
        result[kind] = dict(count=len(bucket), first_higher=sum(row["difference_pp"] > 0 for row in bucket),
                            second_higher=sum(row["difference_pp"] < 0 for row in bucket),
                            examples=bucket[:6])
    return result


def verify_dataset(raw, dataset, cfg, out):
    """Reconstruct selection, validation checks and test scope from archived rows."""
    source = sha(raw / "source.sha256")
    pilot_record = list(raw.glob("run.*/pilot.json"))
    assert len(pilot_record) == 1
    pilot = read(pilot_record[0])[dataset]
    assert pilot["parity"]["verified"] and pilot["parity"]["validation_disagreements"] == 0
    assert pilot["rows"][0]["validation"]["correct"] == cfg[dataset]["correct"]
    assert pilot["provenance"]["source_manifest_sha256"] == source
    controls, finals = [], []
    for path in raw.glob("run.*/grid.json"):
        grid = read(path)
        if grid["provenance"]["dataset"] == dataset:
            assert grid["provenance"]["source_manifest_sha256"] == source
            validation = read(path.parent / "controls.json")
            svd = key((*cfg[dataset]["svd_control"], "all", "all"))
            assert validation[key(DENSE)]["validation"] == pilot["rows"][0]["validation"]
            assert validation[svd]["validation"] == pilot["rows"][1]["validation"]
            controls.append(dict(grid, controls={name: row["timing"] for name, row in validation.items()}))
    for path in raw.glob("run.*/final.json"):
        current = read(path)
        if current["provenance"]["dataset"] == dataset:
            finals.append((path, current))
    assert len(finals) == 1 and controls
    path, final = finals[0]
    assert final["provenance"]["source_manifest_sha256"] == source
    for field in ("tensor_sha256", "split_sha256", "checkpoint_sha256", "original_edges", "host"):
        assert final["provenance"][field] == pilot["provenance"][field]
        assert all(g["provenance"][field] == pilot["provenance"][field] for g in controls)
    rows, groups = collect_grid((raw / "grid" / dataset).glob("*.json"), dataset, cfg)
    parents = pilot["provenance"]["original_edges"]
    counts = {}
    for row in rows.values():
        for view, series in row["edges"].items():
            for i, (cap, nnz) in enumerate(zip(row["config"][2:], series)):
                assert 0 < nnz <= parents[view]
                if cap == "all":
                    assert nnz == parents[view]
                else:
                    assert nnz <= cap*pilot["provenance"]["nodes"]
                assert counts.setdefault((view, i, cap), nnz) == nnz
        if row["status"] == "OK":
            scores(row["validation"], cfg[dataset]["count"])
    for view in parents:
        for i in (0, 1):
            values = [counts[view, i, k] for k in cfg["caps"]]
            assert values == sorted(values)
    duels = read(path.parent / "duels.json")
    for entry in duels.values():
        first, second = entry["first"], entry["second"]
        expected_seeds = [None] if all(groups[name]["seeds"] == [None] for name in (first, second)) else cfg["seeds"]
        assert entry["seeds"] == expected_seeds
        if entry["status"] == "OK":
            assert [case["seed"] for case in entry["cases"]] == expected_seeds
            for case in entry["cases"]:
                for i, block in enumerate(case["blocks"]):
                    order = [entry["first"], entry["second"]]
                    assert block["order"] == (order if i % 2 == 0 else order[::-1])
                assert len(case["blocks"]) == cfg["paired_repeats"]
                for name, timing in case["timing"].items():
                    assert timing["seconds"] == [block["seconds"][name] for block in case["blocks"]]
                    assert timing["median_seconds"] == statistics.median(timing["seconds"])
            summaries = {}
            for name in (first, second):
                medians = [case["timing"][name]["median_seconds"] for case in entry["cases"]]
                assert entry["medians"][name] == statistics.median(medians)
                summaries[name] = dict(median_seconds=statistics.median(medians), median_range=[min(medians), max(medians)])
            tied = close_groups(summaries[first], summaries[second], cfg["close_fraction"])
            assert tied == entry["tied"]
            if tied:
                expected_winner = min((first, second), key=lambda name: (-groups[name]["accuracy"], entry["medians"][name], name))
            else:
                expected_winner = min((first, second), key=entry["medians"].get)
            assert entry["winner"] == expected_winner
        else:
            assert entry["status"] == "OOM"
            assert entry["winner"] == min((first, second),
                key=lambda name: (-groups[name]["accuracy"], groups[name]["median_seconds"], name))
    selection = read(path.parent / "selection.json")
    expected = choose(groups, cfg, lambda a, b: duels["__".join(sorted((a, b)))]["winner"])
    assert all(selection[name] == value for name, value in expected.items()) and selection == final["selection"]
    winner = groups[selection["chosen"]]
    assert list(winner["config"]) == selection["config"] and winner["seeds"] == selection["seeds"]
    assert selection["row_sha256"] == {key(winner["config"], seed):
        sha(raw / "grid" / dataset / (key(winner["config"], seed) + ".json")) for seed in winner["seeds"]}
    assert [row["seed"] for row in final["test"]] == winner["seeds"]
    for row in final["test"]:
        scores(row["metrics"], 2213091 if dataset == "products" else 22313)
        assert row["edges"] == rows[key(winner["config"], row["seed"])]["edges"]["full"]
        row["metrics"].pop("confusion")
    assert frontier(groups) == final["frontier"]
    details = []
    for row in rows.values():
        record = dict(dataset=dataset, config=key(row["config"]), seed=row["seed"], job=row["job"],
                      checkpoint_sha256=row["checkpoint_sha256"], status=row["status"],
                      rank1=row["config"][0], rank2=row["config"][1], cap1=row["config"][2], cap2=row["config"][3])
        record.update({f"{view}_edges_{i+1}": value for view, series in row["edges"].items()
                       for i, value in enumerate(series)})
        if row["status"] == "OK":
            record.update({k: v for k, v in row["validation"].items() if k != "confusion"})
            record.update(row["timing"])
        details.append(record)
    csv_rows(out / f"{dataset}_runs.csv", details)
    csv_rows(out / f"{dataset}_grid.csv", [dict(name=name, **row) for name, row in groups.items()])
    original_width = final["provenance"]["architecture"]["hidden_channels"]
    pairs = comparison_pairs(groups, parents, original_width, cfg)
    finalist_names = set(selection["finalist_names"]) | {name for name in selection["categories"].values() if name}
    summary = dict(pilot=pilot["provenance"], rows=len(rows), ok=sum(row["status"] == "OK" for row in rows.values()),
                   original_edges=parents, controls=controls, final=final, duels=duels, pairs=pairs,
                   finalists={name: groups[name] for name in sorted(finalist_names)},
                   peak_gpu_gib=max(row["timing"]["peak_allocated_bytes"] for row in rows.values() if row["status"] == "OK")/2**30)
    return groups, summary


def plot(groups, summary, dataset, out):
    """Plot all measured configurations, the tolerance, and the Pareto frontier."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(7.1, 4.5))
    palettes = dict(dense="#222222", svd_only="#266985", caps_only="#bf663a", combined="#59823e")
    for family, color in palettes.items():
        points = [row for row in groups.values() if row["family"] == family and row["status"] == "OK"]
        ax.scatter([1000*g["median_seconds"] for g in points], [100*g["accuracy"] for g in points],
                   color=color, alpha=.74, s=12, label=family.replace("_", " "))
    front = [groups[name] for name in summary["final"]["frontier"]]
    ax.plot([1000*g["median_seconds"] for g in front], [100*g["accuracy"] for g in front],
            color="#2d3237", lw=1, alpha=.8, label="Pareto frontier")
    baseline = 100*groups[key(DENSE)]["accuracy"]
    ax.axhline(baseline-.5, color="#535a66", ls="--", lw=1, label="Dense − 0.5 pp")
    winner = groups[summary["final"]["selection"]["chosen"]]
    ax.scatter([1000*winner["median_seconds"]], [100*winner["accuracy"]],
               s=105, marker="*", color="#89456f", edgecolors="#27303a", label="Selected")
    selection = summary["final"]["selection"]
    labels = [selection["chosen"]]
    frontier_names = summary["final"]["frontier"]
    best_accuracy = frontier_names[-1]
    near_dense = next(name for name in frontier_names if groups[name]["loss_pp"] <= .1)
    labels = list(dict.fromkeys([*labels, near_dense, best_accuracy]))
    for i, name in enumerate(labels):
        point = groups[name]
        r1, r2, k1, k2 = point["config"]
        x = 1000*point["median_seconds"]
        right = x > .82*ax.get_xlim()[1]
        label = "Dense" if tuple(point["config"]) == DENSE else f"r {r1}/{r2}, k {k1}/{k2}"
        ax.annotate(label, (x, 100*point["accuracy"]),
                    xytext=((-5 if right else 5), -13 - 9*i), ha="right" if right else "left",
                    textcoords="offset points", fontsize=8,
                    bbox=dict(facecolor="white", edgecolor="none", alpha=.85, pad=1))
    ax.set(title="ogbn-products" if dataset == "products" else "Flickr",
           xlabel="Full-graph latency (ms)", ylabel="Validation accuracy (%)")
    ax.legend(loc="lower right", fontsize=8, ncol=2)
    ax.grid(alpha=.22)
    fig.tight_layout()
    fig.savefig(out / f"{dataset}_frontier.png", dpi=170)
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("raw", type=Path)
    parser.add_argument("output", type=Path)
    options = parser.parse_args()
    cfg = load_yaml(CFG)
    summaries = {}
    for dataset in ("products", "flickr"):
        groups, summaries[dataset] = verify_dataset(options.raw, dataset, cfg, options.output)
        plot(groups, summaries[dataset], dataset, options.output)
    write(options.output / "VERIFICATION.json", summaries)
