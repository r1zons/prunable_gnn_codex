"""Aggregate complete rank/cap grids and adjudicate close finalists before test."""

from itertools import product
import math
from pathlib import Path
import statistics

from run_zhou_rank_cap import DENSE, key, read, supported_seed


def family(condition):
    low_rank = condition[:2] != DENSE[:2]
    capped = condition[2:] != DENSE[2:]
    return ("combined" if low_rank else "caps_only") if capped else ("svd_only" if low_rank else "dense")


def collect_grid(paths, dataset, cfg):
    """Check completeness, immutable metrics, seed grouping and graph counts."""
    rows = {path.stem: read(path) for path in paths}
    groups = {}
    seen = set()
    retained = {}
    checkpoint = cfg[dataset]["checkpoint"]
    for r1, r2, k1, k2 in product(*([cfg[dataset]["ranks"]]*2 + [cfg["caps"]]*2)):
        condition = (r1, r2, k1, k2)
        seeds = [None] if (k1, k2) == ("all", "all") else cfg["seeds"]
        cases = []
        for seed in seeds:
            name = key(condition, seed)
            row = rows[name]
            seen.add(name)
            assert tuple(row["config"]) == condition and row["seed"] == seed
            assert row["checkpoint_sha256"] == checkpoint and row["dataset"] == dataset
            counts_key = (k1, k2, seed)
            assert retained.setdefault(counts_key, row["edges"]) == row["edges"]
            if row["status"] == "OK":
                validation, timing = row["validation"], row["timing"]
                assert validation["count"] == cfg[dataset]["count"]
                assert validation["accuracy"] == validation["correct"] / validation["count"]
                assert timing["median_seconds"] == statistics.median(timing["seconds"])
                assert math.isclose(timing["stdev_seconds"], statistics.stdev(timing["seconds"]), rel_tol=1e-12)
                assert len(timing["seconds"]) == cfg[dataset]["repeats"] and min(timing["seconds"]) > 0
            else:
                assert row["status"] == "OOM"
            cases.append(row)
        name = key(condition)
        if any(row["status"] != "OK" for row in cases):
            groups[name] = dict(config=condition, family=family(condition), status="INCOMPLETE")
            continue
        scores = [row["validation"] for row in cases]
        medians = [row["timing"]["median_seconds"] for row in cases]
        correct = cfg[dataset]["correct"]
        count = cfg[dataset]["count"]
        total = sum(st["correct"] for st in scores)
        accuracy = [st["accuracy"] for st in scores]
        groups[name] = dict(config=condition, family=family(condition), status="OK", seeds=seeds,
                            accuracy=statistics.mean(accuracy), macro_f1=statistics.mean(st["macro_f1"] for st in scores),
                            accuracy_range=[min(accuracy), max(accuracy)], median_seconds=statistics.median(medians),
                            median_range=[min(medians), max(medians)],
                            within_tolerance=200*(len(cases)*correct-total) <= len(cases)*count,
                            seeds_within=sum(200*(correct-st["correct"]) <= count for st in scores),
                            edges={view: [statistics.mean(row["edges"][view][i] for row in cases) for i in range(2)]
                                   for view in cases[0]["edges"]})
    assert seen == set(rows) and len(rows) == 736 and len(groups) == 256
    dense = groups[key(DENSE)]
    assert dense["accuracy"] == cfg[dataset]["correct"] / cfg[dataset]["count"]
    for group in groups.values():
        if group["status"] == "OK":
            group["loss_pp"] = 100*(dense["accuracy"]-group["accuracy"])
            group["speedup"] = dense["median_seconds"] / group["median_seconds"]
    return rows, groups


def close_groups(a, b, band):
    overlap = max(a["median_range"][0], b["median_range"][0]) <= min(a["median_range"][1], b["median_range"][1])
    return overlap or abs(a["median_seconds"]/b["median_seconds"] - 1) <= band


def frontier(groups):
    """Pareto frontier with latency minimized and accuracy maximized."""
    ordered = sorted((name for name, row in groups.items() if row["status"] == "OK"),
                     key=lambda name: (groups[name]["median_seconds"], -groups[name]["accuracy"], name))
    best = -math.inf
    winners = []
    for name in ordered:
        if groups[name]["accuracy"] > best:
            winners.append(name)
            best = groups[name]["accuracy"]
    return winners


def choose(groups, cfg, duel):
    """Adjudicate fixed finalists and record the candidates eligible before test."""
    band = cfg["close_fraction"]
    eligible = [name for name, group in groups.items() if group.get("within_tolerance")]

    def quality(name):
        return (-groups[name]["accuracy"], groups[name]["median_seconds"], name)

    def latency(name):
        return (groups[name]["median_seconds"], -groups[name]["accuracy"], name)

    category = {}
    for kind in ("svd_only", "caps_only", "combined"):
        cases = sorted((name for name in eligible if groups[name]["family"] == kind), key=latency)
        category[kind] = None
        if cases:
            fastest = cases[0]
            alternatives = [name for name in cases if close_groups(groups[name], groups[fastest], band)]
            best = min(alternatives, key=quality)
            category[kind] = fastest if fastest == best else duel(fastest, best)

    shortest = min(eligible, key=latency)
    finalists = sorted({shortest, key(DENSE), *(name for name in category.values() if name)}, key=latency)
    chosen = finalists[0]
    for challenger in finalists[1:]:
        if close_groups(groups[chosen], groups[challenger], band):
            chosen = duel(chosen, challenger)
    return dict(chosen=chosen, fastest_initial=shortest, categories=category, finalist_names=finalists,
                eligible_count=len(eligible))


def finalize(data, cfg, out):
    """Repeat close times, lock selection, then evaluate the proper test graph."""
    import os
    import torch

    from gnn_pruning.experiments.flickr_dense import sha, tensors_hash
    from run_zhou_rank_cap import DEVICE, is_oom, put
    from run_products_onehop import score_logits
    from run_products_week2 import paired_timing

    paths = sorted((Path("grid") / data.dataset).glob("*.json"))
    rows, groups = collect_grid(paths, data.dataset, cfg)
    duels = {}

    @torch.inference_mode()
    def measure_pair(first, second, seeds):
        cases = []
        for seed in seeds:
            conditions = [groups[name]["config"] for name in (first, second)]
            # Keep paired matrices only for the current seed and release before the next.
            cache = {}
            bound = {}
            for name, condition in zip((first, second), conditions):
                mats = data.matrices("full", condition[2:], seed, cache)
                model = data.model(condition)
                bound[name] = lambda x, _, forward=model, adj=mats: forward(x, adj)
            measured, blocks = paired_timing(data.inputs(None), bound, data.timing_cfg, (first, second))
            cases.append(dict(seed=seed, timing=measured, blocks=blocks))
            del cache, bound, mats
        return cases

    def duel(first, second):
        a, b = sorted((first, second))
        entry = a + "__" + b
        if entry in duels:
            return duels[entry]["winner"]
        seeds = [None] if all(groups[name]["seeds"] == [None] for name in (a, b)) else cfg["seeds"]
        torch.cuda.empty_cache()
        evidence = dict(first=a, second=b, seeds=seeds)
        try:
            cases = measure_pair(a, b, seeds)
        except RuntimeError as err:
            if not is_oom(err):
                raise
            evidence.update(status="OOM", error=str(err))
            winner = min((a, b), key=lambda name: (-groups[name]["accuracy"], groups[name]["median_seconds"], name))
        else:
            medians = {name: statistics.median(case["timing"][name]["median_seconds"] for case in cases)
                       for name in (a, b)}
            bands = {name: [case["timing"][name]["median_seconds"] for case in cases] for name in (a, b)}
            summary = {name: dict(median_seconds=medians[name], median_range=[min(bands[name]), max(bands[name])])
                       for name in (a, b)}
            tied = close_groups(summary[a], summary[b], cfg["close_fraction"])
            winner = min((a, b), key=lambda name: (-groups[name]["accuracy"], medians[name], name)) if tied else min(medians, key=medians.get)
            evidence.update(status="OK", cases=cases, medians=medians, tied=tied)
        evidence["winner"] = winner
        duels[entry] = evidence
        return winner

    selection = choose(groups, cfg, duel)
    winner = groups[selection["chosen"]]
    selected_rows = [rows[key(winner["config"], seed)] for seed in winner["seeds"]]
    selection.update(config=winner["config"], seeds=winner["seeds"], row_sha256={
        key(row["config"], row["seed"]): sha(Path("grid") / data.dataset / (key(row["config"], row["seed"]) + ".json"))
        for row in selected_rows}, checkpoint_sha256=data.provenance["checkpoint_sha256"],
        tensor_sha256=data.weight_hash, split_sha256=data.provenance["split_sha256"])
    put(out / "duels.json", duels)
    put(out / "selection.json", selection)
    results = []
    test_ids, truth = data.test.to(DEVICE), data.y[data.test]
    with torch.inference_mode():
        model = data.model(winner["config"])
        for seed in winner["seeds"]:
            mats = data.matrices("full", winner["config"][2:], seed)
            stats, _ = score_logits(model(data.x, mats), test_ids, truth)
            results.append(dict(seed=seed, metrics=stats, edges=[matrix._nnz() for matrix in mats]))
            del mats
    assert tensors_hash(data.base.state_dict()) == data.weight_hash
    put(out / "final.json", dict(provenance=data.provenance, selection=selection, test=results,
                                  preparation_seconds=data.graph_seconds, frontier=frontier(groups)))
