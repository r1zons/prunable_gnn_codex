"""Independently verify and summarize collected validation-only rank/cap runs."""

import argparse
from collections import Counter
import csv
from decimal import Decimal
from fractions import Fraction
from hashlib import sha256
from itertools import product
import json
from pathlib import Path
import random
from statistics import median

import yaml

from msu270_replication_policy import CountMeasurement, DENSE, POLICIES, key, secondary


def read(path):
    return json.loads(path.read_text())


def file_hash(path):
    return sha256(path.read_bytes()).hexdigest()


def write_csv(path, rows):
    if not rows:
        return
    with path.open("x", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(dict.fromkeys(k for row in rows for k in row)),
                                lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def validation(row, denominator):
    """Recompute accuracy and macro-F1 directly from the saved confusion counts."""
    matrix = row["confusion"]
    assert matrix and all(len(r) == len(matrix) and min(r) >= 0 for r in matrix)
    assert sum(map(sum, matrix)) == row["count"] == denominator
    correct = sum(matrix[i][i] for i in range(len(matrix)))
    degrees = [sum(r) + sum(col) for r, col in zip(matrix, zip(*matrix))]
    f1 = [Fraction(2 * matrix[i][i], n) for i, n in enumerate(degrees) if n]
    assert correct == row["correct"] and abs(row["macro_f1"] - float(sum(f1) / len(f1))) < 1e-14
    assert row["accuracy"] == correct / denominator
    return Fraction(correct, denominator)


def load_run(folder, event, cfg):
    """Check all saved rows against their checkpoint, counts, timing and graph evidence."""
    import torch

    from gnn_pruning.experiments.flickr_dense import tensors_hash
    from gnn_pruning.experiments.products_series import reload_model

    provenance = read(folder / "identity.json")
    training = read(folder / "training.json")
    completion = read(folder / "completed.json")
    environment = provenance["environment"]
    assert provenance["label_scope"] == ["train", "valid"] and not list(folder.rglob("*test*"))
    assert not environment["tf32"] and not environment["amp"] and not environment["other_compute_processes"]
    assert environment["job"] == completion["job"] == event["job"]
    assert environment["source_sha256"] == event["source_sha256"]
    assert provenance["seed"] == event["seed"] and provenance["dataset"] == event["dataset"]
    dataset = cfg["datasets"][event["dataset"]]
    history = read(folder / "dense/history.json")
    recipe = yaml.safe_load(Path(dataset["recipe"]).read_text())
    assert [r["update"] for r in history] == recipe["dense"]["evaluate"]
    best = max(history, key=lambda row: row["validation"]["correct"])
    ckpt = folder / "dense/best.pt"
    model, payload = reload_model(ckpt, torch.device("cpu"))
    assert file_hash(ckpt) == training["sha256"]
    assert tensors_hash(model.state_dict()) == training["weights"]
    assert payload["architecture"] == training["architecture"]
    assert training["update"] == best["update"] == payload["update"]
    assert training["validation"] == best["validation"] == payload["validation"]
    assert read(folder / "parity.json")["verified"]
    grouped, phase_counts = {}, Counter()
    for path in sorted((folder / "rows").glob("*.json")):
        row = read(path)
        point, seed = tuple(row["point"]), row["edge_seed"]
        assert path.name == f"{key(point)}_{seed}.json"
        assert row["checkpoint"] == training["sha256"] and row["job"] == environment["job"]
        assert row["gpu_uuid"] == environment["gpu_uuid"]
        assert len(row["graphs"]) == 2
        for layer, cap in enumerate(point[2:]):
            slot = "all" if cap == "all" else f"{layer + 1}-{cap}-{seed}"
            assert completion["graphs"][slot] == row["graphs"][layer]
        scores = validation(row["validation"], dataset["count"])
        timing = row["timing"]
        assert len(timing["warmup_seconds"]) == dataset["warmup"]
        assert len(timing["seconds"]) == dataset["repeats"] and min(timing["seconds"]) > 0
        assert median(timing["seconds"]) == timing["median_seconds"]
        assert seed not in grouped.setdefault(point, {})
        grouped[point][seed] = (scores, Decimal(str(median(timing["seconds"]))), row)
        phase_counts[row["phase"]] += 1
    assert len(grouped) == 256 and sum(phase_counts.values()) == 736
    orders = (tuple(cfg["ranks"]),) * 2 + (tuple(cfg["caps"]),) * 2
    assert set(grouped) == set(product(*orders))
    grid = {}
    cutoff = Fraction(cfg["tolerance_pp"]) / 100
    for p, cases in grouped.items():
        assert set(cases) == ({None} if p[2:] == DENSE[2:] else set(cfg["edge_seeds"]))
        grid[p] = CountMeasurement(sum(c[0] for c in cases.values()) / len(cases),
                                   median(c[1] for c in cases.values()), cutoff)
    assert grid[DENSE].accuracy == Fraction(best["validation"]["correct"], dataset["count"])
    assert set(completion["graphs"]) == {"all", *(f"{layer}-{cap}-{seed}" for layer, cap, seed
                                                   in product((1, 2), cfg["caps"][1:], cfg["edge_seeds"]))}
    return orders, grid, grouped, training, completion, phase_counts


def picks(points, grid, cutoff):
    """Independent winner formula used for prospective and replay checks."""
    dense = grid[DENSE]
    return min((p for p in points if dense.accuracy - grid[p].accuracy <= cutoff),
               key=lambda p: (grid[p].seconds, -grid[p].accuracy, key(p)))


def predict_and_plan(grid, tol, width):
    """Recompute the original, boundary and relaxed plans without calling the runner."""
    singles = {p for p in grid if sum(a != b for a, b in zip(p, DENSE)) <= 1}
    dense = grid[DENSE]
    prediction = {}
    for p in set(grid) - singles:
        coordinates = [m for m in singles if m != DENSE and all(a == b or a == d for a, b, d in zip(m, p, DENSE))]
        loss = 100 * sum(dense.accuracy - grid[m].accuracy for m in coordinates)
        latency = dense.seconds + sum(grid[m].seconds - dense.seconds for m in coordinates)
        prediction[p] = loss, latency

    def sorted_plan(limit):
        return sorted(prediction, key=lambda p: (max(0, prediction[p][0] - limit), prediction[p][1], key(p)))[:3]

    original = sorted_plan(tol)
    eligible = [p for p, (loss, _) in prediction.items() if tol < loss <= tol + width and p not in original[:2]]
    replacement = min(eligible, key=lambda p: (prediction[p][1], prediction[p][0], key(p))) if eligible else original[2]
    choices = dict(original=original, boundary=original[:2] + [replacement], relaxed=sorted_plan(tol + width))
    return singles, prediction, choices


def check_online(folder, grid, grouped, singles, predictions, proposals, cutoff):
    """Verify barrier, chronology, logical charges and all observed outcomes."""
    saved = read(folder / "plan.json")
    assert read(folder / "plan.sha256.json")["sha256"] == file_hash(folder / "plan.json")
    assert saved["initial"] == {key(p): dict(accuracy=str(grid[p].accuracy), median_seconds=str(grid[p].seconds))
                                for p in singles}
    dense = grid[DENSE]
    assert saved["predictions"] == {key(p): dict(accuracy=str(dense.accuracy - loss / 100), median_seconds=str(t))
                                     for p, (loss, t) in predictions.items()}
    assert saved["negative_predicted_time"] == sum(t < 0 for _, t in predictions.values())
    assert saved["proposals"] == {name: list(map(key, p)) for name, p in proposals.items()}
    initial_end = max(c[2]["completed_ns"] for p in singles for c in grouped[p].values())
    probed = set().union(*map(set, proposals.values()))
    joint_end = max(c[2]["completed_ns"] for p in probed for c in grouped[p].values())
    assert all(c[2]["phase"] == "initial" for p in singles for c in grouped[p].values())
    assert all(c[2]["phase"] in POLICIES and c[2]["completed_ns"] > initial_end
               for p in probed for c in grouped[p].values())
    assert all(c[2]["phase"] == "grid" and c[2]["completed_ns"] > joint_end
               for p in set(grid) - probed - singles for c in grouped[p].values())
    online = read(folder / "online.json")
    names = {key(p): p for p in grid}
    for name in POLICIES:
        trace = online[name]["trace"]
        assert len(trace) == 16 and trace[0]["configuration"] == key(DENSE)
        assert [x["distinct_so_far"] for x in trace] == list(range(1, 17)) and all(x["charged"] for x in trace)
        assert {names[x["configuration"]] for x in trace[:13]} == singles
        assert [names[x["configuration"]] for x in trace[13:]] == proposals[name]
        for x in trace:
            m = grid[names[x["configuration"]]]
            assert x["accuracy"] == float(m.accuracy) and x["median_seconds"] == float(m.seconds)
        assert online[name]["winner"] == key(picks(singles | set(proposals[name]), grid, cutoff))


def analyze(orders, grid, grouped, tolerance, width, trials, near_pct):
    """Apply the frozen comparison and offline controls for one tolerance."""
    cutoff = tolerance / 100
    dense = grid[DENSE]
    singles, prediction, proposals = predict_and_plan(grid, tolerance, width)
    oracle = picks(grid, grid, cutoff)
    best = grid[oracle].seconds
    feasible = {p for p, m in grid.items() if dense.accuracy - m.accuracy <= cutoff}
    gap = lambda p: 100 * (grid[p].seconds / best - 1)
    near = {p for p in feasible if gap(p) <= near_pct}
    predicted_pool = {p for p, (loss, _) in prediction.items() if loss <= tolerance}

    def row(method, point, n):
        value = grid[point]
        return dict(policy=method, selected=key(point), queries=n, latency_ms=float(1000 * value.seconds),
                    gap_pct=float(gap(point)), speedup=float(dense.seconds / value.seconds),
                    validation_accuracy_pct=float(100 * value.accuracy),
                    loss_pp=float(100 * (dense.accuracy - value.accuracy)),
                    validation_macro_f1=sum(r[2]["validation"]["macro_f1"] for r in grouped[point].values()) / len(grouped[point]),
                    near_optimal=point in near)

    grid_with_cutoff = {p: CountMeasurement(m.accuracy, m.seconds, cutoff) for p, m in grid.items()}
    results = [row("grid_minimum", oracle, 256)]
    for method, points in proposals.items():
        winner = picks(singles | set(points), grid, cutoff)
        results.append(dict(**row(method, winner, 16), joint_keys=";".join(map(key, points)),
                            joint_feasible=sum(p in feasible for p in points), fallback_to_initial=winner in singles,
                            third_feasible=points[2] in feasible))
    for method in ("symmetric", "greedy", "svd_only", "cap_only"):
        lookup = secondary(method, orders, grid_with_cutoff)
        results.append(row(method, picks(lookup.observed, grid, cutoff), len(lookup.observed)))

    # Assign feasible points their oracle ordering, then simulate draws using only their queried ranks.
    ranked = sorted(feasible, key=lambda p: (grid[p].seconds, -grid[p].accuracy, key(p)))
    position = {p: i for i, p in enumerate(ranked)}
    near_rank = len(near)
    for method, fixed, pool, count in (
            ("random_15", {DENSE}, set(grid) - {DENSE}, 15),
            ("random_joint", singles, set(prediction), 3),
            ("random_joint_predicted", singles, predicted_pool, 3)):
        if len(pool) < count:
            results.append(dict(policy=method, eligible_pool=len(pool), status="insufficient_pool"))
            continue
        fixed_best = min(position.get(p, len(ranked)) for p in fixed)
        ordered = [position.get(p, len(ranked)) for p in sorted(pool, key=key)]
        winners = [min(fixed_best, *random.Random(seed).sample(ordered, count)) for seed in range(trials)]
        gaps = sorted(float(gap(ranked[i])) for i in winners)

        def percentile(q):
            index, fraction = divmod((len(gaps) - 1) * q, 100)
            return gaps[index] + fraction / 100 * (gaps[min(index + 1, len(gaps) - 1)] - gaps[index])

        results.append(dict(policy=method, gaps_p10_pct=percentile(10), gap_pct=median(gaps),
                            gaps_p90_pct=percentile(90), hit_rate=sum(i < near_rank for i in winners) / trials,
                            queries=len(fixed) + count, eligible_pool=len(pool), trials=trials))
    diagnostics = dict(feasible=len(feasible), near_optimal=len(near),
                       negative_time_predictions=sum(t < 0 for _, t in prediction.values()),
                       filter_excludes_every_near_joint=bool(near - singles) and not bool(near & predicted_pool),
                       near_joint=len(near - singles), near_joint_in_predicted_pool=len(near & predicted_pool),
                       original_third=key(proposals["original"][2]), boundary_third=key(proposals["boundary"][2]),
                       original_third_feasible=proposals["original"][2] in feasible,
                       boundary_third_feasible=proposals["boundary"][2] in feasible)
    return results, diagnostics



def verify_pairs(folder, grid, selected, cfg, dataset):
    """Check that the confirmatory pairs are complete and preserve their acquisition order."""
    points = {p for p in grid if key(p) in selected}
    by_name = {key(p): p for p in points}
    expected = set()
    for i, a in enumerate(sorted(selected)):
        for b in sorted(selected)[i + 1:]:
            first, second = by_name[a], by_name[b]
            lo, hi = sorted((grid[first].seconds, grid[second].seconds))
            if hi <= lo * (1 + Decimal(cfg["near_gap_pct"]) / 100):
                edges = [None] if first[2:] == second[2:] == DENSE[2:] else cfg["edge_seeds"]
                expected.update((a, b, edge) for edge in edges)
    found, result = set(), []
    for row in read(folder / "paired.json"):
        a, b = row["points"]
        item = a, b, row["edge_seed"]
        assert item in expected and item not in found
        found.add(item)
        warmup = cfg["datasets"][dataset]["warmup"]
        order = row["order"]
        repeats = cfg["paired_repeats"]
        assert len(order) == warmup + repeats
        assert set(order[0]) == {a, b}
        assert all(order[i] == order[0][::1 if i % 2 == 0 else -1] for i in range(len(order)))
        first, second = (row["timing"][name]["seconds"] for name in (a, b))
        assert len(first) == len(second) == repeats
        ratios = [100 * (y / x - 1) for x, y in zip(first, second)]
        result.append(dict(first=a, second=b, edge_seed=row["edge_seed"], repeats=repeats,
                           ratio_minus_one_median_pct=median(ratios),
                           ratio_minus_one_min_pct=min(ratios), ratio_minus_one_max_pct=max(ratios)))
    assert found == expected
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("collected", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("manifest", type=Path)
    args = parser.parse_args()
    cfg = yaml.safe_load(Path("configs/experiments/msu270_replication_boundary.yaml").read_text())
    tol, width = Fraction(cfg["tolerance_pp"]), Fraction(cfg["boundary_width_pp"])
    events = read(args.manifest)
    summaries, policy_rows, sweeps, diagnostics, pair_rows, integrity = [], [], [], [], [], []
    graphs, fingerprints = {}, {}
    args.output.mkdir()
    for event in events:
        dataset, seed = event["dataset"], event["seed"]
        if event["state"] != "COMPLETED":
            integrity.append(dict(dataset=dataset, training_seed=seed, status=event["state"], job=event["job"]))
            continue
        folder = args.collected / event["folder"]
        orders, grid, grouped, training, completion, phases = load_run(folder, event, cfg)
        pin = completion["graphs"]
        assert graphs.setdefault(dataset, pin) == pin
        initialized = read(folder / "training_start.json")
        for field, checksum in (("weights", training["weights"]),
                                ("initial_weights", initialized["initial_weights"]),
                                ("sampler_sha256", initialized["sampler_sha256"])):
            seen = fingerprints.setdefault((dataset, field), set())
            if checksum in seen:
                raise ValueError(f"Duplicate {field} in {dataset}")
            seen.add(checksum)
        common = dict(dataset=dataset, training_seed=seed, job=event["job"])
        singles, predictions, proposals = predict_and_plan(grid, tol, width)
        check_online(folder, grid, grouped, singles, predictions, proposals, tol / 100)
        primary, detail = analyze(orders, grid, grouped, tol, width, cfg["random_trials"], Decimal(cfg["near_gap_pct"]))
        policy_rows.extend(dict(**common, **row) for row in primary)
        diagnostics.append(dict(**common, **detail))
        paired = verify_pairs(folder, grid, {entry["selected"] for entry in primary[:4]}, cfg, dataset)
        pair_rows.extend(dict(**common, **entry) for entry in paired)
        row = dict(**common, best_update=training["update"], weights_sha256=training["weights"],
                   dense_acc_pct=100 * float(grid[DENSE].accuracy), dense_macro_f1=training["validation"]["macro_f1"],
                   dense_ms=1000 * float(grid[DENSE].seconds), wall_seconds=completion["wall_seconds"])
        for entry in primary[:4]:
            name = entry["policy"]
            row.update({name + "_" + field: entry[field] for field in ("selected", "latency_ms", "loss_pp", "gap_pct", "speedup")})
        row["boundary_minus_original_gap_pct"] = row["boundary_gap_pct"] - row["original_gap_pct"]
        row["boundary_minus_relaxed_gap_pct"] = row["boundary_gap_pct"] - row["relaxed_gap_pct"]
        dense_end = read(folder / "dense_end.json")["median_seconds"]
        row["dense_drift_pct"] = 100 * (dense_end / float(grid[DENSE].seconds) - 1)
        summaries.append(row)
        integrity.append(dict(**common, status="VERIFIED", rows=sum(phases.values()), points=len(grid),
                              phases=dict(phases), graph_keys=len(pin), paired_checks=len(paired)))
        for pp in range(10, 101):
            rows, info = analyze(orders, grid, grouped, Fraction(pp, 100), width, cfg["random_trials"],
                                 Decimal(cfg["near_gap_pct"]))
            sweeps.extend(dict(**common, tolerance_pp=f"{pp / 100:.2f}", **r) for r in rows)
    for name, rows in (("checkpoints", summaries), ("policies", policy_rows), ("tolerance_sweep", sweeps),
                       ("probe_diagnostics", diagnostics), ("paired_confirmation", pair_rows)):
        write_csv(args.output / (name + ".csv"), rows)
    (args.output / "verification.json").write_text(json.dumps(integrity, indent=2) + "\n")
    print(f"Verified {len(summaries)}/{len(events)} checkpoints and {sum(r.get('rows', 0) for r in integrity)} rows")


if __name__ == "__main__":
    main()
