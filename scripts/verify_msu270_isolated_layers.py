"""Verify the frozen A100 layer study and compare predictions to untouched target timings."""

import argparse
import ast
import csv
import json
import math
from pathlib import Path
import statistics as stat

from gnn_pruning.config import load_yaml
from gnn_pruning.experiments.flickr_dense import sha, write
from msu270_isolated_metrics import describe, selection
from msu270_isolated_plan import BASE, DENSE, ESTIMATORS, Schedule, anchor, key, matrix_key, predict
from prepare_msu270_isolated_plan import CONFIG


def read(path):
    return json.loads(path.read_text())


def csv_rows(path):
    with path.open(newline="") as stream:
        return list(csv.DictReader(stream))


def csv_write(path, rows):
    with path.open("x", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def approx(a, b):
    return math.isclose(a, b, rel_tol=1e-12, abs_tol=1e-12)


def check_timing(record, timing_cfg, with_copy=False):
    data = record["seconds"]
    expected_copy = timing_cfg["warmup"] + timing_cfg["repeats"] if with_copy else 0
    assert len(record["input_preparation_seconds"]) == expected_copy
    assert len(data) == timing_cfg["repeats"] and all(math.isfinite(x) and x > 0 for x in data)
    assert record["wall_seconds"] >= sum(data) + sum(record["input_preparation_seconds"])
    assert record["peak_reserved_bytes"] >= record["peak_allocated_bytes"] >= record["initial_allocated_bytes"] > 0
    assert approx(stat.median(data), record["median_seconds"])
    assert approx(stat.mean(data), record["mean_seconds"])
    assert approx(stat.stdev(data), record["stdev_seconds"])
    return stat.median(data) * 1000


def parse_measurements(out, schedule, timing_cfg):
    layers, anchors, controls = {}, {}, {}
    samples = []
    for path in sorted((out / "layers").glob("*.json")):
        row = read(path)
        keys = tuple(row[field] for field in ("layer", "rank", "cap", "seed"))
        assert keys not in layers
        assert path.stem == f"{keys[0] + 1}-{keys[1]}-{keys[2]}-{keys[3]}"
        layers[keys] = check_timing(row["timing"], timing_cfg)
        samples.append(dict(scope="layer", config=f"L{keys[0]+1}:{keys[1]}-{keys[2]}", seed=keys[3],
                            **row["timing"]))
    for label, store in (("anchors", anchors), ("controls", controls)):
        for path in sorted((out / label).glob("*.json")):
            row = read(path)
            cfg, seed = tuple(row["config"]), row["seed"]
            assert (cfg, seed) not in store and path.stem == f"{key(cfg)}-{seed}"
            store[cfg, seed] = check_timing(row["timing"], timing_cfg)
            samples.append(dict(scope=label, config=key(cfg), seed=seed, **timing_columns(row["timing"])))
    assert set(layers) == set(schedule.layer_series())
    assert set(anchors) == set(schedule.series(schedule.anchors))
    assert set(controls) == set(schedule.series(schedule.controls))
    tail = read(out / "tail.json")
    assert tail["original_h2_unchanged"]
    check_timing(tail["timing"], timing_cfg, with_copy=True)
    samples.append(dict(scope="tail", config="tail", seed=None, **tail["timing"]))
    end = read(out / "dense_end.json")["timing"]
    check_timing(end, timing_cfg)
    samples.append(dict(scope="drift", config=key(DENSE), seed=None, **timing_columns(end)))
    return layers, anchors, controls, tail, end, samples


def timing_columns(timing):
    return {name: value for name, value in timing.items() if name != "model_seconds"}


def component_residuals(root, layers, anchors):
    """Localize calibration residuals to a layer/seed without changing predictions."""
    rows = []
    for (layer, rank, cap, seed), layer_ms in layers.items():
        if (rank, cap) == BASE:
            continue
        point = anchor(layer, (rank, cap))
        record = read(root / "layers" / f"{layer + 1}-{rank}-{cap}-{seed}.json")
        layer_samples = record["timing"]["seconds"]
        full = read(root / "anchors" / f"{key(point)}-{seed}.json")
        full_samples = full["timing"]["seconds"]
        iso_delta = layer_ms - layers[(layer, *BASE, None)]
        anchor_delta = anchors[point, seed] - anchors[DENSE, None]
        rows.append(dict(layer=layer+1, rank=rank, cap=cap, seed=seed, isolated_position=record["position"],
                         isolated_delta_ms=iso_delta, anchor_delta_ms=anchor_delta,
                         residual_ms=iso_delta-anchor_delta,
                         isolated_first_ms=1000*layer_samples[0], isolated_last_ms=1000*layer_samples[-1],
                         anchor_first_ms=1000*full_samples[0], anchor_last_ms=1000*full_samples[-1],
                         isolated_peak_bytes=record["timing"]["peak_allocated_bytes"],
                         anchor_peak_bytes=full["timing"]["peak_allocated_bytes"]))
    return sorted(rows, key=lambda row: -abs(row["residual_ms"]))


def check_bundle(root, metadata, cfg, schedule, timing_cfg):
    """Check all manifest files and archived input provenance before analysis."""
    for line in (root / "collection/files.sha256").read_text().splitlines():
        expected, leaf = line.split("  ", 1)
        assert sha(root / leaf) == expected
    assert sha(metadata / "stage-data.json") == cfg["stage_sha256"]
    assert sha(metadata / "env.lock") == cfg["environment_lock_sha256"]
    env = read(root / "results/environment.json")
    assert env["cfg_sha256"] == sha(CONFIG)
    assert env["source_sha256"] == sha(root / "source.sha256")
    assert env["control_plan_sha256"] == sha(root / "plan.json")
    assert env["environment_lock_sha256"] == cfg["environment_lock_sha256"]
    assert not env["tf32"] and not env["amp"] and not env["other_compute_processes"]
    assert env["torch"] == "2.5.1+cu118" and env["cuda"] == "11.8"
    assert "A100-SXM4-80GB" in env["gpu"] and env["total_bytes"] >= 79 * (1 << 30)
    assert env["intraop"] == 8 and len(env["cpu_affinity"]) >= 8
    assert env["job"] == (root / "submission/ACCEPTED").read_text().strip()
    accounting = csv_rows_slurm(root / "collection/sacct.txt")
    job = next(row for row in accounting if row["JobID"] == env["job"])
    assert job["State"] == "COMPLETED" and job["ExitCode"] == "0:0"
    assert dict(field.split("=", 1) for field in job["AllocTRES"].split(",")) == {
        "billing": "8", "cpu": "8", "gres/gpu": "1", "mem": "64G", "node": "1"}
    assert env["host"].split(".")[0] == job["NodeList"]
    inputs = read(root / "results/inputs.json")
    assert inputs["source_manifest_sha256"] == env["source_sha256"]
    for field, expected in (("checkpoint_sha256", timing_cfg["checkpoint"]),
                            ("tensor_sha256", timing_cfg["weights"]),
                            ("split_sha256", timing_cfg["split"])):
        assert inputs[field] == expected
    assert inputs["cache_sha256"] == read(metadata / "stage-data.json")["cache_sha256"]
    graphs = read(root / "matrix-identities.json")
    assert set(graphs) == schedule.graph_keys()
    return env, inputs, job, graphs


def csv_rows_slurm(path):
    with path.open(newline="") as stream:
        return list(csv.DictReader(stream, delimiter="|"))


def compare_ranking(method, group, predicted, measured, feasible):
    """Compare the leading retrospective choices and their actual ranks."""
    result = selection(predicted, measured, feasible)
    top = min(5, len(feasible))
    pred_top = sorted(feasible, key=lambda x: (predicted[x], x))[:top]
    real_top = sorted(feasible, key=lambda x: (measured[x], x))[:top]
    return dict(method=method, group=group, feasible_count=len(feasible), leading_overlap=len(set(pred_top) & set(real_top)),
                leading_count=top, **result)


def historical(cfg, schedule, identities):
    """Read the archive only after verifying reconstructed frozen predictions."""
    folder = Path(cfg["reference"])
    runs, grid = (folder / f"a100_{kind}.csv" for kind in ("runs", "grid"))
    assert sha(runs) == cfg["reference_runs_sha256"] and sha(grid) == cfg["reference_grid_sha256"]
    data = {}
    counts = {}
    for row in csv_rows(runs):
        label, seed = row["config"], int(row["seed"]) if row["seed"] else None
        assert int(row["count"]) == 39323 and (label, seed) not in data
        vals = ast.literal_eval(row["seconds"])
        assert len(vals) == 5 and all(math.isfinite(v) and v > 0 for v in vals)
        assert approx(stat.median(vals), float(row["median_seconds"]))
        data[label, seed] = 1000 * stat.median(vals)
        counts[label, seed] = int(row["correct"])
        for layer, cap in enumerate(label.split("-")[2:]):
            assert identities[matrix_key(layer, cap, seed)] == dict(
                edges=int(row[f"full_edges_l{layer+1}"]), sha256=row[f"layer{layer+1}_graph_sha256"])
    assert set(data) == {(key(c), s) for c, s in schedule.series(schedule.grid)}
    measurements = {row["name"]: float(row["median_seconds"]) * 1000 for row in csv_rows(grid)}
    feasible = set()
    for c in schedule.grid:
        name, seeds = key(c), schedule.repetitions(c)
        assert approx(measurements[name], stat.median(data[name, s] for s in seeds))
        if 200 * (len(seeds) * counts[key(DENSE), None] - sum(counts[name, s] for s in seeds)) <= len(seeds) * 39323:
            feasible.add(name)
    assert len(feasible) == 78
    return measurements, feasible


def costs(root, counts, inputs, freeze, tail):
    """Account for each observed block, then calculate standalone acquisition totals."""
    graph_rows = [read(p) for p in (root / "graphs").glob("*.json")]
    acquisition = [r for r in graph_rows if r["phase"] == "acquisition"]
    assert len(acquisition) == len({r["key"] for r in acquisition}) == 19
    common = dict(inputs=inputs["setup_seconds"], svd=inputs["factorization_seconds"],
                  graph=sum(r["cpu_wall_seconds"] for r in acquisition),
                  transfer=sum(r["transfer_seconds"] for r in acquisition),
                  prediction_assembly=freeze["assembly_seconds"])
    common_total = sum(common.values())
    copy = sum(tail["timing"]["input_preparation_seconds"])
    capture = tail["capture"]["h1_seconds"] + tail["capture"]["h2_seconds"]
    tail_wall = tail["timing"]["wall_seconds"] - copy
    isolated = sum(read(p)["timing"]["wall_seconds"] for p in (root / "layers").glob("*.json"))
    anchor_files = list((root / "anchors").glob("*.json"))
    anchors = sum(read(p)["timing"]["wall_seconds"] for p in anchor_files)
    wrappers = sum(read(p)["timing"]["model_seconds"] for p in anchor_files)
    dense = read(root / "anchors" / f"{key(DENSE)}-None.json")["timing"]
    rows = []
    for label, repeats, timing, capture_s, clone_s, model_s in (
        ("raw", counts["layer_series"] + 1, isolated + tail_wall, capture, copy, 0.),
        ("delta", counts["layer_series"] + 1, isolated + tail_wall + dense["wall_seconds"],
         capture, copy, dense["model_seconds"]),
        ("full", counts["anchor_series"], anchors, 0., 0., wrappers),
    ):
        total = common_total + timing + capture_s + clone_s + model_s
        rows.append(dict(method=label, measured_series=repeats + int(label == "delta"),
                         timing_only_seconds=timing, end_to_end_seconds=total, **common,
                         capture_seconds=capture_s, tail_clone_seconds=clone_s, model_setup_seconds=model_s))
    control_wall = sum(read(p)["timing"]["wall_seconds"] for p in (root / "controls").glob("*.json"))
    extras = dict(control_timing_seconds=control_wall,
                  control_graph_and_transfer_seconds=sum(r["cpu_wall_seconds"]+r["transfer_seconds"]+r["hash_seconds"]
                                                         for r in graph_rows if r["phase"] == "control"),
                  dense_end_seconds=read(root / "dense_end.json")["timing"]["wall_seconds"],
                  graph_checksum_seconds=sum(r["hash_seconds"] for r in graph_rows),
                  acquisition_graph_checksum_seconds=sum(r["hash_seconds"] for r in acquisition),
                  actual_shared_acquisition_seconds=common_total + isolated + tail_wall + copy + capture
                  + anchors + wrappers)
    accounted = sum(value for label, value in extras.items() if label != "graph_checksum_seconds")
    accounted += sum(counts[field] for field in ("parity_seconds", "integrity_seconds", "diagnostic_seconds"))
    extras["remaining_worker_seconds"] = counts["wall_seconds"] - accounted
    return rows, extras


def analyze(raw, metadata, output):
    cfg = load_yaml(CONFIG)
    rank_cap = load_yaml(cfg["rank_cap_config"])
    timing_cfg = rank_cap["products"]
    schedule = Schedule.from_config(cfg, rank_cap)
    env, inputs, job, identities = check_bundle(raw, metadata, cfg, schedule, timing_cfg)
    root = raw / "results"
    completed = read(root / "completed.json")
    assert all(completed[k] for k in ("x_unchanged", "h1_unchanged", "weights_unchanged"))
    graph_records = [read(p) for p in (root / "graphs").glob("*.json")]
    assert len({r["key"] for r in graph_records}) == completed["verified_graphs"] == 19
    assert all(identities[r["key"]] == dict(edges=r["edges"], sha256=r["sha256"]) for r in graph_records)
    parity = {p.stem: read(p) for p in (root / "parity").glob("*.json")}
    assert set(parity) == {"dense", *map(key, cfg["control_required"])}
    assert all(r["verified"] and r["all_disagreements"] == 0 and r["out_of_tolerance"] == 0 for r in parity.values())
    assert parity["dense"]["historical_mask_equal"] and parity["dense"]["correct"] == 36193
    assert parity["dense"]["count"] == 39323
    layers, anchors, controls, tail, end, samples = parse_measurements(root, schedule, timing_cfg)
    predictions, aggregates = predict(schedule, layers, tail["timing"]["median_seconds"] * 1000, anchors)
    freeze = read(root / "predictions/FROZEN.json")
    for filename, rows, attr in (("series.json", predictions, "series"), ("aggregates.json", aggregates, "aggregates")):
        path = root / "predictions" / filename
        assert sha(path) == freeze[attr + "_sha256"] and read(path) == rows
    assert len(predictions) == completed["prediction_rows"] == 736 and len(aggregates) == completed["points"] == 256
    assert len(layers) == completed["layer_series"] and len(anchors) == completed["anchor_series"]
    assert len(controls) == completed["control_series"]
    assert all(read(p)["measured_epoch"] > freeze["frozen_epoch"] for p in (root / "controls").glob("*.json"))

    archived, feasible = historical(cfg, schedule, identities)
    same_session = {key(c): stat.median(controls[c, s] for s in schedule.repetitions(c)) for c in schedule.controls}
    groups = dict(archive_all=set(archived), archive_dual=set(map(key, schedule.dual)),
                  archive_feasible=feasible, archive_anchors=set(map(key, schedule.anchors)),
                  same_session=set(same_session))
    details = []
    summaries = []
    selections = []
    diagnostics = []
    costs_rows, extras = costs(root, completed, inputs, freeze, tail)
    for p in sorted(root.glob("diagnostic-*.json")):
        d = read(p)
        assert d["seed"] == cfg["diagnostic_seed"]
        data = {n: check_timing(t, timing_cfg) for n, t in d["timings"].items()}
        diagnostics.append(dict(config=key(d["config"]), seed=d["seed"], order=",".join(d["order"]),
                                fixed_ms=data["fixed"], changed_ms=data["changed"],
                                changed_pct=100 * (data["changed"] / data["fixed"] - 1)))
        for n in d["order"]:
            samples.append(dict(scope="diagnostic_" + n, config=key(d["config"]), seed=d["seed"], **d["timings"][n]))
    assert {d["config"] for d in diagnostics} == set(map(key, cfg["diagnostics"]))
    for method in ESTIMATORS:
        mapping = {row["config"]: row[method] for row in aggregates}
        selections.append(compare_ranking(method, "archive_feasible", mapping, archived, feasible))
        control_feasible = feasible & set(same_session)
        if control_feasible:
            selections.append(compare_ranking(method, "same_session_archive_feasible",
                                              mapping, same_session, control_feasible))
        for group, names in groups.items():
            source = same_session if group == "same_session" else archived
            observed, estimated = ({n: value[n] for n in sorted(names)} for value in (source, mapping))
            error = describe(estimated, observed)
            summaries.append(dict(method=method, group=group, **error))
        for name in sorted(archived):
            details.append(dict(method=method, config=name, predicted_ms=mapping[name], archived_ms=archived[name],
                                archive_signed_pct=100*(mapping[name]/archived[name]-1),
                                same_session_ms=same_session.get(name),
                                session_signed_pct=100*(mapping[name]/same_session[name]-1) if name in same_session else None,
                                feasible=name in feasible, anchor=name in groups["archive_anchors"]))
    drift = dict(archive_dense_ms=archived[key(DENSE)], dense_start_ms=anchors[DENSE, None],
                 dense_end_ms=end["median_seconds"] * 1000, tail_ms=1000 * tail["timing"]["median_seconds"],
                 l1_dense_ms=layers[(0, *BASE, None)], l2_dense_ms=layers[(1, *BASE, None)],
                 current_vs_archive=describe(same_session, {k: archived[k] for k in same_session}))
    output.mkdir()
    for name, rows in (("measurements", samples), ("predictions_seed", predictions), ("predictions", aggregates),
                       ("errors", summaries), ("errors_detail", details), ("costs", costs_rows),
                       ("selection", selections), ("diagnostics", diagnostics),
                       ("component_residuals", component_residuals(root, layers, anchors))):
        csv_write(output / f"{name}.csv", rows)
    write(output / "RESULTS.json", dict(job=job, environment=env, inputs=inputs, parity=parity, completion=completed,
                                       freeze=freeze, error_summaries=summaries, selections=selections,
                                       costs=costs_rows, cost_extras=extras, drift=drift, diagnostics=diagnostics))
    plot(output, details, costs_rows)
    print(f"Verified {len(layers)} isolated, {len(anchors)} anchor, {len(controls)} held-out timing series and 736 predictions.")


def plot(output, details, costs_rows):
    """Visualize model accuracy and the measured components of acquisition cost."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(2, 3, figsize=(12.7, 7.1))
    names = ("Изолированные слои", "Калибровка по Dense", "Полные якоря")
    for column, (method, name) in enumerate(zip(ESTIMATORS, names)):
        for row, field in enumerate(("archived_ms", "same_session_ms")):
            data = [d for d in details if d["method"] == method and d[field] is not None]
            x = [d[field] for d in data]
            y = [d["predicted_ms"] for d in data]
            ax = axes[row][column]
            margin = .05 * (max(x + y) - min(x + y))
            ends = [min(x + y) - margin, max(x + y) + margin]
            colors = ["#aa5724" if d["anchor"] else "#097166" for d in data]
            ax.plot(ends, ends, color="#555555", linestyle="--", linewidth=1)
            ax.scatter(x, y, c=colors, s=12 if row == 0 else 24, alpha=.72)
            mape = stat.mean(abs(estimate / actual - 1) for actual, estimate in zip(x, y)) * 100
            ax.text(.05, .94, f"MAPE {mape:.3f}%".replace(".", ","), transform=ax.transAxes,
                    va="top", fontsize=9)
            ax.set(xlim=ends, ylim=ends, aspect="equal")
            if row == 0:
                ax.set_title(name)
            else:
                ax.set_xlabel("Измерено, мс")
            if column == 0:
                ax.set_ylabel(("Архив A100" if row == 0 else "Та же сессия") + "\nПредсказано, мс")
            ax.grid(alpha=.21)
    fig.suptitle("Оценка времени полного прохода · ogbn-products, A100", weight="bold")
    fig.text(.5, .015, "Пунктир — точный прогноз · оранжевые точки — конфигурации полных якорей",
             ha="center", fontsize=9)
    fig.tight_layout(rect=(0, .04, 1, .95))
    fig.savefig(output / "predicted_vs_measured.png", dpi=180)
    plt.close(fig)
    fig, ax = plt.subplots(figsize=(8, 3.9))
    bottoms = [0.] * len(costs_rows)
    for label, fields, color in (
        ("Прогревы и замеры", ("timing_only_seconds",), "#097166"),
        ("Подготовка входов, SVD, графы и перенос", ("inputs", "svd", "graph", "transfer"), "#93a9b5"),
        ("Захват активаций, копии, накладные расходы", ("capture_seconds", "tail_clone_seconds",
                                                        "model_setup_seconds", "prediction_assembly"), "#aa5724"),
    ):
        values = [sum(row[field] for field in fields) for row in costs_rows]
        ax.barh(names, values, left=bottoms, color=color, label=label)
        bottoms = [before+value for before, value in zip(bottoms, values)]
    for i, total in enumerate(bottoms):
        ax.text(total + max(bottoms) * .012, i, f"{total:.1f} с", va="center")
    ax.set(xlabel="Оценка отдельного запуска по измеренным блокам, с", xlim=(0, max(bottoms) * 1.15))
    ax.invert_yaxis()
    ax.grid(axis="x", alpha=.2)
    ax.legend(loc="upper left", bbox_to_anchor=(0, -.22), frameon=False, fontsize=8)
    fig.subplots_adjust(left=.30, right=.97, bottom=.32, top=.97)
    fig.savefig(output / "acquisition_cost.png", dpi=180)
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--metadata", type=Path, help="directory with stage-data.json and env.lock when stored separately")
    cli = parser.parse_args()
    analyze(cli.archive, cli.metadata or cli.archive, cli.output)
