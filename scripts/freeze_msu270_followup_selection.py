"""Reconstruct the only allowed test evaluations from the verified validation archive."""

import argparse
import csv
from fractions import Fraction
from pathlib import Path

import yaml

from msu270_followup_protocol import checked, file_hash, lock_rows, parse, read, validation_pin
from msu270_replication_policy import DENSE, atomic, chosen, key, secondary
from verify_msu270_replication_boundary import check_online, load_run, picks, predict_and_plan

REFERENCE = Path("research/experiments/msu270_replication_boundary_20261221")
SETTINGS = Path("configs/experiments/msu270_test_amortization.yaml")


def csv_rows(path):
    with path.open(newline="") as stream:
        return list(csv.DictReader(stream))


def freeze(collected, transfer_csv, output):
    cfg = yaml.safe_load(SETTINGS.read_text())
    reference = yaml.safe_load(Path(cfg["reference"]).read_text())
    recorded = {(r["dataset"], int(r["training_seed"]), r["policy"]): r
                for r in csv_rows(REFERENCE / "policies.csv")}
    transfers = {(r["dataset"], int(r["training_seed"])): r for r in csv_rows(transfer_csv)}
    checkpoints = {(r["dataset"], int(r["training_seed"])): r for r in csv_rows(REFERENCE / "checkpoints.csv")}
    datasets, models = {}, []
    tol, width = Fraction(reference["tolerance_pp"]), Fraction(reference["boundary_width_pp"])
    for event in read(REFERENCE / "RUN_MANIFEST.json"):
        ds, seed = event["dataset"], event["seed"]
        folder = collected / event["folder"]
        orders, grid, grouped, training, completion, _ = load_run(folder, event, reference)
        identity = read(folder / "identity.json")
        checked(folder / "dense/best.pt", training["sha256"])
        assert training["weights"] == checkpoints[ds, seed]["weights_sha256"]
        first, predictions, proposals = predict_and_plan(grid, tol, width)
        check_online(folder, grid, grouped, first, predictions, proposals, tol / 100)
        methods = {"dense": key(DENSE), "transfer": cfg["transfer"][ds]}
        for policy, probes in proposals.items():
            methods[policy] = key(picks(first | set(probes), grid, tol / 100))
        for policy in ("symmetric", "greedy", "svd_only", "cap_only"):
            methods[policy] = key(chosen(secondary(policy, orders, grid)))
        assert all(recorded[ds, seed, m]["selected"] == p for m, p in methods.items() if m not in ("dense", "transfer"))
        assert methods["transfer"] == transfers[ds, seed]["previous_choice"]
        assert methods["original"] == transfers[ds, seed]["selected16"] == key(picks(grid, grid, tol / 100))
        rows = {}
        for label in lock_rows(methods, reference):
            point, edge = label.rsplit("_", 1)
            p, s = parse(point), None if edge == "None" else int(edge)
            acc, timing, row = grouped[p][s]
            rows[label] = dict(point=point, edge_seed=s, validation=validation_pin(row["validation"]), graphs=row["graphs"],
                               archived_seconds=str(timing))
        transfer = parse(methods["transfer"])
        assert abs(float(grid[transfer].seconds * 1000) - float(transfers[ds, seed]["previous_ms"])) < 0.000001
        assert abs(float(100*(grid[DENSE].accuracy-grid[transfer].accuracy)) - float(transfers[ds, seed]["previous_loss_pp"])) < 0.000001
        data = dict(inputs=identity["inputs"], graph_pins=completion["graphs"], labels_sha256=identity["labels_sha256"])
        assert datasets.setdefault(ds, data) == data
        models.append(dict(dataset=ds, seed=seed, folder=event["folder"], source_job=event["job"],
                           sha256=training["sha256"], weights=training["weights"], architecture=training["architecture"],
                           methods=methods, rows=rows))
    observed = [sum(len(m["methods"]) for m in models), sum(len(set(m["methods"].values())) for m in models),
                sum(len(m["rows"]) for m in models)]
    assert len(models) == 6 and observed == [54, 42, 102]
    atomic(output, dict(reference_commit=cfg["reference_commit"], source_sha256=cfg["reference_source_sha256"],
                        transfer_csv_sha256=file_hash(transfer_csv), datasets=datasets, models=models, counts=observed))
    print("Frozen validation-only scope:", observed, file_hash(output))


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("collected", type=Path)
    cli.add_argument("transfer_csv", type=Path)
    cli.add_argument("output", type=Path)
    freeze(**vars(cli.parse_args()))
