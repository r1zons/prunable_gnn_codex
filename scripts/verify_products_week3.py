"""Verify checkpoint, frozen selection, and counts from a collected Products GCN run."""

import argparse
import csv
import json
import math
from pathlib import Path
import statistics

import numpy as np
import torch

from gnn_pruning.experiments.flickr_dense import sha, tensors_hash, write
from gnn_pruning.experiments.products_series import reload_model


def read(path):
    """Load a frozen JSON receipt."""
    return json.loads(path.read_text())


def verify(collected, week_two, output):
    """Recompute all reported selection arithmetic without loading the graph."""
    raw = collected / "verified"
    job = (raw / "submission/ACCEPTED").read_text().strip()
    run = raw / f"run.{job}"
    result = read(run / "result.json")
    provenance = result["provenance"]
    cfg = provenance["config"]
    assert (collected / "lsf-final.txt").read_text().splitlines()[0] == "state=DONE"
    assert (raw / "submission/bsub.out").read_text().strip() == f"Job <{job}> is submitted to queue <normal>."
    assert result["status"] == "PASS" and provenance["job"] == job
    assert provenance["host"] == (raw / "host.txt").read_text().strip() == week_two["host"]
    assert provenance["gpu"] == week_two["device"] and provenance["cuda"] == week_two["cuda"]
    for key in ("split_sha256", "split_counts", "nodes"):
        assert provenance[key] == week_two[key]
    assert provenance["source_manifest_sha256"] == sha(raw / "source.sha256")
    assert cfg["rank_pairs"] == [[64, 32], [32, 32], [32, 16], [16, 32]]
    assert cfg["validation_tolerance_pp"] == .5 and cfg["close_fraction"] == .03

    checkpoint = run / "dense/best.pt"
    assert provenance == read(run / "dense/provenance.json")
    assert sha(checkpoint) == provenance["checkpoint_sha256"]
    model, payload = reload_model(checkpoint, torch.device("cpu"))
    assert payload["architecture"] == provenance["architecture"]
    assert model.in_channels == 100 and model.hidden_channel_dims == [128] and model.out_channels == 47
    assert tensors_hash(model.state_dict()) == provenance["tensor_sha256"]
    history = read(run / "dense/history.json")
    assert [row["update"] for row in history] == cfg["dense"]["evaluate"]
    best = max(history, key=lambda row: row["validation"]["correct"])
    assert best["update"] == payload["update"] == provenance["selected_update"]
    assert best["validation"] == payload["validation"] == provenance["selected_validation"]
    best_accuracy = best["validation"]["accuracy"]
    late_gain = 100 * (best_accuracy - max(row["validation"]["accuracy"] for row in history[:-1]))
    assert late_gain == provenance["last_interval_best_gain_pp"]
    assert late_gain <= cfg["dense"]["max_late_gain_pp"] and provenance["dense_gate_passed"]
    assert best_accuracy >= cfg["dense"]["minimum_validation_accuracy"]
    assert best_accuracy > provenance["majority_validation_accuracy"]

    fit = torch.load(run / "calibration.pt", weights_only=True, map_location="cpu")
    gram, basis, ordinary = (fit[key].numpy() for key in ("covariance", "basis", "ordinary_basis"))
    cal = result["calibration"]
    assert cal["count"] == provenance["split_counts"]["train"] and cal["label_free"]
    assert cal["split"] == "train" and cal["split_sha256"] == provenance["split_sha256"]
    assert cal["basis_sha256"] == tensors_hash({"basis": fit["basis"]})
    np.testing.assert_allclose(basis.T @ basis, np.eye(32), rtol=0, atol=1e-10)
    np.testing.assert_allclose(gram, gram.T, atol=1e-8, rtol=1e-12)
    values = np.linalg.eigvalsh(gram)
    np.testing.assert_allclose(values, fit["eigenvalues"].numpy(), atol=1e-8, rtol=1e-10)
    trace = float(np.trace(gram))
    energy = float(np.trace(basis.T @ gram @ basis))
    assert math.isclose(energy, float(values[-32:].sum()), rel_tol=1e-12)
    for key, observed in (("train_teacher_squared_norm", trace),
                          ("train_svd_squared_error", trace - float(np.trace(ordinary.T @ gram @ ordinary))),
                          ("train_calibrated_squared_error", trace - energy)):
        assert math.isclose(cal[key], observed, rel_tol=1e-9)
    weight = model.convs[0].lin.weight.detach().T.numpy().astype(np.float64)
    left, right = (factor.numpy() for factor in fit["first_factors"])
    assert left.dtype == right.dtype == np.float32
    np.testing.assert_allclose(left, (weight @ basis).astype(np.float32), rtol=1e-6, atol=1e-8)
    np.testing.assert_array_equal(right, basis.T.astype(np.float32))

    exact = result["exact"]
    assert set(exact) == {"HWA/HWA", "AHW/HWA", "HWA/AHW", "AHW/AHW"}
    exact_times = {}
    for name, row in exact.items():
        check = row["equivalence"]
        if check["verified"]:
            timing = row["timing"]
            assert timing["median_seconds"] == statistics.median(timing["seconds"])
            exact_times[name] = timing["median_seconds"]
        else:
            assert row["timing"] is None
    baseline = min(exact_times, key=exact_times.get)
    selection = read(run / "selection.json")
    assert selection == result["selection"] and selection["exact_baseline"] == baseline
    validation_snapshot = {key: result[key] for key in read(run / "validation.json")}
    assert validation_snapshot == read(run / "validation.json")
    rows = result["rows"]
    assert set(rows) == {"dense", "svd-64-32", "svd-32-32", "svd-32-16", "svd-16-32", "activation-32-32"}
    pair = ["svd-32-32", "activation-32-32"]
    assert len(result["paired_timings"]) == 10
    for i, block in enumerate(result["paired_timings"]):
        assert block["order"] == (pair if i % 2 == 0 else pair[::-1])
        assert set(block["seconds"]) == set(pair)

    val_counts = {}
    with np.load(run / "correctness.npz", allow_pickle=False) as masks:
        assert set(masks.files) == ({f"valid_{name}" for name in rows} |
                                   {f"test_{name}" for name in result["locked_test"]})
        for prefix, cases, split in (("valid", {name: row["validation"] for name, row in rows.items()}, "valid"),
                                     ("test", result["locked_test"], "test")):
            for name, score in cases.items():
                flags = masks[f"{prefix}_{name}"]
                assert flags.dtype == np.bool_ and flags.shape == (provenance["split_counts"][split],)
                assert score["correct"] == np.count_nonzero(flags) and score["count"] == len(flags)
                assert score["accuracy"] == score["correct"] / score["count"]
                if prefix == "valid":
                    val_counts[name] = int(np.count_nonzero(flags))
        before, after = (masks[f"valid_{name}"] for name in pair)
        switches = dict(wrong_to_correct=int((~before & after).sum()), correct_to_wrong=int((before & ~after).sum()))

    csv_rows = []
    eligible = []
    val_size = provenance["split_counts"]["valid"]
    dense_time = exact_times[baseline]
    assert rows["dense"]["timing"] == exact[baseline]["timing"]
    for name, row in rows.items():
        timing = row["timing"]
        seconds = timing["seconds"]
        if name in pair:
            assert seconds == [block["seconds"][name] for block in result["paired_timings"]]
        assert min(seconds) > 0 and timing["median_seconds"] == statistics.median(seconds)
        assert timing["stdev_seconds"] == statistics.stdev(seconds)
        loss = 100 * (val_counts["dense"] - val_counts[name]) / val_size
        assert loss == row["validation_loss_pp"]
        assert row["speedup"] == dense_time / timing["median_seconds"]
        if name != "dense" and 200 * (val_counts["dense"] - val_counts[name]) <= val_size:
            eligible.append(name)
        csv_rows.append(dict(model=name, aggregation_1=row["aggregated_widths"][0],
                             aggregation_2=row["aggregated_widths"][1], **row["validation"],
                             validation_loss_pp=loss, repeats=len(seconds), median_ms=1000 * timing["median_seconds"],
                             sd_ms=1000 * timing["stdev_seconds"], min_ms=1000 * min(seconds), max_ms=1000 * max(seconds),
                             speedup=row["speedup"], peak_gpu_gib=timing["peak_allocated_bytes"] / 2**30))

    times = {name: row["timing"]["seconds"] for name, row in rows.items()}
    candidate = None
    tied = []
    if eligible:
        fastest = min(eligible, key=lambda name: statistics.median(times[name]))
        for name in eligible:
            overlap = max(min(times[name]), min(times[fastest])) <= min(max(times[name]), max(times[fastest]))
            if overlap or statistics.median(times[name]) <= statistics.median(times[fastest]) * 1.03:
                tied.append(name)
        candidate = sorted(tied, key=lambda name: (-val_counts[name], statistics.median(times[name]), name))[0]
    assert candidate == selection["candidate"] and eligible == selection["eligible"] and tied == selection["latency_ties"]
    test_models = ["dense"] + ([candidate] if candidate else [])
    assert list(result["locked_test"]) == selection["test_models"] == test_models
    assert all(selection[key] == provenance[key] for key in ("checkpoint_sha256", "tensor_sha256", "split_sha256"))

    with (output / "runs.csv").open("x", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=csv_rows[0].keys(), lineterminator="\n")
        writer.writeheader()
        writer.writerows(csv_rows)
    deltas = [1000 * (block["seconds"][pair[1]] - block["seconds"][pair[0]]) for block in result["paired_timings"]]
    return dict(job=job, checkpoint_sha256=sha(checkpoint), archive_sha256=sha(collected / "run.tar.gz"),
                source_commit=(raw / "source-commit.txt").read_text().strip(), strict_reload=True,
                parameters=sum(p.numel() for p in model.parameters()), training_history_sha256=sha(run / "dense/history.json"),
                checked_validation_counts=val_counts, verified_candidate=candidate,
                calibration_switches=switches, median_paired_latency_difference_ms=statistics.median(deltas))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("collected", type=Path)
    parser.add_argument("week_two", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    evidence = verify(args.collected, read(args.week_two), args.output)
    write(args.output / "VERIFICATION.json", evidence)
