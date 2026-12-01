"""Verify collected Products week-two evidence without graph loading or inference."""

import argparse
import csv
import json
import math
from pathlib import Path
import statistics

import numpy as np
import torch

from gnn_pruning.experiments.flickr_dense import sha, tensors_hash, write


def verify(collected, checkpoint, week_one, out):
    """Check locked inputs, eigenspace and counts, then derive the report tables."""
    raw = collected / "verified"
    job = (raw / "submission/ACCEPTED").read_text().strip()
    run = raw / f"run.{job}"
    result = json.loads((run / "result.json").read_text())
    lock = json.loads((run / "test-lock.json").read_text())
    expected_test = ["dense", "svd-64-32"]
    assert (collected / "lsf-final.txt").read_text().splitlines()[0] == "state=DONE"
    assert (raw / "submission/bsub.out").read_text().strip() == f"Job <{job}> is submitted to queue <normal>."
    assert result["job"] == job and result["status"] == "PASS"
    assert result["host"] == (raw / "host.txt").read_text().strip() and "P100" in result["device"]
    assert result["source_manifest_sha256"] == sha(raw / "source.sha256")
    assert result["nodes"] == week_one["nodes"] and result["adjacency_nnz"] == week_one["adjacency_nnz"]
    assert result["split_counts"] == week_one["split_counts"]
    for key in ("checkpoint_sha256", "split_sha256", "tensor_sha256"):
        assert result[key] == lock[key] == week_one[key]
    assert lock["test_models"] == expected_test == list(result["locked_test"])
    assert lock["svd_ranks"] == [64, 32]
    assert lock["svd_factors_sha256"] == result["rows"]["svd-64-32"]["factors_sha256"]
    assert sha(checkpoint) == result["checkpoint_sha256"]
    state = torch.load(checkpoint, weights_only=True, map_location="cpu")["state"]
    assert tensors_hash(state) == result["tensor_sha256"]

    calibration = result["calibration"]
    fit = torch.load(run / "calibration.pt", weights_only=True, map_location="cpu")
    gram, basis, ordinary = (fit[key].numpy() for key in ("covariance", "basis", "ordinary_basis"))
    assert calibration["count"] == result["split_counts"]["train"]
    assert calibration["basis_sha256"] == tensors_hash({"basis": fit["basis"]})
    assert calibration["split"] == "train" and calibration["label_free"] and not calibration["centered"]
    assert calibration["split_sha256"] == result["split_sha256"]
    np.testing.assert_allclose(basis.T @ basis, np.eye(32), rtol=0, atol=1e-10)
    np.testing.assert_allclose(gram, gram.T, atol=1e-8, rtol=1e-12)
    values = np.linalg.eigvalsh(gram)
    np.testing.assert_allclose(values, fit["eigenvalues"].numpy(), atol=1e-8, rtol=1e-10)
    trace = float(np.trace(gram))
    energy = float(np.trace(basis.T @ gram @ basis))
    assert math.isclose(energy, float(values[-32:].sum()), rel_tol=1e-12)
    for recorded, calculated in [
        ("train_teacher_squared_norm", trace),
        ("train_svd_squared_error", trace - float(np.trace(ordinary.T @ gram @ ordinary))),
        ("train_calibrated_squared_error", trace - energy),
    ]:
        assert math.isclose(calibration[recorded], calculated, rel_tol=1e-9)
    assert calibration["train_calibrated_squared_error"] <= calibration["train_svd_squared_error"]
    weight = state["layers.0.neighbor_branch.projection.weight"].T.numpy().astype(np.float64)
    left, right = (factor.numpy() for factor in fit["first_factors"])
    assert left.dtype == right.dtype == np.float32
    np.testing.assert_allclose(left, (weight @ basis).astype(np.float32), rtol=1e-6, atol=1e-8)
    np.testing.assert_array_equal(right, basis.T.astype(np.float32))

    refs = {row["id"]: row for row in week_one["rows"]}
    controls = {"dense": "HWA/HWA", "svd-64-32": "svd-64-32", "svd-32-32": "svd-32-32"}
    pair = ["svd-32-32", "activation-32-32"]
    assert len(result["paired_timings"]) >= 10
    for i, block in enumerate(result["paired_timings"]):
        assert block["order"] == (pair if i % 2 == 0 else pair[::-1])
        assert set(block["seconds"]) == set(pair)

    with np.load(run / "correctness.npz", allow_pickle=False) as masks:
        assert set(masks.files) == ({f"valid_{name}" for name in result["rows"]} |
                                    {f"test_{name}" for name in expected_test})
        for prefix, rows, split in (("valid", {name: row["validation"] for name, row in result["rows"].items()}, "valid"),
                                    ("test", result["locked_test"], "test")):
            for name, stats in rows.items():
                flags = masks[f"{prefix}_{name}"]
                assert flags.dtype == np.bool_ and flags.shape == (result["split_counts"][split],)
                assert stats["correct"] == np.count_nonzero(flags) and stats["count"] == len(flags)
                assert stats["accuracy"] == stats["correct"] / stats["count"]
        before, after = (masks[f"valid_{name}"] for name in pair)
        switches = dict(wrong_to_correct=int((~before & after).sum()), correct_to_wrong=int((before & ~after).sum()))
        assert switches == result["validation_switches"]
        test_dense, test_svd = (masks[f"test_{name}"] for name in expected_test)
        test_switches = dict(wrong_to_correct=int((~test_dense & test_svd).sum()),
                            correct_to_wrong=int((test_dense & ~test_svd).sum()))

    csv_rows = []
    baseline = result["rows"]["dense"]
    for name, row in result["rows"].items():
        timing = row["timing"]
        seconds = timing["seconds"]
        if name in controls:
            reference = refs[controls[name]]["validation"]
            assert all(row["validation"][key] == value for key, value in reference.items())
        if name in pair:
            assert seconds == [block["seconds"][name] for block in result["paired_timings"]]
        assert timing["median_seconds"] == statistics.median(seconds)
        assert timing["stdev_seconds"] == statistics.stdev(seconds)
        reconstruction = calibration["validation_reconstruction"].get(name, {})
        if reconstruction:
            assert math.isclose(reconstruction["relative_error"],
                                math.sqrt(reconstruction["squared_error"] / reconstruction["teacher_squared_norm"]))
        assert timing["peak_allocated_bytes"] > 0 and min(seconds) > 0
        csv_rows.append(dict(model=name, aggregate_layer_1=row["aggregated_widths"][0],
                             aggregate_layer_2=row["aggregated_widths"][1], **row["validation"],
                             dense_gap_pp=100 * (baseline["validation"]["accuracy"] - row["validation"]["accuracy"]),
                             repeats=len(seconds), median_ms=1000 * timing["median_seconds"],
                             sd_ms=1000 * timing["stdev_seconds"], min_ms=1000 * min(seconds), max_ms=1000 * max(seconds),
                             speedup=baseline["timing"]["median_seconds"] / timing["median_seconds"],
                             peak_gpu_gib=timing["peak_allocated_bytes"] / 2**30,
                             validation_first_branch_relative_error=reconstruction.get("relative_error"),
                             week1_median_ms=1000 * refs[controls[name]]["timing"]["median_seconds"] if name in controls else None))

    with (out / "runs.csv").open("x", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=csv_rows[0].keys(), lineterminator="\n")
        writer.writeheader()
        writer.writerows(csv_rows)
    deltas = [1000 * (block["seconds"][pair[1]] - block["seconds"][pair[0]]) for block in result["paired_timings"]]
    return dict(job=job, checkpoint_sha256=sha(checkpoint), archive_sha256=sha(collected / "run.tar.gz"),
                source_commit=(raw / "source-commit.txt").read_text().strip(),
                mask_counts_verified=True, eigenspace_and_factor_orientation_verified=True,
                validation_switches=switches, locked_test_switches=test_switches,
                paired_latency_difference_ms=deltas, median_paired_latency_difference_ms=statistics.median(deltas))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("collected", type=Path)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("week_one", type=Path)
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    evidence = verify(args.collected, args.checkpoint, json.loads(args.week_one.read_text()), args.out)
    write(args.out / "VERIFICATION.json", evidence)
