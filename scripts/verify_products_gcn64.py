"""Verify follow-up GCN evidence against the week-three GCN and frozen rule."""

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


PAIR = ("svd-64-32", "activation-64-32")
DIAGNOSTICS = ("activation-64-exact", "exact-svd-32")


def read(path):
    """Load a frozen JSON receipt."""
    return json.loads(path.read_text())


def verify(collected, checkpoint, prior, out):
    """Check artifacts independently without the dataset or model inference."""
    raw = collected / "verified"
    job = (raw / "submission/ACCEPTED").read_text().strip()
    run = raw / f"run.{job}"
    result = read(run / "result.json")
    cfg = result["config"]
    rows = result["rows"]
    selection = read(run / "selection.json")
    assert result["status"] == "PASS" and result["job"] == job
    assert (collected / "lsf-final.txt").read_text().splitlines()[0] == "state=DONE"
    assert (raw / "submission/bsub.out").read_text().strip() == f"Job <{job}> is submitted to queue <normal>."
    assert result["source_manifest_sha256"] == sha(raw / "source.sha256")
    for key in ("host", "gpu", "torch", "cuda", "split_counts", "adjacency_nnz"):
        assert result[key] == prior["provenance"][key]
    for key in ("checkpoint_sha256", "tensor_sha256", "split_sha256", "graph_cache_sha256"):
        assert cfg[key] == prior["provenance"][key.replace("graph_cache", "cache")]
    assert cfg["orders"] == prior["selection"]["exact_baseline"].split("/")
    assert sha(checkpoint) == cfg["checkpoint_sha256"]
    model, payload = reload_model(checkpoint, torch.device("cpu"))
    assert payload["architecture"] == result["architecture"] == prior["provenance"]["architecture"]
    assert tensors_hash(model.state_dict()) == cfg["tensor_sha256"]
    assert payload["update"] == result["checkpoint_update"] == prior["provenance"]["selected_update"]

    cal = result["calibration"]
    fit = torch.load(run / "calibration.pt", weights_only=True, map_location="cpu")
    gram, basis, ordinary = (fit[key].numpy() for key in ("covariance", "basis", "ordinary_basis"))
    assert cal["count"] == result["split_counts"]["train"] and cal["label_free"] and not cal["centered"]
    assert cal["split"] == "train" and cal["split_sha256"] == cfg["split_sha256"]
    assert cal["basis_sha256"] == tensors_hash({"basis": fit["basis"]})
    np.testing.assert_allclose(basis.T @ basis, np.eye(64), atol=1e-10, rtol=0)
    np.testing.assert_allclose(gram, gram.T, atol=1e-8, rtol=1e-12)
    values = np.linalg.eigvalsh(gram)
    np.testing.assert_allclose(values, fit["eigenvalues"].numpy(), atol=1e-8, rtol=1e-10)
    norm = float(np.trace(gram))
    energy = float(np.trace(basis.T @ gram @ basis))
    assert math.isclose(energy, float(values[-64:].sum()), rel_tol=1e-12)
    weight = model.convs[0].lin.weight.detach().T.numpy().astype(np.float64)
    expected_svd = norm - float(np.trace(ordinary.T @ gram @ ordinary))
    assert math.isclose(cal["train_teacher_squared_norm"], norm, rel_tol=1e-9)
    assert math.isclose(cal["train_svd_squared_error"], expected_svd, rel_tol=1e-9)
    assert math.isclose(cal["train_calibrated_squared_error"], norm-energy, rel_tol=1e-9)
    factors = fit["factors"]
    for name in PAIR:
        assert cal["factor_hashes"][name] == [tensors_hash(dict(zip(("left", "right"), layer))) for layer in factors[name]]
        error = cal["validation_reconstruction"][name]
        assert math.isclose(error["relative_error"], math.sqrt(error["squared_error"] / error["teacher_squared_norm"]))
    assert all(torch.equal(a, b) for a, b in zip(factors[PAIR[0]][1], factors[PAIR[1]][1]))
    assert cal["second_layer_exact_equal"] is True
    left, right = (a.numpy() for a in factors[PAIR[1]][0])
    assert left.dtype == right.dtype == np.float32
    np.testing.assert_allclose(left, (weight @ basis).astype(np.float32), rtol=1e-6, atol=1e-8)
    np.testing.assert_array_equal(right, basis.T.astype(np.float32))

    dense = rows["dense"]["validation"]
    ordinary_stats = rows[PAIR[0]]["validation"]
    assert dense == prior["rows"]["dense"]["validation"]
    assert ordinary_stats == prior["rows"][PAIR[0]]["validation"]
    correct = rows[PAIR[1]]["validation"]["correct"]
    threshold = dense["correct"] - dense["count"] // 200
    passed = correct >= threshold
    assert threshold == 35633 and selection["minimum_correct"] == threshold
    assert selection == result["selection"] and passed == selection["passed"]
    assert selection["correct"] == correct and selection["net_recovered"] == correct - ordinary_stats["correct"]
    assert selection["calibrated_factor_hashes"] == cal["factor_hashes"][PAIR[1]]
    assert all(selection[key] == cfg[key] for key in ("checkpoint_sha256", "tensor_sha256", "split_sha256", "orders", "ranks"))
    assert list(result["test"]) == selection["test_models"] == (["dense", PAIR[1]] if passed else [])
    assert list(rows)[3:] == selection["diagnostics"] == ([] if passed else list(DIAGNOSTICS))

    with np.load(run / "correctness.npz", allow_pickle=False) as masks:
        assert set(masks.files) == ({f"valid_{name}" for name in rows} | {f"test_{name}" for name in result["test"]})
        for prefix, cases, split in (("valid", {name: row["validation"] for name, row in rows.items()}, "valid"),
                                     ("test", result["test"], "test")):
            for name, stats in cases.items():
                flags = masks[f"{prefix}_{name}"]
                assert flags.dtype == np.bool_ and flags.shape == (result["split_counts"][split],)
                assert stats["correct"] == np.count_nonzero(flags) and stats["count"] == len(flags)
                assert stats["accuracy"] == stats["correct"] / stats["count"]
        before, after = (masks[f"valid_{name}"] for name in PAIR)
        switches = dict(wrong_to_correct=int((~before & after).sum()), correct_to_wrong=int((before & ~after).sum()))
        assert switches == result["switches"]
        assert switches["wrong_to_correct"] - switches["correct_to_wrong"] == selection["net_recovered"]

    pairs = result["paired_timings"]
    assert len(pairs) == 10
    for i, block in enumerate(pairs):
        assert block["order"] == list(PAIR if i % 2 == 0 else PAIR[::-1])
        assert set(block["seconds"]) == set(PAIR)
    table = []
    for name, row in rows.items():
        timing = row["timing"]
        seconds = timing["seconds"]
        if name in PAIR:
            assert seconds == [block["seconds"][name] for block in pairs]
        assert len(seconds) == (10 if name in PAIR else cfg["repeats"])
        assert min(seconds) > 0 and timing["median_seconds"] == statistics.median(seconds)
        assert timing["stdev_seconds"] == statistics.stdev(seconds)
        loss = 100 * (dense["correct"] - row["validation"]["correct"]) / dense["count"]
        assert math.isclose(loss, row["validation_loss_pp"])
        assert row["speedup"] == rows["dense"]["timing"]["median_seconds"] / timing["median_seconds"]
        table.append(dict(model=name, aggregation_1=row["widths"][0], aggregation_2=row["widths"][1],
                          **row["validation"], validation_loss_pp=loss,
                          eligible=row["validation"]["correct"] >= threshold,
                          median_ms=1000 * timing["median_seconds"], sd_ms=1000 * timing["stdev_seconds"],
                          min_ms=1000 * min(seconds), max_ms=1000 * max(seconds), speedup=row["speedup"],
                          peak_gpu_gib=timing["peak_allocated_bytes"] / 2**30))
    with (out / "runs.csv").open("x", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=table[0].keys(), lineterminator="\n")
        writer.writeheader()
        writer.writerows(table)
    deltas = [1000 * (block["seconds"][PAIR[1]] - block["seconds"][PAIR[0]]) for block in pairs]
    return dict(job=job, checkpoint_sha256=sha(checkpoint), archive_sha256=sha(collected / "run.tar.gz"),
                source_commit=(raw / "source-commit.txt").read_text().strip(), strict_reload=True,
                second_layer_exact_equal=True, minimum_correct=threshold, candidate_passed=passed,
                net_recovered=selection["net_recovered"], switches=switches,
                median_paired_latency_difference_ms=statistics.median(deltas))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("collected", type=Path)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("week_three", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    evidence = verify(args.collected, args.checkpoint, read(args.week_three), args.output)
    write(args.output / "VERIFICATION.json", evidence)
