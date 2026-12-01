"""Verify the frozen Products one-hop campaign without full-graph inference."""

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


CONDITIONS = ("supervised", "distilled")


def read(path):
    """Read an immutable JSON artifact."""
    return json.loads(path.read_text())


def verify_stats(stats, flags, expected_count):
    """Independently recompute accuracy and macro-F1 from compact raw evidence."""
    matrix = np.asarray(stats["confusion"])
    correct = int(np.trace(matrix))
    support = matrix.sum(0) + matrix.sum(1)
    occupied = support > 0
    f1 = np.mean(2 * matrix.diagonal()[occupied] / support[occupied])
    assert flags.dtype == np.bool_ and flags.shape == (expected_count,)
    assert matrix.shape == (47, 47) and matrix.min() >= 0 and matrix.sum() == expected_count
    assert correct == np.count_nonzero(flags) == stats["correct"] and stats["count"] == expected_count
    assert stats["accuracy"] == correct / expected_count and math.isclose(stats["macro_f1"], f1)


def verify_timing(timing, repeats):
    """Check summaries against recorded passes."""
    seconds = timing["seconds"]
    assert len(seconds) == repeats and min(seconds) > 0
    assert timing["median_seconds"] == statistics.median(seconds)
    assert timing["stdev_seconds"] == statistics.stdev(seconds)
    assert timing["peak_allocated_bytes"] > 0


def near(first, second, threshold):
    """Independent application of the protocol's range/median rule."""
    overlap = max(min(first), min(second)) <= min(max(first), max(second))
    return overlap or abs(statistics.median(first) / statistics.median(second) - 1) <= threshold


def verify(collected, teacher_file, prior, out):
    """Audit artifacts, pair identities, quality, timing, and validation-locked test scope."""
    raw = collected / "verified"
    job = (raw / "submission/ACCEPTED").read_text().strip()
    run = raw / f"run.{job}"
    result = read(run / "result.json")
    cfg = result["config"]
    counts = result["split_counts"]
    assert result["status"] == "PASS" and result["job"] == job
    assert (collected / "lsf-final.txt").read_text().splitlines()[0] == "state=DONE"
    assert (raw / "submission/bsub.out").read_text().strip() == f"Job <{job}> is submitted to queue <normal>."
    assert result["source_manifest_sha256"] == sha(raw / "source.sha256")
    assert result["gpu"] == prior["device"] and result["host"] == prior["host"]
    assert counts == prior["split_counts"] and result["adjacency_nnz"] == prior["adjacency_nnz"]
    assert cfg["split_sha256"] == prior["split_sha256"]
    assert sha(teacher_file) == cfg["teacher_checkpoint_sha256"] == prior["checkpoint_sha256"]
    teacher, teacher_payload = reload_model(teacher_file, torch.device("cpu"))
    assert teacher_payload["update"] == 1600
    assert tensors_hash(teacher.state_dict()) == cfg["teacher_tensor_sha256"] == prior["tensor_sha256"]
    assert cfg["alpha"] == .5 and cfg["temperature"] == 2 and cfg["minimum_correct"] == 35997
    assert cfg["seeds"] == [101, 202, 303] and cfg["dense"]["updates"] == 1600

    targets = torch.load(run / "teacher-train-targets.pt", weights_only=True, map_location="cpu")
    assert set(targets) == {"ids", "probabilities"}
    metadata = result["targets"]
    assert metadata == read(run / "target-metadata.json") and metadata["train_only"]
    ids, soft = targets["ids"], targets["probabilities"]
    assert ids.dtype == torch.long and ids.shape == (counts["train"],)
    assert soft.dtype == torch.float32 and soft.shape == (counts["train"], 47)
    assert bool(torch.isfinite(soft).all() and (soft >= 0).all())
    torch.testing.assert_close(soft.sum(1), torch.ones(len(soft)), atol=3e-7, rtol=3e-7)
    assert tensors_hash({"train": ids}) == metadata["train_ids_sha256"] == cfg["train_ids_sha256"]
    assert tensors_hash(targets) == metadata["targets_tensor_sha256"]

    selection = read(run / "selection.json")
    runs, controls = result["runs"], result["controls"]
    assert selection == result["selection"] and controls == read(run / "controls.json")
    assert list(runs) == [str(seed) for seed in cfg["seeds"]]
    contrasts, histories, rows = {}, {}, []
    group_checks = {name: [] for name in CONDITIONS}
    with np.load(run / "correctness.npz", allow_pickle=False) as masks:
        expected = {"valid_dense", "valid_svd"} | {f"valid_{seed}_{name}" for seed in runs for name in CONDITIONS}
        assert set(masks.files) == expected | {f"test_{seed}" for seed in result["test"]}
        for name, old in (("dense", "dense"), ("svd", "svd-64-32")):
            row = controls[name]
            verify_stats(row["validation"], masks["valid_" + name], counts["valid"])
            assert row["validation"]["correct"] == prior["rows"][old]["validation"]["correct"]
            verify_timing(row["timing"], cfg["repeats"])

        for seed, pair in runs.items():
            initial_pair = read(run / f"pair.{seed}.json")
            assert set(initial_pair) == set(pair) == set(CONDITIONS)
            for name, initial in initial_pair.items():
                assert all(pair[name][key] == value for key, value in initial.items())
            for key in ("initialization_sha256", "initial_prediction_sha256", "batch_schedule_sha256", "final_rng_sha256"):
                assert pair["supervised"][key] == pair["distilled"][key]
            a, b = (masks[f"valid_{seed}_{name}"] for name in CONDITIONS)
            contrasts[seed] = dict(corrected=int((~a & b).sum()), newly_wrong=int((a & ~b).sum()),
                                   delta_accuracy_pp=100 * (int(b.sum()) - int(a.sum())) / len(a))
            histories[seed] = {}
            for name in CONDITIONS:
                row = pair[name]
                key = f"{seed}_{name}"
                path = run / seed / name
                assert sha(path / "best.pt") == row["checkpoint_sha256"]
                student, payload = reload_model(path / "best.pt", torch.device("cpu"))
                assert payload["architecture"]["name"] == "graphsage_zhou_onehop"
                assert sum(p.numel() for p in student.parameters()) == row["parameters"] == 38447
                assert tensors_hash(student.state_dict()) == row["tensor_sha256"]
                resume = torch.load(path / "resume.pt", weights_only=True, map_location="cpu")
                assert tensors_hash({"cpu": resume["rng"], "cuda": resume["cuda_rng"]}) == row["final_rng_sha256"]
                history = read(path / "history.json")
                histories[seed][name] = history
                assert [h["update"] for h in history] == cfg["dense"]["evaluate"]
                best = max(history, key=lambda h: h["validation"]["correct"])
                assert best["update"] == payload["update"] == row["checkpoint_update"]
                assert all(row["validation"][field] == value for field, value in best["validation"].items())
                assert payload["validation"] == best["validation"]
                late_gain = 100 * (best["validation"]["accuracy"] -
                                   max(h["validation"]["accuracy"] for h in history[:-1]))
                assert row["still_improving"] == (late_gain > cfg["late_gain_flag_pp"])
                stats = row["validation"]
                verify_stats(stats, masks["valid_" + key], counts["valid"])
                assert row["passes_tolerance"] == (stats["correct"] >= cfg["minimum_correct"])
                initial, timing = row["initial_timing"], row["timing"]
                verify_timing(initial, cfg["repeats"])
                control = controls["svd"]["timing"]
                blocks = result["paired_timings"].get(key)
                assert bool(blocks) == near(initial["seconds"], control["seconds"], cfg["close_fraction"])
                reference = row["svd_timing_for_comparison"]
                if blocks:
                    for i, block in enumerate(blocks):
                        assert block["order"] == (["svd", "student"] if i % 2 == 0 else ["student", "svd"])
                    assert timing["seconds"] == [block["seconds"]["student"] for block in blocks]
                    assert reference["seconds"] == [block["seconds"]["svd"] for block in blocks]
                    verify_timing(reference, cfg["paired_repeats"])
                else:
                    assert timing == initial and reference == control
                verify_timing(timing, cfg["paired_repeats"] if blocks else cfg["repeats"])
                median = timing["median_seconds"]
                assert row["speedup_vs_svd"] == reference["median_seconds"] / median
                assert row["speedup_vs_dense"] == controls["dense"]["timing"]["median_seconds"] / median
                assert row["faster_than_svd"] == (median < reference["median_seconds"]
                    and not near(timing["seconds"], reference["seconds"], cfg["close_fraction"]))
                group_checks[name].append(row)
                rows.append(dict(seed=seed, condition=name, checkpoint_update=row["checkpoint_update"],
                                 correct=stats["correct"], accuracy=stats["accuracy"], macro_f1=stats["macro_f1"],
                                 passes_tolerance=row["passes_tolerance"], median_ms=1000 * median,
                                 sd_ms=1000 * timing["stdev_seconds"], min_ms=1000 * min(timing["seconds"]),
                                 max_ms=1000 * max(timing["seconds"]), peak_gpu_gib=timing["peak_allocated_bytes"] / 2**30,
                                 speedup_vs_dense=row["speedup_vs_dense"], speedup_vs_svd=row["speedup_vs_svd"],
                                 faster_than_svd=row["faster_than_svd"], train_seconds=row["total_training_seconds"],
                                 late_gain_pp=late_gain, checkpoint_sha256=row["checkpoint_sha256"]))

        assert contrasts == result["contrasts"]
        groups = result["groups"]
        for name, group in group_checks.items():
            observed = groups[name]
            assert observed["total_correct"] == sum(row["validation"]["correct"] for row in group)
            for metric in ("accuracy", "macro_f1"):
                assert observed["mean_" + metric] == statistics.mean(row["validation"][metric] for row in group)
            for metric in ("speedup_vs_svd", "speedup_vs_dense"):
                assert observed["median_" + metric] == statistics.median(row[metric] for row in group)
            assert observed["seeds_passed"] == sum(row["passes_tolerance"] for row in group)
            assert observed["faster_than_svd_seeds"] == sum(row["faster_than_svd"] for row in group)
            medians = [row["timing"]["median_seconds"] for row in group]
            assert observed["timing"] == dict(seconds=medians, median_seconds=statistics.median(medians))

        threshold = len(runs) * cfg["dense_correct"] - (len(runs) * counts["valid"]) // 200
        assert threshold == selection["minimum_total_correct"] == 107990
        eligible = [name for name in CONDITIONS if groups[name]["total_correct"] >= threshold]
        order = sorted(eligible, key=lambda name: groups[name]["timing"]["median_seconds"])
        tied = [name for name in eligible if near(groups[name]["timing"]["seconds"],
                                                 groups[order[0]]["timing"]["seconds"], cfg["close_fraction"])]
        winner = min(tied, key=lambda name: (-groups[name]["total_correct"], groups[name]["timing"]["median_seconds"], name)) if tied else None
        assert eligible == selection["eligible"] and tied == selection["latency_ties"] and winner == selection["selected"]
        assert selection["test_seeds"] == (cfg["seeds"] if winner else [])
        assert list(result["test"]) == [str(seed) for seed in selection["test_seeds"]]
        for seed, stats in result["test"].items():
            verify_stats(stats, masks[f"test_{seed}"], counts["test"])
            assert selection["checkpoint_sha256"][seed] == runs[seed][winner]["checkpoint_sha256"]

    with (out / "runs.csv").open("x", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0].keys(), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    write(out / "TRAINING.json", histories)
    return dict(job=job, archive_sha256=sha(collected / "run.tar.gz"),
                source_commit=(raw / "source-commit.txt").read_text().strip(), strict_reloads=len(rows),
                verified_pairs=len(runs), verified_full_batch_schedule_match=True,
                verified_macro_f1_from_confusion=True, teacher_targets_sha256=metadata["targets_tensor_sha256"],
                contrasts=contrasts, selected_for_test=winner, test_checkpoint_count=len(result["test"]))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("collected", type=Path)
    parser.add_argument("teacher", type=Path)
    parser.add_argument("week_two", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    evidence = verify(args.collected, args.teacher, read(args.week_two), args.output)
    write(args.output / "VERIFICATION.json", evidence)
