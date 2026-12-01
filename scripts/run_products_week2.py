"""Check the locked SVD test result and calibrate one first-layer rank-32 basis."""

import argparse
import os
from pathlib import Path
import platform
import resource
import statistics
import subprocess
import time

import numpy as np
import pandas as pd
import torch

from gnn_pruning.config import load_yaml
from gnn_pruning.experiments.flickr_dense import sha, tensors_hash, write
from gnn_pruning.experiments.products_activation_basis import (
    activation_factors, calibration_basis, projection_errors, teacher_signal,
)
from gnn_pruning.experiments.products_operator_order import OperatorPath, decompose, factors_for
from gnn_pruning.experiments.products_series import Graph, reload_model
from run_products_inference import load_products, mean_adjacency, ogb, torch_geometric


PAIR = ("svd-32-32", "activation-32-32")


def timing_summary(seconds, peak_bytes):
    """Use the same timing summary as the resident-graph benchmark."""
    return dict(seconds=seconds, median_seconds=statistics.median(seconds),
                stdev_seconds=statistics.stdev(seconds), peak_allocated_bytes=peak_bytes)


def paired_timing(graph, models, cfg, names=PAIR):
    """Alternate the first position and measure each variant's allocated GPU peak."""
    seconds = {name: [] for name in names}
    peaks = {name: 0 for name in names}
    pairs = []
    for i in range(-cfg["warmup"], cfg["paired_repeats"]):
        order = names if i % 2 == 0 else names[::-1]
        pair = dict(order=list(order), seconds={})
        for name in order:
            graph.sync()
            torch.cuda.reset_peak_memory_stats(graph.device)
            start = time.perf_counter()
            models[name](graph.x, graph.adj)
            graph.sync()
            elapsed = time.perf_counter() - start
            if i >= 0:
                seconds[name].append(elapsed)
                peaks[name] = max(peaks[name], torch.cuda.max_memory_allocated(graph.device))
                pair["seconds"][name] = elapsed
        if i >= 0:
            pairs.append(pair)
    return {name: timing_summary(seconds[name], peaks[name]) for name in names}, pairs


def score(graph, model, ids, truth):
    """Run a separate forward and return a correctness vector in official split order."""
    logits = model(graph.x, graph.adj)
    if logits.shape != (len(graph.x), 47) or not bool(torch.isfinite(logits.amin()) & torch.isfinite(logits.amax())):
        raise ValueError("Invalid Products full-graph logits")
    predicted = logits.argmax(1)[ids].cpu()
    correct = predicted.eq(truth)
    confusion = torch.bincount(47 * truth + predicted, minlength=47**2).reshape(47, 47)
    support = confusion.sum(0) + confusion.sum(1)
    macro_f1 = float((2 * confusion.diag().double() / support.clamp_min(1))[support > 0].mean())
    return dict(correct=int(correct.sum()), count=len(correct), accuracy=int(correct.sum())/len(correct),
                macro_f1=macro_f1), correct.numpy()


def fit_first_branch(graph, model, spectra, factors, cfg, out):
    """Use train rows only for fitting and check the first branch on validation."""
    weight = model.layers[0].neighbor_branch.projection.weight.T
    train_ids, valid_ids = graph.splits["train"], graph.splits["valid"]
    chunk = cfg["calibration_chunk"]
    graph.sync()
    torch.cuda.reset_peak_memory_stats(graph.device)
    gpu_before = torch.cuda.memory_allocated(graph.device)
    rss_before = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    started = time.perf_counter()
    teacher = teacher_signal(graph.x, graph.adj, weight)
    covariance, eigenvalues, basis = calibration_basis(teacher, train_ids, 32, chunk)
    calibrated = activation_factors(weight, basis)
    graph.sync()
    fit_seconds = time.perf_counter() - started
    fit_peak = torch.cuda.max_memory_allocated(graph.device)
    rss_after = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss

    ordinary = spectra[0][2][:32].T.contiguous()
    energy, svd_error, fit_error = projection_errors(teacher, train_ids, (ordinary, basis), chunk)
    tolerance = cfg["calibration_error_relative_tolerance"] * energy
    if not 0 <= fit_error <= svd_error + tolerance or energy <= 0:
        raise ValueError("Activation subspace failed the training reconstruction gate")
    orthogonality = float((basis.T @ basis - torch.eye(32, dtype=torch.float64)).abs().max())
    eigen_residual = float((covariance @ basis - basis * eigenvalues[-32:].flip(0)).norm() / covariance.norm())
    if max(orthogonality, eigen_residual) > 1e-10:
        raise ValueError("Unverified calibration eigenspace")

    validation = {}
    for name, (left, right) in zip(PAIR, (factors[0], calibrated)):
        aggregated = teacher_signal(graph.x, graph.adj, left)
        energy_and_error = torch.zeros(2, dtype=torch.float64, device=graph.device)
        for indices in valid_ids.split(chunk):
            dense = teacher[indices].double()
            approx = (aggregated[indices] @ right).double()
            energy_and_error[0] += dense.square().sum()
            energy_and_error[1] += (dense - approx).square().sum()
        total, error = energy_and_error.tolist()
        validation[name] = dict(teacher_squared_norm=total, squared_error=error, relative_error=(error/total)**.5)
        del aggregated
    torch.save(dict(covariance=covariance, eigenvalues=eigenvalues, basis=basis, ordinary_basis=ordinary,
                    first_factors=[a.cpu() for a in calibrated]), out / "calibration.pt")
    metadata = dict(count=len(train_ids), split="train", train_indices_sha256=tensors_hash({"train": train_ids}),
                    split_sha256=cfg["split_sha256"], label_free=True, centered=False, teacher_dtype=str(teacher.dtype),
                    covariance_dtype=str(covariance.dtype), wall_seconds=fit_seconds,
                    gpu_allocated_baseline_bytes=gpu_before, gpu_peak_allocated_bytes=fit_peak,
                    process_rss_highwater_before_kib=rss_before, process_rss_highwater_after_kib=rss_after,
                    train_teacher_squared_norm=energy, train_svd_squared_error=svd_error,
                    train_calibrated_squared_error=fit_error, training_gate_tolerance=tolerance,
                    basis_max_abs_orthogonality_error=orthogonality, relative_eigen_residual=eigen_residual,
                    basis_sha256=tensors_hash({"basis": basis}), validation_reconstruction=validation)
    return (calibrated, factors[1]), metadata


@torch.inference_mode()
def measure(root, checkpoint, cfg, out):
    """Benchmark all variants before computing the two locked test scores."""
    assert cfg["locked_test"] == ["dense", "svd-64-32"]
    assert cfg["paired_repeats"] >= 10 and sha(checkpoint) == cfg["checkpoint_sha256"]
    device = torch.device("cuda", 0)
    assert torch.cuda.device_count() == 1 and "P100" in torch.cuda.get_device_name(device)
    assert (root / "ogbn_products/processed/geometric_data_processed.pt").is_file()
    started = time.perf_counter()
    data, counts = load_products(root, sample=False)
    y = data.y.reshape(-1)
    splits = {key: torch.from_numpy(pd.read_csv(root / "ogbn_products/split/sales_ranking" / (key + ".csv.gz"),
                                               header=None).to_numpy().ravel()) for key in counts}
    assert tensors_hash(splits) == cfg["split_sha256"]
    assert counts == {"train": cfg["calibration_count"], "valid": cfg["validation_count"], "test": cfg["test_count"]}
    adj = mean_adjacency(data)
    assert adj._nnz() == 123718152 and data.x.dtype == adj.dtype == torch.float32
    graph = Graph(data.x, adj, y, splits, device)
    del adj, data
    model, payload = reload_model(checkpoint, device)
    assert model.branch_widths == ((128, 128), (128, 128)) and payload["update"] == 1600
    assert tensors_hash(model.state_dict()) == cfg["tensor_sha256"]
    graph.sync()
    setup_seconds = time.perf_counter() - started

    started = time.perf_counter()
    spectra = decompose(model)
    svd = {"svd-64-32": factors_for(spectra, (64, 32), device, torch.float32),
           PAIR[0]: factors_for(spectra, (32, 32), device, torch.float32)}
    graph.sync()
    svd_seconds = time.perf_counter() - started
    factor_hash = lambda factors: tensors_hash({f"{layer}.{side}": tensor
                                                for layer, pair in enumerate(factors)
                                                for side, tensor in zip(("left", "right"), pair)})
    lock = dict(checkpoint_sha256=cfg["checkpoint_sha256"], tensor_sha256=cfg["tensor_sha256"],
                split_sha256=cfg["split_sha256"], test_models=cfg["locked_test"],
                svd_ranks=[64, 32], svd_factors_sha256=factor_hash(svd["svd-64-32"]))
    write(out / "test-lock.json", lock)

    calibrated, metadata = fit_first_branch(graph, model, spectra, svd[PAIR[0]], cfg, out)
    factors = {**svd, PAIR[1]: calibrated}
    models = {"dense": model, **{name: OperatorPath(model, ("HWA", "HWA"), pair).eval()
                                 for name, pair in factors.items()}}
    rows = {name: dict(aggregated_widths=[p[0].shape[1] for p in factors[name]],
                      factors_sha256=factor_hash(factors[name])) if name in factors
            else dict(aggregated_widths=[128, 128]) for name in models}
    masks = {}
    for name, forward in models.items():
        rows[name]["validation"], masks["valid_" + name] = score(
            graph, forward, graph.splits["valid"], graph.y[graph.splits["valid"]].cpu())
        if name in cfg["validation_controls"] and rows[name]["validation"]["correct"] != cfg["validation_controls"][name]:
            raise ValueError(f"{name} did not reproduce its week-one validation count")
    for name in cfg["locked_test"]:
        rows[name]["timing"] = graph.timing(models[name], cfg)
    timings, pairs = paired_timing(graph, models, cfg)
    for name in PAIR:
        rows[name]["timing"] = timings[name]

    ordinary, improved = (masks["valid_" + name] for name in PAIR)
    changed = dict(wrong_to_correct=int((~ordinary & improved).sum()),
                   correct_to_wrong=int((ordinary & ~improved).sum()))
    assert "test" not in graph.splits
    assert factor_hash(svd["svd-64-32"]) == lock["svd_factors_sha256"]
    test_results = {}
    for name in lock["test_models"]:
        test_results[name], masks["test_" + name] = score(graph, models[name], splits["test"].to(device), y[splits["test"]])
    assert tensors_hash(model.state_dict()) == cfg["tensor_sha256"]
    with (out / "correctness.npz").open("xb") as stream:
        np.savez_compressed(stream, **masks)
    return dict(status="PASS", host=platform.node(), job=os.environ["LSB_JOBID"], device=torch.cuda.get_device_name(device),
                gpu_visible=os.environ.get("CUDA_VISIBLE_DEVICES"), torch=str(torch.__version__), cuda=torch.version.cuda,
                pyg=torch_geometric.__version__, ogb=ogb.__version__,
                gpu_inventory=subprocess.check_output(["nvidia-smi", "--query-gpu=index,name,uuid,driver_version",
                                                       "--format=csv,noheader"], text=True).splitlines(),
                checkpoint_sha256=cfg["checkpoint_sha256"], tensor_sha256=cfg["tensor_sha256"],
                split_sha256=cfg["split_sha256"], split_counts=counts, nodes=len(graph.x), adjacency_nnz=graph.adj._nnz(),
                source_manifest_sha256=sha(Path("source.sha256")), config=cfg, setup_seconds=setup_seconds,
                ordinary_svd_and_factor_seconds=svd_seconds, calibration=metadata, rows=rows,
                paired_timings=pairs, validation_switches=changed, locked_test=test_results)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    args.output.mkdir()
    cfg = load_yaml(Path("configs/experiments/ogbn_products_week2.yaml"))
    write(args.output / "result.json", measure(args.data, args.checkpoint, cfg, args.output))
