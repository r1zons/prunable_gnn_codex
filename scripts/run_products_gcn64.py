"""Measure first-layer activation calibration on the frozen Products GCN 64/32."""

import os
from pathlib import Path
import platform
import time

import numpy as np
import pandas as pd
import torch

from gnn_pruning.config import load_yaml
from gnn_pruning.experiments.flickr_dense import sha, tensors_hash, write
from gnn_pruning.experiments.products_activation_basis import (
    activation_factors, calibration_basis, projection_errors, teacher_signal,
)
from gnn_pruning.experiments.products_gcn import GCNPath, gcn_linear, normalized_csr, to_torch_coo
from gnn_pruning.experiments.products_operator_order import factors_for
from gnn_pruning.experiments.products_series import Graph, reload_model
from run_products_inference import load_products, ogb, torch_geometric
from run_products_week2 import PAIR as WEEK_TWO_TIMING_KEYS, paired_timing, score


PAIR = ("svd-64-32", "activation-64-32")
DIAGNOSTICS = ("activation-64-exact", "exact-svd-32")


def validation_decision(correct, cfg):
    """Apply the original tolerance as an integer count before test access."""
    passed = 200 * (cfg["dense_correct"] - correct) <= cfg["validation_count"]
    assert passed == (correct >= cfg["minimum_correct"])
    return dict(passed=passed, correct=correct, minimum_correct=cfg["minimum_correct"],
                test_models=["dense", PAIR[1]] if passed else [],
                diagnostics=[] if passed else list(DIAGNOSTICS))


def factor_hash(factors):
    """Hash the actual FP32 values and layouts represented by both factor tensors."""
    return tensors_hash(dict(zip(("left", "right"), factors)))


def reconstruction(graph, teacher, factors, chunk):
    """Measure the first-layer error of the deployed FP32 factors on validation."""
    left, right = factors
    pre_aggregation = teacher_signal(graph.x, graph.adj, left)
    sums = torch.zeros(2, dtype=torch.float64, device=graph.device)
    for ids in graph.splits["valid"].split(chunk):
        original = teacher[ids].double()
        approximate = (pre_aggregation[ids] @ right).double()
        sums[0] += original.square().sum()
        sums[1] += (original - approximate).square().sum()
    energy, error = sums.tolist()
    return dict(teacher_squared_norm=energy, squared_error=error, relative_error=(error/energy)**.5)


@torch.inference_mode()
def measure(cfg, out):
    """Benchmark the locked matrix and run only the branch selected by validation."""
    device = torch.device("cuda", 0)
    assert torch.cuda.device_count() == 1 and "P100" in torch.cuda.get_device_name(device)
    started = time.perf_counter()
    checkpoint, root = Path("checkpoint.pt"), Path("full")
    assert sha(checkpoint) == cfg["checkpoint_sha256"]
    assert sha(root / "ogbn_products/processed/geometric_data_processed.pt") == cfg["graph_cache_sha256"]
    raw, counts = load_products(root, sample=False)
    splits = {key: torch.from_numpy(pd.read_csv(root / "ogbn_products/split/sales_ranking" / (key + ".csv.gz"),
                                               header=None).to_numpy().ravel()) for key in counts}
    assert counts == {"train": 196615, "valid": cfg["validation_count"], "test": 2213091}
    assert tensors_hash(splits) == cfg["split_sha256"]
    y = raw.y.reshape(-1)
    adj = to_torch_coo(normalized_csr(raw.edge_index, raw.num_nodes))
    assert adj._nnz() == 126167053 and raw.x.dtype == adj.dtype == torch.float32
    graph = Graph(raw.x, adj, y, splits, device)
    del raw, adj
    model, payload = reload_model(checkpoint, device)
    assert payload["update"] == 3200 and payload["architecture"]["name"] == "gcn"
    assert tensors_hash(model.state_dict()) == cfg["tensor_sha256"]
    graph.sync()
    setup_seconds = time.perf_counter() - started

    weights = [conv.lin.weight.detach().T for conv in model.convs]
    started = time.perf_counter()
    spectra = [torch.linalg.svd(weight.cpu().double(), full_matrices=False) for weight in weights]
    svd = factors_for(spectra, cfg["ranks"], device, torch.float32)
    graph.sync()
    svd_seconds = time.perf_counter() - started

    rank, second_rank = cfg["ranks"]
    chunk = cfg["calibration_chunk"]
    torch.cuda.reset_peak_memory_stats(device)
    started = time.perf_counter()
    teacher = gcn_linear(graph.x, graph.adj, weights[0], cfg["orders"][0])
    covariance, eigenvalues, basis = calibration_basis(teacher, graph.splits["train"], rank, chunk)
    calibrated = (activation_factors(weights[0], basis), svd[1])
    graph.sync()
    calibration_seconds = time.perf_counter() - started
    calibration_peak = torch.cuda.max_memory_allocated(device)

    ordinary = spectra[0][2][:rank].T.contiguous()
    energy, svd_error, fit_error = projection_errors(teacher, graph.splits["train"], (ordinary, basis), chunk)
    assert 0 <= fit_error <= svd_error + cfg["calibration_error_relative_tolerance"] * energy and energy > 0
    validation_errors = {name: reconstruction(graph, teacher, factors[0], chunk)
                         for name, factors in zip(PAIR, (svd, calibrated))}
    del teacher
    cpu_factors = {name: [[tensor.cpu() for tensor in layer] for layer in factors]
                   for name, factors in zip(PAIR, (svd, calibrated))}
    second_equal = all(torch.equal(a, b) for a, b in zip(cpu_factors[PAIR[0]][1], cpu_factors[PAIR[1]][1]))
    assert second_equal
    factor_hashes = {name: [factor_hash(layer) for layer in factors] for name, factors in cpu_factors.items()}
    assert factor_hashes[PAIR[0]][1] == factor_hashes[PAIR[1]][1] and factor_hashes[PAIR[0]][0] != factor_hashes[PAIR[1]][0]
    torch.save(dict(covariance=covariance, eigenvalues=eigenvalues, basis=basis, ordinary_basis=ordinary,
                    factors=cpu_factors), out / "calibration.pt")
    calibration = dict(count=counts["train"], split="train", split_sha256=cfg["split_sha256"],
                       train_indices_sha256=tensors_hash({"train": splits["train"]}),
                       label_free=True, centered=False, basis_sha256=tensors_hash({"basis": basis}),
                       wall_seconds=calibration_seconds, gpu_peak_allocated_bytes=calibration_peak,
                       train_teacher_squared_norm=energy, train_svd_squared_error=svd_error,
                       train_calibrated_squared_error=fit_error, validation_reconstruction=validation_errors,
                       second_layer_exact_equal=second_equal, factor_hashes=factor_hashes)

    orders = cfg["orders"]
    models = {"dense": GCNPath(model, orders).eval(), PAIR[0]: GCNPath(model, orders, svd).eval(),
              PAIR[1]: GCNPath(model, orders, calibrated).eval()}
    masks = {}
    valid_ids = graph.splits["valid"]
    val_labels = graph.y[valid_ids].cpu()

    def validation(name, forward, widths):
        stats, masks["valid_" + name] = score(graph, forward, valid_ids, val_labels)
        return dict(widths=widths, validation=stats)

    rows = {name: validation(name, forward, [128, 47] if name == "dense" else cfg["ranks"])
            for name, forward in models.items()}
    assert rows["dense"]["validation"]["correct"] == cfg["dense_correct"]
    assert rows[PAIR[0]]["validation"]["correct"] == cfg["control_correct"]
    rows["dense"]["timing"] = graph.timing(models["dense"], cfg)

    aliases = dict(zip(WEEK_TWO_TIMING_KEYS, PAIR))
    timed, pairs = paired_timing(graph, {key: models[name] for key, name in aliases.items()}, cfg)
    for key, name in aliases.items():
        rows[name]["timing"] = timed[key]
    timings = [dict(order=[aliases[key] for key in pair["order"]],
                    seconds={aliases[key]: value for key, value in pair["seconds"].items()}) for pair in pairs]

    ordinary_correct, calibrated_correct = (masks["valid_" + name] for name in PAIR)
    switches = dict(wrong_to_correct=int((~ordinary_correct & calibrated_correct).sum()),
                    correct_to_wrong=int((ordinary_correct & ~calibrated_correct).sum()))
    correct = rows[PAIR[1]]["validation"]["correct"]
    decision = validation_decision(correct, cfg)
    decision.update(checkpoint_sha256=cfg["checkpoint_sha256"], tensor_sha256=cfg["tensor_sha256"],
                    split_sha256=cfg["split_sha256"], orders=orders, ranks=cfg["ranks"],
                    calibrated_factor_hashes=factor_hashes[PAIR[1]],
                    net_recovered=correct - cfg["control_correct"])
    write(out / "selection.json", decision)

    tests = {}
    assert "test" not in graph.splits
    if decision["passed"]:
        assert [factor_hash(layer) for layer in models[PAIR[1]].factors] == decision["calibrated_factor_hashes"]
        test_indices = splits["test"]
        test_labels = y[test_indices]
        for name in decision["test_models"]:
            tests[name], masks["test_" + name] = score(graph, models[name], test_indices.to(device), test_labels)
    else:
        paths = ((calibrated[0], None), (None, svd[1]))
        for name, factors, widths in zip(DIAGNOSTICS, paths, ([rank, 47], [128, second_rank])):
            forward = GCNPath(model, orders, factors).eval()
            rows[name] = validation(name, forward, widths)
            rows[name]["timing"] = graph.timing(forward, cfg)

    for row in rows.values():
        row["validation_loss_pp"] = 100 * (cfg["dense_correct"] - row["validation"]["correct"]) / counts["valid"]
        row["speedup"] = rows["dense"]["timing"]["median_seconds"] / row["timing"]["median_seconds"]
    assert tensors_hash(model.state_dict()) == cfg["tensor_sha256"]
    with (out / "correctness.npz").open("xb") as stream:
        np.savez_compressed(stream, **masks)
    return dict(status="PASS", job=os.environ["LSB_JOBID"], host=platform.node(),
                gpu=torch.cuda.get_device_name(device), torch=str(torch.__version__), cuda=torch.version.cuda,
                pyg=torch_geometric.__version__, ogb=ogb.__version__, config=cfg, split_counts=counts,
                checkpoint_update=payload["update"], architecture=payload["architecture"],
                source_manifest_sha256=sha(Path("source.sha256")), adjacency_nnz=graph.adj._nnz(),
                setup_seconds=setup_seconds, svd_seconds=svd_seconds, rows=rows, selection=decision,
                paired_timings=timings, calibration=calibration, switches=switches, test=tests)


if __name__ == "__main__":
    output = Path(f'run.{os.environ["LSB_JOBID"]}')
    output.mkdir()
    configuration = load_yaml(Path("configs/experiments/ogbn_products_gcn64.yaml"))
    write(output / "result.json", measure(configuration, output))
