"""Train a standard Products GCN and benchmark the predeclared message ranks."""

import os
from itertools import product
from pathlib import Path
import platform
import subprocess
import time

import numpy as np
import pandas as pd
import torch

from gnn_pruning.config import load_yaml
from gnn_pruning.experiments.flickr_dense import sha, tensors_hash, write
from gnn_pruning.experiments.products_activation_basis import (
    activation_factors, calibration_basis, projection_errors,
)
from gnn_pruning.experiments.products_gcn import GCNSampler, GCNPath, gcn_linear, normalized_csr, to_torch_coo
from gnn_pruning.experiments.products_operator_order import factors_for
from gnn_pruning.experiments.products_series import Graph, reload_model, train
from gnn_pruning.models import build_model
from run_products_inference import load_products, ogb, torch_geometric
from run_products_week1 import close, exact_comparison, is_oom
from run_products_week2 import paired_timing, score


ORIGINAL = "HWA/HWA"
PAIR = ("svd-32-32", "activation-32-32")


def select_candidate(rows, cfg):
    """Use validation accuracy and latency only, honoring a predeclared latency tie band."""
    eligible = [name for name, row in rows.items()
                if name != "dense" and row["validation_loss_pp"] <= cfg["validation_tolerance_pp"]]
    if not eligible:
        return dict(candidate=None, eligible=[], latency_ties=[], reason="no_candidate_within_validation_tolerance")

    def latency(name):
        return rows[name]["timing"]["median_seconds"]

    fastest = min(eligible, key=latency)
    tied = [name for name in eligible if close(rows[name], rows[fastest], cfg)]
    candidate = min(tied, key=lambda name: (-rows[name]["validation"]["correct"], latency(name), name))
    return dict(candidate=candidate, eligible=eligible, latency_ties=tied,
                reason="fastest_eligible_with_validation_accuracy_tiebreak")


@torch.inference_mode()
def benchmark(graph, model, cfg, out, provenance, splits, y):
    """Compare exact products, then rank-limited products, and only then access test."""
    exact_models = {"/".join(orders): GCNPath(model, orders).eval()
                    for orders in product(("HWA", "AHW"), repeat=2)}
    exact = {}
    widths = dict(HWA=(128, 47), AHW=(100, 128))
    reference = exact_models[ORIGINAL](graph.x, graph.adj).cpu()
    assert reference.shape == (len(graph.x), 47) and bool(reference.isfinite().all())
    valid_ids = graph.splits["valid"].cpu()
    for name, forward in exact_models.items():
        orders = name.split("/")
        if name == ORIGINAL:
            check = dict(verified=True, max_abs=0., all_disagreements=0, validation_disagreements=0)
        else:
            candidate = forward(graph.x, graph.adj).cpu()
            assert bool(candidate.isfinite().all())
            check = exact_comparison(reference, candidate, valid_ids, cfg)
            del candidate
        exact[name] = dict(aggregated_widths=[widths[order][i] for i, order in enumerate(orders)],
                           equivalence=check, timing=graph.timing(forward, cfg) if check["verified"] else None)
    del reference
    verified = [name for name, row in exact.items() if row["equivalence"]["verified"]]
    baseline = min(verified, key=lambda name: exact[name]["timing"]["median_seconds"])
    write(out / "exact.json", dict(baseline=baseline, paths=exact))
    print("verified exact paths:", baseline, flush=True)

    device = graph.device
    weights = [conv.lin.weight.detach().T for conv in model.convs]
    started = time.perf_counter()
    spectra = [torch.linalg.svd(weight.cpu().double(), full_matrices=False) for weight in weights]
    decomposed = {f"svd-{a}-{b}": factors_for(spectra, (a, b), device, torch.float32) for a, b in cfg["rank_pairs"]}
    graph.sync()
    weight_svd_seconds = time.perf_counter() - started
    ordinary = spectra[0][2][:32].T.contiguous()
    chunk = cfg["calibration_chunk"]
    torch.cuda.reset_peak_memory_stats(device)
    started = time.perf_counter()
    teacher = gcn_linear(graph.x, graph.adj, weights[0])
    covariance, eigenvalues, basis = calibration_basis(teacher, graph.splits["train"], 32, chunk)
    cal_factors = activation_factors(weights[0], basis)
    graph.sync()
    cal_seconds = time.perf_counter() - started
    cal_peak = torch.cuda.max_memory_allocated(device)
    train_norm, train_svd, train_cal = projection_errors(teacher, graph.splits["train"], (ordinary, basis), chunk)
    if not 0 <= train_cal <= train_svd + cfg["calibration_error_relative_tolerance"] * train_norm or train_norm <= 0:
        raise ValueError("Calibration did not minimize the training projection residual")
    val_norm, val_svd, val_cal = projection_errors(teacher, graph.splits["valid"], (ordinary, basis), chunk)
    del teacher
    torch.save(dict(covariance=covariance, eigenvalues=eigenvalues, basis=basis, ordinary_basis=ordinary,
                    first_factors=[a.cpu() for a in cal_factors]), out / "calibration.pt")
    calibration = dict(count=len(graph.splits["train"]), split="train", label_free=True, centered=False,
                       train_indices_sha256=tensors_hash({"train": splits["train"]}),
                       split_sha256=provenance["split_sha256"], wall_seconds=cal_seconds,
                       gpu_peak_allocated_bytes=cal_peak, train_teacher_squared_norm=train_norm,
                       train_svd_squared_error=train_svd, train_calibrated_squared_error=train_cal,
                       validation_projection_relative_error=[(val_svd/val_norm)**.5, (val_cal/val_norm)**.5],
                       basis_sha256=tensors_hash({"basis": basis}))
    decomposed[PAIR[1]] = (cal_factors, decomposed[PAIR[0]][1])
    models = {"dense": exact_models[baseline], **{name: GCNPath(model, factors=f).eval()
                                               for name, f in decomposed.items()}}
    rows = {}
    masks = {}
    for name, forward in models.items():
        stats, masks["valid_" + name] = score(graph, forward, graph.splits["valid"], graph.y[graph.splits["valid"]].cpu())
        dims = exact[baseline]["aggregated_widths"] if name == "dense" else [p[0].shape[1] for p in decomposed[name]]
        rows[name] = dict(aggregated_widths=dims, validation=stats,
                          timing=exact[baseline]["timing"] if name == "dense" else
                          (None if name in PAIR else graph.timing(forward, cfg)))
    paired, pairs = paired_timing(graph, models, cfg)
    for name in PAIR:
        rows[name]["timing"] = paired[name]

    dense_correct = rows["dense"]["validation"]["correct"]
    dense_latency = rows["dense"]["timing"]["median_seconds"]
    for row in rows.values():
        row["validation_loss_pp"] = 100 * (dense_correct - row["validation"]["correct"]) / row["validation"]["count"]
        row["speedup"] = dense_latency / row["timing"]["median_seconds"]

    selection = select_candidate(rows, cfg)
    test_models = ["dense"] + ([selection["candidate"]] if selection["candidate"] else [])
    selection.update(test_models=test_models, validation_tolerance_pp=cfg["validation_tolerance_pp"],
                     exact_baseline=baseline, checkpoint_sha256=provenance["checkpoint_sha256"],
                     tensor_sha256=provenance["tensor_sha256"], split_sha256=provenance["split_sha256"])
    if selection["candidate"]:
        factors = decomposed[selection["candidate"]]
        selection["candidate_factors_sha256"] = tensors_hash({f"{i}.{j}": a for i, p in enumerate(factors)
                                                               for j, a in enumerate(p)})
    write(out / "selection.json", selection)
    results = dict(provenance=provenance, selection=selection, exact=exact, rows=rows,
                   calibration=calibration, weight_svd_seconds=weight_svd_seconds, paired_timings=pairs)
    write(out / "validation.json", results)
    print("locked validation selection:", selection["candidate"], flush=True)
    assert "test" not in graph.splits
    test = {}
    for name in test_models:
        test[name], masks["test_" + name] = score(graph, models[name], splits["test"].to(device), y[splits["test"]])
    assert tensors_hash(model.state_dict()) == provenance["tensor_sha256"]
    with (out / "correctness.npz").open("xb") as stream:
        np.savez_compressed(stream, **masks)
    write(out / "result.json", dict(status="PASS", **results, locked_test=test))


def main():
    """Run one frozen training and compression protocol in a single allocation."""
    cfg = load_yaml(Path("configs/experiments/ogbn_products_week3.yaml"))
    device = torch.device("cuda", 0)
    assert torch.cuda.device_count()==1 and "P100" in torch.cuda.get_device_name(device)
    out = Path(f'run.{os.environ["LSB_JOBID"]}')
    out.mkdir()
    phase = "prepare_graph"
    try:
        started = time.perf_counter()
        root = Path("full")
        cache = root / "ogbn_products/processed/geometric_data_processed.pt"
        assert cache.is_file()
        cache_hash = sha(cache)
        raw, counts = load_products(root, sample=False)
        splits = {key: torch.from_numpy(pd.read_csv(root / "ogbn_products/split/sales_ranking" / (key + ".csv.gz"),
                                                   header=None).to_numpy().ravel()) for key in counts}
        split_hash = tensors_hash(splits)
        assert split_hash == cfg["split_sha256"] and {k: len(v) for k, v in splits.items()} == counts
        y = raw.y.reshape(-1)
        csr = normalized_csr(raw.edge_index, raw.num_nodes)
        adj = to_torch_coo(csr)
        assert adj.dtype == raw.x.dtype == torch.float32
        assert adj._nnz() == csr.nnz
        graph = Graph(raw.x, adj, y, splits, device)
        del raw, adj
        sampler = GCNSampler(csr, splits["train"], cfg["batch_roots"], cfg["fanouts"], cfg["seed"])
        del csr
        graph.sync()
        provenance = dict(config=cfg, job=os.environ["LSB_JOBID"], host=platform.node(),
                          gpu=torch.cuda.get_device_name(device), gpu_visible=os.environ.get("CUDA_VISIBLE_DEVICES"),
                          torch=str(torch.__version__), cuda=torch.version.cuda, pyg=torch_geometric.__version__,
                          ogb=ogb.__version__, gpu_inventory=subprocess.check_output(
                              ["nvidia-smi", "--query-gpu=index,name,uuid,driver_version", "--format=csv,noheader"],
                              text=True).splitlines(),
                          split_sha256=split_hash, split_counts=counts, cache_sha256=cache_hash,
                          cache_bytes=cache.stat().st_size, source_manifest_sha256=sha(Path("source.sha256")),
                          graph_setup_seconds=time.perf_counter()-started,
                          nodes=len(graph.x), adjacency_nnz=graph.adj._nnz())
        write(out / "input.json", provenance)
        phase = "dense_training"
        torch.manual_seed(cfg["seed"])
        model = build_model("gcn", in_channels=100, hidden_channels=cfg["hidden_width"], out_channels=47,
                            num_layers=2, dropout=cfg["dropout"]).to(device)
        history = train(GCNPath(model), graph, sampler.at, cfg["dense"], cfg, out / "dense", cfg["seed"])
        del model, sampler
        checkpoint = out / "dense/best.pt"
        model, payload = reload_model(checkpoint, device)
        best = max(history, key=lambda row: row["validation"]["correct"])
        restored = graph.evaluate(GCNPath(model), "valid")
        assert payload["validation"] == best["validation"] == restored and payload["update"] == best["update"]
        late_gain_pp = 100 * (restored["accuracy"] - max(row["validation"]["accuracy"] for row in history[:-1]))
        majority = int(y[splits["train"]].bincount().argmax())
        majority_accuracy = float(y[splits["valid"]].eq(majority).double().mean())
        adequate = (restored["accuracy"] >= cfg["dense"]["minimum_validation_accuracy"]
                    and restored["accuracy"] > majority_accuracy
                    and late_gain_pp <= cfg["dense"]["max_late_gain_pp"])
        provenance.update(checkpoint_sha256=sha(checkpoint), tensor_sha256=tensors_hash(model.state_dict()),
                          architecture=payload["architecture"], selected_update=payload["update"],
                          selected_validation=restored, majority_validation_accuracy=majority_accuracy,
                          last_interval_best_gain_pp=late_gain_pp, dense_gate_passed=adequate)
        write(out / "dense/provenance.json", provenance)
        if not adequate:
            raise ValueError(f"Dense adequacy gate failed: accuracy={restored['accuracy']}, late gain={late_gain_pp} pp")
        phase = "compression_benchmark"
        benchmark(graph, model, cfg, out, provenance, splits, y)
    except RuntimeError as err:
        if is_oom(err):
            write(out / "oom.json", dict(phase=phase, error=str(err),
                                         peak_allocated_bytes=torch.cuda.max_memory_allocated(device),
                                         device_capacity_bytes=torch.cuda.get_device_properties(device).total_memory))
        raise


if __name__ == "__main__":
    main()
