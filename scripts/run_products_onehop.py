"""Compare paired supervised and distilled one-hop Zhou GraphSAGE on Products."""

import hashlib
import os
from pathlib import Path
import platform
import statistics
import time

import numpy as np
import pandas as pd
import torch

from gnn_pruning.config import load_yaml
from gnn_pruning.experiments.flickr_dense import sha, tensors_hash, write
from gnn_pruning.experiments.products_distillation import TrainTargets, soft_objective
from gnn_pruning.experiments.products_operator_order import OperatorPath, decompose, factors_for
from gnn_pruning.experiments.products_series import Batches, Graph, reload_model, train
from gnn_pruning.models import build_model
from run_products_inference import load_products, mean_adjacency, ogb, torch_geometric
from run_products_week1 import close
from run_products_week2 import paired_timing


CONDITIONS = ("supervised", "distilled")


def score_logits(logits, ids, truth):
    """Score only the named split and retain auditable confusion and correctness counts."""
    selected = logits[ids]
    if not bool(torch.isfinite(selected).all()):
        raise ValueError("Nonfinite selected logits")
    predicted = selected.argmax(1).cpu()
    correct = predicted.eq(truth)
    classes = selected.shape[1]
    confusion = torch.bincount(classes * truth + predicted, minlength=classes**2).reshape(classes, classes)
    support = confusion.sum(0) + confusion.sum(1)
    macro = (2 * confusion.diag().double() / support.clamp_min(1))[support > 0].mean()
    return dict(correct=int(correct.sum()), count=len(correct), accuracy=int(correct.sum())/len(correct),
                macro_f1=float(macro), confusion=confusion.tolist()), correct.numpy()


def select_condition(groups, cfg):
    """Lock a condition by mean validation accuracy and latency, with exact count arithmetic."""
    size = len(cfg["seeds"])
    eligible = [name for name, row in groups.items()
                if 200 * (size * cfg["dense_correct"] - row["total_correct"]) <= size * cfg["validation_count"]]
    fastest = min(eligible, key=lambda name: groups[name]["timing"]["median_seconds"]) if eligible else None
    tied = [name for name in eligible if close(groups[name], groups[fastest], cfg)]
    chosen = min(tied, key=lambda name: (-groups[name]["total_correct"], groups[name]["timing"]["median_seconds"], name)) if tied else None
    return dict(selected=chosen, eligible=eligible, latency_ties=tied,
                minimum_total_correct=size * cfg["dense_correct"] - (size * cfg["validation_count"]) // 200,
                test_seeds=cfg["seeds"] if chosen else [])


@torch.inference_mode()
def prepare_controls(graph, teacher, cfg, out, masks):
    """Generate the soft targets once and reproduce both frozen validation controls."""
    device = graph.device
    valid = graph.splits["valid"]
    train_ids = graph.splits["train"]
    label = graph.y[valid].cpu()
    graph.sync()
    started = time.perf_counter()
    logits = teacher(graph.x, graph.adj)
    graph.sync()
    teacher_forward_seconds = time.perf_counter() - started
    started = time.perf_counter()
    probabilities = (logits[train_ids] / cfg["temperature"]).softmax(1)
    assert probabilities.shape == (196615, 47) and bool(torch.isfinite(probabilities).all())
    dense, masks["valid_dense"] = score_logits(logits, valid, label)
    del logits
    cached = dict(ids=train_ids.cpu(), probabilities=probabilities.cpu())
    target_hash = tensors_hash(cached)
    ids_hash = tensors_hash({"train": cached["ids"]})
    assert ids_hash == cfg["train_ids_sha256"]
    torch.save(cached, out / "teacher-train-targets.pt")
    target_seconds = time.perf_counter() - started
    factors = factors_for(decompose(teacher), (64, 32), device, torch.float32)
    svd = OperatorPath(teacher, ("HWA", "HWA"), factors).eval()
    compressed, masks["valid_svd"] = score_logits(svd(graph.x, graph.adj), valid, label)
    assert dense["correct"] == cfg["dense_correct"] and compressed["correct"] == cfg["svd_correct"]
    controls = {"dense": dict(validation=dense), "svd": dict(validation=compressed)}
    for name, model in (("dense", teacher), ("svd", svd)):
        controls[name]["timing"] = graph.timing(model, cfg)
    metadata = dict(train_only=True, train_count=len(train_ids), train_ids_sha256=ids_hash,
                    targets_tensor_sha256=target_hash, teacher_forward_seconds=teacher_forward_seconds,
                    target_preparation_seconds=target_seconds)
    return TrainTargets(train_ids, probabilities, len(graph.x)), svd, controls, metadata


@torch.inference_mode()
def initial_prediction_hash(model, graph, batch):
    """Check logits at original initialization on identical sampled inputs."""
    nodes, ij, values, roots = batch
    adj = torch.sparse_coo_tensor(ij, values, (len(nodes), len(nodes)), device=graph.device).coalesce()
    return tensors_hash({"logits": model.eval()(graph.x[nodes], adj)[roots]})


def fit_pair(graph, cfg, targets, seed, sampler, out, masks):
    """Train a seed pair with the exact same root and neighbor schedule."""
    results = {}
    for condition in CONDITIONS:
        torch.manual_seed(seed)
        model = build_model("graphsage_zhou_onehop", in_channels=100, hidden_channels=cfg["student_width"],
                            out_channels=47, dropout=cfg["dropout"]).to(graph.device)
        init_hash = tensors_hash(model.state_dict())
        prediction_hash = initial_prediction_hash(model, graph, sampler.at(1))
        schedule_digest = hashlib.sha256()

        def schedule(update):
            batch = sampler.at(update)
            values = {str(i): torch.from_numpy(array) for i, array in enumerate(batch)}
            schedule_digest.update(tensors_hash(values).encode())
            return batch

        objective = soft_objective(targets, cfg["alpha"], cfg["temperature"]) if condition == "distilled" else None
        folder = out / str(seed) / condition
        graph.sync()
        started = time.perf_counter()
        history = train(model, graph, schedule, cfg["dense"], cfg, folder, seed, objective=objective)
        graph.sync()
        total_seconds = time.perf_counter() - started
        rng = torch.load(folder / "resume.pt", weights_only=True, map_location="cpu")
        rng_hash = tensors_hash({"cpu": rng["rng"], "cuda": rng["cuda_rng"]})
        best_file = folder / "best.pt"
        best, payload = reload_model(best_file, graph.device)
        valid_ids = graph.splits["valid"]
        with torch.inference_mode():
            validation, masks[f"valid_{seed}_{condition}"] = score_logits(
                best(graph.x, graph.adj), valid_ids, graph.y[valid_ids].cpu())
        expected = max(history, key=lambda row: row["validation"]["correct"])
        assert payload["update"] == expected["update"]
        assert all(validation[key] == value for key, value in payload["validation"].items())
        gain = 100 * (max(row["validation"]["accuracy"] for row in history) -
                      max(row["validation"]["accuracy"] for row in history[:-1]))
        results[condition] = dict(seed=seed, condition=condition, initialization_sha256=init_hash,
                                  initial_prediction_sha256=prediction_hash, final_rng_sha256=rng_hash,
                                  batch_schedule_sha256=schedule_digest.hexdigest(),
                                  checkpoint_sha256=sha(best_file), tensor_sha256=tensors_hash(best.state_dict()),
                                  checkpoint_update=payload["update"], parameters=sum(p.numel() for p in best.parameters()),
                                  validation=validation, total_training_seconds=total_seconds,
                                  update_seconds=history[-1]["train_seconds"], final_interval_best_gain_pp=gain,
                                  still_improving=gain > cfg["late_gain_flag_pp"])
    first, second = (results[name] for name in CONDITIONS)
    for key in ("initialization_sha256", "initial_prediction_sha256", "final_rng_sha256", "batch_schedule_sha256"):
        assert first[key] == second[key]
    return results


@torch.inference_mode()
def finish(graph, cfg, out, y, splits, svd, controls, runs, masks):
    """Benchmark every frozen student, then optionally open test for one locked condition."""
    pairs = {}
    contrasts = {}
    for seed, pair in runs.items():
        first, second = (masks[f"valid_{seed}_{name}"] for name in CONDITIONS)
        contrasts[seed] = dict(corrected=int((~first & second).sum()), newly_wrong=int((first & ~second).sum()),
                               delta_accuracy_pp=100 * (int(second.sum()) - int(first.sum())) / len(first))
        for name, row in pair.items():
            student, _ = reload_model(out / str(seed) / name / "best.pt", graph.device)
            initial_timing = graph.timing(student, cfg)
            row["initial_timing"] = row["timing"] = initial_timing
            reference = controls["svd"]["timing"]
            if close(row, controls["svd"], cfg):
                timed, alternating = paired_timing(graph, {"svd": svd, "student": student}, cfg, ("svd", "student"))
                pairs[f"{seed}_{name}"] = alternating
                row["timing"] = timed["student"]
                reference = timed["svd"]
            row["svd_timing_for_comparison"] = reference
            seconds = row["timing"]["median_seconds"]
            row["speedup_vs_dense"] = controls["dense"]["timing"]["median_seconds"] / seconds
            row["speedup_vs_svd"] = reference["median_seconds"] / seconds
            row["faster_than_svd"] = seconds < reference["median_seconds"] and not close(row, {"timing": reference}, cfg)
            row["passes_tolerance"] = row["validation"]["correct"] >= cfg["minimum_correct"]
    groups = {}
    for name in CONDITIONS:
        rows = [runs[seed][name] for seed in cfg["seeds"]]
        medians = [row["timing"]["median_seconds"] for row in rows]
        groups[name] = dict(total_correct=sum(row["validation"]["correct"] for row in rows),
                            mean_accuracy=statistics.mean(row["validation"]["accuracy"] for row in rows),
                            mean_macro_f1=statistics.mean(row["validation"]["macro_f1"] for row in rows),
                            seeds_passed=sum(row["passes_tolerance"] for row in rows),
                            timing=dict(seconds=medians, median_seconds=statistics.median(medians)),
                            median_speedup_vs_svd=statistics.median(row["speedup_vs_svd"] for row in rows),
                            median_speedup_vs_dense=statistics.median(row["speedup_vs_dense"] for row in rows),
                            faster_than_svd_seeds=sum(row["faster_than_svd"] for row in rows))

    selection = select_condition(groups, cfg)
    selection["checkpoint_sha256"] = {seed: runs[seed][selection["selected"]]["checkpoint_sha256"]
                                      for seed in selection["test_seeds"]}
    write(out / "selection.json", selection)
    assert "test" not in graph.splits
    tests = {}
    if selection["selected"]:
        test_ids = splits["test"]
        test_labels = y[test_ids]
        for seed in selection["test_seeds"]:
            path = out / str(seed) / selection["selected"] / "best.pt"
            assert sha(path) == selection["checkpoint_sha256"][seed]
            student, _ = reload_model(path, graph.device)
            tests[seed], masks[f"test_{seed}"] = score_logits(
                student(graph.x, graph.adj), test_ids.to(graph.device), test_labels)
    return dict(groups=groups, contrasts=contrasts, paired_timings=pairs, selection=selection, test=tests)


def main():
    """Run all six trains and benchmark variants sequentially on C4."""
    cfg = load_yaml(Path("configs/experiments/ogbn_products_onehop.yaml"))
    out = Path(f'run.{os.environ["LSB_JOBID"]}')
    out.mkdir()
    device = torch.device("cuda", 0)
    assert torch.cuda.device_count() == 1 and "P100" in torch.cuda.get_device_name(device)
    started = time.perf_counter()
    root = Path("full")
    assert sha(root / "ogbn_products/processed/geometric_data_processed.pt") == cfg["graph_cache_sha256"]
    assert sha(Path("checkpoint.pt")) == cfg["teacher_checkpoint_sha256"]
    raw, counts = load_products(root, sample=False)
    splits = {key: torch.from_numpy(pd.read_csv(root / "ogbn_products/split/sales_ranking" / (key + ".csv.gz"),
                                               header=None).to_numpy().ravel()) for key in counts}
    assert counts == {"train": 196615, "valid": cfg["validation_count"], "test": 2213091}
    assert tensors_hash(splits) == cfg["split_sha256"]
    assert cfg["minimum_correct"] == cfg["dense_correct"] - cfg["validation_count"] // 200
    y = raw.y.reshape(-1)
    adj = mean_adjacency(raw)
    assert raw.x.dtype == adj.dtype == torch.float32 and adj._nnz() == 123718152
    graph = Graph(raw.x, adj, y, splits, device)
    del raw
    teacher, payload = reload_model(Path("checkpoint.pt"), device)
    assert payload["update"] == 1600 and teacher.branch_widths == ((128, 128), (128, 128))
    assert tensors_hash(teacher.state_dict()) == cfg["teacher_tensor_sha256"]
    graph.sync()
    setup = time.perf_counter() - started
    masks = {}
    targets, svd, controls, target_metadata = prepare_controls(graph, teacher, cfg, out, masks)
    write(out / "controls.json", controls)
    write(out / "target-metadata.json", target_metadata)
    runs = {}
    for seed in cfg["seeds"]:
        sampler = Batches(adj, splits["train"], cfg["batch_roots"], cfg["fanouts"], seed)
        runs[seed] = fit_pair(graph, cfg, targets, seed, sampler, out, masks)
        write(out / f"pair.{seed}.json", runs[seed])
    del sampler, targets, adj
    result = finish(graph, cfg, out, y, splits, svd, controls, runs, masks)
    assert tensors_hash(teacher.state_dict()) == cfg["teacher_tensor_sha256"]
    with (out / "correctness.npz").open("xb") as stream:
        np.savez_compressed(stream, **masks)
    write(out / "result.json", dict(status="PASS", job=os.environ["LSB_JOBID"], host=platform.node(),
                                    gpu=torch.cuda.get_device_name(device), torch=str(torch.__version__),
                                    cuda=torch.version.cuda, pyg=torch_geometric.__version__, ogb=ogb.__version__,
                                    config=cfg, split_counts=counts, nodes=len(graph.x), adjacency_nnz=graph.adj._nnz(),
                                    source_manifest_sha256=sha(Path("source.sha256")), setup_seconds=setup,
                                    targets=target_metadata, controls=controls, runs=runs, **result))


if __name__ == "__main__":
    main()
