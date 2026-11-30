"""Profile Zhou evaluation on the staged Products graph without changing its ordinary forward."""

import argparse
from contextlib import contextmanager
import hashlib
import json
import os
from pathlib import Path
import platform
import statistics
import subprocess
import time
import traceback

import numpy as np
import scipy
import torch
from torch.nn import functional as F

from gnn_pruning.config import load_yaml
from gnn_pruning.models import build_model
from run_products_inference import load_products, mean_adjacency, ogb, torch_geometric


def profiled_forward(model, x, adj, stage):
    """Mirror Zhou's eval-only operation order and intermediate lifetimes."""
    if model.training or torch.is_grad_enabled() or any(min(pair) <= 0 for pair in model.branch_widths):
        raise ValueError("Profiling expects eval, disabled gradients and two nonempty branches")
    for number, layer in enumerate(model.layers, 1):
        x = layer.dropout(x)
        own_branch, neighbor = layer.self_branch, layer.neighbor_branch
        nodes = len(x)
        self_width, neighbor_width = model.branch_widths[number - 1]
        with stage(number, "self_projection_normalization", input_shape=list(x.shape),
                   output_shape=[nodes, self_width]):
            own = own_branch.normalize(own_branch.projection(x))
        with stage(number, "neighbor_projection", input_shape=list(x.shape), output_shape=[nodes, neighbor_width]):
            projected = neighbor.projection(x)
        with stage(number, "sparse_aggregation", adjacency_shape=list(adj.shape),
                   input_shape=list(projected.shape), output_shape=[nodes, neighbor_width]):
            projected = torch.sparse.mm(adj, projected)
        with stage(number, "neighbor_normalization", input_shape=list(projected.shape),
                   output_shape=[nodes, neighbor_width]):
            projected = neighbor.normalize(projected)
        with stage(number, "concatenation", input_shapes=[list(own.shape), list(projected.shape)],
                   output_shape=[nodes, self_width + neighbor_width]):
            x = torch.cat((own, projected), dim=1)
            del own, projected
    with stage(None, "embedding_normalization", input_shape=list(x.shape), output_shape=list(x.shape)):
        x = F.normalize(x, p=2, dim=1, out=x)
        x = F.dropout(x, p=model.dropout, training=model.training)
    with stage(None, "classification", input_shape=list(x.shape), output_shape=[len(x), model.out_channels]):
        logits = model.classifier(x) + model.classifier_bias
        del x
    return logits


def gpu_memory(device):
    """Return allocator live/reserved bytes and device-wide free/total bytes."""
    free, total = torch.cuda.mem_get_info(device)
    return dict(allocated_bytes=torch.cuda.memory_allocated(device),
                reserved_bytes=torch.cuda.memory_reserved(device),
                free_bytes=free, total_bytes=total)


class Stages:
    """Collect either asynchronous events or synchronized stage-local allocator peaks."""

    def __init__(self, device, rows, location, diagnostic=False):
        self.device, self.rows, self.location, self.diagnostic = device, rows, location, diagnostic
        torch.cuda.synchronize(device)
        if diagnostic:
            self.origin = time.perf_counter()
        else:
            self.origin = torch.cuda.Event(enable_timing=True)
            self.origin.record()
        self.events = []

    @contextmanager
    def __call__(self, layer, operation, **shapes):
        row = dict(layer=layer, operation=operation, **shapes)
        self.location["stage"] = row
        if self.diagnostic:
            row["before"] = gpu_memory(self.device)
            torch.cuda.reset_peak_memory_stats(self.device)
            row["start_ms"] = 1000 * (time.perf_counter() - self.origin)
            yield
            torch.cuda.synchronize(self.device)
            row["end_ms"] = 1000 * (time.perf_counter() - self.origin)
            row["stage_ms"] = row["end_ms"] - row["start_ms"]
            row["peak_allocated_bytes"] = torch.cuda.max_memory_allocated(self.device)
            row["peak_reserved_bytes"] = torch.cuda.max_memory_reserved(self.device)
            row["after"] = gpu_memory(self.device)
            self.rows.append(row)
        else:
            start, end = (torch.cuda.Event(enable_timing=True) for _ in range(2))
            start.record()
            yield
            end.record()
            self.events.append((row, start, end))

    def resolve_events(self):
        """Resolve events only after submission of the whole pass."""
        torch.cuda.synchronize(self.device)
        for row, start, end in self.events:
            self.rows.append(dict(row, start_ms=self.origin.elapsed_time(start),
                                  end_ms=self.origin.elapsed_time(end), stage_ms=start.elapsed_time(end)))


def check_logits(logits, nodes):
    """Check full output shape and finite values without allocating a full-size mask."""
    if logits.shape != (nodes, 47) or not (torch.isfinite(logits.amin()) & torch.isfinite(logits.amax())).item():
        raise ValueError("Invalid logits")


@torch.inference_mode()
def measure(args, result, location):
    cfg = result["config"]
    torch.manual_seed(cfg["seed"])
    device = torch.device("cuda", 0)
    if torch.cuda.device_count() != 1 or "P100" not in torch.cuda.get_device_name(device):
        raise RuntimeError("Expected one allocated Tesla P100")
    result["gpu"] = dict(name=torch.cuda.get_device_name(device),
                         capability=torch.cuda.get_device_capability(device),
                         visible_devices=os.getenv("CUDA_VISIBLE_DEVICES"),
                         inventory=subprocess.check_output(["nvidia-smi",
                             "--query-gpu=index,uuid,pci.bus_id,name,memory.total,driver_version",
                             "--format=csv,noheader,nounits"], text=True).splitlines())
    cache = args.root / "ogbn_products/processed/geometric_data_processed.pt"
    if not cache.is_file():
        raise FileNotFoundError(f"Expected the existing processed OGB cache at {cache}")
    result["cache"] = dict(state="processed_cache_hit", file=str(cache.resolve()), bytes=cache.stat().st_size,
                           mtime_ns=cache.stat().st_mtime_ns)
    setup = result["setup_seconds"] = {}
    location["phase"] = "cpu_dataset_load"
    start = time.perf_counter()
    graph, split = load_products(args.root, sample=False)
    setup[location["phase"]] = time.perf_counter() - start
    result.update(nodes=graph.num_nodes, directed_edges=graph.num_edges, split=split,
                  input_shape=list(graph.x.shape), logits_shape=[graph.num_nodes, 47])
    location["phase"] = "cpu_adjacency_preparation"
    start = time.perf_counter()
    cpu_adj = mean_adjacency(graph)
    setup[location["phase"]] = time.perf_counter() - start
    result["adjacency_nnz"] = cpu_adj._nnz()
    for label, tensor in (("gpu_transfer_adjacency", cpu_adj), ("gpu_transfer_features", graph.x)):
        location.update(phase=label, shape=list(tensor.shape), before=gpu_memory(device))
        start = time.perf_counter()
        moved = tensor.to(device)
        torch.cuda.synchronize(device)
        setup[label] = time.perf_counter() - start
        if label == "gpu_transfer_adjacency":
            adj = moved
        else:
            x = moved
    del graph, cpu_adj, tensor, moved
    location.update(phase="gpu_model_setup", before=gpu_memory(device))
    architecture = dict(cfg["model"])
    variant = architecture.pop("name")
    model = build_model(variant, in_channels=x.shape[1], out_channels=47, **architecture).to(device).eval()
    if model.branch_widths != tuple(map(tuple, architecture["branch_widths"])):
        raise ValueError("Constructed branch widths differ from the requested configuration")
    if x.dtype != torch.float32 or adj.dtype != torch.float32 or any(p.dtype != torch.float32 for p in model.parameters()):
        raise ValueError("Expected FP32 features, adjacency and weights")
    result["branch_widths"] = model.branch_widths
    result["layer_shapes"] = [dict(self_weight=list(layer.self_branch.projection.weight.shape),
                                  neighbor_weight=list(layer.neighbor_branch.projection.weight.shape))
                              for layer in model.layers]
    result["parameters"] = sum(p.numel() for p in model.parameters())
    torch.cuda.synchronize(device)
    ordinary = result["ordinary"] = dict(resident_before_first_layer=gpu_memory(device), passes=[])
    for index in range(cfg["warmup"]):
        location.update(phase="ordinary_warmup", pass_index=index + 1, before=gpu_memory(device))
        logits = model(x, adj)
        torch.cuda.synchronize(device)
        del logits
    for index in range(cfg["repeats"]):
        location.update(phase="ordinary_timed", pass_index=index + 1, before=gpu_memory(device))
        torch.cuda.reset_peak_memory_stats(device)
        start = time.perf_counter()
        logits = model(x, adj)
        torch.cuda.synchronize(device)
        elapsed = time.perf_counter() - start
        ordinary["passes"].append(dict(seconds=elapsed, peak_allocated_bytes=torch.cuda.max_memory_allocated(device),
                                       peak_reserved_bytes=torch.cuda.max_memory_reserved(device)))
        location["phase"] = "ordinary_logits_validation"
        check_logits(logits, len(x))
        del logits
    times = [p["seconds"] for p in ordinary["passes"]]
    ordinary.update(median_seconds=statistics.median(times), mean_seconds=statistics.mean(times),
                    stdev_seconds=statistics.stdev(times),
                    peak_allocated_bytes=max(p["peak_allocated_bytes"] for p in ordinary["passes"]))

    profiles = result["profile_timing"] = []
    for index in range(cfg["repeats"]):
        location.update(phase="profile_timing", pass_index=index + 1, stage=None, before=gpu_memory(device))
        rows = []
        profiles.append(rows)
        capture = Stages(device, rows, location)
        logits = profiled_forward(model, x, adj, capture)
        capture.resolve_events()
        check_logits(logits, len(x))
        del logits

    location.update(phase="profile_memory", pass_index=1, stage=None, before=gpu_memory(device))
    memory = result["profile_memory"] = dict(resident_before_first_layer=gpu_memory(device), stages=[])
    capture = Stages(device, memory["stages"], location, diagnostic=True)
    logits = profiled_forward(model, x, adj, capture)
    check_logits(logits, len(x))
    del logits
    memory["peak_allocated_bytes"] = max(row["peak_allocated_bytes"] for row in memory["stages"])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--order", type=int, choices=range(1, 8), required=True)
    parser.add_argument("--config", type=Path, default=Path("configs/experiments/ogbn_products_p100_profile.yaml"))
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    cfg = load_yaml(args.config)
    pair = cfg["width_pairs"][args.order - 1]
    cfg["model"].update(hidden_channels=max(pair), branch_widths=[pair, pair.copy()])
    source = Path("source.sha256").read_bytes()

    result = dict(dataset="ogbn-products", weights="random", dtype="float32", order=args.order, config=cfg,
                  host=platform.node(), lsf_job=os.getenv("LSB_JOBID"), lsf_hosts=os.getenv("LSB_HOSTS"),
                  source_manifest_sha256=hashlib.sha256(source).hexdigest(),
                  python=platform.python_version(), torch=str(torch.__version__), cuda=torch.version.cuda,
                  pyg=torch_geometric.__version__, ogb=ogb.__version__, numpy=np.__version__,
                  scipy=scipy.__version__, cpu_threads=torch.get_num_threads())
    location = dict(phase="gpu_environment")
    with args.output.open("x") as stream:
        try:
            measure(args, result, location)
            result["status"] = "ok"
        except RuntimeError as error:
            is_oom = (isinstance(error, torch.cuda.OutOfMemoryError)
                      or any(s in str(error).lower() for s in ("cuda out of memory", "cuda error: out of memory")))
            if not is_oom:
                raise
            result.update(status="cuda_oom", failure=dict(**location, error=str(error),
                                                          traceback=traceback.format_exc()))
            # The allocator state here can differ from the instant of failure after stack unwinding.
            try:
                result["failure"]["memory_after_unwind"] = gpu_memory(torch.device("cuda", 0))
            except RuntimeError as memory_error:
                result["failure"]["memory_query_error"] = str(memory_error)
        finally:
            json.dump(result, stream, indent=2, allow_nan=False)
            stream.write("\n")
    print(result["status"], args.output, flush=True)


if __name__ == "__main__":
    main()
