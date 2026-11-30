"""Technical full-neighborhood inference on staged OGB products data (random weights)."""
import argparse
import json
import os
import platform
import statistics
import time
from pathlib import Path

import numpy as np
import ogb
import scipy.sparse as sp
import torch
import torch_geometric
from ogb.nodeproppred import PygNodePropPredDataset

from gnn_pruning.config import load_yaml
from gnn_pruning.models import build_model


def load_products(root, sample):
    """Use OGB's official feature, bidirectional edge and sales-ranking split readers."""
    folder = root / "ogbn_products"
    if not (folder / "RELEASE_v1.txt").is_file():
        raise FileNotFoundError(f"Stage the OGB v1 raw files in {folder} first")
    raw = folder / "raw"
    for stem in ("edge", "node-feat", "node-label", "num-node-list", "num-edge-list"):
        if not (raw / f"{stem}.csv.gz").is_file():
            raise FileNotFoundError(f"Missing {stem} in {raw}")
    dataset = PygNodePropPredDataset(name="ogbn-products", root=str(root))
    graph = dataset[0]
    n = graph.num_nodes
    if graph.x.shape != (n, 100) or graph.y.numel() != n or dataset.num_classes != 47:
        raise ValueError("Unexpected ogbn-products features, labels or classes")
    if not sample and (n, graph.num_edges) != (2449029, 123718280):
        raise ValueError("Full ogbn-products dimensions do not match OGB")
    split = dataset.get_idx_split()
    indices = torch.cat([split[k] for k in ("train", "valid", "test")])
    if not torch.equal(indices.sort().values, torch.arange(n)):
        raise ValueError("Official split must cover each local vertex exactly once")
    return graph, {k: len(v) for k, v in split.items()}


def mean_adjacency(graph):
    """Build destination-by-source COO with a row sum of one for nonisolated nodes."""
    src, dst = graph.edge_index.numpy()
    n = graph.num_nodes
    csr = sp.csr_matrix((np.ones(len(src), dtype=np.float32), (dst, src)), shape=(n, n))
    degrees = np.asarray(csr.sum(axis=1)).ravel()
    coo = csr.tocoo()
    weights = torch.from_numpy(coo.data / degrees[coo.row])
    indices = torch.from_numpy(np.stack((coo.row, coo.col)).astype(np.int64))
    return torch.sparse_coo_tensor(indices, weights, (n, n)).coalesce()


@torch.inference_mode()
def measure(args):
    cfg = load_yaml(args.config)
    torch.manual_seed(cfg["seed"])
    device = torch.device(args.device)
    graph, split = load_products(args.root, args.sample)
    edge_count = graph.num_edges
    adj = mean_adjacency(graph).to(device)
    x = graph.x.to(device)
    del graph
    architecture = cfg["model"].copy()
    name = architecture.pop("name")
    model = build_model(name, in_channels=x.shape[1], out_channels=47, **architecture).to(device).eval()

    def sync():
        if device.type == "cuda":
            torch.cuda.synchronize(device)

    for _ in range(cfg["warmup"]):
        model(x, adj)
    sync()
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
    times = []
    for _ in range(cfg["repeats"]):
        start = time.perf_counter()
        logits = model(x, adj)
        sync()
        times.append(time.perf_counter() - start)
        if logits.shape != (len(x), 47) or not (torch.isfinite(logits.amin()) & torch.isfinite(logits.amax())).item():
            raise ValueError("Invalid logits")
        del logits
    return dict(dataset="ogbn-products", sample=args.sample, weights="random", config=cfg,
                nodes=len(x), directed_edges=edge_count, split=split, device=str(device),
                gpu=torch.cuda.get_device_name(device) if device.type == "cuda" else None,
                seconds=times, mean_seconds=statistics.mean(times), median_seconds=statistics.median(times),
                stdev_seconds=statistics.stdev(times), peak_allocated_bytes=(
                    torch.cuda.max_memory_allocated(device) if device.type == "cuda" else None),
                python=platform.python_version(), torch=torch.__version__, cuda=torch.version.cuda,
                pyg=torch_geometric.__version__, ogb=ogb.__version__, lsf_job=os.getenv("LSB_JOBID"))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", required=True, type=Path)
    parser.add_argument("--device", required=True, choices=["cpu", "cuda"])
    parser.add_argument("--sample", action="store_true", help="Accept a small local test graph")
    parser.add_argument("--config", type=Path, default=Path("configs/experiments/ogbn_products_p100.yaml"))
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    result = measure(args)
    with args.output.open("x") as stream:
        json.dump(result, stream, indent=2, allow_nan=False)
        stream.write("\n")
    print(json.dumps(result), flush=True)
