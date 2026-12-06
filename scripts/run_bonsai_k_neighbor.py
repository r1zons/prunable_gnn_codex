"""Measure K-Neighbor baselines and compare frozen finalists on a single P100."""

from collections import defaultdict
from itertools import product
import os
from pathlib import Path
import platform
import resource
import statistics
import subprocess
import time
from types import SimpleNamespace

import numpy as np
import pandas as pd
from scipy import sparse
import torch

from gnn_pruning.config import load_yaml
from gnn_pruning.experiments.arxiv_rank_cap import labels_for, load_inputs
from gnn_pruning.experiments.flickr_dense import sha, tensors_hash
from gnn_pruning.experiments.k_neighbor import KNeighbor
from gnn_pruning.experiments.neighbor_caps import NeighborPrefixes
from gnn_pruning.experiments.products_operator_order import OperatorPath, decompose, factors_for
from gnn_pruning.experiments.products_series import Graph, reload_model
from run_arxiv_rank_cap import DEVICE, read, save
from run_products_inference import load_products, mean_adjacency, ogb, torch_geometric
from run_products_onehop import score_logits
from run_products_week1 import exact_comparison
from run_products_week2 import timing_summary

EXPERIMENT = Path("research/experiments/bonsai_k_neighbor_20261207")
DENSE = "exact-exact-all-all"


def checked(path, expected):
    if sha(path) != expected:
        raise ValueError(f"Hash mismatch: {path}")


def pieces(key):
    return tuple(part if part in {"all", "exact"} else int(part) for part in key.split("-"))


def symmetric_grid(cfg):
    return {f"{rank}-{rank}-{cap}-{cap}" for rank, cap in product(cfg["ranks"], cfg["caps"])}


def topology(parent):
    """Check undirected support once and describe the Dense weighting."""
    rows, cols = parent.indices().numpy()
    counts = np.bincount(rows, minlength=parent.size(0))
    indptr = np.r_[0, counts.cumsum()]
    csr = sparse.csr_matrix((np.ones(len(cols), dtype=np.bool_), cols, indptr), shape=parent.shape)
    if (csr != csr.T).nnz:
        raise ValueError("K-Neighbor requires symmetric parent support")
    weights = parent.values().numpy()
    weighted = loops = 0
    for start in range(0, len(rows), 2_000_000):
        rows_block = rows[start:start+2_000_000]
        sl = slice(start, start+len(rows_block))
        weighted += int((~np.isclose(weights[sl], 1/counts[rows_block], rtol=1e-5, atol=1e-10)).sum())
        loops += int(np.count_nonzero(rows_block == cols[sl]))
    return dict(nonuniform_entries=weighted, self_loops=loops, isolated=int((counts == 0).sum()))


class Inputs:
    """Load historical validation inputs and expose test labels by a separate callable."""

    def __init__(self, dataset, expected, cfg):
        started = time.perf_counter()
        if dataset == "arxiv":
            root = Path("arxiv-data")
            recipe = load_yaml("configs/experiments/ogbn_arxiv_rank_cap.yaml")["dataset"]
            x, parent, split, info = load_inputs(root, recipe)
            for item in ("split_sha256", "graph_sha256", "feature_sha256", "archive_sha256"):
                assert info[item] == expected[item]
            self.valid_truth = labels_for(root, split["valid"], len(x), recipe["classes"])
            self.test_truth = lambda: labels_for(root, split["test"], len(x), recipe["classes"])
        else:
            root = Path("products-data")
            checked(root/"ogbn_products/processed/geometric_data_processed.pt", expected["cache_sha256"])
            data, counts = load_products(root, sample=False)
            split_path = root/"ogbn_products/split/sales_ranking"
            split = {name: torch.from_numpy(pd.read_csv(split_path/(name+".csv.gz"), header=None)
                                           .to_numpy().ravel()) for name in counts}
            assert tensors_hash(split) == expected["split_sha256"]
            x, parent, labels = data.x, mean_adjacency(data), data.y.reshape(-1)
            del data
            self.valid_truth = labels[split["valid"]]
            self.test_truth = lambda: labels[split["test"]]
        checkpoint = Path(f"{dataset}-checkpoint.pt")
        checked(checkpoint, expected["checkpoint_sha256"])
        self.base, _ = reload_model(checkpoint, DEVICE)
        assert tensors_hash(self.base.state_dict()) == expected["tensor_sha256"]
        assert self.base.branch_widths == ((128, 128), (128, 128))
        assert x.dtype == torch.float32 and len(x) == expected["nodes"]
        assert parent._nnz() == expected["edges"]
        assert {k: len(v) for k, v in split.items()} == expected["split_counts"]
        self.dataset, self.cfg, self.expected = dataset, cfg, expected
        self.x, self.parent, self.split = x.to(DEVICE), parent, split
        self.valid = split["valid"].to(DEVICE)
        self.setup_seconds = time.perf_counter()-started
        started = time.perf_counter()
        self.topology = topology(parent)
        self.topology_seconds = time.perf_counter()-started
        started = time.perf_counter()
        self.factors = [{rank: factors_for([spec], [rank], DEVICE, torch.float32)[0]
                         for rank in cfg["ranks"] if rank != "exact"} for spec in decompose(self.base)]
        torch.cuda.synchronize()
        self.factorization_seconds = time.perf_counter()-started
        self.kn = {}
        self.graph_evidence = {}
        self.internal = {}

    def model(self, key):
        ranks = pieces(key)[:2]
        return OperatorPath(self.base, ("HWA", "HWA"),
                            [params.get(rank) for params, rank in zip(self.factors, ranks)]).eval()

    def kn_graph(self, seed, cap):
        index = (seed, cap)
        if index not in self.graph_evidence:
            raise ValueError(f"Missing reusable K-Neighbor graph for {index}")
        return self.kn[seed].pair(cap)

    def prepare_kn(self, seed, caps):
        start = time.perf_counter()
        self.kn[seed] = KNeighbor(self.parent, caps, seed)
        prefix_seconds = time.perf_counter()-start
        for cap in caps:
            start = time.perf_counter()
            matrix, duplicate = self.kn[seed].pair(cap)
            assert matrix is duplicate
            degree = np.bincount(matrix.indices()[0].numpy(), minlength=len(self.x))
            self.graph_evidence[seed,cap] = dict(seed=seed, cap=cap, edges=matrix._nnz(),
                                               max_degree=int(degree.max()),
                                               above_k=int((degree > cap).sum()),
                                               isolated=int((degree == 0).sum()),
                                               sha256=tensors_hash({"indices": matrix.indices(),
                                                                    "values": matrix.values()}),
                                               graph_seconds=time.perf_counter()-start,
                                               prefix_seconds=prefix_seconds if cap == caps[0] else 0)
        self.kn[seed].prefixes = None

    def matrices(self, identity, seed):
        family, key = identity.split("/", 1)
        caps = pieces(key)[2:]
        if caps == ("all", "all"):
            return self.parent, self.parent
        if family == "kn":
            return self.kn_graph(seed, caps[0])
        values = []
        for layer, cap in enumerate(caps):
            if cap == "all":
                matrix = self.parent
            else:
                index = layer, cap, seed
                if index not in self.internal:
                    rng_key = (seed, *self.cfg["prefix_key"], layer)
                    self.internal[index] = NeighborPrefixes(self.parent, rng_key, 64).capped(cap)
                matrix = self.internal[index]
            values.append(matrix)
        return tuple(values)


def on_gpu(matrices):
    """Only one condition is resident, and a shared graph is transferred once."""
    first, second = matrices
    first_gpu = first.to(DEVICE)
    return first_gpu, first_gpu if first is second else second.to(DEVICE)


@torch.inference_mode()
def dense_control(data, archived):
    matrices = on_gpu((data.parent, data.parent))
    native = data.base(data.x, matrices[0]).cpu()
    model = data.model(DENSE)
    wrapped = model(data.x, matrices).cpu()
    parity = exact_comparison(native, wrapped, data.split["valid"],
                              dict(comparison_chunk=32768, logits_atol=5e-5, logits_rtol=1e-4))
    scores, flags = score_logits(wrapped, data.split["valid"], data.valid_truth)
    assert parity["verified"] and parity["validation_disagreements"] == 0
    assert scores["correct"] == archived["validation"]["correct"]
    if data.dataset == "products":
        with np.load("products-control.npz", allow_pickle=False) as archive:
            assert np.array_equal(flags, archive["valid_dense"])
        parity["historical_correctness_mask_equal"] = True
    del native, wrapped
    timing = Graph.timing(SimpleNamespace(x=data.x, adj=matrices, device=DEVICE,
                                          sync=torch.cuda.synchronize), model, data.cfg)
    return dict(validation=scores, timing=timing, parity=parity)


@torch.inference_mode()
def measure_grid(data, archive, out):
    """Read deterministic full-graph points and measure every finite rank/seed."""
    keys = symmetric_grid(data.cfg)
    points = {}
    folder = out/"new"
    folder.mkdir(exist_ok=True)
    for key in sorted(keys):
        if pieces(key)[2] == "all":
            points[key] = archive[key]
    finite = [k for k in data.cfg["caps"] if k != "all"]
    for seed in data.cfg["seeds"]:
        data.prepare_kn(seed, finite)
        for cap in finite:
            graphs = on_gpu(data.kn_graph(seed, cap))
            resident = SimpleNamespace(x=data.x, adj=graphs, device=DEVICE, sync=torch.cuda.synchronize)
            for rank in data.cfg["ranks"]:
                key = f"{rank}-{rank}-{cap}-{cap}"
                evidence = data.graph_evidence[seed,cap]
                receipt = folder/f"{key}-{seed}.json"
                if receipt.exists():
                    row = read(receipt)
                    assert row["graph_sha256"] == evidence["sha256"]
                else:
                    start = time.perf_counter()
                    model = data.model(key)
                    validation, _ = score_logits(model(data.x, graphs), data.valid, data.valid_truth)
                    scoring = time.perf_counter()-start
                    timing = Graph.timing(resident, model, data.cfg)
                    row = dict(seed=seed, edges=[evidence["edges"]]*2, validation=validation,
                               timing=timing, graph_sha256=evidence["sha256"], scoring_seconds=scoring,
                               seconds=time.perf_counter()-start, job=os.environ["LSB_JOBID"])
                    save(receipt, row)
                points.setdefault(key, dict(cases=[], origin="new"))["cases"].append(row)
            del graphs, resident
    for row in points.values():
        row["median_seconds"] = statistics.median(case["timing"]["median_seconds"] for case in row["cases"])
        row["accuracy"] = statistics.mean(case["validation"]["accuracy"] for case in row["cases"])
    assert set(points) == keys
    return points


def pick(points, keys, dense, tolerance_pp):
    """Raw latency minimum among points passing the fixed validation tolerance."""
    reference = dense["validation"]
    valid = []
    for key in keys:
        observations = [case["validation"] for case in points[key]["cases"]]
        n = len(observations)
        assert all(row["count"] == reference["count"] for row in observations)
        loss = n*reference["correct"] - sum(row["correct"] for row in observations)
        if 100*loss <= tolerance_pp*n*reference["count"]:
            valid.append(key)
    return min(valid, key=lambda key: (points[key]["median_seconds"], -points[key]["accuracy"], key))


@torch.inference_mode()
def common_timing(data, identities, out):
    """Rotate finalist order each round, keeping transfers outside synchronized timings."""
    graphs_sampled = any(pieces(name.split("/")[1])[2:] != ("all", "all") for name in identities)
    models = {name: data.model(name.split("/")[1]) for name in identities}
    sessions = []
    for seed in data.cfg["seeds"] if graphs_sampled else [None]:
        by_name = defaultdict(list)
        peak = defaultdict(int)
        rounds = []
        for step in range(-data.cfg["warmup"], data.cfg["paired_repeats"]):
            offset = step % len(identities)
            order = identities[offset:] + identities[:offset]
            timing = {}
            for name in order:
                graphs = on_gpu(data.matrices(name, seed))
                torch.cuda.synchronize()
                torch.cuda.reset_peak_memory_stats(DEVICE)
                start = time.perf_counter()
                models[name](data.x, graphs)
                torch.cuda.synchronize()
                value = time.perf_counter()-start
                if step >= 0:
                    by_name[name].append(value)
                    peak[name] = max(peak[name], torch.cuda.max_memory_allocated(DEVICE))
                    timing[name] = value
                del graphs
                torch.cuda.empty_cache()
            if step >= 0:
                rounds.append(dict(order=order, seconds=timing))
        sessions.append(dict(seed=seed, rounds=rounds,
                             timing={name: timing_summary(by_name[name], peak[name]) for name in identities}))
        data.internal.clear()
    save(out/"paired.json", sessions)


@torch.inference_mode()
def evaluate_test(data, fixed, archive, out):
    """Only frozen identities can request official test scoring."""
    results = {}
    labels = None
    ids = data.split["test"].to(DEVICE)
    for identity in fixed:
        family, key = identity.split("/")
        seeds = [None] if pieces(key)[2:] == ("all", "all") else data.cfg["seeds"]
        if family == "cap" and key in archive:
            stored = archive[key]
            assert [row["seed"] for row in stored] == seeds
            for row, seed in zip(stored, seeds):
                graphs = data.matrices(identity, seed)
                if "edges" in row:
                    assert row["edges"] == [a._nnz() for a in graphs]
            results[identity] = dict(origin="archive", cases=stored)
            continue
        if labels is None:
            labels = data.test_truth()
        cases = []
        for seed in seeds:
            graphs = on_gpu(data.matrices(identity, seed))
            score, _ = score_logits(data.model(key)(data.x, graphs), ids, labels)
            cases.append(dict(seed=seed, edges=[a._nnz() for a in graphs], **score))
            del graphs
            torch.cuda.empty_cache()
        results[identity] = dict(origin="new", cases=cases)
    save(out/"test.json", results)


def run(dataset, cfg, archive):
    out = Path("run")/dataset
    out.mkdir(parents=True, exist_ok=True)
    if (out/"completed.json").exists():
        return
    data = Inputs(dataset, archive["identity"], cfg)
    started = time.perf_counter()
    dense = dense_control(data, archive["points"][DENSE]["cases"][0])
    if not (out/"dense.json").exists():
        save(out/"dense.json", dense)
    print(dataset, "dense verified", flush=True)
    points = measure_grid(data, archive["points"], out)
    selection_seconds = time.perf_counter()-started
    save(out/"points.json", points)
    cap_only = [k for k in points if pieces(k)[:2] == ("exact", "exact")]
    methods = {name: dict(identity="cap/"+row["configuration"], logical=row["evaluations"])
               for name, row in archive["methods"].items()}
    for name, keys in (("kn_only", cap_only), ("kn_svd", points)):
        key = pick(points, keys, dense, cfg["tolerance_pp"])
        family = "cap" if pieces(key)[2:] == ("all", "all") else "kn"
        methods[name] = dict(identity=f"{family}/{key}", logical=len(keys))
    if dataset == "products":
        methods["historical_svd"] = dict(identity="cap/64-32-all-all", logical=None)
    fixed = list(dict.fromkeys(row["identity"] for row in methods.values()))
    save(out/"selection.json", dict(methods=methods, fixed=fixed, points_sha256=sha(out/"points.json")))
    print(dataset, methods, flush=True)
    if not (out/"paired.json").exists():
        common_timing(data, fixed, out)
    if not (out/"test.json").exists():
        evaluate_test(data, fixed, archive["test"], out)
    save(out/"completed.json", dict(selection_sha256=sha(out/"selection.json"), test_sha256=sha(out/"test.json"),
                                    paired_sha256=sha(out/"paired.json"), setup_seconds=data.setup_seconds,
                                    graph_check_seconds=data.topology_seconds, topology=data.topology,
                                    graphs=list(data.graph_evidence.values()),
                                    selection_seconds=selection_seconds, factorization_seconds=data.factorization_seconds,
                                    max_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
                                    job=os.environ["LSB_JOBID"]))
    print(dataset, "complete", flush=True)


if __name__ == "__main__":
    if torch.cuda.device_count() != 1 or "P100" not in torch.cuda.get_device_name(DEVICE):
        raise RuntimeError("One visible Tesla P100 is required")
    root = Path("run")
    root.mkdir(exist_ok=True)
    identity = dict(host=platform.node(), gpu=torch.cuda.get_device_name(DEVICE),
                    visible=os.environ.get("CUDA_VISIBLE_DEVICES"), torch=str(torch.__version__),
                    cuda=torch.version.cuda, python=platform.python_version(), pyg=torch_geometric.__version__,
                    ogb=ogb.__version__, source_sha256=sha(Path("source.sha256")),
                    inventory=subprocess.check_output(["nvidia-smi", "--query-gpu=index,name,uuid,driver_version",
                                                       "--format=csv,noheader"], text=True).splitlines())
    save(root/"environment.json", identity)
    settings = load_yaml("configs/experiments/bonsai_k_neighbor.yaml")
    archive = read(EXPERIMENT/"ARCHIVE.json")
    for dataset in ("arxiv", "products"):
        run(dataset, {**settings, **settings["datasets"][dataset]}, archive[dataset])
        torch.cuda.empty_cache()
