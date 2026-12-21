"""Train and benchmark one fresh Dense GraphSAGE checkpoint on one whole A100."""

import argparse
from collections import OrderedDict
from decimal import Decimal
from fractions import Fraction
from itertools import combinations, product
import json
from pathlib import Path
import random
import resource
from statistics import median
import time

import torch
import torch_geometric

from gnn_pruning.config import load_yaml
from gnn_pruning.experiments.flickr_dense import sha, tensors_hash
from gnn_pruning.experiments.neighbor_caps import NeighborPrefixes
from gnn_pruning.experiments.products_operator_order import OperatorPath, decompose, factors_for
from gnn_pruning.experiments.products_series import Batches, Graph, reload_model, schedule_hash, train
from gnn_pruning.models import build_model
from msu270_depth_inputs import check_legacy_mask
from msu270_depth_plan import graph_key
from msu270_replication_inputs import dataset_inputs
from msu270_replication_policy import CountMeasurement, DENSE, POLICIES, atomic, fastest, key, prospective
from run_arxiv_rank_cap import stats
from run_msu270_aa_svd import latency
from run_msu270_depth_scaling import identity, timed
from run_msu270_products import gpu_info
from run_products_week1 import exact_comparison

CONFIG = Path("configs/experiments/msu270_replication_boundary.yaml")
DEVICE = torch.device("cuda", 0)


def seeds_for(point, cfg):
    """Charge one exact-graph measurement or three finite-cap measurements."""
    return [None] if point[2:] == DENSE[2:] else cfg["edge_seeds"]


class GraphCache:
    """Share verified COO matrices across checkpoints and bound GPU residency."""

    def __init__(self, folder, parent, resident, stream):
        self.folder, self.parent, self.dense, self.stream = folder, parent, resident, stream
        folder.mkdir(exist_ok=True)
        self.records = {"all": identity(parent)}
        atomic(folder / "all.json", self.records["all"])
        self.gpu = OrderedDict()
        self.events = []
        self.prefix_seed = None
        self.prefixes = {}

    def resident(self, layer, cap, seed):
        name = graph_key(layer, cap, seed)
        if name == "all":
            return self.dense
        if name in self.gpu:
            self.gpu.move_to_end(name)
            return self.gpu[name][0]
        started = time.perf_counter()
        record, path = self.folder / (name + ".json"), self.folder / (name + ".pt")
        if record.exists():
            matrix = torch.load(path, weights_only=True, map_location="cpu")
            pin = identity(matrix)
            if json.loads(record.read_text()) != pin:
                raise ValueError(f"Shared graph cache failed fingerprint: {name}")
        else:
            if self.prefix_seed != seed:
                self.prefixes.clear()
                self.prefix_seed = seed
            if layer not in self.prefixes:
                self.prefixes[layer] = NeighborPrefixes(self.parent, (seed, *self.stream, layer), 64)
            matrix = self.prefixes[layer].capped(cap)
            pin = identity(matrix)
            tmp = path.with_suffix(".tmp")
            torch.save(matrix, tmp)
            tmp.replace(path)
            atomic(record, pin)
        self.records[name] = pin
        size = matrix.indices().numel() * 8 + matrix.values().numel() * 4
        while self.gpu and sum(entry[1] for entry in self.gpu.values()) + size > 12 * (1 << 30):
            self.gpu.popitem(last=False)
        device_matrix = matrix.to(DEVICE)
        torch.cuda.synchronize()
        self.gpu[name] = (device_matrix, size)
        self.events.append(dict(key=name, seconds=time.perf_counter() - started, bytes=size))
        return device_matrix

    def matrices(self, point, seed):
        return tuple(self.resident(layer, cap, seed) for layer, cap in enumerate(point[2:]))


class Benchmark:
    """Expose one requested aggregate and save each underlying measurement atomically."""

    def __init__(self, cfg, settings, graph, model, graphs, out, checkpoint, env):
        self.cfg, self.settings, self.graph, self.model = cfg, settings, graph, model
        self.graphs, self.out, self.checkpoint, self.env = graphs, out, checkpoint, env
        self.valid = graph.splits["valid"]
        self.truth = graph.y[self.valid].cpu()
        started = time.perf_counter()
        self.factors = [{r: factors_for([spec], [r], DEVICE, torch.float32)[0]
                         for r in cfg["ranks"] if r != "exact"} for spec in decompose(model)]
        torch.cuda.synchronize()
        self.factorization_seconds = time.perf_counter() - started
        self.cutoff = Fraction(cfg["tolerance_pp"]) / 100
        self.records = out / "rows"
        self.records.mkdir(exist_ok=True)

    def path(self, point):
        return OperatorPath(self.model, ("HWA", "HWA"),
                            [table.get(r) for table, r in zip(self.factors, point[:2])]).eval()

    @torch.inference_mode()
    def parity(self, labels, split, legacy=None):
        native = self.model(self.graph.x, self.graph.adj).cpu()
        exact = self.path(DENSE)(self.graph.x, (self.graph.adj,) * 2).cpu()
        comparison = exact_comparison(native, exact, split["valid"],
                                      dict(comparison_chunk=32768, logits_atol=self.cfg["parity_atol"],
                                           logits_rtol=self.cfg["parity_rtol"]))
        atomic(self.out / "parity.json", comparison)
        if not comparison["verified"] or comparison["validation_disagreements"]:
            raise ValueError("Native vs exact full-graph parity gate failed")
        if legacy:
            check_legacy_mask(legacy[0], exact, split, labels, legacy[1])

    @torch.inference_mode()
    def row(self, point, seed, phase):
        path = self.records / f"{key(point)}_{seed}.json"
        if path.exists():
            record = json.loads(path.read_text())
            if (record["point"] != list(point) or record["edge_seed"] != seed
                    or record["checkpoint"] != self.checkpoint or record["gpu_uuid"] != self.env["gpu_uuid"]
                    or record["job"] != self.env["job"]):
                raise ValueError(f"Unverified earlier measurement {path}")
            return record
        started = time.perf_counter()
        matrices = self.graphs.matrices(point, seed)
        forward = self.path(point)
        scores = stats(forward(self.graph.x, matrices)[self.valid], self.truth)
        measured = timed(lambda _: forward(self.graph.x, matrices), self.settings, DEVICE)
        fingerprints = [self.graphs.records[graph_key(layer, cap, seed)]
                        for layer, cap in enumerate(point[2:])]
        record = dict(point=list(point), edge_seed=seed, phase=phase, checkpoint=self.checkpoint,
                      job=self.env["job"], gpu_uuid=self.env["gpu_uuid"], graphs=fingerprints,
                      validation=scores, timing=measured, completed_ns=time.time_ns(),
                      total_seconds=time.perf_counter() - started)
        atomic(path, record)
        return record

    def get(self, point, phase):
        rows = [self.row(point, seed, phase) for seed in seeds_for(point, self.cfg)]
        accuracy = sum(Fraction(r["validation"]["correct"], r["validation"]["count"]) for r in rows) / len(rows)
        seconds = median(Decimal(str(r["timing"]["median_seconds"])) for r in rows)
        return CountMeasurement(accuracy, seconds, self.cutoff)

    @torch.inference_mode()
    def confirm(self, points, grid, seed):
        """Check practically close primary finalists and the grid winner in balanced pairs."""
        checks = []
        rng = random.Random(self.cfg["timing_order_seed"] + seed)
        for a, b in combinations(sorted(set(points), key=key), 2):
            lo, hi = sorted((grid[a].seconds, grid[b].seconds))
            if hi > lo * (1 + Decimal(self.cfg["near_gap_pct"]) / 100):
                continue
            edge_seeds = [None] if a[2:] == b[2:] == DENSE[2:] else self.cfg["edge_seeds"]
            for edge in edge_seeds:
                # The all/all arm has the same adjacency for every finite seed.
                graphs_a, graphs_b = self.graphs.matrices(a, edge), self.graphs.matrices(b, edge)
                model_a, model_b = self.path(a), self.path(b)
                labels = [key(a), key(b)]
                rng.shuffle(labels)
                order = [labels[::1 if i % 2 == 0 else -1]
                         for i in range(self.settings["warmup"] + self.cfg["paired_repeats"])]
                measurements = latency({key(a): lambda: model_a(self.graph.x, graphs_a),
                                        key(b): lambda: model_b(self.graph.x, graphs_b)},
                                       order, self.settings["warmup"])
                checks.append(dict(points=[key(a), key(b)], edge_seed=edge, order=order, timing=measurements))
        atomic(self.out / "paired.json", checks)


def fit(cfg, settings, graph, parent, split, classes, seed, out, pilot):
    """Run the archived Dense trainer and strictly check the earliest best checkpoint."""
    torch.manual_seed(seed)
    architecture = dict(in_channels=graph.x.shape[1], out_channels=classes,
                        hidden_channels=settings["dense_width"], num_layers=2, dropout=settings["dropout"])
    model = build_model("graphsage_zhou", **architecture).to(DEVICE)
    batches = Batches(parent, split["train"], settings["batch_roots"], settings["fanouts"], seed)
    schedule = dict(settings["dense"])
    if pilot:
        schedule.update(updates=cfg["pilot_updates"], evaluate=[0, cfg["pilot_updates"]])
    pin = dict(initial_weights=tensors_hash(model.state_dict()),
               sampled_updates=[1, 2, schedule["updates"]],
               sampler_sha256=schedule_hash(batches.at(i) for i in (1, 2, schedule["updates"])))
    atomic(out / "training_start.json", pin)
    started = time.perf_counter()
    torch.cuda.reset_peak_memory_stats()
    history = train(model, graph, batches.at, schedule, settings, out / "dense", seed)
    fit_record = dict(seconds=time.perf_counter() - started,
                      peak_allocated_bytes=torch.cuda.max_memory_allocated(),
                      peak_reserved_bytes=torch.cuda.max_memory_reserved())
    del model, batches
    path = out / "dense/best.pt"
    base, saved = reload_model(path, DEVICE)
    validation = graph.evaluate(base, "valid")
    first = max(history, key=lambda row: row["validation"]["correct"])
    if saved["update"] != first["update"] or saved["validation"] != first["validation"] or validation != saved["validation"]:
        raise ValueError("Dense reload or validation checkpoint selection differs")
    majority = torch.bincount(graph.y[graph.splits["train"]]).argmax()
    majority_acc = float((graph.y[graph.splits["valid"]] == majority).double().mean())
    quality_floor = settings["dense"]["minimum_validation_accuracy"]
    if classes == 47:
        quality_floor = max(quality_floor, majority_acc + .15)
    receipt = dict(**fit_record, sha256=sha(path), weights=tensors_hash(base.state_dict()), update=saved["update"],
                   validation=validation, architecture=saved["architecture"], quality_floor=quality_floor,
                   below_historical_quality_floor=validation["accuracy"] < quality_floor)
    atomic(out / "training.json", receipt)
    return base, receipt


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dataset", choices=("arxiv", "products"))
    parser.add_argument("seed", type=int)
    parser.add_argument("products", type=Path)
    parser.add_argument("campaign", type=Path)
    parser.add_argument("--arxiv-archive", type=Path)
    parser.add_argument("--pilot", action="store_true")
    args = parser.parse_args()
    cfg = load_yaml(CONFIG)
    if args.seed not in ([16997] if args.pilot else cfg["training_seeds"]):
        raise ValueError("Seed is outside the frozen schedule")
    torch.set_num_threads(8)
    torch.set_num_interop_threads(1)
    env = gpu_info()
    if "A100-SXM4-80GB" not in env["gpu"] or env["total_bytes"] < 79 * (1 << 30):
        raise RuntimeError("The study requires one whole A100 SXM4 80GB")
    env.update(pyg=torch_geometric.__version__, torch_threads=torch.get_num_threads(),
               interop_threads=torch.get_num_interop_threads())
    prefix = "pilot" if args.pilot else str(args.seed)
    out = args.campaign / f"{args.dataset}-{prefix}-job-{env['job']}"
    out.mkdir()
    dataset = cfg["datasets"][args.dataset]
    recipe = load_yaml(dataset["recipe"])
    started = time.perf_counter()
    x, y, split, parent, data, legacy = dataset_inputs(args.dataset, cfg, recipe, args.products,
                                                      args.campaign, args.arxiv_archive)
    graph = Graph(x, parent, y, split, DEVICE)
    assert set(graph.splits) == {"train", "valid"} and int((graph.y >= 0).sum()) == sum(map(len, split.values()))
    setup_seconds = time.perf_counter() - started
    atomic(out / "identity.json", dict(**data, environment=env, dataset=args.dataset, seed=args.seed,
                                       split_counts={k: len(v) for k, v in split.items()}, label_scope=list(split),
                                       settings_sha256=sha(CONFIG), setup_seconds=setup_seconds))
    graphs = GraphCache(args.campaign / f"{args.dataset}-graphs", parent, graph.adj, dataset["stream"])
    model, training = fit(cfg, recipe, graph, parent, split, dataset["classes"], args.seed, out, args.pilot)
    bench = Benchmark(cfg, dataset, graph, model, graphs, out, training["sha256"], env)
    bench.parity(y, split)
    if args.pilot:
        cases = [DENSE, (64, 32, "all", "all"), (64, 32, 16, 4)]
        for p in cases:
            bench.get(p, "pilot")
        if legacy:
            from run_msu270_products import PILOT
            old_path = args.products / "products-checkpoint.pt"
            old, _ = reload_model(old_path, DEVICE)
            old_out = out / "archived"
            old_out.mkdir()
            control = Benchmark(cfg, dataset, graph, old, graphs, old_out, sha(old_path), env)
            control.parity(y, split, legacy=(args.products, legacy))
            for p, edge, expected in PILOT:
                row = control.row(p, edge, "legacy_control")
                if expected is not None and row["validation"]["correct"] != expected:
                    raise ValueError(f"Archived Products control differs: {p}")
    else:
        orders = (tuple(cfg["ranks"]),) * 2 + (tuple(cfg["caps"]),) * 2
        before = time.perf_counter()
        online = prospective(orders, bench.get, Fraction(cfg["tolerance_pp"]), Fraction(cfg["boundary_width_pp"]), out)
        atomic(out / "search_seconds.json", dict(seconds=time.perf_counter() - before))
        grid = {}
        # Group remaining acquisitions by cap pair. Shuffle rank order independently of train and edge streams.
        rng = random.Random(cfg["timing_order_seed"] + args.seed)
        for caps in product(*orders[2:]):
            rank_pairs = list(product(*orders[:2]))
            rng.shuffle(rank_pairs)
            for ranks in rank_pairs:
                p = (*ranks, *caps)
                grid[p] = bench.get(p, "grid")
        assert len(grid) == 256 and len(list(bench.records.glob("*.json"))) == 736
        oracle = fastest(grid, grid[DENSE])
        selected = {online[name]["winner"] for name in POLICIES}
        bench.confirm([oracle, *(p for p in grid if key(p) in selected)], grid, args.seed)
        atomic(out / "dense_end.json", bench_repeat_dense(bench))
    if tensors_hash(model.state_dict()) != training["weights"]:
        raise RuntimeError("Frozen weights changed")
    atomic(out / "completed.json", dict(job=env["job"], wall_seconds=time.perf_counter() - started,
                                        max_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
                                        graphs=graphs.records, graph_events=graphs.events,
                                        factorization_seconds=bench.factorization_seconds))


@torch.inference_mode()
def bench_repeat_dense(bench):
    """Check end-of-allocation Dense timing without changing the frozen choices."""
    path = bench.path(DENSE)
    return timed(lambda _: path(bench.graph.x, (bench.graph.adj,) * 2), bench.settings, DEVICE)


if __name__ == "__main__":
    main()
