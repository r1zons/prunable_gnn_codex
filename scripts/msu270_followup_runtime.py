"""One-device inference and provenance shared by two isolated follow-up runners."""

from collections import Counter, OrderedDict
from contextlib import contextmanager
from itertools import product
from pathlib import Path
import resource
from statistics import mean, median, stdev
import time
from types import SimpleNamespace

import pandas as pd
import torch
import torch_geometric

from gnn_pruning.config import load_yaml
from gnn_pruning.experiments.arxiv_rank_cap import labels_for
from gnn_pruning.experiments.flickr_dense import tensors_hash
from gnn_pruning.experiments.neighbor_caps import NeighborPrefixes
from gnn_pruning.experiments.products_operator_order import OperatorPath, decompose, factors_for
from gnn_pruning.experiments.products_series import reload_model
from msu270_depth_plan import graph_key
from msu270_followup_protocol import DENSE, atomic, checked, file_hash, read
from msu270_replication_inputs import dataset_inputs
from run_arxiv_rank_cap import stats
from run_msu270_depth_scaling import identity

DEVICE = torch.device("cuda", 0)
SETTINGS = Path("configs/experiments/msu270_test_amortization.yaml")
SPLITS = ("train", "valid", "test")


def settings():
    cfg = load_yaml(SETTINGS)
    ref = load_yaml(cfg["reference"])
    return cfg, ref


def environment():
    from run_msu270_products import gpu_info

    torch.set_num_threads(8)
    torch.set_num_interop_threads(1)
    env = gpu_info()
    if "A100-SXM4-80GB" not in env["gpu"] or env["total_bytes"] < 79 * (1 << 30):
        raise RuntimeError("One whole A100 SXM4 80GB is required")
    env.update(pyg=torch_geometric.__version__, torch_threads=torch.get_num_threads(),
               interop_threads=torch.get_num_interop_threads())
    return env


def split_location(dataset, old, products):
    if dataset == "arxiv":
        root = old / "arxiv-data"
        return root, root / "split/time"
    root = products / "products-data/ogbn_products"
    return root, root / "split/sales_ranking"


def official_splits(directory, nodes, expected):
    """Use official IDs and verify their order and the full disjoint partition."""
    splits = {name: torch.from_numpy(pd.read_csv(directory / f"{name}.csv.gz", header=None).to_numpy().ravel())
              for name in SPLITS}
    if (tensors_hash(splits) != expected or
            not torch.equal(torch.cat(tuple(splits.values())).sort().values, torch.arange(nodes))):
        raise ValueError("Official split identity differs")
    return splits


def prepare(dataset, pin, old, products, work, cfg, ref, sizing_pilot=False):
    """Reconstruct validation inputs and build a private, read-only verified graph inventory."""
    work.mkdir()
    started = time.perf_counter()
    checked(products / "env.lock", cfg["environment_lock_sha256"])
    if dataset == "arxiv" and not (old / "arxiv-data/RELEASE_v1.txt").is_file():
        raise FileNotFoundError("Verified read-only Arxiv cache is absent")
    recipe = load_yaml(ref["datasets"][dataset]["recipe"])
    x, y, split, adjacency, info, _ = dataset_inputs(dataset, ref, recipe, products, old, None)
    if info != {"inputs": pin["inputs"], "labels_sha256": pin["labels_sha256"]}:
        raise ValueError("Source data and filtered labels differ")
    _, split_dir = split_location(dataset, old, products)
    splits = official_splits(split_dir, len(x), pin["inputs"]["split_sha256"])
    valid = splits["valid"]
    if not torch.equal(valid, split["valid"]) or identity(adjacency) != pin["graph_pins"]["all"]:
        raise ValueError("Validation indices or full matrix differ")
    common = work / "ready.pt"
    torch.save(dict(x=x, adj=adjacency, valid=valid, truth=y[valid]), common)
    del y, splits
    common_hash = file_hash(common)
    common.chmod(0o444)
    common_seconds = time.perf_counter() - started
    started = time.perf_counter()
    matrices = work / "prepared"
    matrices.mkdir()
    evidence = {}
    stream = ref["datasets"][dataset]["stream"]
    for seed, layer in product(ref["edge_seeds"], range(2)):
        if sizing_pilot and (seed != ref["edge_seeds"][0] or layer != 0):
            continue
        tick = time.perf_counter()
        prefix = NeighborPrefixes(adjacency, (seed, *stream, layer), max(ref["caps"][1:]))
        build = time.perf_counter() - tick
        for cap in ref["caps"][1:]:
            name = graph_key(layer, cap, seed)
            tick = time.perf_counter()
            matrix = prefix.capped(cap)
            pin_matrix = identity(matrix)
            if pin_matrix != pin["graph_pins"][name]:
                raise ValueError(f"Prepared matrix mismatch: {name}")
            leaf = matrices / f"{name}.pt"
            torch.save(matrix, leaf)
            leaf.chmod(0o444)
            evidence[name] = dict(pin=pin_matrix, bytes=leaf.stat().st_size,
                                  prefix_seconds=build, seconds=time.perf_counter() - tick)
            build = 0.0
            del matrix
        del prefix
    matrices.chmod(0o555)
    atomic(work / "ready.json", dict(dataset=dataset, common_sha256=common_hash, common_bytes=common.stat().st_size,
                                    common_seconds=common_seconds, prepared_seconds=time.perf_counter()-started,
                                    prepared_bytes=sum(r["bytes"] for r in evidence.values()), prepared=evidence,
                                    source_pin=pin["inputs"]["split_sha256"], host_rss_kib=rss(),
                                    pilot=sizing_pilot))


def rss():
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss


def sync():
    torch.cuda.synchronize(DEVICE)


class Meter:
    """Exclusive leaf timings plus an independently measured outer interval."""

    def __init__(self):
        self.stages = Counter()
        self.calls = Counter()
        self.active = None

    @contextmanager
    def stage(self, name):
        if self.active is not None:
            raise RuntimeError(f"Overlapping cost stages: {self.active} and {name}")
        self.active = name
        tick = time.perf_counter()
        try:
            yield
        finally:
            self.stages[name] += time.perf_counter() - tick
            self.active = None

    def summary(self, elapsed):
        accounted = sum(self.stages.values())
        if accounted > elapsed + 1e-8:
            raise ValueError("Stage accounting exceeds enclosing timer")
        return dict(cost_seconds=elapsed, stages=dict(self.stages), residual_seconds=elapsed-accounted,
                    forward_counts=dict(self.calls))


class Runtime:
    """Frozen inputs and caches owned by exactly one worker."""

    def __init__(self, dataset, model_ref, data_ref, old, work, cfg, ref):
        tick = time.perf_counter()
        ready = read(work / "ready.json")
        if ready["source_pin"] != data_ref["inputs"]["split_sha256"] or ready["dataset"] != dataset:
            raise ValueError("Validation input receipt mismatch")
        if (work / "ready.pt").stat().st_size != ready["common_bytes"]:
            raise ValueError("Common staging file size changed")
        raw = torch.load(work / "ready.pt", map_location="cpu", weights_only=True, mmap=True)
        setup_load = time.perf_counter() - tick
        tick = time.perf_counter()
        self.parent, self.truth, self.valid_cpu = raw["adj"], raw["truth"], raw["valid"]
        self.features, self.full = raw["x"].to(DEVICE), self.parent.to(DEVICE)
        self.valid = self.valid_cpu.to(DEVICE)
        sync()
        setup_device = time.perf_counter() - tick
        tick = time.perf_counter()
        path = old / model_ref["folder"] / "dense/best.pt"
        self.model, saved = reload_model(checked(path, model_ref["sha256"]), DEVICE)
        if (saved["architecture"] != model_ref["architecture"] or
                tensors_hash(self.model.state_dict()) != model_ref["weights"]):
            raise ValueError("Reloaded checkpoint does not match the two archived fingerprints")
        if self.model.branch_widths != ((128, 128), (128, 128)):
            raise ValueError("Invalid branch widths")
        sync()
        self.setup = dict(cpu_load_seconds=setup_load, device_transfer_seconds=setup_device,
                          model_reload_seconds=time.perf_counter()-tick)
        self.ready, self.ref_cfg, self.ds_cfg = ready, ref, ref["datasets"][dataset]
        self.data_ref, self.work, self.cfg = data_ref, work, cfg
        self.model_ref = model_ref

    def session(self, condition, meter):
        """Create fresh factor and adjacency caches under the requested condition."""
        return Inference(self, condition, meter)


class Inference:
    """Lazily prepare only requested ranks and graph matrices."""

    def __init__(self, data, condition, meter):
        self.data, self.condition, self.meter = data, condition, meter
        self.gpu, self.prefixes, self.spectra, self.factors = OrderedDict(), {}, {}, {}
        self.graph_events = []
        self.prepared_bytes = 0
        self.max_resident_bytes = 0

    def resident(self, layer, cap, seed):
        if cap == "all":
            return self.data.full
        name = graph_key(layer, cap, seed)
        if name in self.gpu:
            self.gpu.move_to_end(name)
            return self.gpu[name][0]
        if self.condition == "prepared":
            with self.meter.stage("prepared_lookup_and_load"):
                path = self.data.work / "prepared" / (name + ".pt")
                if path.stat().st_size != self.data.ready["prepared"][name]["bytes"]:
                    raise ValueError(f"Invalid prepared graph size {name}")
                matrix = torch.load(path, weights_only=True, map_location="cpu", mmap=True)
                self.prepared_bytes += path.stat().st_size
        else:
            stream = self.data.ds_cfg["stream"]
            group = (layer, seed)
            if group not in self.prefixes:
                with self.meter.stage("prefix_generation"):
                    self.prefixes[group] = NeighborPrefixes(self.data.parent, (seed, *stream, layer), 64)
            with self.meter.stage("compact_coo_and_normalization"):
                matrix = self.prefixes[group].capped(cap)
        with self.meter.stage("graph_verification"):
            pin = identity(matrix)
            if pin != self.data.data_ref["graph_pins"][name]:
                raise ValueError(f"Graph identity differs: {name}")
        size = matrix.indices().numel() * 8 + matrix.values().numel() * 4
        with self.meter.stage("graph_transfer"):
            while self.gpu and sum(entry[1] for entry in self.gpu.values()) + size > self.data.cfg["gpu_cap_cache_gib"]*(1 << 30):
                self.gpu.popitem(last=False)
            device = matrix.to(DEVICE)
            sync()
            self.gpu[name] = (device, size)
            self.max_resident_bytes = max(self.max_resident_bytes, sum(entry[1] for entry in self.gpu.values()))
        self.graph_events.append(dict(key=name, identity=pin, origin=self.condition, bytes=size))
        return device

    def build(self, point, seed):
        graphs = tuple(self.resident(layer, cap, seed) for layer, cap in enumerate(point[2:]))
        factors = []
        for layer, rank in enumerate(point[:2]):
            if rank != "exact" and layer not in self.spectra:
                with self.meter.stage("cpu_fp64_svd"):
                    self.spectra[layer] = decompose(SimpleNamespace(layers=[self.data.model.layers[layer]]))[0]
            if rank != "exact" and (layer, rank) not in self.factors:
                with self.meter.stage("factor_conversion_and_transfer"):
                    self.factors[layer, rank] = factors_for([self.spectra[layer]], [rank], DEVICE, torch.float32)[0]
                    sync()
            factors.append(self.factors.get((layer, rank)))
        with self.meter.stage("operator_materialization"):
            path = OperatorPath(self.data.model, ("HWA", "HWA"), factors).eval()
        return path, graphs

    @torch.inference_mode()
    def score(self, point, seed):
        path, graphs = self.build(point, seed)
        with self.meter.stage("validation"):
            value = stats(path(self.data.features, graphs)[self.data.valid], self.data.truth)
            sync()
        self.meter.calls["validation"] += 1
        return value

    @torch.inference_mode()
    def latency(self, point, seed):
        path, graphs = self.build(point, seed)
        return timings(lambda: path(self.data.features, graphs), self.data.ds_cfg, self.meter)


@torch.inference_mode()
def timings(forward, cfg, meter):
    """Use synchronized raw pass durations under the archived warmup and repeat counts."""
    with meter.stage("warmups"):
        sync()
        warm = [single_pass(forward) for _ in range(cfg["warmup"])]
    with meter.stage("timed_forwards"):
        samples = [single_pass(forward) for _ in range(cfg["repeats"])]
    meter.calls["warmups"] += len(warm)
    meter.calls["timed"] += len(samples)
    return dict(warmup_seconds=warm, seconds=samples, median_seconds=median(samples),
                mean_seconds=mean(samples), stdev_seconds=stdev(samples))


def single_pass(forward):
    start = time.perf_counter()
    forward()
    sync()
    return time.perf_counter() - start


@torch.inference_mode()
def parity(data):
    from run_products_week1 import exact_comparison

    exact = OperatorPath(data.model, ("HWA", "HWA")).eval()
    native = data.model(data.features, data.full).cpu()
    wrapped = exact(data.features, (data.full, data.full)).cpu()
    comparison = exact_comparison(native, wrapped, data.valid_cpu,
                                  dict(comparison_chunk=32768, logits_atol=data.ref_cfg["parity_atol"],
                                       logits_rtol=data.ref_cfg["parity_rtol"]))
    if not comparison["verified"] or comparison["validation_disagreements"]:
        raise ValueError(f"Dense parity failed: {comparison}")
    return comparison


def test_truth(dataset, old, products, data):
    """Called only by the gated scorer; keep label values and official IDs local."""
    root, directory = split_location(dataset, old, products)
    pin = data.data_ref["inputs"]
    split = official_splits(directory, len(data.features), pin["split_sha256"])
    if not torch.equal(data.valid_cpu, split["valid"]):
        raise ValueError("Test reader disagrees on the validation ordering")
    label = root / "raw/node-label.csv.gz"
    if dataset == "products":
        checked(label, pin["raw_sha256"]["raw/node-label.csv.gz"])
    else:
        import gzip
        from hashlib import sha256
        with gzip.open(label, "rb") as stream:
            actual = sha256(stream.read()).hexdigest()
        if actual != pin["official_members"]["arxiv/raw/node-label.csv"]["sha256"]:
            raise ValueError("Official Arxiv label file changed")
    ids = split["test"]
    truth = labels_for(root, ids, len(data.features), data.ds_cfg["classes"])
    return ids.to(DEVICE), truth, tensors_hash({"test": ids})
