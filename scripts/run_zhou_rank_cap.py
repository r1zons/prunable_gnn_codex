"""Pilot, benchmark, and test rank/cap combinations on frozen Zhou GNNs."""

import os
from itertools import product
import json
from pathlib import Path
import platform
import statistics
import sys
import time
from types import SimpleNamespace

import pandas as pd
import torch

from gnn_pruning.config import load_yaml
from gnn_pruning.experiments.flickr_dense import sha, tensors_hash, write
from gnn_pruning.experiments.neighbor_caps import NeighborPrefixes
from gnn_pruning.experiments.products_operator_order import OperatorPath, decompose, factors_for
from gnn_pruning.experiments.products_series import Graph, reload_model
from run_flickr_zhou_dense import load_dataset, normalize, sparse
from run_products_inference import load_products, mean_adjacency
from run_products_week1 import exact_comparison, is_oom
from run_products_week2 import paired_timing
from run_products_onehop import score_logits


DENSE = ("exact", "exact", "all", "all")
CFG = Path("configs/experiments/zhou_rank_cap.yaml")
DEVICE = torch.device("cuda", 0)


def read(path):
    return json.loads(path.read_text())


def put(path, data):
    """Atomically publish a complete row, retaining previous accepted work."""
    tmp = path.with_suffix(f".{os.environ['LSB_JOBID']}.tmp")
    write(tmp, data)
    assert not path.exists()
    tmp.replace(path)


def key(condition, seed=None):
    """Stable key for one configuration or one sampling repetition."""
    text = "-".join(map(str, condition))
    return f"{text}-{seed}" if seed is not None else text


def supported_seed(condition, seed):
    return seed if condition[2:] != ("all", "all") else None


class Dataset:
    """One graph and two checkpoint-aligned inference views."""

    def __init__(self, dataset, cfg, out, *, job_id=None):
        self.dataset, self.cfg = dataset, cfg[dataset]
        self.seeds = cfg["seeds"]
        self.timing_cfg = {**self.cfg, "paired_repeats": cfg["paired_repeats"]}
        self.provenance = dict(dataset=dataset, host=platform.node(),
                               job=os.environ["LSB_JOBID"] if job_id is None else job_id,
                               gpu=torch.cuda.get_device_name(DEVICE), torch=str(torch.__version__),
                               cuda=torch.version.cuda, source_manifest_sha256=sha(Path("source.sha256")))
        started = time.perf_counter()
        if dataset == "products":
            root = Path("products-data")
            assert sha(root / "ogbn_products/processed/geometric_data_processed.pt") == self.cfg["data"]
            data, counts = load_products(root, sample=False)
            splits = {name: torch.from_numpy(pd.read_csv(
                root / "ogbn_products/split/sales_ranking" / (name + ".csv.gz"), header=None).to_numpy().ravel())
                      for name in counts}
            assert tensors_hash(splits) == self.cfg["split"]
            matrix = mean_adjacency(data)
            self.parents = {"full": matrix}
            self.validation_view = "full"
            self.x, self.y = data.x.to(DEVICE), data.y.reshape(-1)
            self.valid, self.test = splits["valid"], splits["test"]
            self.prior_mask = Path("products-control.npz")
            self.provenance.update(split=counts, split_sha256=self.cfg["split"], cache_sha256=self.cfg["data"])
        else:
            features, labels, _, val, full, split = load_dataset(Path("flickr-data"), out)
            previous = read(Path("research/experiments/flickr_zhou_dense_20261122/RESULTS.json"))
            manifest = read(out / "data.json")
            for name in ("hashes", "split_counts", "nnz", "feature_fit_nodes", "scaler_sha256"):
                assert manifest[name] == previous["dataset"][name]
            self.parents = {name: sparse(normalize(matrix), "cpu")
                            for name, matrix in (("validation", val), ("full", full))}
            self.validation_view = "validation"
            self.x, self.y = torch.from_numpy(features).to(DEVICE), torch.from_numpy(labels)
            self.valid, self.test = (torch.from_numpy(split[name]) for name in ("va", "te"))
            self.prior_mask = None
            self.provenance.update(data_manifest=manifest,
                                   split_sha256=tensors_hash({name: torch.from_numpy(ids) for name, ids in split.items()}))
        leaf = Path(dataset + "-checkpoint.pt")
        assert sha(leaf) == self.cfg["checkpoint"]
        self.base, _ = reload_model(leaf, DEVICE)
        self.weight_hash = tensors_hash(self.base.state_dict())
        if dataset == "products":
            assert self.weight_hash == self.cfg["weights"]
        self.provenance.update(checkpoint_sha256=sha(leaf), tensor_sha256=self.weight_hash,
                               architecture=self.base.export_architecture_config(), nodes=len(self.x),
                               original_edges={name: matrix._nnz() for name, matrix in self.parents.items()})
        assert self.x.dtype == torch.float32 and len(self.valid) == self.cfg["count"]
        self.valid_gpu = self.valid.to(DEVICE)
        self.valid_truth = self.y[self.valid]
        torch.cuda.synchronize()
        self.provenance["setup_seconds"] = time.perf_counter() - started
        started = time.perf_counter()
        spectra = decompose(self.base)
        self.factors = [{rank: factors_for([spec], (rank,), DEVICE, torch.float32)[0]
                         for rank in self.cfg["ranks"] if rank != "exact"} for spec in spectra]
        torch.cuda.synchronize()
        self.provenance["factorization_seconds"] = time.perf_counter() - started
        self.graph_seconds = 0.
        self.cache_seed = None
        self.prefixes = {}
        self.cache = {}

    def model(self, condition):
        depth = len(self.base.layers)
        if len(condition) != 2 * depth:
            raise ValueError("Expected one rank and cap per layer")
        ranks = condition[:depth]
        return OperatorPath(self.base, ("HWA",) * depth,
                            tuple(factors.get(rank) for factors, rank in zip(self.factors, ranks))).eval()

    def cpu_matrix(self, view, layer, cap, seed):
        if cap == "all":
            return self.parents[view]
        if seed != self.cache_seed:
            self.prefixes.clear()
            self.cache.clear()
            self.cache_seed = seed
        item = view, layer, cap
        if item not in self.cache:
            started = time.perf_counter()
            prefix_key = view, layer
            if prefix_key not in self.prefixes:
                identifiers = (seed, int(self.dataset == "flickr"), int(view == "full"), layer)
                self.prefixes[prefix_key] = NeighborPrefixes(self.parents[view], identifiers, 64)
            self.cache[item] = self.prefixes[prefix_key].capped(cap)
            self.graph_seconds += time.perf_counter() - started
        return self.cache[item]

    def matrices(self, view, caps, seed, cache=None):
        """Transfer each graph at most once inside an evaluation or timing pair."""
        cache = {} if cache is None else cache
        values = []
        for layer, cap in enumerate(caps):
            idx = (view, "all") if cap == "all" else (view, layer, cap, seed)
            if idx not in cache:
                cache[idx] = self.cpu_matrix(view, layer, cap, seed).to(DEVICE)
            values.append(cache[idx])
        return tuple(values)

    def inputs(self, matrices):
        return SimpleNamespace(x=self.x, adj=matrices, device=DEVICE, sync=torch.cuda.synchronize)

    def edges(self, caps, seed):
        """Per-view nnz derived from the exact prefix construction."""
        result = {}
        for view in self.parents:
            matrices = [self.cpu_matrix(view, layer, cap, seed) for layer, cap in enumerate(caps)]
            result[view] = [matrix._nnz() for matrix in matrices]
            for matrix, cap in zip(matrices, caps):
                assert matrix._nnz() <= self.parents[view]._nnz()
                if cap != "all":
                    assert matrix._nnz() <= len(self.x) * cap
        return result

    @torch.inference_mode()
    def row(self, condition, seed, timing_matrices=None, quality_matrices=None):
        model = self.model(condition)
        if quality_matrices is None:
            quality_matrices = self.matrices(self.validation_view, condition[2:], seed)
        stats, _ = score_logits(model(self.x, quality_matrices), self.valid_gpu, self.valid_truth)
        del quality_matrices
        if timing_matrices is None:
            timing_matrices = self.matrices("full", condition[2:], seed)
        timing = Graph.timing(self.inputs(timing_matrices), model, self.timing_cfg)
        return dict(validation=stats, timing=timing)


@torch.inference_mode()
def parity(data):
    """Check all logits and the available prior validation evidence."""
    matrix = data.matrices(data.validation_view, ("all", "all"), None)
    canonical = data.base(data.x, matrix[0]).cpu()
    wrapped = data.model(DENSE)(data.x, matrix).cpu()
    cfg = dict(comparison_chunk=32768, logits_atol=data.cfg["atol"], logits_rtol=data.cfg["rtol"])
    evidence = exact_comparison(canonical, wrapped, data.valid, cfg)
    assert evidence["verified"] and evidence["validation_disagreements"] == 0
    stats, flags = score_logits(wrapped, data.valid, data.valid_truth)
    assert stats["correct"] == data.cfg["correct"]
    if data.prior_mask is not None:
        import numpy as np
        with np.load(data.prior_mask, allow_pickle=False) as archive:
            assert np.array_equal(flags, archive["valid_dense"])
        evidence["historical_correctness_mask_equal"] = True
    return evidence


def pilot(cfg, out):
    """Run and time the three fixed technical cases for each dataset."""
    summaries = {}
    for dataset in ("products", "flickr"):
        folder = out / dataset
        folder.mkdir()
        data = Dataset(dataset, cfg, folder)
        evidence = parity(data)
        rows = []
        for condition, seed in ((DENSE, None), ((*data.cfg["svd_control"], "all", "all"), None),
                                ((*data.cfg["svd_control"], 16, 4), cfg["pilot_seed"])):
            started = time.perf_counter()
            prior = data.graph_seconds
            edges = data.edges(condition[2:], seed)
            result = data.row(condition, seed)
            rows.append(dict(config=condition, seed=seed, edges=edges, **result,
                             row_seconds=time.perf_counter()-started-(data.graph_seconds-prior)))
        if dataset == "products":
            assert rows[1]["validation"]["correct"] == 36093
        assert rows[0]["validation"]["correct"] == data.cfg["correct"]
        summaries[dataset] = dict(provenance=data.provenance, parity=evidence, rows=rows,
                                  mixed_graph_preparation_seconds=data.graph_seconds)
        del data
        torch.cuda.empty_cache()
    put(out / "pilot.json", summaries)


def grid(data, cfg, out, assigned):
    """Evaluate every assigned row, with atomic recovery points and grouped transfers."""
    root = Path("grid") / data.dataset
    root.mkdir(exist_ok=True, parents=True)
    svd = (*data.cfg["svd_control"], "all", "all")
    controls = {key(condition): data.row(condition, None) for condition in (DENSE, svd)}
    assert controls[key(DENSE)]["validation"]["correct"] == data.cfg["correct"]
    expected_svd = read(Path("run-pilot/pilot.json"))[data.dataset]["rows"][1]["validation"]["correct"]
    assert controls[key(svd)]["validation"]["correct"] == expected_svd
    put(out / "controls.json", controls)

    chosen_ranks = list(product(data.cfg["ranks"], repeat=2))
    dimensions = list(product(cfg["caps"], repeat=2))
    counters = dict(new=0, previous=0, oom=0)
    for seed in assigned:
        for caps in dimensions:
            repetition = supported_seed((*DENSE[:2], *caps), seed)
            if repetition is None and seed != cfg["seeds"][0]:
                continue
            pending = []
            for ranks in chosen_ranks:
                condition = (*ranks, *caps)
                path = root / (key(condition, repetition) + ".json")
                if path.exists():
                    counters["previous"] += 1
                else:
                    pending.append((condition, path))
            if not pending:
                continue
            edges = data.edges(caps, repetition)
            torch.cuda.empty_cache()
            matrices = {}
            try:
                # Flickr's two graph views fit together. Products has one matrix pair.
                cache = {}
                timing = data.matrices("full", caps, repetition, cache)
                quality = data.matrices(data.validation_view, caps, repetition, cache)
            except RuntimeError as err:
                if not is_oom(err):
                    raise
                matrices["error"] = str(err)
            for condition, path in pending:
                common = dict(config=condition, seed=repetition, dataset=data.dataset,
                              checkpoint_sha256=data.provenance["checkpoint_sha256"], edges=edges,
                              job=data.provenance["job"])
                try:
                    if "error" in matrices:
                        row = dict(status="OOM", error=matrices["error"], phase="graph_transfer")
                    else:
                        row = dict(status="OK", **data.row(condition, repetition, timing, quality))
                except RuntimeError as err:
                    if not is_oom(err):
                        raise
                    row = dict(status="OOM", error=str(err), phase="forward_or_timing")
                put(path, {**common, **row})
                counters["new"] += 1
                counters["oom"] += row["status"] == "OOM"
                if row["status"] == "OOM":
                    torch.cuda.empty_cache()
            timing = quality = cache = None
    assert tensors_hash(data.base.state_dict()) == data.weight_hash
    put(out / "grid.json", dict(provenance=data.provenance, assigned=assigned, counters=counters,
                               sampled_graph_preparation_seconds=data.graph_seconds))


def main():
    """Run exactly one scheduled stage on the verified P100."""
    cfg = load_yaml(CFG)
    assert torch.cuda.device_count() == 1 and "P100" in torch.cuda.get_device_name(0)
    stage, *parts = sys.argv[1].split("-")
    out = Path(f'run.{os.environ["LSB_JOBID"]}')
    out.mkdir()
    if stage == "pilot":
        pilot(cfg, out)
        return
    dataset, *seed = parts
    assert Path("run-pilot/pilot.json").is_file()
    data = Dataset(dataset, cfg, out)
    if stage == "grid":
        grid(data, cfg, out, [int(seed[0])] if seed else cfg["seeds"])
    else:
        from analyze_zhou_rank_cap import finalize
        finalize(data, cfg, out)


if __name__ == "__main__":
    main()
