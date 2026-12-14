"""Acquire isolated layer timings and matched full-model anchors on one A100."""

import os
from pathlib import Path
import resource
import statistics
import time

import numpy as np
import torch

from gnn_pruning.config import load_yaml
from gnn_pruning.experiments.flickr_dense import sha, tensors_hash
from gnn_pruning.experiments.products_isolated_layers import composed_forward, isolated_layer, isolated_tail
from msu270_isolated_plan import BASE, DENSE, Schedule, anchor, key, matrix_key, predict
from run_msu270_products import gpu_info, save
from run_products_onehop import score_logits
from run_products_week1 import exact_comparison
from run_zhou_rank_cap import DEVICE, Dataset, read

CONFIG = "configs/experiments/msu270_isolated_layers.yaml"


def timed(callback, cfg, *, prepare=None):
    """Measure resident forward only, tracking separate session wall and input prep."""
    torch.cuda.synchronize()
    start = time.perf_counter()
    setup_times = []
    observed = []
    for i in range(cfg["warmup"] + cfg["repeats"]):
        value = None
        if prepare is not None:
            prepared = time.perf_counter()
            value = prepare()
            torch.cuda.synchronize()
            setup_times.append(time.perf_counter() - prepared)
        if i == cfg["warmup"]:
            initial_bytes = torch.cuda.memory_allocated(DEVICE)
            torch.cuda.reset_peak_memory_stats(DEVICE)
        started = time.perf_counter()
        callback(value)
        torch.cuda.synchronize()
        if i >= cfg["warmup"]:
            observed.append(time.perf_counter() - started)
        del value
    return dict(seconds=observed, median_seconds=statistics.median(observed),
                mean_seconds=statistics.mean(observed), stdev_seconds=statistics.stdev(observed),
                initial_allocated_bytes=initial_bytes,
                peak_allocated_bytes=torch.cuda.max_memory_allocated(DEVICE),
                peak_reserved_bytes=torch.cuda.max_memory_reserved(DEVICE),
                input_preparation_seconds=setup_times, wall_seconds=time.perf_counter() - start)


def measure_full(data, cfg, matrices):
    """Use the unmodified reference forward and the common timer."""
    start = time.perf_counter()
    model = data.model(cfg)
    build = time.perf_counter() - start
    return dict(model_seconds=build, **timed(lambda _: model(data.x, matrices), data.timing_cfg))


def layer_call(data, layer, rank, features, graph):
    """Bind the frozen factor and the actual resident activation for one layer."""
    return lambda _: isolated_layer(data.base.layers[layer], features, graph, "HWA",
                                    data.factors[layer].get(rank))


class Graphs:
    """Stage one graph group at a time and verify every matrix against archived identity."""

    def __init__(self, data, expected, out):
        self.data = data
        self.expected = expected
        self.out = out
        self.checked = {}
        self.transfers = 0

    def resident(self, layer, cap, seed, phase):
        label = matrix_key(layer, cap, seed)
        started = time.perf_counter()
        before = self.data.graph_seconds
        cpu = self.data.cpu_matrix("full", layer, cap, seed)
        built = self.data.graph_seconds - before
        cpu_wall = time.perf_counter() - started
        started = time.perf_counter()
        # Hash first use of each archived support. Subsequent requests reuse the
        # deterministic Dataset sampler and are checked by shape/nnz and key.
        if label not in self.checked:
            self.checked[label] = dict(edges=cpu._nnz(),
                                       sha256=tensors_hash({"indices": cpu.indices(), "values": cpu.values()}))
        assert self.checked[label] == self.expected[label] and cpu._nnz() == self.checked[label]["edges"]
        fingerprint = time.perf_counter() - started
        started = time.perf_counter()
        gpu = cpu.to(DEVICE)
        torch.cuda.synchronize()
        transfer = time.perf_counter() - started
        filename = f"{self.transfers:03d}-{label}.json"
        save(self.out / filename, dict(key=label, phase=phase, build_seconds=built,
                                      cpu_wall_seconds=cpu_wall, hash_seconds=fingerprint,
                                      transfer_seconds=transfer, **self.checked[label]))
        self.transfers += 1
        return gpu

    def pair(self, cfg, seed, dense, phase):
        return tuple(dense if cap == "all" else self.resident(i, cap, seed, phase)
                     for i, cap in enumerate(cfg[2:]))


def parity(data, config, matrices, cfg, dense=False):
    """Check all logits and decisions, and the original Dense validation evidence."""
    model = data.model(config)
    reference = model(data.x, matrices).cpu()
    composed = composed_forward(model, data.x, matrices).cpu()
    evidence = exact_comparison(reference, composed, data.valid,
                                dict(comparison_chunk=cfg["compare_chunk"],
                                     logits_atol=data.cfg["atol"], logits_rtol=data.cfg["rtol"]))
    assert evidence["verified"] and evidence["all_disagreements"] == 0, evidence
    assert composed.shape == (len(data.x), 47) and composed.dtype == torch.float32
    if dense:
        quality, flags = score_logits(composed, data.valid, data.valid_truth)
        with np.load(data.prior_mask, allow_pickle=False) as archive:
            mask_equal = bool(np.array_equal(flags, archive["valid_dense"]))
        assert quality["correct"] == data.cfg["correct"] and mask_equal
        evidence.update(correct=quality["correct"], count=quality["count"], historical_mask_equal=mask_equal)
    return evidence


def capture(data, dense):
    """Capture fixed Dense H1 and H2 once, recording resident shape and layout."""
    start = time.perf_counter()
    h1 = layer_call(data, 0, "exact", data.x, dense)(None)
    torch.cuda.synchronize()
    h1_seconds = time.perf_counter() - start
    start = time.perf_counter()
    h2 = layer_call(data, 1, "exact", h1, dense)(None)
    torch.cuda.synchronize()
    h2_seconds = time.perf_counter() - start
    activation = dict(shape=list(h1.shape), stride=list(h1.stride()), dtype=str(h1.dtype))
    assert h1.shape == h2.shape == (len(data.x), 256)
    assert h1.stride() == h2.stride() and h1.dtype == h2.dtype == data.x.dtype
    return h1, h2, dict(h1_seconds=h1_seconds, h2_seconds=h2_seconds, activation=activation)


def measurement_matrix(data, schedule, graphs, dense, h1, out, baseline):
    """Alternate method order across cells, using identical graph residency and warm-ups."""
    layers, anchors = {}, {(DENSE, None): baseline["median_seconds"] * 1000}
    i = 0
    for cap, seed in schedule.graph_groups():
        for layer, features in enumerate((data.x, h1)):
            graph = dense if cap == "all" else graphs.resident(layer, cap, seed, "acquisition")
            matrices = (graph, dense) if layer == 0 else (dense, graph)
            for rank in schedule.ranks:
                condition = anchor(layer, (rank, cap))
                callable_forward = layer_call(data, layer, rank, features, graph)
                methods = ("isolated", "full") if i % 2 == 0 else ("full", "isolated")
                for method in methods:
                    if method == "isolated":
                        record = timed(callable_forward, data.timing_cfg)
                        save(out / "layers" / f"{layer + 1}-{rank}-{cap}-{seed}.json",
                             dict(layer=layer, rank=rank, cap=cap, seed=seed, schedule_index=i,
                                  position=methods.index(method), timing=record))
                        layers[layer, rank, cap, seed] = record["median_seconds"] * 1000
                    elif condition != DENSE:
                        record = measure_full(data, condition, matrices)
                        save(out / "anchors" / f"{key(condition)}-{seed}.json",
                             dict(config=condition, seed=seed, schedule_index=i,
                                  position=methods.index(method), timing=record))
                        anchors[condition, seed] = record["median_seconds"] * 1000
                i += 1
            del matrices, graph
    return layers, anchors


def diagnostic(data, graph, dense, config, seed, h1, out, n):
    """Compare layer 2 with fixed versus changed H1 at the same rank, cap and seed."""
    matrices = graph.pair(config, seed, dense, "diagnostic")
    start = time.perf_counter()
    changed = layer_call(data, 0, config[0], data.x, matrices[0])(None)
    torch.cuda.synchronize()
    capture_seconds = time.perf_counter() - start
    assert changed.shape == h1.shape and changed.stride() == h1.stride() and changed.dtype == h1.dtype
    activations = dict(fixed=h1, changed=changed)
    order = ("fixed", "changed") if n % 2 == 0 else ("changed", "fixed")
    calls = {name: layer_call(data, 1, config[1], activations[name], matrices[1]) for name in order}
    stats = {name: timed(calls[name], data.timing_cfg) for name in order}
    save(out / f"diagnostic-{key(config)}.json",
         dict(config=config, seed=seed, order=order, capture_seconds=capture_seconds, timings=stats))


@torch.inference_mode()
def run():
    start = time.perf_counter()
    args = load_yaml(CONFIG)
    rank_cap = load_yaml(args["rank_cap_config"])
    schedule = Schedule.from_config(args, rank_cap)
    frozen_plan = read(Path("plan.json"))
    assert [key(c) for c in schedule.controls] == frozen_plan["controls"]
    assert len(schedule.layer_series()) == 80 and len(schedule.series(schedule.anchors)) == 79
    out = Path("results")
    out.mkdir()
    for name in ("layers", "anchors", "controls", "graphs", "parity"):
        (out / name).mkdir()
    env = gpu_info()
    assert "A100-SXM4-80GB" in env["gpu"] and env["total_bytes"] >= 79 * (1 << 30)
    assert not torch.is_autocast_enabled()
    env.update(cfg_sha256=sha(CONFIG), environment_lock_sha256=sha("env.lock"),
               cpu_affinity=sorted(os.sched_getaffinity(0)), intraop=torch.get_num_threads(),
               interop=torch.get_num_interop_threads(), control_plan_sha256=sha("plan.json"))
    assert env["environment_lock_sha256"] == args["environment_lock_sha256"]
    save(out / "environment.json", env)
    stage = read(Path("stage-data.json"))
    assert sha("stage-data.json") == args["stage_sha256"]
    assert sha("products-control.npz") == args["validation_mask_sha256"]
    assert stage["historical_cache_sha256"] == rank_cap["products"]["data"]
    assert stage["split_sha256"] == rank_cap["products"]["split"]
    rank_cap["products"]["data"] = stage["cache_sha256"]
    data = Dataset("products", rank_cap, out, job_id=env["job"])
    del data.test, data.y
    assert data.provenance["nodes"] == 2449029 and len(data.base.layers) == 2
    save(out / "inputs.json", data.provenance)

    expected_graphs = read(Path("matrix-identities.json"))
    assert set(expected_graphs) == schedule.graph_keys()
    graphs = Graphs(data, expected_graphs, out / "graphs")
    dense = graphs.resident(0, "all", None, "acquisition")
    # Start Dense is shared by the calibrated and full-anchor methods.
    evidence_start = time.perf_counter()
    input_digest = tensors_hash({"x": data.x})
    save(out / "parity" / "dense.json", parity(data, DENSE, (dense, dense), args, dense=True))
    for cfg in map(tuple, args["control_required"]):
        seed = args["diagnostic_seed"]
        matrices = graphs.pair(cfg, seed, dense, "parity")
        save(out / "parity" / f"{key(cfg)}.json", parity(data, cfg, matrices, args))
        del matrices
    parity_wall = time.perf_counter() - evidence_start
    # Neither estimator receives CPU sampler cache entries created by the gate.
    data.cache_seed = None
    data.cache.clear()
    data.prefixes.clear()
    torch.cuda.empty_cache()
    dense_start = measure_full(data, DENSE, (dense, dense))
    save(out / "anchors" / f"{key(DENSE)}-None.json",
         dict(config=DENSE, seed=None, phase="dense_start", timing=dense_start))
    h1, h2, capture_info = capture(data, dense)
    evidence_start = time.perf_counter()
    h1_digest = tensors_hash({"h1": h1})
    h2_digest = tensors_hash({"h2": h2})
    integrity_wall = time.perf_counter() - evidence_start
    tail = timed(lambda x: isolated_tail(data.base, x), data.timing_cfg, prepare=h2.clone)
    evidence_start = time.perf_counter()
    assert h2_digest == tensors_hash({"h2": h2})
    integrity_wall += time.perf_counter() - evidence_start
    del h2
    save(out / "tail.json", dict(timing=tail, capture=capture_info, original_h2_unchanged=True))
    layers, anchors = measurement_matrix(data, schedule, graphs, dense, h1, out, dense_start)
    assert set(graphs.checked) == schedule.graph_keys()

    assembly_start = time.perf_counter()
    predictions, aggregates = predict(schedule, layers, tail["median_seconds"] * 1000, anchors)
    assert len(predictions) == 736 and len(aggregates) == 256
    freeze = out / "predictions"
    freeze.mkdir()
    assembly = time.perf_counter() - assembly_start
    save(freeze / "series.json", predictions)
    save(freeze / "aggregates.json", aggregates)
    save(freeze / "FROZEN.json", dict(series_sha256=sha(freeze / "series.json"),
                                     aggregates_sha256=sha(freeze / "aggregates.json"),
                                     assembly_seconds=assembly, frozen_epoch=time.time()))
    print("Predictions frozen. Measuring held-out controls.", flush=True)
    for cfg, seed in schedule.series(schedule.controls):
        matrices = graphs.pair(cfg, seed, dense, "control")
        row = dict(config=cfg, seed=seed, timing=measure_full(data, cfg, matrices), measured_epoch=time.time())
        save(out / "controls" / f"{key(cfg)}-{seed}.json", row)
        del matrices
    dense_end = measure_full(data, DENSE, (dense, dense))
    save(out / "dense_end.json", dict(timing=dense_end))
    diagnostic_start = time.perf_counter()
    for n, cfg in enumerate(map(tuple, args["diagnostics"])):
        diagnostic(data, graphs, dense, cfg, args["diagnostic_seed"], h1, out, n)
    diagnostic_wall = time.perf_counter() - diagnostic_start
    evidence_start = time.perf_counter()
    assert input_digest == tensors_hash({"x": data.x})
    assert h1_digest == tensors_hash({"h1": h1})
    assert data.weight_hash == tensors_hash(data.base.state_dict())
    integrity_wall += time.perf_counter() - evidence_start
    save(out / "completed.json", dict(layer_series=len(layers), anchor_series=len(anchors),
                                     control_series=len(schedule.series(schedule.controls)), prediction_rows=len(predictions),
                                     points=len(aggregates), verified_graphs=len(graphs.checked),
                                     x_unchanged=True, h1_unchanged=True, weights_unchanged=True,
                                     parity_seconds=parity_wall, integrity_seconds=integrity_wall,
                                     diagnostic_seconds=diagnostic_wall,
                                     max_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
                                     wall_seconds=time.perf_counter() - start))
    print("Completed and preserved all timing series", flush=True)


if __name__ == "__main__":
    run()
