"""Train one frozen Zhou GNN, run blind searches, then complete the Arxiv reference."""

import argparse
from decimal import Decimal
from itertools import product
import json
import os
from pathlib import Path
import platform
import statistics
import subprocess
import time
from types import SimpleNamespace

import torch
import torch_geometric

from analyze_zhou_rank_cap_offline import DENSE, Measurement, execute, key
from gnn_pruning.config import load_yaml
from gnn_pruning.experiments.arxiv_rank_cap import labels_for, load_inputs, stage_dataset
from gnn_pruning.experiments.flickr_dense import sha, tensors_hash, write
from gnn_pruning.experiments.neighbor_caps import NeighborPrefixes
from gnn_pruning.experiments.products_operator_order import OperatorPath, decompose, factors_for
from gnn_pruning.experiments.products_series import Batches, Graph, reload_model, train
from gnn_pruning.models import build_model


CONFIG = Path("configs/experiments/ogbn_arxiv_rank_cap.yaml")
STRATEGIES = ("sensitivity", "symmetric", "svd_only", "greedy")
DEVICE = torch.device("cuda", 0)


def read(path):
    return json.loads(path.read_text())


def save(path, value):
    """Publish a new artifact atomically. Resume only if the existing record agrees."""
    normalized = json.loads(json.dumps(value, allow_nan=False))
    if path.exists():
        assert read(path) == normalized, f"Changed frozen artifact: {path}"
        return
    tmp = path.with_suffix(f".{os.getpid()}.tmp")
    write(tmp, value)
    tmp.replace(path)


def stats(logits, truth):
    """Score one authorised split and retain its confusion matrix for independent verification."""
    assert len(logits) == len(truth) and bool(logits.isfinite().all())
    prediction = logits.argmax(1).cpu()
    classes = logits.shape[1]
    matrix = torch.bincount(classes*truth + prediction, minlength=classes**2).reshape(classes, classes)
    support = matrix.sum(0) + matrix.sum(1)
    correct = int(matrix.diag().sum())
    macro_f1 = (2 * matrix.diag().double()/support.clamp_min(1))[support > 0].mean()
    return dict(correct=correct, count=len(truth), accuracy=correct/len(truth),
                macro_f1=float(macro_f1), confusion=matrix.tolist())


def barrier(path, initial, predictions):
    """Fix ordered predicted outcomes before any joint evaluation."""
    evidence = dict(initial=initial, ordered_predictions=predictions)
    if path.exists():
        assert read(path)["plan"] == evidence
    else:
        save(path, dict(plan=evidence, committed_at_ns=time.time_ns()))


class Benchmark:
    """On-demand evaluator, keyed by configuration, with shared immutable measurement cache."""

    def __init__(self, cfg, model, features, parent, valid, truth, out, checkpoint_sha256):
        self.cfg, self.model, self.parent, self.out = cfg, model, parent, out
        self.features, self.valid, self.truth = features.to(DEVICE), valid.to(DEVICE), truth
        self.checkpoint_sha256 = checkpoint_sha256
        self.cache = {}
        self.prefixes = {}
        self.adjacencies = {}
        self.full = parent.to(DEVICE)
        self.measured = out / "measurements"
        self.measured.mkdir(exist_ok=True)
        started = time.perf_counter()
        spectra = decompose(model)
        self.factors = [{r: factors_for([spec], [r], DEVICE, torch.float32)[0]
                         for r in cfg["ranks"] if r != "exact"} for spec in spectra]
        torch.cuda.synchronize()
        self.factorization_seconds = time.perf_counter() - started

    def path(self, point):
        factors = [layer.get(rank) for layer, rank in zip(self.factors, point[:2])]
        return OperatorPath(self.model, ("HWA", "HWA"), factors).eval()

    def matrices(self, caps, seed):
        values = []
        for layer, cap in enumerate(caps):
            if cap == "all":
                values.append(self.full)
                continue
            index = layer, cap, seed
            if index not in self.adjacencies:
                group = layer, seed
                if group not in self.prefixes:
                    self.prefixes[group] = NeighborPrefixes(self.parent, (seed, 2, 0, layer), 64)
                self.adjacencies[index] = self.prefixes[group].capped(cap)
            values.append(self.adjacencies[index].to(DEVICE))
        return tuple(values)

    @torch.inference_mode()
    def check_dense(self, chosen):
        native = self.model(self.features, self.full)
        observed = self.path(DENSE)(self.features, self.matrices(DENSE[2:], None))
        torch.testing.assert_close(native, observed, atol=self.cfg["parity_atol"], rtol=self.cfg["parity_rtol"])
        disagreement = int(native.argmax(1).ne(observed.argmax(1)).sum().item())
        result = stats(observed[self.valid], self.truth)
        assert result["correct"] == chosen["correct"] and result["count"] == chosen["count"]
        save(self.out / "dense_parity.json", dict(max_abs=float((native-observed).abs().max()),
                                                  prediction_disagreements=disagreement, stats=result))

    def file(self, point):
        return self.measured / f"{key(point)}.json"

    @torch.inference_mode()
    def get(self, point, phase):
        """Return measurement evidence only for the one requested dense or compressed point."""
        path = self.file(point)
        if path.is_file():
            result = self.cache.get(point)
            if result is None:
                result = self.cache[point] = read(path)
            assert result["config"] == list(point) and result["checkpoint_sha256"] == self.checkpoint_sha256
            return result, True
        started = time.perf_counter()
        forward = self.path(point)
        seeds = [None] if point[2:] == ("all", "all") else self.cfg["graph_seeds"]
        cases = []
        for seed in seeds:
            start = time.perf_counter()
            adjacency = self.matrices(point[2:], seed)
            torch.cuda.synchronize()
            graph_seconds = time.perf_counter() - start
            start = time.perf_counter()
            scores = stats(forward(self.features, adjacency)[self.valid], self.truth)
            torch.cuda.synchronize()
            quality_seconds = time.perf_counter() - start
            start = time.perf_counter()
            graph = SimpleNamespace(x=self.features, adj=adjacency, device=DEVICE, sync=torch.cuda.synchronize)
            timing = Graph.timing(graph, forward, self.cfg)
            timing_seconds = time.perf_counter() - start
            cases.append(dict(seed=seed, validation=scores, retained_edges=[a._nnz() for a in adjacency],
                              preparation_seconds=graph_seconds, validation_seconds=quality_seconds,
                              timing_seconds=timing_seconds, timing=timing))
        record = dict(config=list(point), checkpoint_sha256=self.checkpoint_sha256, job=os.environ["LSB_JOBID"],
                      measured_in=phase, cases=cases, completed_at_ns=time.time_ns(),
                      seconds=time.perf_counter()-started,
                      accuracy=statistics.mean(case["validation"]["accuracy"] for case in cases),
                      median_seconds=statistics.median(case["timing"]["median_seconds"] for case in cases))
        save(path, record)
        self.cache[point] = record
        return record, False


def observed_measurement(row):
    return Measurement(Decimal(str(row["accuracy"])), Decimal(str(row["median_seconds"])))


def prospective(bench, orders, out):
    """Run the four budgeted decisions before opening any full-grid or test result."""
    lock = out / "selection.json"
    if lock.is_file():
        selected = read(lock)
        for record in selected.values():
            for point, expected in record["measurement_sha256"].items():
                assert sha(bench.measured / f"{point}.json") == expected
        return selected
    selections = {}
    for name in STRATEGIES:
        saved = out / f"{name}.json"
        if saved.is_file():
            selections[name] = read(saved)
            continue
        physical = {}

        def measure(point):
            record, cached = bench.get(point, name)
            physical[key(point)] = dict(cache_hit=cached, evaluated_in=record["measured_in"],
                                         measurement_seconds=record["seconds"])
            return observed_measurement(record)

        def before_joint(initial, predictions):
            barrier(out / "joint_plan.json", initial, predictions)

        started = time.perf_counter()
        record = execute(name, orders, measure, before_joint=before_joint if name == "sensitivity" else None)
        elapsed = time.perf_counter() - started
        record["elapsed_seconds"] = elapsed
        for event in record["trace"]:
            original = physical[event["configuration"]]
            event.update(original)
            if not event["charged"]:
                event["cache_hit"] = True
        record["physical_evaluations"] = sum(not evidence["cache_hit"] for evidence in physical.values())
        record["physical_seconds"] = sum(evidence["measurement_seconds"] for evidence in physical.values()
                                         if not evidence["cache_hit"])
        record["standalone_point_seconds"] = sum(evidence["measurement_seconds"] for evidence in physical.values())
        record["measurement_sha256"] = {point: sha(bench.measured / f"{point}.json") for point in physical}
        save(saved, record)
        selections[name] = record
        print(name, record["result"]["configuration"], record["physical_evaluations"], flush=True)
    save(lock, selections)
    return selections


@torch.inference_mode()
def test_winners(bench, winners, ids, truth):
    """Evaluate only preselected unique strategies plus Dense, after the lock."""
    result = {}
    for point in winners:
        seeds = [None] if point[2:] == ("all", "all") else bench.cfg["graph_seeds"]
        forward = bench.path(point)
        result[key(point)] = [dict(seed=seed, **stats(forward(
            bench.features, bench.matrices(point[2:], seed))[ids.to(DEVICE)], truth)) for seed in seeds]
    return result


@torch.inference_mode()
def repeat_close_winners(bench, points):
    """Use ten interleaved pairs for close distinct winners. Keep the raw-grid selection fixed."""
    from run_products_week2 import paired_timing

    if len(points) < 2:
        return []
    cases = []
    best = min(points, key=lambda point: bench.cache[point]["median_seconds"])
    fastest = bench.cache[best]["median_seconds"]
    for other in points:
        if other == best or bench.cache[other]["median_seconds"] > fastest*(1+bench.cfg["practical_time_band"]):
            continue
        seeds = bench.cfg["graph_seeds"] if any(point[2:] != ("all", "all") for point in (best, other)) else [None]
        models = {key(point): bench.path(point) for point in (best, other)}
        for seed in seeds:
            adjacency = {key(point): bench.matrices(point[2:], seed) for point in (best, other)}
            bound = {name: (lambda x, _, m=model, adj=adjacency[name]: m(x, adj)) for name, model in models.items()}
            dummy = SimpleNamespace(x=bench.features, adj=None, device=DEVICE, sync=torch.cuda.synchronize)
            timing, blocks = paired_timing(dummy, bound, bench.cfg, tuple(bound))
            cases.append(dict(seed=seed, configurations=list(bound), timing=timing, interleaved=blocks))
    return cases


def main():
    """Execute every scientifically ordered stage within one exclusive P100 allocation."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    cfg = load_yaml(CONFIG)
    identity = cfg["dataset"]
    if torch.cuda.device_count() != 1 or "P100" not in torch.cuda.get_device_name(DEVICE):
        raise RuntimeError("One visible P100 is required")
    out = args.output
    out.mkdir(exist_ok=True, parents=True)
    if (out / "completed.json").is_file():
        raise RuntimeError("Results already complete")
    started = time.perf_counter()
    stage_dataset(args.data, identity["download_url"])
    download_seconds = time.perf_counter()-started
    started = time.perf_counter()
    x, adj, split, inputs = load_inputs(args.data, identity)
    labels = torch.full((identity["nodes"],), -1, dtype=torch.long)
    for name in ("train", "valid"):
        labels[split[name]] = labels_for(args.data, split[name], identity["nodes"], identity["classes"])
    setup_seconds = time.perf_counter()-started
    environment = dict(host=platform.node(), visible_gpu=os.environ.get("CUDA_VISIBLE_DEVICES"),
                       gpu=torch.cuda.get_device_name(DEVICE), torch=str(torch.__version__),
                       cuda=torch.version.cuda, pyg=torch_geometric.__version__, python=platform.python_version(),
                       inventory=subprocess.check_output(["nvidia-smi", "--query-gpu=index,name,uuid,driver_version",
                                                          "--format=csv,noheader"], text=True).splitlines())
    save(out / "identity.json", dict(inputs=inputs, environment=environment, config=cfg,
                                     source_sha256=sha(Path("source.sha256"))))
    job = os.environ["LSB_JOBID"]
    save(out / f"attempt.{job}.json", dict(job=job, download_seconds=download_seconds,
                                           setup_seconds=setup_seconds))
    started = time.perf_counter()
    torch.manual_seed(cfg["seed"])
    model = build_model("graphsage_zhou", in_channels=identity["features"], out_channels=identity["classes"],
                        hidden_channels=cfg["dense_width"], num_layers=2, dropout=cfg["dropout"]).to(DEVICE)
    graph = Graph(x, adj, labels, split, DEVICE)
    assert bool((graph.y[split["test"].to(DEVICE)] == -1).all())
    sampler = Batches(adj, split["train"], cfg["batch_roots"], cfg["fanouts"], cfg["seed"])
    history = train(model, graph, sampler.at, cfg["dense"], cfg, out / "dense", cfg["seed"])
    del model, graph, sampler
    fit_seconds = time.perf_counter()-started
    ckpt = out / "dense/best.pt"
    model, payload = reload_model(ckpt, DEVICE)
    chosen = max(history, key=lambda row: row["validation"]["correct"])
    assert payload["update"] == chosen["update"] and payload["validation"] == chosen["validation"]
    assert chosen["validation"]["accuracy"] >= cfg["dense"]["minimum_validation_accuracy"]
    weights = tensors_hash(model.state_dict())
    save(out / "checkpoint.json", dict(sha256=sha(ckpt), weights_sha256=weights, update=payload["update"],
                                       validation=payload["validation"], architecture=payload["architecture"]))

    bench = Benchmark(cfg, model, x, adj, split["valid"], labels[split["valid"]], out, sha(ckpt))
    bench.check_dense(chosen["validation"])
    orders = (tuple(cfg["ranks"]),)*2 + (tuple(cfg["caps"]),)*2
    started = time.perf_counter()
    selections = prospective(bench, orders, out)
    search_seconds = time.perf_counter()-started
    assert (out / "selection.json").is_file()
    started = time.perf_counter()
    complete = [bench.get(point, "grid")[0] for point in product(*orders)]
    grid_seconds = time.perf_counter()-started
    assert len(complete) == 256 and len(list(bench.measured.glob("*.json"))) == 256
    points = {key(point): point for point in product(*orders)}
    winners = list(dict.fromkeys([DENSE, *(points[r["result"]["configuration"]] for r in selections.values())]))
    save(out / "test_scope.json", dict(selection_sha256=sha(out/"selection.json"),
                                       configurations=[key(point) for point in winners]))
    if not (out / "test_results.json").exists():
        test_truth = labels_for(args.data, split["test"], identity["nodes"], identity["classes"])
        save(out / "test_results.json", test_winners(bench, winners, split["test"], test_truth))
    if not (out / "paired_timings.json").exists():
        save(out / "paired_timings.json", repeat_close_winners(bench, winners))
    assert tensors_hash(model.state_dict()) == weights
    save(out / "completed.json", dict(status="DONE", job=job, fit_seconds=fit_seconds,
                                      factorization_seconds=bench.factorization_seconds,
                                      search_seconds=search_seconds,
                                      search_physical_points=sum(row["measured_in"] != "grid" for row in complete),
                                      grid_seconds=grid_seconds, physical_points=256,
                                      selection_sha256=sha(out / "selection.json"),
                                      test_sha256=sha(out / "test_results.json")))


if __name__ == "__main__":
    main()
