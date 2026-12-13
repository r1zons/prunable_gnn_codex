"""One-device Slurm port of the frozen Products rank/cap experiment."""

import argparse
from contextlib import nullcontext
from decimal import Decimal
from itertools import combinations, product
import json
import math
import os
from pathlib import Path
import platform
import resource
import statistics as stat
import subprocess
import time

import torch
from torch.nn import functional as F

from analyze_zhou_rank_cap_offline import DENSE, Measurement, execute, fastest, key, outcome
from gnn_pruning.config import load_yaml
from gnn_pruning.experiments.flickr_dense import sha, tensors_hash, write
from gnn_pruning.experiments.products_operator_order import OperatorPath
from gnn_pruning.models import build_model
from run_zhou_rank_cap import Dataset, DEVICE, parity, read, supported_seed
from run_products_onehop import score_logits
from run_products_profile import Stages


FOLDER = Path("research/experiments/msu270_products_rank_cap_20261213")
TRANSFER = (64, 32, 4, 64)
SVD = (64, 32, "all", "all")
CAP = ("exact", "exact", 4, 64)
PILOT = [(DENSE, None, 36193), (SVD, None, 36093),
         ((64, 32, 16, 4), 101, 35454), (TRANSFER, 101, None)]


def save(path, record):
    """Write immutable stage evidence and atomic resumable observations."""
    if path.exists():
        raise FileExistsError(path)
    latest = path.with_suffix(f".{os.environ['SLURM_JOB_ID']}.tmp")
    write(latest, record)
    latest.replace(path)


def gpu_info():
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.set_float32_matmul_precision("highest")
    assert torch.cuda.device_count() == 1
    props = torch.cuda.get_device_properties(DEVICE)
    assert "A100" in props.name and (props.major, props.minor) == (8, 0)
    assert props.total_memory > 36*(1 << 30) and "MIG" not in props.name
    assert len(os.environ["SLURM_JOB_GPUS"].split(",")) == 1
    assert not torch.backends.cuda.matmul.allow_tf32 and not torch.backends.cudnn.allow_tf32
    query = "index,name,uuid,memory.total,driver_version,mig.mode.current,compute_mode"
    inventory = subprocess.check_output(["nvidia-smi", f"--query-gpu={query}",
                                         "--format=csv,noheader,nounits"], text=True).splitlines()
    processes = subprocess.check_output(["nvidia-smi", "--query-compute-apps=gpu_uuid,pid",
                                         "--format=csv,noheader"], text=True).splitlines()
    allocated = os.environ["SLURM_JOB_GPUS"]
    selected = [line for line in inventory if allocated in line.split(", ")[0:3:2]]
    if not selected and len(inventory) == 1:
        selected = inventory
    if len(selected) != 1 or "Enabled" in selected[0]:
        raise RuntimeError(f"Unverified full physical GPU for allocator ID {allocated}")
    uuid = selected[0].split(", ")[2]
    peers = [p for p in processes if p.startswith(uuid+",") and p.split(", ")[-1] != str(os.getpid())]
    assert not peers, "The allocated GPU has another compute process"
    return dict(job=os.environ["SLURM_JOB_ID"], host=platform.node(), gpu=props.name, gpu_uuid=uuid,
                allocated=allocated, cuda_visible=os.getenv("CUDA_VISIBLE_DEVICES"), gpu_info=selected[0],
                total_bytes=props.total_memory, capability=[props.major,props.minor],
                torch=str(torch.__version__), cuda=torch.version.cuda, python=platform.python_version(),
                source_sha256=sha(Path("source.sha256")), tf32=False, amp=False, other_compute_processes=len(peers))


@torch.inference_mode()
def smoke():
    model = build_model("graphsage_zhou", in_channels=6, out_channels=3, hidden_channels=4,
                        num_layers=2, dropout=0.).to(DEVICE).eval()
    x = torch.arange(24, dtype=torch.float32, device=DEVICE).reshape(4,6)/24
    adj = torch.sparse_coo_tensor([[0,1,2,3],[1,2,3,0]], torch.ones(4, device=DEVICE),
                                  (4,4), device=DEVICE).coalesce()
    wrapped = OperatorPath(model, ("HWA","HWA")).eval()
    torch.testing.assert_close(torch.sparse.mm(adj,x), x[[1,2,3,0]], rtol=0, atol=0)
    torch.testing.assert_close(wrapped(x,(adj,adj)), model(x,adj), rtol=1e-4, atol=5e-5)


@torch.inference_mode()
def timing(data, model, matrices):
    assert not torch.is_autocast_enabled()
    for _ in range(data.timing_cfg["warmup"]):
        model(data.x, matrices)
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats(DEVICE)
    seconds = []
    for _ in range(data.timing_cfg["repeats"]):
        start = time.perf_counter()
        model(data.x,matrices)
        torch.cuda.synchronize()
        seconds.append(time.perf_counter()-start)
    return dict(seconds=seconds, median_seconds=stat.median(seconds), mean_seconds=stat.mean(seconds),
                stdev_seconds=stat.stdev(seconds), peak_allocated_bytes=torch.cuda.max_memory_allocated(DEVICE),
                peak_reserved_bytes=torch.cuda.max_memory_reserved(DEVICE))


def matrices_with_evidence(data, caps, seed, fingerprints):
    graph_started = time.perf_counter()
    before = data.graph_seconds
    cpu = [data.cpu_matrix("full", layer, cap, seed) for layer,cap in enumerate(caps)]
    build = data.graph_seconds-before
    hashes = []
    for layer, (cap, matrix) in enumerate(zip(caps,cpu)):
        cache_key = ("full",) if cap == "all" else (layer,cap,seed)
        if cache_key not in fingerprints:
            fingerprints[cache_key] = tensors_hash({"indices":matrix.indices(),"values":matrix.values()})
        hashes.append(fingerprints[cache_key])
    fingerprint = time.perf_counter()-graph_started-build
    started = time.perf_counter()
    first = cpu[0].to(DEVICE)
    gpu = (first, first if cpu[0] is cpu[1] else cpu[1].to(DEVICE))
    torch.cuda.synchronize()
    return gpu, dict(edges=[a._nnz() for a in cpu], graph_sha256=hashes, graph_seconds=build,
                     graph_evidence_seconds=fingerprint, transfer_seconds=time.perf_counter()-started)


@torch.inference_mode()
def measure(data, condition, seed, matrices):
    start = time.perf_counter()
    model = data.model(condition)
    validation, _ = score_logits(model(data.x,matrices), data.valid_gpu, data.valid_truth)
    scoring = time.perf_counter()-start
    return dict(config=list(condition), seed=seed, status="OK", dataset="products",
                checkpoint_sha256=data.cfg["checkpoint"], job=os.environ["SLURM_JOB_ID"],
                validation=validation, scoring_seconds=scoring, timing=timing(data,model,matrices),
                row_seconds=time.perf_counter()-start)


def pilot(data, out):
    dense_parity = parity(data)
    rows, mismatches = [], []
    fingerprints = {}
    for condition, seed, expected in PILOT:
        matrices, graphs = matrices_with_evidence(data,condition[2:],seed,fingerprints)
        row = dict(measure(data,condition,seed,matrices), **graphs, historical_correct=expected)
        rows.append(row)
        if expected is not None and row["validation"]["correct"] != expected:
            mismatches.append(dict(config=condition, expected=expected, observed=row["validation"]["correct"]))
        del matrices
        torch.cuda.empty_cache()
    peak = max(row["row_seconds"]+row["graph_seconds"]+row["transfer_seconds"] for row in rows)
    estimate = math.ceil((1.2*736*peak+600)/60)
    save(out/"PILOT.json",dict(parity=dense_parity, rows=rows, mismatches=mismatches,
                              max_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
                              conservative_grid_minutes=estimate, accepted=not mismatches))
    if mismatches:
        raise RuntimeError(f"Products pilot quality mismatch: {mismatches}")


def grid(data, cfg, out):
    folder = out/"grid"
    folder.mkdir(exist_ok=True)
    fingerprints = {}
    for seed in cfg["seeds"]:
        for caps in product(cfg["caps"],repeat=2):
            used_seed = supported_seed((*DENSE[:2],*caps),seed)
            if used_seed is None and seed != cfg["seeds"][0]:
                continue
            todo = [(*ranks,*caps) for ranks in product(data.cfg["ranks"],repeat=2)
                    if not (folder/f"{key((*ranks,*caps))}-{used_seed}.json").exists()]
            if not todo:
                continue
            matrices, evidence = matrices_with_evidence(data,caps,used_seed,fingerprints)
            for condition in todo:
                row = measure(data,condition,used_seed,matrices)
                graph_fields = dict(evidence)
                graph_fields["edges"] = {"full":evidence["edges"]}
                save(folder/f"{key(condition)}-{used_seed}.json",dict(row, **graph_fields))
                evidence.update(graph_seconds=0,graph_evidence_seconds=0,transfer_seconds=0)
            del matrices
            torch.cuda.empty_cache()
        print(f"seed {seed} complete",flush=True)


def choose(cfg, out):
    """Summarize measured points with the same integer feasibility and frozen 16-query replay."""
    paths = sorted((out/"grid").glob("*.json"))
    rows = {}
    for path in paths:
        row = read(path)
        condition, seed = tuple(row["config"]), row["seed"]
        label = f"{key(condition)}-{seed}"
        assert path.stem == label and label not in rows
        rows[label] = row
    assert len(rows) == 736
    choices, groups = {}, {}
    points = {}
    rank_order = ("exact", *sorted((x for x in cfg["products"]["ranks"] if x != "exact"), reverse=True))
    cap_order = ("all", *sorted((x for x in cfg["caps"] if x != "all"), reverse=True))
    orders = (rank_order,rank_order,cap_order,cap_order)
    for condition in product(*orders):
        seeds = [None] if condition[2:] == ("all","all") else cfg["seeds"]
        cases = [rows[f"{key(condition)}-{seed}"] for seed in seeds]
        seconds = stat.median(row["timing"]["median_seconds"] for row in cases)
        accuracy = stat.mean(row["validation"]["accuracy"] for row in cases)
        points[condition] = Measurement(Decimal(str(accuracy)),Decimal(str(seconds)))
        groups[key(condition)] = dict(config=condition, accuracy=accuracy, median_seconds=seconds,
                                      macro_f1=stat.mean(row["validation"]["macro_f1"] for row in cases),
                                      seeds=seeds, correct=[row["validation"]["correct"] for row in cases])
    dense = points[DENSE]
    oracle = fastest(points,dense)
    for name in ("sensitivity","symmetric","greedy","svd_only"):
        choices[name] = execute(name,orders,points.__getitem__)
    cap_only = {point:value for point,value in points.items() if point[:2]==DENSE[:2]}
    for name, point in (("transfer",TRANSFER),("oracle",oracle),("cap_only",fastest(cap_only,dense)),
                        ("dense",DENSE)):
        choices[name] = dict(result=outcome(point,{point:points[point]},dense))
    return groups,choices


def profiled_forward(model, x, adj, stage):
    """Instrument the existing exact and factored operation order separately from timing."""
    for number, (layer, matrix, factor) in enumerate(zip(model.base.layers, adj, model.factors), 1):
        with stage(number,"self_projection"):
            own_projection = layer.self_branch.projection(x)
        with stage(number,"self_normalization"):
            own = layer.self_branch.normalize(own_projection)
        del own_projection
        with stage(number,"neighbor_projection"):
            projected = layer.neighbor_branch.projection(x) if factor is None else x @ factor[0]
        with stage(number,"sparse_aggregation"):
            aggregated = torch.sparse.mm(matrix,projected)
        del projected
        if factor is not None:
            with stage(number,"reconstruction"):
                projected = aggregated @ factor[1]
            del aggregated
        else:
            projected = aggregated
            del aggregated
        with stage(number,"neighbor_normalization"):
            neighbor = layer.neighbor_branch.normalize(projected)
        del projected
        with stage(number,"concatenation"):
            x = torch.cat((own,neighbor),dim=1)
        del own,neighbor
    with stage(None,"embedding_normalization"):
        x = F.normalize(x,p=2,dim=1,out=x)
    with stage(None,"classifier"):
        return model.base.classifier(x)+model.base.classifier_bias


@torch.inference_mode()
def profile(data, condition, out):
    path = out/f"profile-{key(condition)}.json"
    if path.exists():
        return
    seed = supported_seed(condition,101)
    matrices, evidence = matrices_with_evidence(data,condition[2:],seed,{})
    model = data.model(condition)
    ordinary = timing(data,model,matrices)
    original = model(data.x,matrices)
    profiled = profiled_forward(model,data.x,matrices,lambda *args,**kw: nullcontext())
    torch.testing.assert_close(profiled,original,atol=5e-5,rtol=1e-4)
    del original,profiled
    records = []
    for _ in range(data.timing_cfg["repeats"]):
        rows = []
        capture = Stages(DEVICE,rows,{})
        profiled_forward(model,data.x,matrices,capture)
        capture.resolve_events()
        records.append(rows)
    save(path,dict(config=condition,seed=seed,ordinary=ordinary,passes=records,**evidence))


@torch.inference_mode()
def paired(data, groups, choices, out):
    from run_products_week2 import paired_timing
    selected = list(dict.fromkeys(choices[method]["result"]["configuration"]
                                  for method in ("transfer","sensitivity","oracle")))
    for first, second in combinations(selected,2):
        leaf=out/f"paired-{first}__{second}.json"
        if leaf.exists():
            continue
        configs = [tuple(groups[label]["config"]) for label in (first,second)]
        seeds = [None] if all(c[2:]==("all","all") for c in configs) else data.seeds
        samples = []
        for seed in seeds:
            paths, info = {}, {}
            cache = {}
            for name, config in zip((first,second),configs):
                matrices = data.matrices("full",config[2:],supported_seed(config,seed),cache)
                model = data.model(config)
                paths[name] = lambda x, _, forward=model, graph=matrices: forward(x,graph)
                info[name]=[a._nnz() for a in matrices]
            timings, blocks = paired_timing(data.inputs(None),paths,data.timing_cfg,(first,second))
            samples.append(dict(seed=seed,timing=timings,blocks=blocks,edges=info))
            del paths,cache,matrices
            torch.cuda.empty_cache()
        medians = [stat.median(row["timing"][name]["median_seconds"] for row in samples) for name in (first,second)]
        ranges = [[row["timing"][name]["median_seconds"] for row in samples] for name in (first,second)]
        overlap = max(map(min,ranges))<=min(map(max,ranges))
        close = overlap or abs(medians[0]/medians[1]-1)<=.03
        save(leaf,dict(first=first,second=second,samples=samples,practical_tie=close))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase",choices=("pilot","grid"))
    args=parser.parse_args()
    out = Path("results")/args.phase
    out.mkdir(parents=True,exist_ok=True)
    job = os.environ["SLURM_JOB_ID"]
    environment=gpu_info()
    save(out/f"environment-{job}.json",environment)
    smoke()
    if args.phase=="grid":
        assert read(Path("results/pilot/PILOT.json"))["accepted"]
    stage = read(Path("stage-data.json"))
    assert stage["raw_sha256"]==read(FOLDER/"PRODUCTS_RAW_SHA256.json")
    cfg=load_yaml("configs/experiments/zhou_rank_cap.yaml")
    assert stage["historical_cache_sha256"]==cfg["products"]["data"]
    assert stage["split_sha256"]==cfg["products"]["split"]
    cfg["products"]["data"]=stage["cache_sha256"]
    data=Dataset("products",cfg,out,job_id=job)
    del data.test,data.y
    save(out/f"inputs-{job}.json", data.provenance)
    print("Began",args.phase,"on",environment["gpu"],flush=True)
    if args.phase=="pilot":
        pilot(data,out)
        return
    grid(data,cfg,out)
    groups, choices = choose(cfg,out)
    if not (out/"selection.json").exists():
        save(out/"selection.json", dict(choices=choices, groups=groups))
    else:
        assert read(out/"selection.json")["choices"] == choices
    paired(data,groups,choices,out)
    targets = [DENSE,SVD,CAP,TRANSFER,tuple(groups[choices["oracle"]["result"]["configuration"]]["config"])]
    for condition in dict.fromkeys(targets):
        profile(data,condition,out)
    save(out/f"completed-{job}.json", dict(rows=736,points=256,max_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
                                          selection_sha256=sha(out/"selection.json")))


if __name__ == "__main__":
    main()
