"""Run one full depth comparison in an exclusive-to-the-job A100 allocation."""

import argparse
from collections import OrderedDict, defaultdict
from functools import partial
import json
from pathlib import Path
import resource
import shutil
from statistics import median
import time

import torch

from gnn_pruning.config import load_yaml
from gnn_pruning.experiments.flickr_dense import sha, tensors_hash, write
from gnn_pruning.experiments.neighbor_caps import NeighborPrefixes
from gnn_pruning.experiments.products_isolated_layers import composed_forward, isolated_layer, isolated_tail
from gnn_pruning.experiments.products_operator_order import OperatorPath, decompose, factors_for
from msu270_depth_inputs import archived_inputs, check_legacy_mask, prepare_dense, read
from msu270_depth_plan import anchor, graph_key, predictions, row_seeds, write_json


def timed(callback, cfg, device, prepare=None):
    """Save every synchronized wall-clock warm-up and timed sample."""
    torch.cuda.synchronize(device)
    start = time.perf_counter()
    torch.cuda.reset_peak_memory_stats(device)
    warm, samples, copies = [], [], []
    for i in range(cfg["warmup"] + cfg["repeats"]):
        value = None
        if prepare is not None:
            beginning = time.perf_counter()
            value = prepare()
            torch.cuda.synchronize(device)
            copies.append(time.perf_counter()-beginning)
        beginning = time.perf_counter()
        callback(value)
        torch.cuda.synchronize(device)
        (warm if i < cfg["warmup"] else samples).append(time.perf_counter()-beginning)
        del value
    return dict(warmup_seconds=warm, seconds=samples, median_seconds=median(samples),
                peak_allocated_bytes=torch.cuda.max_memory_allocated(device),
                peak_reserved_bytes=torch.cuda.max_memory_reserved(device),
                input_preparation_seconds=copies, wall_seconds=time.perf_counter()-start)


def identity(matrix):
    """Pin ordered receiver/sender coordinates and COO mean weights."""
    return dict(edges=matrix._nnz(),sha256=tensors_hash({"indices":matrix.indices(),"values":matrix.values()}))


class GraphStore:
    """Store finite graphs on disk and keep only a bounded working set on the GPU."""

    def __init__(self,parent,device,out,budget,expected,disk_limit=96 << 30):
        self.parent,self.device,self.out = parent,device,out
        self.budget,self.expected = budget,expected
        self.disk_limit,self.disk_bytes = disk_limit,0
        self.out.mkdir()
        self.graphs,self.gpu = {},OrderedDict()
        self.seed,self.prefixes = None,{}
        self.events = []
        self.dense = self.resident(0,"all",None,"setup")

    def release(self):
        """End a seed phase and release both staging caches."""
        self.prefixes.clear()
        self.gpu.clear()
        self.seed=None

    def resident(self,layer,cap,seed,phase,cache=False):
        """Return the requested verified resident sparse graph."""
        key = graph_key(layer,cap,seed)
        if cap=="all" and hasattr(self,"dense"):
            return self.dense
        if cache and key in self.gpu:
            self.gpu.move_to_end(key)
            return self.gpu[key][0]
        if self.seed!=seed:
            self.prefixes.clear()
            self.seed=seed
        build,read_seconds,store_seconds=0.,0.,0.
        path=self.out/f"{key}.pt"
        if key in self.graphs:
            start=time.perf_counter()
            matrix=torch.load(path,map_location="cpu",weights_only=True)
            read_seconds=time.perf_counter()-start
        else:
            start=time.perf_counter()
            if cap=="all":
                matrix=self.parent
            else:
                if layer not in self.prefixes:
                    self.prefixes[layer]=NeighborPrefixes(self.parent,(seed,0,1,layer),64)
                matrix=self.prefixes[layer].capped(cap)
            build=time.perf_counter()-start
        start=time.perf_counter()
        pin=identity(matrix)
        hash_seconds=time.perf_counter()-start
        if self.expected is not None and pin!=self.expected[key]:
            raise ValueError(f"Archived COO identity mismatch: {key}")
        if key in self.graphs and self.graphs[key]!=pin:
            raise ValueError(f"Cached COO identity mismatch: {key}")
        bytes_used=matrix.indices().numel()*matrix.indices().element_size()+matrix.values().numel()*4
        if key not in self.graphs and cap!="all":
            if self.disk_bytes+bytes_used>self.disk_limit or shutil.disk_usage(self.out).free<bytes_used:
                raise RuntimeError(f"Insufficient graph cache budget for {key}")
            start=time.perf_counter()
            torch.save(matrix,path)
            store_seconds=time.perf_counter()-start
            self.disk_bytes+=path.stat().st_size
        self.graphs[key]=pin
        if cache:
            while self.gpu and sum(size for _, size in self.gpu.values())+bytes_used>self.budget:
                self.gpu.popitem(last=False)
        start=time.perf_counter()
        resident=matrix.to(self.device)
        torch.cuda.synchronize(self.device)
        transfer=time.perf_counter()-start
        if cache and bytes_used<=self.budget:
            self.gpu[key]=(resident,bytes_used)
        self.events.append(dict(key=key,phase=phase,build_seconds=build,read_seconds=read_seconds,
                                store_seconds=store_seconds,hash_seconds=hash_seconds,transfer_seconds=transfer,
                                bytes=bytes_used,**pin))
        return resident

    def matrices(self,plan,config,seed,phase):
        """Stage a seed-matched adjacency for every layer."""
        return tuple(self.resident(i,plan["states"][s][1],seed,phase,cache=True)
                     for i,s in enumerate(config))


def make_model(base, factors, states, config):
    """Construct only the requested benchmark wrapper, sharing frozen weights."""
    if len(config)!=len(base.layers) or len(factors)!=len(config):
        raise ValueError("Config and factor table must match network depth")
    return OperatorPath(base,("HWA",)*len(config),
                        tuple(table.get(states[s][0]) for table,s in zip(factors,config))).eval()


def verify_logits(base,factors,plan,x,graphs,split,labels,archive,expected,cfg,out):
    """Check all logits and confirm the historical validation decisions."""
    from run_products_week1 import exact_comparison

    dense=(0,)*plan["depth"]
    for i, config in enumerate([dense, *plan["diagnostics"]]):
        seed=None if i==0 else plan["diagnostic_seed"]
        matrices=graphs.matrices(plan,config,seed,"parity")
        model=make_model(base,factors,plan["states"],config)
        ref=model(x,matrices).cpu()
        got=composed_forward(model,x,matrices).cpu()
        if not all(torch.isfinite(chunk).all().item() for z in (ref,got)
                   for chunk in z.split(cfg["compare_chunk"])):
            raise ValueError(f"Nonfinite full logits in parity case {i}")
        counts=exact_comparison(ref,got,split["valid"],dict(
            comparison_chunk=cfg["compare_chunk"],logits_atol=cfg["atol"],logits_rtol=cfg["rtol"]))
        assert counts["verified"] and counts["all_disagreements"]==0,counts
        if archive and i==0:
            check_legacy_mask(archive,got,split,labels,expected)
            counts["legacy_mask_equal"]=True
        write(out/f"parity-{i}.json",dict(config=config,seed=seed,**counts))
        del matrices,ref,got
    graphs.release()


def standalone_assembly(plan, isolated, full, dense, tail):
    """Time one estimator at a time for fair standalone acquisition accounting."""
    from itertools import product

    states=plan["states"]

    def assemble(kind):
        result=[]
        for config in product(range(16),repeat=plan["depth"]):
            cells=[]
            for seed in row_seeds(config,states,plan["seeds"]):
                keys=[(i,s,None if states[s][1]=="all" else seed) for i,s in enumerate(config)]
                if kind=="delta":
                    cells.append(dense+sum(isolated[k]-isolated[k[0],0,None] for k in keys))
                else:
                    cells.append(dense+sum(full[k]-dense for k in keys if k[1]))
            result.append(median(cells))
        return result

    assembly, computed = {},{}
    for kind in ("delta","full"):
        start=time.perf_counter()
        computed[kind]=assemble(kind)
        assembly[kind]=time.perf_counter()-start
    rows,aggregate=predictions(plan,isolated,full,dense,tail)
    assert all([row[k] for row in aggregate]==computed[k] for k in computed)
    return rows,aggregate,assembly


@torch.inference_mode()
def measure(base, graph, parent, split, labels, inputs, plan, cfg, expected, trained,
            shared_setup, out, env, job_start):
    """Acquire, freeze and measure within the same GPU allocation."""
    depth=plan["depth"]
    device=graph.device
    x=graph.x
    archive=inputs if depth==2 else None
    archived_matrices=read(cfg["bridge_matrices"]) if archive else None
    weight_hash=tensors_hash(base.state_dict())
    input_hash=tensors_hash({"x":x})
    assert weight_hash==trained["weights_sha256"]
    start=time.perf_counter()
    spectra=decompose(base)
    factors=[{r:factors_for([spectra[i]],[r],device,torch.float32)[0]
              for r in cfg["ranks"] if r!="exact"} for i in range(depth)]
    torch.cuda.synchronize(device)
    factor_seconds=time.perf_counter()-start
    budget=cfg["gpu_cache_gib"] << 30
    start=time.perf_counter()
    gates=GraphStore(parent,device,out/"diagnostic-graphs",budget,archived_matrices,cfg["disk_cache_gib"] << 30)
    verify_logits(base,factors,plan,x,gates,split,labels,archive,expected,cfg,out)
    write(out/"diagnostic-events.json",gates.events)
    del gates
    torch.cuda.empty_cache()
    parity_seconds=time.perf_counter()-start

    graphs=GraphStore(parent,device,out/"graphs",budget,archived_matrices,cfg["disk_cache_gib"] << 30)
    complete=(0,)*depth
    dense_graphs=(graphs.dense,)*depth

    def full_series(config, matrices):
        start=time.perf_counter()
        model=make_model(base,factors,plan["states"],config)
        model_seconds=time.perf_counter()-start
        return dict(model_seconds=model_seconds,**timed(lambda _:model(x,matrices),cfg,device))

    begin=full_series(complete,dense_graphs)
    write(out/"dense-start.json",begin)
    resident=[x]
    capture=[]
    for layer in base.layers[:-1]:
        start=time.perf_counter()
        resident.append(isolated_layer(layer,resident[-1],graphs.dense,"HWA",None))
        torch.cuda.synchronize(device)
        capture.append(time.perf_counter()-start)
    before_hash=[tensors_hash({"activation":h}) for h in resident]
    start=time.perf_counter()
    tail_input=isolated_layer(base.layers[-1],resident[-1],graphs.dense,"HWA",None)
    torch.cuda.synchronize(device)
    tail_capture=time.perf_counter()-start
    tail_hash=tensors_hash({"tail":tail_input})
    tail=timed(partial(isolated_tail,base),cfg,device,tail_input.clone)
    assert tensors_hash({"tail":tail_input})==tail_hash
    del tail_input
    write(out/"tail.json",dict(capture_seconds=tail_capture,timing=tail))

    isolated,full = {},{}
    out.joinpath("acquisition").mkdir()
    last, matrix = None,None
    for sequence, row in enumerate(plan["acquisition"]):
        layer,state,seed=(row[k] for k in ("layer","state","seed"))
        rank,cap=plan["states"][state]
        key=layer,state,seed
        group=layer,cap,seed
        if cap=="all":
            matrix=graphs.dense
        elif group!=last:
            matrix=None
            matrix=graphs.resident(layer,cap,seed,"acquisition")
        last=group
        matrices=list(dense_graphs)
        matrices[layer]=matrix
        results={}
        order=[row["first"],"full" if row["first"]=="isolated" else "isolated"] if state else ["isolated"]
        for kind in order:
            if kind=="isolated":
                start=time.perf_counter()
                callback=partial(isolated_layer,base.layers[layer],resident[layer],matrix,
                                 "HWA",factors[layer].get(rank))
                prepare=time.perf_counter()-start
                stats=dict(model_seconds=prepare,**timed(lambda _:callback(),cfg,device))
                isolated[key]=stats["median_seconds"]*1000
                del callback
            else:
                stats=full_series(anchor(depth,layer,state),matrices)
                full[key]=stats["median_seconds"]*1000
            results[kind]=stats
        write(out/"acquisition"/f"{sequence:03d}.json",dict(sequence=sequence,**row,
                                                             order=order,timings=results))
        del matrices
    del matrix
    graphs.release()
    integrity_start=time.perf_counter()
    assert [tensors_hash({"activation":h}) for h in resident]==before_hash
    del resident
    integrity_seconds=time.perf_counter()-integrity_start
    rows,aggregate,assembly=standalone_assembly(
        plan,isolated,full,begin["median_seconds"]*1000,tail["median_seconds"]*1000)
    write_json(out/"predictions-seed.json",rows)
    write_json(out/"predictions.json",aggregate)
    frozen=dict(epoch=time.time(),seed_sha256=sha(out/"predictions-seed.json"),
                aggregated_sha256=sha(out/"predictions.json"),assembly_seconds=assembly)
    write(out/"FROZEN.json",frozen)
    print(f"L={depth} predictions frozen; held-out controls start",flush=True)

    out.joinpath("controls").mkdir()
    requests=[(c,seed) for seed in [None,*plan["seeds"]] for c in plan["controls"]
              if seed in row_seeds(c,plan["states"],plan["seeds"])]
    for i,(config,seed) in enumerate(requests):
        matrices=graphs.matrices(plan,config,seed,"control")
        result=full_series(config,matrices)
        write(out/"controls"/f"{i:04d}.json",dict(config=config,seed=seed,epoch=time.time(),timing=result))
        del matrices
        if (i+1)%25==0:
            print(f"L={depth} held-out series {i+1}/{len(requests)}",flush=True)
    graphs.release()
    write(out/"dense-end.json",full_series(complete,dense_graphs))

    start=time.perf_counter()
    assert tensors_hash(base.state_dict())==weight_hash
    assert tensors_hash({"x":x})==input_hash
    integrity_seconds+=time.perf_counter()-start
    write(out/"graph-events.json",graphs.events)
    write(out/"graph-identities.json",graphs.graphs)
    if archived_matrices is not None:
        assert graphs.graphs==archived_matrices
    write(out/"completed.json",dict(depth=depth,job=env["job"],counts=plan["counts"],
                                    controls_series=len(requests),setup_seconds=shared_setup,
                                    factorization_seconds=factor_seconds,capture_seconds=capture,
                                    parity_seconds=parity_seconds,integrity_seconds=integrity_seconds,
                                    max_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
                                    wall_seconds=time.perf_counter()-job_start))
    print(f"L={depth} complete",flush=True)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--depth",type=int,required=True,choices=(2,3,4))
    parser.add_argument("--inputs",type=Path,required=True)
    parser.add_argument("--campaign",type=Path,required=True)
    parser.add_argument("--config",type=Path,required=True)
    parser.add_argument("--plan",type=Path,required=True)
    parser.add_argument("--checkpoint",type=Path,help="Existing depth-specific directory with best.pt and FROZEN.json")
    args=parser.parse_args()
    start=time.perf_counter()
    depth=args.depth
    if depth==2 and args.checkpoint:
        parser.error("Depth 2 always uses the pinned archived checkpoint")
    from run_msu270_products import gpu_info

    env=gpu_info()
    assert "A100-SXM4-80GB" in env["gpu"] and env["total_bytes"]>=79*(1<<30)
    assert not torch.is_autocast_enabled()
    attempt=args.campaign/f"L{depth}-job-{env['job']}"
    attempt.mkdir(parents=True)
    cfg=load_yaml(args.config)
    plan=read(args.plan)[str(depth)]
    assert plan["depth"]==depth
    env.update(config_sha256=sha(args.config),plan_sha256=sha(args.plan),
               input_environment_sha256=sha(args.inputs/"env.lock"))
    write(attempt/"environment.json",env)
    x,y,split,adj,expected,stage=archived_inputs(args.inputs,cfg)
    input_seconds=time.perf_counter()-start
    base, graph, trained, setup=prepare_dense(args.inputs,cfg,depth,args.campaign,attempt,
                                             x,y,split,adj,expected,torch.device("cuda",0),
                                             checkpoint=args.checkpoint)
    write(attempt/"inputs.json",dict(cache_sha256=stage["cache_sha256"],split_sha256=expected["split"],
                                    nodes=len(x),matrix_nnz=adj._nnz(),training=trained))
    del x
    measure(base,graph,adj,split,y,args.inputs,plan,cfg,expected,trained,input_seconds+setup,
            attempt,env,start)


if __name__=="__main__":
    main()
