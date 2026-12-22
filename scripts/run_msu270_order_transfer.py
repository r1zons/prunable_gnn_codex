"""One-GPU runners for paired traversal and historical latency transfer."""

import argparse
from decimal import Decimal
from fractions import Fraction
from itertools import product
from pathlib import Path
import random
import shutil
from statistics import median
import subprocess
import sys
import time

import torch

from gnn_pruning.config import load_yaml
from gnn_pruning.experiments.products_series import Graph
from msu270_depth_plan import graph_key
from msu270_followup_protocol import DENSE, atomic, checked, file_hash, key, read, row_id, seeds_for
from msu270_followup_runtime import (
    DEVICE, Inference, Meter, Runtime, environment, parity, stats, sync, tensors_hash, timings,
)
from msu270_order_transfer_policy import execute
from msu270_replication_inputs import dataset_inputs
from run_msu270_followup_cost import confirm, memory
from run_msu270_replication_boundary import fit

STUDY = Path("research/experiments/msu270_order_timing_transfer_20261222")
CONFIG = Path("configs/experiments/msu270_order_timing_transfer.yaml")
CURRENT = {"profile_four":"profile", "profile_zero":"profile", "transfer":"winner", "top_two":"top-two"}


class TracedInference(Inference):
    """Reuse benchmark graph operations and record each LRU touch."""

    def __init__(self,data,condition,meter):
        super().__init__(data,condition,meter)
        self.accesses=[]
        self.purpose="init"
        self.point=None

    def resident(self,layer,cap,seed):
        name=graph_key(layer,cap,seed)
        before=list(self.gpu)
        hit=(cap=="all" or name in self.gpu)
        value=super().resident(layer,cap,seed)
        after=list(self.gpu)
        self.accesses.append(dict(purpose=self.purpose, point=self.point, matrix=name,
                                  bytes=value._nnz()*20, hit=hit,
                                  evicted=[k for k in before if k not in after],
                                  resident_bytes=sum(size for _, size in self.gpu.values())))
        return value

    @torch.inference_mode()
    def scored(self,point,edge):
        path,graphs=self.build(point,edge)
        with self.meter.stage("validation"):
            logits=path(self.data.features,graphs)[self.data.valid]
            scored=stats(logits,self.data.truth)
            # Fixed rows for numerical comparison across orders on validation only.
            sample=logits[::max(1,len(logits)//16)][:16].cpu().tolist()
            sync()
        self.meter.calls["validation"] += 1
        return scored, sample


def inputs(args):
    cfg=load_yaml(CONFIG)
    ref=load_yaml(cfg["reference"])
    frozen=read(STUDY/"INPUTS.json")
    pin=frozen["datasets"][args.dataset]
    work=args.inventory/f"inputs-{args.dataset}"
    ready=read(checked(work/"ready.json",pin["ready_sha256"]))
    if ready["pilot"] or len(ready["prepared"])!=18 or ready["common_sha256"]!=pin["ready_tensor_sha256"]:
        raise ValueError("Invalid production inventory")
    return cfg,ref,frozen,pin,work


def train(args,ref,pin,out,env):
    """Keep archived initialization, minibatch, optimizer and first-best rules."""
    if not (args.archive/"arxiv-data/RELEASE_v1.txt").is_file() and args.dataset=="arxiv":
        raise RuntimeError("Verified read-only Arxiv cache absent")
    ds=ref["datasets"][args.dataset]
    recipe=load_yaml(ds["recipe"])
    started=time.perf_counter()
    x,y,split,parent,provenance,_=dataset_inputs(args.dataset,ref,recipe,args.products,args.archive,None)
    if provenance != {"inputs":pin["inputs"],"labels_sha256":pin["labels_sha256"]}:
        raise ValueError("Training input provenance changed")
    graph=Graph(x,parent,y,split,DEVICE)
    assert set(graph.splits)=={"train","valid"} and int((graph.y>=0).sum())==sum(map(len,split.values()))
    atomic(out/"identity.json",dict(environment=env, dataset=args.dataset, seed=args.seed,
                                    provenance=provenance,label_scope=sorted(graph.splits),setup_seconds=time.perf_counter()-started))
    base,receipt=fit(ref,recipe,graph,parent,split,ds["classes"],args.seed,out,pilot=False)
    atomic(out/"model.json",dict(dataset=args.dataset,seed=args.seed,sha256=receipt["sha256"],
                                weights=receipt["weights"],architecture=receipt["architecture"],folder="."))
    del base, graph



def recover_training(args,cfg,ref,pin,out,source):
    """Reuse the completed original training without repeating any optimizer update."""
    old=read(source/"identity.json")
    receipt=read(source/"training.json")
    model=read(source/"model.json")
    history=read(source/"dense/history.json")
    schedule=load_yaml(ref["datasets"][args.dataset]["recipe"])["dense"]["evaluate"]
    assert [r["update"] for r in history]==schedule
    best=max(history,key=lambda r:r["validation"]["correct"])
    assert receipt["update"]==best["update"] and receipt["validation"]==best["validation"]
    assert old["dataset"]==model["dataset"]==args.dataset and old["seed"]==model["seed"]==args.seed
    assert old["label_scope"]==["train","valid"] and old["provenance"]["labels_sha256"]==pin["labels_sha256"]
    assert model["sha256"]==receipt["sha256"] and model["weights"]==receipt["weights"]
    assert checked(source/"dense/best.pt",receipt["sha256"])
    if any(source.glob("block-*/completed.json")) or (source/"grid").exists():
        raise ValueError("Recovery source unexpectedly has complete timing evidence")
    existing=[p for p in source.glob("block-*/*") if p.name!="identity.json"]
    if existing:
        raise ValueError("Recovery source contains timing observations")
    (out/"dense").mkdir()
    files=("identity.json","training_start.json","training.json","model.json","dense/best.pt","dense/history.json")
    for name in files:
        shutil.copyfile(source/name,out/name)
    atomic(out/"recovery.json",dict(source_training_job=old["environment"]["job"],
                                     evidence_sha256={f:file_hash(out/f) for f in files}))


def get_runtime(args,cfg,ref,frozen,pin,ready):
    if args.model is not None:
        reference=read(args.model/"model.json")
        root=args.model
    else:
        reference=next(m for m in frozen["models"] if (m["dataset"],m["seed"])==(args.dataset,args.seed))
        root=args.archive
    return Runtime(args.dataset,reference,pin,root,ready,cfg,ref)


def worker(args,cfg,ref,data,env):
    """Measure one independent arm from ready Dense through deployment materialization."""
    meter=Meter()
    observations={}
    sync()
    torch.cuda.reset_peak_memory_stats()
    tick=time.perf_counter()
    runner=TracedInference(data,args.condition,meter)
    spent=0.0
    evidence={}
    if args.arm in CURRENT:
        with meter.stage("historical_input"):
            evidence=read(STUDY/f"{CURRENT[args.arm]}-{args.dataset}.json")

    def measure(point,val,timer,phase):
        nonlocal spent
        started=time.perf_counter()
        name=key(point)
        cases=observations.setdefault(name,{})
        runner.point=name
        for edge in seeds_for(point,ref):
            rid=row_id(point,edge)
            rec=cases.setdefault(rid,dict(edge_seed=edge))
            if val:
                runner.purpose="validation"
                rec["validation"],rec["sample"]=runner.scored(point,edge)
                rec["validation_phase"]=phase
            if timer:
                runner.purpose="timing"
                rec["timing"]=runner.latency(point,edge)
                rec["timing_phase"]=phase
        accuracy=sum(Fraction(c["validation"]["correct"],c["validation"]["count"]) for c in cases.values())/len(cases)
        latency=median(Decimal(str(c["timing"]["median_seconds"])) for c in cases.values()) if timer else None
        spent+=time.perf_counter()-started
        return accuracy,latency

    if args.phase=="pilot-worker":
        candidates=[DENSE,(64,"exact",4,"all")]
        for point in candidates:
            measure(point,True,True,"pilot")
        choice=candidates[-1]
        trace=[dict(key=key(p),validation=True,timing=True,phase="pilot") for p in candidates]
    else:
        start=time.perf_counter()
        choice,trace=execute(args.arm,measure,ref,evidence,args.out)
        meter.stages["policy_generation_selection_and_bookkeeping"]=time.perf_counter()-start-spent
    search_seconds=time.perf_counter()-tick
    deploy=time.perf_counter()
    runner.purpose="final"
    runner.point=key(choice)
    edge=None if choice[2:]==DENSE[2:] else cfg["deployment_seed"]
    deployment=runner.build(choice,edge)
    sync()
    elapsed=time.perf_counter()-tick
    final_seconds=time.perf_counter()-deploy
    peaks=memory()
    del deployment
    assert tensors_hash(data.model.state_dict())==data.model_ref["weights"]
    evidence=dict(environment=env,checkpoint=data.model_ref["sha256"],weights=data.model_ref["weights"],
                  observations=observations, trace=trace, selected=key(choice), arm=args.arm, condition=args.condition,
                  setup=data.setup, search_seconds=search_seconds, final_seconds=final_seconds,
                  preparation=meter.summary(elapsed), memory=peaks, cache_accesses=runner.accesses,
                  cache_bytes_read=runner.prepared_bytes, peak_cached_bytes=runner.max_resident_bytes)
    atomic(args.out/"result.json",evidence)


def paired_block(args,cfg,ref,env,out,order,condition,rep):
    out.mkdir()
    atomic(out/"identity.json",dict(dataset=args.dataset,seed=args.seed,condition=condition,rep=rep,
                                    study=args.study,order=order,environment=env))
    # Each subprocess owns its CUDA context and all policy caches.
    call(args,"dense-control",out/"dense_start.json")
    selected={}
    for arm in order:
        leaf=out/arm
        leaf.mkdir()
        tick=time.perf_counter()
        call(args,"arm",leaf,arm=arm,condition=condition)
        result=read(leaf/"result.json")
        if result["environment"]["gpu_uuid"] != env["gpu_uuid"]:
            raise ValueError("Paired block changed device")
        selected[arm]=result["selected"]
        atomic(leaf/"process.json",dict(seconds=time.perf_counter()-tick))
    selected["dense"]=key(DENSE)
    atomic(out/"choices.json",selected)
    call(args,"confirm",out)
    atomic(out/"completed.json",dict(job=env["job"],seed=args.seed))


def call(args,phase,out,**flags):
    command=[sys.executable,"-u",__file__,phase,args.study,args.dataset,str(args.seed),str(args.archive),
             str(args.inventory),str(args.products),str(args.campaign),"--out",str(out)]
    if args.model is not None:
        command.extend(("--model",str(args.model)))
    for k,v in flags.items():
        command.extend(("--"+k,str(v)))
    subprocess.run(command,check=True)


def independent_grid(args,cfg,ref,data,env):
    """Open the grid only after the checksum-locked online blocks are complete."""
    if len(list(args.model.glob("block-*/completed.json"))) != 2*cfg["repetitions"]:
        raise ValueError("Independent grid requires all six completed online blocks")
    barrier={p.parent.name:file_hash(p) for p in args.model.glob("block-*/choices.json")}
    if len(barrier)!=2*cfg["repetitions"]:
        raise ValueError("Missing frozen online choices")
    atomic(args.out/"barrier.json",barrier)
    rows=args.out/"rows"
    rows.mkdir()
    cache=data.session("prepared",Meter())
    ranks=tuple(ref["ranks"])
    rng=random.Random(ref["timing_order_seed"]+args.seed)
    control=parity(data)
    for caps in product(ref["caps"],repeat=2):
        pairs=list(product(ranks,repeat=2))
        rng.shuffle(pairs)
        for pair in pairs:
            point=(*pair,*caps)
            for edge in seeds_for(point,ref):
                validation=cache.score(point,edge)
                samples=cache.latency(point,edge)
                graphs=[data.data_ref["graph_pins"][graph_key(layer,cap,edge)] for layer,cap in enumerate(point[2:])]
                atomic(rows/(row_id(point,edge)+".json"),
                       dict(point=key(point),edge_seed=edge,validation=validation,timing=samples,graph_pins=graphs))
    assert len(list(rows.glob("*.json")))==736 and tensors_hash(data.model.state_dict())==data.model_ref["weights"]
    atomic(args.out/"completed.json",dict(environment=env,weights=data.model_ref["weights"],
                                         checkpoint=data.model_ref["sha256"],parity=control,memory=memory()))


def main(args):
    cfg,ref,frozen,pin,ready=inputs(args)
    env=environment()
    if args.phase=="campaign":
        checked(args.products/"env.lock",frozen["environment_lock_sha256"])
        checked(ready/"ready.pt",pin["ready_tensor_sha256"])
        out=args.campaign/f"{args.study}-{args.dataset}-{args.seed}-job-{env['job']}"
        out.mkdir()
        if args.study=="B":
            if args.recover_from is None:
                call(args,"train",out)
            else:
                recover_training(args,cfg,ref,pin,out,args.recover_from)
            args.model=out
        work=frozen["schedule"][f"{args.study}-{args.dataset}-{args.seed}"]
        index=(0 if args.dataset=="arxiv" else 3)+(cfg["fresh_seeds"] if args.study=="B" else ref["training_seeds"]).index(args.seed)
        for rep in range(cfg["repetitions"]):
            for condition in cfg["cache_conditions"][::1 if (index+rep)%2==0 else -1]:
                paired_block(args,cfg,ref,env,out/f"block-{condition}-{rep}",work[f"{condition}-{rep}"],condition,rep)
                print("BLOCK",args.study,args.dataset,args.seed,condition,rep,flush=True)
        if args.study=="B":
            (out/"grid").mkdir()
            call(args,"grid",out/"grid")
        atomic(out/"completed.json",env)
        return
    if args.phase=="pilot":
        out=args.campaign/f"pilot-{args.dataset}-job-{env['job']}"
        out.mkdir()
        checked(ready/"ready.pt",pin["ready_tensor_sha256"])
        call(args,"pilot-parity",out/"parity.json")
        for condition in cfg["cache_conditions"]:
            leaf=out/condition
            leaf.mkdir()
            call(args,"pilot-worker",leaf,condition=condition)
        atomic(out/"completed.json",env)
        return
    if args.phase=="train":
        if args.study!="B" or args.seed not in cfg["fresh_seeds"] or (args.out/"model.json").exists():
            raise ValueError("Unexpected or duplicate training")
        train(args,ref,pin,args.out,env)
        return
    data=get_runtime(args,cfg,ref,frozen,pin,ready)
    if args.phase in ("arm","pilot-worker"):
        worker(args,cfg,ref,data,env)
    elif args.phase=="pilot-parity":
        atomic(args.out,dict(parity=parity(data),memory=memory(),scope=["valid"]))
    elif args.phase=="dense-control":
        atomic(args.out,dict(**data.session("prepared",Meter()).latency(DENSE,None),environment=env))
    elif args.phase=="confirm":
        before=read(args.out/"dense_start.json")
        assert before["environment"]["gpu_uuid"]==env["gpu_uuid"]
        names=read(args.out/"choices.json")
        pairs=({"rank_outer","cap_outer"},) if args.study=="A" else (
            {"profile_four","fresh"},{"profile_four","profile_zero"},{"profile_four","transfer"},
            {"fresh","dense"},{"fresh","transfer"},{"profile_four","dense"})
        rec=confirm(data,names,cfg,ref,cfg["order_seed"]+args.seed+read(args.out/"identity.json")["rep"],before,pairs)
        atomic(args.out/"confirmation.json",dict(**rec,environment=env))
    elif args.phase=="grid":
        independent_grid(args,cfg,ref,data,env)


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("phase",choices=("pilot","pilot-worker","pilot-parity","campaign","train","arm","dense-control","confirm","grid"))
    cli.add_argument("study",choices=("A","B"))
    cli.add_argument("dataset",choices=("arxiv","products"))
    cli.add_argument("seed",type=int)
    for arg in ("archive","inventory","products","campaign"):
        cli.add_argument(arg,type=Path)
    cli.add_argument("--out",type=Path)
    cli.add_argument("--model",type=Path)
    cli.add_argument("--recover-from",type=Path)
    cli.add_argument("--arm")
    cli.add_argument("--condition",choices=("cold","prepared"))
    main(cli.parse_args())
