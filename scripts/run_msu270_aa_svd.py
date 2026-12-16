"""Fit frozen Products neighbor factors and benchmark resident one-A100 inference."""

import argparse
from copy import deepcopy
from hashlib import sha256
import json
import os
from pathlib import Path
import resource
import statistics as stat
import time

import numpy as np
import torch

from gnn_pruning.config import load_yaml
from gnn_pruning.experiments.flickr_dense import sha, tensors_hash
from gnn_pruning.experiments.products_aa_svd import (
    anchored, bases, errors, moments, selected_destinations, squared_residual,
)
from gnn_pruning.experiments.products_isolated_layers import composed_forward, isolated_layer, isolated_tail
from gnn_pruning.experiments.products_operator_order import OperatorPath, decompose, factors_for
from gnn_pruning.experiments.products_series import reload_model
from msu270_aa_svd_plan import schedule
from msu270_depth_inputs import archived_inputs, read
from msu270_depth_plan import graph_key
from run_msu270_depth_scaling import GraphStore
from run_msu270_products import gpu_info, save
from run_products_week1 import exact_comparison


CFG = Path("configs/experiments/msu270_aa_svd.yaml")
PLAN = Path("research/experiments/msu270_aa_svd_20261216/PLAN.json")
DEVICE = torch.device("cuda",0)
DENSE = ("exact","exact","all","all")


def key(condition, seed, arm=None):
    """Stable artifact key for one scientific condition and edge seed."""
    parts=[*condition,seed]
    if arm is not None:
        parts.append(arm)
    return "-".join(map(str,parts))


def sync():
    torch.cuda.synchronize(DEVICE)


def torch_save(path, tensor):
    """Publish a complete file within an immutable attempt."""
    tmp=path.with_suffix(".tmp")
    assert not path.exists()
    torch.save(tensor,tmp)
    tmp.replace(path)


def latency(callbacks, orders, warmup):
    """Run each full pass separately while rotating the order of the arms."""
    assert not torch.is_grad_enabled() and not torch.is_autocast_enabled()
    values={name:dict(warm=[],timed=[],allocated=[],reserved=[]) for name in callbacks}
    sync()
    start=time.perf_counter()
    for i, order in enumerate(orders):
        for name in order:
            torch.cuda.reset_peak_memory_stats(DEVICE)
            tick=time.perf_counter()
            callbacks[name]()
            sync()
            row=values[name]
            row["warm" if i<warmup else "timed"].append(time.perf_counter()-tick)
            row["allocated"].append(torch.cuda.max_memory_allocated(DEVICE))
            row["reserved"].append(torch.cuda.max_memory_reserved(DEVICE))
    wall=time.perf_counter()-start
    return {key:dict(warmup_seconds=row["warm"],seconds=row["timed"],median_seconds=stat.median(row["timed"]),
                     mean_seconds=stat.mean(row["timed"]),stdev_seconds=stat.stdev(row["timed"]),
                     peak_allocated_bytes=max(row["allocated"]),peak_reserved_bytes=max(row["reserved"]),
                     block_wall_seconds=wall) for key,row in values.items()}


def validation(logits, valid, truth):
    """Score only the official validation rows and keep auditable counts."""
    selected=logits[valid.to(logits.device)]
    assert bool(torch.isfinite(selected).all())
    pred=selected.argmax(1).cpu()
    classes=selected.size(1)
    confusion=torch.bincount(classes*truth+pred,minlength=classes**2).reshape(classes,classes)
    support=confusion.sum(0)+confusion.sum(1)
    correct=int(confusion.trace())
    f1=(2*confusion.diag().double()/support.clamp_min(1))[support>0].mean()
    return dict(correct=correct,count=len(truth),accuracy=correct/len(truth),
                macro_f1=float(f1),confusion=confusion.tolist()),pred


def dense_mask(inputs,pred,truth,correct):
    """Confirm the frozen Dense evidence using only validation labels."""
    flags=pred.eq(truth).numpy()
    with np.load(inputs/"products-control.npz",allow_pickle=False) as archive:
        assert int(flags.sum())==correct and np.array_equal(flags,archive["valid_dense"])


class Calibration:
    """Collect unlabeled activations and fit compact factors with explicit provenance."""

    def __init__(self, base, x, split, graphs, cfg, out):
        self.base,self.x,self.graphs,self.cfg,self.out=base,x,graphs,cfg,out
        self.cache={}
        self.events=[]
        self.pairs={}
        for folder in ("factors","moments"):
            (out/folder).mkdir()
        ids=torch.sort(torch.cat((split["train"],split["valid"]))).values
        assert len(ids)==196615+39323 and torch.unique(ids).numel()==len(ids)
        self.ids=ids
        self.rows={name:torch.searchsorted(ids,split[name]).to(DEVICE) for name in ("train","valid")}
        self.train_hash=tensors_hash({"train":split["train"]})
        self.weight=[l.neighbor_branch.projection.weight.T.detach().cpu().double().contiguous() for l in base.layers]
        tick=time.perf_counter()
        self.svd=decompose(base)
        self.events.append(dict(kind="weight_svd",seconds=time.perf_counter()-tick))
        self.full_compact=self.compact("all")
        tick=time.perf_counter()
        first=isolated_layer(base.layers[0],x,graphs.dense,"HWA",None)
        self.teacher_inputs=[torch.sparse.mm(self.full_compact,features) for features in (x,first)]
        self.targets=[h.double()@w.to(DEVICE) for h,w in zip(self.teacher_inputs,self.weight)]
        self.teacher_pre=[torch.sparse.mm(self.full_compact,features@w.to(DEVICE,torch.float32))
                          for features,w in zip((x,first),self.weight)]
        self.teacher_post=[layer.neighbor_branch.normalize(pre.clone())
                           for layer,pre in zip(base.layers,self.teacher_pre)]
        sync()
        self.events.append(dict(kind="teacher_collection",seconds=time.perf_counter()-tick))
        self.gg=[]
        for layer,input in enumerate(self.teacher_inputs):
            tick=time.perf_counter()
            gram,_,_=moments(input,None,self.rows["train"],cfg["chunk"])
            self.gg.append(gram)
            self.events.append(dict(kind="teacher_gram",layer=layer+1,seconds=time.perf_counter()-tick))

    def compact(self, label):
        """Materialize the needed COO rows with the original source orientation."""
        if label=="all" and hasattr(self,"full_compact"):
            return self.full_compact
        tick=time.perf_counter()
        graph=self.graphs.parent if label=="all" else torch.load(
            self.graphs.out/f"{label}.pt",map_location="cpu",weights_only=True)
        sliced=selected_destinations(graph,self.ids)
        construction=time.perf_counter()-tick
        tick=time.perf_counter()
        device=sliced.to(DEVICE)
        sync()
        self.events.append(dict(kind="destination_matrix",graph=label,edges=sliced._nnz(),
                                construction_seconds=construction,transfer_seconds=time.perf_counter()-tick))
        return device

    def matrices(self, condition, seed, phase):
        cfg=dict(states=[[None,condition[2]],[None,condition[3]]])
        return self.graphs.matrices(cfg,(0,1),seed,phase)

    def fit(self, layer, rank, method, compact, features, graph_name, upstream):
        """Reuse only when calibration features, target and rank have identical provenance."""
        spec=dict(layer=layer+1,rank=rank,method=method,train_ids_sha256=self.train_hash)
        if method in ("A","C"):
            spec.update(graph=graph_name,graph_sha256=self.graphs.graphs[graph_name]["sha256"],upstream=upstream)
        tag=sha256(json.dumps(spec,sort_keys=True).encode()).hexdigest()[:24]
        if tag in self.cache:
            return self.cache[tag],tag,True
        cfg=self.cfg
        train=self.rows["train"]
        weight=self.weight[layer]
        weights=(self.svd[layer],)
        timing={}
        evidence={}
        gram=cross=None
        energy=0.
        tick=time.perf_counter()
        if method=="F":
            gram=self.gg[layer]
        elif method in ("A","C"):
            student=torch.sparse.mm(compact,features)
            gram,cross,energy=moments(student,self.targets[layer] if method=="A" else None,train,cfg["chunk"])
            del student
        timing["moments_seconds"]=time.perf_counter()-tick
        tick=time.perf_counter()
        if method=="S":
            pair=factors_for(weights,(rank,),torch.device("cpu"),torch.float64)[0]
            evidence=dict(solver="weight_svd",effective_rank=rank)
        elif method in ("F","C"):
            pair,eigenvalues=bases(weight,gram,rank)
            values=torch.linalg.eigvalsh(gram)
            keep=values>cfg["cutoff"]*values[-1]
            evidence=dict(solver="output_gram",input_rank=int(keep.sum()),gram_condition=float(values[-1]/values[keep][0]),
                          effective_rank=int((eigenvalues[-rank:]>cfg["cutoff"]*eigenvalues[-1]).sum()))
        else:
            pair,evidence=anchored(gram,cross,rank,cfg["cutoff"])
            fit=squared_residual(gram,cross,energy,pair)
            controls=dict(ss=factors_for(weights,(rank,),torch.device("cpu"),torch.float64)[0],
                          f=bases(weight,self.gg[layer],rank)[0],c=bases(weight,gram,rank)[0])
            alternatives={name:squared_residual(gram,cross,energy,factor) for name,factor in controls.items()}
            assert fit <= min(alternatives.values())+max(1.,energy)*1e-9,(fit,alternatives)
            evidence.update(training_residual_ss=fit,teacher_ss=energy,matched_residual_ss=alternatives)
        timing["solver_seconds"]=time.perf_counter()-tick
        tick=time.perf_counter()
        pair=tuple(t.float().contiguous() for t in pair)
        gpu=tuple(t.to(DEVICE) for t in pair)
        sync()
        timing["factor_conversion_seconds"]=time.perf_counter()-tick
        tick=time.perf_counter()
        path=self.out/"factors"/f"{tag}.pt"
        torch_save(path,dict(left=pair[0],right=pair[1]))
        moment_path=self.out/"moments"/f"{tag}.pt"
        if gram is not None:
            torch_save(moment_path,dict(gram=gram,cross=cross,energy=energy,weight=weight))
        spec.update(**evidence,**timing,factor_sha256=sha(path),factor_bytes=sum(t.numel()*t.element_size() for t in pair),
                    moment_sha256=sha(moment_path) if gram is not None else None)
        save(path.with_suffix(".json"),spec)
        self.events.append(dict(kind="write_factor",factor=tag,seconds=time.perf_counter()-tick,**timing))
        self.cache[tag]=gpu
        return gpu,tag,False

    def reconstruction(self, layer, compact, features, factor):
        """Evaluate the actual narrow operation and original normalization."""
        left,right=factor
        value=torch.sparse.mm(compact,features@left)@right
        model=self.base.layers[layer].neighbor_branch
        normalized=model.normalize(value.clone())
        return {name:dict(pre=errors(value,self.teacher_pre[layer],ids,self.cfg["chunk"]),
                          post=errors(normalized,self.teacher_post[layer],ids,self.cfg["chunk"]))
                for name,ids in self.rows.items()}

    def prepare(self, condition, seed, arms, phase):
        """Propagate the actual first-layer output for every calibration arm."""
        graphs=self.matrices(condition,seed,phase)
        graph_names=[graph_key(i,c,seed) for i,c in enumerate(condition[2:])]
        compact=[self.compact(c) for c in graph_names]
        first={}
        models, records = {}, {}
        for arm in arms:
            tick=time.perf_counter()
            a,id1,reuse1=self.fit(0,condition[0],arm[0],compact[0],self.x,graph_names[0],None)
            capture_seconds=0.
            diagnostics_seconds=0.
            if id1 not in first:
                started=time.perf_counter()
                h=isolated_layer(self.base.layers[0],self.x,graphs[0],"HWA",a)
                sync()
                capture_seconds=time.perf_counter()-started
                started=time.perf_counter()
                first[id1]=h,self.reconstruction(0,compact[0],self.x,a)
                diagnostics_seconds=time.perf_counter()-started
            h, first_errors=first[id1]
            upstream=dict(factor=id1,graph=graph_names[0],
                          graph_sha256=self.graphs.graphs[graph_names[0]]["sha256"])
            b,id2,reuse2=self.fit(1,condition[1],arm[1],compact[1],h,graph_names[1],upstream)
            started=time.perf_counter()
            second_errors=self.reconstruction(1,compact[1],h,b)
            sync()
            diagnostics_seconds+=time.perf_counter()-started
            models[arm]=OperatorPath(self.base,("HWA","HWA"),(a,b)).eval()
            records[arm]=dict(factors=[id1,id2],reused=[reuse1,reuse2],
                              graph_sha256=[self.graphs.graphs[name]["sha256"] for name in graph_names],
                              graph_edges=[self.graphs.graphs[name]["edges"] for name in graph_names],
                              reconstruction=[first_errors,second_errors],preparation_seconds=time.perf_counter()-tick,
                              capture_seconds=capture_seconds,diagnostics_seconds=diagnostics_seconds)
            self.pairs[key(condition,seed,arm)]=id1,id2
        return graphs,models,records


def independent_wide(base,x,matrices,factors):
    """Reconstruct dense-rank matrices and run the distinct full-width neighbor path."""
    for layer,matrix,(left,right) in zip(base.layers,matrices,factors):
        features=layer.dropout(x)
        own=layer.self_branch.normalize(layer.self_branch.projection(features))
        pre=torch.sparse.mm(matrix,features@(left@right))
        x=torch.cat((own,layer.neighbor_branch.normalize(pre)),dim=1)
    return isolated_tail(base,x)


def compare_logits(reference,candidate,valid,cfg):
    """Keep the original all-node diagnostic and localize exceptions to the validation rows."""
    for value in (reference,candidate):
        assert all(torch.isfinite(chunk).all().item() for chunk in value.split(cfg["comparison_chunk"]))
    result=exact_comparison(reference,candidate,valid,cfg)
    lhs,rhs=reference[valid],candidate[valid]
    bound=cfg["logits_atol"]+cfg["logits_rtol"]*lhs.abs()
    result["validation_out_of_tolerance"]=int(((lhs-rhs).abs()>bound).sum())
    return result


def forward_gate(base,x,graphs,model,valid,cfg):
    """Separate arithmetic reordering from the correctness of the deployed path."""
    factors=model.factors
    narrow=model(x,graphs).cpu()
    explicit=composed_forward(model,x,graphs).cpu()
    operational=compare_logits(explicit,narrow,valid,cfg)
    del explicit
    wide=independent_wide(base,x,graphs,factors).cpu()
    fp32=compare_logits(wide,narrow,valid,cfg)
    del wide
    # Float64 isolates algebraic equivalence of the two associations while
    # preserving the actual stored factors and the topology of both layers.
    accurate_base=deepcopy(base).double()
    matrices64=tuple(matrix.to(torch.float64) for matrix in graphs)
    factors64=tuple(tuple(f.double() for f in pair) for pair in factors)
    x64=x.double()
    high=OperatorPath(accurate_base,("HWA","HWA"),factors64).eval()
    reference=independent_wide(accurate_base,x64,matrices64,factors64).cpu()
    factored=high(x64,matrices64).cpu()
    algebra=compare_logits(reference,factored,valid,cfg)
    against_reference=compare_logits(reference,narrow,valid,cfg)
    approved=(operational["verified"] and algebra["verified"] and algebra["all_disagreements"]==0 and
              fp32["disagreements_beyond_error_bound"]==0 and
              against_reference["disagreements_beyond_error_bound"]==0 and
              fp32["validation_disagreements"]==0 and against_reference["validation_disagreements"]==0 and
              fp32["validation_out_of_tolerance"]==0 and against_reference["validation_out_of_tolerance"]==0)
    return dict(operational_fp32=operational,wide_vs_narrow_fp32=fp32,
                wide_vs_narrow_fp64=algebra,narrow_fp32_vs_wide_fp64=against_reference,
                approved=approved,peak_reserved_bytes=torch.cuda.max_memory_reserved(DEVICE))


def pilot(base,calibration,cfg,expected,inputs,valid,truth,out):
    """Gate the full run with archived quality and an independent AA forward."""
    started=time.perf_counter()
    dense=OperatorPath(base,("HWA","HWA")).eval()
    x=calibration.x
    graphs=(calibration.graphs.dense,)*2
    logits=dense(x,graphs)
    scores,pred=validation(logits,valid,truth)
    dense_mask(inputs,pred,truth,expected["correct"])
    results=[dict(config=DENSE,seed=None,validation=scores,mask_equal=True)]
    del logits
    controls=[((64,32,"all","all"),None,cfg["pilot_full_correct"]),
              (tuple(cfg["pilot_finite"]),cfg["pilot_seed"],cfg["pilot_finite_correct"])]
    for condition,seed,correct in controls:
        matrices=calibration.matrices(condition,seed,"pilot")
        weights=factors_for(calibration.svd,condition[:2],DEVICE,torch.float32)
        model=OperatorPath(base,("HWA","HWA"),weights).eval()
        stats,_=validation(model(x,matrices),valid,truth)
        assert stats["correct"]==correct,(condition,stats["correct"],correct)
        results.append(dict(config=condition,seed=seed,validation=stats))
    assert results[0]["validation"]["correct"]==expected["correct"]
    save(out/"controls.json",results)
    condition,seed=cfg["primary"],cfg["pilot_seed"]
    graphs, models, preparation=calibration.prepare(condition,seed,["SS","CC","AA"],"pilot")
    prepare_peak=torch.cuda.max_memory_reserved(DEVICE)
    parity=forward_gate(base,x,graphs,models["AA"],valid,dict(comparison_chunk=cfg["chunk"],
        logits_atol=expected["atol"],logits_rtol=expected["rtol"]))
    save(out/"parity.json",parity)
    assert parity["approved"],parity
    torch.cuda.empty_cache()
    orders=[["SS","CC","AA"][i:]+["SS","CC","AA"][:i] for i in [0,1,2,0,1,2,0]]
    times=latency({arm:lambda model=model:model(x,graphs) for arm,model in models.items()},orders,2)
    save(out/"PILOT.json",dict(controls=results,parity=parity,preparation=preparation,timing=times,
        elapsed_seconds=time.perf_counter()-started,peak_reserved=max(prepare_peak,
            *(r["peak_reserved_bytes"] for r in times.values()))))


def record_model(out,condition,seed,arm,stats,pred,timing,**extras):
    name=key(condition,seed,arm)
    path=out/"predictions"/f"{name}.pt"
    torch_save(path,pred.to(torch.uint8))
    save(out/"rows"/f"{name}.json",dict(config=condition,seed=seed,arm=arm,validation=stats,timing=timing,
                                       prediction_sha256=sha(path),**extras))


def production(calibration,cfg,plan,valid,truth,out,inputs,expected):
    """Keep calibration, scoring and setup outside every timed full-model pass."""
    base,x=calibration.base,calibration.x
    for folder in ("rows","predictions","pairs"):
        (out/folder).mkdir()
    dense=OperatorPath(base,("HWA","HWA")).eval()
    matrices=(calibration.graphs.dense,)*2
    orders=[["Dense"]]*(cfg["warmup"]+cfg["repeats"])
    begin=latency({"Dense":lambda:dense(x,matrices)},orders,cfg["warmup"])["Dense"]
    logits=dense(x,matrices)
    scores,pred=validation(logits,valid,truth)
    dense_mask(inputs,pred,truth,expected["correct"])
    record_model(out,DENSE,None,"Dense",scores,pred,begin)
    del logits
    torch_save(out/"validation-labels.pt",truth.to(torch.uint8))
    by_seed = lambda item: -1 if item["seed"] is None else item["seed"]
    for group in sorted(plan["groups"],key=by_seed):
        condition,seed=group["config"],group["seed"]
        graphs,models,records=calibration.prepare(condition,seed,group["arms"],"acquisition")
        measures=latency({arm:lambda model=model:model(x,graphs) for arm,model in models.items()},group["orders"],cfg["warmup"])
        scores={}
        for arm,model in models.items():
            tick=time.perf_counter()
            stats,pred=validation(model(x,graphs),valid,truth)
            sync()
            scores[arm]=(stats,pred,time.perf_counter()-tick)
        ss=scores["SS"][1].eq(truth)
        for arm in group["arms"]:
            stats,pred,score_seconds=scores[arm]
            correct=pred.eq(truth)
            record_model(out,condition,seed,arm,stats,pred,measures[arm],**records[arm],
                         score_seconds=score_seconds, corrected=int((correct & ~ss).sum()),
                         broken=int((ss & ~correct).sum()))
        print("Group complete",key(condition,seed),flush=True)
    save(out/"dense-end.json",latency({"Dense":lambda:dense(x,matrices)},orders,cfg["warmup"])["Dense"])
    for item in plan["paired"]:
        for seed in cfg["edge_seeds"]:
            callbacks={}
            for n,(condition,method) in enumerate(zip(item["conditions"],item["methods"])):
                graphs=calibration.matrices(condition,seed,"paired")
                factors=[calibration.cache[k] for k in calibration.pairs[key(condition,seed,method)]]
                model=OperatorPath(base,("HWA","HWA"),tuple(factors)).eval()
                callbacks[str(n)]=lambda model=model,graphs=graphs:model(x,graphs)
            orders=[["0","1"] if i%2==0 else ["1","0"] for i in range(cfg["warmup"]+cfg["paired_repeats"])]
            result=latency(callbacks,orders,cfg["warmup"])
            save(out/"pairs"/f"{item['name']}-{seed}.json",dict(**item,seed=seed,orders=orders,timing=result))
    assert len(list((out/"rows").glob("*.json")))==105


@torch.inference_mode()
def run():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase",choices=["pilot","production"])
    parser.add_argument("inputs",type=Path)
    parser.add_argument("campaign",type=Path)
    parser.add_argument("--pilot-id")
    args=parser.parse_args()
    start=time.perf_counter()
    job=os.environ["SLURM_JOB_ID"]
    out=args.campaign/f"{args.phase}-{job}"
    out.mkdir()
    cfg=load_yaml(CFG)
    plan=read(PLAN)
    assert json.loads(json.dumps(schedule(cfg)))==plan
    env=gpu_info()
    assert "A100-SXM4-80GB" in env["gpu"] and env["total_bytes"]>=79*(1<<30)
    assert env["torch"]=="2.5.1+cu118" and env["cuda"]=="11.8"
    save(out/"environment.json",dict(**env,config_sha256=sha(CFG),plan_sha256=sha(PLAN)))
    if args.phase=="production":
        gate=args.campaign/f"pilot-{args.pilot_id}"
        done=read(gate/"completed.json")
        assert done["environment"]["source_sha256"]==env["source_sha256"]
        assert done["pilot_sha256"]==sha(gate/"PILOT.json")
    tick=time.perf_counter()
    x,labels,split,parent,expected,stage=archived_inputs(args.inputs,cfg)
    model,_=reload_model(args.inputs/"products-checkpoint.pt",DEVICE)
    x=x.to(DEVICE)
    assert model.branch_widths==((128,128),(128,128)) and len(model.layers)==2
    weights=tensors_hash(model.state_dict())
    assert weights==expected["weights"]
    valid=split["valid"]
    truth=labels[valid]
    del labels
    sync()
    setup=time.perf_counter()-tick
    expected_graphs=read(cfg["bridge_matrices"])
    matrix_store=GraphStore(parent,DEVICE,out/"graphs",cfg["gpu_cache_gib"]<<30,expected_graphs,cfg["disk_cache_gib"]<<30)
    fit=Calibration(model,x,split,matrix_store,cfg,out)
    if args.phase=="pilot":
        pilot(model,fit,cfg,expected,args.inputs,valid,truth,out)
        extra=dict(pilot_sha256=sha(out/"PILOT.json"))
    else:
        production(fit,cfg,plan,valid,truth,out,args.inputs,expected)
        extra=dict(rows=105,pilot_id=args.pilot_id)
    assert weights==tensors_hash(model.state_dict())
    save(out/"graph-events.json",matrix_store.events)
    save(out/"calibration-events.json",fit.events)
    save(out/"completed.json",dict(**extra,environment=env,input_setup_seconds=setup,weight_sha256=weights,
        cache_sha256=stage["cache_sha256"],split_sha256=stage["split_sha256"],
        wall_seconds=time.perf_counter()-start,max_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
        graph_identities=matrix_store.graphs))
    print("Completed",args.phase,job,flush=True)


if __name__=="__main__":
    run()
