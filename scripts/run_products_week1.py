"""Compare exact neighbor operator orders and truncated SVD on one resident Products graph."""

import argparse
from itertools import product
import os
from pathlib import Path
import platform
import statistics
import subprocess
import time

import pandas as pd
import torch

from gnn_pruning.config import load_yaml
from gnn_pruning.experiments.flickr_dense import sha, tensors_hash, write
from gnn_pruning.experiments.products_operator_order import OperatorPath, decompose, factors_for
from gnn_pruning.experiments.products_series import Graph, reload_model
from run_products_inference import load_products, mean_adjacency, ogb, torch_geometric


ORIGINAL = "HWA/HWA"
SPLIT_SHA256 = "45d99cfa805038323238476e7a77f41d92d5cee25d314dc13040ec6d8e924e40"


def exact_comparison(reference, candidate, validation_ids, cfg):
    """Compare all CPU logits in chunks and account for argmax changes by margin."""
    assert reference.shape == candidate.shape and reference.device.type == candidate.device.type == "cpu"
    val_mask = torch.zeros(len(reference),dtype=torch.bool)
    val_mask[validation_ids] = True
    result = dict(max_abs=0.,max_tolerance_ratio=0.,out_of_tolerance=0,all_disagreements=0,
                  validation_disagreements=0,maximum_disagreement_margin=0.,
                  disagreements_beyond_error_bound=0,examples=[])
    step = cfg["comparison_chunk"]
    for offset in range(0,len(reference),step):
        baseline = reference[offset:offset+step]
        observed = candidate[offset:offset+step]
        error = (observed-baseline).abs()
        limit = cfg["logits_atol"]+cfg["logits_rtol"]*baseline.abs()
        ratios = error/limit
        result["max_abs"] = max(result["max_abs"],float(error.max()))
        result["max_tolerance_ratio"] = max(result["max_tolerance_ratio"],float(ratios.max()))
        result["out_of_tolerance"] += int((ratios>1).sum())
        before, after = baseline.argmax(1), observed.argmax(1)
        changed = (before!=after).nonzero().flatten()
        result["all_disagreements"] += len(changed)
        result["validation_disagreements"] += int(val_mask[offset+changed].sum())
        if len(changed):
            old,new = before[changed],after[changed]
            margin = baseline[changed,old]-baseline[changed,new]
            bound = error[changed,old]+error[changed,new]
            result["maximum_disagreement_margin"] = max(result["maximum_disagreement_margin"],float(margin.max()))
            result["disagreements_beyond_error_bound"] += int((margin>bound+1e-7).sum())
            for idx,gap,err in zip(changed[:5].tolist(),margin[:5].tolist(),bound[:5].tolist()):
                if len(result["examples"])<5:
                    result["examples"].append(dict(vertex=offset+idx,logit_gap=gap,fp32_error_bound=err))
    result["verified"] = result["out_of_tolerance"]==0 and result["disagreements_beyond_error_bound"]==0
    return result


def validation(logits, ids, y):
    """Return original integer counts over the official validation indices."""
    predicted = logits[ids].argmax(1)
    correct = int((predicted==y[ids]).sum())
    return dict(correct=correct,count=len(ids),accuracy=correct/len(ids))


def close(a,b,cfg):
    first,second = a["timing"]["seconds"],b["timing"]["seconds"]
    overlap = max(min(first),min(second)) <= min(max(first),max(second))
    return overlap or abs(statistics.median(first)/statistics.median(second)-1)<=cfg["close_fraction"]


def alternate(graph, cases, make, cfg):
    """Measure a close pair with the same warm-up and alternating first position."""
    names = [row["id"] for row in cases]
    forwards = [make(row) for row in cases]
    measured = {name:[] for name in names}
    pairs = []
    for i in range(cfg["warmup"]+cfg["paired_repeats"]):
        order = (0,1) if i%2==0 else (1,0)
        pair = {}
        for idx in order:
            graph.sync()
            started = time.perf_counter()
            forwards[idx](graph.x,graph.adj)
            graph.sync()
            if i>=cfg["warmup"]:
                seconds = time.perf_counter()-started
                measured[names[idx]].append(seconds)
                pair[names[idx]] = seconds
        if pair:
            pairs.append(pair)
    return dict(ids=names,pairs=pairs,median_seconds={k:statistics.median(v) for k,v in measured.items()})


def is_oom(error):
    message = str(error).lower()
    return isinstance(error,torch.cuda.OutOfMemoryError) or any(
        phrase in message for phrase in ("cuda out of memory","cuda error: out of memory"))


@torch.inference_mode()
def measure(root, checkpoint, cfg):
    assert sha(checkpoint)==cfg["reference_checkpoint_sha256"]
    device = torch.device("cuda",0)
    assert torch.cuda.device_count()==1 and "P100" in torch.cuda.get_device_name(device)
    cache = root/"ogbn_products/processed/geometric_data_processed.pt"
    assert cache.is_file()
    started = time.perf_counter()
    data,counts = load_products(root,sample=False)
    x,y = data.x,data.y.reshape(-1)
    splits = {key:torch.from_numpy(pd.read_csv(root/"ogbn_products/split/sales_ranking"/(key+".csv.gz"),
                                             header=None).to_numpy().ravel()) for key in counts}
    assert tensors_hash(splits)==SPLIT_SHA256
    ids = splits["valid"]
    adj = mean_adjacency(data)
    assert adj._nnz()==123718152 and x.dtype==adj.dtype==torch.float32
    graph = Graph(x,adj,y,splits,device)
    del data,x,adj
    model,payload = reload_model(checkpoint,device)
    assert model.branch_widths==((128,128),(128,128)) and payload["update"]==1600
    weight_hash = tensors_hash(model.state_dict())
    assert weight_hash=="a5250e0765ddacebfd27f0618e1d8784c0ad05a6daf76a7ae41df8253d2a0f76"
    graph.sync()
    setup = time.perf_counter()-started
    started = time.perf_counter()
    spectra = decompose(model)
    svd_seconds = time.perf_counter()-started
    started = time.perf_counter()
    factors = {tuple(ranks):factors_for(spectra,ranks,torch.device("cpu"),torch.float32)
               for ranks in cfg["rank_pairs"]}
    factor_seconds = time.perf_counter()-started

    def make(row):
        if row["id"]==ORIGINAL:
            return model
        if row["kind"]=="exact":
            return OperatorPath(model,row["orders"]).eval()
        active = tuple(tuple(a.to(device) for a in factor) for factor in factors[tuple(row["ranks"])])
        return OperatorPath(model,("HWA","HWA"),active).eval()

    rows = [dict(id="/".join(orders),kind="exact",orders=orders,
                 edge_widths=[projected if order=="HWA" else inputs
                              for order,inputs,projected in zip(orders,(100,256),(128,128))])
            for orders in product(("HWA","AHW"),repeat=2)]
    rows += [dict(id=f"svd-{a}-{b}",kind="svd",ranks=[a,b],edge_widths=[a,b]) for a,b in cfg["rank_pairs"]]
    ref = model(graph.x,graph.adj).cpu()
    assert ref.shape==(2449029,47) and bool(torch.isfinite(ref).all())
    ref_valid = validation(ref,ids,y)
    assert ref_valid["correct"]==cfg["reference_validation_correct"]
    assert ref_valid["count"]==cfg["reference_validation_count"]

    for row in rows:
        torch.cuda.empty_cache()
        forward = make(row)
        try:
            if row["id"]==ORIGINAL:
                row["validation"] = ref_valid
                row["equivalence"] = dict(verified=True,max_abs=0.,max_tolerance_ratio=0.,out_of_tolerance=0,
                                          all_disagreements=0,validation_disagreements=0)
            else:
                logits = forward(graph.x,graph.adj)
                if logits.shape!=ref.shape or not bool(torch.isfinite(logits.amin()) & torch.isfinite(logits.amax())):
                    raise ValueError(f"Invalid full logits for {row['id']}")
                if row["kind"]=="exact":
                    cpu = logits.cpu()
                    del logits
                    row["equivalence"] = exact_comparison(ref,cpu,ids,cfg)
                    row["validation"] = validation(cpu,ids,y)
                    del cpu
                else:
                    row["validation"] = validation(logits[graph.splits["valid"]].cpu(),
                                                   torch.arange(len(ids)),y[ids])
                    del logits
            row["status"] = "ok" if row.get("equivalence",{}).get("verified",True) else "unverified_exact"
        except RuntimeError as error:
            if not is_oom(error):
                raise
            row.update(status="cuda_oom",failure_phase="verification",error=str(error))
        finally:
            logits = None
            del forward
    del ref
    for row in rows:
        if row["status"]!="ok":
            continue
        torch.cuda.empty_cache()
        forward = make(row)
        try:
            row["timing"] = graph.timing(forward,cfg)
        except RuntimeError as error:
            if not is_oom(error):
                raise
            row.update(status="cuda_oom",failure_phase="benchmark",error=str(error))
        finally:
            del forward

    def fastest(kind):
        return sorted([row for row in rows if row["kind"]==kind and row["status"]=="ok"],
                      key=lambda row:row["timing"]["median_seconds"])

    exact = fastest("exact")
    assert exact and rows[0]["status"]=="ok"
    exact_pair = None
    if len(exact)>1 and close(*exact[:2],cfg):
        exact_pair = alternate(graph,exact[:2],make,cfg)
        exact = sorted(exact[:2],key=lambda row:exact_pair["median_seconds"][row["id"]])+exact[2:]
    baseline = exact[0]
    exact_seconds = (exact_pair["median_seconds"][baseline["id"]] if exact_pair
                     else baseline["timing"]["median_seconds"])
    approximate = fastest("svd")
    low_rank_pair = None
    if approximate and close(approximate[0],baseline,cfg):
        low_rank_pair = alternate(graph,[baseline,approximate[0]],make,cfg)
    for row in rows:
        if "validation" in row:
            row["accuracy_loss_pp"] = 100*(ref_valid["accuracy"]-row["validation"]["accuracy"])
        if row["status"]=="ok":
            row["speedup_vs_fastest_exact"] = exact_seconds/row["timing"]["median_seconds"]
            if exact_pair and row["id"] in exact_pair["ids"]:
                row["speedup_vs_fastest_exact"] = exact_seconds/exact_pair["median_seconds"][row["id"]]
            if low_rank_pair and row["id"]==approximate[0]["id"]:
                medians = low_rank_pair["median_seconds"]
                row["speedup_vs_fastest_exact"] = medians[baseline["id"]]/medians[row["id"]]
    assert tensors_hash(model.state_dict())==weight_hash
    return dict(status="PASS",host=platform.node(),job=os.environ["LSB_JOBID"],device=torch.cuda.get_device_name(device),
                gpu_visible=os.environ.get("CUDA_VISIBLE_DEVICES"),torch=str(torch.__version__),cuda=torch.version.cuda,
                pyg=torch_geometric.__version__,ogb=ogb.__version__,
                gpu_inventory=subprocess.check_output(["nvidia-smi","--query-gpu=index,name,uuid,driver_version",
                                                      "--format=csv,noheader"],text=True).splitlines(),
                checkpoint_sha256=sha(checkpoint),tensor_sha256=weight_hash,split_sha256=SPLIT_SHA256,split_counts=counts,
                source_manifest_sha256=sha(Path("source.sha256")),nodes=2449029,adjacency_nnz=123718152,
                config=cfg,setup_seconds=setup,svd_seconds=svd_seconds,factor_preparation_seconds=factor_seconds,
                fastest_exact=baseline["id"],fastest_exact_seconds=exact_seconds,
                exact_alternation=exact_pair,svd_alternation=low_rank_pair,rows=rows)


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data",type=Path,required=True)
    parser.add_argument("--checkpoint",type=Path,required=True)
    parser.add_argument("--output",type=Path,required=True)
    args = parser.parse_args()
    cfg = load_yaml(Path("configs/experiments/ogbn_products_week1.yaml"))
    write(args.output,measure(args.data,args.checkpoint,cfg))
