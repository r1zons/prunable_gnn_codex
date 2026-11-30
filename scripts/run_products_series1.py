"""Run one phase of Products series 1 on a frozen graph and an allocated P100."""

import argparse
import json
import os
from pathlib import Path
import platform

import numpy as np
import torch

from gnn_pruning.config import load_yaml
from gnn_pruning.experiments.flickr_dense import digest, sha, tensors_hash, write
from gnn_pruning.experiments.products_series import (Batches, Graph, ranks, retained, reduce, reload_model,
                                                    save_model, schedule_hash, train)
from gnn_pruning.models import build_model
from run_products_inference import load_products, mean_adjacency


REPRESENTATIVE = "64-64/top"


def read(path):
    return json.loads(Path(path).read_text())


def dense_path(cfg, model, graph, batches, protocol, out):
    """Select and strictly reload the trained dense checkpoint."""
    if graph.device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(graph.device)
    history = train(model,graph,batches.at,cfg["dense"],cfg,out,cfg["seed"])
    training_peak = torch.cuda.max_memory_allocated(graph.device) if graph.device.type == "cuda" else None
    selected, saved = reload_model(out/"best.pt",graph.device)
    validation = graph.evaluate(selected,"valid")
    assert validation == saved["validation"]
    majority = torch.bincount(graph.y[graph.splits["train"]]).argmax()
    trivial = float((graph.y[graph.splits["valid"]]==majority).double().mean())
    if validation["accuracy"] < max(cfg["dense"]["minimum_validation_accuracy"],trivial+.15):
        raise ValueError(f"Dense validation={validation}, train-majority baseline={trivial}")
    result = dict(protocol=protocol,validation=validation,majority_validation_accuracy=trivial,
                  best_update=saved["update"],timing=graph.timing(selected,cfg),history=history,
                  parameters=sum(p.numel() for p in selected.parameters()),checkpoint_sha256=sha(out/"best.pt"),
                  training_and_validation_peak_allocated_bytes=training_peak,
                  tensor_sha256=tensors_hash(selected.state_dict()))
    write(out/"result.json",result)
    return result


def masks_path(cfg, model, graph, dense, out):
    """Measure Stage A and the additional Stage B masks with frozen inherited weights."""
    rankings = ranks(model)
    write(out/"ranks.json",rankings)
    rows = []
    for pair in cfg["width_pairs"]:
        group = f"{pair[0]}-{pair[1]}"
        plans = [("top",None)]
        if pair in cfg["matched_pairs"]:
            plans += [("bottom",None)] + [("random",s) for s in cfg["random_seeds"]]
        for method, seed in plans:
            name = f"{group}/{method}" if seed is None else f"{group}/random-{seed}"
            folder = out/name
            folder.mkdir(parents=True)
            if graph.device.type == "cuda":
                torch.cuda.empty_cache()
            keep = retained(rankings,pair,method,seed)
            candidate = reduce(model,keep)
            assert candidate.branch_widths == (tuple(pair),tuple(pair))
            path = folder/"initial.pt"
            save_model(path,candidate,kept_indices=keep,dense_sha256=dense["checkpoint_sha256"])
            validation = graph.evaluate(candidate,"valid")
            timing = graph.timing(candidate,cfg)
            params = sum(p.numel() for p in candidate.parameters())
            row = dict(id=name,widths=pair,strategy=method,seed=seed,kept_indices=keep,parameters=params,
                       parameter_reduction=1-params/dense["parameters"],validation=validation,
                       speedup=dense["timing"]["median_seconds"]/timing["median_seconds"],timing=timing,
                       validation_delta_pp=100*(validation["accuracy"]-dense["validation"]["accuracy"]),
                       checkpoint_sha256=sha(path))
            write(folder/"result.json",row)
            rows.append(row)
            print(name,validation["accuracy"],timing["median_seconds"],flush=True)
            del candidate
    write(out/"rows.json",rows)
    return rows


def finetune_path(cfg, rows, graph, batches, masks_dir, out, representative_only):
    """Fine-tune the matched masks with a shared deterministic sampling schedule."""
    settings = cfg["finetune"]
    schedule = [batches.at(i) for i in range(1,settings["updates"]+1)]
    schedule_identity = schedule_hash(schedule)
    results = []
    for row in rows:
        name = row["id"]
        if row["widths"] not in cfg["matched_pairs"] or (name == REPRESENTATIVE) != representative_only:
            continue
        folder = out/name
        path = masks_dir/name/"initial.pt"
        assert sha(path) == row["checkpoint_sha256"]
        if (folder/"result.json").is_file():
            detail = read(folder/"result.json")
            assert detail["initial_sha256"] == row["checkpoint_sha256"]
            assert detail["schedule_sha256"] == schedule_identity
            assert all(sha(folder/(role+".pt")) == item["checkpoint_sha256"]
                       for role,item in detail["endpoints"].items())
            results.append(detail)
            continue
        model, saved = reload_model(path,graph.device)
        assert saved["kept_indices"] == row["kept_indices"]
        assert model.branch_widths == (tuple(row["widths"]),)*2
        history = train(model,graph,lambda step:schedule[step-1],settings,cfg,folder,settings["dropout_seed"])
        assert history[0]["validation"] == row["validation"]
        detail = dict(id=name,initial_sha256=row["checkpoint_sha256"],schedule_sha256=schedule_identity,
                      history=history,endpoints={})
        for role in ("endpoint","best"):
            path = folder/(role+".pt")
            restored, metadata = reload_model(path,graph.device)
            assert graph.evaluate(restored,"valid") == metadata["validation"]
            assert restored.branch_widths == model.branch_widths
            detail["endpoints"][role] = dict(update=metadata["update"],validation=metadata["validation"],
                                            checkpoint_sha256=sha(path))
        write(folder/"result.json",detail)
        results.append(detail)
    write(out/"rows.json",results)
    return results


def test_path(graph, out):
    """Report test scores only for the already frozen validation selections."""
    paths = read("selection.json")
    results = []
    for row in paths:
        checkpoint = Path(row["path"])
        assert sha(checkpoint) == row["sha256"]
        model,_ = reload_model(checkpoint,graph.device)
        results.append(dict(row,test=graph.evaluate(model,"test")))
    write(out/"result.json",results)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("dense","masks","finetune","test"))
    args = parser.parse_args()
    cfg = load_yaml(Path("configs/experiments/ogbn_products_series1.yaml"))
    device = torch.device("cuda",0)
    assert torch.cuda.device_count()==1 and "P100" in torch.cuda.get_device_name(device)
    if args.stage == "test":
        assert Path("selection.json").is_file()
    cache = Path("full/ogbn_products/processed/geometric_data_processed.pt")
    assert cache.is_file()
    raw, counts = load_products(Path("full"),sample=False)
    # The official loader exposes these same split tensors; load the cached CSV splits without reloading graph data.
    import pandas as pd
    splits = {k:pd.read_csv(Path("full/ogbn_products/split/sales_ranking")/(k+".csv.gz"),header=None).to_numpy().ravel()
              for k in ("train","valid","test")}
    assert {k:len(v) for k,v in splits.items()} == counts
    adj = mean_adjacency(raw)
    protocol = dict(config=cfg,host=platform.node(),gpu=torch.cuda.get_device_name(device),
                    visible=os.getenv("CUDA_VISIBLE_DEVICES"),job=os.environ["LSB_JOBID"],
                    torch=str(torch.__version__),cuda=torch.version.cuda,numpy=np.__version__,
                    split_sha256=tensors_hash({k:torch.from_numpy(v) for k,v in splits.items()}),
                    split_counts=counts,nodes=raw.num_nodes,edge_count=raw.num_edges,adjacency_nnz=adj._nnz(),
                    cache_bytes=cache.stat().st_size,cache_mtime_ns=cache.stat().st_mtime_ns,
                    source_sha256=sha(Path("source.sha256")))
    current = Path(args.stage)
    current.mkdir(exist_ok=True)
    graph = Graph(raw.x,adj,raw.y.reshape(-1),splits,device,allow_test=args.stage=="test")
    del raw
    record = current/"protocol.json"
    if record.exists():
        assert all(protocol[k] == v for k,v in read(record).items() if k != "job")
        write(current/f"protocol.{protocol['job']}.json",protocol)
    else:
        write(record,protocol)
    torch.manual_seed(cfg["seed"])
    if args.stage == "dense":
        model = build_model("graphsage_zhou",in_channels=graph.x.shape[1],out_channels=47,
                            hidden_channels=cfg["dense_width"],dropout=cfg["dropout"]).to(device)
        sampler = Batches(adj,splits["train"],cfg["batch_roots"],cfg["fanouts"],cfg["seed"])
        del adj
        dense_path(cfg,model,graph,sampler,protocol,current)
    elif args.stage == "test":
        del adj
        test_path(graph,current)
    else:
        dense = read("dense/result.json")
        for key in ("split_sha256","host","gpu","torch","cache_bytes","cache_mtime_ns"):
            assert protocol[key] == dense["protocol"][key]
        sampler = Batches(adj,splits["train"],cfg["batch_roots"],cfg["fanouts"],cfg["finetune"]["sampler_seed"])
        del adj
        if args.stage == "masks":
            model,_ = reload_model("dense/best.pt",device)
            assert sha(Path("dense/best.pt")) == dense["checkpoint_sha256"]
            assert graph.evaluate(model,"valid") == dense["validation"]
            rows = read(current/"rows.json") if (current/"rows.json").exists() else masks_path(cfg,model,graph,dense,current)
            del model
            assert len(rows)==50
            results = finetune_path(cfg,rows,graph,sampler,current,current/"representative",True)
            assert len(results)==1
        else:
            rows = read("masks/rows.json")
            results = finetune_path(cfg,rows,graph,sampler,Path("masks"),current,False)
            assert len(results)==41
            check = read("masks/representative/rows.json")[0]["schedule_sha256"]
            assert all(row["schedule_sha256"]==check for row in results)
    write(current/"completed.json",dict(status="PASS",job=protocol["job"],
                                        protocol_sha256=sha(current/"protocol.json")))


if __name__ == "__main__":
    main()
