"""Load pinned Products evidence and train or reload one validation-selected Dense model."""

import json
from pathlib import Path
import time

import numpy as np
import pandas as pd
import torch
from torch_geometric.data import Data

from gnn_pruning.config import load_yaml
from gnn_pruning.experiments.flickr_dense import sha, tensors_hash, write
from gnn_pruning.experiments.products_series import Batches, Graph, reload_model, train
from gnn_pruning.models import build_model


def read(path):
    """Read an experimental receipt."""
    return json.loads(Path(path).read_text())


def archived_inputs(inputs, cfg):
    """Load the verified cache directly without a download or a cache write."""
    from run_products_inference import mean_adjacency

    ref = load_yaml(cfg["reference_config"])
    expected = load_yaml(ref["rank_cap_config"])["products"]
    assert sha(inputs/"stage-data.json")==ref["stage_sha256"]
    assert sha(inputs/"env.lock")==ref["environment_lock_sha256"]
    assert sha(inputs/"products-control.npz")==ref["validation_mask_sha256"]
    assert sha(inputs/"products-checkpoint.pt")==expected["checkpoint"]
    stage = read(inputs/"stage-data.json")
    assert stage["historical_cache_sha256"]==expected["data"]
    assert stage["split_sha256"]==expected["split"]
    folder = inputs/"products-data/ogbn_products"
    cache = folder/"processed/geometric_data_processed.pt"
    assert sha(cache)==stage["cache_sha256"]
    # The file includes a PyG Data instance and was matched byte-for-byte above.
    saved = torch.load(cache, map_location="cpu", weights_only=False)[0]
    graph = Data.from_dict(saved) if isinstance(saved,dict) else saved
    assert (graph.num_nodes,graph.num_edges)==(2449029,123718280)
    assert graph.x.shape==(2449029,100) and graph.x.dtype==torch.float32
    split = {name:torch.from_numpy(pd.read_csv(folder/"split/sales_ranking"/(name+".csv.gz"),
                                              header=None).to_numpy().ravel())
             for name in ("train","valid","test")}
    assert tensors_hash(split)==expected["split"]
    assert len(split["valid"])==expected["count"]
    # The test indices established the split identity and are never passed to any evaluator.
    split.pop("test")
    adjacency = mean_adjacency(graph)
    return graph.x,graph.y.reshape(-1),split,adjacency,expected,stage


def architecture(cfg, depth, width, dropout):
    """Check the exact architecture before accepting a supplied checkpoint."""
    return dict(name="graphsage_zhou", in_channels=100, hidden_channels=width,
                out_channels=47, num_layers=depth, dropout=dropout)


def validate_checkpoint(path, receipt, spec, device):
    """Authorize a checkpoint only when training and tensor provenance agree."""
    assert all(receipt[k]==v for k,v in spec.items())
    assert sha(path)==receipt["checkpoint_sha256"]
    model, payload = reload_model(path,device)
    assert model.export_architecture_config()==spec["architecture"]
    assert tensors_hash(model.state_dict())==receipt["weights_sha256"]
    assert payload["validation"]==receipt["validation"] and payload["update"]==receipt["best_update"]
    return model


def memory_pilot(model, graph, sampler, limit):
    """Run one forward/backward without an update and preserve the training RNG."""
    device=graph.device
    nodes,ij,vals,roots = sampler.at(1)
    ids = torch.from_numpy(nodes).to(device)
    roots = torch.from_numpy(roots).to(device)
    adj = torch.sparse_coo_tensor(ij,vals,(len(nodes),len(nodes)),device=device).coalesce()
    torch.cuda.reset_peak_memory_stats(device)
    start = time.perf_counter()
    with torch.random.fork_rng(devices=[device.index]):
        model.train()
        logits = model(graph.x[ids],adj)[roots]
        torch.nn.functional.cross_entropy(logits,graph.y[ids[roots]]).backward()
        torch.cuda.synchronize(device)
    record = dict(roots=len(roots), nodes=len(nodes), sampled_edges=len(vals),
                  coalesced_edges=adj._nnz(), elapsed_seconds=time.perf_counter()-start,
                  peak_allocated_bytes=torch.cuda.max_memory_allocated(device),
                  peak_reserved_bytes=torch.cuda.max_memory_reserved(device))
    model.zero_grad(set_to_none=True)
    record["passed"] = record["peak_reserved_bytes"] < limit
    return record


def prepare_dense(inputs, cfg, depth, campaign, attempt, x, y, split, adjacency, expected, device, checkpoint=None):
    """Preserve depth 2 and fit exactly one validation-only trajectory per missing depth."""
    settings = load_yaml(cfg["training_base"])
    arch = architecture(cfg, depth, settings["dense_width"], settings["dropout"])
    started = time.perf_counter()
    graph = Graph(x,adjacency,y,split,device)
    graph.sync()
    setup = time.perf_counter()-started
    if depth==2:
        model, _ = reload_model(inputs/"products-checkpoint.pt", device)
        assert tensors_hash(model.state_dict())==expected["weights"]
        assert model.export_architecture_config()==arch
        graph.sync()
        load_seconds = time.perf_counter()-started
        trained = dict(archive=True, architecture=arch, checkpoint_sha256=expected["checkpoint"],
                       weights_sha256=expected["weights"], validation=graph.evaluate(model,"valid"),
                       training_seconds=0, training_wall_seconds=0)
        assert trained["validation"]["correct"]==expected["correct"]
        assert trained["validation"]["count"]==expected["count"]
        return model, graph, trained, load_seconds
    fanouts = cfg["depths"][depth]["fanouts"]
    assert len(fanouts)==depth and cfg["seed"]==settings["seed"]
    spec = dict(architecture=arch, split_sha256=expected["split"], fanouts=fanouts,
                training_base_sha256=sha(cfg["training_base"]), seed=cfg["seed"])
    out=checkpoint if checkpoint is not None else campaign/f"train-L{depth}"
    receipt=out/"FROZEN.json"
    if checkpoint is not None and not receipt.is_file():
        raise FileNotFoundError(receipt)
    if receipt.exists():
        frozen=read(receipt)
        model=validate_checkpoint(out/"best.pt",frozen,spec,device)
        graph.sync()
        return model,graph,frozen,time.perf_counter()-started
    out.mkdir(exist_ok=True)
    pinned=out/"TRAINING_SPEC.json"
    if pinned.exists():
        assert read(pinned)==spec
    else:
        write(pinned,spec)
    options = dict(arch)
    name = options.pop("name")
    torch.manual_seed(cfg["seed"])
    model = build_model(name,**options).to(device)
    graph.sync()
    setup = time.perf_counter()-started
    start_train = time.perf_counter()
    small=Batches(adjacency,split["train"].numpy(),cfg["pilot_roots"],fanouts,cfg["seed"])
    production=Batches(adjacency,split["train"].numpy(),settings["batch_roots"],fanouts,cfg["seed"])
    threshold=cfg["pilot_max_gpu_fraction"]*torch.cuda.get_device_properties(device).total_memory
    pilots=[]
    for label,sampler in (("small",small),("production-batch",production)):
        row=memory_pilot(model,graph,sampler,threshold)
        write(attempt/f"training-pilot-{label}.json",row)
        pilots.append(row)
        if not row["passed"]:
            raise RuntimeError(f"Training resource gate failed at {label}: {row}")
        torch.cuda.empty_cache()
    history=train(model,graph,production.at,settings["dense"],settings,out,cfg["seed"])
    assert [r["update"] for r in history]==settings["dense"]["evaluate"]
    model,payload=reload_model(out/"best.pt",device)
    frozen=dict(**spec,checkpoint_sha256=sha(out/"best.pt"),weights_sha256=tensors_hash(model.state_dict()),
                best_update=payload["update"],validation=payload["validation"],
                training_seconds=history[-1]["train_seconds"],training_wall_seconds=time.perf_counter()-start_train,
                pilot_seconds=sum(r["elapsed_seconds"] for r in pilots),job=attempt.name)
    assert max(r["validation"]["accuracy"] for r in history)==frozen["validation"]["accuracy"]
    write(receipt,frozen)
    graph.sync()
    return model,graph,frozen,setup


def check_legacy_mask(inputs, logits, split, labels, expected):
    """Verify every archived Dense validation decision at depth 2."""
    ids=split["valid"]
    flags=logits[ids.to(logits.device)].argmax(dim=1).cpu().eq(labels[ids]).numpy()
    assert flags.size==expected["count"] and int(flags.sum())==expected["correct"]
    with np.load(inputs/"products-control.npz",allow_pickle=False) as archive:
        assert np.array_equal(flags,archive["valid_dense"])
