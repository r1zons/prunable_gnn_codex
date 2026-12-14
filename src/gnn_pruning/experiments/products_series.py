"""Shared training, fixed dense rankings, and physical masks for the Products series."""

from pathlib import Path
import random
import statistics
import time

import numpy as np
import torch
from torch.nn import functional as F

from gnn_pruning.experiments.flickr_dense import digest, tensors_hash, write
from gnn_pruning.models import build_model
from gnn_pruning.surgery.zhou import prune_zhou


def ranks(model):
    """Rank original output rows independently before slicing any input columns."""
    out = []
    for layer in model.layers:
        branches = (layer.self_branch, layer.neighbor_branch)
        out.append([sorted(range(len(scores)), key=lambda i: (-scores[i], i))
                    for scores in (b.projection.weight.detach().double().norm(dim=1).cpu().tolist()
                                   for b in branches)])
    return out


def retained(rankings, widths, strategy, seed=None):
    """Return branch-local original IDs in the original storage order."""
    rng = random.Random(seed)
    masks = []
    for layer in rankings:
        pair = []
        for width, rank in zip(widths, layer):
            if not 0 <= width <= len(rank):
                raise ValueError("Branch width outside the original mask")
            if strategy == "top":
                keep = rank[:width]
            elif strategy == "bottom":
                keep = rank[len(rank)-width:]
            elif strategy == "random":
                keep = rng.sample(range(len(rank)), width)
            else:
                raise ValueError(strategy)
            pair.append(sorted(keep))
        masks.append(pair)
    return masks


def reduce(model, masks):
    """Apply physical row and downstream-column surgery with original concatenation order."""
    original_widths = model.branch_widths
    if len(masks) != len(original_widths):
        raise ValueError("Expected one pair of masks per layer")
    out = model
    for layer, ((self_ids, neighbor_ids), (own, neighbor)) in enumerate(zip(masks, original_widths)):
        for ids, width in ((self_ids, own), (neighbor_ids, neighbor)):
            if ids != sorted(set(ids)) or any(not 0 <= i < width for i in ids):
                raise ValueError("Invalid branch mask")
        keep = self_ids + [i+own for i in neighbor_ids]
        if len(keep) < own + neighbor:
            out = prune_zhou(out, layer, keep, minimum=1)
    return out


def save_model(path, model, **metadata):
    """Atomically write a model checkpoint in the common registry format."""
    path = Path(path)
    tmp = path.with_suffix(".tmp")
    torch.save(dict(architecture=model.export_architecture_config(),
                    state={k: v.detach().cpu() for k, v in model.state_dict().items()}, **metadata), tmp)
    tmp.replace(path)


def reload_model(path, device):
    """Restore strictly with shapes carried by the checkpoint."""
    payload = torch.load(path, map_location="cpu", weights_only=True)
    architecture = dict(payload["architecture"])
    model = build_model(architecture.pop("name"), **architecture).to(device)
    model.load_state_dict(payload["state"], strict=True)
    return model.eval(), payload


class Batches:
    """Deterministic root-outward sampling, expanding each destination once."""

    def __init__(self, adjacency, train_ids, roots, fanouts, seed):
        ij = adjacency.indices().numpy()
        self.counts = np.bincount(ij[0], minlength=adjacency.size(0))
        self.starts = np.cumsum(self.counts)-self.counts
        self.neighbors = ij[1]
        self.train = np.asarray(train_ids)
        if not 1 <= len(fanouts) <= 4 or any(type(n) is not int or n <= 0 for n in fanouts):
            raise ValueError("Expected one to four positive fanouts")
        self.roots, self.fanouts, self.seed = roots, tuple(fanouts), seed

    def at(self, update):
        """Sample a local COO graph. Only its roots contribute to the loss."""
        rng = np.random.default_rng(np.random.SeedSequence([self.seed, update]))
        roots = np.sort(rng.choice(self.train, min(self.roots,len(self.train)), replace=False))

        def sample(rows, fanout):
            active = rows[self.counts[rows] > 0]
            offsets = rng.integers(self.counts[active, None], size=(len(active), fanout))
            source = self.neighbors[self.starts[active, None]+offsets].ravel()
            return np.repeat(active, fanout), source, np.full(len(source), 1./fanout, dtype=np.float32)

        frontier = roots
        seen = roots
        batches = []
        for hop, fanout in enumerate(self.fanouts):
            dst, src, values = sample(frontier, fanout)
            batches.append((dst, src, values))
            if hop + 1 < len(self.fanouts):
                frontier = np.setdiff1d(src, seen)
                seen = np.union1d(seen, frontier)
        dst, src, values = map(np.concatenate, zip(*batches))
        nodes = np.unique(np.r_[roots,src])
        return (nodes, np.stack((np.searchsorted(nodes,dst),np.searchsorted(nodes,src))),
                values, np.searchsorted(nodes,roots))


class Graph:
    """Keep exact inference inputs resident and expose only explicitly requested labels."""

    def __init__(self, x, adj, y, splits, device, allow_test=False):
        self.device = device
        self.x, self.adj = x.to(device), adj.to(device)
        names = ("train","valid","test") if allow_test else ("train","valid")
        self.splits = {k: torch.as_tensor(splits[k], device=device) for k in names}
        self.y = torch.full((len(x),), -1, dtype=torch.long, device=device)
        for idx in self.splits.values():
            self.y[idx] = y[idx.cpu()].to(device)

    def sync(self):
        if self.device.type == "cuda":
            torch.cuda.synchronize(self.device)

    @torch.inference_mode()
    def evaluate(self, model, split):
        """Compute exact full-neighborhood classification statistics for the named split."""
        ids = self.splits[split]
        logits = model.eval()(self.x, self.adj)
        selected = logits[ids] if split != "test" else None
        prediction = (selected.argmax(dim=1) if selected is not None else logits.argmax(dim=1)[ids]).cpu()
        truth = self.y[ids].cpu()
        if selected is not None and not torch.isfinite(selected).all().item():
            raise ValueError("Nonfinite validation logits")
        n = model.out_channels
        confusion = torch.bincount(truth*n+prediction, minlength=n*n).reshape(n,n)
        diagonal = confusion.diag().double()
        support = (confusion.sum(0)+confusion.sum(1)).double()
        return dict(accuracy=int(diagonal.sum())/len(ids),
                    macro_f1=float((2*diagonal/support.clamp_min(1))[support>0].mean()),
                    correct=int(diagonal.sum()), count=len(ids))

    @torch.inference_mode()
    def timing(self, model, cfg):
        """Use the resident-input protocol of the previous Products measurement."""
        model.eval()
        for _ in range(cfg["warmup"]):
            model(self.x,self.adj)
        self.sync()
        if self.device.type == "cuda":
            torch.cuda.reset_peak_memory_stats(self.device)
        measured = []
        for _ in range(cfg["repeats"]):
            started = time.perf_counter()
            model(self.x,self.adj)
            self.sync()
            measured.append(time.perf_counter()-started)
        return dict(seconds=measured, median_seconds=statistics.median(measured),
                    stdev_seconds=statistics.stdev(measured),
                    peak_allocated_bytes=torch.cuda.max_memory_allocated(self.device) if self.device.type=="cuda" else None)


def schedule_hash(batches):
    """Pin the exact common batches independently of hardware execution."""
    return digest([tensors_hash({str(i):torch.from_numpy(a) for i,a in enumerate(batch)}) for batch in batches])


def train(model, graph, schedule, run_cfg, settings, out, seed, objective=None):
    """Train with fixed evaluation updates and save a resumable state at each one."""
    out.mkdir(parents=True, exist_ok=True)
    previous_history = out/"history.json"
    if previous_history.is_file():
        import json
        return json.loads(previous_history.read_text())
    optim = torch.optim.Adam(model.parameters(), lr=run_cfg["learning_rates"][0][1],
                             weight_decay=settings["weight_decay"])
    rates = dict(run_cfg["learning_rates"])
    torch.manual_seed(seed)
    history = []
    best = -1.
    first_update = 0
    timing = 0.
    resume = out/"resume.pt"
    if resume.is_file():
        saved = torch.load(resume, map_location="cpu", weights_only=True)
        model.load_state_dict(saved["state"],strict=True)
        optim.load_state_dict(saved["optimizer"])
        torch.set_rng_state(saved["rng"])
        if graph.device.type == "cuda":
            torch.cuda.set_rng_state(saved["cuda_rng"],graph.device)
        history, best = saved["history"], saved["best"]
        first_update, timing = history[-1]["update"], history[-1]["train_seconds"]

    def record(update):
        nonlocal best
        validation = graph.evaluate(model, "valid")
        history.append(dict(update=update, validation=validation, train_seconds=timing,
                            train_loss=None if not update else float(loss.detach())))
        if validation["accuracy"] > best:
            best = validation["accuracy"]
            save_model(out/"best.pt",model,update=update,validation=validation)
        save_model(resume, model, optimizer=optim.state_dict(), rng=torch.get_rng_state(),
                   cuda_rng=torch.cuda.get_rng_state(graph.device) if graph.device.type=="cuda" else None,
                   history=history, best=best)
        print(out.name,update,validation["accuracy"],flush=True)

    if not history:
        record(0)
    device = graph.device
    graph.sync()
    started = time.perf_counter()
    for update in range(first_update+1,run_cfg["updates"]+1):
        if update in rates:
            optim.param_groups[0]["lr"] = rates[update]
        nodes, ij, values, roots = schedule(update)
        nodes, roots = (torch.from_numpy(a).to(device) for a in (nodes,roots))
        adj = torch.sparse_coo_tensor(ij,values,(len(nodes),len(nodes)),device=device).coalesce()
        model.train()
        optim.zero_grad(set_to_none=True)
        root_ids = nodes[roots]
        logits = model(graph.x[nodes], adj)[roots]
        labels = graph.y[root_ids]
        loss = F.cross_entropy(logits, labels) if objective is None else objective(logits, labels, root_ids)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(),settings["gradient_clip"],error_if_nonfinite=True)
        optim.step()
        if update in run_cfg["evaluate"]:
            graph.sync()
            timing += time.perf_counter()-started
            record(update)
            graph.sync()
            started = time.perf_counter()
    assert [row["update"] for row in history] == run_cfg["evaluate"]
    save_model(out/"endpoint.pt",model,update=history[-1]["update"],validation=history[-1]["validation"])
    write(out/"history.json",history)
    return history
