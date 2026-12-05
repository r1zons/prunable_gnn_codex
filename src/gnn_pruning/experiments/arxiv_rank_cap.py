"""Official OGB Arxiv inputs with split-specific label access and a symmetric mean graph."""

from pathlib import Path
import shutil
import tempfile
import urllib.request
import zipfile

import numpy as np
import pandas as pd
from scipy import sparse
import torch

from gnn_pruning.experiments.flickr_dense import sha, tensors_hash


def stage_dataset(root, url):
    """Fetch the official archive on the cluster and publish a complete cache atomically."""
    if (root / "RELEASE_v1.txt").is_file():
        return
    root.parent.mkdir(exist_ok=True, parents=True)
    with tempfile.TemporaryDirectory(prefix="arxiv-", dir=root.parent) as folder:
        work = Path(folder)
        archive = work / "arxiv.zip"
        with urllib.request.urlopen(url, timeout=90) as reply, archive.open("xb") as stream:
            shutil.copyfileobj(reply, stream)
        with zipfile.ZipFile(archive) as bundle:
            bundle.extractall(work)
        staged = work / "arxiv"
        assert (staged / "RELEASE_v1.txt").is_file()
        (staged / "archive.sha256").write_text(sha(archive) + "\n")
        staged.rename(root)


def symmetric_mean(edge_index, nodes):
    """Add inverse citations, coalesce unique pairs, omit loops, and average incoming messages."""
    source, target = edge_index.numpy()
    keep = source != target
    source, target = source[keep], target[keep]
    ij = (np.r_[target, source], np.r_[source, target])
    matrix = sparse.csr_matrix((np.ones(len(ij[0]), dtype=np.float32), ij), shape=(nodes, nodes))
    coo = matrix.tocoo()
    degree = np.diff(matrix.indptr)
    weights = (1 / degree[coo.row]).astype(np.float32)
    return torch.sparse_coo_tensor(np.stack([coo.row, coo.col]), weights, matrix.shape).coalesce()


def load_inputs(root, cfg):
    """Read original features, citations, year and split IDs before any labels are requested."""
    raw = root / "raw"
    split_dir = root / "split" / cfg["split"]
    splits = {name: torch.from_numpy(pd.read_csv(split_dir / f"{name}.csv.gz", header=None).to_numpy().ravel())
              for name in cfg["counts"]}
    nodes = cfg["nodes"]
    assert {name: len(ids) for name, ids in splits.items()} == cfg["counts"]
    assert torch.equal(torch.cat(tuple(splits.values())).sort().values, torch.arange(nodes))
    years = torch.from_numpy(pd.read_csv(raw / "node_year.csv.gz", header=None).to_numpy().ravel())
    assert bool((years[splits["train"]] <= 2017).all())
    assert bool((years[splits["valid"]] == 2018).all())
    assert bool((years[splits["test"]] >= 2019).all())

    features = torch.from_numpy(pd.read_csv(raw / "node-feat.csv.gz", header=None, dtype=np.float32).to_numpy()).contiguous()
    edges = torch.from_numpy(pd.read_csv(raw / "edge.csv.gz", header=None).to_numpy().T).contiguous()
    assert features.shape == (nodes, cfg["features"]) and bool(features.isfinite().all())
    assert edges.shape == (2, cfg["raw_edges"]) and 0 <= int(edges.min()) <= int(edges.max()) < nodes
    adj = symmetric_mean(edges, nodes)
    rows, cols = adj.indices()
    assert not bool((rows == cols).any())
    expected = sparse.coo_matrix((np.ones(len(rows), dtype=np.bool_), (rows.numpy(), cols.numpy())), shape=adj.shape).tocsr()
    assert (expected != expected.T).nnz == 0

    archive_hash = root / "archive.sha256"
    info = dict(nodes=nodes, raw_edges=edges.shape[1], after_edges=adj._nnz(),
                raw_loops=int(edges[0].eq(edges[1]).sum()), preprocessing=cfg["adjacency"],
                split_counts=cfg["counts"], split_sha256=tensors_hash(splits),
                feature_sha256=tensors_hash({"features": features}),
                graph_sha256=tensors_hash({"indices": adj.indices(), "values": adj.values()}),
                archive_sha256=archive_hash.read_text().strip() if archive_hash.is_file() else None,
                split_file_sha256={name: sha(split_dir / f"{name}.csv.gz") for name in splits})
    return features, adj, splits, info


def labels_for(root, ids, nodes, classes):
    """Read official labels only for the requested node IDs, returning original order."""
    include = np.zeros(nodes, dtype=np.bool_)
    order = ids.numpy().argsort()
    include[ids.numpy()] = True
    selected = pd.read_csv(root / "raw/node-label.csv.gz", header=None,
                           skiprows=lambda row: not include[row], dtype=np.int64).to_numpy().ravel()
    assert len(selected) == len(ids) and 0 <= selected.min() <= selected.max() < classes
    labels = np.empty_like(selected)
    labels[order] = selected
    return torch.from_numpy(labels)
