"""Standard two-layer GCN with resident-matrix and sampled-neighborhood execution."""

import numpy as np
from scipy import sparse
import torch
from torch import nn
from torch.nn import functional as F


def normalized_csr(edge_index, num_nodes):
    """Match GCNConv's unit self-loops and symmetric target-degree normalization."""
    source, target = edge_index.numpy()
    adj = sparse.csr_matrix((np.ones(len(source), dtype=np.float32), (target, source)),
                            shape=(num_nodes, num_nodes))
    adj.setdiag(1.)
    adj.sort_indices()
    inv_degree = np.asarray(adj.sum(axis=1)).ravel() ** np.float32(-.5)
    coo = adj.tocoo(copy=False)
    adj.data *= inv_degree[coo.col] * inv_degree[coo.row]
    return adj


def to_torch_coo(csr):
    """Create the destination-by-source coalesced tensor in CSR row order."""
    coo = csr.tocoo(copy=False)
    indices = torch.from_numpy(np.stack((coo.row, coo.col)).astype(np.int64))
    return torch.sparse_coo_tensor(indices, torch.from_numpy(coo.data), csr.shape).coalesce()


class GCNSampler:
    """Sample non-self terms of full-graph GCN aggregation with inverse-probability weights."""

    def __init__(self, csr, train_ids, roots, fanouts, seed):
        self.adj = csr
        rows = np.repeat(np.arange(csr.shape[0], dtype=csr.indices.dtype), np.diff(csr.indptr))
        self.diagonal = np.flatnonzero(csr.indices == rows)
        assert len(self.diagonal) == csr.shape[0]
        self.train_ids = np.asarray(train_ids)
        self.roots = roots
        self.fanouts = fanouts
        self.seed = seed

    def at(self, update):
        """Return a seeded two-hop batch with exact self-loop weights and train-only roots."""
        rng = np.random.default_rng(np.random.SeedSequence([self.seed, update]))
        roots = np.sort(rng.choice(self.train_ids, min(self.roots, len(self.train_ids)), replace=False))
        csr = self.adj

        def sample(rows, fanout):
            counts = csr.indptr[rows + 1] - csr.indptr[rows] - 1
            keep = counts > 0
            rows, counts = rows[keep], counts[keep]
            slots = csr.indptr[rows, None] + rng.integers(counts[:, None], size=(len(rows), fanout))
            slots += slots >= self.diagonal[rows, None]
            values = csr.data[slots] * (counts.astype(np.float32) / fanout)[:, None]
            return np.repeat(rows, fanout), csr.indices[slots].ravel(), values.ravel()

        target, source, values = sample(roots, self.fanouts[0])
        context = np.setdiff1d(source, roots)
        context_target, context_source, context_values = sample(context, self.fanouts[1])
        nodes = np.unique(np.r_[roots, source, context_source])
        target = np.r_[target, context_target, nodes]
        source = np.r_[source, context_source, nodes]
        values = np.r_[values, context_values, csr.data[self.diagonal[nodes]]]
        ij = np.stack((np.searchsorted(nodes, target), np.searchsorted(nodes, source)))
        return nodes, ij, values, np.searchsorted(nodes, roots)


def gcn_linear(x, adj, weight, order="HWA", factors=None):
    """Return one linear GCN convolution before bias, for input-by-output weights."""
    if factors is not None:
        left, right = factors
        return torch.sparse.mm(adj, x @ left) @ right
    if order == "AHW":
        return F.linear(torch.sparse.mm(adj, x), weight.T)
    return torch.sparse.mm(adj, F.linear(x, weight.T))


class GCNPath(nn.Module):
    """Execute the canonical weights using pre-normalized aggregation and optional factors."""

    def __init__(self, base, orders=("HWA", "HWA"), factors=None):
        super().__init__()
        self.base = base
        self.orders = orders
        self.factors = factors
        self.out_channels = base.out_channels

    def forward(self, x, adj):
        for i, (conv, order) in enumerate(zip(self.base.convs, self.orders)):
            factors = None if self.factors is None else self.factors[i]
            x = gcn_linear(x, adj, conv.lin.weight.T, order, factors) + conv.bias
            if i + 1 < len(self.orders):
                x = F.dropout(x.relu(), p=self.base.dropout, training=self.training)
        return x

    def export_architecture_config(self):
        """Save the unwrapped canonical architecture with its original parameter names."""
        return self.base.export_architecture_config()

    def state_dict(self, *args, **kwargs):
        return self.base.state_dict(*args, **kwargs)

    def load_state_dict(self, *args, **kwargs):
        return self.base.load_state_dict(*args, **kwargs)
