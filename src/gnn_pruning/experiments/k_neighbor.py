"""K-Neighbor endpoint union for preprocessed undirected graph support."""

import numpy as np
from scipy import sparse
import torch

from gnn_pruning.experiments.neighbor_caps import NeighborPrefixes


class KNeighbor:
    """Share one undirected sample between both layers for each graph seed."""

    def __init__(self, parent, caps, seed):
        self.parent = parent
        self.prefixes = NeighborPrefixes(parent, seed, max(caps))
        self.matrices = {"all": parent}

    def pair(self, cap):
        """Return the same matrix twice, including the original weights for all."""
        if cap not in self.matrices:
            selected = self.prefixes.capped(cap)
            rows, sources = selected.indices().numpy()
            counts = np.minimum(self.prefixes.degree, cap)
            indptr = np.r_[0, counts.cumsum()]
            directed = sparse.csr_matrix(
                (np.ones(len(rows), dtype=np.bool_), sources, indptr), shape=self.parent.shape
            )
            union = directed.maximum(directed.T)
            union.sort_indices()
            degrees = np.diff(union.indptr)
            receivers = np.repeat(np.arange(len(degrees), dtype=np.int64), degrees)
            indices = np.stack((receivers, union.indices))
            weights = np.float32(1) / degrees[receivers].astype(np.float32)
            matrix = torch.sparse_coo_tensor(
                torch.from_numpy(indices), torch.from_numpy(weights), self.parent.shape
            )
            self.matrices[cap] = matrix._coalesced_(True)
        matrix = self.matrices[cap]
        return matrix, matrix
