"""Nested uniform per-receiver caps for a coalesced mean adjacency."""

import numpy as np
import torch


class NeighborPrefixes:
    """Store the first max_cap uniformly ordered positions per nonempty receiver."""

    def __init__(self, parent, seed_key, max_cap, row_block=32768):
        if parent.device.type != "cpu" or not parent.is_coalesced():
            raise ValueError("Expected coalesced CPU COO in receiver-by-sender order")
        self.parent = parent
        self.row_block = row_block
        self.max_cap = max_cap
        self.indices = parent.indices().numpy()
        self.degree = np.bincount(self.indices[0], minlength=parent.size(0))
        self.start = np.r_[0, self.degree.cumsum()]
        self.retained = np.r_[0, np.minimum(self.degree, max_cap).cumsum()]
        self.columns = np.empty(self.retained[-1], dtype=np.int32)
        rng = np.random.default_rng(np.random.SeedSequence(seed_key))
        for lo, hi in self.blocks():
            first, last = self.start[lo], self.start[hi]
            # Group the randomly permuted edges by receiver, preserving random row order.
            shuffled = rng.permutation(last - first)
            rows = self.indices[0, first:last][shuffled]
            order = shuffled[np.argsort(rows, kind="stable")]
            within = np.arange(last - first) - np.repeat(self.start[lo:hi] - first, self.degree[lo:hi])
            self.columns[self.retained[lo]:self.retained[hi]] = self.indices[1, first + order[within < max_cap]]

    def blocks(self):
        for lo in range(0, len(self.degree), self.row_block):
            yield lo, min(lo + self.row_block, len(self.degree))

    def capped(self, cap):
        """Return a physically compact COO graph with unique sorted edges and row means."""
        if not 0 < cap <= self.max_cap:
            raise ValueError("Finite cap exceeds the stored prefix")
        count = np.minimum(self.degree, cap)
        starts = np.r_[0, count.cumsum()]
        result = np.empty((2, starts[-1]), dtype=np.int64)
        weights = np.empty(starts[-1], dtype=np.float32)
        prefix_degree = np.diff(self.retained)
        for lo, hi in self.blocks():
            use = slice(starts[lo], starts[hi])
            rows = np.repeat(np.arange(lo, hi), count[lo:hi])
            raw = self.columns[self.retained[lo]:self.retained[hi]]
            within = np.arange(len(raw)) - np.repeat(self.retained[lo:hi] - self.retained[lo], prefix_degree[lo:hi])
            kept = raw[within < cap]
            result[0, use] = rows
            result[1, use] = kept[np.lexsort((kept, rows))]
            weights[use] = np.float32(1) / count[rows].astype(np.float32)
        # Lexical row/column order and uniqueness are inherited from the coalesced parent.
        adj = torch.sparse_coo_tensor(torch.from_numpy(result), torch.from_numpy(weights), self.parent.shape)
        return adj._coalesced_(True)
