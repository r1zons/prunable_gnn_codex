"""Verify nested sampling and mixed adjacency/model paths on CPU."""

import numpy as np
import torch

from gnn_pruning.experiments.neighbor_caps import NeighborPrefixes
from gnn_pruning.experiments.products_operator_order import OperatorPath, decompose, factors_for
from gnn_pruning.models import build_model


def graph():
    rows = [0]*5 + [1]*2 + [2] + [4]*3
    cols = [1, 2, 3, 4, 5, 2, 3, 3, 0, 2, 5]
    weights = [1/5]*5 + [1/2]*2 + [1.] + [1/3]*3
    return torch.sparse_coo_tensor([rows, cols], weights, (6, 6)).coalesce()


def test_nested_uniform_rows_and_deterministic_reuse():
    parent = graph()
    first = NeighborPrefixes(parent, (101, 0, 0, 0), 4, row_block=2)
    same = NeighborPrefixes(parent, (101, 0, 0, 0), 4, row_block=2)
    other = NeighborPrefixes(parent, (101, 0, 0, 1), 4, row_block=2)
    np.testing.assert_array_equal(first.columns, same.columns)
    assert not np.array_equal(first.columns, other.columns)
    previous = torch.zeros_like(parent.to_dense(), dtype=torch.bool)
    for k in (1, 2, 4):
        matrix = first.capped(k)
        assert matrix.is_coalesced() and torch.equal(matrix.indices(), matrix.to_dense().to_sparse().indices())
        dense = matrix.to_dense()
        support = dense.ne(0)
        assert torch.all(~previous | support) and torch.all(~support | parent.to_dense().ne(0))
        degree = parent.to_dense().ne(0).sum(1)
        torch.testing.assert_close(support.sum(1), degree.clamp(max=k))
        torch.testing.assert_close(dense.sum(1), degree.gt(0).float())
        torch.testing.assert_close(dense[support], (1 / support.sum(1).clamp(min=1).float())[:, None].expand_as(dense)[support])
        assert not bool(support[3].any())
        previous = support


def test_mixed_layers_match_dense_reference():
    torch.manual_seed(101)
    model = build_model("graphsage_zhou", in_channels=5, hidden_channels=4, out_channels=3, dropout=.3).eval()
    x = torch.randn(6, 5)
    parent = graph()
    first, second = [NeighborPrefixes(parent, (101, i), 4).capped(k) for i, k in enumerate((2, 4))]
    _, factors = factors_for(decompose(model), (2, 2), x.device, x.dtype)
    path = OperatorPath(model, ("HWA", "HWA"), (None, factors)).eval()
    with torch.inference_mode():
        actual = path(x, (first, second))
        for i, (layer, matrix) in enumerate(zip(model.layers, (first, second))):
            own = layer.self_branch.normalize(layer.self_branch.projection(x))
            signal = matrix.to_dense() @ (layer.neighbor_branch.projection(x) if i == 0 else x @ factors[0])
            if i:
                signal = signal @ factors[1]
            x = torch.cat((own, layer.neighbor_branch.normalize(signal)), dim=1)
        expected = model.classifier(torch.nn.functional.normalize(x, dim=1)) + model.classifier_bias
    torch.testing.assert_close(actual, expected, rtol=1e-5, atol=1e-6)
