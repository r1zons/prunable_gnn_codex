import numpy as np
import torch

from gnn_pruning.experiments.k_neighbor import KNeighbor
from gnn_pruning.experiments.products_operator_order import OperatorPath
from gnn_pruning.models import build_model


def graph(edges, size, weights=None):
    indices = torch.tensor(edges).T
    data = torch.ones(len(edges)) if weights is None else torch.tensor(weights)
    return torch.sparse_coo_tensor(indices, data, (size, size)).coalesce()


def test_endpoint_union_retains_extra_neighbors_and_isolates():
    parent = graph([(0, i) for i in range(1, 5)] + [(i, 0) for i in range(1, 5)], 6)
    sample = KNeighbor(parent, [1], 101)
    first, second = sample.pair(1)
    assert first is second and first is sample.pair(1)[0]
    assert torch.equal(first.indices(), parent.indices())
    assert first._nnz() == 8
    assert torch.equal(first.to_dense().sum(1), torch.tensor([1., 1., 1., 1., 1., 0.]))
    assert torch.equal(first.to_dense()[0, 1:5], torch.full((4,), .25))
    assert torch.equal(first.to_dense().bool(), first.to_dense().bool().T)


def test_finite_samples_are_nested_repeatable_and_unique():
    parent = graph([(i, j) for i in range(12) for j in range(12) if i != j], 12)
    first, second = (KNeighbor(parent, [1, 3], 202) for _ in range(2))
    low, high = (first.pair(k)[0] for k in (1, 3))
    for k, matrix in ((1, low), (3, high)):
        assert matrix.is_coalesced()
        assert torch.equal(matrix.indices(), second.pair(k)[0].indices())
        assert torch.equal(matrix.values(), second.pair(k)[0].values())
        assert not bool((matrix.indices()[0] == matrix.indices()[1]).any())
        np.testing.assert_allclose(matrix.to_dense().sum(1), np.ones(12))
    assert not bool((low.to_dense().bool() & ~high.to_dense().bool()).any())
    assert not torch.equal(low.indices(), KNeighbor(parent, [1, 3], 303).pair(1)[0].indices())


def test_all_preserves_weighted_parent_and_original_logits():
    parent = graph([(0, 1), (0, 2), (1, 0), (2, 0)], 3, [.75, .25, 1., 1.])
    model = build_model("graphsage_zhou", in_channels=3, out_channels=2,
                        hidden_channels=4, num_layers=2, dropout=0.).eval()
    sample = KNeighbor(parent, [2], 101)
    all_matrices = sample.pair("all")
    assert all(matrix is parent for matrix in all_matrices)
    x = torch.eye(3)
    with torch.inference_mode():
        wrapped = OperatorPath(model, ("HWA", "HWA"), [None, None]).eval()
        torch.testing.assert_close(wrapped(x, all_matrices),
                                   model(x, parent), rtol=0, atol=0)
    assert torch.equal(sample.pair(2)[0].values(), torch.tensor([.5, .5, 1., 1.]))
