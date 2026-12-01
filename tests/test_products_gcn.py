"""Exercise canonical, exact sparse, sampled, and compressed GCN paths locally."""

from itertools import product

import numpy as np
import pytest
import torch
from torch_geometric.data import Data

from gnn_pruning.experiments.products_activation_basis import (
    activation_factors, calibration_basis, projection_errors,
)
from gnn_pruning.experiments.products_gcn import GCNSampler, GCNPath, gcn_linear, normalized_csr, to_torch_coo
from gnn_pruning.experiments.products_operator_order import factors_for
from gnn_pruning.experiments.products_series import reload_model, save_model
from gnn_pruning.models import build_model


@pytest.fixture
def fixture():
    torch.manual_seed(101)
    model = build_model("gcn", in_channels=11, hidden_channels=8, out_channels=4, num_layers=2, dropout=.3)
    with torch.no_grad():
        for conv in model.convs:
            conv.bias.copy_(torch.randn_like(conv.bias))
    x = torch.randn(19, 11)
    edge_index = torch.tensor([[0, 1, 2, 7, 1, 1, 3, 5, 6, 8, 8, 4, 8, 2, 13, 14],
                               [1, 0, 1, 1, 1, 1, 3, 7, 7, 4, 4, 8, 2, 6, 14, 14]])
    csr = normalized_csr(edge_index, len(x))
    return model.eval(), Data(x=x, edge_index=edge_index), csr


@pytest.mark.parametrize("orders", list(product(("HWA", "AHW"), repeat=2)))
def test_dense_equivalence(fixture, orders):
    model, data, csr = fixture
    with torch.inference_mode():
        actual = GCNPath(model, orders).eval()(data.x, to_torch_coo(csr))
        torch.testing.assert_close(actual, model(data), rtol=1e-5, atol=1e-6)


def test_full_rank_calibration_and_reload(fixture, tmp_path):
    model, data, csr = fixture
    adj = to_torch_coo(csr)
    projections = [conv.lin.weight.detach().T for conv in model.convs]
    spectra = [torch.linalg.svd(weight.double(), full_matrices=False) for weight in projections]
    full = factors_for(spectra, (8, 4), data.x.device, data.x.dtype)
    path = GCNPath(model, factors=full).eval()
    checkpoint = tmp_path / "best.pt"
    save_model(checkpoint, path)
    restored, _ = reload_model(checkpoint, data.x.device)
    with torch.inference_mode():
        torch.testing.assert_close(path(data.x, adj), restored(data), rtol=1e-5, atol=1e-6)

    teacher = gcn_linear(data.x, adj, projections[0])
    ids = torch.tensor([0, 1, 3, 4, 6, 7, 8, 11, 12, 14])
    _, _, basis = calibration_basis(teacher, ids, 3, 4)
    factors = activation_factors(projections[0], basis)
    actual = gcn_linear(data.x, adj, projections[0], factors=factors)
    torch.testing.assert_close(actual, (teacher.double() @ basis @ basis.T).float(), rtol=1e-5, atol=1e-6)
    _, ordinary, calibrated = projection_errors(teacher, ids, [spectra[0][2][:3].T, basis], 4)
    assert 0 < calibrated < ordinary


def test_sampler_determinism_and_exact_single_neighbor_rows(fixture):
    model, data, csr = fixture
    roots = np.array([3, 11, 14])
    sampler = GCNSampler(csr, roots, 3, [3, 2], 101)
    batch = sampler.at(9)
    for first, second in zip(batch, sampler.at(9)):
        np.testing.assert_array_equal(first, second)
    nodes, indices, values, local_roots = batch
    np.testing.assert_array_equal(nodes[local_roots], roots)
    local_adj = torch.sparse_coo_tensor(indices, values, (len(nodes), len(nodes))).coalesce()
    torch.testing.assert_close(local_adj.to_dense(), torch.from_numpy(csr[nodes, :][:, nodes].toarray()))
    with torch.inference_mode():
        actual = GCNPath(model).eval()(data.x[nodes], local_adj)[local_roots]
        torch.testing.assert_close(actual, model(data)[roots], rtol=1e-5, atol=1e-6)


@pytest.mark.parametrize("compressed_layer", [0, 1])
def test_one_compressed_layer_preserves_exact_other_layer(fixture, compressed_layer):
    model, data, csr = fixture
    adj = to_torch_coo(csr)
    first, second = [conv.lin.weight.detach().T for conv in model.convs]
    train_ids = torch.tensor([0, 1, 2, 4, 5, 6, 8, 11, 12, 14])
    dense = adj.to_dense()
    with torch.inference_mode():
        first_signal = dense @ (data.x @ first)
        _, _, basis = calibration_basis(first_signal, train_ids, 3, 4)
        spectrum = torch.linalg.svd(second.double(), full_matrices=False)
        second_svd, = factors_for([spectrum], (2,), data.x.device, data.x.dtype)
        if compressed_layer == 0:
            factors = (activation_factors(first, basis), None)
            first_signal = (first_signal.double() @ basis @ basis.T).float()
        else:
            factors = (None, second_svd)
        hidden = (first_signal + model.convs[0].bias).relu()
        if compressed_layer == 1:
            left, right = second_svd
            expected = (dense @ (hidden @ left)) @ right + model.convs[1].bias
        else:
            expected = dense @ (hidden @ second) + model.convs[1].bias
        actual = GCNPath(model, factors=factors).eval()(data.x, adj)
    torch.testing.assert_close(actual, expected, rtol=1e-5, atol=1e-6)
