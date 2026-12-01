"""Check numerical equivalence on a small directed weighted graph."""

from itertools import product

import pytest
import torch

from gnn_pruning.experiments.products_operator_order import OperatorPath, decompose, factors_for
from gnn_pruning.models import build_model


@pytest.fixture
def graph():
    torch.manual_seed(101)
    model = build_model("graphsage_zhou",in_channels=11,hidden_channels=8,out_channels=4,dropout=.3).eval()
    x = torch.randn(19,11)
    idx = torch.arange(16)
    adj = torch.sparse_coo_tensor(torch.stack((idx.repeat(2),torch.cat(((idx+1)%19,(idx+4)%19)))),
                                  torch.cat((torch.full((16,),.25),torch.full((16,),.75))),
                                  (19,19)).coalesce()
    return model,x,adj


@pytest.mark.parametrize("orders", list(product(("HWA","AHW"),repeat=2)))
def test_exact_order(graph,orders):
    model,x,adj = graph
    with torch.inference_mode():
        expected = model(x,adj)
        actual = OperatorPath(model,orders).eval()(x,adj)
    torch.testing.assert_close(actual,expected,rtol=1e-4,atol=5e-5)
    if orders==("HWA","HWA"):
        torch.testing.assert_close(actual,expected,rtol=0,atol=0)


def test_full_rank_orientation_and_operator_position(graph):
    model,x,adj = graph
    spectra = decompose(model)
    factors = factors_for(spectra,(8,8),x.device,x.dtype)
    for (left,right),layer in zip(factors,model.layers):
        expected = layer.neighbor_branch.projection.weight.T
        torch.testing.assert_close(left@right,expected,atol=1e-6,rtol=1e-6)
    with torch.inference_mode():
        expected = model(x,adj)
        actual = OperatorPath(model,("HWA","HWA"),factors).eval()(x,adj)
    torch.testing.assert_close(actual,expected,rtol=1e-4,atol=5e-5)


def test_activation_calibration_matches_projection_and_minimizes_train_error(graph):
    from gnn_pruning.experiments.products_activation_basis import (
        activation_factors, calibration_basis, projection_errors, teacher_signal,
    )

    model, x, adj = graph
    train_ids = torch.tensor([1, 3, 5, 6, 8, 10, 11, 12, 14])
    weight = model.layers[0].neighbor_branch.projection.weight.detach().T
    teacher = teacher_signal(x, adj, weight)
    expected_teacher = adj.to_dense() @ (x @ weight)
    torch.testing.assert_close(teacher, expected_teacher, atol=1e-6, rtol=1e-6)
    covariance, _, basis = calibration_basis(teacher, train_ids, rank=3, chunk_size=4)
    train = expected_teacher[train_ids].double()
    torch.testing.assert_close(covariance, train.T @ train, atol=1e-6, rtol=1e-6)
    torch.testing.assert_close(basis.T @ basis, torch.eye(3, dtype=torch.float64))
    edited = teacher.clone()
    edited[0] += 1000
    torch.testing.assert_close(calibration_basis(edited, train_ids, 3, 4)[0], covariance)

    left, right = activation_factors(weight, basis)
    torch.testing.assert_close(teacher_signal(x, adj, left) @ right,
                               (expected_teacher.double() @ basis @ basis.T).float(),
                               atol=1e-6, rtol=1e-6)
    spectra = decompose(model)
    ordinary = spectra[0][2][:3].T
    energy, svd_error, fitted_error = projection_errors(teacher, train_ids, (ordinary, basis), 4)
    assert 0 < fitted_error < svd_error < energy

    _, second = factors_for(spectra, (3, 3), x.device, x.dtype)
    path = OperatorPath(model, ("HWA", "HWA"), ((left, right), second)).eval()
    with torch.inference_mode():
        first = model.layers[0]
        own = first.self_branch.normalize(first.self_branch.projection(x))
        neighbor = first.neighbor_branch.normalize((expected_teacher.double() @ basis @ basis.T).float())
        features = torch.cat((own, neighbor), dim=1)
        second_layer = model.layers[1]
        own = second_layer.self_branch.normalize(second_layer.self_branch.projection(features))
        neighbor = second_layer.neighbor_branch.normalize((adj.to_dense() @ (features @ second[0])) @ second[1])
        embedding = torch.nn.functional.normalize(torch.cat((own, neighbor), dim=1), dim=1)
        expected = model.classifier(embedding) + model.classifier_bias
        torch.testing.assert_close(path(x, adj), expected, atol=5e-5, rtol=1e-4)
