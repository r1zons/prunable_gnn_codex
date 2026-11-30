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
