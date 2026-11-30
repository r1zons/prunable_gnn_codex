"""Numerical checks for the staged Products evaluation path."""

from contextlib import contextmanager
import importlib
import os
from pathlib import Path

import pytest
import torch


@pytest.mark.parametrize("widths", [(64, 64), (32, 96), (96, 32)])
def test_profiled_forward_matches_ordinary(widths, monkeypatch):
    pytest.importorskip("ogb")
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
    runner = importlib.import_module("run_products_profile")
    torch.manual_seed(101)
    if root := os.getenv("PRODUCTS_TEST_FIXTURE"):
        graph, _ = runner.load_products(Path(root), sample=True)
        x, adj = graph.x, runner.mean_adjacency(graph)
    else:
        x = torch.randn(8, 100)
        edges = torch.tensor([[0, 1, 2, 2, 4], [2, 0, 1, 5, 5]])
        adj = torch.sparse_coo_tensor(edges, torch.tensor([1., 1., .5, .5, 1.]), (8, 8)).coalesce()
    model = runner.build_model("graphsage_zhou", in_channels=100, out_channels=47,
                               hidden_channels=max(widths), branch_widths=[widths, widths],
                               dropout=0.0).eval()
    seen = []

    @contextmanager
    def stage(layer, operation, **shapes):
        seen.append((layer, operation, shapes))
        yield

    with torch.inference_mode():
        expected = model(x, adj)
        actual = runner.profiled_forward(model, x, adj, stage)
    torch.testing.assert_close(actual, expected, atol=0, rtol=0)
    assert model.branch_widths == (widths, widths)
    hidden_stages = ["self_projection_normalization", "neighbor_projection", "sparse_aggregation",
                     "neighbor_normalization", "concatenation"]
    assert [(layer, op) for layer, op, _ in seen] == [
        (layer, op) for layer in (1, 2) for op in hidden_stages
    ] + [(None, "embedding_normalization"), (None, "classification")]
    assert [row["output_shape"] for _, name, row in seen if name == "sparse_aggregation"] == [[len(x), widths[1]]] * 2
