"""Regressions for the exact neighbor mean used by the products inference pilot."""
import runpy
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

pytest.importorskip("ogb")
pilot = runpy.run_path(str(Path(__file__).resolve().parents[1] / "scripts/run_products_inference.py"))


def test_mean_preserves_edge_multiplicity_and_isolated_nodes():
    graph = SimpleNamespace(edge_index=torch.tensor([[0, 0, 2, 1], [1, 1, 1, 0]]), num_nodes=4)
    expected = torch.tensor([[0, 1, 0, 0], [2/3, 0, 1/3, 0], [0, 0, 0, 0], [0, 0, 0, 0]])
    torch.testing.assert_close(pilot["mean_adjacency"](graph).to_dense(), expected)


def test_missing_data_fails_before_download(tmp_path):
    with pytest.raises(FileNotFoundError, match="Stage"):
        pilot["load_products"](tmp_path, sample=False)
