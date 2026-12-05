"""Small tests for official-label isolation and prospective configuration access."""

import gzip
from pathlib import Path

import torch

from scripts import analyze_zhou_rank_cap_offline as offline
from gnn_pruning.experiments.arxiv_rank_cap import labels_for, symmetric_mean
from gnn_pruning.experiments.products_operator_order import OperatorPath
from gnn_pruning.models import build_model


def test_symmetrize_unique_neighbors_without_self_loops():
    directed = torch.tensor([[0, 0, 1, 2, 2], [1, 1, 0, 0, 2]])
    adjacency = symmetric_mean(directed, 4)
    expected = torch.tensor([[0., .5, .5, 0.], [1., 0., 0., 0.], [1., 0., 0., 0.], [0., 0., 0., 0.]])
    assert adjacency._nnz() == 4
    torch.testing.assert_close(adjacency.to_dense(), expected)


def test_labels_for_reads_only_requested_original_rows(tmp_path):
    raw = tmp_path / "raw"
    raw.mkdir()
    with gzip.open(raw / "node-label.csv.gz", "wt") as stream:
        stream.write("1\nheld-out\n2\n0\n")
    labels = labels_for(tmp_path, torch.tensor([3, 0, 2]), 4, 3)
    torch.testing.assert_close(labels, torch.tensor([0, 1, 2]))


def test_dense_parity_on_arxiv_preprocessing():
    torch.manual_seed(101)
    x = torch.randn(4, 5)
    adjacency = symmetric_mean(torch.tensor([[0, 0, 2, 2], [1, 1, 0, 2]]), 4)
    model = build_model("graphsage_zhou", in_channels=5, hidden_channels=8, out_channels=3,
                        num_layers=2, dropout=.3).eval()
    path = OperatorPath(model, ("HWA", "HWA"), (None, None)).eval()
    with torch.inference_mode():
        torch.testing.assert_close(path(x, (adjacency, adjacency)), model(x, adjacency), atol=0, rtol=0)


def test_three_joint_forecasts_are_fixed_before_access_and_replay_prior_winners():
    source = Path("research/experiments/zhou_rank_cap_20261202")
    expected = {"products": "64-32-4-64", "flickr": "32-32-16-16"}
    for dataset, winner in expected.items():
        grid, orders = offline.read_grid(source / f"{dataset}_grid.csv")
        seen = []
        frozen = []

        def measure(point):
            if sum(a != b for a, b in zip(point, offline.DENSE)) > 1:
                assert len(frozen) == 3 and offline.key(point) in frozen
            seen.append(point)
            return grid[point]

        def barrier(initial, predictions):
            assert not frozen and len(seen) == 13
            assert initial in {offline.key(point) for point in seen}
            frozen.extend(row["configuration"] for row in predictions)

        result = offline.execute("sensitivity", orders, measure, before_joint=barrier)
        assert len(set(seen)) == len(seen) == 16 and seen[0] == offline.DENSE
        assert frozen == [offline.key(point) for point in seen[-3:]]
        assert result["result"]["configuration"] == winner
        assert result == offline.execute("sensitivity", orders, grid.__getitem__)


def test_prospective_freezes_four_distinct_views_and_shared_measurements(tmp_path, monkeypatch):
    import json

    monkeypatch.syspath_prepend(str(Path("scripts").resolve()))
    from run_arxiv_rank_cap import STRATEGIES, prospective

    class CachedFixture:
        def __init__(self):
            self.measured = tmp_path / "measurements"
            self.measured.mkdir()

        def get(self, point, phase):
            path = self.measured / f"{offline.key(point)}.json"
            reused = path.exists()
            if reused:
                return json.loads(path.read_text()), True
            if phase == "sensitivity" and sum(a != b for a, b in zip(point, offline.DENSE)) > 1:
                frozen = json.loads((tmp_path / "joint_plan.json").read_text())["plan"]
                assert len(frozen["ordered_predictions"]) == 3
            sample = dict(accuracy=.9, median_seconds=2-.1*sum(a != b for a, b in zip(point, offline.DENSE)),
                          measured_in=phase, seconds=.123)
            path.write_text(json.dumps(sample))
            return sample, False

    bench = CachedFixture()
    ranks, caps = ("exact", 64, 32, 16), ("all", 64, 16, 4)
    orders = (ranks, ranks, caps, caps)
    results = prospective(bench, orders, tmp_path)
    assert list(results) == list(STRATEGIES)
    assert results["sensitivity"]["physical_evaluations"] == 16
    assert results["svd_only"]["trace"][0]["cache_hit"]
    assert all(r["trace"][0]["distinct_so_far"] == 1 and r["result"]["evaluations"] <= 16 for r in results.values())
    assert sum(r["physical_evaluations"] for r in results.values()) == len(list(bench.measured.glob("*.json")))
    assert prospective(bench, orders, tmp_path) == results
