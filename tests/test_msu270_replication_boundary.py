"""Contracts for blind policy selection, exact count feasibility and input isolation."""

from decimal import Decimal
from fractions import Fraction
from itertools import product
import json
from pathlib import Path
import sys

import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from msu270_replication_inputs import isolate_labels
from msu270_replication_policy import (
    DENSE, CountMeasurement, chosen, initial_points, key, plan, prospective, query, secondary,
)
from replay_boundary_probe import digest, read_grid

ROOT = Path(__file__).resolve().parents[1]
ORDERS = (("exact", 64, 32, 16),) * 2 + (("all", 64, 16, 4),) * 2
LIMIT = Fraction(1, 200)


def observation(accuracy, seconds):
    return CountMeasurement(Fraction(accuracy), Decimal(seconds), LIMIT)


def test_exact_threshold_tie_and_negative_time():
    """Equal cutoff and latency use exact fractions and higher observed quality."""
    dense = observation(Fraction(900, 1000), "0.10")
    at_cut = observation(Fraction(2685, 3000), "0.02")
    under = observation(Fraction(2684, 3000), "0.01")
    a, b, c = initial_points(ORDERS)[1:4]
    grid = {DENSE: dense, a: at_cut, b: under, c: observation("0.899", "0.02")}
    observer = query([DENSE], [a, b, c], grid.__getitem__)
    assert at_cut.feasible(dense) and not under.feasible(dense)
    assert chosen(observer) == c
    locked, choices = plan({p: dense if p == DENSE else at_cut for p in initial_points(ORDERS)},
                           ORDERS, Fraction("0.50"), Fraction("0.10"))
    assert locked["negative_predicted_time"] > 0
    assert locked["band_count"] == 0
    assert choices["original"] == choices["boundary"]


def test_prospective_scope_restart_and_random_controls(tmp_path):
    """Joint feedback requires the lock, and restart cannot change recorded evidence."""
    points = list(product(*ORDERS))
    initial = set(initial_points(ORDERS))
    grid = {p: observation("0.9", str(Decimal(i + 100) / 1000)) for i, p in enumerate(points)}
    calls = []

    def measure(p, phase):
        if p not in initial:
            assert digest(tmp_path / "plan.json") == json.loads((tmp_path / "plan.sha256.json").read_text())["sha256"]
            assert phase != "initial"
        calls.append(p)
        return grid[p]

    original = prospective(ORDERS, measure, Fraction(".50"), Fraction(".10"), tmp_path)
    assert calls[:13] == initial_points(ORDERS)
    assert all(len(set(r["configuration"] for r in v["trace"])) == 16 for v in original.values())
    assert prospective(ORDERS, measure, Fraction(".50"), Fraction(".10"), tmp_path) == original
    grid[DENSE] = observation("0.91", "0.1")
    with pytest.raises(ValueError, match="Frozen artifact"):
        prospective(ORDERS, measure, Fraction(".50"), Fraction(".10"), tmp_path)
    pool = set(points) - initial
    left = secondary("random_joint", ORDERS, grid, seed=7, pool=pool)
    right = secondary("random_joint_predicted", ORDERS, grid, seed=7, pool=pool)
    assert left.trace == right.trace and len(left.observed) == 16
    assert len(secondary("cap_only", ORDERS, grid).observed) == 16
    assert 16 + (256 - 16) * 3 == 736


def test_isolated_label_reader_never_requests_test():
    split = dict(train=torch.tensor([2]), valid=torch.tensor([1]), test=torch.tensor([0, 3]))
    calls = []

    def reader(ids):
        calls.extend(ids.tolist())
        return ids + 10

    labels, exposed = isolate_labels(4, split, reader)
    assert calls == [2, 1]
    assert set(exposed) == {"train", "valid"}
    assert labels.tolist() == [-1, 11, 12, -1]


@pytest.mark.parametrize("archive,original,boundary", [
    ("zhou_rank_cap_20261202/flickr_grid.csv", "32-32-16-16", "32-32-16-16"),
    ("zhou_rank_cap_20261202/products_grid.csv", "64-32-4-64", "64-32-4-64"),
    ("ogbn_arxiv_rank_cap_20261205/grid.csv", "64-64-64-16", "64-32-64-64"),
    ("msu270_products_rank_cap_20261213/a100_grid.csv", "64-32-4-64", "64-32-16-16"),
])
def test_archived_primary_winners(archive, original, boundary):
    data, orders = read_grid(ROOT / "research/experiments" / archive)
    grid = {p: CountMeasurement(Fraction(v.accuracy), v.seconds, LIMIT) for p, v in data.items()}
    initial = initial_points(orders)
    _, choices = plan({p: grid[p] for p in initial}, orders, Fraction(".50"), Fraction(".10"))
    assert key(chosen(query(initial, choices["original"], grid.__getitem__))) == original
    assert key(chosen(query(initial, choices["boundary"], grid.__getitem__))) == boundary
