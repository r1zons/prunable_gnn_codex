"""Verify paired-seed arithmetic and numerical composition without Products data."""

import sys
from pathlib import Path

import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from msu270_isolated_metrics import describe, percentile, ranks, selection
from msu270_isolated_plan import BASE, DENSE, Schedule, anchor, key, predict

from gnn_pruning.experiments.products_isolated_layers import composed_forward, isolated_layer, isolated_tail
from gnn_pruning.experiments.products_operator_order import OperatorPath, decompose, factors_for
from gnn_pruning.models import build_model


def schedule():
    return Schedule.from_config(
        dict(control_required=[[64, 32, 4, 64], [64, 16, 16, 64]], control_seed=20261214,
             control_random_count=10),
        dict(products={"ranks": [16, 32, 64, "exact"]}, caps=[4, 16, 64, "all"], seeds=[101, 202, 303]),
    )


def test_schedule_counts_and_structural_controls():
    plan = schedule()
    assert len(plan.grid) == 256 and len(plan.series(plan.grid)) == 736
    assert len(plan.anchors) == 31 and len(plan.series(plan.anchors)) == 79
    assert len(plan.dual) == 225 and len(plan.layer_series()) == 80
    assert len(set(plan.controls)) == 12 and set(plan.controls) <= set(plan.dual)
    assert plan.controls == schedule().controls
    assert len(plan.graph_keys()) == 19
    assert plan.repetitions(DENSE) == (None,)
    assert plan.repetitions((64, "exact", "all", 4)) == (101, 202, 303)


def test_paired_seed_aggregation_and_dense_calibration():
    plan = schedule()
    layers = {k: 10. for k in plan.layer_series()}
    anchors = {k: 100. for k in plan.series(plan.anchors)}
    full = (32, 16, 4, 64)
    for index, seed in enumerate(plan.seeds):
        L1, L2 = (5, 6, 90)[index], (90, 6, 5)[index]
        layers[0, 32, 4, seed], layers[1, 16, 64, seed] = L1, L2
        anchors[anchor(0, (32, 4)), seed] = 100 + L1
        anchors[anchor(1, (16, 64)), seed] = 100 + L2
    rows, aggregates = predict(plan, layers, 3., anchors)
    by_name = {r["config"]: r for r in aggregates}
    row = by_name[key(full)]
    assert row == dict(config=key(full), seeds=3, raw=98., delta=175., full=195.)
    assert by_name[key(DENSE)] == dict(config=key(DENSE), seeds=1, raw=23., delta=100., full=100.)
    assert next(r["raw"] for r in rows if r["config"] == key(full) and r["seed"] == 202) == 15.
    assert by_name["32-exact-4-all"]["raw"] == 19.
    assert by_name["exact-exact-all-all"]["seeds"] == 1
    layers.pop((0, *BASE, None))
    with pytest.raises(ValueError, match="coverage"):
        predict(plan, layers, 3., anchors)


@pytest.mark.parametrize("orders,use_factors", [(("HWA", "HWA"), False), (("AHW", "HWA"), False),
                                              (("HWA", "HWA"), True)])
@torch.inference_mode()
def test_isolated_composition_and_input_integrity(orders, use_factors):
    torch.manual_seed(321)
    model = build_model("graphsage_zhou", in_channels=6, out_channels=3, hidden_channels=4,
                        num_layers=2, dropout=.3).eval()
    x = torch.randn(4, 6)
    identity = x.clone()
    index1 = [[0, 0, 1, 2, 3], [1, 2, 3, 0, 1]]
    index2 = [[0, 1, 2, 3], [2, 3, 1, 0]]
    first = torch.sparse_coo_tensor(index1, [.5, .5, 1, 1, 1], (4, 4)).coalesce()
    second = torch.sparse_coo_tensor(index2, [1.] * 4, (4, 4)).coalesce()
    factors = factors_for(decompose(model), (2, 3), x.device, x.dtype) if use_factors else (None, None)
    reference = OperatorPath(model, orders, factors).eval()
    h1 = isolated_layer(model.layers[0], x, first, orders[0], factors[0])
    h1_before = h1.clone()
    h2 = isolated_layer(model.layers[1], h1, second, orders[1], factors[1])
    h2_before = h2.clone()
    for _ in range(3):
        actual = isolated_tail(model, h2.clone())
        torch.testing.assert_close(actual, reference(x, (first, second)), atol=5e-5, rtol=1e-4)
    torch.testing.assert_close(composed_forward(reference, x, (first, second)), actual, atol=0, rtol=0)
    torch.testing.assert_close(x, identity, atol=0, rtol=0)
    torch.testing.assert_close(h1, h1_before, atol=0, rtol=0)
    torch.testing.assert_close(h2, h2_before, atol=0, rtol=0)
    assert h1.shape == h2.shape == (4, 8)
    assert actual.argmax(1).equal(reference(x, (first, second)).argmax(1))


def test_equal_weight_error_metrics_and_feasible_selection():
    measured = dict(a=10, b=20, c=30)
    predicted = dict(a=11, b=18, c=18)
    error = describe(predicted, measured)
    assert error["mape_pct"] == pytest.approx(20)
    assert error["bias_pct"] == pytest.approx(-40/3)
    assert error["median_ape_pct"] == pytest.approx(10)
    assert error["worst"][0] == "c"
    assert error["spearman"] == pytest.approx(.8660254037844386)
    assert ranks(predicted) == dict(a=1, b=2.5, c=2.5)
    assert percentile([20, 10], .95) == pytest.approx(19.5)
    assert selection(dict(a=100, b=40, c=30), measured, {"b", "c"})["gap_pct"] == 50.
