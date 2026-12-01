"""Check one-hop dependence, paired initialization, target indexing and loss."""

import numpy as np
import pytest
import torch
from torch.nn import functional as F

from gnn_pruning.experiments.products_distillation import TrainTargets, soft_objective
from gnn_pruning.experiments.products_series import Batches, reload_model, save_model
from gnn_pruning.models import build_model


def student(dropout=0.):
    return build_model("graphsage_zhou_onehop", in_channels=5, hidden_channels=8, out_channels=3, dropout=dropout)


def test_one_aggregation_and_onehop_receptive_field(monkeypatch):
    torch.manual_seed(101)
    model = student().eval()
    x = torch.randn(4, 5)
    adj = torch.sparse_coo_tensor([[0, 0, 1], [1, 3, 2]], [.5, .5, 1.], (4, 4)).coalesce()
    calls = []
    mm = torch.sparse.mm

    def counted(*args, **kwargs):
        calls.append(args[0])
        return mm(*args, **kwargs)

    monkeypatch.setattr(torch.sparse, "mm", counted)
    with torch.inference_mode():
        baseline = model(x, adj)
        assert len(calls) == 1
        new = x.clone()
        new[2] *= -4
        torch.testing.assert_close(model(new, adj)[0], baseline[0], rtol=0, atol=0)
        new[1] *= -4
        assert not torch.allclose(model(new, adj)[0], baseline[0])
        nodes = torch.tensor([0, 1, 3])
        all_neighbors = torch.sparse_coo_tensor([[0, 0], [1, 2]], [.5, .5], (3, 3)).coalesce()
        torch.testing.assert_close(model(x[nodes], all_neighbors)[0], baseline[0], atol=1e-6, rtol=1e-5)
        model.train()
        torch.testing.assert_close(model(x[nodes], all_neighbors)[0], baseline[0], atol=1e-6, rtol=1e-5)
    batch = Batches(adj, torch.tensor([0]), 1, [15], 101).at(4)
    assert set(batch[0]) <= {0, 1, 3}
    np.testing.assert_array_equal(batch[0][batch[-1]], [0])


def test_pair_initial_predictions_and_reload(tmp_path):
    torch.manual_seed(900)
    x = torch.randn(6, 5)
    ids = torch.arange(5)
    adj = torch.sparse_coo_tensor(torch.stack((ids, ids+1)), torch.ones(5), (6, 6)).coalesce()
    initial = []
    for _ in range(2):
        torch.manual_seed(202)
        model = student(.3).eval()
        with torch.inference_mode():
            initial.append(model(x, adj))
    torch.testing.assert_close(*initial, atol=0, rtol=0)
    checkpoint = tmp_path / "best.pt"
    save_model(checkpoint, model)
    restored, _ = reload_model(checkpoint, x.device)
    with torch.inference_mode():
        torch.testing.assert_close(restored(x, adj), initial[0], atol=0, rtol=0)


def test_teacher_probs_align_by_original_id_and_kl_has_correct_orientation():
    ids = torch.tensor([6, 2, 4])
    selected = torch.tensor([4, 6])
    with torch.inference_mode():
        teacher = torch.tensor([[2., -1., .3], [1., 0., -3.], [-1., 3., 1.]])
        targets = TrainTargets((ids), (teacher/2).softmax(1), 8)
    expected_teacher = (teacher[[2, 0]]/2).softmax(1)
    torch.testing.assert_close(targets.for_ids(selected), expected_teacher)
    with pytest.raises(ValueError, match="only"):
        targets.for_ids(torch.tensor([3]))
    prediction = torch.tensor([[1., .3, -1.], [-1., 1., 2.]], requires_grad=True)
    truth = torch.tensor([1, 2])
    expected_kl = (expected_teacher * (expected_teacher.log() - (prediction/2).log_softmax(1))).sum(1).mean()
    expected = .5 * F.cross_entropy(prediction, truth) + .5 * 4 * expected_kl
    loss = soft_objective(targets, .5, 2)(prediction, truth, selected)
    torch.testing.assert_close(loss, expected)
    loss.backward()
    assert bool(torch.isfinite(prediction.grad).all())
