"""Isolated timing callables matching the frozen Zhou OperatorPath forward."""

import torch
from torch.nn import functional as F


def isolated_layer(layer, x, adj, order, factor):
    """Run one complete layer over a resident input without mutating that input."""
    # Keep the reference forward untouched so composed parity checks can detect drift.
    features = layer.dropout(x)
    own = layer.self_branch.normalize(layer.self_branch.projection(features))
    neighbor = layer.neighbor_branch
    if factor is not None:
        left, right = factor
        projected = torch.sparse.mm(adj, features @ left) @ right
    elif order == "AHW":
        projected = neighbor.projection(torch.sparse.mm(adj, features))
    else:
        projected = torch.sparse.mm(adj, neighbor.projection(features))
    return torch.cat((own, neighbor.normalize(projected)), dim=1)


def isolated_tail(base, working_embedding):
    """Apply the reference tail; its input is a private, writable embedding."""
    x = F.normalize(working_embedding, p=2, dim=1, out=working_embedding)
    x = F.dropout(x, p=base.dropout, training=base.training)
    return base.classifier(x) + base.classifier_bias


def composed_forward(model, x, adj):
    """For parity only, compose the real outputs without freezing either activation."""
    if model.training or torch.is_grad_enabled():
        raise RuntimeError("The benchmark path requires eval and disabled gradients")
    if len(model.base.layers) != len(model.orders) or len(adj) != len(model.orders):
        raise ValueError("Expected one order and one adjacency per graph layer")
    for i, (layer, order, matrix) in enumerate(zip(model.base.layers, model.orders, adj)):
        factor = None if model.factors is None else model.factors[i]
        x = isolated_layer(layer, x, matrix, order, factor)
    return isolated_tail(model.base, x)
