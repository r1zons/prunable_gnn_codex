"""Inference-only neighbor operators over an unchanged trained Zhou model."""

import torch
from torch import nn
from torch.nn import functional as F


def decompose(model):
    """Compute one CPU FP64 SVD per neighbor projection in input-by-output orientation."""
    return tuple(torch.linalg.svd(layer.neighbor_branch.projection.weight.detach().cpu().double().T,
                                  full_matrices=False)
                 for layer in model.layers)


def factors_for(decompositions, ranks, device, dtype):
    """Use U times the singular values as the first factor and Vh as the second."""
    if len(decompositions) != len(ranks):
        raise ValueError("Expected one factorization rank per layer")
    return tuple(((u[:, :rank]*s[:rank]).to(device=device,dtype=dtype).contiguous(),
                  vh[:rank].to(device=device,dtype=dtype).contiguous())
                 for (u,s,vh),rank in zip(decompositions,ranks))


class OperatorPath(nn.Module):
    """Change only the linear neighbor operation and preserve Zhou's postprocessing."""

    def __init__(self, base, orders, factors=None):
        super().__init__()
        if len(orders) != len(base.layers) or any(order not in ("AHW", "HWA") for order in orders):
            raise ValueError("Expected one supported operator order per layer")
        if factors is not None and len(factors) != len(base.layers):
            raise ValueError("Expected one factor entry per layer")
        self.base = base
        self.orders = tuple(orders)
        self.factors = None if factors is None else tuple(factors)

    def forward(self, x, adj):
        if self.training or torch.is_grad_enabled():
            raise RuntimeError("The benchmark path requires eval and disabled gradients")
        adjacencies = adj if isinstance(adj, (tuple, list)) else (adj,) * len(self.orders)
        if len(adjacencies) != len(self.orders):
            raise ValueError("Expected one adjacency per graph layer")
        for i, (layer, order, matrix) in enumerate(zip(self.base.layers, self.orders, adjacencies)):
            features = layer.dropout(x)
            own = layer.self_branch.normalize(layer.self_branch.projection(features))
            neighbor = layer.neighbor_branch
            factor = None if self.factors is None else self.factors[i]
            if factor is not None:
                left, right = factor
                projected = torch.sparse.mm(matrix,features @ left) @ right
            elif order == "AHW":
                projected = neighbor.projection(torch.sparse.mm(matrix,features))
            else:
                projected = torch.sparse.mm(matrix,neighbor.projection(features))
            combined = torch.cat((own,neighbor.normalize(projected)),dim=1)
            del features,own,projected
            x = combined
            del combined
        x = F.normalize(x,p=2,dim=1,out=x)
        x = F.dropout(x,p=self.base.dropout,training=self.base.training)
        return self.base.classifier(x)+self.base.classifier_bias
