"""Train-only teacher targets and paired one-hop student objective."""

import torch
from torch.nn import functional as F


class TrainTargets:
    """Map original graph node IDs to the teacher's official training rows."""

    def __init__(self, ids, probabilities, num_nodes):
        if ids.ndim != 1 or len(ids) != len(probabilities) or len(ids.unique()) != len(ids):
            raise ValueError("Teacher targets must align one-to-one with unique node IDs")
        if ids.numel() == 0 or bool((ids < 0).any() or (ids >= num_nodes).any()):
            raise ValueError("Teacher target node IDs outside the graph")
        self.probabilities = probabilities
        self.lookup = torch.full((num_nodes,), -1, device=ids.device, dtype=torch.long)
        self.lookup[ids] = torch.arange(len(ids), device=ids.device)

    def for_ids(self, ids):
        """Gather soft targets in batch order and reject unlabelled roots."""
        rows = self.lookup[ids]
        if bool((rows < 0).any()):
            raise ValueError("Soft targets exist only for official train roots")
        return self.probabilities[rows]


def soft_objective(targets, alpha, temperature):
    """Combine hard-label CE and temperature-scaled teacher-to-student KL."""
    def loss(logits, labels, ids):
        ce = F.cross_entropy(logits, labels)
        kl = F.kl_div(F.log_softmax(logits / temperature, dim=-1),
                      targets.for_ids(ids), reduction="batchmean")
        return (1 - alpha) * ce + alpha * temperature**2 * kl

    return loss
