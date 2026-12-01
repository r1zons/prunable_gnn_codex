"""Uncentered teacher-output subspace for the first Products neighbor branch."""

import torch


def teacher_signal(x, adj, weight):
    """Return full-neighborhood pre-bias activations in input-by-output orientation."""
    return torch.sparse.mm(adj, x @ weight)


def calibration_basis(teacher, ids, rank, chunk_size):
    """Fit the leading FP64 eigenspace using only the supplied unlabeled rows."""
    covariance = teacher.new_zeros((teacher.shape[1], teacher.shape[1]), dtype=torch.float64)
    for indices in ids.split(chunk_size):
        rows = teacher[indices].double()
        covariance.addmm_(rows.T, rows)
    eigenvalues, vectors = torch.linalg.eigh(covariance.cpu())
    return covariance.cpu(), eigenvalues, vectors[:, -rank:].flip(1).contiguous()


def projection_errors(teacher, ids, bases, chunk_size):
    """Accumulate squared norms of teacher rows and their FP64 projection residuals."""
    sums = teacher.new_zeros(len(bases) + 1, dtype=torch.float64)
    bases = [basis.to(teacher.device, torch.float64) for basis in bases]
    for indices in ids.split(chunk_size):
        rows = teacher[indices].double()
        sums[0] += rows.square().sum()
        for i, basis in enumerate(bases, 1):
            sums[i] += (rows - (rows @ basis) @ basis.T).square().sum()
    return sums.tolist()


def activation_factors(weight, basis):
    """Build FP32 contiguous factors with the same layout as weight SVD."""
    weight_cpu = weight.detach().cpu().double()
    return ((weight_cpu @ basis).to(weight.device, weight.dtype).contiguous(),
            basis.T.to(weight.device, weight.dtype).contiguous())
