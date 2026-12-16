"""Label-free reduced-rank calibration with fixed GraphSAGE neighborhoods."""

import torch


def selected_destinations(adjacency, destinations):
    """Extract destination rows of coalesced COO while retaining all source columns."""
    if not adjacency.is_coalesced() or adjacency.device.type != "cpu" or destinations.device.type != "cpu":
        raise ValueError("Expected coalesced CPU graph and CPU destination IDs")
    if len(destinations)==0 or not torch.all(destinations[1:]>destinations[:-1]):
        raise ValueError("Destination IDs must be unique and increasing")
    if destinations[0]<0 or destinations[-1]>=adjacency.size(0):
        raise ValueError("Destination outside graph")
    indices=adjacency.indices()
    starts=torch.searchsorted(indices[0],destinations)
    ends=torch.searchsorted(indices[0],destinations,right=True)
    counts=ends-starts
    rows=torch.repeat_interleave(torch.arange(len(counts)),counts)
    offsets=torch.arange(len(rows))-torch.repeat_interleave(counts.cumsum(0)-counts,counts)
    selected=starts[rows]+offsets
    packed=torch.stack((rows,indices[1,selected]))
    return torch.sparse_coo_tensor(packed,adjacency.values()[selected],
                                   (len(destinations),adjacency.size(1)),is_coalesced=True)


def moments(inputs, target, train_rows, chunk):
    """Accumulate normal-equation moments using destination IDs and no labels."""
    gram=inputs.new_zeros((inputs.size(1),inputs.size(1)),dtype=torch.float64)
    cross=None if target is None else gram.new_zeros((inputs.size(1),target.size(1)))
    energy=gram.new_zeros(())
    for ids in train_rows.split(chunk):
        x=inputs[ids].double()
        gram.addmm_(x.T,x)
        if target is not None:
            y=target[ids].double()
            cross.addmm_(x.T,y)
            energy+=y.square().sum()
    return gram.cpu(), None if cross is None else cross.cpu(), float(energy)


def bases(weight, gram, rank):
    """Fit the uncentered output subspace for F or C."""
    values, vectors=torch.linalg.eigh(weight.T@gram@weight)
    basis=vectors[:,-rank:].flip(1)
    return (weight@basis,basis.T.contiguous()),values


def anchored(gram,cross,rank,cutoff):
    """Solve truncated least squares using Cholesky or supported Gram eigenvectors."""
    values,vectors=torch.linalg.eigh(gram)
    maximum=float(values[-1])
    keep=values>max(0.,cutoff*maximum)
    effective=int(keep.sum())
    condition=float(values[-1]/values[keep][0]) if effective else None
    if not effective:
        factors=(cross.new_zeros((cross.size(0),rank)),cross.new_zeros((rank,cross.size(1))))
        return factors,dict(input_rank=0,gram_condition=None,solver="empty",effective_rank=0)
    if effective==len(values):
        chol=torch.linalg.cholesky(gram)
        whitened=torch.linalg.solve_triangular(chol,cross,upper=False)
        restore=lambda matrix: torch.linalg.solve_triangular(chol.T,matrix,upper=True)
        solver="cholesky"
    else:
        supported=vectors[:,keep]/values[keep].sqrt()
        whitened=supported.T@cross
        restore=lambda matrix: supported@matrix
        solver="eigenspace"
    u,s,vh=torch.linalg.svd(whitened,full_matrices=False)
    used=min(rank,len(s))
    left=restore(u[:,:used]*s[:used])
    right=vh[:used]
    if used<rank:
        left=torch.nn.functional.pad(left,(0,rank-used))
        right=torch.nn.functional.pad(right,(0,0,0,rank-used))
    return (left.contiguous(),right.contiguous()),dict(input_rank=effective,gram_condition=condition,
                solver=solver,effective_rank=int((s[:used]>s[0]*cutoff).sum()))


def squared_residual(gram,cross,energy,factors):
    """Evaluate the training objective on exactly the chosen input and target."""
    weight=factors[0].double()@factors[1].double()
    return float(energy-2*(weight*cross).sum()+(weight*(gram@weight)).sum())


def errors(prediction, teacher, rows, chunk):
    """Return decomposable relative Frobenius error evidence."""
    counts=prediction.new_zeros(2,dtype=torch.float64)
    for ids in rows.split(chunk):
        ref=teacher[ids].double()
        counts[0]+=(prediction[ids].double()-ref).square().sum()
        counts[1]+=ref.square().sum()
    return dict(residual_ss=float(counts[0]),teacher_ss=float(counts[1]),count=len(rows))
