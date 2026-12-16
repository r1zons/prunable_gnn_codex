"""Check calibration algebra, destination isolation, factor reload and real propagation."""

from pathlib import Path
import sys

import pytest
import torch

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"scripts"))
from msu270_aa_svd_plan import schedule
from gnn_pruning.config import load_yaml
from gnn_pruning.experiments.products_aa_svd import anchored,bases,moments,selected_destinations,squared_residual
from gnn_pruning.experiments.products_isolated_layers import isolated_layer
from gnn_pruning.experiments.products_operator_order import OperatorPath,decompose,factors_for
from gnn_pruning.models import build_model


def reference(x,y,rank):
    """Solve least squares on the original rectangular data, then truncate fitted outputs."""
    u,s,vh=torch.linalg.svd(x,full_matrices=False)
    positive=s>s[0]*1.e-10
    fit=u[:,positive].T@y
    left,values,right=torch.linalg.svd(fit,full_matrices=False)
    return (vh[positive].T/s[positive])@(left[:,:rank]*values[:rank])@right[:rank]


@pytest.mark.parametrize("degenerate",[False,True])
def test_anchored_optimum_and_validation_isolation(degenerate,tmp_path):
    rng=torch.Generator().manual_seed(7)
    x=torch.randn(52,6,dtype=torch.float64,generator=rng)
    y=torch.randn(52,5,dtype=torch.float64,generator=rng)
    if degenerate:
        x[:,4]=x[:,0]+x[:,1]
        x[:,5]=2*x[:,2]
    train=torch.arange(40)
    gram,cross,energy=moments(x,y,train,9)
    factors,details=anchored(gram,cross,3,1e-10)
    fitted=factors[0]@factors[1]
    expected=reference(x[train],y[train],3)
    torch.testing.assert_close(x@fitted,x@expected,atol=1e-10,rtol=1e-10)
    assert details["solver"]==("eigenspace" if degenerate else "cholesky")
    torch.testing.assert_close(torch.tensor(squared_residual(gram,cross,energy,factors)),
                               (x[train]@expected-y[train]).square().sum().float())
    y[40:]=1e8
    for previous,current in zip((gram,cross,energy),moments(x,y,train,9)):
        assert torch.equal(torch.as_tensor(previous),torch.as_tensor(current))
    path=tmp_path/"factors.pt"
    torch.save(dict(left=factors[0].float(),right=factors[1].float()),path)
    frozen=torch.load(path,weights_only=True)
    torch.testing.assert_close(frozen["left"]@frozen["right"],fitted.float())
    if not degenerate:
        weight=torch.randn(6,5,dtype=torch.float64,generator=rng)
        gram,cross,_=moments(x,x@weight,train,9)
        a,_=anchored(gram,cross,3,1e-10)
        c,_=bases(weight,gram,3)
        torch.testing.assert_close(x@(a[0]@a[1]),x@(c[0]@c[1]),atol=1e-10,rtol=1e-10)


def adjacency(n, cap):
    indices=[]; values=[]
    for i in range(n):
        for j in range(1,cap+1):
            indices.append([i,(i+j)%n])
            values.append(1/cap)
    return torch.sparse_coo_tensor(torch.tensor(indices).T,values,(n,n)).coalesce()


@torch.inference_mode()
def test_two_layer_capped_path_on_held_out_destinations():
    torch.manual_seed(101)
    model=build_model("graphsage_zhou",in_channels=7,out_channels=4,hidden_channels=4,
                      num_layers=2,dropout=.3).eval()
    x=torch.randn(36,7)
    original=x.clone()
    dense=adjacency(len(x),5)
    capped=adjacency(len(x),2)
    destinations=torch.tensor(sorted(set(range(30))|{31,35}))
    train=torch.arange(30)
    full=selected_destinations(dense,destinations)
    sparse=selected_destinations(capped,destinations)
    assert full.shape==(32,36)
    torch.testing.assert_close(torch.sparse.mm(full,x),torch.sparse.mm(dense,x)[destinations])
    first=x
    teachers=[x,isolated_layer(model.layers[0],x,dense,"HWA",None)]
    factors=[]
    spectra=decompose(model)
    for i,layer in enumerate(model.layers):
        weight=layer.neighbor_branch.projection.weight.T.double()
        inputs=torch.sparse.mm(sparse,first).double()
        original_inputs=torch.sparse.mm(full,teachers[i]).double()
        target=original_inputs@weight
        gram,cross,energy=moments(inputs,target,train,11)
        a,_=anchored(gram,cross,2,1.e-10)
        g_full,_,_=moments(original_inputs,None,train,11)
        for contrast in (factors_for((spectra[i],),(2,),x.device,torch.float64)[0],
                         bases(weight,g_full,2)[0],bases(weight,gram,2)[0]):
            assert squared_residual(gram,cross,energy,a)<=squared_residual(gram,cross,energy,contrast)+1.e-9
        _,same_cross,_=moments(inputs,inputs@weight,train,11)
        anchored_same,_=anchored(gram,same_cross,2,1.e-10)
        c=bases(weight,gram,2)[0]
        # L2 has FP32-normalized features, including almost dependent directions.
        torch.testing.assert_close(inputs@(anchored_same[0]@anchored_same[1]),inputs@(c[0]@c[1]),
                                   atol=1e-6,rtol=1e-5)
        factors.append(tuple(f.float().contiguous() for f in a))
        first=isolated_layer(layer,first,capped,"HWA",factors[-1])
    expected=OperatorPath(model,("HWA","HWA"),tuple(factors)).eval()(x,(capped,capped))
    from gnn_pruning.experiments.products_isolated_layers import isolated_tail
    torch.testing.assert_close(isolated_tail(model,first.clone()),expected,atol=5.e-5,rtol=1.e-4)
    torch.testing.assert_close(x,original,atol=0,rtol=0)


def test_frozen_plan():
    cfg=load_yaml("configs/experiments/msu270_aa_svd.yaml")
    plan=schedule(cfg)
    assert plan==schedule(cfg) and plan["model_seed_rows"]==105
    assert len(plan["groups"])==17 and len(plan["paired"])==4
    for group in plan["groups"]:
        assert all(sorted(group["arms"])==sorted(order) for order in group["orders"])
        assert len(group["orders"])==15
