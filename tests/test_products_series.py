"""Independently verify physical Zhou masks and train-to-results integration."""

from pathlib import Path
import copy

import pytest
import torch
from torch.nn import functional as F

from gnn_pruning.experiments.flickr_dense import sha
from gnn_pruning.experiments.products_series import Batches, Graph, ranks, reduce, reload_model, retained, train
from gnn_pruning.models import build_model


@pytest.fixture
def fixture():
    torch.manual_seed(101)
    x = torch.randn(24,5)
    ids = torch.arange(len(x))
    edges = torch.stack((ids,(ids+1)%len(x)))
    adj = torch.sparse_coo_tensor(edges,torch.ones(len(x)),(len(x),len(x))).coalesce()
    splits = dict(train=ids[:14],valid=ids[14:19],test=ids[19:])
    model = build_model("graphsage_zhou",in_channels=5,hidden_channels=4,out_channels=3,dropout=.1)
    return model.eval(),x,adj,ids%3,splits


@pytest.mark.parametrize("widths", [(4,4),(2,1),(0,3),(3,0)])
def test_mask_before_normalization(fixture,widths,tmp_path):
    from gnn_pruning.experiments.products_series import save_model

    dense,x,adj,_,_ = fixture
    ranking = ranks(dense)
    keep = retained(ranking,widths,"top")
    assert retained(ranking,widths,"random",101)==retained(ranking,widths,"random",101)
    wider = retained(ranking,tuple(min(i+1,4) for i in widths),"top")
    assert all(set(a)<=set(b) for layer,next_layer in zip(keep,wider) for a,b in zip(layer,next_layer))
    reduced = reduce(dense,keep)
    features = x
    cols = list(range(x.size(1)))
    with torch.inference_mode():
        for layer,mask in zip(dense.layers,keep):
            branches = []
            for i,(branch,ids) in enumerate(zip((layer.self_branch,layer.neighbor_branch),mask)):
                if not ids:
                    continue
                projected = F.linear(features,branch.projection.weight[ids][:,cols])
                if i:
                    projected = torch.sparse.mm(adj,projected)
                active = (projected+branch.bias[ids]).relu()
                branches.append(F.layer_norm(active,(len(ids),),branch.scale[ids],branch.offset[ids],eps=1e-9))
            features = torch.cat(branches,dim=1)
            cols = mask[0]+[4+i for i in mask[1]]
        expected = F.linear(F.normalize(features,dim=1),dense.classifier.weight[:,cols],dense.classifier_bias)
        actual = reduced(x,adj)
        torch.testing.assert_close(actual,expected,atol=2e-6,rtol=2e-6)
        if widths==(4,4):
            torch.testing.assert_close(actual,dense(x,adj),atol=0,rtol=0)
    path = tmp_path/"model.pt"
    save_model(path,reduced,mask=keep)
    loaded,payload = reload_model(path,torch.device("cpu"))
    assert payload["mask"]==keep and loaded.branch_widths==(widths,widths)
    with torch.inference_mode():
        torch.testing.assert_close(loaded(x,adj),actual,atol=0,rtol=0)


def test_end_to_end(fixture,tmp_path,monkeypatch):
    import runpy

    scripts = Path(__file__).resolve().parents[1]/"scripts"
    monkeypatch.syspath_prepend(str(scripts))
    pytest.importorskip("ogb")
    runner = runpy.run_path(str(scripts/"run_products_series1.py"))
    model,x,adj,y,splits = fixture
    device = torch.device("cpu")
    graph = Graph(x,adj,y,splits,device)
    assert (graph.y[splits["test"]]==-1).all()
    batches = Batches(adj,splits["train"],4,[2,2],101)
    settings = dict(updates=2,evaluate=[0,1,2],learning_rates=[[1,.01]],dropout_seed=101)
    cfg = dict(weight_decay=0.,gradient_clip=5.,warmup=1,repeats=2,finetune=settings,
               width_pairs=[[2,2]],matched_pairs=[[2,2]],random_seeds=[1,2,3,4,5])
    dense = tmp_path/"dense"
    train(model,graph,batches.at,settings,cfg,dense,101)
    model,_ = reload_model(dense/"best.pt",device)
    baseline = dict(validation=graph.evaluate(model,"valid"),timing=graph.timing(model,cfg),
                    parameters=sum(p.numel() for p in model.parameters()),checkpoint_sha256=sha(dense/"best.pt"))
    masks = tmp_path/"masks"
    masks.mkdir()
    rows=runner["masks_path"](cfg,model,graph,baseline,masks)
    assert len(rows)==7
    ft = runner["finetune_path"](cfg,rows,graph,batches,masks,tmp_path/"finetune",False)
    assert len(ft)==7 and len({row["schedule_sha256"] for row in ft})==1
    assert all([r["update"] for r in row["history"]]==[0,1,2] for row in ft)


def test_optimizer_and_dropout_resume(fixture,tmp_path):
    model,x,adj,y,splits = fixture
    device = torch.device("cpu")
    graph = Graph(x,adj,y,splits,device)
    batches = Batches(adj,splits["train"],5,[2,2],101)
    settings = dict(updates=3,evaluate=[0,1,2,3],learning_rates=[[1,.01],[3,.005]])
    cfg = dict(weight_decay=0.,gradient_clip=5.)
    uninterrupted = copy.deepcopy(model)

    def interrupt(step):
        if step==2:
            raise InterruptedError()
        return batches.at(step)

    with pytest.raises(InterruptedError):
        train(copy.deepcopy(model),graph,interrupt,settings,cfg,tmp_path/"resumed",101)
    train(model,graph,batches.at,settings,cfg,tmp_path/"resumed",101)
    train(uninterrupted,graph,batches.at,settings,cfg,tmp_path/"uninterrupted",101)
    assert model.state_dict().keys()==uninterrupted.state_dict().keys()
    for name, actual in model.state_dict().items():
        torch.testing.assert_close(actual,uninterrupted.state_dict()[name],rtol=0,atol=0)
