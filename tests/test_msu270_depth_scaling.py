"""Regression and offline protocol checks for the depth experiment."""

import json
from pathlib import Path

import numpy as np
import pytest
import torch
import yaml

from gnn_pruning.experiments.products_isolated_layers import composed_forward, isolated_tail
from gnn_pruning.experiments.products_operator_order import OperatorPath, decompose, factors_for
from gnn_pruning.experiments.products_series import Batches, reload_model, save_model
from gnn_pruning.models import build_model
from gnn_pruning.surgery.zhou import prune_zhou

from msu270_depth_plan import build_plan, predictions, row_seeds
from run_msu270_depth_scaling import GraphStore, identity, standalone_assembly
from verify_msu270_depth_scaling import validate_predictions


ROOT=Path(__file__).resolve().parents[1]


def line_graph(n):
    rows=torch.arange(n-1)
    return torch.sparse_coo_tensor(torch.stack((rows,rows+1)),torch.ones(n-1),(n,n)).coalesce()


@pytest.mark.parametrize("depth",[2,3,4])
def test_model_keys_roundtrip_parity_and_depth(depth,tmp_path):
    torch.manual_seed(101)
    model=build_model("graphsage_zhou", in_channels=8, hidden_channels=8,
                      out_channels=3, num_layers=depth, dropout=.3).eval()
    x=torch.randn(7,8)
    adj=line_graph(7)
    assert model.export_architecture_config()==dict(name="graphsage_zhou",in_channels=8,
                    hidden_channels=8,out_channels=3,num_layers=depth,dropout=.3)
    branch={"projection.weight","bias","offset","scale"}
    expected={"classifier.weight","classifier_bias"} | {
        f"layers.{i}.{b}.{k}" for i in range(depth) for b in ("self_branch","neighbor_branch") for k in branch}
    assert set(model.state_dict())==expected
    save_model(tmp_path/"dense.pt",model)
    restored,_=reload_model(tmp_path/"dense.pt","cpu")
    assert set(restored.state_dict())==expected
    other=line_graph(7).transpose(0,1).coalesce()
    factors=factors_for(decompose(model),[3]*depth,x.device,x.dtype)
    path=OperatorPath(restored,["HWA"]*depth,[None,*factors[1:]]).eval()
    inputs=(adj,)+(other,)*(depth-1)
    with torch.inference_mode():
        direct=path(x,inputs)
        stitched=composed_forward(path,x,inputs)
        torch.testing.assert_close(direct,stitched,atol=5e-5,rtol=1e-4)
        torch.testing.assert_close(model(x,adj),restored(x,adj),atol=0,rtol=0)
        embedding=torch.randn(7,16)
        raw=embedding.clone()
        _=isolated_tail(model,embedding.clone())
        torch.testing.assert_close(embedding,raw,atol=0,rtol=0)
        with pytest.raises(ValueError):
            path(x,inputs[:-1])
    with pytest.raises(ValueError):
        OperatorPath(model,["HWA"]*(depth-1))
    with pytest.raises(ValueError):
        factors_for(decompose(model),[3]*(depth-1),x.device,x.dtype)
    with pytest.raises(ValueError):
        OperatorPath(model,["HWA"]*depth,factors[:-1])
    trimmed=prune_zhou(model,depth-2,[0,3,9,10])
    assert trimmed.layers[-1].self_branch.projection.in_features==4
    save_model(tmp_path/"trimmed.pt",trimmed)
    recovered,_=reload_model(tmp_path/"trimmed.pt","cpu")
    assert recovered.branch_widths==trimmed.branch_widths


def test_sampler_preserves_old_two_hops_and_expands_deep_chain_once():
    adj=line_graph(6)
    for depth in (2,3,4):
        nodes,ij,vals,roots=Batches(adj,[0],1,[1]*depth,101).at(5)
        np.testing.assert_array_equal(nodes,np.arange(depth+1))
        np.testing.assert_array_equal(ij,np.stack((np.arange(depth),np.arange(1,depth+1))))
        np.testing.assert_array_equal(vals,np.ones(depth))
        np.testing.assert_array_equal(roots,[0])
    rows=torch.tensor([0,0,1,1,2,2,3,3,4,4])
    cols=torch.tensor([1,4,0,2,0,3,2,4,0,1])
    test=torch.sparse_coo_tensor(torch.stack((rows,cols)),torch.full((10,),.5),(5,5)).coalesce()
    sampler=Batches(test,[0,1,3],2,[3,2],101)
    for update in (1,5,50):
        rng=np.random.default_rng(np.random.SeedSequence([101,update]))
        roots=np.sort(rng.choice(sampler.train,2,replace=False))
        def old_sample(active,fanout):
            return sampler.neighbors[sampler.starts[active,None]+rng.integers(
                sampler.counts[active,None],size=(len(active),fanout))].ravel()
        first=old_sample(roots,3)
        context=np.setdiff1d(first,roots)
        second=old_sample(context,2)
        source=np.r_[first,second]
        destinations=np.r_[np.repeat(roots,3),np.repeat(context,2)]
        nodes,ij,vals,local_roots=sampler.at(update)
        np.testing.assert_array_equal(nodes,np.unique(np.r_[roots,source]))
        np.testing.assert_array_equal(nodes[ij],np.stack((destinations,source)))
        np.testing.assert_array_equal(vals,np.r_[np.full(len(first),1/3,np.float32),
                                              np.full(len(second),.5,np.float32)])
        np.testing.assert_array_equal(nodes[local_roots],roots)


def frozen_design():
    cfg=yaml.safe_load((ROOT/"configs/experiments/msu270_depth_scaling.yaml").read_text())
    plan=json.loads((ROOT/"research/experiments/msu270_depth_scaling_20261214/PLAN.json").read_text())
    bridge=json.loads((ROOT/cfg["bridge_plan"]).read_text())["controls"]
    return cfg,plan,bridge


@pytest.mark.parametrize("depth,n,seed_n",[ (2,256,736),(3,4096,12160),(4,65536,196096)])
def test_plan_and_seed_arithmetic(depth,n,seed_n):
    cfg,frozen,bridge=frozen_design()
    plan=build_plan(cfg,depth,bridge)
    assert json.loads(json.dumps(plan))==frozen[str(depth)]
    assert len(set(plan["controls"]))==cfg["depths"][depth]["controls"]
    assert all(sum(s!=0 for s in c)>=2 for c in plan["controls"])
    if depth>2:
        assert not set(plan["controls"]) & set(plan["diagnostics"])
    totals={}
    for row in plan["acquisition"]:
        l,s,k=(row[x] for x in ("layer","state","seed"))
        totals[l,s,k]=20+l+s+(k or 0)/100
    full={k:v+2 for k,v in totals.items() if k[1]}
    if depth==4:
        # Count the complete space without constructing large files in the smoke test.
        from itertools import product
        assert sum(len(row_seeds(c,plan["states"],plan["seeds"])) for c in product(range(16),repeat=depth))==seed_n
    else:
        raw,aggregate=predictions(plan,totals,full,dense=100,tail=10)
        assert len(raw)==seed_n and len(aggregate)==n and aggregate[0]["delta"]==100
        mixed=(1,3)+(0,)*(depth-2)
        related=[r for r in raw if r["config"]==mixed]
        assert [r["seed"] for r in related]==[101,202,303]
        for r in related:
            k=r["seed"]
            assert r["delta"]==pytest.approx(100+(totals[0,1,k]-20)+(totals[1,3,k]-21))


def test_independent_freeze_replay_and_graph_cache(tmp_path,monkeypatch):
    cfg,frozen,_=frozen_design()
    plan=frozen["2"]
    table={(r["layer"],r["state"],r["seed"]):15+r["state"] for r in plan["acquisition"]}
    full={k:v+2 for k,v in table.items() if k[1]}
    raw,combined,assembly=standalone_assembly(plan,table,full,100,12)
    from msu270_depth_plan import write_json
    from verify_msu270_depth_scaling import sha
    write_json(tmp_path/"predictions-seed.json",raw)
    write_json(tmp_path/"predictions.json",combined)
    write_json(tmp_path/"FROZEN.json",dict(seed_sha256=sha(tmp_path/"predictions-seed.json"),
                 aggregated_sha256=sha(tmp_path/"predictions.json"),assembly_seconds=assembly))
    rerun,_=validate_predictions(tmp_path,plan,table,full,100,12)
    assert len(rerun)==256
    assert rerun[0,0]["delta"]==100
    monkeypatch.setattr(torch.cuda,"synchronize",lambda device:None)
    store=GraphStore(line_graph(5),torch.device("cpu"),tmp_path/"graphs",0,None)
    matrix=store.resident(0,4,101,"acquisition",cache=True)
    again=store.resident(0,4,101,"control",cache=True)
    assert not store.gpu
    assert identity(matrix)==identity(again)
    assert store.events[-1]["read_seconds"]>0


def test_slurm_evidence_requires_sequential_matching_jobs(tmp_path):
    import json
    from hashlib import sha256
    from verify_msu270_depth_scaling import slurm_sessions

    source = tmp_path / "source.sha256"
    source.write_text("source manifest\n")
    sessions = []
    rows = ["JobIDRaw|State|ExitCode|AllocTRES|NodeList|Submit|Start|End|ElapsedRaw"]
    for depth in (2, 3, 4):
        job = str(100 + depth)
        folder = tmp_path / f"L{depth}"
        folder.mkdir()
        (folder / "environment.json").write_text(json.dumps({
            "job": job, "host": "cn13.internal", "gpu_uuid": "GPU-example",
            "source_sha256": sha256(source.read_bytes()).hexdigest(),
        }))
        sessions.append(folder)
        hour = depth + 6
        rows.append(f"{job}|COMPLETED|0:0|cpu=8,gres/gpu=1,node=1|cn13|2026-12-14T08:00:00|"
                    f"2026-12-14T{hour:02d}:00:00|2026-12-14T{hour:02d}:01:00|60")
    accounting = tmp_path / "sacct.psv"
    accounting.write_text("\n".join(rows) + "\n")
    assert [row["job"] for row in slurm_sessions(accounting, sessions, source)] == ["102", "103", "104"]
    rows[-1] = rows[-1].replace("T10:00:00", "T09:00:30")
    accounting.write_text("\n".join(rows) + "\n")
    with pytest.raises(ValueError, match="overlapping"):
        slurm_sessions(accounting, sessions, source)
