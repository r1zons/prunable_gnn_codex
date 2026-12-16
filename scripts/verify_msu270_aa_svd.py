"""Verify frozen AA-SVD moments, factors, paired predictions and timing evidence."""

import argparse
import csv
from collections import defaultdict
import json
import math
from pathlib import Path
import statistics as stat

import torch

from gnn_pruning.config import load_yaml
from gnn_pruning.experiments.flickr_dense import sha
from gnn_pruning.experiments.products_aa_svd import squared_residual
from msu270_aa_svd_plan import schedule

CFG=Path("configs/experiments/msu270_aa_svd.yaml")
PLAN=Path("research/experiments/msu270_aa_svd_20261216/PLAN.json")
DENSE=("exact","exact","all","all")


def read(path):
    return json.loads(path.read_text())


def group_key(config,seed,arm):
    return tuple(config),seed,arm


def timing(row,warm,repeats):
    samples=row["seconds"]
    assert len(samples)==repeats and len(row["warmup_seconds"])==warm
    assert all(v>0 and math.isfinite(v) for v in [*samples,*row["warmup_seconds"]])
    for name,value in (("median",stat.median(samples)),("mean",stat.mean(samples)),("stdev",stat.stdev(samples))):
        assert math.isclose(value,row[name+"_seconds"],abs_tol=1e-12)
    assert 0<row["peak_allocated_bytes"]<=row["peak_reserved_bytes"]
    return 1000*row["median_seconds"]


def check_pilot(root,cfg):
    """Match the bounded gate to its frozen inputs and precision policy."""
    ref=load_yaml(cfg["reference_config"])
    expected=load_yaml(ref["rank_cap_config"])["products"]
    result=read(root/"PILOT.json")
    done=read(root/"completed.json")
    assert done["pilot_sha256"]==sha(root/"PILOT.json")
    assert done["weight_sha256"]==expected["weights"]
    assert [r["validation"]["correct"] for r in result["controls"]]==[
        expected["correct"],cfg["pilot_full_correct"],cfg["pilot_finite_correct"]]
    parity=result["parity"]
    assert result["controls"][0]["mask_equal"] and parity["approved"]
    assert parity["operational_fp32"]["verified"] and parity["wide_vs_narrow_fp64"]["verified"]
    assert parity["wide_vs_narrow_fp64"]["all_disagreements"]==0
    for label in ("wide_vs_narrow_fp32","narrow_fp32_vs_wide_fp64"):
        assert parity[label]["validation_out_of_tolerance"]==0
        assert parity[label]["validation_disagreements"]==0 and parity[label]["disagreements_beyond_error_bound"]==0
    return result,done


def check_factors(root,cfg,weights=None):
    """Reconstruct the theoretical objective using the saved FP64 moments."""
    factors={}
    for path in sorted((root/"factors").glob("*.json")):
        row=read(path)
        artifact=path.with_suffix(".pt")
        assert sha(artifact)==row["factor_sha256"]
        pair=torch.load(artifact,map_location="cpu",weights_only=True)
        a,b=pair["left"],pair["right"]
        assert a.size(1)==b.size(0)==row["rank"] and b.size(1)==128
        assert a.size(0)==(100 if row["layer"]==1 else 256)
        assert a.dtype==b.dtype==torch.float32 and a.is_contiguous() and b.is_contiguous()
        assert bool(torch.isfinite(a).all() and torch.isfinite(b).all())
        assert row["factor_bytes"]==4*(a.numel()+b.numel())
        if row["moment_sha256"] is not None:
            moment=root/"moments"/artifact.name
            assert sha(moment)==row["moment_sha256"]
            data=torch.load(moment,map_location="cpu",weights_only=True)
            gram,cross,weight=data["gram"],data["cross"],data["weight"]
            if weights is not None:
                assert torch.equal(weight,weights[row["layer"]-1])
            if row["method"]=="A":
                vals,vectors=torch.linalg.eigh(gram)
                keep=vals>max(0.,cfg["cutoff"]*vals[-1].item())
                whitened=(vectors[:,keep]/vals[keep].sqrt()).T@cross
                optimum=data["energy"]-float(torch.linalg.svdvals(whitened)[:row["rank"]].square().sum())
                calculated=squared_residual(gram,cross,data["energy"],(a,b))
                scale=max(1.,data["energy"])
                assert abs(calculated-optimum)<=scale*1e-6
                assert abs(row["training_residual_ss"]-optimum)<=scale*1e-8
                assert row["input_rank"]==int(keep.sum())
                assert optimum <= min(row["matched_residual_ss"].values())+scale*1e-8
            else:
                cov=weight.T@gram@weight
                basis=pair["right"].double()
                optimum=torch.linalg.eigvalsh(cov)[-row["rank"]:].sum()
                retained=(basis@cov@basis.T).trace()
                assert math.isclose(float(retained),float(optimum),rel_tol=1e-6,abs_tol=1e-8)
                torch.testing.assert_close(pair["left"].double(),weight@basis.T,rtol=1e-5,atol=1e-7)
        elif weights is not None:
            assert row["method"]=="S"
            u,s,vh=torch.linalg.svd(weights[row["layer"]-1],full_matrices=False)
            rank=row["rank"]
            # Compare the deployed FP32 factors after independently reproducing storage rounding.
            left=(u[:,:rank]*s[:rank]).float().double()
            right=vh[:rank].float().double()
            torch.testing.assert_close(a.double()@b.double(),left@right,
                                       rtol=2e-6,atol=2e-8)
        factors[path.stem]=row
    train_pins={row["train_ids_sha256"] for row in factors.values()}
    assert len(train_pins)==1 and len(next(iter(train_pins)))==64
    return factors


def quality(row,pred,truth):
    assert pred.shape==truth.shape==(39323,) and 0<=int(pred.min())<=int(pred.max())<47
    confusion=torch.bincount((47*truth+pred),minlength=47**2).reshape(47,47)
    assert confusion.tolist()==row["confusion"]
    assert int(confusion.trace())==row["correct"] and row["count"]==len(truth)
    support=confusion.sum(0)+confusion.sum(1)
    f1=(2*confusion.diag().double()/support.clamp_min(1))[support>0].mean().item()
    assert math.isclose(row["accuracy"],row["correct"]/len(truth),abs_tol=1e-12)
    assert math.isclose(f1,row["macro_f1"],abs_tol=1e-12)


def record(root,cfg,plan,factors):
    verified={}
    truth=torch.load(root/"validation-labels.pt",map_location="cpu",weights_only=True).long()
    expected={group_key(r["config"],r["seed"],arm) for r in plan["groups"] for arm in r["arms"]}
    expected.add(group_key(DENSE,None,"Dense"))
    identities=read(root/"completed.json")["graph_identities"]
    archive=read(Path(cfg["bridge_matrices"]))
    assert all(archive[key]==v for key,v in identities.items())
    for path in sorted((root/"rows").glob("*.json")):
        row=read(path)
        cond,seed,arm=row["config"],row["seed"],row["arm"]
        group=group_key(cond,seed,arm)
        assert group in expected and group not in verified
        p=root/"predictions"/f"{path.stem}.pt"
        assert sha(p)==row["prediction_sha256"]
        pred=torch.load(p,map_location="cpu",weights_only=True).long()
        quality(row["validation"],pred,truth)
        row["ms"]=timing(row["timing"],cfg["warmup"],cfg["repeats"])
        if arm!="Dense":
            graphs=["all" if cap=="all" else f"{i+1}-{cap}-{seed}" for i,cap in enumerate(cond[2:])]
            assert row["graph_sha256"]==[identities[g]["sha256"] for g in graphs]
            assert row["graph_edges"]==[identities[g]["edges"] for g in graphs]
            for i,(tag,g) in enumerate(zip(row["factors"],graphs)):
                fact=factors[tag]
                assert (fact["layer"],fact["rank"],fact["method"])==(i+1,cond[i],arm[i])
                if arm[i] in ("A","C"):
                    assert fact["graph"]==g and fact["graph_sha256"]==identities[g]["sha256"]
                    assert fact["upstream"]==(None if i==0 else dict(
                        factor=row["factors"][0],graph=graphs[0],graph_sha256=identities[graphs[0]]["sha256"]))
            for recon in row["reconstruction"]:
                for split,count in (("train",196615),("valid",39323)):
                    for stage in ("pre","post"):
                        raw=recon[split][stage]
                        assert raw["count"]==count and all(math.isfinite(raw[k]) and raw[k]>=0
                                  for k in ("residual_ss","teacher_ss")) and raw["teacher_ss"]>0
        verified[group]=row,pred
    assert set(verified)==expected and len(verified)==105
    dense=verified[DENSE,None,"Dense"][0]["validation"]
    assert dense["correct"]==36193
    for (cond,seed,arm),(row,pred) in verified.items():
        if arm!="Dense":
            before=verified[cond,seed,"SS"][1].eq(truth)
            after=pred.eq(truth)
            assert row["corrected"]==int((after&~before).sum()) and row["broken"]==int((before&~after).sum())
    return verified


def aggregate(rows):
    groups=defaultdict(list)
    by_seed=[]
    dense=rows[DENSE,None,"Dense"][0]
    for (cond,seed,arm),(row,_) in rows.items():
        q=row["validation"]
        rec=dict(config="-".join(map(str,cond)),arm=arm,seed=seed,correct=q["correct"],
                 loss_pp=100*(dense["validation"]["correct"]-q["correct"])/q["count"],
                 validation_pct=100*q["accuracy"],macro_f1=q["macro_f1"],ms=row["ms"],
                 timing_mean_ms=row["timing"]["mean_seconds"]*1000,
                 timing_sd_ms=row["timing"]["stdev_seconds"]*1000,
                 allocated_bytes=row["timing"]["peak_allocated_bytes"],reserved_bytes=row["timing"]["peak_reserved_bytes"],
                 corrected=row.get("corrected",0),broken=row.get("broken",0),fit_and_diagnostics_s=row.get("preparation_seconds",0))
        for layer in (1,2):
            for split in ("train","valid"):
                for stage in ("pre","post"):
                    label=f"L{layer}_{split}_{stage}"
                    raw=row.get("reconstruction",[None,None])[layer-1]
                    rec[label]=math.sqrt(raw[split][stage]["residual_ss"]/raw[split][stage]["teacher_ss"]) if raw else None
        by_seed.append(rec)
        groups[cond,arm].append(rec)
    summary=[]
    for (condition,arm),runs in sorted(groups.items(),key=lambda entry:str(entry[0])):
        mean=lambda k:stat.mean(r[k] for r in runs)
        total_loss=len(runs)*dense["validation"]["correct"]-sum(r["correct"] for r in runs)
        ms=stat.median(r["ms"] for r in runs)
        summary.append(dict(config=runs[0]["config"],arm=arm,n=len(runs),loss_pp=mean("loss_pp"),
            min_loss_pp=min(r["loss_pp"] for r in runs),max_loss_pp=max(r["loss_pp"] for r in runs),
            validation_pct=mean("validation_pct"),macro_f1=mean("macro_f1"),ms=ms,speedup=dense["ms"]/ms,
            allowed=200*total_loss<=39323*len(runs),
            seeds_allowed=sum(200*(dense["validation"]["correct"]-r["correct"])<=39323 for r in runs),
            corrected=mean("corrected"),broken=mean("broken"),
            **{k:mean(k) if arm!="Dense" else None for k in runs[0] if k.startswith("L")}))
    return by_seed,summary


def check_pairs(root,cfg,plan):
    rows=[]
    for pair in plan["paired"]:
        for seed in cfg["edge_seeds"]:
            raw=read(root/"pairs"/f"{pair['name']}-{seed}.json")
            assert all(raw[k]==v for k,v in pair.items()) and raw["seed"]==seed
            assert all(order==(["0","1"] if idx%2==0 else ["1","0"]) for idx,order in enumerate(raw["orders"]))
            left,right=(raw["timing"][name] for name in ("0","1"))
            a,b=(timing(r,cfg["warmup"],cfg["paired_repeats"]) for r in (left,right))
            deltas=[1000*(a-b) for a,b in zip(left["seconds"],right["seconds"])]
            rows.append(dict(pair=pair["name"],seed=seed,aa_ms=a,reference_ms=b,delta_ms=stat.median(deltas),
                             change_pct=100*(a/b-1),practically_close=abs(a/b-1)<=cfg["close_fraction"]))
    return rows


def write_csv(path,rows):
    with path.open("x",newline="") as stream:
        writer=csv.DictWriter(stream,fieldnames=list(rows[0]),lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def contrasts(summary,cfg):
    lookup={(row["config"],row["arm"]):row for row in summary}
    results=[]
    for cond in cfg["configurations"]:
        label="-".join(map(str,cond))
        for test,reference in (("AA","SS"),("AA","CC"),("AS","CS"),("AA","AC"),("SA","SS")):
            if (label,test) in lookup and (label,reference) in lookup:
                a,b=(lookup[label,arm] for arm in (test,reference))
                results.append(dict(config=label,contrast=f"{test}-{reference}",
                    accuracy_gain_pp=a["validation_pct"]-b["validation_pct"],
                    macro_f1_gain=a["macro_f1"]-b["macro_f1"],change_ms=a["ms"]-b["ms"],
                    L1_valid_pre_delta=a["L1_valid_pre"]-b["L1_valid_pre"],
                    L2_valid_pre_delta=a["L2_valid_pre"]-b["L2_valid_pre"]))
    return results


def plot(summary,output):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig,ax=plt.subplots(figsize=(8,5))
    palettes={"SS":"#ac512c","FF":"#7d80aa","CC":"#31a1a0","AA":"#0b5b4e"}
    for method, color in palettes.items():
        data=[r for r in summary if r["arm"]==method]
        ax.scatter([r["ms"] for r in data],[r["validation_pct"] for r in data],s=36,color=color,label=method)
    dense=next(r for r in summary if r["arm"]=="Dense")
    ax.axhline(dense["validation_pct"]-.5,ls="--",color="#666",label="Допуск 0,50 п.п.")
    for case in {r["config"] for r in summary if r["arm"]=="AA"}:
        ss,aa=[next(r for r in summary if r["config"]==case and r["arm"]==method) for method in ("SS","AA")]
        ax.annotate("",xy=(aa["ms"],aa["validation_pct"]),xytext=(ss["ms"],ss["validation_pct"]),
                    arrowprops=dict(arrowstyle="->",color="#53665e",alpha=.7))
    for label,method,text,offset in (
        ("64-16-4-64","AA","Основной AA · 64/16, 4/64",(22,-14)),
        ("64-16-16-64","SS","Быстрейший допустимый SS",(16,16)),
    ):
        row=next(r for r in summary if r["config"]==label and r["arm"]==method)
        ax.annotate(text,(row["ms"],row["validation_pct"]),xytext=offset,
                    textcoords="offset points",fontsize=8,
                    arrowprops=dict(arrowstyle="-",color="#666",lw=.8))
    ax.set(xlabel="Полный проход, мс",ylabel="Validation accuracy, %",title="Products · контроль SS → AA")
    ax.grid(alpha=.22)
    ax.legend(ncol=3,frameon=False)
    fig.tight_layout()
    fig.savefig(output,dpi=180)


def standalone_costs(rows,facts,graphs,events,setup):
    """Reconstruct preparation of each deployed row without instrumentation or cache credits."""
    graph_times={}
    for event in graphs:
        graph_times.setdefault(event["key"],event["build_seconds"]+event["transfer_seconds"])
    compact={}
    for event in events:
        if event["kind"]=="destination_matrix":
            compact.setdefault(event["graph"],event["construction_seconds"]+event["transfer_seconds"])
    teacher={name:sum(row["seconds"] for row in events if row["kind"]==name)
             for name in ("teacher_collection","teacher_gram","weight_svd")}
    prefix={}
    for (condition,seed,arm),(row,_) in rows.items():
        if arm!="Dense":
            key=condition,seed,row["factors"][0]
            prefix[key]=max(prefix.get(key,0.),row["capture_seconds"])
    results=[]
    for (cond,seed,arm),(row,_) in rows.items():
        if arm=="Dense":
            continue
        keys=["all" if cap=="all" else f"{i+1}-{cap}-{seed}" for i,cap in enumerate(cond[2:])]
        shared=setup+sum(graph_times[key] for key in set(keys)|{"all"})
        needs_teacher=any(method in ("F","A") for method in arm)
        compact_keys={key for key,method in zip(keys,arm) if method in ("A","C")}
        if needs_teacher:
            compact_keys.add("all")
        prepare_rows=sum(compact[key] for key in compact_keys)
        teacher_seconds=teacher["teacher_collection"]*needs_teacher+teacher["teacher_gram"]*("F" in arm)
        weight_svd=teacher["weight_svd"]*("S" in arm)
        active=sum(facts[tag][part+"_seconds"] for tag in row["factors"]
                   for part in ("moments","solver","factor_conversion"))
        capture=prefix[cond,seed,row["factors"][0]] if arm[1] in ("A","C") else 0.
        results.append(dict(config="-".join(map(str,cond)),arm=arm,seed=seed,
            input_and_full_graph_s=shared,compact_rows_s=prepare_rows,teacher_s=teacher_seconds,
            svd_s=weight_svd,factor_s=active,capture_s=capture,
            estimated_preparation_s=shared+prepare_rows+teacher_seconds+weight_svd+active+capture))
    return results


def verify(pilot,root,out,checkpoint=None):
    cfg=load_yaml(CFG)
    plan=read(PLAN)
    assert json.loads(json.dumps(schedule(cfg)))==plan
    _,gate=check_pilot(pilot,cfg)
    complete=read(root/"completed.json")
    assert complete["rows"]==105 and complete["pilot_id"]==gate["environment"]["job"]
    assert complete["weight_sha256"]==gate["weight_sha256"]
    assert complete["environment"]["source_sha256"]==gate["environment"]["source_sha256"]
    env=read(root/"environment.json")
    assert env["plan_sha256"]==sha(PLAN) and env["config_sha256"]==sha(CFG)
    weights=None
    if checkpoint is not None:
        from gnn_pruning.experiments.flickr_dense import tensors_hash
        ref=load_yaml(cfg["reference_config"])
        expected=load_yaml(ref["rank_cap_config"])["products"]
        assert sha(checkpoint)==expected["checkpoint"]
        state=torch.load(checkpoint,map_location="cpu",weights_only=True)["state"]
        assert tensors_hash(state)==expected["weights"]
        weights=[state[f"layers.{layer}.neighbor_branch.projection.weight"].T.double() for layer in (0,1)]
    facts=check_factors(root,cfg,weights)
    rows=record(root,cfg,plan,facts)
    detail,summary=aggregate(rows)
    pairs=check_pairs(root,cfg,plan)
    drift=timing(read(root/"dense-end.json"),cfg["warmup"],cfg["repeats"])
    out.mkdir()
    for name,table in (("runs",detail),("summary",summary),("paired",pairs),
                       ("contrasts",contrasts(summary,cfg))):
        write_csv(out/f"{name}.csv",table)
    write_csv(out/"factor-costs.csv",[
        dict(factor=tag,layer=row["layer"],method=row["method"],rank=row["rank"],solver=row["solver"],
             input_rank=row.get("input_rank"),condition=row.get("gram_condition"),
             reuse_count=sum(r.get("factors",[]).count(tag) for r,_ in rows.values()),
             moments_s=row["moments_seconds"],solver_s=row["solver_seconds"],
             conversion_s=row["factor_conversion_seconds"],factor_bytes=row["factor_bytes"])
        for tag,row in sorted(facts.items())
    ])
    graph_events=read(root/"graph-events.json")
    calibration=read(root/"calibration-events.json")
    write_csv(out/"standalone-prep.csv",standalone_costs(rows,facts,graph_events,calibration,
                                                       complete["input_setup_seconds"]))
    write_csv(out/"setup-costs.csv",[
        dict(component=label,seconds=seconds) for label,seconds in [
            ("input_setup",complete["input_setup_seconds"]),
            *[(f"full_graph_{part}",sum(r[part+"_seconds"] for r in graph_events))
              for part in ("build","read","hash","store","transfer")],
            *[(f"{stage}",sum(r["seconds"] for r in calibration if r["kind"]==stage))
              for stage in ("weight_svd","teacher_collection","teacher_gram","write_factor")],
            *[(f"factor_{part}",sum(r[part+"_seconds"] for r in facts.values()))
              for part in ("moments","solver","factor_conversion")],
            *[(f"compact_graph_{part}",sum(r[part+"_seconds"] for r in calibration if r["kind"]=="destination_matrix"))
              for part in ("construction","transfer")],
            *[(part,sum(r.get(part+"_seconds",0.) for r,_ in rows.values()))
              for part in ("capture","diagnostics","score")],
        ]
    ])
    (out/"verification.json").write_text(json.dumps(dict(rows=len(rows),factor_files=len(facts),
       anchored_fallbacks=sum(row["method"]=="A" and row["solver"]!="cholesky" for row in facts.values()),
       dense_end_ms=drift,input_setup_seconds=complete["input_setup_seconds"],wall_seconds=complete["wall_seconds"],
       factor_weights_checked_against_checkpoint=checkpoint is not None),indent=2)+"\n")
    plot(summary,out/"quality_latency.png")


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    for name in ("pilot","production","output"):
        parser.add_argument(name,type=Path)
    parser.add_argument("--checkpoint",type=Path)
    args=parser.parse_args()
    verify(args.pilot,args.production,args.output,args.checkpoint)
