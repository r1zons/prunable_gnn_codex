"""Verify Experiment 3 and aggregate only the frozen test labels and configurations."""

import argparse
import json
from fractions import Fraction
from pathlib import Path
from statistics import median

import yaml

from msu270_followup_protocol import (
    DENSE, authorized_row, file_hash, key, lock_rows, parse, read, row_id, score_fractions, seeds_for,
)
from run_msu270_followup_test import digest_row
from verify_msu270_followup_cost import emit

STUDY=Path("research/experiments/msu270_test_amortization_20261221")


def aggregate(rows, part):
    scores = [score_fractions(r[part]) for r in rows]
    return (sum(a for a,f in scores)/len(scores),sum(f for a,f in scores)/len(scores))


def analyze(collected, output, allow_incomplete=False):
    cfg = yaml.safe_load(Path("configs/experiments/msu270_test_amortization.yaml").read_text())
    reference = yaml.safe_load(Path(cfg["reference"]).read_text())
    selection = Path(cfg["selection"])
    manifest_sha256 = file_hash(selection)
    manifest = read(selection)
    assert manifest_sha256 == read(STUDY/"INPUTS.json")["selection_sha256"]
    events={r["job"]:r for r in read(collected/"RUNS.json")}
    methods, unique, comparisons = [], [], []
    split_hashes = {}
    coverage = []
    expected_counts = [sum(len(m["methods"]) for m in manifest["models"]),
                       sum(len(set(m["methods"].values())) for m in manifest["models"]),
                       sum(len(lock_rows(m["methods"], reference)) for m in manifest["models"])]
    assert expected_counts == manifest["counts"] == [54, 42, 102]
    for model in manifest["models"]:
        ds, seed = model["dataset"],model["seed"]
        folder=collected/f"test-{ds}"/str(seed)
        assert set(model["rows"]) == set(lock_rows(model["methods"], reference))
        files={p.stem for p in folder.glob("*.json")}
        assert files <= {"validation", *model["rows"]}
        found=files - {"validation"}
        coverage.append(dict(dataset=ds,seed=seed,expected=len(model["rows"]),verified_test_rows=len(found),
                             validation_receipt="validation" in files))
        if not files and allow_incomplete:
            continue
        validation=read(folder/"validation.json")
        data=manifest["datasets"][ds]
        ready=read(collected/f"inputs-{ds}"/"ready.json")
        expected=dict(split_sha256=data["inputs"]["split_sha256"], common_sha256=ready["common_sha256"])
        assert validation["parity"]["verified"] and not validation["parity"]["validation_disagreements"]
        if not allow_incomplete:
            assert found == set(model["rows"])
        matches={}
        for label in model["rows"]:
            gate=authorized_row(model,label,manifest_sha256,validation,expected)
            if label not in found:
                continue
            r=read(folder/f"{label}.json")
            assert r["integrity_sha256"]==digest_row(r)
            assert r["row"]==label and r["validation_sha256"]==file_hash(folder/"validation.json")
            assert r["seed"]==seed and r["dataset"]==ds and r["manifest_sha256"]==manifest_sha256
            assert r["checkpoint_sha256"]==model["sha256"] and r["weights_sha256"]==model["weights"]
            assert r["graphs"]==gate["graphs"]
            event = events[r["job"]]
            assert event["name"] == f"pct-test-{ds}-17011"
            if not allow_incomplete or found == set(model["rows"]):
                assert event["state"] == "COMPLETED" and event["exit_code"] == "0:0"
            assert split_hashes.setdefault(ds,r["test_index_sha256"])==r["test_index_sha256"]
            a,f=score_fractions(r["test"])
            split_counts=data["inputs"].get("counts") or data["inputs"]["split_counts"]
            assert r["test"]["count"]==split_counts["test"]
            matches[label]=dict(**r, validation=validation["rows"][label], archive=gate)
            unique.append(dict(dataset=ds,seed=seed,configuration=gate["point"],edge_seed=gate["edge_seed"],
                               job=r["job"],test_correct=r["test"]["correct"],test_count=r["test"]["count"],
                               test_accuracy_pct=float(100*a),test_macro_f1=float(f),
                               validation_correct=gate["validation"]["correct"],validation_count=gate["validation"]["count"],
                               validation_macro_f1=gate["validation"]["macro_f1"],archived_inference_ms=1000*float(gate["archived_seconds"])))
        if found != set(model["rows"]):
            continue
        dense=matches[row_id(DENSE,None)]
        val_acc,val_f1=aggregate([dense],"validation")
        test_acc,test_f1=aggregate([dense],"test")
        dense_ms=1000*float(dense["archive"]["archived_seconds"])
        by_method={}
        for method, p in model["methods"].items():
            rows=[matches[row_id(parse(p),s)] for s in seeds_for(parse(p),reference)]
            a,f=aggregate(rows,"validation")
            b,g=aggregate(rows,"test")
            val_loss,test_loss=100*(val_acc-a),100*(test_acc-b)
            flows=[100*(test_acc-score_fractions(r["test"])[0]) for r in rows]
            f1s=[score_fractions(r["test"])[1] for r in rows]
            latency=1000*median(float(r["archive"]["archived_seconds"]) for r in rows)
            cutoff=Fraction(reference["tolerance_pp"])
            row=dict(dataset=ds,seed=seed,method=method,configuration=p,source_job=model["source_job"],
                                    job=rows[0]["job"],edge_rows=len(rows),validation_accuracy_pct=float(100*a),
                                    validation_loss_pp=float(val_loss),validation_pass=val_loss<=cutoff,
                                    validation_macro_f1=float(f),delta_validation_macro_f1=float(f-val_f1),
                                    test_accuracy_pct=float(100*b),test_loss_pp=float(test_loss),test_pass=test_loss<=cutoff,
                                    test_macro_f1=float(g),delta_test_macro_f1=float(g-test_f1),
                                    loss_test_minus_validation_pp=float(test_loss-val_loss),
                                    test_seed_loss_min_pp=float(min(flows)),test_seed_loss_max_pp=float(max(flows)),
                                    test_seed_macro_f1_min=float(min(f1s)),test_seed_macro_f1_max=float(max(f1s)),
                                    failed_edge_seeds=sum(x>cutoff for x in flows),archived_inference_ms=latency,
                                    archived_speedup=dense_ms/latency)
            by_method[method]=row
            methods.append(row)
        original=by_method["original"]
        for method,row in by_method.items():
            if method == "original":
                continue
            comparisons.append(dict(dataset=ds,seed=seed,alternative=method,
                                    paired_test_loss_diff_pp=original["test_loss_pp"]-row["test_loss_pp"],
                                    paired_test_macro_f1_diff=original["test_macro_f1"]-row["test_macro_f1"],
                                    archived_original_saved_ms=row["archived_inference_ms"]-original["archived_inference_ms"],
                                    both_pass=original["test_pass"] and row["test_pass"],
                                    original_faster_and_both_pass=original["test_pass"] and row["test_pass"]
                                    and original["archived_inference_ms"]<row["archived_inference_ms"]))
    measured = {(r["dataset"],r["seed"],r["configuration"]) for r in unique}
    assert len({(r["dataset"],r["seed"],r["configuration"],r["edge_seed"]) for r in unique})==len(unique)
    observed = [len(methods), len(measured), len(unique)]
    if not allow_incomplete:
        assert observed == expected_counts
    output.mkdir()
    (output/"test_coverage.json").write_text(json.dumps(dict(expected=expected_counts, observed=observed,
                                                           checkpoints=coverage),indent=2)+"\n")
    emit(output/"test_methods.csv",methods)
    emit(output/"test_unique_rows.csv",unique)
    emit(output/"test_paired.csv",comparisons)
    selected=[]
    for ds in sorted(manifest["datasets"]):
        for method in dict.fromkeys(r["method"] for r in methods):
            group=[r for r in methods if r["dataset"]==ds and r["method"]==method]
            if not group:
                continue
            diffs=[r for r in comparisons if r["dataset"]==ds and r["alternative"]==method]
            selected.append(dict(dataset=ds,method=method,validation_passes=sum(r["validation_pass"] for r in group),
                                 test_passes=sum(r["test_pass"] for r in group),checkpoints=len(group),
                                 test_loss_median_pp=median(r["test_loss_pp"] for r in group),
                                 test_loss_min_pp=min(r["test_loss_pp"] for r in group),
                                 test_loss_max_pp=max(r["test_loss_pp"] for r in group),
                                 original_faster_and_both_pass=sum(r["original_faster_and_both_pass"] for r in diffs)))
    emit(output/"test_summary.csv",selected)
    print(f"VERIFIED {observed} of {expected_counts} planned test aliases/configurations/rows")


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("collected",type=Path)
    cli.add_argument("output",type=Path)
    cli.add_argument("--allow-incomplete",action="store_true")
    analyze(**vars(cli.parse_args()))
