"""Verify collected Products series artifacts and freeze the test checkpoint list."""

import argparse
from collections import Counter
import json
import math
from pathlib import Path
import random
import statistics

import torch

from gnn_pruning.experiments.flickr_dense import sha, tensors_hash, write


def read(path):
    return json.loads(path.read_text())


def check_timing(row):
    times = row["seconds"]
    assert len(times)==5 and all(math.isfinite(t) and t>0 for t in times)
    assert row["median_seconds"]==statistics.median(times)
    assert math.isclose(row["stdev_seconds"],statistics.stdev(times),rel_tol=1e-12)
    assert row["peak_allocated_bytes"]>0


def check_history(path, settings, history):
    updates = [r["update"] for r in history]
    assert updates==settings["evaluate"]
    assert all(math.isfinite(r["train_loss"]) for r in history[1:])
    chosen = dict(best=max(history,key=lambda r:r["validation"]["accuracy"]),endpoint=history[-1])
    for name,row in chosen.items():
        state = torch.load(path/(name+".pt"),map_location="cpu",weights_only=True)
        assert state["update"]==row["update"] and state["validation"]==row["validation"]
    assert read(path/"history.json")==history and (path/"resume.pt").is_file()
    return chosen


def check_masks(root,dense,cfg):
    folder = root/"masks"
    rows = read(folder/"rows.json")
    rankings = read(folder/"ranks.json")
    state = torch.load(root/"dense/best.pt",map_location="cpu",weights_only=True)["state"]
    for layer in range(2):
        for i,branch in enumerate(("self_branch","neighbor_branch")):
            w = state[f"layers.{layer}.{branch}.projection.weight"].double()
            lengths = w.norm(dim=1).tolist()
            assert rankings[layer][i]==sorted(range(128),key=lambda k:(-lengths[k],k))
    assert len({r["id"] for r in rows})==len(rows)==50
    assert Counter(r["strategy"] for r in rows)=={"top":14,"bottom":6,"random":30}
    for row in rows:
        check_timing(row["timing"])
        assert row["widths"] in cfg["width_pairs"]
        if row["strategy"]!="top":
            assert row["widths"] in cfg["matched_pairs"]
        expected_seed = set(cfg["random_seeds"]) if row["strategy"]=="random" else {None}
        assert row["seed"] in expected_seed
        rng = random.Random(row["seed"])
        previous = list(range(100))
        checkpoint = folder/row["id"]/"initial.pt"
        payload = torch.load(checkpoint,map_location="cpu",weights_only=True)
        assert sha(checkpoint)==row["checkpoint_sha256"] and payload["dense_sha256"]==dense["checkpoint_sha256"]
        assert payload["kept_indices"]==row["kept_indices"]
        for layer in range(2):
            for i,(branch,width) in enumerate(zip(("self_branch","neighbor_branch"),row["widths"])):
                rank = rankings[layer][i]
                pattern = {"top":rank[:width],"bottom":rank[len(rank)-width:]}
                keep = sorted(rng.sample(range(len(rank)),width) if row["strategy"]=="random" else pattern[row["strategy"]])
                assert keep==row["kept_indices"][layer][i]
                prefix = f"layers.{layer}.{branch}."
                for term in ("projection.weight","bias","offset","scale"):
                    matrix = state[prefix+term][keep]
                    if term=="projection.weight":
                        matrix = matrix[:,previous]
                    torch.testing.assert_close(payload["state"][prefix+term],matrix,rtol=0,atol=0)
            self_ids,other = row["kept_indices"][layer]
            previous = self_ids + [128+i for i in other]
        torch.testing.assert_close(payload["state"]["classifier.weight"],state["classifier.weight"][:,previous],rtol=0,atol=0)
        torch.testing.assert_close(payload["state"]["classifier_bias"],state["classifier_bias"],rtol=0,atol=0)
        size = sum(row["widths"])
        assert row["parameters"]==size*(153+size)+47
        assert row["speedup"]==dense["timing"]["median_seconds"]/row["timing"]["median_seconds"]
    return rows


def check_traces(root,base,cfg,masks,selection):
    rows = read(root/base/"rows.json")
    for row in rows:
        start = masks[row["id"]]
        path = root/base/row["id"]
        assert row["initial_sha256"]==start["checkpoint_sha256"]
        assert row["history"][0]["validation"]==start["validation"]
        chosen = check_history(path,cfg["finetune"],row["history"])
        for role,record in row["endpoints"].items():
            assert record["update"]==chosen[role]["update"]
            assert record["validation"]==chosen[role]["validation"]
            assert record["checkpoint_sha256"]==sha(path/(role+".pt"))
            selection.append(dict(id=row["id"],role=role,path=f"{base}/{row['id']}/{role}.pt",
                                  sha256=record["checkpoint_sha256"],update=record["update"]))
    return rows


def check_phase(root, phase, dense):
    protocol = read(root/phase/"protocol.json")
    complete = read(root/phase/"completed.json")
    assert complete["status"]=="PASS" and complete["job"]==protocol["job"]
    assert complete["protocol_sha256"]==sha(root/phase/"protocol.json")
    for key in ("source_sha256","config","host","gpu","torch","cuda","numpy","split_sha256","split_counts","nodes",
                "edge_count","adjacency_nnz","cache_bytes","cache_mtime_ns"):
        assert protocol[key] == dense[key]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("artifact",type=Path)
    parser.add_argument("--through",choices=("dense","masks","finetune","test"),required=True)
    parser.add_argument("--freeze",type=Path)
    args = parser.parse_args()
    root = args.artifact
    dense = read(root/"dense/result.json")
    protocol = dense["protocol"]
    cfg = protocol["config"]
    assert protocol["split_counts"]==dict(train=196615,valid=39323,test=2213091)
    assert protocol["nodes"]==2449029 and protocol["adjacency_nnz"]==123718152
    assert protocol["host"].startswith("polus-c4-ib") and "P100" in protocol["gpu"]
    assert dense["validation"]["accuracy"]>=max(.50,dense["majority_validation_accuracy"]+.15)
    assert dense["checkpoint_sha256"]==sha(root/"dense/best.pt")
    check_phase(root,"dense",protocol)
    check_timing(dense["timing"])
    best = check_history(root/"dense",cfg["dense"],dense["history"])["best"]
    assert best["update"]==dense["best_update"] and best["validation"]==dense["validation"]
    payload = torch.load(root/"dense/best.pt",map_location="cpu",weights_only=True)
    assert payload["architecture"]["hidden_channels"]==128 and "branch_widths" not in payload["architecture"]
    assert tensors_hash(payload["state"])==dense["tensor_sha256"] and dense["parameters"]==104751
    print("dense PASS",dense["validation"],dense["best_update"],dense["timing"]["median_seconds"])
    if args.through=="dense":
        return
    masks = check_masks(root,dense,cfg)
    indexed = {r["id"]:r for r in masks}
    check_phase(root,"masks",protocol)
    selection = [dict(id="dense",role="best",path="dense/best.pt",sha256=dense["checkpoint_sha256"],
                      update=dense["best_update"])]
    trajectories = check_traces(root,"masks/representative",cfg,indexed,selection)
    assert [t["id"] for t in trajectories]==["64-64/top"]
    print("masks PASS",len(masks),"representative",trajectories[0]["history"][0]["validation"],
          trajectories[0]["endpoints"]["endpoint"]["validation"])
    if args.through=="masks":
        return
    trajectories += check_traces(root,"finetune",cfg,indexed,selection)
    assert {r["id"] for r in trajectories}=={r["id"] for r in masks if r["widths"] in cfg["matched_pairs"]}
    assert len(trajectories)==42 and len({r["schedule_sha256"] for r in trajectories})==1
    check_phase(root,"finetune",protocol)
    print("finetune PASS",len(trajectories))
    if args.freeze:
        write(args.freeze,selection)
    if args.through=="test":
        rows = read(root/"test/result.json")
        assert len(rows)==len(selection)==85
        for row,expected in zip(rows,selection):
            assert {k:v for k,v in row.items() if k!="test"}==expected
            assert row["test"]["count"]==2213091
        check_phase(root,"test",protocol)
        print("test PASS",len(rows),rows[0]["test"])


if __name__=="__main__":
    main()
