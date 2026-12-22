"""Lock validation-only history, checkpoints and schedule from verified evidence."""

import argparse
import csv
from fractions import Fraction
from pathlib import Path

import yaml

from msu270_followup_protocol import DENSE, atomic, file_hash, key, read
from msu270_order_transfer_policy import schedule
from msu270_replication_policy import initial_points
from verify_msu270_replication_boundary import check_online, load_run, picks, predict_and_plan

EXP = Path("research/experiments")
STUDY = EXP/"msu270_order_timing_transfer_20261222"
REPLICATION = EXP/"msu270_replication_boundary_20261221"
FOLLOWUP = EXP/"msu270_test_amortization_20261221"
CONFIG = Path("configs/experiments/msu270_order_timing_transfer.yaml")


def make(collected, ready):
    cfg = yaml.safe_load(CONFIG.read_text())
    ref = yaml.safe_load(Path(cfg["reference"]).read_text())
    pins = read(FOLLOWUP/"INPUTS.json")
    events = read(REPLICATION/"RUN_MANIFEST.json")
    tolerance, width = Fraction(ref["tolerance_pp"]), Fraction(ref["boundary_width_pp"])
    manifest = dict(reference_commit="bbdc265", models=pins["models"], datasets=pins["datasets"],
                    environment_lock_sha256="e1972c931925ea4c7c68ebbddde5712554c5cdbd088b5a921e9bc04e31b280af")
    assertions = []
    for ds in sorted(pins["datasets"]):
        event = next(e for e in events if e["dataset"] == ds and e["seed"] == cfg["historical_seed"])
        folder = collected / event["folder"]
        orders, grid, grouped, training, complete, _ = load_run(folder,event,ref)
        singles, predictions, proposals = predict_and_plan(grid,tolerance,width)
        check_online(folder,grid,grouped,singles,predictions,proposals,tolerance/100)
        old_winner = read(folder/"online.json")["original"]["winner"]
        charged = {e["configuration"] for e in read(folder/"online.json")["original"]["trace"] if e["charged"]}
        eligible = sorted((p for p in grid if p != DENSE and grid[p].feasible(grid[DENSE])),
                          key=lambda p:(grid[p].seconds,-grid[p].accuracy,key(p)))
        observed = [p for p in eligible if key(p) in charged]
        assert len(charged) == 16 and len(eligible)>=2 and len(observed)>=2
        old_profile = {key(p):str(grid[p].seconds) for p in initial_points(orders)}
        atomic(STUDY/f"profile-{ds}.json",dict(seconds=old_profile))
        atomic(STUDY/f"winner-{ds}.json",dict(keys=[old_winner]))
        atomic(STUDY/f"top-two-{ds}.json",dict(keys=list(map(key,eligible[:2]))))
        assertions.append(dict(dataset=ds,job=event["job"],seed=event["seed"],weights=training["weights"],
                               rule_trace_sha256=file_hash(folder/"online.json"),
                               source_sha256=event["source_sha256"],units="seconds",
                               charged_count=len(charged), old16_top_two=list(map(key,observed[:2])),
                               old_single_correct={key(p):str(grid[p].accuracy) for p in singles},
                               input_sha256={f: file_hash(STUDY/f"{f}-{ds}.json") for f in ("profile","winner","top-two")}))
        inventory=read(ready/f"inputs-{ds}"/"ready.json")
        assert {k:m["pin"] for k,m in inventory["prepared"].items()} == {k:v for k,v in complete["graphs"].items() if k!="all"}
        manifest["datasets"][ds]["ready_sha256"]=file_hash(ready/f"inputs-{ds}"/"ready.json")
        manifest["datasets"][ds]["ready_tensor_sha256"]=inventory["common_sha256"]
    manifest["schedule"]={}
    for s in ("A","B"):
        for i,m in enumerate(pins["models"]):
            seed=m["seed"] if s=="A" else cfg["fresh_seeds"][i%3]
            manifest["schedule"][f"{s}-{m['dataset']}-{seed}"]={f"{c}-{r}":schedule(cfg,s,i,r,c)
                    for r in range(cfg["repetitions"]) for c in cfg["cache_conditions"]}
    atomic(STUDY/"INPUTS.json",manifest)
    atomic(STUDY/"HISTORY.json",assertions)
    print("Frozen two independent profiles, six A checkpoints and twelve checkpoint schedules.")


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("collected",type=Path)
    cli.add_argument("ready",type=Path)
    make(**vars(cli.parse_args()))
