"""Export the committed validation-only runtime and frozen design."""

import argparse
from hashlib import sha256
import json
from pathlib import Path
import subprocess

from freeze_msu270_replication_boundary import SCRIPTS, CONFIGS

STUDY="research/experiments/msu270_order_timing_transfer_20261222"


def freeze(output):
    commit=subprocess.check_output(["git","rev-parse","HEAD"],text=True).strip()
    package=subprocess.check_output(["git","ls-tree","-r","--name-only",commit,"--","src/gnn_pruning"],text=True).splitlines()
    extra=("msu270_followup_protocol.py","msu270_followup_runtime.py","run_msu270_followup_cost.py",
           "msu270_order_transfer_policy.py","run_msu270_order_transfer.py",
           "run_msu270_order_transfer.slurm","submit_msu270_order_transfer.sh")
    names=("PROTOCOL.md","DESIGN.sha256","INPUTS.json","HISTORY.json",*(f"{p}-{d}.json" for p in
           ("profile","winner","top-two") for d in ("arxiv","products")))
    files=[*(f"scripts/{f}" for f in (*SCRIPTS,*extra)),*(f"configs/experiments/{c}.yaml" for c in
           (*CONFIGS,"msu270_order_timing_transfer")),
           *(f"{STUDY}/{file}" for file in names),"research/experiments/ogbn_arxiv_rank_cap_20261205/INPUTS.json",
           *(path for path in package if path.endswith(".py"))]
    output.mkdir()
    pins={}
    for file in sorted(files):
        content=subprocess.check_output(["git","show",f"{commit}:{file}"])
        path=output/file
        path.parent.mkdir(parents=True,exist_ok=True)
        path.write_bytes(content)
        pins[file]=sha256(content).hexdigest()
    receipt=json.dumps(dict(commit=commit,files=pins),indent=2,sort_keys=True)+"\n"
    (output/"SOURCE.json").write_text(receipt)
    pins["SOURCE.json"]=sha256(receipt.encode()).hexdigest()
    manifest="".join(f"{digest}  {name}\n" for name,digest in pins.items())
    (output/"source.sha256").write_text(manifest)
    print(commit,sha256(manifest.encode()).hexdigest(),len(pins))


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("output",type=Path)
    freeze(cli.parse_args().output)
