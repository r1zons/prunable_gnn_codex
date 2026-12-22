"""Reconcile Slurm terminal states with acceptance and immutable source receipts."""

import argparse
from pathlib import Path
import re

from msu270_followup_protocol import atomic, file_hash, read


def manifest(collection):
    sources={}
    for folder in (collection/"payload",collection/"recovery/payload"):
        if (folder/"source.sha256").exists():
            digest=file_hash(folder/"source.sha256")
            sources[digest]=read(folder/"SOURCE.json")["commit"]
    events=[]
    ids=set()
    for line in (collection/"scheduler.psv").read_text().splitlines():
        job,name,state,exit_code,elapsed,wall,node,resources=line.split("|")
        if job in ids or not name.startswith("pct-campaign-"):
            raise ValueError(f"Unexpected scheduler row {job}")
        ids.add(job)
        path=collection/"submission"/name[4:]
        if (path/"ACCEPTED").read_text().strip()!=job or (path/"sbatch.out").read_text().strip().split(";")[0]!=job:
            raise ValueError(f"Unverified scheduler acceptance {job}")
        recorded=(path/"INTENT").read_text().splitlines()
        source=recorded[1].split()[0]
        if source not in sources:
            raise ValueError(f"Unknown code fingerprint for {job}")
        linked=re.search(r"--dependency=afterany:(\d+)",recorded[2])
        events.append(dict(job=job,name=name,state=state.split()[0],exit_code=exit_code,
                           elapsed=elapsed,walltime=wall,node=node,resources=resources,
                           dependency=linked.group(1) if linked else None,source_sha256=source,
                           source_commit=sources[source],receipt_sha256={f:file_hash(path/f) for f in
                                                                        ("INTENT","ACCEPTED","sbatch.out","sbatch.err")}))
    atomic(collection/"RUNS.json",events)
    print(f"Verified {len(events)} scheduler records and acceptance receipts.")


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("collection",type=Path)
    manifest(cli.parse_args().collection)
