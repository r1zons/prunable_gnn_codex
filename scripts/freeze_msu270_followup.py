"""Export the committed runtime of Experiments 3 and 4 for MSU-270."""

import argparse
from hashlib import sha256
import json
from pathlib import Path
import subprocess

from freeze_msu270_replication_boundary import SCRIPTS, CONFIGS

STUDY = "research/experiments/msu270_test_amortization_20261221"


def freeze(output):
    commit = subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip()
    package = subprocess.check_output(["git", "ls-tree", "-r", "--name-only", commit, "--",
                                       "src/gnn_pruning"], text=True).splitlines()
    extra = ("msu270_followup_protocol.py", "msu270_followup_runtime.py", "run_msu270_followup_cost.py",
             "run_msu270_followup_test.py", "run_msu270_followup.slurm", "submit_msu270_followup.sh")
    files = [*(f"scripts/{f}" for f in (*SCRIPTS, *extra)),
             *(f"configs/experiments/{f}.yaml" for f in (*CONFIGS, "msu270_test_amortization")),
             *(f"{STUDY}/{file}" for file in ("PROTOCOL.md", "DESIGN.sha256", "SELECTION.json", "INPUTS.json", "EXECUTION.json")),
             "research/experiments/ogbn_arxiv_rank_cap_20261205/INPUTS.json",
             *(name for name in package if name.endswith(".py"))]
    output.mkdir()
    pins = {}
    for file in sorted(files):
        content = subprocess.check_output(["git", "show", f"{commit}:{file}"])
        path = output / file
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(content)
        pins[file] = sha256(content).hexdigest()
    receipt = json.dumps(dict(commit=commit, files=pins), indent=2, sort_keys=True) + "\n"
    (output / "SOURCE.json").write_text(receipt)
    pins["SOURCE.json"] = sha256(receipt.encode()).hexdigest()
    manifest = "".join(f"{digest}  {file}\n" for file, digest in pins.items())
    (output / "source.sha256").write_text(manifest)
    print(commit, sha256(manifest.encode()).hexdigest(), len(pins))


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("output", type=Path)
    freeze(cli.parse_args().output)
