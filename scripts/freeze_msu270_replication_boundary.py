"""Export only the committed replication runtime and its pinned metadata."""

import argparse
from hashlib import sha256
import json
from pathlib import Path
import subprocess

CAMPAIGN = Path("research/experiments/msu270_replication_boundary_20261221")
SCRIPTS = (
    "analyze_zhou_rank_cap_offline.py", "replay_boundary_probe.py",
    "msu270_replication_inputs.py", "msu270_replication_policy.py", "run_msu270_replication_boundary.py",
    "run_msu270_replication_boundary.slurm", "submit_msu270_replication_boundary.sh",
    "run_arxiv_rank_cap.py", "run_msu270_aa_svd.py", "msu270_aa_svd_plan.py",
    "msu270_depth_inputs.py", "msu270_depth_plan.py", "run_msu270_depth_scaling.py",
    "run_msu270_products.py", "run_products_inference.py", "run_products_week1.py",
    "run_products_week2.py", "run_products_onehop.py", "run_products_profile.py",
    "run_flickr_zhou_dense.py", "run_zhou_rank_cap.py",
)
CONFIGS = ("msu270_replication_boundary", "msu270_isolated_layers", "zhou_rank_cap",
           "ogbn_products_series1", "ogbn_arxiv_rank_cap")


def freeze(root):
    """Export a new immutable directory directly from the pinned Git object."""
    commit = subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip()
    package = subprocess.check_output(["git", "ls-tree", "-r", "--name-only", commit, "--",
                                       "src/gnn_pruning"], text=True).splitlines()
    files = [*(f"scripts/{f}" for f in SCRIPTS), *(f"configs/experiments/{f}.yaml" for f in CONFIGS),
             str(CAMPAIGN / "PROTOCOL.md"), str(CAMPAIGN / "DESIGN.sha256"),
             "research/experiments/ogbn_arxiv_rank_cap_20261205/INPUTS.json",
             *(name for name in package if name.endswith(".py"))]
    root.mkdir()
    pins = {}
    for file in sorted(files):
        content = subprocess.check_output(["git", "show", f"{commit}:{file}"])
        path = root / file
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(content)
        pins[file] = sha256(content).hexdigest()
    receipt = json.dumps(dict(commit=commit, files=pins), indent=2, sort_keys=True) + "\n"
    (root / "SOURCE.json").write_text(receipt)
    pins["SOURCE.json"] = sha256(receipt.encode()).hexdigest()
    manifest = "".join(f"{digest}  {file}\n" for file, digest in pins.items())
    (root / "source.sha256").write_text(manifest)
    print(f"{commit} {sha256(manifest.encode()).hexdigest()} {len(pins)}")


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("output", type=Path)
    freeze(cli.parse_args().output)
