"""Freeze an auditable runtime tree outside Git for authorized MSU-270 deployment."""

import argparse
from hashlib import sha256
import json
from pathlib import Path
import shutil
import subprocess


EXPERIMENT = Path("research/experiments/msu270_depth_scaling_20261214")
SCRIPTS = (
    "analyze_zhou_rank_cap.py", "analyze_zhou_rank_cap_offline.py", "run_flickr_zhou_dense.py",
    "run_msu270_products.py", "run_products_inference.py", "run_products_onehop.py",
    "run_products_profile.py", "run_products_week1.py", "run_products_week2.py", "run_zhou_rank_cap.py",
    "msu270_depth_inputs.py", "msu270_depth_plan.py", "run_msu270_depth_scaling.py",
    "run_msu270_depth_scaling.slurm", "submit_msu270_depth_scaling.sh",
)
FILES = [
    *[Path("scripts")/file for file in SCRIPTS],
    *[Path("configs/experiments")/file for file in (
        "msu270_depth_scaling.yaml","msu270_isolated_layers.yaml","zhou_rank_cap.yaml",
        "ogbn_products_series1.yaml")],
    EXPERIMENT/"PLAN.json", EXPERIMENT/"L2_MATRIX_IDENTITIES.json", EXPERIMENT/"DESIGN.sha256",
    Path("research/experiments/msu270_isolated_layers_20261214/MEASUREMENT_PLAN.json"),
]


def sha(path):
    """Hash bytes without touching the source file."""
    return sha256(path.read_bytes()).hexdigest()


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output",type=Path)
    opt=parser.parse_args()
    package = sorted(Path("src/gnn_pruning").rglob("*.py"))
    paths = sorted([*FILES,*package])
    assert len(set(paths))==len(paths) and all(f.is_file() for f in paths)
    opt.output.mkdir()
    for path in paths:
        target=opt.output/path
        target.parent.mkdir(parents=True,exist_ok=True)
        shutil.copyfile(path,target)
    git_head=subprocess.check_output(["git","rev-parse","HEAD"],text=True).strip()
    selected_diff=subprocess.check_output(["git","diff","HEAD","--",*[str(p) for p in paths]])
    meta=dict(base_revision=git_head, tracked_payload_diff_sha256=sha256(selected_diff).hexdigest(),
              description="Payload includes experiment changes. Source and plan digests identify the actual snapshot.",
              files={str(f):sha(opt.output/f) for f in paths})
    receipt=opt.output/"SOURCE.json"
    receipt.write_text(json.dumps(meta,sort_keys=True,indent=2)+"\n")
    (opt.output/"source.sha256").write_text("".join(
        f"{sha(opt.output/f)}  {f}\n" for f in [*paths,Path("SOURCE.json")]))
    print(f"Frozen {len(paths)} source and config files; manifest {sha(opt.output/'source.sha256')}")


if __name__=="__main__":
    main()
