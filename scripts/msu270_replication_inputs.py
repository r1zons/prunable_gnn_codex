"""Stage pinned Arxiv members and expose only training/validation labels."""

import gzip
from hashlib import sha256
import json
from pathlib import Path
import shutil
import tempfile
from urllib.request import urlopen
from zipfile import ZipFile

import torch

from gnn_pruning.experiments.arxiv_rank_cap import labels_for, load_inputs
from gnn_pruning.experiments.flickr_dense import tensors_hash
from msu270_depth_inputs import archived_inputs


def verify_members(root, expected):
    """Check all uncompressed member bytes without parsing test labels."""
    for name, pin in expected.items():
        relative = Path(name).relative_to("arxiv")
        path = root / relative
        opener = open
        if not path.is_file() and path.suffix == ".csv":
            path, opener = path.with_suffix(".csv.gz"), gzip.open
        with opener(path, "rb") as stream:
            digest, length = sha256(), 0
            for block in iter(lambda: stream.read(1024 * 1024), b""):
                digest.update(block)
                length += len(block)
        if length != pin["bytes"] or digest.hexdigest() != pin["sha256"]:
            raise ValueError(f"Arxiv member does not match official input: {relative}")


def stage_arxiv(root, official, archive=None):
    """Extract only pinned members and publish a complete verified dataset."""
    if not root.exists():
        with tempfile.TemporaryDirectory(dir=root.parent, prefix="arxiv-stage-") as directory:
            work = Path(directory)
            if archive is None:
                archive = work / "arxiv.zip"
                with urlopen(official["url"], timeout=90) as reply, archive.open("xb") as file:
                    shutil.copyfileobj(reply, file)
                if archive.stat().st_size != official["archive_bytes"]:
                    raise ValueError("Truncated or changed official Arxiv archive")
            staged = work / "arxiv"
            with ZipFile(archive) as bundle:
                for name, pin in official["members"].items():
                    member = name if name in bundle.namelist() else name + ".gz"
                    destination = work / member
                    destination.parent.mkdir(exist_ok=True, parents=True)
                    with bundle.open(member) as source, destination.open("xb") as target:
                        shutil.copyfileobj(source, target)
                    if destination.suffix == ".csv":
                        with destination.open("rb") as source, gzip.open(str(destination) + ".gz", "wb") as target:
                            shutil.copyfileobj(source, target)
                        destination.unlink()
            verify_members(staged, official["members"])
            staged.rename(root)
    verify_members(root, official["members"])


def isolate_labels(nodes, split, read_labels):
    """Create a sentinel-filled tensor populated only at train and validation IDs."""
    labels = torch.full((nodes,), -1, dtype=torch.long)
    for name in ("train", "valid"):
        labels[split[name]] = read_labels(split[name]).long()
    return labels, {name: split[name] for name in ("train", "valid")}


def dataset_inputs(dataset, cfg, recipe, products, campaign, archive):
    """Apply the historical dataset transforms and return a restricted split."""
    dataset_cfg = cfg["datasets"][dataset]
    if dataset == "products":
        x, y, split, adjacency, expected, info = archived_inputs(products, cfg)
        labels, split = isolate_labels(len(x), split, y.__getitem__)
    else:
        official = json.loads(Path(dataset_cfg["inputs"]).read_text())["official"]
        root = campaign / "arxiv-data"
        stage_arxiv(root, official, archive)
        x, adjacency, split, info = load_inputs(root, recipe["dataset"])
        labels, split = isolate_labels(len(x), split, lambda ids: labels_for(root, ids, len(x), dataset_cfg["classes"]))
        info["official_members"] = official["members"]
        expected = None
    if len(split["valid"]) != dataset_cfg["count"]:
        raise ValueError("Unexpected validation denominator")
    labels_hash = tensors_hash({name: labels[ids] for name, ids in split.items()})
    return x, labels, split, adjacency, dict(inputs=info, labels_sha256=labels_hash), expected
