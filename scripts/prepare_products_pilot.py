"""Stage just the required official OGB v1 raw/split files from the products ZIP."""
import argparse
import hashlib
import os
import shutil
import tempfile
import zipfile
from pathlib import Path


def stage(archive, root):
    """Check the release's ZIP directory and member CRCs before publishing raw data."""
    # Recorded through HTTPS from the public OGB archive without a local full download.
    with archive.open("rb") as f:
        if f.seek(0, os.SEEK_END) != 1480993786:
            raise ValueError("Incomplete ogbn-products v1 archive")
        f.seek(-65536, os.SEEK_END)
        if hashlib.sha256(f.read()).hexdigest() != "3e0f5d36c9762fe34efcd30f3e109f584813178c08181559a01e338acc3a743f":
            raise ValueError("OGB archive directory differs from the verified v1 release")
    root.mkdir(parents=True, exist_ok=True)
    dest = root / "ogbn_products"
    if dest.exists():
        raise FileExistsError(dest)
    members = ["RELEASE_v1.txt"]
    members += [f"raw/{s}.csv.gz" for s in ("edge", "node-feat", "node-label", "num-node-list", "num-edge-list")]
    members += [f"split/sales_ranking/{s}.csv.gz" for s in ("train", "valid", "test")]
    with tempfile.TemporaryDirectory(dir=root) as tmp, zipfile.ZipFile(archive) as z:
        staged = Path(tmp) / "ogbn_products"
        for rel in members:
            target = staged / rel
            target.parent.mkdir(parents=True, exist_ok=True)
            with z.open("products/" + rel) as src, target.open("xb") as out:
                shutil.copyfileobj(src, out, length=1024*1024)
        staged.rename(dest)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path)
    parser.add_argument("root", type=Path)
    args = parser.parse_args()
    stage(args.archive, args.root)
