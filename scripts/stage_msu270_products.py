"""Stage the previously verified raw Products data and construct a fresh OGB cache."""

from concurrent.futures import ThreadPoolExecutor
import gzip
from hashlib import sha256
import io
import json
from pathlib import Path
import struct
import tempfile
import time
from urllib.request import Request, urlopen
import zipfile
import zlib


URL = "https://api.kaggle.com/v1/datasets/download/dataup1/ogbn-products"
CONFIG = Path("research/experiments/msu270_products_rank_cap_20261213")
BLOCK = 16 << 20


def read_range(start, end):
    expected = f"bytes={start}-{end}"
    for attempt in range(4):
        try:
            request = Request(URL, headers={"Range": expected, "User-Agent": "python-requests"})
            with urlopen(request, timeout=100) as response:
                prefix = f"bytes {start}-{end}/"
                content_range = response.headers.get("Content-Range", "")
                if response.status != 206 or not content_range.startswith(prefix):
                    raise OSError(f"Invalid HTTP range response: {response.status}")
                data = response.read(end-start+2)
                if len(data) != end-start+1:
                    raise OSError(f"Short HTTP read at offset {start}")
                return data, int(content_range[len(prefix):])
        except OSError:
            if attempt == 3:
                raise
            time.sleep(2**attempt)


def extract(staged, reference, expected):
    _, size = read_range(0, 15)
    tail_start = size - 65536
    tail, _ = read_range(tail_start, size-1)
    archive = zipfile.ZipFile(io.BytesIO(tail))
    entries = {}
    for rel, (crc, length) in reference.items():
        name = rel[:-3] if rel.endswith(".gz") else rel
        member = archive.getinfo(name)
        if (member.CRC, member.file_size) != (crc, length):
            raise ValueError(f"ZIP reference mismatch: {rel}")
        entries[rel] = member

    def stage(item):
        rel, member = item
        dest = staged/rel
        dest.parent.mkdir(parents=True, exist_ok=True)
        header_position = tail_start+member.header_offset
        header, _ = read_range(header_position, header_position+29)
        if header[:4] != b"PK\x03\x04" or member.compress_type not in (0, 8):
            raise ValueError(f"Unexpected ZIP entry: {rel}")
        filename_size, extra_size = struct.unpack_from("<HH", header, 26)
        pos = header_position+30+filename_size+extra_size
        last = pos+member.compress_size
        decompressor = zlib.decompressobj(-15) if member.compress_type == 8 else None
        digest, length = sha256(), 0
        sink = gzip.open(dest, "wb", compresslevel=1) if rel.endswith(".gz") else dest.open("wb")
        with sink:
            while pos < last:
                stop = min(pos+BLOCK, last)
                chunk, _ = read_range(pos, stop-1)
                plain = decompressor.decompress(chunk) if decompressor else chunk
                digest.update(plain)
                length += len(plain)
                sink.write(plain)
                pos = stop
        if length != member.file_size or digest.hexdigest() != expected[rel]:
            raise ValueError(f"SHA-256 or length mismatch: {rel}")
        print(f"Verified {rel}", flush=True)

    with ThreadPoolExecutor(3) as pool:
        list(pool.map(stage, entries.items()))


def verify_files(root, expected):
    for rel, reference in expected.items():
        digest = sha256()
        stream = gzip.open(root/rel, "rb") if rel.endswith(".gz") else (root/rel).open("rb")
        with stream:
            for chunk in iter(lambda: stream.read(8 << 20), b""):
                digest.update(chunk)
        if digest.hexdigest() != reference:
            raise ValueError(f"SHA-256 mismatch: {rel}")


def main():
    import torch

    from gnn_pruning.config import load_yaml
    from gnn_pruning.experiments.flickr_dense import sha, tensors_hash, write
    from run_products_inference import load_products

    root = Path("products-data")
    folder = root/"ogbn_products"
    root.mkdir(exist_ok=True)
    expected = json.loads((CONFIG/"PRODUCTS_RAW_SHA256.json").read_text())
    reference = json.loads((CONFIG/"PRODUCTS_RAW_ZIP_REFERENCE.json").read_text())
    if not (folder/"RELEASE_v1.txt").is_file():
        with tempfile.TemporaryDirectory(prefix="stage-", dir=root) as work:
            staged = Path(work)/"ogbn_products"
            extract(staged, reference, expected)
            staged.rename(folder)
    verify_files(folder, expected)
    graph, sizes = load_products(root, sample=False)
    from ogb.nodeproppred import PygNodePropPredDataset
    split = PygNodePropPredDataset(name="ogbn-products", root=str(root)).get_idx_split()
    checkpoint_cfg = load_yaml("configs/experiments/zhou_rank_cap.yaml")["products"]
    assert tensors_hash(split) == checkpoint_cfg["split"]
    cache = folder/"processed/geometric_data_processed.pt"
    meta = dict(raw_sha256=expected, split_sha256=tensors_hash(split), counts=sizes,
                shapes={key: list(getattr(graph, key).shape) for key in ("x", "edge_index", "y")},
                tensors_sha256=tensors_hash({"x": graph.x, "edge_index": graph.edge_index, "y": graph.y}),
                cache_sha256=sha(cache), historical_cache_sha256=checkpoint_cfg["data"],
                torch=str(torch.__version__), source_url=URL)
    write(Path("stage-data.json"), meta)


if __name__ == "__main__":
    main()
