"""Size one-checkpoint allocations from successful bounded pilot evidence."""

import argparse
import json
from math import ceil
from pathlib import Path


def read(path):
    return json.loads(path.read_text())


def forecast(pilot):
    """Use the longest measured forward and include overhead for all graph keys."""
    done = read(pilot / "completed.json")
    identity = read(pilot / "identity.json")
    history = read(pilot / "dense/history.json")
    training = read(pilot / "training.json")
    rows = [read(path) for path in (pilot / "rows").glob("*.json")]
    assert len(rows) == 5 and read(pilot / "parity.json")["verified"]
    settings = identity["dataset"]
    assert settings in ("arxiv", "products")
    if settings == "products":
        controls = [read(path) for path in (pilot / "archived/rows").glob("*.json")]
        assert len(controls) == 4 and read(pilot / "archived/parity.json")["verified"]
        rows += controls
    times = [r["timing"] for r in rows]
    max_forward = max(max(row["warmup_seconds"] + row["seconds"]) for row in times)
    passes = max(len(row["warmup_seconds"] + row["seconds"]) for row in times)
    max_graph = max(e["seconds"] for e in done["graph_events"])
    training_core = 1600 * history[-1]["train_seconds"] / history[-1]["update"]
    training_validation = 10 * max_forward
    # Twenty-four distinct pair arms/edge-seed combinations are insufficient for four finalists:
    # allow all six pairs on three seeds, ten passes in each arm plus the original warm-ups.
    paired = 6 * 3 * 2 * (10 + len(times[0]["warmup_seconds"])) * max_forward
    base = (identity["setup_seconds"] + training_core + training_validation + 736 * (passes + 1) * max_forward
            + 18 * max_graph + paired + done["factorization_seconds"])
    requested_minutes = 15 * ceil((1.5 * base + 600) / 900)
    reserved = max(training["peak_reserved_bytes"], *(r["peak_reserved_bytes"] for r in times))
    if requested_minutes > 1500 or reserved + 12 * (1 << 30) >= identity["environment"]["total_bytes"]:
        raise ValueError(f"{settings} conservative wall or device-memory budget exceeds limits")
    if done["max_rss_kib"] >= 56 * (1 << 20):
        raise ValueError(f"{settings} pilot RSS leaves insufficient host-memory headroom")
    return dict(job=done["job"], dataset=settings, max_forward_seconds=max_forward, max_graph_seconds=max_graph,
                extrapolated_training_seconds=training_core, assumed_full_grid_rows=736, peak_rss_kib=done["max_rss_kib"],
                peak_gpu_reserved_bytes=reserved, conservative_seconds=1.5 * base + 600,
                walltime=f"{requested_minutes // 60:02d}:{requested_minutes % 60:02d}:00",
                note="1.5 times pilot projection plus 600 seconds. Whole A100, 8 CPUs and 64 GiB host RAM.")


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("pilot", type=Path)
    opt = cli.parse_args()
    print(json.dumps(forecast(opt.pilot), indent=2))
